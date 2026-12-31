"""
The reading service of a model test: it reads one short sentence at a time with one exact model file.

In step 2 the people whose recordings trained a model type sentences on the site and hear the model read them,
before they say yes or no to that file. The model does not run on the site's machine, which holds every key. It runs
here, on a second private machine that is made for the test and deleted after it. Only the site talks to it:

    POST /v1/read    {"model": "<SHA-256>", "text": "<at most 100 characters>"}    -> audio/wav, X-Model-Sha256
    GET  /v1/status                                                               -> {"ready": bool, "busy": bool}

over TLS with a certificate of its own, which the site knows (it must be for the name "voice"), and with a token made
for each test (Authorization: Bearer <token>). An error is a fixed code in JSON, {"error": code}, never the sentence:
401 token, 404 path, 501 method, 411 length, 413 too_large, 400 form, 409 model, 422 nothing_to_say, 503 loading,
503 busy, 504 slow, 500 failed.

What it does not do: keep or log a sentence or its audio, take a name or an identifier (a request with any other
field is refused), queue (the site does), or fetch anything.

- One reading at a time. The model runs in a process of its own. A reading that takes longer than --seconds is
  stopped by ending that process; the model is then loaded again. "busy" is false only when the next sentence can be
  read: nothing runs anymore, and the model is loaded.
- It loads the file whose SHA-256 it was given, and no other. The two other files it needs are pinned in the code.
- Every reading carries the AI-generated watermark and label (quenya_tts.watermark). The random seed is fixed, so
  the same sentence always sounds the same.
- It does not start next to the site's keys, or with a version of torch whose way of loading model files is not safe.

    python -m quenya_tts.serve --host 10.77.0.11 --cert cert.pem --key key.pem --token-file token \
        --model quenya_tts.pt --sha256 <model_sha256 of voice.json> --parts parts/

--parts is a folder with Vocoder.pt (TOUCAN_FILES of quenya_tts.toucan) and generator_base.pth (AUDIOSEAL_FILE below).
Its packages are in requirements-serve.txt, for the test machine only: they are newer than those of the training.

--stand-in answers with a tone instead of a model, to rehearse without one. It needs the standard library only. It
answers to one fixed checksum of its own (STAND_IN_SHA256), so it can never pass for a real model.
"""

import argparse
import contextlib
import hashlib
import hmac
import io
import ipaddress
import json
import math
import os
import re
import select
import signal
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
import types
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from quenya_g2p import to_ipa
from quenya_tts.toucan import PROXY_LANGUAGE, REPO_DIR, TOUCAN_FILES

MAX_TEXT = 100  # characters
MAX_BODY = 2048  # bytes of a request
MAX_AUDIO = 2 * 1024 * 1024  # bytes of an answer: about 43 seconds
READ_SECONDS = 50  # the hard stop: before the site gives up (60 s), so that the site hears why
LOAD_SECONDS = 180
MIN_TOKEN = 32  # characters

RATE = 24000
SEED = 1
LEAD_SECONDS = 0.15  # as in quenya_tts.read
PADDING_SECONDS = 0.3
LOUDNESS = -29.0  # dB, as in Toucan's own interface

# torch.load(weights_only=True) could still run code from a model file before 2.6.0 (CVE-2025-32434), and before 2.10.0
# in another way (CVE-2026-24747). So the older versions are refused, not only those before 2.6.
MIN_TORCH = (2, 10)

# The watermark's generator (https://huggingface.co/facebook/audioseal). It does not open with weights_only=True, so it
# could carry code: only this exact file is opened.
AUDIOSEAL_FILE = "generator_base.pth"
AUDIOSEAL_SHA256 = "7a845b5fbe9364a63a3909d8ab3fe064d13a76ae4c2e983573e08c69b7b51748"
AUDIOSEAL_CARD = "audioseal_wm_16bits"

STAND_IN_SHA256 = hashlib.sha256(b"quenya_tts.serve --stand-in: a tone, not a model").hexdigest()
STAND_IN_LABEL = "AI-generated speech made with Quenya-TTS (stand-in: a tone, no model)"

# Settings and files of the site. Where one of them is, this is the wrong machine (or the wrong shell).
SECRET_PREFIXES = ("STORAGE_", "MIRROR_", "SMTP_", "GCORE_", "TF_VAR_")
SITE_FILES = ("/etc/quenya-voices.env", "/etc/quenya-voices-mirror.env")


class Refused(Exception):
    """The service must not start, or not go on. The message is for the maintainer and never holds a sentence."""


class Slow(Exception):
    """A reading took longer than allowed."""


class Gone(Exception):
    """The process that reads has ended."""


# --- the audio -------------------------------------------------------------------------------------------------------

def wav_bytes(pcm, label):
    """A mono 16-bit WAV file of the PCM bytes, with the AI-generated label at its start, as watermark.write_generated."""
    def chunk(name, data):
        return name + struct.pack("<I", len(data)) + data + b"\0" * (len(data) % 2)

    info = b"INFO" + chunk(b"ISFT", b"Quenya-TTS\0") + chunk(b"ICMT", label.encode() + b"\0")
    body = (b"WAVE" + chunk(b"fmt ", struct.pack("<HHIIHH", 1, 1, RATE, RATE * 2, 2, 16)) + chunk(b"LIST", info)
            + chunk(b"data", pcm))
    return b"RIFF" + struct.pack("<I", len(body)) + body


def has_word(text):
    """Whether the pronunciation rules find anything to say in the text: they drop what they do not know."""
    return any(sound in "aeiouɛɔ" for sound in to_ipa(text))


class StandIn:
    """Reads nothing: a tone whose pitch and length follow the text. For rehearsals without a model."""

    def __init__(self, seconds=0.0):
        self.seconds = seconds  # how long a reading takes, to rehearse waiting and the hard stop

    def read(self, text):
        time.sleep(self.seconds)
        hertz = 220 + 10 * (sum(map(ord, text)) % 40)
        count = int(RATE * (0.6 + len(text) / 12))
        return wav_bytes(struct.pack(f"<{count}h", *(int(6000 * math.sin(2 * math.pi * hertz * i / RATE))
                                                     for i in range(count))), STAND_IN_LABEL)


class _Absent:
    """
    What a package that is not installed here offers. Toucan makes such an object while it starts (espeak's, which
    turns other languages into sounds) and never uses it for Quenya. If it did, the reading fails.
    """

    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        raise RuntimeError("a package that is left out of the test machine was used")


class _Settings(dict):
    """Toucan's dotwiz.DotWiz, as far as it is used here: the settings of the network, read as attributes."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


# Packages that Toucan's files import at the top and that speaking does not use. Left out, there are six packages
# (and all that they need) fewer on the machine.
UNUSED_PACKAGES = ("matplotlib", "matplotlib.pyplot", "matplotlib.lines", "imageio", "dragonmapper",
                   "dragonmapper.transcriptions", "phonemizer", "phonemizer.backend", "pypinyin", "transphone",
                   "transphone.g2p")


def leave_out_unused_packages():
    for name in UNUSED_PACKAGES:
        module = types.ModuleType(name)
        module.__path__ = []

        def absent(attribute):
            if attribute.startswith("__"):
                raise AttributeError(attribute)
            return _Absent

        module.__getattr__ = absent
        sys.modules[name] = module
    dotwiz = types.ModuleType("dotwiz")
    dotwiz.DotWiz = _Settings
    sys.modules["dotwiz"] = dotwiz


def checked_bytes(path, sha256):
    """The bytes of a file whose SHA-256 is this one. What is loaded is what was checked, not the file read again."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as err:
        raise Refused(f"{path} cannot be read ({type(err).__name__})") from None
    found = hashlib.sha256(data).hexdigest()
    if found != sha256:
        raise Refused(f"{path} has SHA-256 {found}, not {sha256}: not loading it")
    return data


def torch_problem(version):
    """Why this version of torch may not load the model, or None."""
    found = re.match(r"(\d+)\.(\d+)", str(version))
    if found and (int(found[1]), int(found[2])) >= MIN_TORCH:
        return None
    return (f"torch is {version}, and {MIN_TORCH[0]}.{MIN_TORCH[1]} or later is needed: before that, a model file can "
            "run code while it is loaded (CVE-2025-32434, CVE-2026-24747)")


class ModelReader:
    """
    Reads with the model: the same networks, weights and steps as quenya_tts.read, without the speaker model that
    Toucan's own interface always loads, and without speaking each sentence twice in full.
    """

    def __init__(self, model, sha256, parts, threads=0):
        data = checked_bytes(model, sha256)
        try:
            import torch
        except ImportError:
            raise Refused("torch is not installed (requirements-serve.txt)") from None
        problem = torch_problem(torch.__version__)
        if problem:
            raise Refused(problem)
        if threads:
            torch.set_num_threads(threads)
        checkpoint = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        del data
        if not isinstance(checkpoint, dict) or not {"model", "config", "default_emb"} <= set(checkpoint):
            raise Refused(f"{model} is not a file that quenya_tts.publish made")

        leave_out_unused_packages()
        from quenya_tts.toucan import QuenyaPhonemizer, setup_toucan
        setup_toucan()  # it refuses next to the keys of the storage
        import pyloudnorm
        from Modules.ToucanTTS.InferenceToucanTTS import ToucanTTS
        from Modules.Vocoder.HiFiGAN_Generator import HiFiGAN
        from Preprocessing.TextFrontend import get_language_id

        self.torch, self.pyloudnorm = torch, pyloudnorm
        self.tts = ToucanTTS(weights=checkpoint["model"], config=checkpoint["config"])
        self.tts.store_inverse_all()
        self.tts.eval()
        self.voice = checkpoint["default_emb"].clone()
        del checkpoint

        data = checked_bytes(os.path.join(parts, "Vocoder.pt"), TOUCAN_FILES["Vocoder.pt"])
        self.vocoder = HiFiGAN()
        self.vocoder.load_state_dict(torch.load(io.BytesIO(data), map_location="cpu", weights_only=True))
        del data
        self.vocoder.remove_weight_norm()
        self.vocoder.eval()

        self.load_watermark(torch, checked_bytes(os.path.join(parts, AUDIOSEAL_FILE), AUDIOSEAL_SHA256))
        self.phonemize = QuenyaPhonemizer()
        self.language = get_language_id(PROXY_LANGUAGE)
        self.meter = pyloudnorm.Meter(RATE)

    @staticmethod
    def load_watermark(torch, data):
        """Gives quenya_tts.watermark its generator from the checked bytes, where AudioSeal would download the file."""
        from audioseal import AudioSeal, loader

        from quenya_tts import watermark
        checkpoint = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
        loader.load_model_checkpoint = lambda *args, **kwargs: checkpoint
        watermark._models["generator"] = AudioSeal.load_generator(AUDIOSEAL_CARD)

    def durations(self, phones):
        """How long the model holds each sound. It is stopped there: the rest of this first pass is not needed."""
        found = []

        class Enough(Exception):
            pass

        def stop(module, inputs):
            found.append(inputs[1])
            raise Enough

        hook = self.tts.length_regulator.register_forward_pre_hook(stop)
        try:
            with contextlib.suppress(Enough):
                self.tts(phones, return_duration_pitch_energy=True, utterance_embedding=self.voice,
                         lang_id=self.language, prosody_creativity=0.0)
        finally:
            hook.remove()
        return found[0].squeeze(0).clone()

    def speak(self, text):
        """The sentence as a float wave, without the watermark: as quenya_tts.read._speak, with a fixed seed."""
        from quenya_tts.read import FRAME_SECONDS, silence_lead
        torch = self.torch
        with torch.inference_mode():
            symbols = self.phonemize(text)
            symbols = "~" + symbols if symbols.startswith("~") else "~~" + symbols
            phones = self.phonemize.frontend.string_to_tensor(symbols, input_phonemes=True)
            durations = self.durations(phones)
            durations[1] = max(int(durations[1]), round(LEAD_SECONDS / FRAME_SECONDS))
            torch.manual_seed(SEED)
            spectrogram, durations, _, _ = self.tts(phones, return_duration_pitch_energy=True,
                                                    utterance_embedding=self.voice, durations=durations,
                                                    lang_id=self.language, prosody_creativity=0.0)
            wave = self.vocoder(spectrogram.unsqueeze(0)).squeeze().numpy()
        try:
            wave = self.pyloudnorm.normalize.loudness(wave, self.meter.integrated_loudness(wave), LOUDNESS)
        except ValueError:
            pass  # too short to measure
        return silence_lead(wave, RATE, int(durations[0] + durations[1]), int(durations.sum()))

    def read(self, text):
        import numpy as np

        from quenya_tts.watermark import LABEL, mark
        wave = self.speak(text)
        marked = mark(wave, RATE)
        if not np.isfinite(marked).all() or np.array_equal(marked, wave.astype(np.float32)):
            raise RuntimeError("the audio is not sound, or not watermarked")
        padding = np.zeros(int(PADDING_SECONDS * RATE), dtype=np.float32)
        wave = np.concatenate([padding, marked, padding])
        return wav_bytes((np.clip(wave, -1.0, 1.0) * 32767).astype("<i2").tobytes(), LABEL)


# --- the process that reads ------------------------------------------------------------------------------------------
# It speaks with the service over its standard input and output, in frames: a kind (one letter), a length, the bytes.
# To it: T a text. From it: R ready, X must not run (why), W a WAV file, E an error (its type, never its message).

FRAME = struct.Struct(">cI")


def frame(kind, data=b""):
    return FRAME.pack(kind, len(data)) + data


def reader_main(settings):
    """The process that holds the model. settings: {"stand_in": seconds}, or the arguments of ModelReader."""
    # Whatever Toucan or a package prints must not get between the frames.
    answers = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)

    def answer(kind, data=b""):
        answers.write(frame(kind, data))
        answers.flush()

    try:
        reader = StandIn(settings["stand_in"]) if "stand_in" in settings else ModelReader(**settings)
    except Refused as err:
        return answer(b"X", str(err).encode())
    except SystemExit as err:  # setup_toucan
        return answer(b"X", str(err).encode())
    except Exception as err:  # no sentence has come yet, so the message can hold none
        return answer(b"X", f"the model does not load: {type(err).__name__}: {err}".encode())
    # From here on there are sentences, and a package may print one. Nothing this process prints is kept.
    sys.stdout.flush()
    nowhere = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, 1)
    os.dup2(nowhere, 2)
    answer(b"R")
    while True:
        head = sys.stdin.buffer.read(FRAME.size)
        if len(head) < FRAME.size:
            return  # the service has ended
        text = sys.stdin.buffer.read(FRAME.unpack(head)[1]).decode()
        try:
            wav = reader.read(text)
        except Exception as err:
            answer(b"E", type(err).__name__.encode())
        else:
            answer(b"W", wav)


class ReaderProcess:
    """Starts the process that reads, gives it one text at a time, and ends it when it takes too long."""

    def __init__(self, settings, seconds, on_problem, load_seconds=LOAD_SECONDS):
        self.command = [sys.executable, "-m", "quenya_tts.serve", "--reader", json.dumps(settings)]
        self.seconds, self.load_seconds, self.on_problem = seconds, load_seconds, on_problem
        self.ready, self.closing = False, False
        self.process = None
        self.start()

    def start(self):
        """Starts loading, and returns at once: ready is set when it is done."""
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=REPO_DIR,
                                        start_new_session=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
        threading.Thread(target=self.wait_until_ready, args=(self.process,), daemon=True).start()

    def wait_until_ready(self, process):
        try:
            kind, data = self.receive(process, time.monotonic() + self.load_seconds)
            problem = None if kind == b"R" else data.decode()
        except Slow:
            problem = f"the model did not load within {self.load_seconds} seconds"
        except Gone:
            problem = "the process that reads ended while it was loading the model"
        if self.closing:
            return
        if problem:
            self.end()
            self.on_problem(problem)
        else:
            self.ready = True

    @staticmethod
    def receive(process, deadline):
        """The next frame from the process."""
        def take(count):
            data = bytearray()
            while len(data) < count:
                left = deadline - time.monotonic()
                try:
                    if left <= 0 or not select.select([process.stdout], [], [], left)[0]:
                        raise Slow
                    part = os.read(process.stdout.fileno(), min(count - len(data), 1 << 16))
                except (OSError, ValueError):  # the service is closing, and with it this pipe
                    raise Gone from None
                if not part:
                    raise Gone
                data += part
            return bytes(data)

        kind, length = FRAME.unpack(take(FRAME.size))
        if length > MAX_AUDIO:
            raise Gone  # not an answer of ours
        return kind, take(length)

    def read(self, text):
        """The WAV bytes. On Slow and Gone nothing runs anymore, and the model is being loaded again."""
        try:
            try:
                self.process.stdin.write(frame(b"T", text.encode()))
                self.process.stdin.flush()
            except OSError:
                raise Gone from None
            kind, data = self.receive(self.process, time.monotonic() + self.seconds)
        except (Slow, Gone):
            self.ready = False
            self.end()
            if not self.closing:
                self.start()
            raise
        if kind != b"W":
            raise RuntimeError(data.decode())
        return data

    def end(self):
        self.process.kill()
        self.process.wait()
        for pipe in (self.process.stdin, self.process.stdout):
            with contextlib.suppress(OSError):
                pipe.close()

    def close(self):
        self.closing, self.ready = True, False
        self.end()


# --- the service -----------------------------------------------------------------------------------------------------

def say(line):
    """The only thing that writes a log line. Nothing that came with a request may be in it."""
    print(line, flush=True)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 10  # seconds for each step of the connection, also of the TLS handshake
    server_version, sys_version = "voice", ""

    def log_message(self, *args):
        pass  # the default writes every request line

    def send_error(self, code, message=None, explain=None):
        # The default sends back a page with parts of the request in it.
        self.answer(code, {"error": {404: "path", 501: "method"}.get(code, "form")})

    def answer(self, status, body, kind="application/json", known=False):
        body = json.dumps(body).encode() if isinstance(body, dict) else body
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        if known:
            self.send_header("X-Model-Sha256", self.server.model)
        self.end_headers()
        self.close_connection = True
        with contextlib.suppress(OSError):  # the site gave up
            self.wfile.write(body)

    def allowed(self):
        given = self.headers.get("Authorization", "").encode("utf8", "replace")
        return hmac.compare_digest(given, b"Bearer " + self.server.token)

    def do_GET(self):
        if not self.allowed():
            return self.answer(401, {"error": "token"})
        if self.path != "/v1/status":
            return self.answer(404, {"error": "path"}, known=True)
        ready = self.server.reader.ready
        # Also busy while the model loads: after a reading that was stopped, the site keeps its queue closed until then.
        self.answer(200, {"ready": ready, "busy": self.server.busy.locked() or not ready}, known=True)

    def do_POST(self):
        length = self.headers.get("Content-Length", "")
        length = int(length) if re.fullmatch(r"[0-9]{1,9}", length) else None
        # Taken in first, whatever the answer is: closing with a part unread can lose the answer on its way.
        body = self.rfile.read(min(length or 0, 1 << 16))
        if not self.allowed():
            return self.answer(401, {"error": "token"})
        if self.path != "/v1/read":
            return self.answer(404, {"error": "path"}, known=True)
        if length is None:
            return self.answer(411, {"error": "length"}, known=True)
        if not 0 < length <= MAX_BODY:
            return self.answer(413, {"error": "too_large"}, known=True)
        status, body = self.server.read(body)
        if status != 200:
            return self.answer(status, {"error": body}, known=True)
        self.answer(200, body, "audio/wav", known=True)


def parse_request(body):
    """(model, text) of a request with these two fields and no other, or None."""
    try:
        form = json.loads(body)
    except (ValueError, RecursionError):
        return None
    if not isinstance(form, dict) or set(form) != {"model", "text"}:
        return None
    if not all(isinstance(value, str) for value in form.values()):
        return None
    text = unicodedata.normalize("NFC", form["text"])
    if len(text) > MAX_TEXT or not text.isprintable():
        return None
    return form["model"], text


class Service(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, cert, key, token, model, settings, seconds=READ_SECONDS, load_seconds=LOAD_SECONDS):
        self.token, self.model, self.busy, self.problem = token, model, threading.Lock(), None
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_3  # only the site connects, and it can
        context.load_cert_chain(cert, key)
        super().__init__(address, Handler)
        # the handshake happens in the connection's own thread, so a silent caller does not hold up the others
        self.socket = context.wrap_socket(self.socket, server_side=True, do_handshake_on_connect=False)
        self.reader = ReaderProcess(settings, seconds, self.stop_with, load_seconds)

    def server_bind(self):
        # the default looks up the machine's name, which takes long where there is no name server
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind(self.server_address)
        self.server_address = self.socket.getsockname()
        self.server_name, self.server_port = "voice", self.server_address[1]

    def stop_with(self, problem):
        self.problem = problem
        self.shutdown()

    def read(self, body):
        """(200, the WAV bytes), or (status, error code)."""
        request = parse_request(body)
        if request is None:
            return 400, "form"
        model, text = request
        if model != self.model:
            return 409, "model"
        if not has_word(text):
            return 422, "nothing_to_say"
        if not self.busy.acquire(blocking=False):
            return 503, "busy"
        try:
            if not self.reader.ready:
                return 503, "loading"
            started, answer = time.monotonic(), (500, "failed")
            try:
                answer = 200, self.reader.read(text)
                outcome = "ok"
            except Slow:
                answer, outcome = (504, "slow"), "stopped, it took too long; loading the model again"
            except Gone:
                outcome = "failed, the process that reads ended; loading the model again"
            except Exception as err:
                # A package chose this text: only the name of an error is let through, whatever was sent.
                outcome = "failed" + (f", {err}" if re.fullmatch(r"\w{1,60}Error", str(err)) else "")
            say(f"reading: {outcome} ({time.monotonic() - started:.1f} s)")
            return answer
        finally:
            self.busy.release()

    def handle_error(self, request, client_address):
        say(f"connection: {type(sys.exc_info()[1]).__name__}")  # the default prints a traceback

    def close(self):
        self.reader.close()
        self.server_close()


# --- starting --------------------------------------------------------------------------------------------------------

def place_problem():
    """Why this is not a place to run a model test in, or None."""
    held = sorted(name for name, value in os.environ.items() if value and name.startswith(SECRET_PREFIXES))
    if held:
        return (f"this shell has settings of the site or its storage ({', '.join(held)}), and a model is not loaded "
                "next to them")
    found = [path for path in SITE_FILES if os.path.exists(path)]
    if found:
        return f"{found[0]} is on this machine: this is the site's machine, and a model test never runs there"
    return None


def host_problem(host):
    """Why the service may not listen on this address, or None. It is for one private network, not for every one."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return f"--host must be an address, not {host!r}"
    if address.is_unspecified or not address.is_private:
        return f"{host} is not one private address: the service is never open to other networks"
    return None


def private_file(path, what):
    """The bytes of a secret file that not everybody on the machine can read."""
    try:
        with open(path, "rb") as f:
            if os.fstat(f.fileno()).st_mode & 0o007:
                raise Refused(f"every user of this machine can read the {what} ({path}): run chmod 600 on it")
            return f.read()
    except OSError as err:
        raise Refused(f"the {what} ({path}) cannot be read ({type(err).__name__})") from None


def read_token(path):
    token = private_file(path, "token").strip()
    if not re.fullmatch(rb"[A-Za-z0-9_-]{%d,}" % MIN_TOKEN, token):
        raise Refused(f"the token must be at least {MIN_TOKEN} letters and digits: openssl rand -hex 32")
    return token


def make_service(args):
    problem = place_problem() or host_problem(args.host)
    if problem:
        raise Refused(problem)
    token = read_token(args.token_file)
    private_file(args.key, "key of the certificate")
    if args.stand_in is not None:
        if args.model or args.sha256 or args.parts:
            raise Refused("--stand-in takes no model: leave out --model, --sha256 and --parts")
        model, settings = STAND_IN_SHA256, {"stand_in": args.stand_in}
    else:
        if not (args.model and args.sha256 and args.parts):
            raise Refused("--model, --sha256 and --parts are needed (or --stand-in, to rehearse without a model)")
        if not re.fullmatch(r"[0-9a-f]{64}", args.sha256):
            raise Refused("--sha256 must be the 64 characters of model_sha256 in voice.json")
        model = args.sha256
        settings = {"model": os.path.abspath(args.model), "sha256": args.sha256, "parts": os.path.abspath(args.parts),
                    "threads": args.threads}
    try:
        return Service((args.host, args.port), args.cert, args.key, token, model, settings, args.seconds)
    except OSError as err:  # also ssl.SSLError
        raise Refused(f"the service cannot listen on {args.host}, port {args.port}, with this certificate: {err}") from None


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--reader"]:  # the service starts itself this way, for the process that reads
        return reader_main(json.loads(argv[1]))

    parser = argparse.ArgumentParser(description="The reading service of a model test.")
    parser.add_argument("--host", default="127.0.0.1", help="the machine's address on the private network")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--cert", required=True, help="the certificate (PEM), for the name \"voice\"; the site has a copy")
    parser.add_argument("--key", required=True, help="its key (PEM)")
    parser.add_argument("--token-file", required=True, help="a file with the token of this test")
    parser.add_argument("--model", help="quenya_tts.pt, as quenya_tts.publish made it")
    parser.add_argument("--sha256", help="its SHA-256 (model_sha256 in voice.json); no other file is loaded")
    parser.add_argument("--parts", help=f"the folder with Vocoder.pt and {AUDIOSEAL_FILE}")
    parser.add_argument("--threads", type=int, default=0, help="processor threads (default: what torch chooses)")
    parser.add_argument("--seconds", type=float, default=READ_SECONDS,
                        help="a reading that takes longer is stopped (default: %(default)s)")
    parser.add_argument("--stand-in", type=float, nargs="?", const=0.0, default=None, metavar="SECONDS",
                        help="answer with a tone, without a model; each reading takes this many seconds more")
    args = parser.parse_args(argv)

    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))  # a memory dump of a crash would hold the sentence
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        service = make_service(args)
    except Refused as err:
        sys.exit(f"Not starting: {err}.")
    say(f"listening on {service.server_address[0]}, port {service.server_address[1]}, for model {service.model}"
        + (" (a stand-in: a tone, not a model)" if args.stand_in is not None else ""))
    try:
        service.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        service.close()
    if service.problem:
        sys.exit(f"Stopped: {service.problem}.")


if __name__ == "__main__":
    main()
