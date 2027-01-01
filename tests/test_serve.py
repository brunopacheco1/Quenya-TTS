"""Tests for quenya_tts.serve, over real TLS connections, with the stand-in (a tone): no torch and no model needed."""

import contextlib
import hashlib
import http.client
import io
import json
import os
import re
import signal
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave
from types import SimpleNamespace as NS
from unittest import mock

from quenya_tts import serve
from quenya_tts.toucan import REPO_DIR

TOKEN = "t" * 40
SENTENCE = "Elen síla lúmenn' omentielvo"
CLEAN = {name: value for name, value in os.environ.items() if not name.startswith(serve.SECRET_PREFIXES)}


def make_certificate(folder, name):
    cert, key = os.path.join(folder, f"{name}.pem"), os.path.join(folder, f"{name}.key")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes",
                    "-days", "2", "-subj", "/CN=voice", "-addext", "subjectAltName=DNS:voice", "-keyout", key, "-out",
                    cert], check=True, capture_output=True)
    os.chmod(key, 0o600)
    return cert, key


def wait_for(condition, seconds=15):
    end = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > end:
            raise AssertionError("it did not happen in time")
        time.sleep(0.01)


class Voice(http.client.HTTPSConnection):
    """Connects to 127.0.0.1 and accepts the one certificate, for the name "voice", as the site does."""

    def __init__(self, port, cert):
        super().__init__("127.0.0.1", port, timeout=20, context=ssl.create_default_context(cafile=cert))

    def connect(self):
        http.client.HTTPConnection.connect(self)
        self.sock = self._context.wrap_socket(self.sock, server_hostname="voice")


def ask(port, cert, method, path, body=None, token=TOKEN, headers=()):
    connection = Voice(port, cert)
    try:
        connection.request(method, path, body=body,
                           headers={**({"Authorization": f"Bearer {token}"} if token else {}), **dict(headers)})
        response = connection.getresponse()
        data = response.read()
    finally:
        connection.close()
    kind = response.getheader("Content-Type")
    return NS(status=response.status, headers=response.headers, data=data,
              json=json.loads(data) if kind == "application/json" else None)


class WithFiles(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = folder.name
        cls.cert, cls.key = make_certificate(cls.folder, "voice")
        cls.token_file = os.path.join(cls.folder, "token")
        with open(cls.token_file, "w") as f:
            f.write(TOKEN + "\n")
        os.chmod(cls.token_file, 0o600)
        clean = mock.patch.dict(os.environ, CLEAN, clear=True)
        clean.start()
        cls.addClassCleanup(clean.stop)

    def arguments(self, **changes):
        return NS(**{**dict(host="127.0.0.1", port=0, cert=self.cert, key=self.key, token_file=self.token_file,
                            model=None, sha256=None, parts=None, threads=0, seconds=20.0, stand_in=0.0), **changes})

    @classmethod
    def start(cls, stand_in=0.0, seconds=20.0, ready=True, **options):
        """A running service with the stand-in. Returns it, and a function that asks it something."""
        service = serve.Service(("127.0.0.1", 0), cls.cert, cls.key, TOKEN.encode(), serve.STAND_IN_SHA256,
                                {"stand_in": stand_in}, seconds, **options)
        thread = threading.Thread(target=service.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()

        def stop():
            service.shutdown()
            thread.join()
            service.close()
        service.stop_all = stop
        if ready:
            wait_for(lambda: service.reader.ready)
        return service, lambda *args, **kwargs: ask(service.server_port, cls.cert, *args, **kwargs)


def sentence(text=SENTENCE, model=serve.STAND_IN_SHA256, **more):
    return json.dumps({"model": model, "text": text, **more})


class ProtocolTest(WithFiles):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.log = io.StringIO()
        log = contextlib.redirect_stdout(cls.log)
        log.__enter__()
        cls.addClassCleanup(log.__exit__, None, None, None)
        cls.service, ask_it = cls.start()
        cls.ask = staticmethod(ask_it)
        cls.addClassCleanup(cls.service.stop_all)

    def error(self, status, code, *args, **kwargs):
        answer = self.ask(*args, **kwargs)
        self.assertEqual((answer.status, answer.json), (status, {"error": code}))
        self.assertEqual(answer.headers["Cache-Control"], "no-store")
        return answer

    def test_a_sentence_comes_back_as_labelled_sound(self):
        answer = self.ask("POST", "/v1/read", sentence())
        self.assertEqual((answer.status, answer.headers["Content-Type"]), (200, "audio/wav"))
        self.assertEqual(answer.headers["X-Model-Sha256"], serve.STAND_IN_SHA256)
        self.assertEqual(answer.headers["Cache-Control"], "no-store")
        with wave.open(io.BytesIO(answer.data)) as sound:
            self.assertEqual((sound.getframerate(), sound.getnchannels(), sound.getsampwidth()), (24000, 1, 2))
            self.assertGreater(sound.getnframes(), 24000)
        # the site looks for the label at the start of the file
        self.assertIn(b"ICMT", answer.data[:1024])
        self.assertIn(b"AI-generated", answer.data[:1024])
        self.assertEqual(answer.data, self.ask("POST", "/v1/read", sentence()).data)

    def test_status(self):
        answer = self.ask("GET", "/v1/status")
        self.assertEqual((answer.status, answer.json), (200, {"ready": True, "busy": False}))
        self.assertEqual(answer.headers["X-Model-Sha256"], serve.STAND_IN_SHA256)

    def test_nothing_without_the_token(self):
        for token in (None, "", "x" * 40, TOKEN[:-1], TOKEN + "t"):
            for method, path, body in (("GET", "/v1/status", None), ("POST", "/v1/read", sentence())):
                with self.subTest(token=token, method=method):
                    answer = self.error(401, "token", method, path, body, token=token)
                    self.assertNotIn("X-Model-Sha256", answer.headers)

    def test_other_paths_and_methods(self):
        self.error(404, "path", "GET", "/")
        self.error(404, "path", "GET", "/v1/read")
        self.error(404, "path", "POST", "/v1/status", sentence())
        self.error(501, "method", "PUT", "/v1/read", sentence())

    def test_only_the_model_and_a_short_text_are_taken(self):
        self.error(409, "model", "POST", "/v1/read", sentence(model="0" * 64))
        for body in ("", "{", "[]", "null", "[" * 1500, '"text"', json.dumps({"text": SENTENCE}),
                     json.dumps({"model": serve.STAND_IN_SHA256}), sentence(text=5), sentence(text=None),
                     sentence(model=5), sentence(volunteer="v1"), sentence(text="a" * 101),
                     sentence(text="aiya\naiya"), sentence(text="aiya\0"), '{"model": "x", "text": "\\ud800a"}'):
            with self.subTest(body=body[:60]):
                self.error(413 if not body else 400, "too_large" if not body else "form", "POST", "/v1/read", body)
        self.assertEqual(self.ask("POST", "/v1/read", sentence(text="a" * 100)).status, 200)
        # a letter with its accent as two characters counts as one
        self.assertEqual(self.ask("POST", "/v1/read", sentence(text="a\u0301" * 100)).status, 200)

    def test_too_much_or_no_length(self):
        self.error(413, "too_large", "POST", "/v1/read", sentence(text="a" * 3000))
        self.error(411, "length", "POST", "/v1/read", iter([sentence().encode()]))  # sent in chunks
        self.error(411, "length", "POST", "/v1/read", headers={"Content-Length": "-5"})

    def test_a_text_without_a_word(self):
        for text in ("", "...", "1954", "hmm", "日本"):
            with self.subTest(text=text):
                self.error(422, "nothing_to_say", "POST", "/v1/read", sentence(text=text))

    def test_the_log_holds_no_text(self):
        self.ask("POST", "/v1/read", sentence(text="Namárië"))
        self.assertIn("reading: ok", self.log.getvalue())
        for line in self.log.getvalue().splitlines():
            # (a connection that breaks off is noted too, with the kind of error only)
            self.assertRegex(line, r"^(reading: ok \(\d+\.\d s\)|connection: \w+)$")

    def test_only_its_own_certificate_is_accepted(self):
        other, _ = make_certificate(self.folder, "other")
        with self.assertRaises(ssl.SSLCertVerificationError):
            ask(self.service.server_port, other, "GET", "/v1/status")


@contextlib.contextmanager
def quiet():
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        yield log


class OneAtATimeTest(WithFiles):

    def test_a_second_reading_is_refused_while_one_runs(self):
        with quiet():
            service, ask_it = self.start(stand_in=0.8)
            self.addCleanup(service.stop_all)
            first = []
            thread = threading.Thread(target=lambda: first.append(ask_it("POST", "/v1/read", sentence())))
            thread.start()
            wait_for(service.busy.locked)
            self.assertEqual(ask_it("GET", "/v1/status").json, {"ready": True, "busy": True})
            second = ask_it("POST", "/v1/read", sentence())
            self.assertEqual((second.status, second.json), (503, {"error": "busy"}))
            thread.join()
            self.assertEqual(first[0].status, 200)
            self.assertEqual(ask_it("GET", "/v1/status").json, {"ready": True, "busy": False})

    def test_a_reading_that_takes_too_long_is_really_stopped(self):
        with quiet() as log:
            service, ask_it = self.start(stand_in=60, seconds=0.3)
            self.addCleanup(service.stop_all)
            before = service.reader.process
            started = time.monotonic()
            answer = ask_it("POST", "/v1/read", sentence())
            self.assertEqual((answer.status, answer.json), (504, {"error": "slow"}))
            self.assertLess(time.monotonic() - started, 10)
            self.assertIsNotNone(before.poll())  # it runs no more: "not busy" is true
            # the site waits for "not busy" before it sends the next sentence: by then the model is there again
            wait_for(lambda: not ask_it("GET", "/v1/status").json["busy"])
            self.assertTrue(service.reader.ready)
            self.assertIsNot(service.reader.process, before)
        self.assertIn("it took too long", log.getvalue())

    def test_the_reader_ending_by_itself(self):
        with quiet():
            service, ask_it = self.start()
            self.addCleanup(service.stop_all)
            service.reader.process.kill()
            service.reader.process.wait()
            answer = ask_it("POST", "/v1/read", sentence())
            self.assertEqual((answer.status, answer.json), (500, {"error": "failed"}))
            wait_for(lambda: service.reader.ready)
            self.assertEqual(ask_it("POST", "/v1/read", sentence()).status, 200)

    def test_nothing_is_read_before_the_model_is_loaded(self):
        with quiet():
            service, ask_it = self.start()
            self.addCleanup(service.stop_all)
            service.reader.ready = False
            self.assertEqual(ask_it("GET", "/v1/status").json, {"ready": False, "busy": True})
            answer = ask_it("POST", "/v1/read", sentence())
            self.assertEqual((answer.status, answer.json), (503, {"error": "loading"}))

    def test_a_model_that_does_not_load_in_time_ends_the_service(self):
        service, _ = self.start(ready=False, load_seconds=0)
        wait_for(lambda: service.problem)
        self.assertIn("did not load within", service.problem)
        self.assertIsNotNone(service.reader.process.poll())
        service.close()


class ReaderProcessTest(unittest.TestCase):

    def run_reader(self, code, text):
        """What a reader process answers to one text, and what it wrote elsewhere."""
        run = subprocess.run([sys.executable, "-c", "from quenya_tts import serve\n" + code
                              + "\nserve.reader_main({'stand_in': 0})"],
                             input=serve.frame(b"T", text.encode()), capture_output=True, cwd=REPO_DIR, env=CLEAN,
                             timeout=30)
        frames, data = [], run.stdout
        while data:
            kind, length = serve.FRAME.unpack(data[:serve.FRAME.size])
            frames.append((kind, data[serve.FRAME.size:serve.FRAME.size + length]))
            data = data[serve.FRAME.size + length:]
        return frames, run.stderr

    def test_what_a_package_prints_or_says_in_an_error_goes_nowhere(self):
        frames, elsewhere = self.run_reader("""
import os, sys
class Loud:
    def __init__(self, seconds):
        print("loading")
    def read(self, text):
        print("Now synthesizing", text, flush=True)
        print(text, file=sys.stderr, flush=True)
        os.write(1, text.encode())
        raise ValueError("cannot read " + text)
serve.StandIn = Loud""", "Namárië")
        self.assertEqual(frames, [(b"R", b""), (b"E", b"ValueError")])
        self.assertEqual(elsewhere, b"loading\n")

    def test_a_reader_that_cannot_start_says_why(self):
        frames, _ = self.run_reader("""
class Broken:
    def __init__(self, seconds):
        raise KeyError("model")
serve.StandIn = Broken""", "Namárië")
        self.assertEqual(frames, [(b"X", b"the model does not load: KeyError: 'model'")])


class StartTest(WithFiles):

    def refused(self, pattern, **changes):
        with self.assertRaisesRegex(serve.Refused, pattern):
            serve.make_service(self.arguments(**changes)).close()

    def test_not_next_to_the_keys_of_the_site(self):
        for name in ("STORAGE_KEY", "STORAGE_SECRET_ACCESS_KEY", "MIRROR_SECRET_ACCESS_KEY", "SMTP_PASSWORD",
                     "GCORE_PERMANENT_TOKEN", "TF_VAR_state_passphrase"):
            with self.subTest(name=name), mock.patch.dict(os.environ, {name: "a-secret-value"}):
                with self.assertRaisesRegex(serve.Refused, name) as caught:
                    serve.make_service(self.arguments())
                self.assertNotIn("a-secret-value", str(caught.exception))

    def test_not_on_the_machine_of_the_site(self):
        with mock.patch.object(serve, "SITE_FILES", (self.token_file,)):
            self.refused("this is the site's machine")

    def test_only_on_one_private_address(self):
        for host in ("0.0.0.0", "::", "", "8.8.8.8", "45.82.160.112", "localhost"):
            with self.subTest(host=host):
                self.refused("--host|private address", host=host)
        self.assertIsNone(serve.host_problem("10.77.0.11"))

    def test_the_secrets_are_there_and_private(self):
        short = os.path.join(self.folder, "short")
        with open(short, "w") as f:
            f.write("a" * 31)
        os.chmod(short, 0o600)
        self.refused("at least 32", token_file=short)
        self.refused("cannot be read", token_file=os.path.join(self.folder, "missing"))
        for path, change in ((self.token_file, "token_file"), (self.key, "key")):
            os.chmod(path, 0o644)
            self.addCleanup(os.chmod, path, 0o600)
            self.refused("every user of this machine", **{change: path})
            os.chmod(path, 0o600)
        other, _ = make_certificate(self.folder, "stranger")
        self.refused("with this certificate", cert=other)

    def test_a_model_needs_its_checksum_and_the_stand_in_takes_none(self):
        model = dict(stand_in=None, model="quenya_tts.pt", sha256="0" * 64, parts="parts")
        for missing in ("model", "sha256", "parts"):
            self.refused("are needed", **{**model, missing: None})
        self.refused("64 characters", **{**model, "sha256": "F" * 64})
        for name in ("model", "sha256", "parts"):
            self.refused("takes no model", **{name: model[name]})

    def service(self, *arguments, env=(), python=()):
        return subprocess.Popen([sys.executable, *python, "-m", "quenya_tts.serve", "--port", "0", "--cert", self.cert,
                                 "--key", self.key, "--token-file", self.token_file, *arguments], cwd=REPO_DIR,
                                env={**CLEAN, "PYTHONDONTWRITEBYTECODE": "1", **dict(env)}, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)

    def test_the_whole_program_with_the_stand_in(self):
        # -S: without the installed packages, as on a machine that has Python only
        process = self.service("--stand-in", python=["-S"])
        try:
            first = process.stdout.readline()
            self.assertIn(serve.STAND_IN_SHA256, first)
            self.assertIn("not a model", first)
            port = int(re.search(r"port (\d+)", first)[1])
            wait_for(lambda: ask(port, self.cert, "GET", "/v1/status").json["ready"])
            answer = ask(port, self.cert, "POST", "/v1/read", sentence("Ai! laurië lantar lassi"))
            self.assertEqual(answer.status, 200)
        finally:
            process.send_signal(signal.SIGTERM)
            out, err = process.communicate(timeout=20)
        self.assertEqual((process.returncode, err), (0, ""))
        self.assertRegex(out, r"^reading: ok \(\d+\.\d s\)\n$")

    def test_a_refusal_ends_the_program_with_an_error(self):
        process = self.service("--stand-in", env={"STORAGE_KEY": "a-secret-value"})
        out, err = process.communicate(timeout=20)
        self.assertEqual((process.returncode, out), (1, ""))
        self.assertIn("Not starting: this shell has settings of the site or its storage (STORAGE_KEY)", err)

    def with_torch(self, version, sha256=None, loads="{}"):
        """Starts the service with a file as the model, and a torch that only leaves a note when it loads something."""
        folder = tempfile.mkdtemp(dir=self.folder)
        model, note = os.path.join(folder, "quenya_tts.pt"), os.path.join(folder, "loaded")
        with open(model, "wb") as f:
            f.write(b"a model")
        with open(os.path.join(folder, "torch.py"), "w") as f:
            f.write("raise ImportError('none')\n" if version is None else
                    f"__version__ = {version!r}\n"
                    f"def load(file, map_location, weights_only):\n"
                    f"    open({note!r}, 'a').write(f'{{weights_only}} {{file.read()}}')\n"
                    f"    return {loads}\n")
        process = self.service("--model", model, "--parts", folder, "--sha256",
                               sha256 or hashlib.sha256(b"a model").hexdigest(), env={"PYTHONPATH": folder})
        _, err = process.communicate(timeout=30)
        self.assertEqual(process.returncode, 1)
        loaded = None
        if os.path.exists(note):
            with open(note) as f:
                loaded = f.read()
        return err, loaded

    def test_only_the_file_with_the_checksum_is_loaded(self):
        err, loaded = self.with_torch("2.10.0+cpu", sha256="0" * 64)
        self.assertIn("not loading it", err)
        self.assertIsNone(loaded)

    def test_no_model_with_an_old_torch_or_none(self):
        for version in ("2.4.1", "2.5.1+cpu", "2.9.1", "unknown"):
            with self.subTest(version=version):
                err, loaded = self.with_torch(version)
                self.assertIn(f"Stopped: torch is {version}, and 2.10 or later is needed", err)
                self.assertIsNone(loaded)
        self.assertIn("torch is not installed", self.with_torch(None)[0])

    def test_the_model_is_opened_as_data_only(self):
        err, loaded = self.with_torch("2.10.0+cpu")
        self.assertIn("is not a file that quenya_tts.publish made", err)
        self.assertEqual(loaded, "True b'a model'")  # weights_only, and the very bytes that were checked


class PartsTest(unittest.TestCase):

    def test_versions_of_torch(self):
        for version in ("2.10.0", "2.10.0+cpu", "2.16.0", "3.0.0a0"):
            self.assertIsNone(serve.torch_problem(version))
        for version in ("1.13.1", "2.4.1", "2.6.0", "2.9.1+cpu", "", None):
            self.assertIn("CVE", serve.torch_problem(version))

    def test_the_packages_are_pinned_and_new_enough(self):
        with open(os.path.join(REPO_DIR, "requirements-serve.txt"), encoding="utf8") as f:
            lines = [line for line in f.read().replace("\\\n", "").splitlines() if line and line[0] not in "#-"]
        versions = {}
        for line in lines:
            found = re.fullmatch(r"([A-Za-z0-9_-]+)==(\S+)\s+--hash=sha256:[0-9a-f]{64}", line)
            self.assertIsNotNone(found, line)
            versions[found[1]] = found[2]
        self.assertIsNone(serve.torch_problem(versions["torch"]))
        self.assertEqual(versions["torch"], versions["torchaudio"])
        self.assertIn("audioseal", versions)

    def test_an_odd_number_of_bytes_in_the_label_is_filled_up(self):
        for label in ("AI-generated", "AI-generated!"):
            with wave.open(io.BytesIO(serve.wav_bytes(struct.pack("<3h", 1, 2, 3), label))) as sound:
                self.assertEqual(sound.readframes(9), struct.pack("<3h", 1, 2, 3))

    def test_what_is_left_out_can_be_imported_but_not_used(self):
        with mock.patch.dict(sys.modules):
            serve.leave_out_unused_packages()
            import matplotlib.pyplot  # noqa: F401
            from dotwiz import DotWiz
            from phonemizer.backend import EspeakBackend
            backend = EspeakBackend(language="fi")
            with self.assertRaisesRegex(RuntimeError, "left out"):
                backend.phonemize(["x"])
            self.assertEqual(DotWiz({"layers": 6}).layers, 6)
            with self.assertRaises(AttributeError):
                DotWiz({}).layers


if __name__ == "__main__":
    unittest.main()
