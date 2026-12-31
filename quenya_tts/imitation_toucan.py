"""
What the imitation test (quenya_tts.imitation) needs from outside: Toucan with both models, the two speaker
encoders, and the recordings of the outsiders (the controls).

Nothing is loaded or downloaded when this module is imported. The functions below do it when they are called, on
the training machine: the encoders at the fixed versions and checksums of quenya_tts.imitation.ENCODERS, the
controls clip by clip with the checksums of quenya_tts/controls.json. A file that is not the expected one is not
loaded.

    from quenya_tts import imitation, imitation_toucan
    speaker = imitation_toucan.load_models("release/quenya_tts.untested.pt", "cuda")
    embedders = {"ecapa": imitation_toucan.load_ecapa("cuda"), "wavlm": imitation_toucan.load_wavlm("cuda")}
    controls = imitation_toucan.fetch_controls(imitation.read_controls(), "/encrypted/disk/controls")
    controls = {person: imitation_toucan.clips(paths, "/encrypted/disk/controls") for person, paths in controls.items()}
    result = imitation.run_test(volunteers, controls, voices, speaker.speak, embedders, time.monotonic, 3600)

quenya_tts.publish does this, after every training that is meant for a release. The encoders and the controls can be
fetched before the training, so that a server that does not answer costs no hours on a GPU:

    python -m quenya_tts.imitation_toucan /encrypted/disk/controls

No audio the models make and no voiceprint is written to disk. The controls' clips stay in the folder they are
fetched to: use one that goes away with the machine.
"""

import argparse
import hashlib
import io
import os
import shutil
import time
import urllib.request
import zipfile

from quenya_tts.imitation import ENCODERS, MODELS, CannotTell, Clip, controls_problem, read_controls
from quenya_tts.toucan import MODEL_DIR, file_sha256, setup_toucan

ENCODER_RATE = 16000
# Where Toucan keeps its speaker encoder (InferenceInterfaces/ToucanTTSInterface.py, below its MODEL_DIR)
ECAPA_DIR = os.path.join(MODEL_DIR, "Embedding", "speechbrain_speaker_embedding_ecapa")
WAVLM_DIR = os.path.join(MODEL_DIR, "Embedding", "wavlm_base_plus_sv")
# SpeechBrain keeps every weight file under the name it has in hyperparams.yaml, with .ckpt
ECAPA_NAMES = {"label_encoder.txt": "label_encoder.ckpt"}

CONTROLS_ADDRESS = "https://www.openslr.org/resources/83/"
MAX_CLIP_BYTES = 20_000_000  # far more than a clip has (48 kHz, 16 bits, some seconds)
TIMEOUT = 60
TRIES = 3


# The speaker encoders

def is_expected(path, checksum):
    """Whether a file has this checksum, written as in quenya_tts.imitation.ENCODERS."""
    kind, expected = checksum.split(":")
    if kind == "sha256":
        return file_sha256(path) == expected
    if kind == "git":  # the id of a git blob: SHA-1 over its size and content. Only small files have it.
        with open(path, "rb") as f:
            content = f.read()
        return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest() == expected
    raise ValueError(f"unknown kind of checksum: {kind}")


def place_encoder(name, folder, names=None):
    """
    Puts the files of one of ENCODERS into folder, at their fixed version and with the right content. names: {name
    in the repository: name in the folder}, for those that differ. Files that are there already, and are the
    expected ones, stay; any other is replaced.
    """
    from huggingface_hub import hf_hub_download
    encoder = ENCODERS[name]
    os.makedirs(folder, exist_ok=True)
    for file, checksum in encoder["files"].items():
        path = os.path.join(folder, (names or {}).get(file, file))
        if os.path.isfile(path) and is_expected(path, checksum):
            continue
        fetched = hf_hub_download(cache_dir=MODEL_DIR, repo_id=encoder["repository"], filename=file,
                                  revision=encoder["revision"])
        # a copy, not a link to the cache, and checked after copying: what is checked is what is loaded
        new = path + ".new"
        shutil.copyfile(fetched, new)
        if not is_expected(new, checksum):
            os.remove(new)
            raise CannotTell(f"{file} of {encoder['repository']} is not the expected file: not loading it")
        os.replace(new, path)
    return folder


def place_ecapa():
    """
    Puts the pinned ECAPA encoder where Toucan and SpeechBrain look for it. SpeechBrain 0.5.13 cannot be given a
    version for the weights (its from_hparams passes one on for hyperparams.yaml only, and there in the place of
    another argument), but it takes every file that is already in savedir as it is. So call this before anything
    loads the encoder, ToucanTTSInterface included.
    """
    place_encoder("ecapa", ECAPA_DIR, ECAPA_NAMES)
    # SpeechBrain also asks for custom.py, code of the model's own. The pinned version has none: an empty one here
    # keeps SpeechBrain from asking Hugging Face for it.
    custom = os.path.join(ECAPA_DIR, "custom.py")
    if os.path.lexists(custom):
        os.remove(custom)
    open(custom, "w").close()
    return ECAPA_DIR


def load_ecapa(device="cpu"):
    """embed(samples, rate) -> embedding, with the encoder that Toucan itself makes its voices with."""
    setup_toucan()
    folder = place_ecapa()
    from speechbrain.pretrained import EncoderClassifier

    from quenya_tts.publish import embed_wave
    encoder = EncoderClassifier.from_hparams(source=ENCODERS["ecapa"]["repository"], run_opts={"device": str(device)},
                                             savedir=folder)

    def embed(samples, rate):
        return embed_wave(samples, rate, encoder, device).tolist()
    return embed


def load_wavlm(device="cpu"):
    """embed(samples, rate) -> embedding, with WavLM: the second opinion, which Toucan does not use."""
    folder = place_encoder("wavlm", WAVLM_DIR)
    import numpy as np
    import torch
    from torchaudio.transforms import Resample
    from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(folder, local_files_only=True)
    model, info = WavLMForXVector.from_pretrained(folder, local_files_only=True, use_safetensors=False,
                                                  output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:
        # transformers would only warn, and go on with random numbers in their place
        raise CannotTell("the WavLM encoder was not loaded completely")
    model = model.to(device).eval()

    def embed(samples, rate):
        samples = Resample(orig_freq=rate, new_freq=ENCODER_RATE)(torch.tensor(np.asarray(samples, dtype=np.float32)))
        inputs = extractor(samples.numpy(), sampling_rate=ENCODER_RATE, return_tensors="pt")
        with torch.inference_mode():
            return model(inputs.input_values.to(device)).embeddings.squeeze(0).cpu().tolist()
    return embed


# The two models

class Speaker:
    """One Toucan reader that speaks with either of two models: only the text-to-spectrogram part is exchanged."""

    def __init__(self, tts, phonemize, models):
        self.tts, self.phonemize, self.models = tts, phonemize, models

    def speak(self, model, embedding, sentence, seed):
        """(samples, rate) of the sentence, read by this model with the voice of this ECAPA embedding."""
        import torch

        from quenya_tts.read import synthesize
        self.tts.phone2mel = self.models[model]
        self.tts.set_utterance_embedding(embedding=torch.tensor(embedding, dtype=torch.float32))
        # Toucan draws the noise it starts a spectrogram from with torch's generator (Modules/ToucanTTS/
        # flow_matching.py) and sets no seed. The same seed gives both models the same numbers; they fall on the
        # same places only while both predict the same length.
        torch.manual_seed(seed)
        # no lead-in: it would be spoken twice. No watermark: the audio only goes to the encoders, and is never saved.
        return synthesize(self.tts, self.phonemize(sentence), lead_seconds=0, watermark=False)


def load_models(quenya_path, device="cpu"):
    """A Speaker with the pretrained model and the Quenya model at quenya_path."""
    from quenya_tts.read import load_reader
    quenya_path = os.path.abspath(quenya_path)
    setup_toucan()
    place_ecapa()  # first: Toucan's interface loads this encoder as well
    tts, phonemize = load_reader(device=device)  # without a model: the pretrained one, at its fixed version
    import torch
    from Modules.ToucanTTS.InferenceToucanTTS import ToucanTTS

    # as ToucanTTSInterface.__init__ does it
    checkpoint = torch.load(quenya_path, map_location="cpu")
    quenya = ToucanTTS(weights=checkpoint["model"], config=checkpoint["config"])
    with torch.no_grad():
        quenya.store_inverse_all()
    quenya = quenya.to(torch.device(device)).eval()
    return Speaker(tts, phonemize, dict(zip(MODELS, (tts.phone2mel, quenya))))


# The recordings

def read_clip(path):
    """(samples, rate) of a recording, as one channel."""
    import soundfile
    samples, rate = soundfile.read(path, dtype="float32", always_2d=True)
    return samples.mean(axis=1), rate


def clips(paths, root):
    """{path below root: Clip} of one person's recordings, as run_test takes them. Only the headers are read here."""
    import soundfile
    found = {}
    for path in paths:
        name = os.path.relpath(path, root).replace(os.sep, "/")
        found[name] = Clip(soundfile.info(path).duration, lambda path=path: read_clip(path))
    return found


class RemoteFile(io.RawIOBase):
    """
    A file on a web server, read piece by piece (HTTP range requests), so that zipfile can take single clips out of
    an archive of more than a gigabyte.
    """

    def __init__(self, address):
        super().__init__()
        self.address, self.position, self.size = address, 0, None
        self.size = self._get(0, 0)[1]

    def _get(self, first, last):
        """(bytes first to last, size of the whole file)"""
        request = urllib.request.Request(self.address, headers={"Range": f"bytes={first}-{last}"})
        for left in reversed(range(TRIES)):
            try:
                with urllib.request.urlopen(request, timeout=TIMEOUT) as answer:
                    if answer.status != 206:
                        # the server would send the whole archive
                        raise CannotTell("the server of the controls does not send parts of a file")
                    data = answer.read(last - first + 1)
                    size = int(answer.headers["Content-Range"].rpartition("/")[2])
                if len(data) != last - first + 1 or self.size not in (None, size):
                    raise OSError("an incomplete answer")
                return data, size
            except OSError:  # urllib's errors and time-outs are OSErrors too
                if not left:
                    raise
                time.sleep(TRIES - left)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence] + offset
        return self.position

    def readinto(self, buffer):
        last = min(self.position + len(buffer), self.size) - 1
        if last < self.position:
            return 0
        data, _ = self._get(self.position, last)
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


def fetch_controls(manifest, folder, open_archive=RemoteFile):
    """
    Fetches the controls' clips to folder, and nothing else of the corpus. manifest: quenya_tts.imitation.
    read_controls(). Returns {speaker: [paths]}. Raises CannotTell unless every clip in the list is there, with the
    content the list says. open_archive: opens an address as a file; for the tests.
    """
    problem = controls_problem(manifest)
    if problem:
        raise CannotTell(problem)
    # controls_problem has checked every name: they are plain, so they can be joined to a path
    paths, archives = {}, {}
    for entry in manifest["speakers"]:
        os.makedirs(os.path.join(folder, entry["speaker"]), exist_ok=True)
        for clip in entry["clips"]:
            path = os.path.join(folder, entry["speaker"], clip["file"])
            paths.setdefault(entry["speaker"], []).append(path)
            if not (os.path.isfile(path) and file_sha256(path) == clip["sha256"]):
                archives.setdefault(clip["archive"], []).append((clip, path))
    for archive, wanted in sorted(archives.items()):
        try:
            with io.BufferedReader(open_archive(CONTROLS_ADDRESS + archive), 1 << 18) as remote, \
                    zipfile.ZipFile(remote) as files:
                members = {}
                for member in files.infolist():
                    members.setdefault(member.filename.rpartition("/")[2], []).append(member)
                for clip, path in wanted:
                    found = members.get(clip["file"], [])
                    if len(found) != 1 or found[0].file_size > MAX_CLIP_BYTES:
                        raise CannotTell(f"a clip of the controls is not in {archive} as it should be")
                    content = files.read(found[0])
                    if hashlib.sha256(content).hexdigest() != clip["sha256"]:
                        raise CannotTell(f"a clip of the controls in {archive} is not the expected one")
                    with open(path, "wb") as f:
                        f.write(content)
        except CannotTell:
            raise
        except Exception as err:  # a network, an archive or a disk can fail in many ways, and none is a pass
            raise CannotTell(f"{archive} of the controls could not be read ({type(err).__name__})") from err
    return paths


def main():
    parser = argparse.ArgumentParser(description="Fetch what the imitation test needs, before a training.")
    parser.add_argument("folder", help="where the controls' clips go: on an encrypted disk that goes away with the "
                                       "machine, and never in a folder whose content is copied from it")
    args = parser.parse_args()
    try:
        controls = fetch_controls(read_controls(), args.folder)
        place_ecapa()
        place_encoder("wavlm", WAVLM_DIR)
    except (CannotTell, OSError) as err:
        parser.exit(1, f"The imitation test could not be done after this training: {err}.\n")
    print(f"Ready for the imitation test: the recordings of {len(controls)} outsiders and both speaker encoders.")


if __name__ == "__main__":
    main()
