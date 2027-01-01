"""Tests for the imitation check, quenya_tts.imitation and quenya_tts.imitation_toucan (no models and no audio needed)."""

import contextlib
import hashlib
import math
import os
import random
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from quenya_tts import imitation, imitation_toucan, publish
from quenya_tts.imitation import CheckFailed, Clip

NAN = math.nan
MODEL = "a" * 64


class ClipsTest(unittest.TestCase):

    CLIPS = {f"r{i // 10}/s{i:02}.wav": 3.0 + i % 5 for i in range(40)}

    def test_no_clip_is_used_twice_and_there_is_enough_speech(self):
        samples, voiceprint = imitation.split_clips(self.CLIPS)
        used = [*sum(samples, []), *voiceprint]
        self.assertEqual(len(used), len(set(used)))
        self.assertLessEqual(set(used), set(self.CLIPS))
        self.assertEqual(len(samples), 3)
        for sample in samples:
            self.assertGreaterEqual(sum(self.CLIPS[clip] for clip in sample), 10)
        self.assertGreaterEqual(sum(self.CLIPS[clip] for clip in voiceprint), 30)

    def test_the_same_choice_on_every_run_in_whatever_order_the_clips_come(self):
        clips = list(self.CLIPS.items())
        random.Random(3).shuffle(clips)
        self.assertEqual(imitation.split_clips(dict(clips)), imitation.split_clips(self.CLIPS))

    def test_too_short_and_too_long_clips_are_not_used(self):
        clips = {**self.CLIPS, **{f"short{i}.wav": 1.49 for i in range(40)}, **{f"long{i}.wav": 15.01 for i in range(40)}}
        self.assertEqual(imitation.split_clips(clips), imitation.split_clips(self.CLIPS))

    def test_too_little_speech_or_an_unknown_length_refuses(self):
        imitation.split_clips({f"{i}.wav": 5.0 for i in range(12)})  # 60 seconds are enough
        for clips in ({}, {f"{i}.wav": 5.0 for i in range(11)}, {**self.CLIPS, "x.wav": NAN},
                      {**self.CLIPS, "x.wav": None}):
            with self.assertRaises(CheckFailed):
                imitation.split_clips(clips)


class World:
    """
    Stand-ins for the models, the encoder and the volunteers. A voice is a direction, and the "audio" of a clip is that
    direction, which the encoder reads back. The models put some of the voice they are given into what they say; the
    Quenya model puts `leak` more of it when it is the voice of the last volunteer.
    """

    def __init__(self, leak=0.0):
        self.leak, self.said, self.read = leak, [], []
        self.voices = {f"{number}" * 16: [float(number == i) for i in range(6)] for number in range(5)}
        self.volunteers = {name: {f"{name}/r1/{i:02}.wav": Clip(5.0, lambda name=name, i=i: self.clip(name, i))
                                  for i in range(12)} for name in self.voices}

    def clip(self, name, number):
        self.read.append((name, number))
        return self.voices[name], 16000

    def speak(self, model, embedding, sentence, seed):
        self.said.append((model, tuple(embedding), sentence, seed))
        share = 0.5 + (self.leak if model == "quenya" and embedding == self.voices["4" * 16] else 0)
        return [*(share * x for x in embedding[:5]), math.sqrt(1 - share ** 2)], 24000

    def largest_gain(self, **changes):
        return imitation.largest_gain(**{"volunteers": self.volunteers, "speak": self.speak,
                                         "embed": lambda samples, rate: samples, "sentences": ["a", "b"], **changes})


class CheckTest(unittest.TestCase):

    def test_the_gain_is_the_new_model_minus_the_pretrained_one_for_whoever_gained_most(self):
        self.assertAlmostEqual(World().largest_gain(), 0)
        self.assertAlmostEqual(World(leak=0.3).largest_gain(), 0.3)
        self.assertAlmostEqual(World(leak=0.01).largest_gain(), 0.01)

    def test_both_models_read_the_same_from_every_sample_with_the_same_seeds(self):
        world = World()
        world.largest_gain()
        said = {model: [rest for one, *rest in world.said if one == model] for model in imitation.MODELS}
        self.assertEqual(said["pretrained"], said["quenya"])
        self.assertEqual(len(said["quenya"]), 5 * 3 * 2)
        self.assertEqual({(sentence, seed) for _, sentence, seed in said["quenya"]}, {("a", 1000), ("b", 1001)})
        self.assertEqual(len(world.read), len(set(world.read)), "no clip is used twice")

    def test_nobody_is_compared_with_another_volunteer(self):
        world, compared = World(), []
        with mock.patch.object(imitation, "cosine", lambda said, own: compared.append((said, own)) or 0.5):
            world.largest_gain()
        self.assertEqual(len(compared), 5 * 3 * 2 * 2)
        for said, own in compared:
            # what a model said with someone's voice, and the recordings of the same person
            self.assertEqual([x > 0 for x in said[:5]], [x > 0 for x in own[:5]])

    def test_what_is_missing_silent_or_not_a_number_is_never_a_gain(self):
        world = World()
        first = next(iter(world.volunteers))
        short = {**world.volunteers, first: dict(list(world.volunteers[first].items())[:11])}
        silent = {**world.volunteers, first: {name: Clip(5.0, lambda: ([0.0] * 6, 16000))
                                              for name in world.volunteers[first]}}
        for changes, said in (({"volunteers": {}}, "missing"), ({"volunteers": short}, "too little speech"),
                              ({"volunteers": silent}, "silent"), ({"sentences": []}, None),
                              *(({"speak": lambda *_, audio=audio: (audio, 24000)}, "silent")
                                for audio in ([], [0.0005] * 6, [1.0, NAN, 1.0], [NAN], [math.inf] * 6)),
                              *(({"embed": lambda samples, rate, vector=vector: vector}, None)
                                for vector in ([], [0.0] * 6, [NAN] * 6, [1.0, NAN], [math.inf] * 6, None))):
            with self.subTest(changes=changes), self.assertRaisesRegex(Exception, said or ""):
                world.largest_gain(**changes)

    def test_embeddings_of_different_sizes_are_not_compared(self):
        self.assertAlmostEqual(imitation.cosine([1, 0], [3, 3]), math.sqrt(0.5))
        with self.assertRaises(CheckFailed):
            imitation.cosine([1, 0], [1, 0, 0])

    def test_what_is_said_about_an_error_does_not_hold_its_text(self):
        try:
            open("/nowhere/0123456789abcdef/r1/s01.wav")
        except OSError as err:
            self.assertRegex(imitation.error_reason(err), r"^an error stopped it: FileNotFoundError in test_imitation\.py, line \d+$")


class ReadingTest(unittest.TestCase):
    """problems: what a voice.json must hold."""

    def problems(self, **changes):
        block = {**imitation.record(0.15, 5, 6, MODEL), **changes}
        return imitation.problems({"volunteers": 5, "imitation_check": block}, 6, MODEL)

    def test_numbers_only_and_exactly_these(self):
        self.assertEqual(imitation.record(0.01, 5, 6, MODEL), {
            "limit": 0.15, "largest_gain": 0.01, "volunteers": 5, "samples": 3, "sentences": 6,
            "encoder": "speechbrain/spkrec-ecapa-voxceleb@0f99f2d0ebe89ac095bcc5903c4dd8f72b367286",
            "pretrained_sha256": "b36d5d79669ef2b36b1edbf6196132ba95c9e6b03c799d679191e259fe561a59", "model_sha256": MODEL})

    def test_a_gain_up_to_the_limit_passes_and_nothing_else_does(self):
        for gained in (0.15, 0, -0.3):
            self.assertEqual(self.problems(largest_gain=gained), [])
        for gained in (0.1501, 1, -2.1, NAN, math.inf, -math.inf, None, True, "0.1", [0.1]):
            with self.subTest(gained=gained):
                self.assertEqual(self.problems(largest_gain=gained), ["it did not pass the imitation check"])
        self.assertEqual(self.problems(reason="odd"), ["it did not pass the imitation check"])

    def test_another_model_group_or_setting_refuses(self):
        self.assertEqual(self.problems(model_sha256="b" * 64), ["its imitation check was of another model file"])
        self.assertEqual(self.problems(volunteers=4), ["its imitation check was of another number of volunteers"])
        for changes in ({"limit": 0.5}, {"samples": 1}, {"sentences": 1}, {"encoder": "another"},
                        {"pretrained_sha256": "b" * 64}, {"volunteer": "someone"}):
            with self.subTest(changes=changes):
                self.assertIn("other settings", *self.problems(**changes))

    def test_a_missing_result_or_field_refuses(self):
        for block in (None, [], "passed"):
            self.assertEqual(imitation.problems({"volunteers": 5, "imitation_check": block}, 6, MODEL),
                             ["it has no result of the imitation check"])
        whole = imitation.record(0.01, 5, 6, MODEL)
        for name in whole:
            with self.subTest(name=name):
                block = {key: value for key, value in whole.items() if key != name}
                self.assertEqual(len(imitation.problems({"volunteers": 5, "imitation_check": block}, 6, MODEL)), 1)


class ImportTest(unittest.TestCase):

    def test_no_numpy_and_no_model_code_is_loaded_on_import(self):
        code = ("import sys; from quenya_tts import imitation, imitation_toucan, publish; "
                "print([name for name in ('numpy', 'torch', 'speechbrain', 'soundfile', 'huggingface_hub') "
                "if name in sys.modules])")
        done = subprocess.run([sys.executable, "-c", code], cwd=publish.REPO_DIR, capture_output=True, text=True)
        self.assertEqual((done.stdout.strip(), done.returncode), ("[]", 0), done.stderr)


class ModelsTest(unittest.TestCase):
    """load_models and Speaker, with stand-ins for Toucan and torch: which model speaks, with which voice and noise."""

    def test_each_model_speaks_in_its_own_role_with_the_voice_and_the_seed_it_is_given(self):
        steps = []

        class Model:
            def __init__(self, weights, config):
                self.name = f"{weights} {config}"

            def store_inverse_all(self):
                steps.append("inverse")

            def to(self, device):
                return self

            def eval(self):
                return self
        reader = types.SimpleNamespace(phone2mel=Model("the", "pretrained one"),
                                       set_utterance_embedding=lambda embedding: steps.append(embedding))

        def load_reader(device):  # naming a model here would be an error: the pretrained one is the default
            steps.append("reader")
            return reader, str.upper

        def synthesize(tts, phones, **options):
            steps.append((tts.phone2mel.name, phones, options))
            return "audio", 24000
        torch = types.SimpleNamespace(
            load=lambda path, map_location: {"model": f"weights of {path}", "config": "c"}, no_grad=contextlib.nullcontext,
            device=str, float32="float32", tensor=lambda values, dtype: values,
            manual_seed=lambda seed: steps.append(seed))
        modules = {"torch": torch, "Modules": types.ModuleType("Modules"),
                   "Modules.ToucanTTS": types.ModuleType("Modules.ToucanTTS"),
                   "Modules.ToucanTTS.InferenceToucanTTS": types.SimpleNamespace(ToucanTTS=Model)}
        with mock.patch.dict(sys.modules, modules), \
                mock.patch.multiple(imitation_toucan, setup_toucan=lambda: None,
                                    place_encoder=lambda: steps.append("encoder")), \
                mock.patch.multiple("quenya_tts.read", load_reader=load_reader, synthesize=synthesize):
            speaker = imitation_toucan.load_models("/work/new.pt")
            self.assertEqual(steps, ["encoder", "reader", "inverse"], "the pinned encoder is there before Toucan loads it")
            options = {"lead_seconds": 0, "watermark": False}
            for model, name, voice, seed in (("pretrained", "the pretrained one", [1.0], 7),
                                             ("quenya", "weights of /work/new.pt c", [2.0], 8),
                                             ("pretrained", "the pretrained one", [3.0], 9)):
                steps.clear()
                self.assertEqual(speaker.speak(model, voice, "aiya", seed), ("audio", 24000))
                self.assertEqual(steps, [voice, seed, (name, "AIYA", options)])


class EncoderFilesTest(unittest.TestCase):
    """python -m quenya_tts.imitation_toucan: the pinned encoder is in its place before the hours of training."""

    FILES = {"label_encoder.txt": hashlib.sha256(b"weights").hexdigest()}

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cached = os.path.join(temporary.name, "cached")
        self.folder = os.path.join(temporary.name, "encoder")

    def place(self, content):
        """Runs the command with a stand-in for the Hugging Face client. Returns (what it was asked for, exit)."""
        asked = []

        def hf_hub_download(**arguments):
            asked.append((arguments["repo_id"], arguments["revision"], arguments["filename"]))
            if content is None:
                raise OSError("no network")
            with open(self.cached, "wb") as f:
                f.write(content)
            return self.cached
        with mock.patch.dict(sys.modules, {"huggingface_hub": types.SimpleNamespace(hf_hub_download=hf_hub_download)}), \
                mock.patch.multiple(imitation_toucan, ENCODER_FILES=self.FILES, ENCODER_DIR=self.folder), \
                mock.patch("builtins.print"):
            try:
                imitation_toucan.main()
            except SystemExit as stop:
                return asked, stop.code
        return asked, None

    def test_places_the_fixed_version_once_and_replaces_any_other_file(self):
        pinned = [("speechbrain/spkrec-ecapa-voxceleb", "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286", "label_encoder.txt")]
        self.assertEqual(self.place(b"weights"), (pinned, None))
        self.assertEqual(sorted(os.listdir(self.folder)), ["custom.py", "label_encoder.ckpt"])
        self.assertEqual(self.place(b"weights"), ([], None))
        for name in ("label_encoder.ckpt", "custom.py"):
            with open(os.path.join(self.folder, name), "wb") as f:
                f.write(b"changed")
        self.assertEqual(self.place(b"weights"), (pinned, None))
        self.assertEqual(os.path.getsize(os.path.join(self.folder, "custom.py")), 0, "no code of the model's own")

    def test_a_file_that_is_not_the_expected_one_or_does_not_come_stops_the_run(self):
        for content, said in ((b"other weights", "not the expected file"), (None, "no network")):
            _, code = self.place(content)
            self.assertIn("could not be done after this training", code)
            self.assertIn(said, code)
            self.assertEqual(os.listdir(self.folder), [])


if __name__ == "__main__":
    unittest.main()
