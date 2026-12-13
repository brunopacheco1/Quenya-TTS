import sys
import types
import unittest
from unittest import mock

import numpy as np

from quenya_tts import toucan
from quenya_tts.read import load_reader, silence_lead


class SilenceLeadTest(unittest.TestCase):

    def test_mutes_lead_and_fades_in(self):
        wave = np.ones(1000, dtype=np.float32)
        out = silence_lead(wave, sr=1000, lead_frames=2, total_frames=10, fade_seconds=0.05)
        self.assertTrue(np.all(out[:150] == 0))
        self.assertTrue(np.all(np.diff(out[150:200]) > 0))
        self.assertTrue(np.all(out[200:] == 1))
        self.assertTrue(np.all(wave == 1))


class LoadReaderTest(unittest.TestCase):
    """load_reader with stand-ins for Toucan: which model files it hands to it."""

    def load(self, **arguments):
        built = {}

        class Interface:
            def __init__(self, **settings):
                built.update(settings)

            def set_utterance_embedding(self, speaker):
                built["speaker"] = speaker

        modules = {
            "InferenceInterfaces": types.ModuleType("InferenceInterfaces"),
            "InferenceInterfaces.ToucanTTSInterface": types.SimpleNamespace(ToucanTTSInterface=Interface),
            "Utility": types.ModuleType("Utility"),
            "Utility.storage_config": types.SimpleNamespace(MODEL_DIR="/models/"),
        }
        with mock.patch.dict(sys.modules, modules), \
                mock.patch.object(toucan, "setup_toucan", lambda: None), \
                mock.patch.object(toucan, "QuenyaPhonemizer", lambda device: "phonemizer"), \
                mock.patch.object(toucan, "toucan_file", lambda name, cache_dir: f"{cache_dir}pinned/{name}"):
            tts, phonemize = load_reader(**arguments)
        self.assertIsInstance(tts, Interface)
        self.assertEqual(phonemize, "phonemizer")
        return built

    def test_the_pretrained_model_and_the_vocoder_are_the_pinned_files(self):
        built = self.load()
        self.assertEqual(built["tts_model_path"], "/models/pinned/ToucanTTS.pt")
        self.assertEqual(built["vocoder_model_path"], "/models/pinned/Vocoder.pt")
        self.assertEqual(built["language"], toucan.PROXY_LANGUAGE)

    def test_a_named_model_is_used_with_the_pinned_vocoder(self):
        built = self.load(model="/runs/best.pt", speaker="/voice.wav")
        self.assertEqual(built["tts_model_path"], "/runs/best.pt")
        self.assertEqual(built["vocoder_model_path"], "/models/pinned/Vocoder.pt")
        self.assertEqual(built["speaker"], "/voice.wav")


if __name__ == "__main__":
    unittest.main()
