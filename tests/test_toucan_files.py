"""Tests for the model files quenya_tts fetches for Toucan: a fixed version, and a checksum for each."""

import hashlib
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

from quenya_tts import toucan


class ToucanFileTest(unittest.TestCase):

    def fetch(self, content, name="Vocoder.pt"):
        """toucan_file with a stand-in for the Hugging Face client that 'downloads' content. Returns (path, asked)."""
        asked = {}
        folder = tempfile.mkdtemp()
        self.addCleanup(lambda: [os.remove(os.path.join(folder, f)) for f in os.listdir(folder)] and os.rmdir(folder))

        def hf_hub_download(**arguments):
            asked.update(arguments)
            path = os.path.join(folder, arguments["filename"])
            with open(path, "wb") as f:
                f.write(content)
            return path

        with mock.patch.dict(sys.modules, {"huggingface_hub": types.SimpleNamespace(hf_hub_download=hf_hub_download)}):
            return toucan.toucan_file(name, "/models/"), asked

    def test_every_file_has_a_checksum_and_the_version_is_a_commit(self):
        self.assertEqual(sorted(toucan.TOUCAN_FILES), ["ToucanTTS.pt", "Vocoder.pt", "embedding_gan.pt"])
        for checksum in toucan.TOUCAN_FILES.values():
            self.assertRegex(checksum, r"^[0-9a-f]{64}$")
        self.assertRegex(toucan.TOUCAN_REVISION, r"^[0-9a-f]{40}$")

    def test_asks_for_the_fixed_version_and_takes_a_file_with_the_right_checksum(self):
        content = b"a model file"
        with mock.patch.dict(toucan.TOUCAN_FILES, {"Vocoder.pt": hashlib.sha256(content).hexdigest()}):
            path, asked = self.fetch(content)
        self.assertTrue(path.endswith("Vocoder.pt"))
        self.assertEqual(asked, {"cache_dir": "/models/", "repo_id": toucan.TOUCAN_REPO, "filename": "Vocoder.pt",
                                 "revision": toucan.TOUCAN_REVISION})

    def test_refuses_a_file_with_another_checksum(self):
        with self.assertRaises(SystemExit) as refused:
            self.fetch(b"something else")
        self.assertIn("not loading it", str(refused.exception))

    def test_refuses_a_name_that_is_not_listed(self):
        with self.assertRaises(KeyError):
            self.fetch(b"anything", name="Aligner.pt")


if __name__ == "__main__":
    unittest.main()
