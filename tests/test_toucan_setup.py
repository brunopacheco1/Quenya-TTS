"""Tests for quenya_tts.toucan.setup_toucan: Toucan is not loaded in a process that holds the storage's keys."""

import os
import tempfile
import unittest
from unittest import mock

from quenya_tts import toucan


class StorageKeysTest(unittest.TestCase):

    def test_names_the_secret_settings_that_are_set(self):
        with mock.patch.dict(os.environ, {"STORAGE_KEY": "k", "STORAGE_ENDPOINT": "https://storage.example.org"}, clear=True):
            self.assertEqual(toucan.storage_secrets_set(), ["STORAGE_KEY"])
        with mock.patch.dict(os.environ, {"STORAGE_KEY": "", "STORAGE_REGION": "somewhere"}, clear=True):
            self.assertEqual(toucan.storage_secrets_set(), [], "an empty setting is no key, and the others open nothing")

    def test_setup_refuses_where_a_key_is_set(self):
        for held in ({"STORAGE_KEY": "k"}, {"STORAGE_SECRET_ACCESS_KEY": "s"},
                     {"STORAGE_KEY": "k", "STORAGE_SECRET_ACCESS_KEY": "s"}):
            with mock.patch.dict(os.environ, held, clear=True), self.assertRaises(SystemExit) as refused:
                toucan.setup_toucan()
            self.assertIn("not loaded next to the keys of the storage", str(refused.exception))
            for name in held:
                self.assertIn(name, str(refused.exception))

    def test_without_the_keys_setup_goes_on_to_look_for_toucan(self):
        with tempfile.TemporaryDirectory() as empty, mock.patch.object(toucan, "TOUCAN_DIR", empty), \
                mock.patch.dict(os.environ, {"STORAGE_ENDPOINT": "https://storage.example.org"}, clear=True), \
                self.assertRaises(SystemExit) as stopped:
            toucan.setup_toucan()
        self.assertIn("IMS-Toucan not found", str(stopped.exception))


if __name__ == "__main__":
    unittest.main()
