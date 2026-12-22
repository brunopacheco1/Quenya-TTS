"""Tests for the file handling of quenya_tts.prepare_corpus (no audio packages needed)."""

import io
import os
import tempfile
import unittest
from unittest import mock

from quenya_tts import prepare_corpus
from quenya_tts.prepare_corpus import (clip_name, copy_gate, download_problem, pair_files, pair_script, read_lines,
                                      read_script, write_transcript)


class PairFilesTest(unittest.TestCase):

    def test_pairs_recordings_with_texts_of_the_same_name(self):
        with tempfile.TemporaryDirectory() as audio, tempfile.TemporaryDirectory() as texts:
            for name in ("namarie.mp3", "markirya.wav", "notext.mp3", "cover.jpg"):
                open(os.path.join(audio, name), "w").close()
            for name in ("namarie.txt", "markirya.txt", "noaudio.txt"):
                open(os.path.join(texts, name), "w").close()
            pairs = pair_files(audio, texts)
        self.assertEqual([stem for stem, _, _ in pairs], ["markirya", "namarie"])
        self.assertTrue(pairs[1][1].endswith("namarie.mp3"))
        self.assertTrue(pairs[1][2].endswith("namarie.txt"))


class ScriptTest(unittest.TestCase):

    def test_pairs_recordings_named_by_line_id(self):
        with tempfile.TemporaryDirectory() as folder:
            script_path = os.path.join(folder, "script.tsv")
            with open(script_path, "w", encoding="utf8") as f:
                f.write("id\ttext\tsource\tgloss\ns01_001\tAlla!\tbook:1/1.1\t\ns01_002\tMára.\tbook:1/1.2\t\n")
            script = read_script(script_path)
            self.assertEqual(script, {"s01_001": "Alla!", "s01_002": "Mára."})
            audio = os.path.join(folder, "audio")
            os.mkdir(audio)
            for name in ("s01_002.wav", "s01_001.flac", "s09_999.wav", "notes.txt"):
                open(os.path.join(audio, name), "w").close()
            pairs = pair_script(audio, script)
        self.assertEqual([(line_id, text) for line_id, _, text in pairs], [("s01_001", "Alla!"), ("s01_002", "Mára.")])
        self.assertTrue(pairs[0][1].endswith("s01_001.flac"))


class TranscriptTest(unittest.TestCase):

    def test_round_trip_with_blank_lines_skipped(self):
        with tempfile.TemporaryDirectory() as folder:
            text = os.path.join(folder, "namarie.txt")
            with open(text, "w", encoding="utf8") as f:
                f.write("Ai! laurië lantar lassi súrinen,\n\n  yéni únótimë ve rámar aldaron!  \n")
            lines = read_lines(text)
            self.assertEqual(lines, ["Ai! laurië lantar lassi súrinen,", "yéni únótimë ve rámar aldaron!"])

            transcript = os.path.join(folder, "transcript.txt")
            write_transcript(transcript, [(clip_name("namarie", n), line) for n, line in enumerate(lines, 1)])
            with open(transcript, encoding="utf8") as f:
                self.assertEqual(f.read().splitlines(),
                                 ["namarie_01.wav|Ai! laurië lantar lassi súrinen,",
                                  "namarie_02.wav|yéni únótimë ve rámar aldaron!"])


class GateTest(unittest.TestCase):

    def test_copies_the_mark_of_a_gated_download_into_the_volunteers_corpus_only(self):
        with tempfile.TemporaryDirectory() as folder:
            gate = os.path.join(folder, "training-allowed.json")
            with open(gate, "w", encoding="utf8") as f:
                f.write('{"at": "2026-12-01T00:00:00+00:00", "accepted_minutes": 61.0}')
            root = os.path.join(folder, "Volunteers")
            os.mkdir(root)
            self.assertEqual(copy_gate(gate, "Volunteers", root), os.path.join(root, "training-allowed.json"))
            with open(os.path.join(root, "training-allowed.json"), encoding="utf8") as f:
                self.assertIn("61.0", f.read())
            other = os.path.join(folder, "Glaemscrafu")
            os.mkdir(other)
            self.assertIsNone(copy_gate(gate, "Glaemscrafu", other))
            self.assertIsNone(copy_gate(None, "Volunteers", root))
            self.assertEqual(os.listdir(other), [])


class VolunteersOnlyTest(unittest.TestCase):

    def test_a_recording_from_the_site_only_goes_into_the_volunteers_corpus(self):
        with tempfile.TemporaryDirectory() as audio:
            self.assertIsNone(download_problem(audio, "Glaemscrafu"), "any other folder goes where it is told")
            self.assertIn("only a volunteer's recording", download_problem(audio, "Volunteers"))
            self.assertIn("is not a corpus name", download_problem(audio, "Volunteers/"))
            open(os.path.join(audio, "recording.json"), "w").close()  # written by quenya_tts.volunteers download
            self.assertIsNone(download_problem(audio, "Volunteers"))
            self.assertIn("can only go into the corpus", download_problem(audio, "Mine"))

    def test_a_refusal_writes_nothing(self):
        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as audio, tempfile.TemporaryDirectory() as corpora, \
                mock.patch.dict(os.environ, {"QUENYA_CORPORA_DIR": corpora}), mock.patch("sys.stderr", stderr), \
                mock.patch("sys.argv", ["prepare_corpus", "--audio", audio, "--texts", audio, "--name", "Volunteers"]):
            with self.assertRaises(SystemExit):
                prepare_corpus.main()
            self.assertEqual(os.listdir(corpora), [])
        self.assertIn("only a volunteer's recording", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
