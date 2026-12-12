"""Tests for the checks quenya_tts.train makes before it starts (no torch needed)."""

import datetime
import json
import os
import tempfile
import unittest
from unittest import mock

from quenya_tts import train
from quenya_tts.train import check_corpora, gate_recordings, write_training_info

UTC = datetime.timezone.utc
NOW = datetime.datetime(2026, 12, 3, 12, 0, tzinfo=UTC)


class CheckCorporaTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patch = mock.patch.dict(os.environ, {"QUENYA_CORPORA_DIR": self.tmp.name})
        patch.start()
        self.addCleanup(patch.stop)
        self.gate = os.path.join(self.tmp.name, "Volunteers", "training-allowed.json")

    def mark(self, at, **extra):
        os.makedirs(os.path.dirname(self.gate), exist_ok=True)
        with open(self.gate, "w", encoding="utf8") as f:
            json.dump({"at": at, "accepted_minutes": 61.0, **extra}, f)

    def test_the_recordings_of_the_gated_download_are_noted_with_the_model(self):
        self.assertIsNone(gate_recordings(["Glaemscrafu"]), "other corpora have none")
        self.assertEqual(gate_recordings(["Volunteers"]), [], "no mark, no recordings")
        self.mark("2026-12-03T11:00:00+00:00", recordings=["v01234567_r1", "v89abcdef_r2"])
        first = gate_recordings(["Volunteers", "Glaemscrafu"])
        self.assertEqual(first, ["v01234567_r1", "v89abcdef_r2"])

        model = os.path.join(self.tmp.name, "model")
        os.makedirs(model)
        write_training_info(model, ["Volunteers"], True, first)
        # resumed after another download: the model has heard the recordings of both
        write_training_info(model, ["Volunteers"], True, ["v89abcdef_r2", "vfedcba98_r3"])
        write_training_info(model, ["Glaemscrafu"], False, None)
        with open(os.path.join(model, "training.json"), encoding="utf8") as f:
            info = json.load(f)
        self.assertEqual(info["volunteer_recordings"], ["v01234567_r1", "v89abcdef_r2", "vfedcba98_r3"])
        self.assertEqual(info["corpora"], ["Glaemscrafu", "Volunteers"])
        self.assertFalse(info["public"])
        self.assertEqual(len(info["runs"]), 3)

    def test_other_corpora_need_no_mark(self):
        self.assertIsNone(check_corpora(["Glaemscrafu"], now=NOW))
        self.assertIsNone(check_corpora(["Atanquesta", "Glaemscrafu"], wandb=True, now=NOW))

    def test_the_volunteers_corpus_needs_a_recent_mark_of_a_gated_download(self):
        self.assertIn("download --for-training", check_corpora(["Volunteers"], now=NOW))
        self.mark("2026-12-02T13:00:00+00:00")  # 23 hours before
        self.assertIsNone(check_corpora(["Volunteers"], now=NOW))
        self.assertIsNone(check_corpora(["Volunteers", "Glaemscrafu"], now=NOW))
        self.mark("2026-12-02T11:00:00+00:00")  # 25 hours before: the site's notice says a day at most
        self.assertIn("older than 24 hours", check_corpora(["Volunteers"], now=NOW))

    def test_an_unreadable_mark_is_refused(self):
        os.makedirs(os.path.dirname(self.gate))
        with open(self.gate, "w", encoding="utf8") as f:
            f.write("not json")
        self.assertIn("no readable mark", check_corpora(["Volunteers"], now=NOW))

    def test_reads_when_the_gated_download_was_made(self):
        from quenya_tts.train import gate_time
        self.assertIsNone(gate_time(["Glaemscrafu"]))
        self.assertIsNone(gate_time(["Volunteers"]), "no mark")
        self.mark("2026-12-03T11:00:00+00:00")
        self.assertEqual(gate_time(["Volunteers"]), "2026-12-03T11:00:00+00:00")

    def test_refuses_wandb_with_the_volunteers_corpus(self):
        self.mark("2026-12-03T11:00:00+00:00")
        self.assertIn("outside service", check_corpora(["Volunteers"], wandb=True, now=NOW))


class WhatTheModelHeardTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def folder(self, name, info=None):
        path = os.path.join(self.tmp.name, name)
        os.makedirs(path)
        if info is not None:
            with open(os.path.join(path, "training.json"), "w", encoding="utf8") as f:
                json.dump(info, f)
        return path

    def test_a_training_that_starts_from_a_checkpoint_takes_over_what_it_heard(self):
        from quenya_tts.train import base_info
        earlier = {"corpora": ["Volunteers"], "public": True, "runs": [{"started_at": "2026-12-01T10:00:00+0000", "corpora": ["Volunteers"]}],
                   "volunteer_recordings": ["vaaaaaaaa_r1", "vbbbbbbbb_r1"], "volunteer_seconds": {"vaaaaaaaa": 300.0, "vbbbbbbbb": 200.0}}
        base_dir = self.folder("kept", earlier)
        base, problem = base_info(os.path.join(base_dir, "best.pt"))
        self.assertIsNone(problem)
        # A is left out of the new download: the new model still learned from A, through the checkpoint
        model = self.folder("model")
        write_training_info(model, ["Volunteers"], True, ["vbbbbbbbb_r1"], {"vbbbbbbbb": 250.0}, base)
        with open(os.path.join(model, "training.json"), encoding="utf8") as f:
            info = json.load(f)
        self.assertEqual(info["volunteer_recordings"], ["vaaaaaaaa_r1", "vbbbbbbbb_r1"])
        self.assertEqual(info["volunteer_seconds"], {"vaaaaaaaa": 300.0, "vbbbbbbbb": 250.0})
        self.assertEqual([run["started_at"] for run in info["runs"]][0], "2026-12-01T10:00:00+0000", "the first run is the checkpoint's")
        self.assertEqual(len(info["runs"]), 2)
        # an experimental checkpoint makes an experimental model, whatever the new corpora
        experimental = self.folder("thesis", {"corpora": ["Atanquesta"], "public": False, "runs": []})
        other = self.folder("other")
        write_training_info(other, ["Volunteers"], True, [], {}, base_info(os.path.join(experimental, "best.pt"))[0])
        with open(os.path.join(other, "training.json"), encoding="utf8") as f:
            info = json.load(f)
        self.assertFalse(info["public"])
        self.assertEqual(info["corpora"], ["Atanquesta", "Volunteers"])

    def test_a_checkpoint_from_before_recordings_were_noted_is_refused(self):
        from quenya_tts.train import base_info
        # the training.json an earlier version of train.py wrote: the corpus, but not whose recordings
        old = self.folder("old", {"corpora": ["Volunteers"], "public": True, "runs": [{"started_at": "2026-11-01T10:00:00+0000"}]})
        info, problem = base_info(os.path.join(old, "best.pt"))
        self.assertIsNone(info)
        self.assertIn("unknown whose voices that checkpoint holds", problem)
        # a checkpoint that never heard a volunteer needs no list
        thesis = self.folder("thesis2", {"corpora": ["Glaemscrafu"], "public": False, "runs": []})
        self.assertIsNone(base_info(os.path.join(thesis, "best.pt"))[1])

    def test_a_model_folder_whose_own_note_cannot_be_built_on_is_refused(self):
        # train.py --resume, or a second training in the same folder, takes over the folder's training.json
        self.assertIsNone(train.folder_problem(os.path.join(self.tmp.name, "not-there")))
        self.assertIsNone(train.folder_problem(self.folder("empty")))
        self.assertIsNone(train.folder_problem(self.folder("new", {"corpora": ["Volunteers"], "public": True, "runs": [],
                                                                    "volunteer_recordings": ["vaaaaaaaa_r1"]})))
        self.assertIsNone(train.folder_problem(self.folder("thesis", {"corpora": ["Glaemscrafu"], "public": False, "runs": []})))
        old = self.folder("old", {"corpora": ["Volunteers"], "public": True, "runs": [{"started_at": "2026-10-01T10:00:00+0000"}]})
        self.assertIn("from before trainings noted which volunteer recordings they used", train.folder_problem(old))
        self.assertIn("--model_dir", train.folder_problem(old))
        broken = self.folder("broken")
        with open(os.path.join(broken, "training.json"), "w", encoding="utf8") as f:
            f.write("{not json")
        self.assertIn("cannot be read", train.folder_problem(broken))
        self.assertIn("cannot be read", train.folder_problem(self.folder("list", {"corpora": "Volunteers"})))
        unnoted = self.folder("unnoted")
        open(os.path.join(unnoted, "best.pt"), "w").close()
        self.assertIn("holds checkpoints but no training.json", train.folder_problem(unnoted))
        # the committed format would otherwise become a list that looks complete
        train.write_training_info(old, ["Volunteers"], True, ["vbbbbbbbb_r1"], {"vbbbbbbb": 3.0})
        with open(os.path.join(old, "training.json"), encoding="utf8") as f:
            self.assertEqual(json.load(f)["volunteer_recordings"], ["vbbbbbbbb_r1"], "which is why main() asks first")

    def test_each_run_notes_when_its_recordings_were_fetched(self):
        model = self.folder("dated")
        write_training_info(model, ["Volunteers"], True, ["vaaaaaaaa_r1"], {"vaaaaaaaa": 10.0}, None, "2026-12-12T09:00:00+00:00")
        write_training_info(model, ["Glaemscrafu"], False)
        with open(os.path.join(model, "training.json"), encoding="utf8") as f:
            runs = json.load(f)["runs"]
        self.assertEqual(runs[0]["downloaded_at"], "2026-12-12T09:00:00+00:00")
        self.assertNotIn("downloaded_at", runs[1])

    def test_a_checkpoint_that_does_not_say_what_it_heard_is_refused(self):
        from quenya_tts.train import base_info
        info, problem = base_info(os.path.join(self.folder("bare"), "best.pt"))
        self.assertIsNone(info)
        self.assertIn("unknown what that checkpoint was trained on", problem)
        broken = self.folder("broken")
        with open(os.path.join(broken, "training.json"), "w") as f:
            f.write("[]")
        self.assertIsNotNone(base_info(os.path.join(broken, "best.pt"))[1])

    def test_counts_the_speech_of_each_volunteer_that_is_really_in_the_corpus(self):
        import wave
        from quenya_tts.train import volunteer_seconds
        corpus = self.folder("corpus")

        def clip(name, seconds):
            path = os.path.join(corpus, name)
            with wave.open(path, "wb") as f:
                f.setnchannels(1)
                f.setsampwidth(2)
                f.setframerate(16000)
                f.writeframes(b"\0\0" * int(seconds * 16000))
            return path
        transcripts = {clip("vaaaaaaaa_r1_s01_001.wav", 2): "x", clip("vaaaaaaaa_r2_s01_001.wav", 3): "x",
                       clip("vbbbbbbbb_r1_s01_001.wav", 1.5): "x", os.path.join(corpus, "vcccccccc_r1_s01_001.wav"): "missing"}
        self.assertEqual(volunteer_seconds(transcripts), {"vaaaaaaaa": 5.0, "vbbbbbbbb": 1.5})

if __name__ == "__main__":
    unittest.main()
