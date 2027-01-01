"""Tests for the checks quenya_tts.train makes before it starts (no torch needed)."""

import datetime
import io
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
            json.dump({"at": at, "accepted_minutes": 61.0, "series": "s1",
                       "series_starts_at": "2026-12-01T00:00:00.000+00:00", **extra}, f)

    def test_the_recordings_of_the_gated_download_are_noted_with_the_model(self):
        self.assertIsNone(gate_recordings(["Glaemscrafu"]), "other corpora have none")
        self.assertEqual(gate_recordings(["Volunteers"]), [], "no mark, no recordings")
        self.mark("2026-12-03T11:00:00+00:00", recordings=["v01234567_r1", "v89abcdef_r2"])
        first = gate_recordings(["Volunteers", "Glaemscrafu"])
        self.assertEqual(first, ["v01234567_r1", "v89abcdef_r2"])
        self.assertIsNone(train.gate_volunteers(["Glaemscrafu"]), "other corpora have none")
        self.assertEqual(train.gate_volunteers(["Volunteers"]), [], "a mark from before the ids were noted")
        self.mark("2026-12-03T11:00:00+00:00", volunteer_ids=["0123456789abcdef"])
        self.assertEqual(train.gate_volunteers(["Volunteers"]), ["0123456789abcdef"])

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
        self.mark("2026-12-02T11:00:00+00:00")  # 25 hours before: the site's notice says a day at most
        self.assertIn("older than 24 hours", check_corpora(["Volunteers"], now=NOW))

    def test_the_mark_must_name_a_series_that_could_start_before_the_download(self):
        at = "2026-12-03T11:00:00+00:00"
        self.mark(at)
        self.assertIsNone(check_corpora(["Volunteers"], now=NOW))
        self.assertEqual(train.gate_series(["Volunteers"]), "s1")
        self.assertIsNone(train.gate_series(["Glaemscrafu"]))
        for wrong in ({"series": None}, {"series": ""}, {"series": 1}, {"series_starts_at": None}, {"series_starts_at": "soon"},
                      {"series_starts_at": "2026-12-03T11:00:01Z"}, {"series_starts_at": "2026-12-03"},
                      {"series_starts_at": "2026-12-03T10:59:59"}, {"series_starts_at": 5}):
            self.mark(at, **wrong)
            self.assertIn("names no series of trainings", check_corpora(["Volunteers"], now=NOW) or "", wrong)
        with open(self.gate, "w", encoding="utf8") as f:
            json.dump({"at": at}, f)  # a mark without a series
        self.assertIn("announced to the volunteers", check_corpora(["Volunteers"], now=NOW))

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

    def test_refuses_the_volunteers_corpus_together_with_any_other_corpus(self):
        # the volunteers consented to training so that a model can be published, and such a model never is
        self.mark("2026-12-03T11:00:00+00:00")
        for corpora in (["Volunteers", "Glaemscrafu"], ["Atanquesta", "Volunteers"],
                        ["Volunteers", "Atanquesta", "Glaemscrafu"], ["Volunteers", "Mine"]):
            refused = check_corpora(corpora, now=NOW)
            self.assertIn("never trained together", refused)
            self.assertIn("consented to training so that a model can be published later", refused)
        self.assertIsNone(check_corpora(["Volunteers"], now=NOW))
        self.assertIsNone(check_corpora(["Atanquesta", "Glaemscrafu"], now=NOW), "the thesis corpora alone stay allowed")

    def test_a_corpus_is_named_by_its_folder_name_only(self):
        self.mark("2026-12-03T11:00:00+00:00")
        os.makedirs(os.path.join(self.tmp.name, "Atanquesta"))
        for name in ("Volunteers/", "./Volunteers", os.path.join(self.tmp.name, "Volunteers"), "", ".", ".."):
            self.assertIn("is not a corpus name", check_corpora([name, "Atanquesta"], now=NOW))
        self.assertIn("under another name", check_corpora(["volunteers", "Atanquesta"], now=NOW))
        os.symlink(os.path.join(self.tmp.name, "Volunteers"), os.path.join(self.tmp.name, "Mine"))
        self.assertIn("under another name", check_corpora(["Mine", "Atanquesta"], now=NOW))
        self.assertIsNone(check_corpora(["Atanquesta"], now=NOW))

    def test_refuses_wandb_with_the_volunteers_corpus(self):
        self.mark("2026-12-03T11:00:00+00:00")
        self.assertIn("outside service", check_corpora(["Volunteers"], wandb=True, now=NOW))


class NoReleaseTest(unittest.TestCase):
    """A training for a test leaves a mark that nothing takes away."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def info(self, folder, **options):
        """Notes one more training in this folder, and returns what its training.json says then."""
        path = os.path.join(self.tmp.name, folder)
        os.makedirs(path, exist_ok=True)
        write_training_info(path, ["Volunteers"], True, ["vaaaaaaaa_r1"], {"vaaaaaaaa": 60.0}, **options)
        return train.read_info(path)

    def test_the_mark_is_written_and_stays(self):
        self.assertNotIn("never_publish", self.info("normal"))
        test = self.info("test", no_release=True)
        self.assertIs(test["never_publish"], True)
        self.assertIs(self.info("test")["never_publish"], True, "a later training in that folder keeps it")
        self.assertIs(self.info("from-the-test", base=test)["never_publish"], True, "and so does one from its checkpoint")
        self.assertIs(self.info("normal", no_release=True)["never_publish"], True)
        # a mark that somebody changed into something odd still counts
        self.assertIs(self.info("odd", base={**test, "never_publish": "no"})["never_publish"], True)

    def test_publish_refuses_what_it_marks(self):
        from quenya_tts.publish import release_problem
        self.assertIsNone(release_problem(self.info("normal")))
        self.assertIn("can never be published", release_problem(self.info("test", no_release=True)))

    def test_a_test_is_for_one_volunteer_only(self):
        a, b = "a" * 16, "b" * 16
        self.assertIsNone(train.no_release_problem({a}))
        self.assertIn("recordings of 2 volunteers", train.no_release_problem({a, b}))
        self.assertIn("unknown whose recordings", train.no_release_problem(set()))
        # the full id, the recording's name and the clip's name are the same person
        self.assertEqual(train.voices_heard(
            [{"volunteer_ids": [a], "recordings": ["vaaaaaaaa_r1"]}, {"volunteer_recordings": ["vaaaaaaaa_r2"]}, None],
            ["/c/vaaaaaaaa_r1_s01_001.wav"]), {"aaaaaaaa"})
        # each of the lists alone can name a second one
        for infos, clips in (([{"volunteer_ids": [a, b]}], ()), ([{"recordings": ["vaaaaaaaa_r1", "vbbbbbbbb_r1"]}], ()),
                             ([{"volunteer_ids": [a]}, {"volunteer_recordings": ["vbbbbbbbb_r1"]}], ()),
                             ([{"volunteer_ids": [a]}], ["/c/vbbbbbbbb_r1_s01_001.wav"])):
            self.assertEqual(train.voices_heard(infos, clips), {"aaaaaaaa", "bbbbbbbb"})

    def start(self, volunteers, *options, clips=None):
        """What main() says when it is started on the recordings of these volunteers, or "went on"."""
        corpus = os.path.join(self.tmp.name, "corpora", "Volunteers")
        os.makedirs(corpus, exist_ok=True)
        with open(os.path.join(corpus, "training-allowed.json"), "w", encoding="utf8") as f:
            json.dump({"at": datetime.datetime.now(UTC).isoformat(), "volunteer_ids": volunteers, "series": "s1",
                       "series_starts_at": "2026-12-01T00:00:00Z",
                       "recordings": [f"v{volunteer[:8]}_r1" for volunteer in volunteers]}, f)
        with open(os.path.join(corpus, "transcript.txt"), "w", encoding="utf8") as f:
            f.writelines(f"v{volunteer[:8]}_r1_s01_001.wav|Namárië\n" for volunteer in clips or volunteers)

        class WentOn(Exception):
            pass
        stderr = io.StringIO()
        with mock.patch.dict(os.environ, {"QUENYA_CORPORA_DIR": os.path.join(self.tmp.name, "corpora")}), \
                mock.patch("sys.argv", ["train", "--model_dir", os.path.join(self.tmp.name, "new"), *options]), \
                mock.patch("quenya_tts.toucan.QuenyaPhonemizer", side_effect=WentOn), mock.patch("sys.stderr", stderr):
            try:
                train.main()
            except WentOn:
                return "went on"
            except SystemExit:
                return stderr.getvalue()

    def test_main_refuses_a_test_with_more_than_one_volunteer(self):
        a, b = "a" * 16, "b" * 16
        self.assertEqual(self.start([a, b]), "went on", "a model that can be published later")
        self.assertEqual(self.start([a], "--no-release"), "went on")
        self.assertIn("recordings of 2 volunteers", self.start([a, b], "--no-release"))
        self.assertIn("recordings of 2 volunteers", self.start([a], "--no-release", clips=[a, b]))
        # what a checkpoint heard counts too, and its mark works without the option
        self.info("heard-a")
        self.info("test-a", no_release=True)
        for folder, options in (("heard-a", ["--no-release"]), ("test-a", [])):
            checkpoint = ["--resume_checkpoint", os.path.join(self.tmp.name, folder, "best.pt"), *options]
            self.assertEqual(self.start([a], *checkpoint), "went on")
            self.assertIn("recordings of 2 volunteers", self.start([b], *checkpoint))
        # and so does a model folder with the mark
        self.info("new", no_release=True)
        self.assertEqual(self.start([a]), "went on")
        self.assertIn("recordings of 2 volunteers", self.start([b]))

    def test_main_refuses_to_go_on_from_a_model_that_heard_someone_who_is_left_out_now(self):
        a, b = "a" * 16, "b" * 16
        path = os.path.join(self.tmp.name, "both")
        os.makedirs(path)
        write_training_info(path, ["Volunteers"], True, ["vaaaaaaaa_r1", "vbbbbbbbb_r1"], {}, volunteer_ids=[a, b])
        checkpoint = ["--resume_checkpoint", os.path.join(path, "best.pt")]
        self.assertEqual(self.start([a, b], *checkpoint), "went on")
        self.assertIn("heard 1 recordings that are not in this download", self.start([a], *checkpoint))
        self.assertIn("heard 1 recordings that are not in this download", self.start([a], "--model_dir", path))
        self.assertEqual(self.start([a, b], "--model_dir", path), "went on")
        self.assertEqual(self.start([a]), "went on", "from the pretrained model")

    def test_a_test_gets_a_folder_of_its_own(self):
        names = {train.model_folder("Models", public, no_release)
                 for public in (True, False) for no_release in (True, False)}
        self.assertEqual({os.path.basename(name) for name in names},
                         {"ToucanTTS_Quenya", "ToucanTTS_Quenya_no_release", "ToucanTTS_Quenya_experimental"})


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

    def test_the_full_ids_of_the_volunteers_are_kept_over_all_runs(self):
        a, b, c = "a" * 16, "b" * 16, "c" * 16
        base = {"corpora": ["Volunteers"], "public": True, "runs": [], "volunteer_recordings": ["vaaaaaaaa_r1"],
                "volunteer_ids": [a]}
        model = self.folder("model")
        write_training_info(model, ["Volunteers"], True, ["vbbbbbbbb_r1"], {}, base, volunteer_ids=[b])
        write_training_info(model, ["Volunteers"], True, ["vcccccccc_r1"], {}, volunteer_ids=[c, b])
        self.assertEqual(train.read_info(model)["volunteer_ids"], [a, b, c], "everyone the weights heard is to be asked")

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
        # an experimental checkpoint makes an experimental model, whatever the new corpora (main() refuses this
        # mix with the volunteers' corpus before it gets here: mix_problem)
        experimental = self.folder("thesis", {"corpora": ["Atanquesta"], "public": False, "runs": []})
        other = self.folder("other")
        write_training_info(other, ["Volunteers"], True, [], {}, base_info(os.path.join(experimental, "best.pt"))[0])
        with open(os.path.join(other, "training.json"), encoding="utf8") as f:
            info = json.load(f)
        self.assertFalse(info["public"])
        self.assertEqual(info["corpora"], ["Atanquesta", "Volunteers"])

    def test_a_checkpoint_or_folder_that_heard_the_other_kind_of_corpus_counts(self):
        from quenya_tts.train import heard_before, mix_problem
        thesis = self.folder("thesis", {"corpora": ["Atanquesta"], "public": False, "runs": []})
        volunteers = self.folder("volunteers", {"corpora": ["Volunteers"], "public": True, "runs": [],
                                                "volunteer_recordings": ["vaaaaaaaa_r1"]})
        new = os.path.join(self.tmp.name, "new")
        self.assertEqual(heard_before(new), set())
        # starting from a thesis checkpoint, or training in its folder, mixes the two
        base = train.base_info(os.path.join(thesis, "best.pt"))[0]
        self.assertIn("never trained together", mix_problem({"Volunteers"} | heard_before(new, base)))
        self.assertIn("never trained together", mix_problem({"Volunteers"} | heard_before(thesis)))
        self.assertIn("never trained together", mix_problem({"Glaemscrafu"} | heard_before(volunteers)))
        self.assertIsNone(mix_problem({"Glaemscrafu"} | heard_before(thesis)))
        self.assertIsNone(mix_problem({"Volunteers"} | heard_before(volunteers)))

    def run_main(self, *args):
        """The corpora main() asks check_corpora about, and what it then says; it stops there."""
        asked = []

        def check(corpora, wandb=False, now=None):
            asked.append(list(corpora))
            return check_corpora(corpora, wandb, now) or "stopped by the test"
        with mock.patch.object(train, "check_corpora", check), mock.patch.dict(os.environ), \
                mock.patch("sys.argv", ["train", "--model_dir", os.path.join(self.tmp.name, "m"), *args]), \
                mock.patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                train.main()
        return asked[0], check_corpora(asked[0])

    def test_experimental_trains_on_the_thesis_corpora_only(self):
        corpora, _ = self.run_main("--experimental")
        self.assertEqual(corpora, ["Atanquesta", "Glaemscrafu"])
        self.assertEqual(self.run_main()[0], ["Volunteers"])
        corpora, refused = self.run_main("--corpora", "Volunteers", "Atanquesta")
        self.assertEqual(corpora, ["Volunteers", "Atanquesta"])
        self.assertIn("never trained together", refused)

    def test_main_refuses_a_model_folder_that_heard_a_thesis_corpus(self):
        folder = self.folder("m", {"corpora": ["Atanquesta"], "public": False, "runs": []})
        stderr = io.StringIO()
        with mock.patch.object(train, "check_corpora", lambda *args, **kwargs: None), mock.patch.dict(os.environ), \
                mock.patch("sys.argv", ["train", "--model_dir", folder, "--corpora", "Volunteers"]), \
                mock.patch("sys.stderr", stderr):
            with self.assertRaises(SystemExit):
                train.main()
        self.assertIn("never trained together", stderr.getvalue())

    def test_main_refuses_a_checkpoint_that_heard_a_thesis_corpus(self):
        thesis = self.folder("thesis", {"corpora": ["Atanquesta"], "public": False, "runs": []})
        stderr = io.StringIO()
        with mock.patch.object(train, "check_corpora", lambda *args, **kwargs: None), mock.patch.dict(os.environ), \
                mock.patch("sys.argv", ["train", "--model_dir", os.path.join(self.tmp.name, "new"), "--corpora",
                                        "Volunteers", "--resume_checkpoint", os.path.join(thesis, "best.pt")]), \
                mock.patch("quenya_tts.toucan.QuenyaPhonemizer", side_effect=AssertionError("not refused")), \
                mock.patch("sys.stderr", stderr):
            with self.assertRaises(SystemExit):
                train.main()
        self.assertIn("never trained together", stderr.getvalue())

    def test_main_refuses_experimental_with_a_choice_of_corpora(self):
        stderr = io.StringIO()
        with mock.patch("sys.argv", ["train", "--experimental", "--corpora", "Volunteers"]), \
                mock.patch("sys.stderr", stderr):
            with self.assertRaises(SystemExit):
                train.main()
        self.assertIn("either --experimental or --corpora", stderr.getvalue())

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
        write_training_info(model, ["Volunteers"], True, ["vaaaaaaaa_r1"], {"vaaaaaaaa": 10.0}, None, "2026-12-12T09:00:00+00:00",
                            series="s1")
        write_training_info(model, ["Glaemscrafu"], False)
        with open(os.path.join(model, "training.json"), encoding="utf8") as f:
            runs = json.load(f)["runs"]
        self.assertEqual(runs[0]["downloaded_at"], "2026-12-12T09:00:00+00:00")
        self.assertNotIn("downloaded_at", runs[1])
        self.assertEqual([run.get("series") for run in runs], ["s1", None])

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
