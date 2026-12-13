"""Tests for the release checks in quenya_tts.publish (no models needed)."""

import json
import os
import tempfile
import unittest
import wave

import numpy as np

from quenya_tts import publish


def write_wav(path, seconds, sr=16000):
    """A silent 16-bit mono WAV file of this length, as the site keeps them."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(b"\0\0" * int(seconds * sr))


class PickVoiceTest(unittest.TestCase):

    def test_takes_the_first_voice_unlike_every_volunteer(self):
        volunteers = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])]
        candidates = [np.array([0.9, 0.1, 0.0]),   # sounds like the first volunteer
                      np.array([0.1, 0.0, 1.0])]   # like nobody
        index, highest = publish.pick_voice(candidates, volunteers, threshold=0.25)
        self.assertEqual(index, 1)
        self.assertLess(highest, 0.25)

    def test_refuses_when_every_voice_is_too_close(self):
        with self.assertRaisesRegex(ValueError, "closest: 1.00"):
            publish.pick_voice([np.array([1.0, 0.1])], [np.array([1.0, 0.0])], threshold=0.25)


class ModelVoiceTest(unittest.TestCase):

    def test_passes_audio_unlike_every_volunteer(self):
        volunteers = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])]
        highest, problem = publish.model_voice_problem(np.array([0.1, 0.0, 1.0]), volunteers, threshold=0.25)
        self.assertIsNone(problem)
        self.assertLess(highest, 0.25)

    def test_refuses_audio_that_sounds_like_a_volunteer(self):
        volunteers = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])]
        highest, problem = publish.model_voice_problem(np.array([0.0, 1.0, 0.1]), volunteers, threshold=0.25)
        self.assertGreater(highest, 0.9)
        self.assertIn("sounds like one of the volunteers", problem)

    def test_refuses_at_the_threshold_itself(self):
        # the same direction: a similarity of exactly 1.0
        highest, problem = publish.model_voice_problem(np.array([2.0, 0.0]), [np.array([1.0, 0.0])], threshold=1.0)
        self.assertEqual(highest, 1.0)
        self.assertIsNotNone(problem)

    def test_tests_more_than_one_sentence(self):
        self.assertGreaterEqual(len(publish.TEST_SENTENCES), 3)


class GroupTest(unittest.TestCase):

    RULES = {"minimum_volunteers": 5, "maximum_share_percent": 50}

    def test_allows_enough_volunteers_with_no_large_share(self):
        seconds = {"a": 100, "b": 100, "c": 100, "d": 100, "e": 100}
        self.assertIsNone(publish.group_problem(seconds, self.RULES))

    def test_refuses_too_few_volunteers(self):
        seconds = {"a": 100, "b": 100, "c": 100, "d": 100}
        self.assertIn("only 4 volunteers", publish.group_problem(seconds, self.RULES))

    def test_refuses_one_volunteer_with_most_of_the_speech(self):
        seconds = {"a": 600, "b": 100, "c": 100, "d": 100, "e": 100}
        self.assertEqual(round(publish.largest_share(seconds)), 60)
        self.assertIn("60% of the speech", publish.group_problem(seconds, self.RULES))

    def test_allows_a_share_exactly_at_the_limit(self):
        seconds = {"a": 400, "b": 100, "c": 100, "d": 100, "e": 100}
        self.assertIsNone(publish.group_problem(seconds, self.RULES))

    def test_a_small_group_that_agreed_separately_is_allowed(self):
        self.assertIsNone(publish.group_problem({"a": 3600}, self.RULES, small_group_consent=True))

    def test_reads_the_rules_with_their_defaults(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(publish.release_rules(folder), {"minimum_volunteers": 5, "maximum_share_percent": 50.0})
            with open(os.path.join(folder, "rules.json"), "w") as f:
                json.dump({"consent_minimum_version": "2026-11-01", "recording_wait_days": 30,
                           "minimum_volunteers": 8, "maximum_share_percent": None}, f)
            self.assertEqual(publish.release_rules(folder), {"minimum_volunteers": 8, "maximum_share_percent": 50.0})

    def test_counts_seconds_of_speech_per_volunteer_from_the_wav_headers(self):
        with tempfile.TemporaryDirectory() as folder:
            write_wav(os.path.join(folder, "aa", "r1", "s01_001.wav"), 2.0)
            write_wav(os.path.join(folder, "aa", "r2", "s02_001.wav"), 1.5)
            write_wav(os.path.join(folder, "bb", "r1", "s01_001.wav"), 0.5, sr=48000)
            os.makedirs(os.path.join(folder, "cc", "r1"))   # no accepted lines
            with open(os.path.join(folder, "rules.json"), "w") as f:
                f.write("{}")
            self.assertEqual(publish.speech_seconds(folder), {"aa": 3.5, "bb": 0.5})

    def test_counts_only_the_recordings_the_last_download_listed(self):
        with tempfile.TemporaryDirectory() as folder:
            write_wav(os.path.join(folder, "aa", "r1", "s01_001.wav"), 2.0)
            write_wav(os.path.join(folder, "aa", "r2", "s02_001.wav"), 1.5)   # left out by the last download
            write_wav(os.path.join(folder, "bb", "r1", "s01_001.wav"), 1.0)   # a volunteer left out
            with open(os.path.join(folder, "volunteers.tsv"), "w") as f:
                f.write("folder\tspeaker\tcredit_name\tmodels\naa/r1\tva\tAna\tyes\n")
            self.assertEqual(publish.speech_seconds(folder), {"aa": 2.0})


class LicenceTest(unittest.TestCase):

    def test_refuses_while_the_licence_text_is_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "MODEL_LICENSE.md")
            with open(path, "w", encoding="utf8") as f:
                f.write("its Attachment A. Before the first release, add the licence's\nfull text to this file.\n")
            self.assertIn("full text", publish.licence_problem(path))
            with open(path, "w", encoding="utf8") as f:
                f.write("BigScience Open RAIL-M License\n\nSection I: preamble ...\n")
            self.assertIsNone(publish.licence_problem(path))


class ReleaseProblemTest(unittest.TestCase):

    def test_only_models_trained_on_public_corpora_are_released(self):
        self.assertIn("no training.json", publish.release_problem(None))
        self.assertIn("Atanquesta", publish.release_problem({"corpora": ["Atanquesta", "Volunteers"], "public": False}))
        self.assertIsNone(publish.release_problem({"corpora": ["Volunteers"], "public": True}))

    def test_reads_training_json_next_to_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(publish.training_info(os.path.join(folder, "best.pt")))
            with open(os.path.join(folder, "training.json"), "w") as f:
                json.dump({"corpora": ["Volunteers"], "public": True}, f)
            self.assertEqual(publish.training_info(os.path.join(folder, "best.pt"))["corpora"], ["Volunteers"])


class VolunteerFilesTest(unittest.TestCase):

    def test_groups_clips_by_volunteer_and_reads_credits(self):
        with tempfile.TemporaryDirectory() as folder:
            for volunteer, recording, line in [("aa", "r1", "s01_001"), ("aa", "r2", "s02_001"), ("bb", "r1", "s01_001")]:
                os.makedirs(os.path.join(folder, volunteer, recording), exist_ok=True)
                open(os.path.join(folder, volunteer, recording, f"{line}.wav"), "wb").close()
            with open(os.path.join(folder, "volunteers.tsv"), "w") as f:
                f.write("folder\tspeaker\tcredit_name\nx\tva\tAna\ny\tva\tAna\nz\tvb\t\n")
            clips = publish.volunteer_clips(folder)
            self.assertEqual(sorted(clips), ["aa", "bb"])
            self.assertEqual(len(clips["aa"]), 2)
            self.assertEqual(publish.credit_names(folder), ["Ana"])

    def test_counts_who_agreed_to_the_publication_of_models(self):
        with tempfile.TemporaryDirectory() as folder:
            with open(os.path.join(folder, "volunteers.tsv"), "w") as f:
                f.write("folder\tspeaker\tcredit_name\tmodels\n"
                        "aa/r1\tva\tAna\tyes\n"
                        "aa/r2\tva\tAna\tyes\n"
                        "bb/r1\tvb\t\tno\n"
                        "cc/r1\tvc\t\tyes\n"
                        "cc/r2\tvc\t\tno\n")   # any row that is not "yes" counts
            # dd has recordings but no row: not agreed
            self.assertEqual(publish.models_agreement(folder, ["aa", "bb", "cc", "dd"]), (1, 3))
            self.assertEqual(publish.models_agreement(folder, ["aa"]), (1, 0))

    def test_a_download_without_the_models_column_counts_as_not_agreed(self):
        with tempfile.TemporaryDirectory() as folder:
            with open(os.path.join(folder, "volunteers.tsv"), "w") as f:
                f.write("folder\tspeaker\tcredit_name\naa/r1\tva\tAna\n")
            self.assertEqual(publish.models_agreement(folder, ["aa"]), (0, 1))
            os.remove(os.path.join(folder, "volunteers.tsv"))
            self.assertEqual(publish.models_agreement(folder, ["aa"]), (0, 1))


class TrainedGroupTest(unittest.TestCase):
    """The group is counted from what the model was really trained on, not from what the download holds."""

    RULES = {"minimum_volunteers": 5, "maximum_share_percent": 50}

    def test_speech_that_never_reached_the_model_does_not_count(self):
        ids = [letter * 16 for letter in "abcde"]
        download = {volunteer: 100.0 for volunteer in ids}
        self.assertIsNone(publish.group_problem(download, self.RULES), "the download alone looks fine")
        # prepare_corpus kept little of four volunteers' lines, and nothing of the fifth
        info = {"volunteer_seconds": {"vaaaaaaaa": 100.0, "vbbbbbbbb": 10.0, "vcccccccc": 10.0, "vdddddddd": 10.0}}
        trained = publish.trained_seconds(info, download)
        self.assertEqual(sorted(trained), ids[:4], "a volunteer the model did not hear is not part of the group")
        self.assertIn("only 4 volunteers", publish.group_problem(trained, self.RULES))
        trained["e" * 16] = 10.0
        self.assertIn("one volunteer has 71% of the speech", publish.group_problem(trained, self.RULES))

    def test_a_model_without_the_note_is_counted_from_the_download(self):
        download = {"a" * 16: 100.0, "b" * 16: 50.0}
        self.assertEqual(publish.trained_seconds({"corpora": ["Volunteers"]}, download), download)
        self.assertEqual(publish.trained_seconds(None, download), download)


class SameDownloadTest(unittest.TestCase):
    """The checks read the voices from the download: it must be the one the model was trained on."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.voices = self.tmp.name

    def listing(self, speakers):
        with open(os.path.join(self.voices, "volunteers.tsv"), "w", encoding="utf8") as f:
            f.write("folder\tspeaker\tcredit_name\tsharing\tconsent_version\tsession\tgood_lines\tmodels\n")
            for speaker in speakers:
                f.write(f"0123456789abcdef/{speaker[-2:]}\t{speaker}\t\ttraining-only\t2026-12-12\t1\t2\tno\n")

    def test_the_download_the_model_was_trained_on_passes(self):
        self.listing(["v01234567_r1", "v89abcdef_r2"])
        info = {"corpora": ["Volunteers"], "public": True, "volunteer_recordings": ["v89abcdef_r2", "v01234567_r1"]}
        self.assertIsNone(publish.recordings_problem(info, self.voices))

    def test_another_download_is_refused(self):
        info = {"corpora": ["Volunteers"], "public": True, "volunteer_recordings": ["v01234567_r1", "v89abcdef_r2"]}
        self.listing(["v01234567_r1"])  # one volunteer was left out since: the model still holds their voice
        self.assertIn("1 recordings are in the model but not in the download", publish.recordings_problem(info, self.voices))
        self.listing(["v01234567_r1", "v89abcdef_r2", "vfedcba98_r3"])  # a later, larger download
        self.assertIn("1 in the download but not in the model", publish.recordings_problem(info, self.voices))

    def test_a_model_that_does_not_say_what_it_heard_is_refused(self):
        self.listing(["v01234567_r1"])
        for info in ({"corpora": ["Volunteers"], "public": True}, {"corpora": ["Volunteers"], "volunteer_recordings": []}):
            self.assertIn("does not say which volunteer recordings", publish.recordings_problem(info, self.voices))

    def test_a_folder_that_is_no_download_is_refused(self):
        info = {"corpora": ["Volunteers"], "public": True, "volunteer_recordings": ["v01234567_r1"]}
        self.assertIn("no volunteers.tsv", publish.recordings_problem(info, self.voices))


class FetchedAtTest(unittest.TestCase):

    def test_the_release_says_when_its_recordings_were_fetched(self):
        with tempfile.TemporaryDirectory() as voices:
            self.assertIsNone(publish.fetched_at(voices))
            with open(os.path.join(voices, "training-allowed.json"), "w", encoding="utf8") as f:
                json.dump({"at": "2026-12-12T09:00:00+00:00", "accepted_minutes": 61.0, "recordings": []}, f)
            self.assertEqual(publish.fetched_at(voices), "2026-12-12T09:00:00+00:00")


class PrecheckTest(unittest.TestCase):
    """Before training: could a model trained on this download be released at all?"""

    def run_precheck(self, voices, *options):
        import contextlib
        import io
        import sys
        from unittest import mock
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv", ["publish", "--precheck", "--voices", voices, *options]), \
                mock.patch.object(publish, "licence_problem", lambda: None), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                publish.main()
                code = 0
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue() + err.getvalue()

    def test_a_group_that_is_too_small_stops_before_any_training(self):
        with tempfile.TemporaryDirectory() as voices:
            write_wav(os.path.join(voices, "0123456789abcdef", "r1", "s01_001.wav"), 2)
            code, said = self.run_precheck(voices)
            self.assertEqual(code, 1)
            self.assertIn("could not be released: only 1 volunteers", said)
            code, said = self.run_precheck(voices, "--small-group-consent")
            self.assertEqual(code, 0)
            self.assertIn("could be released, if its voice passes the checks: 1 volunteers", said)

    def test_no_recordings_is_said(self):
        with tempfile.TemporaryDirectory() as voices:
            code, said = self.run_precheck(voices)
            self.assertEqual(code, 1)
            self.assertIn("there are no volunteer recordings", said)

    def test_the_licence_is_checked_first(self):
        import contextlib
        import io
        import sys
        from unittest import mock
        err = io.StringIO()
        with tempfile.TemporaryDirectory() as voices, \
                mock.patch.object(sys, "argv", ["publish", "--precheck", "--voices", voices]), \
                mock.patch.object(publish, "licence_problem", lambda: "MODEL_LICENSE.md does not hold the text"), \
                contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stop:
            publish.main()
        self.assertEqual(stop.exception.code, 1)
        self.assertIn("MODEL_LICENSE.md does not hold the text", err.getvalue())


if __name__ == "__main__":
    unittest.main()
