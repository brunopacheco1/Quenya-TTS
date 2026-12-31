"""Tests for the release checks in quenya_tts.publish (no models needed)."""

import contextlib
import hashlib
import io
import json
import math
import os
import sys
import tempfile
import types
import unittest
import wave
from unittest import mock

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

    def test_never_chooses_what_could_not_be_compared(self):
        good, zeros, broken = np.array([0.0, 1.0]), np.zeros(2), np.array([np.nan, 1.0])
        volunteer = np.array([1.0, 0.0])
        for case, candidates, volunteers, said in (
                ("a broken candidate", [broken, good], [volunteer], "not a number"),
                ("a silent candidate", [zeros, good], [volunteer], "not a number"),
                ("a broken volunteer", [good], [volunteer, broken], "not a number"),
                ("the broken one first", [good], [broken, volunteer], "not a number"),
                ("no volunteer", [good], [], "no volunteer's voice"),
                ("no candidate", [], [volunteer], "no artificial voice")):
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, said):
                publish.pick_voice(candidates, volunteers)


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

    def test_what_is_not_a_number_never_passes(self):
        volunteer, good = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        self.assertIsNone(publish.model_voice_problem(good, [volunteer])[1])
        for case, voice, volunteers in (("the model's voice", np.array([np.nan, 1.0]), [volunteer]),
                                        ("silence", np.zeros(2), [volunteer]),
                                        ("too large", np.array([np.inf, 1.0]), [volunteer]),
                                        ("a volunteer, last", good, [volunteer, np.array([np.nan, 0.0])]),
                                        ("a volunteer, first", good, [np.array([np.nan, 0.0]), volunteer]),
                                        ("another size", good, [np.array([1.0, 0.0, 0.0])])):
            with self.subTest(case=case):
                highest, problem = publish.model_voice_problem(voice, volunteers)
                self.assertIsNone(highest)
                self.assertIn("could not be compared", problem)
        self.assertIsNotNone(publish.model_voice_problem(good, [volunteer], threshold=math.nan)[1])

    def test_refuses_without_a_volunteer_to_compare_with(self):
        highest, problem = publish.model_voice_problem(np.array([1.0, 0.0]), [])
        self.assertIsNone(highest)
        self.assertIn("no volunteer's voice to compare with", problem)

    def test_tests_more_than_one_sentence(self):
        self.assertGreaterEqual(len(publish.TEST_SENTENCES), 3)

    def test_the_noise_of_each_sentence_is_the_same_in_every_test(self):
        steps = []

        def phonemize(sentence):
            steps.append("phonemize")
            return sentence

        def synthesize(tts, phones, watermark):
            steps.append(phones)
            return np.zeros(4), 24000
        torch = types.SimpleNamespace(manual_seed=lambda seed: steps.append(seed))
        with mock.patch.dict(sys.modules, {"torch": torch}), \
                mock.patch("quenya_tts.read.load_reader", lambda model, device: ("tts", phonemize)), \
                mock.patch("quenya_tts.read.synthesize", synthesize), \
                mock.patch.object(publish, "embed_wave", lambda *_: np.ones(2)):
            publish.model_voice("model.pt", "encoder", sentences=["a", "b"])
        self.assertEqual(steps, ["phonemize", 0, "a", "phonemize", 1, "b"], "the seed is set right before each reading")


class PrecheckForATestTest(unittest.TestCase):
    """--precheck --no-release: the download of a test holds one volunteer only."""

    def run_on(self, *volunteers, options=("--precheck", "--no-release")):
        printed = io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            with open(os.path.join(folder, "volunteers.tsv"), "w", encoding="utf8") as f:
                f.write("folder\tspeaker\tcredit_name\n")
                f.writelines(f"{volunteer}/r1\tv{volunteer[:8]}_r1\t\n" for volunteer in volunteers)
            with mock.patch.object(sys, "argv", ["publish", *options, "--voices", folder]), \
                    contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
                try:
                    publish.main()
                    code = 0
                except SystemExit as stop:
                    code = stop.code
        return code, printed.getvalue()

    def test_one_volunteer_only(self):
        code, said = self.run_on("a" * 16, "a" * 16)
        self.assertEqual(code, 0, said)
        self.assertIn("can never be published", said)
        code, said = self.run_on("a" * 16, "b" * 16)
        self.assertEqual(code, 1)
        self.assertIn("recordings of 2 volunteers", said)
        self.assertNotIn("aaaaaaaa", said)
        self.assertEqual(self.run_on()[0], 1)

    def test_it_goes_with_the_precheck_only(self):
        code, said = self.run_on("a" * 16, options=("best.pt", "--no-release"))
        self.assertEqual(code, 2)
        self.assertIn("goes with --precheck only", said)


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

    def test_a_share_that_is_not_a_number_is_refused(self):
        self.assertIsNotNone(publish.group_problem(dict.fromkeys("abcde", math.inf), self.RULES))
        self.assertIsNotNone(publish.group_problem(dict.fromkeys("abcde", 0.0), self.RULES))

    def test_reads_the_rules_with_their_defaults(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(publish.release_rules(folder), {"minimum_volunteers": 5, "maximum_share_percent": 50.0})
            with open(os.path.join(folder, "rules.json"), "w") as f:
                json.dump({"consent_minimum_version": "2026-11-01", "recording_wait_days": 30,
                           "minimum_volunteers": 8, "maximum_share_percent": None}, f)
            self.assertEqual(publish.release_rules(folder), {"minimum_volunteers": 8, "maximum_share_percent": 50.0})

    def test_the_sites_rules_can_only_be_stricter_than_the_hard_limits(self):
        self.assertEqual((publish.MINIMUM_VOLUNTEERS, publish.MAXIMUM_SHARE_PERCENT), (5, 50.0))
        with tempfile.TemporaryDirectory() as folder:
            for minimum, share, expected in ((1, 100, (5, 50.0)), (0, 99.9, (5, 50.0)), (-3, 1000, (5, 50.0)),
                                             (8, 30, (8, 30.0)), (5.2, 49.5, (6, 49.5)), (2, 40, (5, 40.0))):
                with self.subTest(minimum=minimum, share=share):
                    with open(os.path.join(folder, "rules.json"), "w") as f:
                        json.dump({"minimum_volunteers": minimum, "maximum_share_percent": share}, f)
                    rules = publish.release_rules(folder)
                    self.assertEqual((rules["minimum_volunteers"], rules["maximum_share_percent"]), expected)
            # what is no number may have been meant as a stricter rule: it is not passed over
            for odd in ("8", True, math.nan, math.inf, [8]):
                for name in ("minimum_volunteers", "maximum_share_percent"):
                    with self.subTest(name=name, odd=odd):
                        with open(os.path.join(folder, "rules.json"), "w") as f:
                            json.dump({name: odd}, f)
                        with self.assertRaisesRegex(ValueError, f"{name} in .* is not a number"):
                            publish.release_rules(folder)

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
                f.write("folder\tspeaker\tcredit_name\naa/r1\tva\tAna\n")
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

    def test_a_model_trained_for_a_test_is_never_released(self):
        info = {"corpora": ["Volunteers"], "public": True}
        self.assertIsNone(publish.release_problem({**info, "never_publish": False}))
        for mark in (True, "yes", 1, 0, None, ""):  # only a plain "false" is no mark
            with self.subTest(mark=mark):
                self.assertIn("can never be published", publish.release_problem({**info, "never_publish": mark}))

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
        self.assertEqual(publish.trained_seconds({"volunteer_seconds": {}}, download), {}, "it says that it heard nobody")


class SameDownloadTest(unittest.TestCase):
    """The checks read the voices from the download: it must be the one the model was trained on."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.voices = self.tmp.name

    def listing(self, speakers):
        with open(os.path.join(self.voices, "volunteers.tsv"), "w", encoding="utf8") as f:
            f.write("folder\tspeaker\tcredit_name\tsharing\tconsent_version\tsession\tgood_lines\n")
            for speaker in speakers:
                f.write(f"{speaker[1:9]}{'0' * 8}/{speaker[-2:]}\t{speaker}\t\ttraining-only\t2026-12-12\t1\t2\n")

    def test_the_download_the_model_was_trained_on_passes(self):
        self.listing(["v01234567_r1", "v89abcdef_r2"])
        info = {"corpora": ["Volunteers"], "public": True, "volunteer_recordings": ["v89abcdef_r2", "v01234567_r1"],
                "volunteer_ids": ["01234567" + "0" * 8, "89abcdef" + "0" * 8]}
        self.assertIsNone(publish.recordings_problem(info, self.voices))

    def test_a_model_that_does_not_name_everyone_to_ask_is_refused(self):
        self.listing(["v01234567_r1", "v89abcdef_r2"])
        first, second = "01234567" + "0" * 8, "89abcdef" + "0" * 8
        info = {"corpora": ["Volunteers"], "public": True, "volunteer_recordings": ["v89abcdef_r2", "v01234567_r1"]}
        for case, ids in (("no list", None), ("one is missing", [first]), ("one too many", [first, second, "f" * 16]),
                          ("only the start of an id", [first, second[:8]]),
                          ("someone else with the same start", [first, "89abcdef" + "1" * 8])):
            with self.subTest(case=case):
                problem = publish.recordings_problem({**info, "volunteer_ids": ids}, self.voices)
                self.assertIn("does not name every volunteer", problem)
                for volunteer in (first, second, "f" * 16):
                    self.assertNotIn(volunteer[:8], problem, "this is printed")

    def test_a_volunteer_whose_voice_cannot_be_compared_is_not_passed_over(self):
        first, second = "01234567" + "0" * 8, "89abcdef" + "0" * 8
        info = {"volunteer_ids": [first, second], "volunteer_seconds": {"v01234567": 60.0, "v89abcdef": 50.0}}
        self.assertIsNone(publish.voices_problem(info, {first: ["a.wav"], second: ["b.wav"]}))
        problem = publish.voices_problem(info, {first: ["a.wav"]})
        self.assertIn("no recording of 1 of the volunteers", problem)
        self.assertNotIn("89abcdef", problem)
        # someone none of whose speech reached the model has no voice to compare
        heard = {**info, "volunteer_seconds": {"v01234567": 60.0}}
        self.assertIsNone(publish.voices_problem(heard, {first: ["a.wav"]}))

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
            # nothing lifts it: no option, and no rule of the site
            with open(os.path.join(voices, "rules.json"), "w") as f:
                json.dump({"minimum_volunteers": 1, "maximum_share_percent": 100}, f)
            code, said = self.run_precheck(voices)
            self.assertEqual(code, 1)
            self.assertIn("a release needs at least 5", said)
            code, said = self.run_precheck(voices, "--small-group-consent")
            self.assertEqual(code, 2)
            self.assertIn("unrecognized arguments: --small-group-consent", said)

    def test_a_group_that_is_large_enough_passes_and_a_large_share_does_not(self):
        with tempfile.TemporaryDirectory() as voices:
            for letter in "abcde":
                write_wav(os.path.join(voices, letter * 16, "r1", "s01_001.wav"), 2)
            code, said = self.run_precheck(voices)
            self.assertEqual(code, 0)
            self.assertIn("could be released, if its voice passes the checks: 5 volunteers", said)
            self.assertIn("Publishing it needs more", said)
            write_wav(os.path.join(voices, "a" * 16, "r1", "s01_002.wav"), 10)
            with open(os.path.join(voices, "rules.json"), "w") as f:
                json.dump({"maximum_share_percent": 90}, f)
            code, said = self.run_precheck(voices)
            self.assertEqual(code, 1)
            self.assertIn("a release allows at most 50%", said)

    def test_a_rule_that_cannot_be_read_stops_it(self):
        with tempfile.TemporaryDirectory() as voices:
            write_wav(os.path.join(voices, "a" * 16, "r1", "s01_001.wav"), 2)
            with open(os.path.join(voices, "rules.json"), "w") as f:
                json.dump({"minimum_volunteers": "eight"}, f)
            code, said = self.run_precheck(voices)
            self.assertEqual(code, 1)
            self.assertIn("minimum_volunteers in", said)

    def test_no_recordings_is_said(self):
        with tempfile.TemporaryDirectory() as voices:
            code, said = self.run_precheck(voices)
            self.assertEqual(code, 1)
            self.assertIn("there are no volunteer recordings", said)

    def test_the_licence_is_checked_first(self):
        err = io.StringIO()
        with tempfile.TemporaryDirectory() as voices, \
                mock.patch.object(sys, "argv", ["publish", "--precheck", "--voices", voices]), \
                mock.patch.object(publish, "licence_problem", lambda: "MODEL_LICENSE.md does not hold the text"), \
                contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stop:
            publish.main()
        self.assertEqual(stop.exception.code, 1)
        self.assertIn("MODEL_LICENSE.md does not hold the text", err.getvalue())


class VoiceRecordTest(unittest.TestCase):
    """voice.json goes out with the model: only what is on the list gets in."""

    INFO = {"corpora": ["Volunteers"], "public": True, "volunteer_recordings": ["v01234567_r1", "v89abcdef_r2"],
            "volunteer_ids": ["0123456789abcdef", "89abcdef01234567"], "volunteer_seconds": {"v01234567": 60.0},
            "something_new": "0123456789abcdef",
            "runs": [{"started_at": "2027-02-01T10:00:00+0000", "corpora": ["Volunteers"], "host": "0123456789abcdef"}]}

    def results(self, **extra):
        return {**{name: 1 for name in publish.VOICE_FIELDS if name != "training"}, **extra}

    def test_only_the_listed_fields_of_training_json_go_in(self):
        record = publish.voice_record(self.INFO, **self.results())
        self.assertEqual(tuple(record), publish.VOICE_FIELDS)
        self.assertEqual(record["training"], {
            "corpora": ["Volunteers"], "public": True, "volunteer_recordings": 2,
            "runs": [{"started_at": "2027-02-01T10:00:00+0000", "corpora": ["Volunteers"]}]})
        for part in ("01234567", "89abcdef"):
            self.assertNotIn(part, json.dumps(record))

    def test_a_field_that_is_not_on_the_list_or_is_missing_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "volunteer_ids"):
            publish.voice_record(self.INFO, **self.results(volunteer_ids=[]))
        results = self.results()
        del results["model_sha256"]
        with self.assertRaisesRegex(ValueError, "model_sha256"):
            publish.voice_record(self.INFO, **results)

    def test_says_nothing_that_could_be_taken_for_a_permission(self):
        for name in publish.VOICE_FIELDS:
            self.assertNotIn("publish", name)
            self.assertNotIn("agreed", name)


class PutModelTest(unittest.TestCase):

    def test_moves_the_tested_file_and_no_other(self):
        with tempfile.TemporaryDirectory() as work, tempfile.TemporaryDirectory() as output:
            tested = os.path.join(work, "quenya_tts.pt")
            with open(tested, "wb") as f:
                f.write(b"tested")
            with self.assertRaisesRegex(ValueError, "changed"):
                publish.put_model(tested, output, hashlib.sha256(b"another").hexdigest())
            self.assertEqual(os.listdir(output), [])
            with open(tested, "wb") as f:
                f.write(b"tested")
            publish.put_model(tested, output, hashlib.sha256(b"tested").hexdigest())
            self.assertEqual(os.listdir(output), ["quenya_tts.pt"])
            self.assertEqual(os.listdir(work), [])


class ReleaseTest(unittest.TestCase):
    """The whole command, with stand-ins for Toucan, torch and the speaker encoder."""

    IDS = [f"{number}{'abcdef0' * 3}"[:16] for number in range(1, 6)]
    UNLIKE = np.array([0.0] * 5 + [1.0])  # the voice of nobody

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.voices = os.path.join(self.tmp.name, "volunteers")
        self.output = os.path.join(self.tmp.name, "release")
        self.work = os.path.join(self.tmp.name, "tmp")
        os.makedirs(self.work)
        self.checkpoint = os.path.join(self.tmp.name, "model", "best.pt")
        os.makedirs(os.path.dirname(self.checkpoint))
        with open(self.checkpoint, "w") as f:
            json.dump({"model": "weights", "config": "c", "default_emb": "a volunteer's voice"}, f)
        rows, recordings = [], []
        for number, volunteer in enumerate(self.IDS):
            write_wav(os.path.join(self.voices, volunteer, f"r{number}", "s01_001.wav"), 2)
            recordings.append(f"v{volunteer[:8]}_r{number}")
            rows.append(f"{volunteer}/r{number}\t{recordings[-1]}\t{'Ana' if number == 0 else ''}\n")
        with open(os.path.join(self.voices, "volunteers.tsv"), "w") as f:
            f.write("folder\tspeaker\tcredit_name\n" + "".join(rows))
        with open(os.path.join(self.voices, "training-allowed.json"), "w") as f:
            json.dump({"at": "2027-02-01T09:00:00+00:00"}, f)
        self.info = {"corpora": ["Volunteers"], "public": True, "runs": [{"started_at": "2027-02-01T10:00:00+0000"}],
                     "volunteer_recordings": recordings, "volunteer_ids": self.IDS,
                     "volunteer_seconds": {f"v{volunteer[:8]}": 2.0 for volunteer in self.IDS}}

    def release(self, voice=UNLIKE, *options, during=None):
        """Runs quenya_tts.publish. voice: what the model's own audio sounds like. during: called while it is tested."""
        with open(os.path.join(os.path.dirname(self.checkpoint), "training.json"), "w") as f:
            json.dump(self.info, f)

        def save(value, path):
            with open(path, "w") as f:
                json.dump({**value, "default_emb": list(value["default_emb"])}, f)

        def load(path, map_location):
            with open(path) as f:
                return json.load(f)

        def model_voice(path, encoder, device):
            self.assertTrue(os.path.exists(path))
            if during:
                during(path)
            return voice

        def speaker_embedding(paths, encoder, device):
            volunteer = os.path.relpath(paths[0], self.voices).split(os.sep)[0]
            return np.eye(6)[self.IDS.index(volunteer)]
        encoder = types.SimpleNamespace(from_hparams=lambda **options: "encoder")
        modules = {"torch": types.SimpleNamespace(save=save, load=load), "speechbrain": types.ModuleType("speechbrain"),
                   "speechbrain.pretrained": types.SimpleNamespace(EncoderClassifier=encoder),
                   "Utility": types.ModuleType("Utility"),
                   "Utility.storage_config": types.SimpleNamespace(MODEL_DIR=self.tmp.name)}
        printed = io.StringIO()
        command = ["publish", self.checkpoint, "--voices", self.voices, "-o", self.output, *options]
        with mock.patch.object(sys, "argv", command), mock.patch.dict(sys.modules, modules), \
                mock.patch("quenya_tts.toucan.setup_toucan"), mock.patch.object(tempfile, "tempdir", self.work), \
                mock.patch.multiple(publish, licence_problem=lambda: None, speaker_embedding=speaker_embedding,
                                    artificial_voices=lambda count, device: [np.eye(6)[0], self.UNLIKE],
                                    model_voice=model_voice), \
                contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            try:
                publish.main()
                code = 0
            except SystemExit as stop:
                code = stop.code
        return code, printed.getvalue()

    def released(self):
        """{name: content} of the files in the output folder."""
        found = {}
        for name in os.listdir(self.output):
            with open(os.path.join(self.output, name), "rb") as f:
                found[name] = f.read()
        return found

    def nobody_is_named(self, text):
        for volunteer in self.IDS:
            self.assertNotIn(volunteer[:8], text)

    def test_a_release_holds_the_model_its_hash_and_no_id(self):
        code, said = self.release()
        self.assertEqual(code, 0, said)
        self.assertEqual(sorted(os.listdir(self.output)),
                         ["CREDITS.txt", "MODEL_CARD.md", "MODEL_LICENSE.md", "quenya_tts.pt", "voice.json"])
        with open(os.path.join(self.output, "quenya_tts.pt"), "rb") as f:
            model = f.read()
        with open(os.path.join(self.output, "voice.json"), encoding="utf8") as f:
            text = f.read()
        voice = json.loads(text)
        self.assertEqual(tuple(voice), publish.VOICE_FIELDS)
        self.assertEqual(voice["model_sha256"], hashlib.sha256(model).hexdigest())
        self.assertEqual(json.loads(model)["default_emb"], list(self.UNLIKE), "the second voice: the first is a volunteer's")
        self.assertEqual((voice["volunteers"], voice["volunteers_compared"], voice["largest_share_percent"]), (5, 5, 20.0))
        self.assertEqual(voice["rules"], {"minimum_volunteers": 5, "maximum_share_percent": 50.0})
        self.assertEqual(voice["recordings_fetched_at"], "2027-02-01T09:00:00+00:00")
        self.nobody_is_named(text + said)
        self.assertEqual(os.listdir(self.work), [], "nothing is left in the temporary folder")

    def test_it_ends_by_saying_that_the_model_is_not_publishable(self):
        _, said = self.release()
        last = said.strip().splitlines()[-1]
        self.assertIn("NOT publishable yet", last)
        self.assertIn("test of imitation, which is not built yet", last)
        self.assertIn("step 2", last)
        self.assertNotIn("agreed to the publication", said)

    def test_the_model_is_not_in_the_output_folder_while_it_is_tested(self):
        seen = []
        self.release(during=lambda path: seen.append((os.path.exists(self.output), path)))
        self.assertEqual(seen[0][0], False)
        self.assertTrue(os.path.realpath(seen[0][1]).startswith(os.path.realpath(self.work) + os.sep))

    def test_a_model_that_fails_or_cannot_be_judged_leaves_nothing_and_an_earlier_release_whole(self):
        self.assertEqual(self.release()[0], 0)
        before = self.released()
        for voice, reason in ((np.eye(6)[2], "sounds like one of the volunteers"),
                              (np.full(6, np.nan), "could not be compared")):
            with self.subTest(reason=reason):
                code, said = self.release(voice)
                self.assertEqual(code, 1)
                self.assertIn(reason, said)
                self.assertNotIn("Release prepared", said)
                self.nobody_is_named(said)
                self.assertEqual(os.listdir(self.work), [])
                self.assertEqual(self.released(), before)

        def crash(path):
            raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.release(during=crash)
        self.assertEqual(os.listdir(self.work), [])

    def test_a_file_that_changes_after_its_test_is_not_released(self):
        def change(path):
            with open(path, "a") as f:
                f.write("changed")
        code, said = self.release(during=change)
        self.assertEqual(code, 1)
        self.assertIn("changed", said)
        self.assertFalse(os.path.exists(os.path.join(self.output, "quenya_tts.pt")))

    def test_refuses_a_test_a_small_group_and_a_looser_threshold(self):
        self.info["never_publish"] = True
        code, said = self.release()
        self.assertEqual(code, 1)
        self.assertIn("can never be published", said)
        del self.info["never_publish"]
        self.info["volunteer_seconds"].popitem()  # nothing of the fifth volunteer reached the model
        with open(os.path.join(self.voices, "rules.json"), "w") as f:
            json.dump({"minimum_volunteers": 1}, f)
        code, said = self.release()
        self.assertEqual(code, 1)
        self.assertIn("only 4 volunteers are in the model, and a release needs at least 5", said)
        for threshold in ("0.3", "nan", "inf"):
            code, said = self.release(self.UNLIKE, "--threshold", threshold)
            self.assertEqual(code, 2)
            self.assertIn("can only be made stricter", said)
        self.assertFalse(os.path.exists(self.output))


if __name__ == "__main__":
    unittest.main()
