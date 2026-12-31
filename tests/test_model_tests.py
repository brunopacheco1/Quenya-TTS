"""Tests for quenya_tts.model_tests and what it decides for a download, a check and a publication. No storage needed."""

import contextlib
import datetime
import hashlib
import importlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from unittest import mock

from quenya_tts import imitation, model_tests, publish, volunteers
from quenya_tts.toucan import file_sha256

HERE = os.path.dirname(os.path.abspath(__file__))
with mock.patch.object(sys, "path", [HERE, *sys.path]):
    storage = importlib.import_module("test_volunteers")
    releases = importlib.import_module("test_publish")

UTC = datetime.timezone.utc
# The same file as test/model-test-cases.json in quenya-voices, whose test pins the same sum: a case is changed in
# both places, or the two programs could disagree on what may be published.
CASES = os.path.join(HERE, "model-test-cases.json")
CASES_SHA256 = "1a330da64bea99c4d0453ff34f03b02ff071d1057ae10c6b8c604123a79e46e4"


def day(month, number, hour=6):
    return datetime.datetime(2027, month, number, hour, tzinfo=UTC)


class VerdictTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with open(CASES, "rb") as f:
            cls.raw = f.read()
        cls.cases = json.loads(cls.raw)["cases"]

    def test_the_cases_are_those_of_the_site(self):
        self.assertEqual(hashlib.sha256(self.raw).hexdigest(), CASES_SHA256)
        self.assertEqual({case["verdict"] for case in self.cases}, {"yes", "no", "open"})

    def test_every_case_in_any_order(self):
        for case in self.cases:
            with self.subTest(case=case["name"]):
                now = volunteers.parse_time(case["now"])
                for people in (case["people"], case["people"][::-1]):
                    turned = [{**person, "answers": person["answers"][::-1]} for person in people]
                    for these in (people, turned):
                        self.assertEqual(model_tests.verdict(case["test"], case["closed"], these, now), case["verdict"])

    def test_what_cannot_be_read_is_never_a_yes(self):
        case = self.cases[0]
        now = volunteers.parse_time(case["now"])
        self.assertEqual(case["verdict"], "yes")

        def changed(change):
            copy = json.loads(json.dumps(case))
            change(copy["test"], copy["people"][0])
            return model_tests.verdict(copy["test"], None, copy["people"], now)
        self.assertEqual(changed(lambda test, person: None), "yes")
        for number, change in enumerate((
                lambda test, person: test.update(volunteers=True), lambda test, person: test.update(volunteers="2"),
                lambda test, person: test.update(volunteers=0), lambda test, person: test.update(volunteers=float("inf")),
                lambda test, person: test.update(volunteers=float("nan")), lambda test, person: test.update(volunteers=2.5),
                lambda test, person: test.pop("model_sha256"), lambda test, person: test.update(model_sha256="A" * 64),
                lambda test, person: person.update(mails=None), lambda test, person: person["mails"].update(closes_at="soon"),
                lambda test, person: person["answers"][0].update(at=5), lambda test, person: person["answers"][0].pop("at"),
                lambda test, person: person["answers"][0].update(answer="YES"),
                lambda test, person: person["answers"][0].pop("model_sha256"),
                lambda test, person: person.update(ended={}), lambda test, person: person.update(erasure={}),
                lambda test, person: person["mails"].update(closed_at="x"))):
            self.assertNotEqual(changed(change), "yes", number)


class Site(storage.LocalFolders):
    """
    A site with six volunteers, each with one accepted recording of 20 seconds, and what it writes for them: the first
    is ONE. They were asked about the series s1 from 4 to 18 January 2027; its model was tested from 23 January to 22
    February.
    """

    ASKED, TRAINED, OPENED, TESTED, OVER = day(1, 4), day(1, 20), day(1, 22), day(1, 23), day(2, 23)
    PEOPLE = [f"{number}" * 16 for number in range(1, 7)]
    ONE = PEOPLE[0]

    def setUp(self):
        super().setUp()
        self.bucket = storage.bucket_with({})
        self.put("stats/rules.json", {"consent_minimum_version": "2026-12-31", "recording_wait_days": 30,
                                      "minimum_volunteers": 5, "maximum_share_percent": 50, "include_me_days": 14})
        self.put("stats/milestones.json", {"minimum_reached_at": "2026-11-15T00:00:00Z", "minimum_minutes": 1,
                                           "training_wait_days": 30})
        path = os.path.join(self.tmp.name, "line.wav")
        releases.write_wav(path, 20, sr=100)
        with open(path, "rb") as f:
            self.line = f.read()
        for volunteer in self.PEOPLE:
            self.put(f"volunteers/{volunteer}/consent.json", storage.consent(
                consent_version="2026-12-31", accepted_at="2026-12-31T10:00:00Z", credit_name=f"Name of {volunteer}"))
            self.record(volunteer, "r1")
        confirmed = mock.patch.object(imitation, "STATUS", "confirmed")
        confirmed.start()
        self.addCleanup(confirmed.stop)

    # what is stored

    def put(self, key, value):
        # what the site stores for a person is filled up to one size (writePadded in its src/storage.js)
        if re.fullmatch(r"volunteers/[^/]+/(trainings|model-tests)/.*(?<!/invited)\.json", key) and isinstance(value, dict):
            value = {**value, "pad": " " * 3000}
        self.bucket.client.objects.update(storage.bucket_with({key: (value, {})}).client.objects)

    def record(self, volunteer, name, reviewed_at="2026-12-10T00:00:00Z"):
        self.bucket.client.objects.update(storage.bucket_with({
            f"accepted/{volunteer}/{name}": (b"", {"seconds": "20"}),
            f"recordings/{volunteer}/{name}/recording.json": (storage.recording_json(id=name, reviewed_at=reviewed_at), {}),
            f"recordings/{volunteer}/{name}/s01_001.wav": (self.line, {})}).client.objects)

    def get(self, key):
        return self.bucket.read_json(key)

    def keys(self, part=""):
        return sorted(key for key in self.bucket.client.objects if part in key)

    def erase(self, volunteer, at, keeps=(), reason="withdrawn", **proof):
        """
        The deletion of an account: its record, with the proof of consent (proof: more in it), and then its data (keeps:
        parts of names that are still there).
        """
        self.put(f"erasures/{volunteer}.json", {"volunteer": volunteer, "erased_at": model_tests.stamp(at),
                                               "reason": reason, "consent": {"consent_version": "2026-12-31", **proof}})
        for key in self.keys(f"/{volunteer}/"):
            if not any(part in key for part in keeps):
                self.bucket.delete(key)

    # what people and the site do

    def include(self, volunteer, answer="in", at=None, series="s1"):
        at = model_tests.stamp(at or self.ASKED + datetime.timedelta(days=2))
        self.put(f"volunteers/{volunteer}/trainings/{series}/{at.replace(':', '-')}.json", {"answer": answer, "at": at})

    def ask(self, answers=None, series="s1"):
        """The question of a series, with these answers: {volunteer: answer}, or everybody says "in"."""
        record = model_tests.ask(self.bucket, series, self.ASKED)
        for volunteer, answer in (dict.fromkeys(self.PEOPLE, "in") if answers is None else answers).items():
            self.put(f"volunteers/{volunteer}/trainings/{series}/mails.json", {"asked_at": model_tests.stamp(self.ASKED)})
            self.include(volunteer, answer, series=series)
        return record

    def mail(self, test, **changes):
        for volunteer in model_tests.invitations(self.bucket).get(test, []):
            self.put(f"volunteers/{volunteer}/model-tests/{test}/mails.json", {
                "opened_at": model_tests.stamp(self.TESTED), "reminders": [],
                "closes_at": model_tests.stamp(self.TESTED + datetime.timedelta(days=30)), **changes})

    def answer(self, test, volunteer, answer="yes", at=None, **changes):
        at = model_tests.stamp(at or self.TESTED + datetime.timedelta(days=5))
        self.put(f"volunteers/{volunteer}/model-tests/{test}/answers/{at.replace(':', '-')}.json", {
            "answer": answer, "at": at, "model_sha256": self.get(f"model-tests/{test}.json")["model_sha256"], "keep": None,
            **changes})

    # what is on this computer

    def release(self, people=None, name="run", series="s1", weights=b"weights", recordings=("r1",)):
        """A run with a release that passed both automatic tests, made of these people's recordings. Returns its folder."""
        people = self.PEOPLE if people is None else people
        folder = os.path.join(self.tmp.name, "runs", name, "release")
        os.makedirs(folder)
        info = {"corpora": ["Volunteers"], "public": True,
                "runs": [{"started_at": "2027-01-20T07:00:00+0000", "corpora": ["Volunteers"],
                          "downloaded_at": self.TRAINED.isoformat(), "series": series}],
                "volunteer_recordings": sorted(f"v{one[:8]}_{recording}" for one in people for recording in recordings),
                "volunteer_ids": sorted(people), "volunteer_seconds": {f"v{one[:8]}": 20.0 for one in people}}
        sha256 = hashlib.sha256(weights).hexdigest()
        voice = publish.voice_record(
            info, voice="Toucan embedding GAN, voice 1", volunteers_compared=len(people), highest_similarity=0.1,
            threshold=0.25, model_audio_highest_similarity=0.2, model_audio_sentences=6, volunteers=len(people),
            largest_share_percent=round(100 / len(people), 1), rules={"minimum_volunteers": 5, "maximum_share_percent": 50.0},
            model_sha256=sha256, recordings_fetched_at=self.TRAINED.isoformat(), prepared_at="2027-01-20T12:00:00+00:00",
            release_test=imitation.report(model_sha256=sha256, **releases.passed(len(people))))
        for path, content in (("quenya_tts.pt", weights), ("MODEL_LICENSE.md", b"BigScience Open RAIL-M License"),
                              ("MODEL_CARD.md", b"x"), ("CREDITS.txt", b"x"), ("voice.json", json.dumps(voice).encode()),
                              ("../training.json", json.dumps(info).encode()),
                              ("../run.json", json.dumps({"started_at": self.TRAINED.isoformat()}).encode())):
            with open(os.path.join(folder, path), "wb") as f:
                f.write(content)
        return folder

    def change(self, folder, name, **changes):
        with open(os.path.join(folder, name), encoding="utf8") as f:
            value = json.load(f)
        with open(os.path.join(folder, name), "w", encoding="utf8") as f:
            json.dump({**value, **changes}, f)

    def with_test(self, answers=None, **release):
        """A release and its open test, with these answers ({volunteer: answer}; everybody else says yes)."""
        folder = self.release(**release)
        record = model_tests.open_test(self.bucket, folder, "s1", self.OPENED)
        self.mail(record["test"])
        for volunteer in model_tests.invitations(self.bucket)[record["test"]]:
            answer = (answers or {}).get(volunteer, "yes")
            if answer == "yes":  # the site takes no yes before the first audio left
                self.put(f"volunteers/{volunteer}/model-tests/{record['test']}/heard.json", {
                    "at": model_tests.stamp(self.TESTED), "model_sha256": record["model_sha256"]})
            if answer:
                self.answer(record["test"], volunteer, answer)
        return folder, record["test"]

    def verdict(self, test, now=None):
        return model_tests.read_test(self.bucket, test).verdict(now or self.OVER)

    def refused(self, said, call, *args, **options):
        with self.assertRaises(model_tests.Refused) as refused:
            call(*args, **options)
        self.assertIn(said, str(refused.exception))
        self.assertNamesNobody(str(refused.exception))

    def assertNamesNobody(self, text):
        for volunteer in self.PEOPLE:
            self.assertNotIn(volunteer[:8], text)
        self.assertNotIn("Name of", text)

    def command(self, module, *arguments, now=None):
        """Runs a command as at this moment. Returns (exit code, what it printed)."""
        printed = io.StringIO()

        class Clock(datetime.datetime):
            @classmethod
            def now(cls, tz=None):
                return now or self.OVER
        times = mock.Mock(wraps=datetime, datetime=Clock, timezone=datetime.timezone, timedelta=datetime.timedelta)
        with mock.patch.object(volunteers.Bucket, "from_environment", return_value=self.bucket), \
                mock.patch("sys.argv", [module.__name__, *arguments]), mock.patch.object(module, "datetime", times), \
                contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            try:
                module.main()
            except SystemExit as stop:
                return stop.code, printed.getvalue()
        return 0, printed.getvalue()


class IncludeMeTest(Site):

    def test_a_question_is_open_for_as_long_as_the_site_says(self):
        record = model_tests.ask(self.bucket, "2027-a", self.ASKED)
        self.assertEqual(record, {"series": "2027-a", "opened_at": "2027-01-04T06:00:00.000+00:00",
                                  "closes_at": "2027-01-18T06:00:00.000+00:00"})
        self.assertEqual(self.get("trainings/2027-a.json"), record)
        self.refused("already asked about", model_tests.ask, self.bucket, "2027-a", day(3, 1))
        self.assertEqual(self.get("trainings/2027-a.json"), record)
        # the question went missing, and the answers are there: they were to another question
        self.include(self.ONE, series="old")
        self.refused("answers for a series", model_tests.ask, self.bucket, "old", self.ASKED)

    def test_the_names_the_site_takes(self):
        for name in ("", "a/b", "../x", ".a", "a b", "é", "a" * 72, "a\n"):
            self.refused("cannot be the name of a series", model_tests.ask, self.bucket, name, self.ASKED)
        longest = model_tests.ask(self.bucket, "a" * 71, self.ASKED)["series"]
        self.assertTrue(model_tests.NAME.fullmatch(f"{longest}-1a2b3c4d"))
        self.assertEqual(len(self.keys("trainings/")), 1)

    def test_no_question_while_the_site_does_not_say_for_how_long(self):
        for days in (None, 13, "14", 14.0, True):
            self.put("stats/rules.json", {"include_me_days": days})
            self.refused("include_me_days", model_tests.ask, self.bucket, "s1", self.ASKED)
        self.bucket.delete("stats/rules.json")
        self.refused("include_me_days", model_tests.ask, self.bucket, "s1", self.ASKED)
        self.assertEqual(self.keys("trainings/"), [])
        self.put("stats/rules.json", {"include_me_days": 21})
        self.assertEqual(model_tests.ask(self.bucket, "s1", self.ASKED)["closes_at"], "2027-01-25T06:00:00.000+00:00")

    def test_which_answer_counts(self):
        record = self.ask({})
        closes = day(1, 18)
        before, late = closes - datetime.timedelta(milliseconds=1), closes
        for answers, result in (
                ([], None), ([("in", day(1, 5))], "in"), ([("out", day(1, 5))], "out"),
                ([("in", day(1, 5)), ("out", day(1, 6))], "out"), ([("out", day(1, 5)), ("in", day(1, 6))], "in"),
                ([("in", before)], "in"), ([("in", late)], None), ([("out", day(1, 5)), ("in", late)], "out"),
                ([("in", day(1, 5)), ("out", late)], "out"), ([("maybe", day(1, 5))], "out")):
            for key in self.keys(f"/{self.ONE}/trainings/"):
                self.bucket.delete(key)
            for answer, at in answers:
                self.include(self.ONE, answer, at)
            self.assertEqual(model_tests.training_answer(self.bucket, self.ONE, record), result, answers)
        place = f"volunteers/{self.ONE}/trainings/s1/"
        # the same time twice, or no readable time: not a yes
        self.include(self.ONE, "in", day(1, 6))
        self.put(f"{place}second.json", {"answer": "out", "at": model_tests.stamp(day(1, 6))})
        self.assertEqual(model_tests.training_answer(self.bucket, self.ONE, record), "out")
        self.include(self.ONE, "in", day(1, 7))
        self.assertEqual(model_tests.training_answer(self.bucket, self.ONE, record), "in")
        self.put(f"{place}undated.json", {"answer": "out"})
        self.assertEqual(model_tests.training_answer(self.bucket, self.ONE, record), "out")
        # an answer from before a deletion is over with it, also while the storage still holds it
        self.bucket.delete(f"{place}undated.json")
        self.put(f"erasures/{self.ONE}.json", {"volunteer": self.ONE, "erased_at": "2027-01-01T00:00:00Z",
                                              "written_at": "2027-01-08T00:00:00Z"})
        self.assertIsNone(model_tests.training_answer(self.bucket, self.ONE, record))
        self.include(self.ONE, "in", day(1, 9))
        self.assertEqual(model_tests.training_answer(self.bucket, self.ONE, record), "in")

    def test_a_no_under_a_later_series_takes_an_earlier_yes_back(self):
        # the site stores "taken back" under the latest series; the training of an earlier one may still be repeated
        record = self.ask()
        self.put("trainings/s2.json", {"series": "s2", "opened_at": "2027-03-01T06:00:00Z", "closes_at": "2027-03-15T06:00:00Z"})
        look = lambda: model_tests.training_answer(self.bucket, self.ONE, record)
        self.put(f"volunteers/{self.ONE}/trainings/s2/mails.json", {"asked_at": "2027-03-01T06:00:00Z"})
        self.assertEqual(look(), "in", "silence about another series says nothing about this one")
        self.include(self.ONE, "in", day(3, 2), series="s2")
        self.assertEqual(look(), "in")
        self.include(self.ONE, "out", day(4, 1), series="s2")
        self.assertEqual(look(), "out")
        self.include(self.ONE, "in", day(4, 2), series="s2")  # after s2 closed: it does not count, so the no still stands
        self.assertEqual(look(), "out")
        for key in self.keys(f"/{self.ONE}/trainings/s2/"):
            self.bucket.delete(key)
        self.include(self.ONE, "out", day(3, 2), series="s2")
        self.include(self.ONE, "in", day(3, 3), series="s2")
        self.assertEqual(look(), "in", "they changed that no while the question was open")
        self.bucket.delete("trainings/s2.json")
        self.assertEqual(look(), "out", "without the question, nothing shows that the later yes was in time")
        self.include(self.PEOPLE[1], "out", day(1, 3), series="s0")
        self.assertEqual(model_tests.training_answer(self.bucket, self.PEOPLE[1], record), "in", "an older no is over")

    def test_asked_says_numbers_and_nobody(self):
        answers = dict.fromkeys(self.PEOPLE[:4], "in")
        self.ask({**answers, self.PEOPLE[4]: "out"})
        code, printed = self.command(model_tests, "asked", "--series", "s1", now=day(1, 10))
        self.assertEqual(code, 0, printed)
        self.assertIn("is open. It closes on 2027-01-18", printed)
        self.assertIn("People with accepted recordings who can still sign in: 6. Asked by e-mail: 5.", printed)
        self.assertIn("Include me: 4. No, or taken back: 1. No answer yet: 1.", printed)
        self.assertNamesNobody(printed)
        self.put(f"volunteers/{self.ONE}/ended.json", {"ended_at": "2027-01-11T00:00:00Z"})
        self.assertIn("Include me: 3. No, or taken back: 1. No answer: 1.", self.command(model_tests, "asked", "--series", "s1")[1])
        self.assertEqual(self.command(model_tests, "asked", "--series", "s2")[0], 1)

    def test_no_training_before_the_question_is_closed_or_with_an_unclear_one(self):
        self.refused("nobody was asked", model_tests.Series, self.bucket, "s1", self.TRAINED)
        record = self.ask()
        self.refused("can still answer", model_tests.Series, self.bucket, "s1", day(1, 18) - datetime.timedelta(seconds=1))
        self.assertEqual(model_tests.Series(self.bucket, "s1", day(1, 18)).name, "s1")
        for wrong in ({"series": "s2"}, {"closes_at": None}, {"closes_at": "2027-01-04T06:00:00Z"}, {"opened_at": "x"}):
            self.put("trainings/s1.json", {**record, **wrong})
            self.refused("not complete", model_tests.Series, self.bucket, "s1", self.TRAINED)
        self.put("trainings/s1.json", b"[]")
        self.refused("no JSON object", model_tests.Series, self.bucket, "s1", self.TRAINED)
        self.refused("is not the name of a series", model_tests.Series, self.bucket, "../s1", self.TRAINED)


class TrainingDownloadTest(Site):

    def fetch(self, *options, now=None):
        code, printed = self.command(volunteers, "download", "-o", self.out, "--for-training", *options, now=now or self.TRAINED)
        path = os.path.join(self.out, "training-allowed.json")
        if not os.path.exists(path):
            return code, printed, None
        with open(path, encoding="utf8") as f:
            return code, printed, json.load(f)

    def test_only_those_who_said_include_me_are_fetched(self):
        self.ask({**dict.fromkeys(self.PEOPLE[1:], "in"), self.ONE: "out"})
        code, printed, mark = self.fetch("--series", "s1")
        self.assertEqual(code, 0, printed)
        self.assertEqual(mark["volunteer_ids"], self.PEOPLE[1:])
        self.assertEqual((mark["series"], mark["series_closed_at"]), ("s1", "2027-01-18T06:00:00.000+00:00"))
        self.assertFalse(os.path.exists(os.path.join(self.out, self.ONE)))
        self.assertIn("left out 1 volunteer: they did not say \"include me\" for the series s1", printed)
        self.assertNotIn(self.ONE[:8], printed, "who said no is not named")
        # quenya_tts.train takes this mark, on the same day only
        os.makedirs(self.corpus)
        os.rename(os.path.join(self.out, "training-allowed.json"), os.path.join(self.corpus, "training-allowed.json"))
        from quenya_tts import train
        self.assertIsNone(train.check_corpora(["Volunteers"], now=self.TRAINED))
        self.assertEqual(train.gate_series(["Volunteers"]), "s1")

    def test_nothing_is_fetched_before_the_question_is_closed_and_the_deletions_apply(self):
        self.assertIn("Training is not allowed yet: nobody was asked", self.fetch("--series", "s1")[1])
        self.ask()
        os.makedirs(os.path.join(self.out, self.ONE, "r1"))
        self.erase(self.ONE, day(1, 6))
        code, printed, mark = self.fetch("--series", "s1", now=day(1, 17))
        self.assertEqual((code, mark), (1, None))
        self.assertIn("Training is not allowed yet: people can still answer", printed)
        self.assertFalse(os.path.exists(os.path.join(self.out, self.ONE)), "the copies of a deleted account go anyway")
        self.assertEqual([name for name in os.listdir(self.out) if name in self.PEOPLE], [])

    def test_too_few_people_or_too_much_of_one_is_no_training(self):
        self.ask(dict.fromkeys(self.PEOPLE[:4], "in"))
        code, printed, mark = self.fetch("--series", "s1")
        self.assertEqual((code, mark), (1, None))
        self.assertIn("only 4 volunteers", printed)
        self.assertNotIn("prepare_corpus", printed, "nothing to go on with")
        self.include(self.PEOPLE[4])
        self.assertEqual(self.fetch("--series", "s1")[0], 0)
        for number in range(2, 7):
            self.record(self.ONE, f"r{number}")
        code, printed, mark = self.fetch("--series", "s1")
        self.assertEqual((code, mark), (1, None))
        self.assertIn("one volunteer has 60% of the speech", printed)

    def test_one_volunteer_alone_is_for_a_test_without_a_release(self):
        self.ask({self.ONE: "in"})
        code, printed, mark = self.fetch("--series", "s1")
        self.assertEqual((code, mark["volunteer_ids"]), (0, [self.ONE]), printed)

    def test_a_training_is_repeated_with_the_same_recordings_and_fewer_people(self):
        self.ask()
        silent = self.PEOPLE[5]
        _, test = self.with_test({silent: None})
        # after the training: a new recording of someone in it, that has waited long enough, and a new person
        self.record(self.ONE, "r2")
        new = "a" * 16
        self.put(f"volunteers/{new}/consent.json", storage.consent(consent_version="2026-12-31"))
        self.record(new, "r1")
        self.include(new, "in")
        now = self.OVER
        self.assertIn(f"the model test {test} of this series is not over yet", self.fetch("--series", "s1", now=now)[1])
        self.assertIn("is not over yet", self.fetch("--series", "s1", "--without-test", test, now=now)[1])
        self.mail(test, closed_at=model_tests.stamp(self.OVER))  # the site's daily step
        code, printed, mark = self.fetch("--series", "s1", now=now)
        self.assertEqual((code, mark), (1, None))
        self.assertIn(f"say which test, with --without-test. The tests of this series: {test}", printed)
        code, printed, mark = self.fetch("--series", "s1", "--without-test", test, now=now)
        self.assertEqual(code, 0, printed)
        self.assertEqual(mark["volunteer_ids"], self.PEOPLE[:5])
        self.assertEqual(mark["recordings"], [f"v{volunteer[:8]}_r1" for volunteer in self.PEOPLE[:5]])
        self.assertIn("left out 1 volunteer: they said no in a model test of this series, or did not answer in their time",
                      printed)
        self.assertIn("left out 1 volunteer: their recordings did not train the model of that test", printed)
        self.assertIn("left out 1 recording: the model of the earlier test was not trained on it", printed)
        self.assertNotIn(silent[:8], printed)
        # two people fewer: the group is checked again
        self.answer(test, self.ONE, "taken_back", at=self.OVER)
        code, printed, mark = self.fetch("--series", "s1", "--without-test", test, now=now)
        self.assertEqual((code, mark), (1, None))
        self.assertIn("only 4 volunteers", printed)

    def test_who_may_be_in_a_repeated_training(self):
        self.ask()
        no, back, silent, late, gone, ended = self.PEOPLE
        _, test = self.with_test({no: "no", back: "yes", silent: None, late: None})
        self.answer(test, back, "taken_back", at=day(2, 1))
        self.answer(test, late, "yes", at=day(2, 22))  # the moment the days are over
        self.mail(test, closed_at=model_tests.stamp(self.OVER))
        series = model_tests.Series(self.bucket, "s1", self.OVER, test)
        self.assertIn("said no in a model test of this series, or did not answer in their time", series.problem(silent))
        self.assertEqual([series.problem(volunteer) is None for volunteer in self.PEOPLE], [False] * 4 + [True] * 2)
        self.put(f"volunteers/{ended}/ended.json", {"ended_at": "2027-02-01T00:00:00Z"})
        self.assertIsNotNone(series.problem(ended))
        self.put(f"erasures/{gone}.json", {"volunteer": gone, "erased_at": "2027-02-01T00:00:00Z"})
        self.assertIsNotNone(series.problem(gone))
        self.put(f"volunteers/{no}/trainings/s1/odd.json", b"nothing")
        self.assertEqual(series.problem(no), "their answers cannot be read")

    def test_whoever_still_had_time_when_the_test_closed_stays_in(self):
        self.ask()
        no, waiting, unasked, unclear, over, kept = self.PEOPLE
        _, test = self.with_test({no: "no", waiting: None, unasked: None, unclear: None, over: None, kept: None})
        self.answer(test, kept, "no", at=day(1, 31), keep=True)
        closed = model_tests.stamp(day(1, 30))
        self.mail(test, closed_at=closed)  # one early no closed it for all
        place = lambda volunteer: f"volunteers/{volunteer}/model-tests/{test}/mails.json"
        self.put(place(unasked), {"closed_at": closed})
        self.put(place(unclear), {**self.get(place(unclear)), "closes_at": "soon"})
        self.put(place(over), {**self.get(place(over)), "closes_at": closed})
        # long after everybody's time: what counts is the day the test closed
        series = model_tests.Series(self.bucket, "s1", day(6, 1), test)
        self.assertEqual([volunteer for volunteer in self.PEOPLE if series.problem(volunteer) is None], [waiting, unasked])
        # closed by the tool, before the site wrote it to everyone: the earliest time counts
        self.mail(test, closed_at=model_tests.stamp(self.OVER))
        self.assertIsNotNone(model_tests.Series(self.bucket, "s1", day(6, 1), test).problem(waiting))
        self.put(f"model-tests/{test}-closed.json", {"at": closed})
        self.assertIsNone(model_tests.Series(self.bucket, "s1", day(6, 1), test).problem(waiting))
        # nothing says readably when it was closed: the days up to now count
        self.put(f"model-tests/{test}-closed.json", {"at": "then"})
        self.mail(test, closed_at="then")
        self.assertIsNone(model_tests.Series(self.bucket, "s1", day(2, 1), test).problem(waiting))
        self.assertIsNotNone(model_tests.Series(self.bucket, "s1", day(6, 1), test).problem(waiting))

    def test_after_one_early_no_the_others_are_trained_on_and_asked_again(self):
        self.ask()
        _, test = self.with_test({self.ONE: "no", **dict.fromkeys(self.PEOPLE[1:])})
        self.mail(test, closed_at=model_tests.stamp(day(1, 30)))
        code, printed, mark = self.fetch("--series", "s1", "--without-test", test, now=day(1, 31))
        self.assertEqual(code, 0, printed)
        self.assertEqual(mark["volunteer_ids"], self.PEOPLE[1:])
        folder = self.release(self.PEOPLE[1:], name="again", weights=b"again")
        second = model_tests.open_test(self.bucket, folder, "s1", day(2, 1))["test"]
        self.assertEqual(sorted(model_tests.invitations(self.bucket)[second]), self.PEOPLE[1:])
        self.assertEqual(self.verdict(second, day(2, 2)), "open")

    def test_include_me_taken_back_after_the_question_closed_counts(self):
        self.ask()
        self.include(self.ONE, "out", at=day(1, 19))
        code, printed, mark = self.fetch("--series", "s1")
        self.assertEqual((code, mark["volunteer_ids"]), (0, self.PEOPLE[1:]), printed)
        self.assertIn("did not say \"include me\" for the series s1, or took it back", printed)
        # the same while their recordings are being fetched
        read, second = self.bucket.read, self.PEOPLE[1]
        self.record(self.ONE, "r2")
        for key in self.keys(f"/{self.ONE}/trainings/s1/2027-01-19"):
            self.bucket.delete(key)

        def then_taken_back(key):
            if key == f"recordings/{second}/r1/s01_001.wav":
                self.include(second, "out", at=self.TRAINED)
            return read(key)
        import shutil
        shutil.rmtree(self.out)
        with mock.patch.object(self.bucket, "read", then_taken_back):
            code, printed, mark = self.fetch("--series", "s1")
        self.assertEqual((code, mark["volunteer_ids"]), (0, [self.ONE, *self.PEOPLE[2:]]), printed)
        self.assertFalse(os.path.exists(os.path.join(self.out, second)))
        self.assertNotIn(second[:8], printed)

    def test_a_second_download_into_the_same_folder_does_not_say_who_was_left_out(self):
        self.ask()
        self.assertEqual(self.fetch("--series", "s1")[0], 0)
        self.include(self.ONE, "out", at=self.TRAINED)
        code, printed, mark = self.fetch("--series", "s1")
        self.assertEqual((code, mark["volunteer_ids"]), (0, self.PEOPLE[1:]), printed)
        self.assertFalse(os.path.exists(os.path.join(self.out, self.ONE)))
        self.assertIn("deleted the local copies of 1 recording of 1 volunteer: this download does not use them", printed)
        self.assertNotIn(self.ONE[:8], printed)

    def test_no_repeated_training_when_it_is_not_clear_what_to_repeat(self):
        self.ask()
        _, test = self.with_test()
        look = lambda without: model_tests.Series(self.bucket, "s1", self.OVER, without)
        self.refused("everyone said yes to the model", look, test)
        self.answer(test, self.ONE, "no", at=day(2, 22))
        self.refused("not over yet", look, test)  # until the site closes it, they can still change their mind
        model_tests.close(self.bucket, test, self.OVER)
        self.refused("there is no model test 't2'", look, "t2")
        self.refused("say which test", look, None)
        self.assertEqual(set(look(test).repeated), set(self.PEOPLE))
        place = f"volunteers/{self.ONE}/model-tests/{test}/invited.json"
        invited = self.get(place)
        for recordings in (None, [], "r1", ["../r1"], [1]):
            self.put(place, {**invited, "recordings": recordings})
            self.refused("do not say which recordings", look, test)
        self.put(place, invited)
        # a published model ends its series, also when it was taken down
        self.put(f"model-tests/{test}-published.json", {"at": "2027-02-23T00:00:00Z"})
        self.refused("the next training is a new series", look, test)

    def test_someone_who_said_no_in_any_test_of_the_series_stays_out(self):
        self.ask()
        _, first = self.with_test({self.ONE: "no"})
        model_tests.close(self.bucket, first, day(1, 30))
        # the training repeated without them: everybody said yes, and it was closed for another reason
        folder = self.release(self.PEOPLE[1:], name="second", weights=b"second")
        second = model_tests.open_test(self.bucket, folder, "s1", day(1, 31))["test"]
        model_tests.close(self.bucket, second, self.OVER)
        for test in (first, second):
            series = model_tests.Series(self.bucket, "s1", self.OVER, test)
            self.assertIsNotNone(series.problem(self.ONE), test)

    def test_someone_who_takes_back_a_yes_while_their_recordings_are_fetched_is_taken_out(self):
        self.ask()
        _, test = self.with_test()
        model_tests.close(self.bucket, test, self.OVER)
        read = self.bucket.read

        def then_taken_back(key):
            if key == f"recordings/{self.ONE}/r1/s01_001.wav":
                self.answer(test, self.ONE, "taken_back", at=self.OVER)
            return read(key)
        self.bucket.read = then_taken_back
        code, printed, mark = self.fetch("--series", "s1", "--without-test", test, now=self.OVER)
        self.assertEqual(code, 0, printed)
        self.assertEqual(mark["volunteer_ids"], self.PEOPLE[1:])
        self.assertFalse(os.path.exists(os.path.join(self.out, self.ONE)))

    def test_a_machine_is_only_paid_for_when_enough_people_are_in(self):
        ask = lambda *options, now=self.TRAINED: volunteers.training_problem(self.bucket, "s1", *options, now=now)
        self.assertIn("nobody was asked", ask())
        self.ask(dict.fromkeys(self.PEOPLE[:5], "in"))
        self.assertIsNone(ask())
        self.assertIn("could use is 5, and a test without a release is for the maintainer alone", ask(None, True))
        self.assertIn("can still answer", ask(now=day(1, 17)))
        self.put(f"volunteers/{self.ONE}/ended.json", {"ended_at": "2027-01-11T00:00:00Z"})
        self.assertIn("could use is 4, and a release needs at least 5", ask())
        self.put("stats/milestones.json", {"minimum_reached_at": "2027-01-01T00:00:00Z", "minimum_minutes": 1})
        self.assertIn("the waiting period", ask())
        for volunteer in self.PEOPLE[1:]:
            self.include(volunteer, "out", day(1, 12))
        self.put("stats/milestones.json", {"minimum_reached_at": "2026-11-01T00:00:00Z", "minimum_minutes": 1})
        self.bucket.delete(f"volunteers/{self.ONE}/ended.json")
        self.assertIsNone(ask(None, True))
        self.assertIn("could use is 1,", ask())
        for key in self.keys(".wav"):
            self.assertTrue(key.startswith("recordings/"))
        self.assertFalse(os.path.exists(self.out), "nothing was fetched")


class OpenTest(Site):

    def setUp(self):
        super().setUp()
        self.ask()

    def open(self, folder, series="s1", now=None):
        return model_tests.open_test(self.bucket, folder, series, now or self.OPENED)

    def assertNothingWritten(self):
        self.assertEqual(self.keys("model-tests/"), [])

    def test_everyone_whose_recordings_trained_it_is_asked(self):
        folder = self.release(recordings=("r1", "r_2"))
        code, printed = self.command(model_tests, "open", "--release", folder, "--series", "s1", now=self.OPENED)
        self.assertEqual(code, 0, printed)
        sha256 = hashlib.sha256(b"weights").hexdigest()
        name = f"s1-{sha256[:8]}"
        self.assertIn(f"The model test {name} is open, for 6 volunteers.", printed)
        self.assertNamesNobody(printed)
        record = self.get(f"model-tests/{name}.json")
        self.assertEqual({key: record[key] for key in record if key != "results"}, {
            "test": name, "series": "s1", "model_sha256": sha256, "opened_at": "2027-01-22T06:00:00.000+00:00",
            "volunteers": 6, "seconds": 120.0, "voice_sha256": file_sha256(os.path.join(folder, "voice.json"))})
        self.assertNamesNobody(json.dumps(record))
        for volunteer in self.PEOPLE:
            invited = self.get(f"volunteers/{volunteer}/model-tests/{name}/invited.json")
            self.assertEqual({key: invited[key] for key in invited if key != "pad"}, {
                "test": name, "series": "s1", "model_sha256": sha256, "opened_at": record["opened_at"],
                "recordings": ["r1", "r_2"]})
        self.assertEqual(len(self.keys("model-tests/")), 7)
        test = model_tests.read_test(self.bucket, name)
        self.assertIsNone(test.problem())
        self.assertEqual(test.verdict(self.OPENED), "open")
        self.refused("has a test already", self.open, folder)

    def test_an_invitation_has_the_same_size_for_everybody(self):
        # the size is all that someone without the key sees: it must not show who recorded much
        def sizes(name, *many):
            folder = self.release(name=name, weights=name.encode())
            voice, people, info = model_tests.read_release(folder)
            for volunteer, count in zip(self.PEOPLE, many):
                people[volunteer] = [f"recording-{number:04}" for number in range(count)]
            with mock.patch.object(model_tests, "read_release", return_value=(voice, people, info)):
                test = self.open(folder)["test"]
            for person in model_tests.read_test(self.bucket, test).people:
                self.assertEqual(person["invited"]["recordings"], people[person["volunteer"]])
            found = {size for key, size in self.bucket.keys("volunteers/") if key.endswith(f"/{test}/invited.json")}
            for key in self.keys("model-tests/"):
                self.bucket.delete(key)  # or the next test of this series would have to wait
            return found
        self.assertEqual(sizes("few", 1, 2, 30), {model_tests.PADDED_TO})
        self.assertEqual(sizes("many", 1, 2, 300), {2 * model_tests.PADDED_TO}, "too long for one: then for all")

    def test_what_is_filled_up_says_the_same_to_every_reader(self):
        values = [{"a": "x" * length, "b": "é"} for length in (0, 1, 5000)]
        for value, data in zip(values, model_tests.padded(values), strict=True):
            self.assertEqual(len(data), 2 * model_tests.PADDED_TO)
            self.assertEqual({key: one for key, one in json.loads(data).items() if key != "pad"}, value)
        # the outcome of a test, with the filling and without it
        with open(CASES, encoding="utf8") as f:
            cases = json.load(f)["cases"]
        fill = lambda record: None if record is None else {**record, "pad": " " * 100}
        for case in cases:
            people = [{**person, "invited": fill(person["invited"]), "mails": fill(person["mails"]),
                       "answers": [fill(answer) for answer in person["answers"]]} for person in case["people"]]
            self.assertEqual(model_tests.verdict(case["test"], case["closed"], people, volunteers.parse_time(case["now"])),
                             case["verdict"], case["name"])

    def test_the_record_comes_last(self):
        written = []
        write = self.bucket.write
        self.bucket.write = lambda key, *rest: (written.append(key), write(key, *rest))
        name = self.open(self.release())["test"]
        self.assertEqual(written[-1], f"model-tests/{name}.json", "the site shows nothing before it is there")
        self.assertEqual(len(written), 7)

    def test_both_automatic_tests_must_be_passed_by_this_very_file(self):
        folder = self.release()
        with mock.patch.object(imitation, "STATUS", "provisional"):
            self.refused("provisional", self.open, folder)
        self.change(folder, "voice.json", highest_similarity=0.3)
        self.refused("sounds like one of the volunteers", self.open, folder)
        self.change(folder, "voice.json", highest_similarity=0.1)
        with open(os.path.join(folder, "quenya_tts.pt"), "ab") as f:
            f.write(b"x")
        self.refused("about another model file", self.open, folder)
        self.assertNothingWritten()

    def test_the_private_note_must_be_the_one_of_this_release_and_name_everyone(self):
        folder = self.release()
        run = os.path.dirname(folder)
        with open(os.path.join(run, "training.json"), encoding="utf8") as f:
            info = json.load(f)
        other = "7" * 16
        for number, (changes, said) in enumerate((
                ({"volunteer_ids": self.PEOPLE[1:]}, "not the one of this release"),
                ({"volunteer_ids": [*self.PEOPLE, other]}, "does not name everyone"),
                ({"volunteer_ids": [*self.PEOPLE[1:], other], "volunteer_seconds": {
                    **info["volunteer_seconds"], f"v{other[:8]}": 1.0}}, "does not name everyone"),
                ({"volunteer_ids": [*self.PEOPLE[1:], self.ONE[:8]]}, "does not name everyone"),
                ({"volunteer_ids": None}, "not the one of this release"),
                ({"volunteer_recordings": info["volunteer_recordings"][1:]}, "not the one of this release"),
                ({"volunteer_recordings": ["r1", *info["volunteer_recordings"][1:]]}, "not the one of this release"),
                ({"runs": []}, "not the one of this release"), ({"never_publish": True}, "can never be published"),
                ({"corpora": ["Volunteers", "Atanquesta"]}, "may not be published"),
                ({"runs": [{**info["runs"][0], "series": "s0"}]}, "not trained for the series s1"),
                ({"runs": [{key: value for key, value in info["runs"][0].items() if key != "series"}]},
                 "not trained for the series s1"))):
            with self.subTest(number=number):
                with open(os.path.join(run, "training.json"), "w", encoding="utf8") as f:
                    json.dump({**info, **changes}, f)
                self.refused(said, self.open, folder)
        os.rename(os.path.join(run, "training.json"), os.path.join(folder, "training.json"))
        self.refused("move it one folder up", self.open, folder)
        os.remove(os.path.join(folder, "training.json"))
        self.refused("unknown whose recordings", self.open, folder)
        self.assertNothingWritten()

    def test_nobody_is_asked_when_someone_in_the_model_cannot_or_did_not_say_yes(self):
        folder = self.release()
        self.refused("nobody was asked about a series 's9'", model_tests.Series, self.bucket, "s9", self.OPENED)
        self.include(self.ONE, "out", day(1, 10))
        self.refused("did not say \"include me\"", self.open, folder)
        self.include(self.ONE, "in", day(1, 11))
        self.put(f"volunteers/{self.ONE}/ended.json", {"ended_at": "2027-01-21T00:00:00Z"})
        self.refused("cannot say yes", self.open, folder)
        self.bucket.delete(f"volunteers/{self.ONE}/ended.json")
        self.erase(self.ONE, day(1, 21), keeps=("consent.json", "trainings"))
        self.refused("cannot say yes", self.open, folder)
        self.assertNothingWritten()

    def test_someone_who_took_include_me_back_after_the_training_is_asked_like_everyone(self):
        folder = self.release()
        self.include(self.ONE, "out", self.TRAINED)  # the model may hold them no more than up to this moment
        self.include(self.ONE, "out", self.TRAINED + datetime.timedelta(hours=1))
        self.refused("before it was trained", self.open, folder)
        self.assertNothingWritten()
        self.bucket.delete(self.keys(f"/{self.ONE}/trainings/s1/2027-01-20T06")[0])
        self.assertEqual(self.open(folder)["volunteers"], 6, "a no of theirs in the test stops the model")

    def test_someone_who_said_no_to_an_earlier_model_of_the_series_is_not_asked_about_another(self):
        folder = self.release(name="other", weights=b"trained at the same time")
        _, test = self.with_test({self.ONE: "no"})
        self.refused("is not over yet", self.open, folder)
        model_tests.close(self.bucket, test, day(1, 30))
        self.refused("an earlier test of it", self.open, folder, now=day(1, 31))
        without = self.release(self.PEOPLE[1:], name="without", weights=b"without them")
        self.assertEqual(self.open(without, now=day(1, 31))["volunteers"], 5)

    def test_an_account_deleted_while_the_test_is_opened_leaves_nothing_behind(self):
        folder = self.release()
        write = self.bucket.write
        for number in range(1, 7):
            for when in ("before", "after"):
                with self.subTest(write=number, when=when):
                    written = []
                    kept = dict(self.bucket.client.objects)

                    def writes(key, *rest):
                        written.append(key)
                        if len(written) == number and when == "before":
                            self.erase(self.ONE, self.OPENED + datetime.timedelta(seconds=1))
                        write(key, *rest)
                        if len(written) == number and when == "after":
                            # the deletion had listed what it deletes before this object was there
                            invited = f"/{self.ONE}/model-tests/"
                            self.erase(self.ONE, self.OPENED + datetime.timedelta(seconds=1), keeps=(invited,))
                    with mock.patch.object(self.bucket, "write", writes):
                        self.refused("cannot say yes", self.open, folder)
                    self.assertNothingWritten()
                    self.bucket.client.objects = kept

    def test_nothing_is_written_for_an_account_that_was_deleted_a_moment_before(self):
        folder, second = self.release(), self.PEOPLE[1]
        written, write = [], self.bucket.write

        def writes(key, *rest):
            written.append(key)
            write(key, *rest)
            self.erase(second, self.OPENED + datetime.timedelta(seconds=1))
        with mock.patch.object(self.bucket, "write", writes):
            self.refused("cannot say yes", self.open, folder)
        self.assertEqual([key.split("/")[1] for key in written], [self.ONE])
        self.assertNothingWritten()

    def test_what_was_written_goes_again_when_the_storage_fails(self):
        folder = self.release()
        write = self.bucket.write
        for number in (1, 4, 7):  # the last one is the record of the test: it arrives, and the answer is lost
            written = []

            def writes(key, *rest):
                written.append(key)
                write(key, *rest)
                if len(written) == number:
                    raise ConnectionError("lost")
            with mock.patch.object(self.bucket, "write", writes), self.assertRaises(ConnectionError):
                self.open(folder)
            self.assertNothingWritten()
        # and when it cannot even be deleted, that is said
        printed = io.StringIO()
        with mock.patch.object(self.bucket, "write", writes), \
                mock.patch.object(self.bucket, "delete", side_effect=ConnectionError("lost")), \
                contextlib.redirect_stdout(printed), self.assertRaises(ConnectionError):
            written.clear()
            self.open(folder)
        self.assertIn("!!! 7 of the 7 objects", printed.getvalue())
        self.assertNamesNobody(printed.getvalue())


class PublicationTest(Site):

    def setUp(self):
        super().setUp()
        self.ask()

    def may_publish(self, folder, now=None):
        code, printed = self.command(model_tests, "may-publish", "--release", folder, now=now)
        self.assertNamesNobody(printed)
        return code, printed

    def test_a_model_may_be_published_when_everything_holds_and_not_before(self):
        folder, test = self.with_test()
        code, printed = self.may_publish(folder, now=day(2, 21))
        self.assertEqual(code, 1)
        self.assertIn(f"The verdict of the model test {test} is still open", printed)
        code, printed = self.may_publish(folder)
        self.assertEqual(code, 0, printed)
        self.assertIn(f"published --test {test}", printed)
        self.assertIn("cannot see the rest", printed)
        self.assertNotIn("!!!", printed)

    def test_everything_is_looked_up_again(self):
        folder, test = self.with_test()
        kept = dict(self.bucket.client.objects)
        self.assertEqual(self.may_publish(folder)[0], 0)
        for case, change in {
                "taken back": lambda: self.answer(test, self.ONE, "taken_back", at=self.OVER),
                "deleted": lambda: self.erase(self.ONE, day(2, 20)),
                "ended": lambda: self.put(f"volunteers/{self.ONE}/ended.json", {"ended_at": "2027-02-20T00:00:00Z"}),
                "closed": lambda: model_tests.close(self.bucket, test, self.OVER),
                "closed by the site": lambda: self.mail(test, closed_at="2027-02-22T07:00:00Z"),
                "no record": lambda: self.bucket.delete(f"model-tests/{test}.json"),
                "no results": lambda: self.put(f"model-tests/{test}.json", {
                    **self.get(f"model-tests/{test}.json"), "results": {}}),
                "a failed result": lambda: self.put(f"model-tests/{test}.json", {
                    **self.get(f"model-tests/{test}.json"), "results": {"all": [{"passed": False}]}}),
                "a yes from someone who never heard it": lambda: self.bucket.delete(
                    f"volunteers/{self.ONE}/model-tests/{test}/heard.json"),
                "a yes from someone who heard another file": lambda: self.put(
                    f"volunteers/{self.ONE}/model-tests/{test}/heard.json", {"at": "2027-01-24T00:00:00Z", "model_sha256": "0" * 64}),
                "two tests": lambda: self.put("model-tests/other.json", self.get(f"model-tests/{test}.json")),
                "an answer that is no object": lambda: self.put(
                    f"volunteers/{self.ONE}/model-tests/{test}/answers/x.json", b"[]")}.items():
            with self.subTest(case=case):
                change()
                code, printed = self.may_publish(folder)
                self.assertEqual(code, 1, printed)
                self.assertIn("must NOT be published", printed)
                self.bucket.client.objects = dict(kept)
        self.assertEqual(self.may_publish(folder)[0], 0)
        # a second record with the same model, whichever comes first
        self.put(f"model-tests/{test}x.json", self.get(f"model-tests/{test}.json"))
        self.assertIn("!!! More than one model test was opened for this exact model file.", self.may_publish(folder)[1])

    def test_the_folder_must_hold_the_very_file_and_everything_that_goes_with_it(self):
        folder, _ = self.with_test()
        with mock.patch.object(imitation, "STATUS", "provisional"):
            self.assertIn("provisional", self.may_publish(folder)[1])
        os.rename(os.path.join(folder, "CREDITS.txt"), os.path.join(folder, "x"))
        code, printed = self.may_publish(folder)
        self.assertEqual(code, 1)
        self.assertIn("!!! CREDITS.txt is missing.", printed)
        os.rename(os.path.join(folder, "x"), os.path.join(folder, "CREDITS.txt"))
        # another release that nobody was asked about, and one whose private note is not there
        other = self.release(name="other", weights=b"other")
        self.assertIn("!!! No model test was opened for this exact model file.", self.may_publish(other)[1])
        os.remove(os.path.join(os.path.dirname(folder), "training.json"))
        code, printed = self.may_publish(folder)
        self.assertEqual(code, 1)
        self.assertIn("unknown whose recordings", printed)
        self.assertEqual(self.may_publish(os.path.join(self.tmp.name, "nowhere"))[0], 1)

    def test_a_voice_json_that_changed_since_the_test_was_opened_is_refused(self):
        folder, _ = self.with_test()
        path = os.path.join(folder, "voice.json")
        with open(path, "rb") as f:
            before = f.read()
        for changes in ({"highest_similarity": -1}, {"prepared_at": "2027-01-21T12:00:00+00:00"},
                        {"rules": {"minimum_volunteers": 5, "maximum_share_percent": 40.0}}):
            self.change(folder, "voice.json", **changes)
            code, printed = self.may_publish(folder)
            self.assertEqual(code, 1, changes)
            self.assertEqual(printed.count("!!!"), 1, printed)
            self.assertIn("!!! Its voice.json is not the one that the model test was opened with.", printed)
            with open(path, "wb") as f:
                f.write(before)
        self.assertEqual(self.may_publish(folder)[0], 0)

    def test_nothing_else_may_be_in_the_folder(self):
        folder, _ = self.with_test()
        os.makedirs(os.path.join(folder, "private"))
        self.assertIn("move this away: private.", self.may_publish(folder)[1])
        self.assertEqual(self.may_publish(folder)[0], 1)

    def test_the_people_in_the_test_must_be_those_in_the_model(self):
        folder, test = self.with_test()
        for name in ("invited.json", "mails.json"):
            self.put(f"volunteers/{'7' * 16}/model-tests/{test}/{name}", self.get(f"volunteers/{self.ONE}/model-tests/{test}/{name}"))
        for key in self.keys(f"/{self.ONE}/model-tests/{test}/answers/"):
            self.put(key.replace(self.ONE, "7" * 16), self.get(key))
        self.put(f"volunteers/{'7' * 16}/consent.json", self.get(f"volunteers/{self.ONE}/consent.json"))
        for key in self.keys(f"/{self.ONE}/model-tests/"):
            self.bucket.delete(key)
        self.assertEqual(self.verdict(test), "yes", "six people, six times yes")
        code, printed = self.may_publish(folder)
        self.assertEqual(code, 1)
        self.assertIn("not exactly those whose recordings trained it", printed)

    def test_a_publication_is_noted_only_after_a_yes(self):
        _, test = self.with_test()
        code, printed = self.command(model_tests, "published", "--test", test, now=day(2, 1))
        self.assertEqual(code, 1)
        self.assertIn("still open", printed)
        self.assertIn("take it down now", printed)
        self.assertEqual(self.keys("-published"), [])
        self.assertEqual(self.command(model_tests, "published", "--test", test)[0], 0)
        self.assertEqual(self.get(f"model-tests/{test}-published.json"), {"at": "2027-02-23T06:00:00.000+00:00"})
        self.assertIn("noted already, on 2027-02-23", self.command(model_tests, "published", "--test", test, now=day(3, 1))[1])
        self.assertEqual(self.get(f"model-tests/{test}-published.json")["at"], "2027-02-23T06:00:00.000+00:00")
        # taken down
        self.assertIn("counts as taken down", self.command(model_tests, "close", "--test", test, now=day(3, 1))[1])
        self.assertIn("closed already, since 2027-03-01", self.command(model_tests, "close", "--test", test, now=day(3, 2))[1])
        self.assertIn("is closed", self.command(model_tests, "published", "--test", test)[1])
        self.assertEqual(self.get(f"model-tests/{test}-closed.json"), {"at": "2027-03-01T06:00:00.000+00:00"})

    def test_a_closed_test_never_gives_a_yes(self):
        folder, test = self.with_test()
        self.assertIn("never published", self.command(model_tests, "close", "--test", test)[1])
        self.assertEqual(self.verdict(test), "no")
        self.assertEqual(self.command(model_tests, "published", "--test", test)[0], 1)
        for name in ("nothing", f"{test}-closed", "../x", ""):
            for command in ("close", "published", "status"):
                self.assertEqual(self.command(model_tests, command, "--test", name)[0], 1, (command, name))

    def test_a_test_is_closed_for_a_no_only_when_it_can_no_longer_be_changed(self):
        _, test = self.with_test({self.ONE: None})
        self.answer(test, self.ONE, "no", at=day(2, 1))
        code, printed = self.command(model_tests, "close", "--test", test, now=day(2, 2, hour=5))
        self.assertEqual(code, 1)
        self.assertIn("close the test after 2027-02-02T06:00:00.000+00:00", printed)
        self.assertNamesNobody(printed)
        self.assertEqual(self.keys("-closed"), [])
        # the choice to keep the recordings is a newer record, and no new no
        self.answer(test, self.ONE, "no", at=day(2, 1, hour=20), keep=True)
        # a second no does not make the first one wait longer; and a test that is over anyway needs no waiting
        self.answer(test, self.PEOPLE[1], "no", at=day(2, 2, hour=5))
        kept = dict(self.bucket.client.objects)
        self.assertEqual(self.command(model_tests, "close", "--test", test, now=day(2, 2))[0], 0)
        self.bucket.client.objects = dict(kept)
        self.erase(self.PEOPLE[2], day(2, 1))
        self.assertEqual(self.command(model_tests, "close", "--test", test, now=day(2, 1, hour=7))[0], 0)
        # somebody else's time ran out: the model cannot be published whatever becomes of the no
        self.bucket.client.objects = dict(kept)
        for key in self.keys(f"/{self.PEOPLE[2]}/model-tests/{test}/answers/"):
            self.bucket.delete(key)
        self.mail(test, closes_at="2027-02-01T06:30:00Z")
        self.assertEqual(self.command(model_tests, "close", "--test", test, now=day(2, 1, hour=7))[0], 0)

    def test_a_published_model_is_taken_down_without_waiting(self):
        _, test = self.with_test()
        model_tests.note_published(self.bucket, test, self.OVER)
        self.answer(test, self.ONE, "taken_back", at=day(3, 1))
        self.assertIn("counts as taken down", self.command(model_tests, "close", "--test", test, now=day(3, 1, hour=7))[1])

    def test_list_shows_the_open_tests_and_changes_nothing(self):
        code, printed = self.command(model_tests, "list")
        self.assertEqual((code, printed), (0, "Open model tests: 0. Over or published: 0.\n"))
        _, test = self.with_test({self.ONE: "no", self.PEOPLE[1]: None})
        place = f"volunteers/{self.PEOPLE[1]}/model-tests/{test}/mails.json"
        self.put(place, {**self.get(place), "closes_at": "2027-02-25T06:00:00Z"})
        kept = dict(self.bucket.client.objects)
        code, printed = self.command(model_tests, "list", now=day(2, 1))
        self.assertEqual(code, 0)
        self.assertEqual(printed, (
            "Open model tests: 1. Over or published: 0.\n"
            f"{test}: opened on 2027-01-22T06:00:00.000+00:00. Volunteers: 6, asked by e-mail: 6. Yes: 4. No, or a yes taken "
            "back: 1. No answer that counts: 1. Days over: the first person's on 2027-02-22T06:00:00.000+00:00, the last "
            "one's on 2027-02-25T06:00:00.000+00:00. Verdict: no\n"))
        self.assertEqual(self.bucket.client.objects, kept)
        self.put(f"model-tests/{test}-published.json", {"at": "2027-02-23T06:00:00Z"})
        self.assertEqual(self.command(model_tests, "list")[1], "Open model tests: 0. Over or published: 1.\n")
        self.bucket.delete(f"model-tests/{test}-published.json")
        self.mail(test, closed_at="2027-02-02T06:00:00Z")
        self.assertEqual(self.command(model_tests, "list")[1], "Open model tests: 0. Over or published: 1.\n")

    def test_status_says_numbers_and_the_verdict(self):
        _, test = self.with_test({self.PEOPLE[1]: None, self.PEOPLE[2]: None})
        code, printed = self.command(model_tests, "status", "--test", test, now=day(2, 1))
        self.assertEqual(code, 0)
        self.assertIn("Volunteers in the model: 6. Asked by e-mail: 6. Heard it: 4.", printed)
        self.assertIn("Yes: 4. No, or a yes taken back: 0. No answer that counts: 2. Account gone or invitation ended: 0.",
                      printed)
        self.assertIn("Everybody's days are over on 2027-02-22", printed)
        self.assertTrue(printed.endswith("Verdict: open\n"))
        self.assertNamesNobody(printed)
        self.answer(test, self.PEOPLE[1], "no", at=day(2, 1))
        self.erase(self.PEOPLE[2], day(2, 1))
        printed = self.command(model_tests, "status", "--test", test, now=day(2, 2))[1]
        self.assertIn("Yes: 4. No, or a yes taken back: 1. No answer that counts: 0. Account gone or invitation ended: 1.",
                      printed)
        self.assertIn("over: the model is not published", printed)
        self.assertTrue(printed.endswith("Verdict: no\n"))


class CheckModelsTest(Site):
    """volunteers check: what happens to the released model files on this computer after their tests."""

    def setUp(self):
        super().setUp()
        self.ask()
        self.runs = os.path.join(self.tmp.name, "runs")

    def check(self, now=None):
        code, printed = self.command(volunteers, "check", "--runs", self.runs, now=now or self.OVER)
        self.assertEqual(code, 0, printed)
        self.assertNamesNobody(printed)
        return printed

    def there(self, folder):
        return os.path.exists(os.path.join(folder, "quenya_tts.pt"))

    def test_a_model_stays_while_its_test_is_open_or_after_everyones_yes(self):
        untested = self.release(name="untested", weights=b"untested")
        folder, _ = self.with_test()
        for now in (day(2, 1), self.OVER):
            self.assertNotIn("!!!", self.check(now).replace("starts with !!!", ""))
        self.assertTrue(self.there(folder) and self.there(untested))

    def test_a_model_goes_when_its_test_ended_without_everyones_yes(self):
        other = self.release(name="other", weights=b"other")
        folder, test = self.with_test({self.ONE: "no"})
        printed = self.check(day(2, 1))
        self.assertTrue(self.there(folder), "until the site closes the test, they can still change their mind")
        self.assertIn(f"do not publish it. The verdict of the model test {test} is \"no\"", printed)
        self.mail(test, closed_at="2027-02-02T06:00:00Z")
        printed = self.check(day(2, 2))
        self.assertFalse(self.there(folder))
        self.assertIn(f"{os.path.join(folder, 'quenya_tts.pt')}: its test ended without a yes from everyone", printed)
        self.assertTrue(os.path.exists(os.path.join(folder, "voice.json")))
        self.assertTrue(self.there(other), "another file")
        self.assertNotIn("deleted", self.check(day(2, 3)))

    def test_a_model_goes_at_once_when_a_yes_is_taken_back_before_the_publication(self):
        folder, test = self.with_test()
        self.answer(test, self.ONE, "taken_back", at=day(2, 1))
        self.assertIn("a yes to it was taken back", self.check(day(2, 1)))
        self.assertFalse(self.there(folder))

    def test_silence_until_the_site_has_closed_the_test_deletes_nothing(self):
        # the site may still add days that were lost on its side
        folder, test = self.with_test({self.ONE: None})
        self.assertIn("is \"no\"", self.check())
        self.assertTrue(self.there(folder))
        model_tests.close(self.bucket, test, self.OVER)
        self.check()
        self.assertFalse(self.there(folder))

    def test_a_model_is_found_by_its_file_and_not_by_what_its_folder_says(self):
        folder, test = self.with_test()
        elsewhere = os.path.join(self.tmp.name, "elsewhere")
        os.makedirs(elsewhere)
        with open(os.path.join(elsewhere, "quenya_tts.pt"), "wb") as f:
            f.write(b"weights")
        model_tests.close(self.bucket, test, self.OVER)
        self.command(volunteers, "check", "--release", elsewhere)
        self.assertFalse(self.there(elsewhere))
        self.assertTrue(self.there(folder), "it was not asked about the runs")

    def test_a_published_model_is_never_deleted_in_silence(self):
        folder, test = self.with_test()
        model_tests.note_published(self.bucket, test, self.OVER)
        self.assertNotIn("!!!", self.check(day(3, 1)).replace("starts with !!!", ""))
        self.answer(test, self.PEOPLE[1], "taken_back", at=day(3, 20))
        self.answer(test, self.ONE, "taken_back", at=day(3, 5))
        for runs in ([], ["--runs", self.runs]):  # also on a computer that does not have the file
            printed = self.command(volunteers, "check", *runs, now=day(6, 1))[1]
            self.assertIn(f"!!! a yes to the published model of the test {test} was taken back: stop offering that model by "
                          "2027-04-05.", printed)
            self.assertIn(f"close --test {test}", printed)
            self.assertNamesNobody(printed)
        self.assertTrue(self.there(folder))
        self.put(f"volunteers/{self.PEOPLE[2]}/model-tests/{test}/answers/undated.json", {"answer": "taken_back"})
        self.assertIn("stop offering that model now", self.check(day(6, 1)))
        model_tests.close(self.bucket, test, day(6, 2))
        printed = self.check(day(6, 2))
        self.assertIn("it was taken down", printed)
        self.assertNotIn("stop offering", printed)
        self.assertFalse(self.there(folder))

    def test_a_yes_taken_back_after_the_publication_outlives_the_account(self):
        folder, test = self.with_test()
        model_tests.note_published(self.bucket, test, self.OVER)
        self.answer(test, self.ONE, "taken_back", at=day(3, 1))
        self.answer(test, self.ONE, "taken_back", at=day(3, 9), keep=True)  # a later choice does not move the day
        answers = [self.get(key) for key in self.keys(f"/{self.ONE}/model-tests/{test}/answers/")]
        notice = (f"!!! a yes to the published model of the test {test} was taken back: stop offering that model by "
                  "2027-04-01.")
        self.assertIn(notice, self.check(day(3, 10)))
        kept, proof = dict(self.bucket.client.objects), [{"test": test, "answers": answers}]
        for reason in ("ended", "unused", "inactive", "withdrawn"):
            for back in (False, True):  # back: they came back since, and an "earlier" entry holds the proof
                with self.subTest(reason=reason, back=back):
                    self.erase(self.ONE, day(3, 20), reason=reason, model_tests=proof)
                    if back:
                        record = self.get(f"erasures/{self.ONE}.json")
                        earlier = {name: record.pop(name) for name in ("erased_at", "reason", "consent")}
                        self.put(f"erasures/{self.ONE}.json", {
                            **record, "erased_at": "2027-03-25T00:00:00Z", "reason": "ended", "earlier": [earlier]})
                    printed = self.command(volunteers, "check", "--runs", self.runs, now=day(6, 1))[1]
                    self.assertIn(notice, printed)
                    self.assertNotIn("it may stay unless", printed)
                    if reason != "withdrawn":
                        self.assertTrue(self.there(folder), "a published model is not deleted in silence")
                        self.assertIn("It is published, and a yes to it was taken back: it may not stay", printed)
                    self.bucket.client.objects = dict(kept)
                    with open(os.path.join(folder, "quenya_tts.pt"), "wb") as f:
                        f.write(b"weights")
        # the same for a release outside the runs folder, and nothing more once it is noted
        self.erase(self.ONE, day(3, 20), reason="ended", model_tests=proof)
        self.assertIn("it may not stay", self.command(volunteers, "check", "--release", folder, now=day(6, 1))[1])
        model_tests.close(self.bucket, test, day(6, 1))
        self.assertNotIn("stop offering", self.command(volunteers, "check", now=day(6, 2))[1])

    def test_an_account_deleted_without_taking_the_yes_back_leaves_a_published_model(self):
        folder, test = self.with_test()
        model_tests.note_published(self.bucket, test, self.OVER)
        answers = [self.get(key) for key in self.keys(f"/{self.ONE}/model-tests/{test}/answers/")]
        odd = [None, {"test": test}, {"test": test, "answers": [5]}, {"test": "other", "answers": [{"answer": "taken_back"}]}]
        self.erase(self.ONE, day(3, 20), reason="unused", model_tests=[*odd, {"test": test, "answers": answers}])
        printed = self.command(volunteers, "check", "--runs", self.runs, now=day(4, 1))[1]
        self.assertTrue(self.there(folder))
        self.assertNotIn("stop offering", printed)
        self.assertIn("it may stay unless the person asks", printed)

    def test_since_when_a_yes_is_taken_back(self):
        at = lambda number: model_tests.stamp(day(3, number))
        look = lambda *answers: model_tests.taken_back_at([{"answer": answer, "at": when} for answer, when in answers])
        self.assertIsNone(look())
        self.assertIsNone(look(("yes", at(1))))
        self.assertIsNone(look(("taken_back", at(1)), ("yes", at(2))))
        self.assertEqual(look(("yes", at(1)), ("taken_back", at(5)), ("no", at(3))), day(3, 3))
        self.assertEqual(look(("no", at(1)), ("yes", at(2)), ("taken_back", at(4))), day(3, 4))
        self.assertEqual(look(("yes", at(2)), ("taken_back", at(2))), day(3, 2))
        self.assertEqual(look(("yes", at(1)), ("taken_back", at(5)), ("yes", None)), day(3, 5))
        self.assertEqual(look(("yes", at(1)), ("taken_back", at(5)), ("no", "x")), volunteers.UNKNOWN_TIME)

    def test_check_says_when_it_looked_at_no_released_model(self):
        said = "No released model file was looked at"
        self.assertIn(said, self.command(volunteers, "check")[1])
        self.assertNotIn(said, self.check())
        self.assertNotIn(said, self.command(volunteers, "check", "--release", self.release())[1])

    def test_a_release_that_did_not_pass_both_tests_is_said_and_kept(self):
        folder = self.release()
        with mock.patch.object(imitation, "STATUS", "provisional"):
            self.assertRegex(self.check(), f"!!! {re.escape(folder)}.*nobody may listen to this model.*provisional")
        self.assertTrue(self.there(folder))

    def test_a_test_that_cannot_be_read_deletes_nothing_and_stops_nothing(self):
        folder, test = self.with_test({self.ONE: "no"})
        model_tests.close(self.bucket, test, self.OVER)
        self.put(f"model-tests/{test}-closed.json", b"[]")
        printed = self.check()
        self.assertIn(f"!!! the model test '{test}' was not looked at", printed)
        self.assertTrue(self.there(folder))

    def test_a_download_does_the_same_as_a_check(self):
        folder, test = self.with_test()
        model_tests.close(self.bucket, test, self.OVER)
        self.download(self.bucket, runs=self.runs, now=self.OVER)
        self.assertFalse(self.there(folder))


if __name__ == "__main__":
    unittest.main()
