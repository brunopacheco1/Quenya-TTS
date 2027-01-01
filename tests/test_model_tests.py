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
# The same for whose recordings are paused: test/pause-cases.json in quenya-voices.
PAUSE_CASES = os.path.join(HERE, "pause-cases.json")
PAUSE_CASES_SHA256 = "ebc461c7b096d4bf192a5bd1f5f123677ee638f45f27066dcab93efa309499af"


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


class PauseTest(unittest.TestCase):

    def test_every_case_as_on_the_site(self):
        with open(PAUSE_CASES, "rb") as f:
            raw = f.read()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), PAUSE_CASES_SHA256)
        cases, volunteer = json.loads(raw)["cases"], "1" * 16
        self.assertEqual({case["paused"] for case in cases}, {True, False})
        for case in cases:
            for answers in (list, reversed):  # in any order
                objects = {}
                for name, test in case["tests"].items():
                    place = f"volunteers/{volunteer}/model-tests/{name}"
                    objects.update({f"{place}/invited.json": test["invited"], f"{place}/mails.json": test["mails"],
                                    f"model-tests/{name}-closed.json": test["closed"]})
                    objects.update({f"{place}/answers/{i}.json": one for i, one in enumerate(answers(test["answers"]))})
                bucket = storage.bucket_with({key: (value, {}) for key, value in objects.items() if value is not None})
                with self.subTest(case=case["name"]):
                    self.assertIs(model_tests.is_paused(bucket, volunteer, case["erasure"], volunteers.parse_time(case["now"])),
                                  case.get("paused_in_tools", case["paused"]))


class Site(storage.LocalFolders):
    """
    A site with six volunteers, each with one accepted recording of 20 seconds, and what it writes for them: the first
    is ONE. The series s1 was announced on 4 January 2027 and could start on 18 January; its model was tested from 23
    January to 22 February.
    """

    ANNOUNCED, TRAINED, OPENED, TESTED, OVER = day(1, 4), day(1, 20), day(1, 22), day(1, 23), day(2, 23)
    PEOPLE = [f"{number}" * 16 for number in range(1, 7)]
    ONE = PEOPLE[0]

    def setUp(self):
        super().setUp()
        self.bucket = storage.bucket_with({})
        self.put("stats/rules.json", {"consent_minimum_version": "2027-01-01", "recording_wait_days": 30,
                                      "minimum_volunteers": 5, "maximum_share_percent": 50, "training_notice_days": 14})
        self.put("stats/milestones.json", {"minimum_reached_at": "2026-11-15T00:00:00Z", "minimum_minutes": 1,
                                           "training_wait_days": 30})
        path = os.path.join(self.tmp.name, "line.wav")
        releases.write_wav(path, 20, sr=100)
        with open(path, "rb") as f:
            self.line = f.read()
        for volunteer in self.PEOPLE:
            self.put(f"volunteers/{volunteer}/consent.json", storage.consent(
                consent_version="2027-01-01", accepted_at="2027-01-01T10:00:00Z", credit_name=f"Name of {volunteer}"))
            self.record(volunteer, "r1")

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
                                               "reason": reason, "consent": {"consent_version": "2027-01-01", **proof}})
        for key in self.keys(f"/{volunteer}/"):
            if not any(part in key for part in keeps):
                self.bucket.delete(key)

    # what people and the site do

    def choose(self, volunteer, choice="out", at=None, series="s1"):
        at = model_tests.stamp(at or self.ANNOUNCED + datetime.timedelta(days=2))
        self.put(f"volunteers/{volunteer}/trainings/{series}/{at.replace(':', '-')}.json", {"choice": choice, "at": at})

    def notify(self, volunteer, at=None, series="s1"):
        self.put(f"volunteers/{volunteer}/trainings/{series}/mails.json", {
            "notified_at": model_tests.stamp(at or self.ANNOUNCED)})

    def announce(self, people=None, series="s1", at=None, replace=False):
        """A series, with the notice to these people, or to everybody. Nobody has to do anything."""
        record = model_tests.announce(self.bucket, series, at or self.ANNOUNCED, replace)
        for volunteer in self.PEOPLE if people is None else people:
            self.notify(volunteer, at, series)
        return record

    def silent(self, test="t1", closes=day(1, 10), closed=day(1, 10, 7), volunteer=None):
        """A model test of another series in which this person (ONE) never answered."""
        place = f"volunteers/{volunteer or self.ONE}/model-tests/{test}/"
        self.put(f"{place}invited.json", {"test": test, "series": "s0", "opened_at": "2027-01-02T06:00:00Z"})
        self.put(f"{place}mails.json", {"opened_at": "2027-01-02T06:00:00Z", "closes_at": model_tests.stamp(closes),
                                        **({"closed_at": model_tests.stamp(closed)} if closed else {})})
        return place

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
        """A run with a release that passed both automatic checks, made of these people's recordings. Returns its folder."""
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
            imitation_check=imitation.record(0.01, len(people), 6, sha256))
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


class NoticeTest(Site):

    def why(self, volunteer, now=None, trained_at=None, series="s1"):
        return model_tests.why_not(self.bucket, volunteer, self.get(f"trainings/{series}.json"), now or self.TRAINED, trained_at)

    def said(self, place, answer, at, **more):
        self.put(f"{place}answers/{at if isinstance(at, str) else model_tests.stamp(at)}.json", {
            "answer": answer, "at": at if isinstance(at, str) else model_tests.stamp(at), **more})

    def test_a_series_starts_as_long_after_the_announcement_as_the_site_says(self):
        record = model_tests.announce(self.bucket, "2027-a", self.ANNOUNCED)
        self.assertEqual(record, {"series": "2027-a", "opened_at": "2027-01-04T06:00:00.000+00:00",
                                  "starts_at": "2027-01-18T06:00:00.000+00:00"})
        self.assertEqual(self.get("trainings/2027-a.json"), record)
        self.refused("was announced already", model_tests.announce, self.bucket, "2027-a", day(3, 1))
        self.assertEqual(self.get("trainings/2027-a.json"), record)
        # the record of the series went missing, and those of the volunteers are there: they were about another one
        self.notify(self.ONE, series="old")
        self.refused("records of a series", model_tests.announce, self.bucket, "old", self.ANNOUNCED)

    def test_the_names_the_site_takes(self):
        for name in ("", "a/b", "../x", ".a", "a b", "é", "a" * 72, "a\n"):
            self.refused("cannot be the name of a series", model_tests.announce, self.bucket, name, self.ANNOUNCED)
        longest = model_tests.announce(self.bucket, "a" * 71, self.ANNOUNCED)["series"]
        self.assertTrue(model_tests.NAME.fullmatch(f"{longest}-1a2b3c4d"))
        self.assertEqual(len(self.keys("trainings/")), 1)

    def test_nothing_is_announced_while_the_site_does_not_say_how_long_before(self):
        for days in (None, 13, "14", 14.0, True):
            self.put("stats/rules.json", {"training_notice_days": days})
            self.refused("training_notice_days", model_tests.announce, self.bucket, "s1", self.ANNOUNCED)
        self.bucket.delete("stats/rules.json")
        self.refused("training_notice_days", model_tests.announce, self.bucket, "s1", self.ANNOUNCED)
        self.assertEqual(self.keys("trainings/"), [])
        self.put("stats/rules.json", {"training_notice_days": 21})
        self.assertEqual(model_tests.announce(self.bucket, "s1", self.ANNOUNCED)["starts_at"], "2027-01-25T06:00:00.000+00:00")

    def test_which_choice_counts(self):
        self.announce()
        starts = day(1, 18)
        before = starts - datetime.timedelta(milliseconds=1)
        for choices, reason in (
                ([], None), ([("out", day(1, 5))], "left"), ([("out", day(1, 5)), ("in", day(1, 6))], None),
                ([("in", day(1, 5)), ("out", day(1, 6))], "left"), ([("out", day(1, 5)), ("in", before)], None),
                ([("out", day(1, 5)), ("in", starts)], "left"), ([("out", starts)], "left"), ([("out", day(1, 25))], "left"),
                ([("out", day(1, 5)), ("in", day(1, 6)), ("out", day(1, 25))], "left"), ([("maybe", day(1, 5))], "left")):
            for key in self.keys(f"/{self.ONE}/trainings/s1/2027"):
                self.bucket.delete(key)
            for choice, at in choices:
                self.choose(self.ONE, choice, at)
            self.assertEqual(self.why(self.ONE), reason, choices)
        for key in self.keys(f"/{self.ONE}/trainings/s1/2027"):
            self.bucket.delete(key)
        place = f"volunteers/{self.ONE}/trainings/s1/"
        # the same time twice, or no readable time: they left
        self.choose(self.ONE, "in", day(1, 6))
        self.put(f"{place}second.json", {"choice": "out", "at": model_tests.stamp(day(1, 6))})
        self.assertEqual(self.why(self.ONE), "left")
        self.choose(self.ONE, "in", day(1, 7))
        self.assertIsNone(self.why(self.ONE))
        for undated in ({"choice": "out"}, {"choice": "in", "at": "soon"}):
            self.put(f"{place}undated.json", undated)
            self.assertEqual(self.why(self.ONE), "left")

    def test_there_is_only_one_series_at_a_time(self):
        self.announce()
        again = (model_tests.announce, self.bucket, "s2")
        # not before its first day, not while it can be trained, and not silently when its notice is too old either
        for now in (day(1, 5), day(1, 20), day(6, 1)):
            self.refused("only one series at a time. With --replace it ends now", *again, now)
        # the clock of this computer is behind: the new one would be the older one
        for now in (self.ANNOUNCED, day(1, 3)):
            self.refused("look at its clock", *again, now, True)
        self.assertIsNone(self.get("trainings/s2.json"))
        code, printed = self.command(model_tests, "announce", "--series", "s2", now=day(1, 20))
        self.assertEqual((code, "--replace" in printed), (1, True))
        code, printed = self.command(model_tests, "announce", "--series", "s2", "--replace", now=day(1, 20))
        self.assertEqual(code, 0, printed)
        # the first one is over, and the second one counts once its own first day has come
        self.refused("the series s1 is over: the series s2 was announced after it", model_tests.Series, self.bucket, "s1", day(2, 5))
        self.assertIn("is over", volunteers.training_problem(self.bucket, "s1", now=day(2, 5)))
        self.refused("can start on", model_tests.Series, self.bucket, "s2", day(1, 21))
        self.assertEqual(model_tests.Series(self.bucket, "s2", day(2, 5)).name, "s2")
        self.assertIn("This series is over", model_tests.announced(self.bucket, "s1", day(2, 5))[0])
        self.assertNotIn("is over", " ".join(model_tests.announced(self.bucket, "s2", day(2, 5))))
        # the first one does not come back when the record of the second one is lost
        self.assertEqual(self.get("trainings/s1.json")["ended_at"], model_tests.stamp(day(1, 20)))
        self.bucket.delete("trainings/s2.json")
        self.refused("s1 is over: another one was announced on 2027-01-20", model_tests.Series, self.bucket, "s1", day(2, 5))
        self.assertIn("is over", volunteers.training_problem(self.bucket, "s1", now=day(2, 5)))
        self.assertEqual(model_tests.announce(self.bucket, "s3", day(2, 5))["series"], "s3")  # nothing is left to replace

    def test_an_announcement_that_stops_half_way_leaves_no_series_and_never_two(self):
        self.announce()
        write = self.bucket.write
        def fails(key, *args):
            if key == "trainings/s2.json":
                raise OSError("no connection")
            return write(key, *args)
        self.bucket.write = fails
        with self.assertRaises(OSError):
            model_tests.announce(self.bucket, "s2", day(1, 20), True)
        self.bucket.write = write
        self.refused("s1 is over", model_tests.Series, self.bucket, "s1", day(1, 21))
        self.assertEqual(model_tests.announce(self.bucket, "s2", day(1, 21))["series"], "s2")

    def test_a_series_whose_record_is_unclear_could_be_the_last_one(self):
        self.announce()
        for damaged in ({"series": "s2"}, {"series": "s3", "opened_at": "2027-01-05T06:00:00Z", "starts_at": "2027-01-19T06:00:00Z"}):
            self.put("trainings/s2.json", damaged)
            for call in ((model_tests.Series, self.bucket, "s1", self.TRAINED), (model_tests.announce, self.bucket, "s4", day(3, 1), True)):
                self.refused("trainings/s2.json in the storage cannot be used", *call)
        self.bucket.delete("trainings/s2.json")
        self.assertEqual(model_tests.Series(self.bucket, "s1", self.TRAINED).name, "s1")

    def test_a_choice_is_about_one_series_only(self):
        self.announce()
        self.announce(series="s2", at=day(3, 1), replace=True)
        self.choose(self.ONE, "out", day(3, 2), series="s2")
        self.choose(self.PEOPLE[1], "out")
        self.assertEqual([self.why(one, day(3, 20), series="s2") for one in self.PEOPLE[:2]], ["left", None])
        self.assertEqual([self.why(one, day(3, 20)) for one in self.PEOPLE[:2]], [None, "left"])

    def test_who_got_the_notice_in_time(self):
        self.announce([])
        latest = day(1, 11)
        self.assertEqual(self.why(self.ONE), "no notice")
        for at, reason in ((self.ANNOUNCED, None), (latest, None), (latest + datetime.timedelta(milliseconds=1), "no notice")):
            self.notify(self.ONE, at)
            self.assertEqual(self.why(self.ONE), reason, at)
        for at in (None, "soon", 5, "1970-01-01T00:00:00Z"):
            self.put(f"volunteers/{self.ONE}/trainings/s1/mails.json", {"notified_at": at})
            self.assertEqual(self.why(self.ONE), "no notice", at)

    def test_nothing_counts_from_before_a_deletion(self):
        self.announce()
        self.choose(self.ONE, "out", day(1, 5))
        self.put(f"erasures/{self.ONE}.json", {"volunteer": self.ONE, "erased_at": "2027-01-01T00:00:00Z",
                                              "written_at": "2027-01-06T00:00:00Z"})
        self.assertEqual(self.why(self.ONE), "no notice", "the one they got went to the account that is gone")
        self.notify(self.ONE, day(1, 8))
        self.assertIsNone(self.why(self.ONE))
        self.put(f"volunteers/{self.ONE}/trainings/s1/undated.json", {"choice": "out"})
        self.assertEqual(self.why(self.ONE), "left", "it may be from after it")

    def test_whoever_was_silent_in_a_model_test_is_paused_until_they_say_so(self):
        self.announce()
        place = self.silent()
        self.assertEqual(self.why(self.ONE), "paused")
        self.assertIsNone(self.why(self.PEOPLE[1]))
        self.choose(self.ONE, "in", day(1, 12))
        self.assertEqual(self.why(self.ONE, day(1, 25)), "paused")
        # "Use my recordings again" is stored in the test they were silent in
        self.said(place, "no", day(1, 15), keep=True, unanswered=True)
        self.assertIsNone(self.why(self.ONE))
        self.assertEqual(self.why(self.ONE, day(1, 14)), "paused", "not said yet by then")

    def test_only_the_choice_to_keep_the_recordings_ends_the_pause_and_only_when_it_is_later(self):
        self.announce()
        self.silent()
        other = self.silent("t2", closes=day(2, 20), closed=None)
        for answer in ("yes", "no", "taken_back"):
            for keep in (None, True):
                for at, later in ((day(1, 5), False), (day(1, 10, 7), False), (day(1, 12), True), ("soon", False)):
                    for key in self.keys("/answers/"):
                        self.bucket.delete(key)
                    self.said(other, answer, at, keep=keep)
                    ends = later and keep and answer != "yes"
                    self.assertEqual(self.why(self.ONE), None if ends else "paused", (answer, keep, at))
        # silent again after that
        for key in self.keys("/answers/"):
            self.bucket.delete(key)
        self.said(other, "no", day(1, 12), keep=True)
        self.assertIsNone(self.why(self.ONE))
        self.silent("t3", closes=day(1, 14), closed=day(1, 14, 7))
        self.assertEqual(self.why(self.ONE), "paused")

    def test_only_someone_whose_own_time_ran_out_is_paused(self):
        self.announce()
        for closes, closed, reason in ((day(1, 10), day(1, 9), None), (day(1, 10), day(1, 10), "paused"),
                                       (day(2, 1), None, None), (day(1, 19), None, "paused")):
            self.silent(closes=closes, closed=closed)
            self.assertEqual(self.why(self.ONE), reason, (closes, closed))
        # closed by the tool first, when they still had time
        self.silent(closes=day(1, 10), closed=day(1, 11))
        self.put("model-tests/t1-closed.json", {"at": model_tests.stamp(day(1, 9))})
        self.assertIsNone(self.why(self.ONE))
        self.bucket.delete("model-tests/t1-closed.json")
        self.assertEqual(self.why(self.ONE), "paused")
        # never asked: no time of theirs ran out
        self.put(f"volunteers/{self.ONE}/model-tests/t1/mails.json", {"closed_at": model_tests.stamp(day(1, 11))})
        self.assertIsNone(self.why(self.ONE))
        # a test from before a deletion is over with it
        self.silent()
        self.put(f"erasures/{self.ONE}.json", {"volunteer": self.ONE, "erased_at": "2027-01-02T07:00:00Z"})
        self.assertIsNone(self.why(self.ONE))

    def test_a_restore_of_the_storage_neither_ends_nor_starts_a_pause(self):
        # it takes the invitations to the model tests away (restore in the site's mirror.js)
        self.announce()
        place = self.silent()
        self.bucket.delete(f"{place}invited.json")
        self.assertEqual(self.why(self.ONE), "paused")
        self.said(place, "no", day(1, 15), keep=True, unanswered=True)
        self.assertIsNone(self.why(self.ONE))
        self.bucket.delete(self.keys(f"{place}answers/")[0])
        self.silent(closed=None)
        self.bucket.delete(f"{place}invited.json")
        self.put("model-tests/t1-closed.json", {"at": model_tests.stamp(day(1, 12))})
        self.assertIsNone(self.why(self.ONE), "they could not answer any more")

    def test_announced_says_numbers_and_nobody(self):
        self.announce(self.PEOPLE[:4])
        self.choose(self.PEOPLE[1], "out")
        self.silent(volunteer=self.PEOPLE[4])
        code, printed = self.command(model_tests, "announced", "--series", "s1", now=day(1, 12))
        self.assertEqual(code, 0, printed)
        self.assertEqual(printed, (
            "The series s1 was announced on 2027-01-04T06:00:00.000+00:00. Its first training can start on "
            "2027-01-18T06:00:00.000+00:00. After 2027-03-19T06:00:00.000+00:00 it is too late for it.\n"
            "People with accepted recordings whose account and invitation stand: 6. Notified by e-mail: 4.\n"
            "In the series as things are now: 3. Left out by themselves: 1. Paused: 1. No notice in time yet: 1.\n"))
        self.put(f"volunteers/{self.ONE}/ended.json", {"ended_at": "2027-01-11T00:00:00Z"})
        printed = self.command(model_tests, "announced", "--series", "s1")[1]
        self.assertIn("In the series as things are now: 2. Left out by themselves: 1. Paused: 1. No notice in time: 1.", printed)
        self.assertEqual(self.command(model_tests, "announced", "--series", "s2")[0], 1)

    def test_the_command_that_announces_says_what_follows(self):
        code, printed = self.command(model_tests, "announce", "--series", "s1", now=self.ANNOUNCED)
        self.assertEqual(code, 0, printed)
        self.assertIn("Its first training can start on 2027-01-18T06:00:00.000+00:00.", printed)
        self.assertIn("model_tests announced --series s1", printed)
        self.assertEqual(self.command(model_tests, "ask", "--series", "s2")[0], 2)

    def test_no_training_before_the_first_day_or_with_an_unclear_series(self):
        self.refused("no series 's1' was announced", model_tests.Series, self.bucket, "s1", self.TRAINED)
        record = self.announce()
        self.refused("can start on 2027-01-18", model_tests.Series, self.bucket, "s1",
                     day(1, 18) - datetime.timedelta(seconds=1))
        self.assertEqual(model_tests.Series(self.bucket, "s1", day(1, 18)).name, "s1")
        for wrong in ({"series": "s2"}, {"starts_at": None}, {"starts_at": "2027-01-04T06:00:00Z"}, {"opened_at": "x"}):
            self.put("trainings/s1.json", {**record, **wrong})
            self.refused("not complete", model_tests.Series, self.bucket, "s1", self.TRAINED)
        self.put("trainings/s1.json", b"[]")
        self.refused("no JSON object", model_tests.Series, self.bucket, "s1", self.TRAINED)
        self.refused("is not the name of a series", model_tests.Series, self.bucket, "../s1", self.TRAINED)

    def test_a_notice_is_too_old_60_days_after_the_first_day(self):
        self.announce()
        second = datetime.timedelta(seconds=1)
        self.assertEqual(model_tests.Series(self.bucket, "s1", day(3, 19)).name, "s1")
        self.refused("could start until 2027-03-19", model_tests.Series, self.bucket, "s1", day(3, 19) + second)
        self.assertIn("is too old", volunteers.training_problem(self.bucket, "s1", now=day(3, 20)))
        # a training is repeated at most as long after its model test was closed, and a test can be opened meanwhile
        _, test = self.with_test({self.ONE: "no"})
        model_tests.close(self.bucket, test, day(1, 30), early=True)
        model_tests.Series(self.bucket, "s1", day(3, 31), test)
        self.refused("could start until 2027-03-31", model_tests.Series, self.bucket, "s1", day(3, 31) + second, test)
        late = self.release(self.PEOPLE[1:], name="late", weights=b"late")
        self.assertEqual(model_tests.open_test(self.bucket, late, "s1", day(4, 15))["volunteers"], 5)


    def test_after_a_restore_a_series_without_its_record_counts_for_nothing(self):
        # the site's restore (src/mirror.js) deletes the record of every series without a published model, and the
        # invitations to its tests. The notes and choices of the volunteers stay
        self.announce()
        self.choose(self.ONE, "out", day(1, 25))  # after the training
        folder, test = self.with_test()
        self.bucket.delete("trainings/s1.json")
        for key in self.keys("/invited.json"):
            self.bucket.delete(key)
        self.refused("announce it first", model_tests.Series, self.bucket, "s1", self.OVER, test)
        self.assertIn("announce it first", volunteers.training_problem(self.bucket, "s1", now=self.OVER))
        other = self.release(name="other", weights=b"other")
        self.refused("announce it first", model_tests.open_test, self.bucket, other, "s1", self.OVER)
        self.refused("Use another name", model_tests.announce, self.bucket, "s1", self.OVER)
        # everybody had said yes, and a no may be lost: the outcome is no for good, and the test can be closed at once
        self.assertEqual(self.verdict(test), "no")
        self.assertEqual(self.command(model_tests, "may-publish", "--release", folder)[0], 1)
        self.assertEqual(self.command(model_tests, "close", "--test", test, now=day(2, 1))[0], 0)
        # the next series starts afresh
        self.announce(series="s2", at=day(3, 1))
        self.assertIsNone(model_tests.Series(self.bucket, "s2", day(3, 15)).problem(self.ONE))


class TrainingDownloadTest(Site):

    def fetch(self, *options, now=None):
        code, printed = self.command(volunteers, "download", "-o", self.out, "--for-training", *options, now=now or self.TRAINED)
        path = os.path.join(self.out, "training-allowed.json")
        if not os.path.exists(path):
            return code, printed, None
        with open(path, encoding="utf8") as f:
            return code, printed, json.load(f)

    def test_nobody_has_to_do_anything_and_whoever_left_is_not_fetched(self):
        self.announce()
        self.choose(self.ONE, "out")
        code, printed, mark = self.fetch("--series", "s1")
        self.assertEqual(code, 0, printed)
        self.assertEqual(mark["volunteer_ids"], self.PEOPLE[1:])
        self.assertEqual((mark["series"], mark["series_starts_at"]), ("s1", "2027-01-18T06:00:00.000+00:00"))
        self.assertFalse(os.path.exists(os.path.join(self.out, self.ONE)))
        self.assertIn("left out 1 volunteer: they left their recordings out of the series s1", printed)
        self.assertNotIn(self.ONE[:8], printed, "who left is not named")
        # quenya_tts.train takes this mark, on the same day only
        os.makedirs(self.corpus)
        os.rename(os.path.join(self.out, "training-allowed.json"), os.path.join(self.corpus, "training-allowed.json"))
        from quenya_tts import train
        self.assertIsNone(train.check_corpora(["Volunteers"], now=self.TRAINED))
        self.assertEqual(train.gate_series(["Volunteers"]), "s1")

    def test_everyone_left_out_is_said_with_a_number_only(self):
        late, unnotified, silent = self.PEOPLE[1:4]
        self.announce([self.ONE, *self.PEOPLE[3:]])
        for number in range(7, 10):  # enough others for a training
            volunteer = f"{number}" * 16
            self.put(f"volunteers/{volunteer}/consent.json", storage.consent(consent_version="2027-01-01"))
            self.record(volunteer, "r1")
            self.notify(volunteer)
        self.choose(self.ONE, "out")
        self.notify(late, day(1, 12))
        self.silent(volunteer=silent)
        code, printed, mark = self.fetch("--series", "s1")
        self.assertEqual(code, 0, printed)
        self.assertEqual(mark["volunteer_ids"], [*self.PEOPLE[4:], *(f"{number}" * 16 for number in range(7, 10))])
        self.assertIn("left out 1 volunteer: they left their recordings out", printed)
        self.assertIn("left out 2 volunteers: they got no notice about the series s1 at least 7 days before its first day",
                      printed)
        self.assertIn("left out 1 volunteer: their recordings are paused", printed)
        for volunteer in (self.ONE, late, unnotified, silent):
            self.assertNotIn(volunteer[:8], printed)
            self.assertFalse(os.path.exists(os.path.join(self.out, volunteer)))

    def test_nothing_is_fetched_before_the_first_day_and_the_deletions_apply(self):
        self.assertIn("Training is not allowed yet: no series 's1' was announced", self.fetch("--series", "s1")[1])
        self.announce()
        os.makedirs(os.path.join(self.out, self.ONE, "r1"))
        self.erase(self.ONE, day(1, 6))
        code, printed, mark = self.fetch("--series", "s1", now=day(1, 17))
        self.assertEqual((code, mark), (1, None))
        self.assertIn("Training is not allowed yet: the first training of the series s1 can start on 2027-01-18", printed)
        self.assertFalse(os.path.exists(os.path.join(self.out, self.ONE)), "the copies of a deleted account go anyway")
        self.assertEqual([name for name in os.listdir(self.out) if name in self.PEOPLE], [])

    def test_too_few_people_or_too_much_of_one_is_no_training(self):
        self.announce(self.PEOPLE[:4])
        code, printed, mark = self.fetch("--series", "s1")
        self.assertEqual((code, mark), (1, None))
        self.assertIn("only 4 volunteers", printed)
        self.assertNotIn("prepare_corpus", printed, "nothing to go on with")
        self.notify(self.PEOPLE[4])
        self.assertEqual(self.fetch("--series", "s1")[0], 0)
        for number in range(2, 7):
            self.record(self.ONE, f"r{number}")
        code, printed, mark = self.fetch("--series", "s1")
        self.assertEqual((code, mark), (1, None))
        self.assertIn("one volunteer has 60% of the speech", printed)

    def test_one_volunteer_alone_is_for_a_test_without_a_release(self):
        self.announce([self.ONE])
        code, printed, mark = self.fetch("--series", "s1")
        self.assertEqual((code, mark["volunteer_ids"]), (0, [self.ONE]), printed)

    def test_a_training_is_repeated_with_the_same_recordings_and_fewer_people(self):
        self.announce()
        silent = self.PEOPLE[5]
        _, test = self.with_test({silent: None})
        # after the training: a new recording of someone in it, that has waited long enough, and a new person
        self.record(self.ONE, "r2")
        new = "a" * 16
        self.put(f"volunteers/{new}/consent.json", storage.consent(consent_version="2027-01-01"))
        self.record(new, "r1")
        self.notify(new)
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
        self.announce()
        no, back, silent, late, gone, ended = self.PEOPLE
        _, test = self.with_test({no: "no", back: "yes", silent: None, late: None})
        self.answer(test, back, "taken_back", at=day(2, 1))
        self.answer(test, late, "yes", at=day(2, 22))  # the moment the days are over
        self.mail(test, closed_at=model_tests.stamp(self.OVER))
        series = model_tests.Series(self.bucket, "s1", self.OVER, test)
        self.assertIn("said no in a model test of this series, or did not answer in their time", series.problem(silent))
        self.assertEqual([series.problem(volunteer) is None for volunteer in self.PEOPLE], [False] * 4 + [True] * 2)
        odd = f"volunteers/{ended}/trainings/s1/odd.json"
        self.put(odd, b"nothing")
        self.assertEqual(series.problem(ended), "what they said cannot be read")
        self.bucket.delete(odd)
        self.put(f"volunteers/{ended}/ended.json", {"ended_at": "2027-02-01T00:00:00Z"})
        self.assertIsNotNone(series.problem(ended))
        self.put(f"erasures/{gone}.json", {"volunteer": gone, "erased_at": "2027-02-01T00:00:00Z"})
        self.assertIsNotNone(series.problem(gone))

    def test_who_is_in_the_next_series(self):
        self.announce()
        no, kept, silent, again, back, yes = self.PEOPLE
        _, test = self.with_test({no: "no", kept: None, silent: None, again: None})
        self.answer(test, kept, "no", at=day(2, 2), keep=True)
        self.answer(test, back, "taken_back", at=day(2, 3))
        self.mail(test, closed_at=model_tests.stamp(self.OVER))
        # a repeat of the series uses nobody who did not say yes to its model
        repeat = model_tests.Series(self.bucket, "s1", day(3, 1), test)
        self.assertEqual([one for one in self.PEOPLE if repeat.problem(one) is None], [yes])
        self.announce(series="s2", at=day(3, 1), replace=True)
        self.answer(test, again, "no", at=day(3, 2), keep=True, unanswered=True)  # "Use my recordings again"
        following = model_tests.Series(self.bucket, "s2", day(3, 15))
        self.assertIn("are paused", following.problem(silent))
        self.assertEqual([one for one in self.PEOPLE if following.problem(one) is None], [no, kept, again, back, yes])
        # and the series before is not repeated any more
        self.refused("s1 is over", model_tests.Series, self.bucket, "s1", day(3, 15), test)

    def test_no_new_series_while_a_model_test_is_open(self):
        self.announce()
        other = self.release(name="other", weights=b"other")
        _, test = self.with_test({self.ONE: "no"})
        new = (model_tests.announce, self.bucket, "s2")
        for replace in (False, True):  # a no does not end it
            self.refused(f"the model test {test} is not over", *new, day(2, 2), replace)
        self.answer(test, self.ONE, "yes", at=day(2, 3))
        self.assertEqual(self.verdict(test), "yes")
        self.refused("Everyone said yes to its model", *new, self.OVER, True)
        # published: then the series is over, and nothing has to be replaced
        records = dict(self.bucket.client.objects)
        self.assertIn("Noted", model_tests.note_published(self.bucket, test, self.OVER))
        self.assertEqual(model_tests.announce(self.bucket, "s2", self.OVER)["series"], "s2")
        # not published, and closed: the series could be repeated, so its end has to be said
        self.bucket.client.objects.clear()
        self.bucket.client.objects.update(records)
        model_tests.close(self.bucket, test, self.OVER)
        self.refused("With --replace", *new, self.OVER)
        self.assertEqual(model_tests.announce(self.bucket, "s2", self.OVER, True)["series"], "s2")
        # what is damaged in a test that is over keeps nothing from going on
        self.put(f"volunteers/{self.ONE}/model-tests/{test}/heard.json", b"[]")
        self.assertEqual(model_tests.announce(self.bucket, "s3", day(2, 24), True)["series"], "s3")
        # a model that was trained for it before gets no test any more
        self.refused("s1 is over", model_tests.open_test, self.bucket, other, "s1", self.OVER)

    def test_a_test_that_cannot_be_read_or_ended_by_the_site_says_the_way_out(self):
        self.announce()
        _, test = self.with_test()
        records = dict(self.bucket.client.objects)
        new = (model_tests.announce, self.bucket, "s2", day(8, 1), True)
        place = f"volunteers/{self.ONE}/model-tests/{test}/heard.json"
        record = self.get(f"model-tests/{test}.json")
        for key, value in ((place, b"[]"), (f"model-tests/{test}.json", {**record, "opened_at": None})):
            self.bucket.client.objects.clear()
            self.bucket.client.objects.update(records)
            self.put(key, value)
            self.refused(f"close --test {test} --early", *new)
            self.assertEqual(self.command(model_tests, "close", "--test", test, "--early", now=day(8, 1))[0], 0)
            self.assertEqual(model_tests.announce(*new[1:])["series"], "s2")
        self.refused("there is no model test", model_tests.close, self.bucket, "nothing", day(8, 1), True)

    def test_a_download_gets_no_mark_when_another_series_was_announced_meanwhile(self):
        self.announce()
        download = volunteers.download
        def meanwhile(*args):
            found = download(*args)
            model_tests.announce(self.bucket, "s2", self.TRAINED, True)
            return found
        with mock.patch.object(volunteers, "download", meanwhile):
            code, printed, gate = self.fetch("--series", "s1")
        self.assertEqual((code, gate), (1, None))
        self.assertIn("the series s1 is over", printed)

    def test_whoever_still_had_time_when_the_test_closed_stays_in(self):
        self.announce()
        no, waiting, unasked, unclear, over, kept = self.PEOPLE
        _, test = self.with_test({no: "no", waiting: None, unasked: None, unclear: None, over: None, kept: None})
        self.answer(test, kept, "no", at=day(1, 31), keep=True)
        closed = model_tests.stamp(day(1, 30))
        self.mail(test, closed_at=closed)  # closed early, after somebody's invitation was ended, say
        place = lambda volunteer: f"volunteers/{volunteer}/model-tests/{test}/mails.json"
        self.put(place(unasked), {"closed_at": closed})
        self.put(place(unclear), {**self.get(place(unclear)), "closes_at": "soon"})
        self.put(place(over), {**self.get(place(over)), "closes_at": closed})
        # long after everybody's time: what counts is the day the test closed
        series = model_tests.Series(self.bucket, "s1", day(3, 25), test)
        self.assertEqual([volunteer for volunteer in self.PEOPLE if series.problem(volunteer) is None], [waiting, unasked])
        # closed by the tool, before the site wrote it to everyone: the earliest time counts
        self.mail(test, closed_at=model_tests.stamp(self.OVER))
        self.assertIsNotNone(model_tests.Series(self.bucket, "s1", day(3, 25), test).problem(waiting))
        self.put(f"model-tests/{test}-closed.json", {"at": closed})
        self.assertIsNone(model_tests.Series(self.bucket, "s1", day(3, 25), test).problem(waiting))
        # nothing says readably when it was closed: the days up to now count
        self.put(f"model-tests/{test}-closed.json", {"at": "then"})
        self.mail(test, closed_at="then")
        self.assertIsNone(model_tests.Series(self.bucket, "s1", day(2, 1), test).problem(waiting))
        self.assertIsNotNone(model_tests.Series(self.bucket, "s1", day(3, 25), test).problem(waiting))

    def test_after_a_test_that_was_closed_early_the_others_are_trained_on_and_asked_again(self):
        self.announce()
        _, test = self.with_test({self.ONE: "no", **dict.fromkeys(self.PEOPLE[1:])})
        self.mail(test, closed_at=model_tests.stamp(day(1, 30)))
        code, printed, mark = self.fetch("--series", "s1", "--without-test", test, now=day(1, 31))
        self.assertEqual(code, 0, printed)
        self.assertEqual(mark["volunteer_ids"], self.PEOPLE[1:])
        folder = self.release(self.PEOPLE[1:], name="again", weights=b"again")
        second = model_tests.open_test(self.bucket, folder, "s1", day(2, 1))["test"]
        self.assertEqual(sorted(model_tests.invitations(self.bucket)[second]), self.PEOPLE[1:])
        self.assertEqual(self.verdict(second, day(2, 2)), "open")

    def test_whoever_leaves_after_the_first_day_is_left_out_too(self):
        self.announce()
        self.choose(self.ONE, "out", at=day(1, 19))
        code, printed, mark = self.fetch("--series", "s1")
        self.assertEqual((code, mark["volunteer_ids"]), (0, self.PEOPLE[1:]), printed)
        self.assertIn("they left their recordings out of the series s1", printed)
        # the same while their recordings are being fetched
        read, second = self.bucket.read, self.PEOPLE[1]
        self.record(self.ONE, "r2")
        for key in self.keys(f"/{self.ONE}/trainings/s1/2027-01-19"):
            self.bucket.delete(key)

        def then_they_leave(key):
            if key == f"recordings/{second}/r1/s01_001.wav":
                self.choose(second, "out", at=self.TRAINED)
            return read(key)
        import shutil
        shutil.rmtree(self.out)
        with mock.patch.object(self.bucket, "read", then_they_leave):
            code, printed, mark = self.fetch("--series", "s1")
        self.assertEqual((code, mark["volunteer_ids"]), (0, [self.ONE, *self.PEOPLE[2:]]), printed)
        self.assertFalse(os.path.exists(os.path.join(self.out, second)))
        self.assertNotIn(second[:8], printed)

    def test_a_second_download_into_the_same_folder_does_not_say_who_was_left_out(self):
        self.announce()
        self.assertEqual(self.fetch("--series", "s1")[0], 0)
        self.choose(self.ONE, "out", at=self.TRAINED)
        code, printed, mark = self.fetch("--series", "s1")
        self.assertEqual((code, mark["volunteer_ids"]), (0, self.PEOPLE[1:]), printed)
        self.assertFalse(os.path.exists(os.path.join(self.out, self.ONE)))
        self.assertIn("deleted the local copies of 1 recording of 1 volunteer: this download does not use them", printed)
        self.assertNotIn(self.ONE[:8], printed)

    def test_no_repeated_training_when_it_is_not_clear_what_to_repeat(self):
        self.announce()
        _, test = self.with_test()
        look = lambda without: model_tests.Series(self.bucket, "s1", self.OVER, without)
        self.refused("everyone said yes to the model", look, test)
        self.answer(test, self.ONE, "no", at=day(2, 22))
        self.refused("once nobody in it has time left", look, test)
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
        self.announce()
        _, first = self.with_test({self.ONE: "no"})
        model_tests.close(self.bucket, first, day(1, 30), early=True)
        # the training repeated without them: everybody said yes, and it was closed for another reason
        folder = self.release(self.PEOPLE[1:], name="second", weights=b"second")
        second = model_tests.open_test(self.bucket, folder, "s1", day(1, 31))["test"]
        model_tests.close(self.bucket, second, self.OVER, early=True)
        for test in (first, second):
            series = model_tests.Series(self.bucket, "s1", self.OVER, test)
            self.assertIsNotNone(series.problem(self.ONE), test)

    def test_someone_who_takes_back_a_yes_while_their_recordings_are_fetched_is_taken_out(self):
        self.announce()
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
        self.assertIn("no series 's1' was announced", ask())
        self.announce(self.PEOPLE[:5])
        self.assertIsNone(ask())
        self.assertIn("could use is 5, and a test without a release is for the maintainer alone", ask(None, True))
        self.assertIn("can start on 2027-01-18", ask(now=day(1, 17)))
        self.put(f"volunteers/{self.ONE}/ended.json", {"ended_at": "2027-01-11T00:00:00Z"})
        self.assertIn("could use is 4, and a release needs at least 5", ask())
        self.put("stats/milestones.json", {"minimum_reached_at": "2027-01-01T00:00:00Z", "minimum_minutes": 1})
        self.assertIn("the waiting period", ask())
        for volunteer in self.PEOPLE[1:]:
            self.choose(volunteer, "out", day(1, 12))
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
        self.announce()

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
        self.assertEqual(record["results"], {
            "comparison": {"passed": True, "highest_similarity": 0.1, "model_audio_highest_similarity": 0.2, "threshold": 0.25},
            "imitation": {"passed": True, "largest_gain": 0.01, "limit": 0.15}})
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

    def test_both_automatic_checks_must_be_passed_by_this_very_file(self):
        folder = self.release()
        check = imitation.record(0.01, 5, 6, hashlib.sha256(b"weights").hexdigest())
        self.change(folder, "voice.json", imitation_check={**check, "largest_gain": 0.2})
        self.refused("did not pass the imitation check", self.open, folder)
        self.change(folder, "voice.json", imitation_check=check, highest_similarity=0.3)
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
        self.refused("no series 's9' was announced", model_tests.Series, self.bucket, "s9", self.OPENED)
        self.choose(self.ONE, "out", day(1, 10))
        self.refused("could not be used for this series when it was trained", self.open, folder)
        self.choose(self.ONE, "in", day(1, 11))
        self.put(f"volunteers/{self.ONE}/ended.json", {"ended_at": "2027-01-21T00:00:00Z"})
        self.refused("cannot say yes", self.open, folder)
        self.bucket.delete(f"volunteers/{self.ONE}/ended.json")
        self.erase(self.ONE, day(1, 21), keeps=("consent.json", "trainings"))
        self.refused("cannot say yes", self.open, folder)
        self.assertNothingWritten()

    def test_someone_who_left_after_the_training_is_asked_like_everyone(self):
        folder = self.release()
        self.choose(self.ONE, "out", self.TRAINED)  # the model may hold them no more than up to this moment
        self.choose(self.ONE, "out", self.TRAINED + datetime.timedelta(hours=1))
        self.refused("when it was trained", self.open, folder)
        self.assertNothingWritten()
        self.bucket.delete(self.keys(f"/{self.ONE}/trainings/s1/2027-01-20T06")[0])
        self.assertEqual(self.open(folder)["volunteers"], 6, "a no of theirs in the test stops the model")

    def test_someone_is_judged_as_when_their_recordings_were_fetched(self):
        folder = self.release()
        self.silent(closes=self.TRAINED, closed=self.TRAINED)
        self.refused("when it was trained", self.open, folder)
        self.silent(closes=day(1, 21), closed=day(1, 21))
        self.assertEqual(self.open(folder)["volunteers"], 6, "paused only since: they can still answer about this model")

    def test_someone_who_said_no_to_an_earlier_model_of_the_series_is_not_asked_about_another(self):
        folder = self.release(name="other", weights=b"trained at the same time")
        _, test = self.with_test({self.ONE: "no"})
        self.refused("is not over yet", self.open, folder)
        model_tests.close(self.bucket, test, day(1, 30), early=True)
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
        self.announce()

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
        with mock.patch.object(imitation, "LIMIT", 0):
            self.assertIn("did not pass the imitation check", self.may_publish(folder)[1])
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

    def test_a_test_is_closed_only_when_nobody_has_time_left(self):
        _, test = self.with_test({self.ONE: "no", self.PEOPLE[1]: None})
        longer = f"volunteers/{self.PEOPLE[1]}/model-tests/{test}/mails.json"
        self.put(longer, {**self.get(longer), "closes_at": "2027-02-25T06:00:00Z"})
        for now, count in ((day(1, 29), 6), (day(2, 21), 6), (day(2, 22), 1), (day(2, 25, hour=5), 1)):
            code, printed = self.command(model_tests, "close", "--test", test, now=now)
            self.assertEqual(code, 1, now)
            self.assertIn(f"still have time to listen and answer: {count}. Close it after 2027-02-25T06:00:00.000+00:00", printed)
            self.assertNamesNobody(printed)
        self.assertEqual(self.keys("-closed"), [])
        self.assertEqual(self.command(model_tests, "close", "--test", test, now=day(2, 25))[0], 0)

    def test_nobody_has_more_than_twice_the_days_from_the_opening_of_the_test(self):
        _, test = self.with_test({self.ONE: "no", self.PEOPLE[1]: None})
        longer = f"volunteers/{self.PEOPLE[1]}/model-tests/{test}/mails.json"
        self.put(longer, {**self.get(longer), "closes_at": "2027-09-01T06:00:00Z"})  # the site gives days back again and again
        latest = model_tests.time_of(self.get(f"model-tests/{test}.json")["opened_at"]) + datetime.timedelta(days=60)
        code, printed = self.command(model_tests, "close", "--test", test, now=latest - datetime.timedelta(seconds=1))
        self.assertEqual(code, 1)
        self.assertIn(f"answer: 1. Close it after {model_tests.stamp(latest)}", printed)
        self.assertEqual(self.command(model_tests, "close", "--test", test, now=latest)[0], 0)

    def test_everyones_yes_does_not_end_their_time_either(self):
        _, test = self.with_test()
        self.assertIn("still have time to listen and answer: 6.", self.command(model_tests, "close", "--test", test, now=day(2, 1))[1])
        self.assertEqual(self.keys("-closed"), [])

    def test_a_model_that_must_go_is_closed_early(self):
        _, test = self.with_test({self.ONE: None})
        code, printed = self.command(model_tests, "close", "--test", test, now=day(2, 1))
        self.assertEqual(code, 1)
        self.assertIn("--early", printed)
        code, printed = self.command(model_tests, "close", "--test", test, "--early", now=day(2, 1))
        self.assertEqual(code, 0, printed)
        self.assertIn("never published", printed)
        self.assertEqual(self.get(f"model-tests/{test}-closed.json"), {"at": "2027-02-01T06:00:00.000+00:00"})
        # whoever still had time did not fail to answer
        self.assertIsNone(model_tests.Series(self.bucket, "s1", self.OVER, test).problem(self.ONE))

    def test_whoever_has_no_readable_end_has_their_days_from_the_opening_of_the_test(self):
        _, test = self.with_test({self.ONE: "no", self.PEOPLE[1]: None})
        self.mail(test, closes_at="2027-02-01T06:00:00Z")
        place, name = f"volunteers/{self.PEOPLE[1]}/model-tests/{test}/mails.json", f"model-tests/{test}.json"
        kept, record = dict(self.bucket.client.objects), self.get(name)
        close = lambda now: self.command(model_tests, "close", "--test", test, now=now)
        for mails in ({}, {"opened_at": "2027-01-23T06:00:00Z", "closes_at": "soon"}):
            # 30 days when the site's rules do not say how many, or say nothing that can be used
            for days, over in ((None, day(2, 21)), ("20", day(2, 21)), (0, day(2, 21)), (True, day(2, 21)), (20, day(2, 11))):
                with self.subTest(mails=mails, days=days):
                    self.put("stats/rules.json", {"model_test_days": days})
                    self.put(place, mails)
                    code, printed = close(over - datetime.timedelta(seconds=1))
                    self.assertEqual(code, 1)
                    self.assertIn(f"answer: 1. Close it after {model_tests.stamp(over)}", printed)
                    self.assertEqual(close(over)[0], 0)
                    self.bucket.client.objects = dict(kept)
        # not even the opening of the test can be read: nothing keeps it open
        self.bucket.delete(place)
        self.put(name, {**record, "opened_at": "then"})
        self.assertEqual(close(day(2, 1))[0], 0)

    def test_a_test_that_is_over_already_is_closed_without_waiting(self):
        _, test = self.with_test()
        kept = dict(self.bucket.client.objects)
        for case, change in {
                "a deleted account": lambda: self.erase(self.ONE, day(2, 1)),
                "an ended invitation": lambda: self.put(f"volunteers/{self.ONE}/ended.json", {
                    "ended_at": "2027-02-01T00:00:00Z"}),
                "closed by the site": lambda: self.mail(test, closed_at="2027-02-01T06:00:00Z")}.items():
            with self.subTest(case=case):
                change()
                self.assertEqual(self.command(model_tests, "close", "--test", test, now=day(2, 1, hour=7))[0], 0)
                self.bucket.client.objects = dict(kept)

    def test_a_published_model_is_taken_down_without_waiting(self):
        _, test = self.with_test()
        model_tests.note_published(self.bucket, test, self.OVER)
        self.answer(test, self.ONE, "taken_back", at=day(3, 1))
        self.mail(test, closes_at="2027-04-01T06:00:00Z")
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
        self.announce()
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

    def test_a_model_stays_after_a_yes_taken_back_until_the_test_is_over(self):
        folder, test = self.with_test()
        self.answer(test, self.ONE, "taken_back", at=day(2, 1))
        for now in (day(2, 1), day(2, 20)):
            self.assertIn("do not publish it", self.check(now))
            self.assertTrue(self.there(folder))
        kept = dict(self.bucket.client.objects)
        # they can still change it
        self.answer(test, self.ONE, "yes", at=day(2, 21))
        self.assertNotIn("do not publish it", self.check())
        self.assertEqual(self.verdict(test), "yes")
        self.assertTrue(self.there(folder))
        # they did not
        self.bucket.client.objects = kept
        self.mail(test, closed_at="2027-02-22T07:00:00Z")
        self.assertIn("its test ended without a yes from everyone", self.check())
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

    def test_a_release_that_did_not_pass_both_checks_is_said_and_kept(self):
        folder = self.release()
        with mock.patch.object(imitation, "LIMIT", 0):
            self.assertRegex(self.check(), f"!!! {re.escape(folder)}.*nobody may listen to this model.*imitation check")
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
