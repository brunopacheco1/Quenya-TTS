"""Tests for quenya_tts.volunteers with an in-memory, encrypted bucket (no storage account needed)."""

import argparse
import base64
import contextlib
import datetime
import io
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

from quenya_tts import volunteers

SITE = {"minimum_training_minutes": 60, "training_wait_days": 30}
UTC = datetime.timezone.utc


class FakeClient:
    class exceptions:
        class NoSuchKey(Exception):
            pass

    def __init__(self, objects):
        self.objects = objects  # key -> (bytes, metadata)

    def get_paginator(self, _):
        objects = self.objects

        class Paginator:
            def paginate(self, Bucket, Prefix):
                yield {"Contents": [{"Key": key, "Size": len(data)} for key, (data, _) in sorted(objects.items())
                                    if key.startswith(Prefix)]}
        return Paginator()

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            raise self.exceptions.NoSuchKey(Key)

        class Body:
            def __init__(self, data):
                self.data = data

            def read(self):
                return self.data
        return {"Body": Body(self.objects[Key][0])}

    def head_object(self, Bucket, Key):
        return {"Metadata": self.objects[Key][1]}

    def put_object(self, Bucket, Key, Body, ContentType, Metadata):
        self.objects[Key] = (Body, Metadata)

    def delete_object(self, Bucket, Key):
        self.objects.pop(Key, None)


KEY = bytes([9] * 32)


def bucket_with(objects):
    """Stores the objects encrypted, the way the site stores them."""
    def sealed_meta(key, meta):
        return {"sealed": base64.b64encode(volunteers.seal(KEY, json.dumps(meta).encode(), "metadata", key)).decode()}
    encoded = {key: (volunteers.seal(KEY, json.dumps(value).encode() if isinstance(value, dict) else value, "object", key),
                     sealed_meta(key, meta))
               for key, (value, meta) in objects.items()}
    return volunteers.Bucket("test", FakeClient(encoded), KEY)


class EncryptionTest(unittest.TestCase):

    def test_reads_what_the_site_encrypted(self):
        # made by quenya-voices src/storage.js seal(), with the key of 32 bytes of 9, for this object name
        name = "recordings/0123456789abcdef/r1/s01_001.wav"
        body = base64.b64decode("UVZFMiZQbUucNBPFpo0fDKLS6R2MsPHNE8+6DbFLUNzFU8DJhM0xUSDM")
        meta = base64.b64decode("UVZFMoYpNQzfjYKgbIqgaAzrkLZ17jmIvXQmDTPKRB0zIT9NZLecp379kEfjj8XyOn0=")
        self.assertEqual(volunteers.unseal(KEY, body, "object", name).decode(), "Elen síla")
        self.assertEqual(json.loads(volunteers.unseal(KEY, meta, "metadata", name)), {"seconds": "3.25"})
        # an object that was moved or copied to another name inside the storage does not open
        with self.assertRaises(Exception):
            volunteers.unseal(KEY, body, "object", "recordings/fedcba9876543210/r1/s01_001.wav")
        with self.assertRaises(Exception):
            volunteers.unseal(KEY, body, "metadata", name)

    def test_wrong_key_or_plain_data_is_refused(self):
        sealed = volunteers.seal(KEY, b"data", "object", "a/b")
        self.assertEqual(volunteers.unseal(KEY, sealed, "object", "a/b"), b"data")
        with self.assertRaises(Exception):
            volunteers.unseal(bytes(32), sealed, "object", "a/b")
        with self.assertRaises(ValueError):
            volunteers.unseal(KEY, b"RIFF....plain wav", "object", "a/b")

    def test_key_must_be_32_bytes(self):
        self.assertEqual(volunteers.storage_key(base64.b64encode(KEY).decode()), KEY)
        with self.assertRaises(ValueError):
            volunteers.storage_key("")

    def test_sizes_are_those_of_the_decrypted_objects(self):
        bucket = bucket_with({"a/b": (b"12345", {})})
        self.assertEqual(bucket.keys("a/"), [("a/b", 5)])


VOLUNTEER = "0123456789abcdef"
RECORDING = "rabc123def"


# what a volunteer ticks in step 1: the consent to training and testing, and no yes to publishing
STEP_1 = {"own_voice": True, "train_and_test": True, "terms": True}


def accepted_site(extra=None):
    objects = {
        f"accepted/{VOLUNTEER}/{RECORDING}": (b"", {"seconds": "4.0"}),
        f"volunteers/{VOLUNTEER}/consent.json": (consent(), {}),
        f"recordings/{VOLUNTEER}/{RECORDING}/recording.json": ({
            "id": RECORDING, "session": 1, "status": "accepted", "created_at": "2026-10-18T10:00:00Z",
            "review": {"s01_001": {"status": "good"}, "s01_002": {"status": "good"}}}, {}),
        f"recordings/{VOLUNTEER}/{RECORDING}/s01_001.wav": (b"RIFF-one", {}),
        f"recordings/{VOLUNTEER}/{RECORDING}/s01_002.wav": (b"RIFF-two", {}),
        f"recordings/{VOLUNTEER}/{RECORDING}/s01_003.wav": (b"RIFF-not-reviewed", {}),
    }
    objects.update(extra or {})
    return bucket_with(objects)


class TrainingGateTest(unittest.TestCase):

    def test_waits_for_the_minimum_and_then_the_waiting_period(self):
        now = datetime.datetime(2026, 12, 1, tzinfo=UTC)
        self.assertIn("only 59.0 of the 60", volunteers.training_gate(59 * 60, None, now, SITE))
        self.assertIn("has not recorded", volunteers.training_gate(3600, None, now, SITE))
        milestones = {"minimum_reached_at": "2026-11-15T00:00:00Z"}
        self.assertIn("2026-12-15", volunteers.training_gate(3600, milestones, now, SITE))
        self.assertIsNone(volunteers.training_gate(3600, milestones, datetime.datetime(2026, 12, 16, tzinfo=UTC), SITE))

    def test_uses_the_rules_the_site_saved_with_the_milestone(self):
        now = datetime.datetime(2026, 12, 1, tzinfo=UTC)
        milestones = {"minimum_reached_at": "2026-11-15T00:00:00Z", "minimum_minutes": 120, "training_wait_days": 10}
        self.assertIn("of the 120 minutes", volunteers.training_gate(3600, milestones, now))
        self.assertIsNone(volunteers.training_gate(120 * 60, milestones, now))

    def test_counts_accepted_seconds_from_the_markers(self):
        self.assertEqual(volunteers.accepted_seconds(accepted_site()), {VOLUNTEER: 4.0})


def consent(**extra):
    return {"licence": "training-only", "credit_name": "Ana", "consent_version": "2026-10-18",
            "accepted": dict(STEP_1), **extra}


def recording_json(**extra):
    return {"id": RECORDING, "session": 1, "status": "accepted", "created_at": "2026-10-18T10:00:00Z",
            "review": {"s01_001": {"status": "good"}}, **extra}


# a series of trainings that includes everyone, with all their recordings (tests/test_model_tests.py has the real ones)
EVERYONE = types.SimpleNamespace(name="s1", record={"starts_at": "2026-11-30T00:00:00.000+00:00"},
                                 problem=lambda volunteer: None, uses=lambda volunteer, recording: True)


class LocalFolders(unittest.TestCase):
    """Points the corpora and models at a temporary folder, so that the tests never delete the real ones."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = os.path.join(self.tmp.name, "volunteers")
        self.corpora = os.path.join(self.tmp.name, "Corpora")
        self.models = os.path.join(self.tmp.name, "Models")
        for patch in (mock.patch.dict(os.environ, {"QUENYA_CORPORA_DIR": os.path.join(self.corpora, "Quenya")}),
                      mock.patch.object(volunteers.toucan, "CORPORA_DIR", self.corpora),
                      mock.patch.object(volunteers.toucan, "MODEL_DIR", self.models)):
            patch.start()
            self.addCleanup(patch.stop)
        self.corpus = os.path.join(self.corpora, "Quenya", "Volunteers")
        self.cache = os.path.join(self.corpora, "Quenya_Volunteers")
        self.model = os.path.join(self.models, "ToucanTTS_Quenya")

    def make_prepared(self):
        """What an earlier run left: a corpus, Toucan's cache of it and a trained public model."""
        for folder in (self.corpus, self.cache, self.model):
            os.makedirs(folder, exist_ok=True)
            open(os.path.join(folder, "something"), "w").close()

    def download(self, bucket, **options):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            result = volunteers.download(bucket, self.out, **options)
        return result, printed.getvalue()

    def tsv_rows(self):
        with open(os.path.join(self.out, "volunteers.tsv"), encoding="utf8") as f:
            return [line.rstrip("\n").split("\t") for line in f]


class DownloadTest(LocalFolders):

    def test_downloads_only_good_lines_of_accepted_recordings(self):
        result, _ = self.download(accepted_site())
        folder = os.path.join(self.out, VOLUNTEER, RECORDING)
        self.assertEqual(sorted(os.listdir(folder)), ["recording.json", "s01_001.wav", "s01_002.wav"])
        self.assertEqual(result[0][1], f"v01234567_{RECORDING}")
        rows = self.tsv_rows()
        self.assertEqual(rows[0], ["folder", "speaker", "credit_name", "sharing", "consent_version", "session",
                                   "good_lines"], "nothing about publishing a model")
        self.assertEqual(rows[1], [f"{VOLUNTEER}/{RECORDING}", f"v01234567_{RECORDING}", "Ana", "training-only",
                                   "2026-10-18", "1", "2"])

    def test_writes_the_rules_in_force(self):
        self.download(accepted_site())
        with open(os.path.join(self.out, "rules.json"), encoding="utf8") as f:
            self.assertEqual(json.load(f), volunteers.RULES)
        self.download(accepted_site({"stats/rules.json": ({"consent_minimum_version": "2026-01-01",
                                                           "recording_wait_days": 10}, {})}))
        with open(os.path.join(self.out, "rules.json"), encoding="utf8") as f:
            self.assertEqual(json.load(f), {"consent_minimum_version": "2026-01-01", "recording_wait_days": 10,
                                            "minimum_volunteers": 5, "maximum_share_percent": 50})

    def test_erasure_deletes_local_copies_the_corpus_and_the_model(self):
        self.download(accepted_site())
        self.make_prepared()
        erased = bucket_with({
            f"accepted/{VOLUNTEER}/{RECORDING}": (b"", {"seconds": "4.0"}),  # stale marker
            f"erasures/{VOLUNTEER}.json": ({"volunteer": VOLUNTEER, "erased_at": "2026-10-19T00:00:00Z"}, {}),
        })
        result, printed = self.download(erased)
        self.assertEqual(result, [])
        self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)))
        for folder in (self.corpus, self.cache, self.model):
            self.assertFalse(os.path.exists(folder), folder)
        self.assertIn(f"left out volunteer {VOLUNTEER}: their account was deleted", printed)
        self.assertIn("ToucanTTS_Quenya: trained on recordings of a volunteer whose account was deleted", printed)
        self.assertIn("anywhere else", printed)  # a model kept elsewhere is the maintainer's to delete

    def test_erasure_deletes_every_local_model_that_learned_from_the_volunteers(self):
        self.download(accepted_site())
        self.make_prepared()

        def model(name, corpora):
            folder = os.path.join(self.models, name)
            os.makedirs(folder)
            with open(os.path.join(folder, "training.json"), "w", encoding="utf8") as f:
                json.dump({"corpora": corpora, "public": False, "runs": []}, f)
            return folder
        experimental = model("ToucanTTS_Quenya_experimental", ["Atanquesta", "Glaemscrafu", "Volunteers"])
        other = model("ToucanTTS_Quenya_thesis", ["Atanquesta", "Glaemscrafu"])
        os.makedirs(os.path.join(self.models, "Embedding"))  # Toucan's own files, without a training.json
        erased = bucket_with({
            f"erasures/{VOLUNTEER}.json": ({"volunteer": VOLUNTEER, "erased_at": "2026-10-19T00:00:00Z"}, {}),
        })
        _, printed = self.download(erased)
        self.assertFalse(os.path.exists(self.model))
        self.assertFalse(os.path.exists(experimental), "it was trained on the volunteers too")
        self.assertTrue(os.path.exists(other), "a model that never heard a volunteer stays")
        self.assertTrue(os.path.exists(os.path.join(self.models, "Embedding")))
        self.assertIn("ToucanTTS_Quenya_experimental", printed)

    def test_a_record_under_another_name_is_not_an_erasure(self):
        self.download(accepted_site())
        planted = accepted_site({
            "erasures/fedcba9876543210.json": ({"volunteer": VOLUNTEER, "erased_at": "2026-10-19T00:00:00Z"}, {}),
        })
        result, _ = self.download(planted)
        self.assertEqual(len(result), 1)
        self.assertTrue(os.path.exists(os.path.join(self.out, VOLUNTEER, RECORDING, "s01_001.wav")))

    def test_local_copies_this_download_does_not_use_are_deleted(self):
        self.download(accepted_site())
        folder = os.path.join(self.out, VOLUNTEER, RECORDING)
        self.assertTrue(os.path.exists(folder))
        notes = os.path.join(self.out, "notes")  # not named like one of the site's ids: not this script's
        os.makedirs(os.path.join(notes, "listening"))
        # the terms changed, and this volunteer has not accepted them yet
        site = accepted_site({"stats/rules.json": ({"consent_minimum_version": "2026-11-01"}, {})})
        result, printed = self.download(site)
        self.assertEqual(result, [])
        self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)), "the folder holds what may be trained on")
        self.assertIn("deleted the local copies of 1 recording of 1 volunteer: this download does not use them", printed)
        self.assertTrue(os.path.exists(os.path.join(notes, "listening")))
        self.assertEqual(self.tsv_rows(), [self.tsv_rows()[0]])  # only the header: nobody is listed
        # a recording still in its waiting time is not kept either
        now = datetime.datetime(2026, 12, 1, tzinfo=UTC)
        path = f"recordings/{VOLUNTEER}/{RECORDING}/recording.json"
        waiting = accepted_site({path: (recording_json(reviewed_at="2026-11-25T00:00:00Z"), {})})
        self.assertEqual(len(self.download(waiting, now=now)[0]), 1)
        self.assertEqual(self.download(waiting, for_training=True, now=now, series=EVERYONE)[0], [])
        self.assertFalse(os.path.exists(folder))

    def test_every_run_deletes_the_prepared_corpus_but_keeps_the_model_without_an_erasure(self):
        self.make_prepared()
        _, printed = self.download(accepted_site())
        self.assertFalse(os.path.exists(self.corpus))
        self.assertFalse(os.path.exists(self.cache))
        self.assertTrue(os.path.exists(self.model))
        self.assertIn(f"deleted {self.corpus}", printed)

    def test_leaves_out_volunteers_whose_consent_does_not_allow_it(self):
        cases = [(None, "no consent record"),
                 (consent(licence="cc-by"), "the licence is not training-only"),
                 (consent(consent_version="2026-09-01"), "older than 2026-10-01"),
                 (consent(consent_version=None), "does not say which terms it was given to")]
        for record, reason in cases:
            with self.subTest(reason=reason, record=record):
                site = accepted_site({"stats/rules.json": ({"consent_minimum_version": "2026-10-01"}, {})})
                if record is None:
                    del site.client.objects[f"volunteers/{VOLUNTEER}/consent.json"]
                else:
                    site = accepted_site({"stats/rules.json": ({"consent_minimum_version": "2026-10-01"}, {}),
                                          f"volunteers/{VOLUNTEER}/consent.json": (record, {})})
                result, printed = self.download(site)
                self.assertEqual(result, [])
                self.assertIn(f"left out volunteer {VOLUNTEER}: ", printed)
                self.assertIn(reason, printed)
                self.assertNotIn("Ana", printed)  # only the scrambled id is printed
        # the same version as the minimum, or a newer one, is accepted
        site = accepted_site({"stats/rules.json": ({"consent_minimum_version": "2026-10-18"}, {})})
        self.assertEqual(len(self.download(site)[0]), 1)

    def test_only_the_consent_to_training_and_testing_counts(self):
        # the ids of earlier terms stood for other texts, also "training", and "open_model" and "models" for a yes
        # to publishing: none of them is step 1, whatever the version of the terms says
        old = {"own_voice": True, "terms": True}
        for accepted in (None, "everything", ["train_and_test"], {}, old, {**old, "training": True},
                         {**old, "open_model": True}, {**old, "training": True, "models": True},
                         {**old, "train_and_test": False}, {**old, "train_and_test": "yes"}, {**old, "train_and_test": 1}):
            with self.subTest(accepted=accepted):
                record = consent(accepted=accepted, consent_version="2027-01-15")
                result, printed = self.download(accepted_site({f"volunteers/{VOLUNTEER}/consent.json": (record, {})}))
                self.assertEqual(result, [])
                self.assertIn(f"left out volunteer {VOLUNTEER}: they did not tick the consent to training and testing "
                              "(train_and_test)", printed)
                self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)))
        record = consent()
        del record["accepted"]
        self.assertIn("train_and_test", volunteers.consent_problem(record, volunteers.RULES))
        self.assertIsNone(volunteers.consent_problem(consent(), volunteers.RULES))

    def test_no_option_asks_for_a_consent_to_publish(self):
        said = io.StringIO()
        with mock.patch("sys.argv", ["volunteers", "download", "-o", self.out, "--for-models"]), \
                contextlib.redirect_stderr(said), self.assertRaises(SystemExit):
            volunteers.main()
        self.assertIn("unrecognized arguments: --for-models", said.getvalue())

    def test_for_training_leaves_out_recordings_still_in_their_waiting_time(self):
        now = datetime.datetime(2026, 12, 1, tzinfo=UTC)
        path = f"recordings/{VOLUNTEER}/{RECORDING}/recording.json"
        for reviewed_at, kept, reason in [(None, False, "no date of acceptance"),
                                          ("2026-11-15T00:00:00Z", False, "accepted less than 30 days ago"),
                                          ("2026-10-31T23:59:59Z", True, None)]:
            with self.subTest(reviewed_at=reviewed_at):
                record = recording_json(reviewed_at=reviewed_at) if reviewed_at else recording_json()
                site = accepted_site({path: (record, {})})
                result, printed = self.download(site, for_training=True, now=now, series=EVERYONE)
                self.assertEqual(len(result), 1 if kept else 0)
                if reason:
                    self.assertIn(f"left out 1 recording: {reason}", printed)
                # the waiting time only applies with --for-training
                self.assertEqual(len(self.download(site, now=now)[0]), 1)
        # the site's own waiting time wins over the default
        site = accepted_site({path: (recording_json(reviewed_at="2026-11-25T00:00:00Z"), {}),
                              "stats/rules.json": ({"recording_wait_days": 5}, {})})
        self.assertEqual(len(self.download(site, for_training=True, now=now, series=EVERYONE)[0]), 1)

    def test_no_training_without_a_series(self):
        with self.assertRaises(ValueError):
            volunteers.download(accepted_site(), self.out, for_training=True)
        for options, said in ((["--for-training"], "--for-training needs --series"),
                              (["--series", "s1"], "go with --for-training"),
                              (["--without-test", "t1"], "go with --for-training")):
            printed = io.StringIO()
            with mock.patch.object(volunteers.Bucket, "from_environment", side_effect=AssertionError("not asked")), \
                    mock.patch("sys.argv", ["volunteers", "download", "-o", self.out, *options]), \
                    contextlib.redirect_stderr(printed), self.assertRaises(SystemExit) as stop:
                volunteers.main()
            self.assertEqual(stop.exception.code, 2)
            self.assertIn(said, printed.getvalue())

    def test_someone_whose_invitation_was_ended_is_left_out_of_every_download(self):
        ended = {f"volunteers/{VOLUNTEER}/ended.json": ({"ended_at": "2026-11-20T00:00:00Z"}, {})}
        result, printed = self.download(accepted_site(ended))
        self.assertEqual(result, [])
        self.assertIn("left out 1 volunteer: their invitation to the site was ended", printed)
        self.assertNotIn(VOLUNTEER, printed)
        # also one that is no JSON object: something is there
        self.assertEqual(self.download(accepted_site({f"volunteers/{VOLUNTEER}/ended.json": (b"", {})}))[0], [])

    def test_deletes_kept_checkpoints_of_runs_older_than_an_erasure(self):
        runs = os.path.join(self.tmp.name, "runs")
        for run in ("20261001-120000", "20261101-120000", "notadate"):
            os.makedirs(os.path.join(runs, run, "private"))
        os.makedirs(os.path.join(runs, "20260901-120000"))  # no checkpoint kept
        erased = bucket_with({
            f"erasures/{VOLUNTEER}.json": ({"volunteer": VOLUNTEER, "erased_at": "2026-10-19T00:00:00Z"}, {}),
        })
        _, printed = self.download(erased, runs=runs)
        self.assertFalse(os.path.exists(os.path.join(runs, "20261001-120000", "private")))
        self.assertTrue(os.path.exists(os.path.join(runs, "20261001-120000")))  # the logs and samples stay
        self.assertTrue(os.path.exists(os.path.join(runs, "20261101-120000", "private")))
        self.assertTrue(os.path.exists(os.path.join(runs, "notadate", "private")))
        self.assertIn("20261001-120000", printed)
        self.assertIn("check it by hand", printed)
        # without erasures nothing is deleted
        self.download(accepted_site(), runs=runs)
        self.assertTrue(os.path.exists(os.path.join(runs, "20261101-120000", "private")))


class GateTest(LocalFolders):

    def test_the_mark_of_the_gate_and_the_commands_that_carry_it(self):
        now = datetime.datetime(2026, 12, 1, tzinfo=UTC)
        os.makedirs(self.out)
        downloaded = [(os.path.join(self.out, VOLUNTEER, "r2"), "v01234567_r2", {}, {}, []),
                      (os.path.join(self.out, VOLUNTEER, RECORDING), "v01234567_r1", {}, {}, [])]
        path = volunteers.write_gate(self.out, now, 3630, downloaded, EVERYONE)
        with open(path, encoding="utf8") as f:
            self.assertEqual(json.load(f), {"series": "s1", "series_starts_at": "2026-11-30T00:00:00.000+00:00",
                                            "at": "2026-12-01T00:00:00+00:00", "accepted_minutes": 60.5,
                                            "recordings": ["v01234567_r1", "v01234567_r2"],
                                            "volunteer_ids": [VOLUNTEER]})
        command = volunteers.prepare_commands(downloaded, "recording/script.tsv", path)[0]
        self.assertTrue(command.startswith("python -m quenya_tts.prepare_corpus --audio "))
        self.assertTrue(command.endswith(f"--name Volunteers --gate {path}"))
        self.assertNotIn("--gate", volunteers.prepare_commands(downloaded, "recording/script.tsv")[0])

    def test_publish_takes_the_ids_and_recordings_that_the_mark_gives(self):
        # what quenya_tts.train copies from the mark into training.json is what quenya_tts.publish asks for
        from quenya_tts import publish
        now = datetime.datetime(2026, 12, 1, tzinfo=UTC)
        downloaded, _ = self.download(accepted_site(), now=now)
        with open(volunteers.write_gate(self.out, now, 3630, downloaded), encoding="utf8") as f:
            mark = json.load(f)
        info = {"volunteer_recordings": mark["recordings"], "volunteer_ids": mark["volunteer_ids"]}
        self.assertEqual(info["volunteer_ids"], [VOLUNTEER], "whole ids, not the first 8 characters")
        self.assertIsNone(publish.recordings_problem(info, self.out))

    def test_a_new_download_removes_an_earlier_mark(self):
        os.makedirs(self.out)
        path = volunteers.write_gate(self.out, datetime.datetime(2026, 12, 1, tzinfo=UTC), 3600)
        self.download(accepted_site())
        self.assertFalse(os.path.exists(path))


class WithdrawalTest(LocalFolders):

    NOW = datetime.datetime(2026, 12, 12, tzinfo=UTC)
    PROOF = {"consent_version": "2026-10-18", "accepted_at": "2026-10-18T10:00:00Z"}

    def record(self, volunteer, erased_at, **extra):
        return {"volunteer": volunteer, "erased_at": erased_at, **extra}

    def test_a_withdrawal_with_accepted_recordings_says_by_when_a_published_model_must_go(self):
        records = [
            self.record("a" * 16, "2026-12-01T09:00:00Z", reason="withdrawn", consent=self.PROOF),
            self.record("b" * 16, "2026-12-02T09:00:00Z", consent=self.PROOF),  # an older record, without a reason
            self.record("c" * 16, "2026-12-03T09:00:00Z", reason="withdrawn"),  # nothing of theirs was accepted
            self.record("d" * 16, "2026-12-04T09:00:00Z", reason="inactive", consent=self.PROOF),
            self.record("e" * 16, "2026-12-05T09:00:00Z", reason="ended", consent=self.PROOF),
            self.record("f" * 16, "2026-09-01T09:00:00Z", reason="withdrawn", consent=self.PROOF),  # long ago
        ]
        lines = volunteers.withdrawal_notices(records, self.NOW)
        self.assertEqual(len(lines), 2)
        self.assertIn("volunteer aaaaaaaaaaaaaaaa withdrew their consent on 2026-12-01", lines[0])
        self.assertIn("stop offering it by 2027-01-01", lines[0])
        self.assertIn("bbbbbbbbbbbbbbbb", lines[1])
        self.assertIn("by 2027-01-02", lines[1])

    def test_one_month_is_never_longer_than_a_calendar_month(self):
        day = lambda *date: datetime.datetime(*date, tzinfo=UTC)
        self.assertEqual(volunteers.one_month_after(day(2026, 12, 15)), day(2027, 1, 15))
        self.assertEqual(volunteers.one_month_after(day(2027, 1, 31)), day(2027, 2, 28))
        self.assertEqual(volunteers.one_month_after(day(2028, 1, 30)), day(2028, 2, 29))
        self.assertEqual(volunteers.one_month_after(day(2027, 3, 31)), day(2027, 4, 30))

    def test_a_download_prints_the_notice(self):
        site = accepted_site({"erasures/aaaaaaaaaaaaaaaa.json": (
            self.record("a" * 16, "2026-12-01T09:00:00Z", reason="withdrawn", consent=self.PROOF), {})})
        _, printed = self.download(site, now=self.NOW)
        self.assertIn("!!! volunteer aaaaaaaaaaaaaaaa withdrew their consent on 2026-12-01", printed)
        _, later = self.download(site, now=self.NOW + datetime.timedelta(days=90))
        self.assertNotIn("withdrew", later)


class AfterADeletionTest(LocalFolders):
    """What the site's records of deleted accounts do to local models, kept checkpoints and released copies."""

    ERASED = "2026-10-19T00:00:00Z"

    def trained_model(self, name, corpora=("Volunteers",), recordings=None, started=("2026-10-01T10:00:00+0000",)):
        folder = os.path.join(self.models, name)
        os.makedirs(folder)
        info = {"corpora": list(corpora), "public": True, "runs": [{"started_at": at, "corpora": list(corpora)} for at in started]}
        if recordings is not None:
            info["volunteer_recordings"] = recordings
        with open(os.path.join(folder, "training.json"), "w", encoding="utf8") as f:
            json.dump(info, f)
        return folder

    def erased_site(self, **extra):
        return bucket_with({f"erasures/{VOLUNTEER}.json": ({"volunteer": VOLUNTEER, "erased_at": self.ERASED, **extra}, {})})

    def test_a_model_is_deleted_whatever_the_download_folder_holds(self):
        # the download folder is new: it never held the erased person's recordings
        heard = self.trained_model("ToucanTTS_Quenya", recordings=[f"v{VOLUNTEER[:8]}_r1", "vffffffff_r2"])
        _, printed = self.download(self.erased_site())
        self.assertFalse(os.path.exists(heard), "its training.json names a recording of the erased volunteer")
        self.assertIn("anywhere else", printed)

    def test_a_model_that_never_heard_them_or_was_trained_later_is_kept(self):
        others = self.trained_model("ToucanTTS_Quenya", recordings=["vffffffff_r2"])
        later = self.trained_model("Later", recordings=[f"v{VOLUNTEER[:8]}_r9"], started=("2026-10-20T10:00:00+0000",))
        resumed = self.trained_model("Resumed", recordings=[f"v{VOLUNTEER[:8]}_r1"],
                             started=("2026-10-01T10:00:00+0200", "2026-11-01T10:00:00+0100"))
        unknown = self.trained_model("Unknown", recordings=None)
        thesis = self.trained_model("Thesis", corpora=("Glaemscrafu",))
        self.download(self.erased_site())
        self.assertTrue(os.path.exists(others), "it lists only other volunteers")
        self.assertTrue(os.path.exists(later), "trained after the deletion: on recordings made since they came back")
        self.assertFalse(os.path.exists(resumed), "its first run was before the deletion")
        self.assertFalse(os.path.exists(unknown), "it does not say what it heard")
        self.assertTrue(os.path.exists(thesis), "it never heard a volunteer")

    def runs_folder(self):
        runs = os.path.join(self.tmp.name, "runs")
        for run in ("20261001-120000", "20261101-120000"):
            os.makedirs(os.path.join(runs, run, "private"))
            os.makedirs(os.path.join(runs, run, "release"))
            open(os.path.join(runs, run, "release", "quenya_tts.pt"), "w").close()
            open(os.path.join(runs, run, "release", "voice.json"), "w").close()
            with open(os.path.join(runs, run, "training.json"), "w", encoding="utf8") as f:
                json.dump({"corpora": ["Volunteers"], "public": True, "runs": [],
                           "volunteer_recordings": [f"v{VOLUNTEER[:8]}_r1"]}, f)
        return runs

    def test_a_released_model_goes_after_a_withdrawal_and_stays_after_another_deletion(self):
        now = datetime.datetime(2026, 11, 20, tzinfo=UTC)
        proof = {"consent_version": "2026-10-18"}
        for record, gone in [({"reason": "withdrawn", "consent": proof}, True),
                             ({"consent": proof}, True),                       # an older record: a withdrawal
                             ({"reason": "inactive", "consent": proof}, False),
                             ({"reason": "ended", "consent": proof}, False),
                             ({"reason": "unused", "consent": proof}, False),
                             ({"reason": "ended", "withdrawn_at": "2026-10-25T00:00:00Z", "consent": proof}, False),
                             ({"reason": "withdrawn", "withdrawn_at": "2026-10-25T00:00:00Z", "consent": proof}, True),
                             ({"reason": "withdrawn"}, False)]:                 # nothing of theirs was accepted
            with self.subTest(record=record):
                runs = self.runs_folder()
                _, printed = self.download(self.erased_site(**record), runs=runs, now=now)
                before, after = (os.path.join(runs, run) for run in ("20261001-120000", "20261101-120000"))
                self.assertEqual(not os.path.exists(os.path.join(before, "release", "quenya_tts.pt")), gone)
                self.assertTrue(os.path.exists(os.path.join(before, "release", "voice.json")), "only the model file goes")
                self.assertTrue(os.path.exists(os.path.join(after, "release", "quenya_tts.pt")), "trained after it")
                self.assertFalse(os.path.exists(os.path.join(before, "private")), "the kept checkpoint goes after any deletion")
                self.assertTrue(os.path.exists(os.path.join(after, "private")))
                released = os.path.join(before, "release", "quenya_tts.pt")
                never = f"!!! {released}: the model learned from a volunteer whose account was deleted since. If it is not published yet, it never will be"
                if gone:
                    self.assertIn("If you published it, take it down too", printed)
                    self.assertNotIn("it never will be", printed)
                else:
                    self.assertIn(never, printed, "nobody is left to say yes to it")
                self.assertNotIn(f"!!! {os.path.join(after, 'release')}", printed)
                import shutil
                shutil.rmtree(runs)

    def test_a_kept_checkpoint_is_deleted_after_ninety_days(self):
        runs = self.runs_folder()
        now = datetime.datetime(2027, 1, 15, tzinfo=UTC)  # 106 and 75 days after the two runs
        _, printed = self.download(accepted_site(), runs=runs, now=now)
        self.assertFalse(os.path.exists(os.path.join(runs, "20261001-120000", "private")))
        self.assertTrue(os.path.exists(os.path.join(runs, "20261101-120000", "private")))
        self.assertTrue(os.path.exists(os.path.join(runs, "20261001-120000", "release", "quenya_tts.pt")), "a release is kept")
        self.assertIn("deleted after 90 days", printed)
        self.download(accepted_site(), runs=runs, now=now + datetime.timedelta(days=60), checkpoint_days=0)
        self.assertTrue(os.path.exists(os.path.join(runs, "20261101-120000", "private")), "0 keeps them")

    def test_an_earlier_withdrawal_of_someone_who_came_back_still_counts(self):
        records = [{"volunteer": VOLUNTEER, "erased_at": "2026-12-10T00:00:00Z", "reason": "withdrawn",
                    "earlier": [{"erased_at": "2026-12-01T00:00:00Z", "reason": "withdrawn", "consent": {"consent_version": "x"}}]}]
        self.assertEqual(volunteers.withdrawals(records), {VOLUNTEER: datetime.datetime(2026, 12, 1, tzinfo=UTC)})
        lines = volunteers.withdrawal_notices(records, datetime.datetime(2026, 12, 12, tzinfo=UTC))
        self.assertIn("by 2027-01-01", lines[0])
        # the month runs from the withdrawal, which can be later than the deletion
        late = [{"volunteer": VOLUNTEER, "erased_at": "2026-06-01T00:00:00Z", "reason": "withdrawn",
                 "withdrawn_at": "2026-12-05T00:00:00Z", "consent": {"consent_version": "x"}}]
        self.assertIn("by 2027-01-05", volunteers.withdrawal_notices(late, datetime.datetime(2026, 12, 12, tzinfo=UTC))[0])

    def test_a_consent_from_before_the_deletion_is_not_a_new_consent(self):
        # an erasure that stopped half-way: the record is there, the consent and the accepted recordings still are
        left = accepted_site({
            f"volunteers/{VOLUNTEER}/consent.json": (consent(accepted_at="2026-10-18T09:00:00Z"), {}),
            f"erasures/{VOLUNTEER}.json": ({"volunteer": VOLUNTEER, "erased_at": self.ERASED}, {}),
        })
        result, printed = self.download(left)
        self.assertEqual(result, [])
        self.assertIn(f"left out volunteer {VOLUNTEER}: their account was deleted", printed)
        # invited again and accepted again after the deletion: a new consent
        back = accepted_site({
            f"volunteers/{VOLUNTEER}/consent.json": (consent(accepted_at="2026-10-20T09:00:00Z"), {}),
            f"erasures/{VOLUNTEER}.json": ({"volunteer": VOLUNTEER, "erased_at": self.ERASED}, {}),
            f"recordings/{VOLUNTEER}/{RECORDING}/recording.json": (recording_json(created_at="2026-10-21T10:00:00Z"), {}),
        })
        self.assertEqual(len(self.download(back)[0]), 1)

    def test_taking_back_the_consent_to_publish_models_is_said_for_two_months(self):
        now = datetime.datetime(2026, 12, 12, tzinfo=UTC)
        agreed = {"own_voice": True, "training": True, "terms": True}
        taken = consent(accepted={**agreed, "models": False}, models_withdrawn_at="2026-12-05T08:00:00Z")
        site = accepted_site({f"volunteers/{VOLUNTEER}/consent.json": (taken, {})})
        result, printed = self.download(site, now=now)
        self.assertEqual(result, [], "a consent from before step 1 trains nothing any more")
        self.assertIn(f"!!! volunteer {VOLUNTEER} took back their consent to the publication of models on 2026-12-05", printed)
        self.assertIn("stop offering it by 2027-01-05", printed)
        self.assertNotIn("took back", self.download(site, now=now + datetime.timedelta(days=70))[1])
        # given again under those terms: that was no yes to one exact model, so it takes nothing back
        again = consent(accepted={**agreed, "models": True}, models_withdrawn_at="2026-12-05T08:00:00Z")
        self.assertIn("took back", self.download(accepted_site({f"volunteers/{VOLUNTEER}/consent.json": (again, {})}), now=now)[1])

class ThirdRoundTest(LocalFolders):
    """What the third review of December 2026 added."""

    def trained(self, name, runs, recordings):
        folder = os.path.join(self.models, name)
        os.makedirs(folder)
        with open(os.path.join(folder, "training.json"), "w", encoding="utf8") as f:
            json.dump({"corpora": ["Volunteers"], "public": True, "runs": runs, "volunteer_recordings": recordings}, f)
        return folder

    def test_a_model_counts_from_the_download_it_used_not_from_when_it_started(self):
        # 09:00 the recordings are fetched, 10:00 A deletes the account, 11:00 the training starts on that download
        erased = bucket_with({f"erasures/{VOLUNTEER}.json": ({"volunteer": VOLUNTEER, "erased_at": "2026-12-12T10:00:00Z"}, {})})
        held = self.trained("ToucanTTS_Quenya", [{"started_at": "2026-12-12T11:00:00+0000", "downloaded_at": "2026-12-12T09:00:00+00:00",
                                                  "corpora": ["Volunteers"]}], [f"v{VOLUNTEER[:8]}_r1"])
        clean = self.trained("Later", [{"started_at": "2026-12-12T11:00:00+0000", "downloaded_at": "2026-12-12T10:30:00+00:00",
                                        "corpora": ["Volunteers"]}], [f"v{VOLUNTEER[:8]}_r9"])
        self.download(erased)
        self.assertFalse(os.path.exists(held), "its recordings were fetched before the deletion")
        self.assertTrue(os.path.exists(clean), "fetched after it: these are recordings made since")

    def test_every_withdrawal_has_its_own_month(self):
        proof = {"consent_version": "2026-12-12"}
        records = [{"volunteer": VOLUNTEER, "erased_at": "2026-12-20T00:00:00Z", "reason": "withdrawn", "consent": proof,
                    "earlier": [{"erased_at": "2026-12-01T00:00:00Z", "reason": "withdrawn", "consent": proof}]}]
        lines = volunteers.withdrawal_notices(records, datetime.datetime(2026, 12, 21, tzinfo=UTC))
        self.assertEqual(len(lines), 2)
        self.assertIn("on 2026-12-01", lines[0])
        self.assertIn("by 2027-01-01", lines[0])
        self.assertIn("by 2027-01-20", lines[1])
        self.assertEqual(volunteers.withdrawals(records), {VOLUNTEER: datetime.datetime(2026, 12, 20, tzinfo=UTC)})

    def test_an_earlier_deletion_by_the_site_that_became_a_withdrawal_is_seen(self):
        # as the site writes it when someone it had deleted comes back and then deletes their account themselves
        records = [{"volunteer": VOLUNTEER, "erased_at": "2026-12-10T09:00:00.000Z", "reason": "withdrawn",
                    "earlier": [{"erased_at": "2026-06-01T00:00:00.000Z", "reason": "withdrawn",
                                 "withdrawn_at": "2026-12-10T09:00:00.000Z", "consent": {"consent_version": "x"}}]}]
        self.assertEqual(volunteers.withdrawals(records), {VOLUNTEER: datetime.datetime(2026, 12, 10, 9, tzinfo=UTC)})
        self.assertIn("by 2027-01-10", volunteers.withdrawal_notices(records, datetime.datetime(2026, 12, 12, tzinfo=UTC))[0])

    def test_a_models_consent_taken_back_before_a_deletion_is_still_said(self):
        now = datetime.datetime(2026, 12, 12, tzinfo=UTC)
        proof = {"consent_version": "2026-12-12", "accepted": {"models": False}, "models_withdrawn_at": "2026-12-05T08:00:00.000Z"}
        ended = [{"volunteer": VOLUNTEER, "erased_at": "2026-12-08T00:00:00.000Z", "reason": "ended", "consent": proof}]
        self.assertEqual(volunteers.withdrawal_notices(ended, now), [], "the deletion itself was no withdrawal")
        lines = volunteers.models_notices({}, now, records=ended)
        self.assertEqual(len(lines), 1)
        self.assertIn("took back their consent to the publication of models on 2026-12-05", lines[0])
        self.assertIn("by 2027-01-05", lines[0])
        site = bucket_with({f"erasures/{VOLUNTEER}.json": (ended[0], {})})
        self.assertIn("took back their consent to the publication of models", self.download(site, now=now)[1])

    def test_the_start_of_a_run_is_read_in_utc_when_the_run_says_it(self):
        run = os.path.join(self.tmp.name, "runs", "20261207-100000")
        os.makedirs(run)
        local = volunteers.run_started(run)
        self.assertEqual(local.replace(tzinfo=None), datetime.datetime(2026, 12, 7, 10, 0, 0), "the name, as local time")
        with open(os.path.join(run, "run.json"), "w", encoding="utf8") as f:
            json.dump({"started_at": "2026-12-07T10:00:00+00:00"}, f)
        self.assertEqual(volunteers.run_started(run), datetime.datetime(2026, 12, 7, 10, tzinfo=UTC))
        self.assertIsNone(volunteers.run_started(os.path.join(self.tmp.name, "runs", "notadate")))

    def test_a_run_is_as_old_as_the_earliest_thing_known_about_it(self):
        # the folder name was written in another time zone and looks hours later than the run really was
        runs = os.path.join(self.tmp.name, "runs")
        run = os.path.join(runs, "20261207-180000")
        os.makedirs(os.path.join(run, "release"))
        open(os.path.join(run, "release", "quenya_tts.pt"), "w").close()
        with open(os.path.join(run, "training.json"), "w", encoding="utf8") as f:
            json.dump({"corpora": ["Volunteers"], "public": True, "volunteer_recordings": [f"v{VOLUNTEER[:8]}_r1"],
                       "runs": [{"started_at": "2026-12-07T10:20:00+0000", "downloaded_at": "2026-12-07T10:05:00+00:00"}]}, f)
        withdrew = bucket_with({f"erasures/{VOLUNTEER}.json": ({"volunteer": VOLUNTEER, "erased_at": "2026-12-07T12:00:00Z",
                                                              "reason": "withdrawn", "consent": {"consent_version": "x"}}, {})})
        with mock.patch.dict(os.environ, {"TZ": "UTC"}):
            self.download(withdrew, runs=runs, now=datetime.datetime(2026, 12, 8, tzinfo=UTC))
        self.assertFalse(os.path.exists(os.path.join(run, "release", "quenya_tts.pt")),
                         "its own note says the recordings were fetched at 10:05, before the withdrawal")

class FourthRoundTest(LocalFolders):
    """What the fourth review of December 2026 added."""

    NOW = datetime.datetime(2026, 12, 12, tzinfo=UTC)
    AGREED = {"own_voice": True, "training": True, "terms": True}
    OTHER = "b" * 16

    def run_folder(self, runs, name, started, publishable=True):
        """A run that quenya_tts.gcore brought back: a release with its model file and a sample, and what it heard."""
        folder = os.path.join(runs, name)
        os.makedirs(os.path.join(folder, "release"))
        for file_name in ("quenya_tts.pt", "sample.wav"):
            open(os.path.join(folder, "release", file_name), "w").close()
        with open(os.path.join(folder, "release", "voice.json"), "w", encoding="utf8") as f:
            json.dump({"weights_may_be_published": publishable}, f)
        with open(os.path.join(folder, "run.json"), "w", encoding="utf8") as f:
            json.dump({"started_at": started}, f)
        with open(os.path.join(folder, "training.json"), "w", encoding="utf8") as f:
            json.dump({"corpora": ["Volunteers"], "public": True, "runs": [],
                       "volunteer_recordings": [f"v{VOLUNTEER[:8]}_r1"]}, f)
        return os.path.join(folder, "release", "quenya_tts.pt")

    def taken_back_site(self):
        taken = consent(accepted={**self.AGREED, "models": False}, models_withdrawn_at="2026-08-01T08:00:00Z")
        return accepted_site({f"volunteers/{VOLUNTEER}/consent.json": (taken, {})})

    def test_a_model_file_prepared_before_a_models_consent_was_taken_back_is_not_left_to_a_reminder(self):
        # the consent was taken back in August; it is December, long after the two months of reminders
        runs = os.path.join(self.tmp.name, "runs")
        before = self.run_folder(runs, "20260701-120000", "2026-07-01T12:00:00+00:00")
        audio_only = self.run_folder(runs, "20260702-120000", "2026-07-02T12:00:00+00:00", publishable=False)
        after = self.run_folder(runs, "20260901-120000", "2026-09-01T12:00:00+00:00")
        _, printed = self.download(self.taken_back_site(), runs=runs, now=self.NOW)
        self.assertNotIn("took back their consent to the publication of models on", printed, "the reminder has run out")
        self.assertFalse(os.path.exists(before), "it may not be published any more, so it is not kept ready to publish")
        self.assertIn(f"!!! deleted {before}: the model learned from a volunteer who has since taken back", printed)
        self.assertTrue(os.path.exists(os.path.join(os.path.dirname(before), "sample.wav")), "audio made with it stays")
        self.assertTrue(os.path.exists(os.path.join(os.path.dirname(before), "voice.json")))
        self.assertTrue(os.path.exists(audio_only), "never one to publish: it stays, for making audio")
        self.assertTrue(os.path.exists(after), "trained after they took it back")

    def test_the_same_when_the_account_was_deleted_afterwards_by_the_site(self):
        runs = os.path.join(self.tmp.name, "runs")
        before = self.run_folder(runs, "20260701-120000", "2026-07-01T12:00:00+00:00")
        proof = {"consent_version": "2026-06-01", "accepted": {**self.AGREED, "models": False},
                 "models_withdrawn_at": "2026-08-01T08:00:00Z"}
        site = bucket_with({f"erasures/{VOLUNTEER}.json": ({"volunteer": VOLUNTEER, "erased_at": "2026-08-20T00:00:00Z",
                                                            "reason": "ended", "consent": proof}, {})})
        _, printed = self.download(site, runs=runs, now=self.NOW)
        self.assertFalse(os.path.exists(before), "the deletion was no withdrawal, but the consent to publish was gone")
        self.assertIn("taken back their consent to the publication of models", printed)

    def test_a_model_file_stays_only_when_the_consent_was_never_taken_back(self):
        runs = os.path.join(self.tmp.name, "runs")
        kept = self.run_folder(runs, "20260701-120000", "2026-07-01T12:00:00+00:00")
        self.download(accepted_site(), runs=runs, now=self.NOW)
        self.assertTrue(os.path.exists(kept))
        # given again under the old terms: no yes of those terms makes a model publishable any more
        again = consent(accepted={**self.AGREED, "models": True}, models_withdrawn_at="2026-08-01T08:00:00Z")
        self.download(accepted_site({f"volunteers/{VOLUNTEER}/consent.json": (again, {})}), runs=runs, now=self.NOW)
        self.assertFalse(os.path.exists(kept))

    def test_a_release_that_does_not_say_it_was_for_audio_only_counts_as_one_to_publish(self):
        # quenya_tts.publish does not write weights_may_be_published any more
        runs = os.path.join(self.tmp.name, "runs")
        before = self.run_folder(runs, "20260701-120000", "2026-07-01T12:00:00+00:00")
        with open(os.path.join(os.path.dirname(before), "voice.json"), "w", encoding="utf8") as f:
            json.dump({"volunteers": 5}, f)
        self.download(self.taken_back_site(), runs=runs, now=self.NOW)
        self.assertFalse(os.path.exists(before))

    def check(self, bucket, output, runs=None):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            volunteers.clean_up(bucket, output, runs, self.NOW, download=False)
        return printed.getvalue()

    def test_check_fetches_no_recording_and_says_and_deletes_what_a_download_would(self):
        withdrawn = {"volunteer": self.OTHER, "erased_at": "2026-12-01T00:00:00Z", "reason": "withdrawn",
                     "consent": {"consent_version": "2026-10-18"}}
        site = accepted_site({f"erasures/{self.OTHER}.json": (withdrawn, {})})
        read = []
        get = site.client.get_object
        site.client.get_object = lambda Bucket, Key: (read.append(Key), get(Bucket=Bucket, Key=Key))[1]
        # what is local: a download with its mark, a prepared corpus of other people, and a model that heard them
        os.makedirs(os.path.join(self.out, self.OTHER, "r1"))
        os.makedirs(os.path.join(self.out, VOLUNTEER, RECORDING))
        gate = os.path.join(self.out, volunteers.GATE_FILE)
        open(gate, "w").close()
        self.make_prepared()
        open(os.path.join(self.corpus, f"v{VOLUNTEER[:8]}_{RECORDING}_s01_001.wav"), "w").close()
        with open(os.path.join(self.model, "training.json"), "w", encoding="utf8") as f:
            json.dump({"corpora": ["Volunteers"], "public": True, "runs": [{"started_at": "2026-11-01T10:00:00+0000"}],
                       "volunteer_recordings": [f"v{self.OTHER[:8]}_r1"]}, f)
        runs = os.path.join(self.tmp.name, "runs")
        os.makedirs(runs)
        printed = self.check(site, self.out, runs)
        self.assertEqual([key for key in read if key.endswith(".wav")], [], "no recording leaves the storage")
        self.assertIn(f"!!! volunteer {self.OTHER} withdrew their consent on 2026-12-01", printed)
        self.assertIn("stop offering it by 2027-01-01", printed)
        self.assertFalse(os.path.exists(os.path.join(self.out, self.OTHER)), "their local copies are deleted")
        self.assertFalse(os.path.exists(self.model), "and the model that learned from them")
        self.assertTrue(os.path.isdir(os.path.join(self.out, VOLUNTEER, RECORDING)), "what may be used is not touched")
        self.assertTrue(os.path.exists(gate), "the mark of the earlier download stays: nothing was downloaded")
        self.assertTrue(os.path.isdir(self.corpus), "a corpus without them stays")
        self.assertFalse(os.path.exists(os.path.join(self.out, "volunteers.tsv")))
        # a corpus that holds a clip of theirs goes, with Toucan's cache of it
        open(os.path.join(self.corpus, f"v{self.OTHER[:8]}_r1_s01_001.wav"), "w").close()
        self.check(site, self.out)
        self.assertFalse(os.path.exists(self.corpus))
        self.assertFalse(os.path.exists(self.cache))
        # and it works on a computer without a download folder
        self.assertIn("withdrew their consent", self.check(site, None))
        self.assertIn("withdrew their consent", self.check(site, os.path.join(self.tmp.name, "no-such-folder")))
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "no-such-folder")))

    def test_check_deletes_a_model_file_that_may_no_longer_be_published(self):
        runs = os.path.join(self.tmp.name, "runs")
        before = self.run_folder(runs, "20260701-120000", "2026-07-01T12:00:00+00:00")
        printed = self.check(self.taken_back_site(), None, runs)
        self.assertFalse(os.path.exists(before))
        self.assertIn("!!! deleted", printed)

    def test_the_check_command(self):
        site = self.taken_back_site()
        printed = io.StringIO()
        with mock.patch.object(volunteers.Bucket, "from_environment", return_value=site), \
                mock.patch("sys.argv", ["volunteers", "check"]), contextlib.redirect_stdout(printed):
            volunteers.main()
        self.assertIn("Checked: no recording was fetched", printed.getvalue())
        self.assertFalse(os.path.exists(self.out))

    def test_a_recording_accepted_while_the_download_runs_waits_for_the_next_one(self):
        # the list of accepted recordings is read twice; one that appears in between has no consent read for it
        site = accepted_site()
        keys = site.keys
        calls = []

        def growing(prefix):
            found = list(keys(prefix))
            if prefix == "accepted/":
                calls.append(prefix)
                if len(calls) > 1:
                    found.append((f"accepted/{self.OTHER}/r9", 0))
            return found
        site.keys = growing
        result, _ = self.download(site, now=self.NOW)
        self.assertEqual([speaker for _, speaker, *_ in result], [f"v{VOLUNTEER[:8]}_{RECORDING}"])


class FifthRoundTest(LocalFolders):
    """What the fifth review of December 2026 added."""

    NOW = datetime.datetime(2026, 12, 12, tzinfo=UTC)
    AGREED = {"own_voice": True, "training": True, "terms": True}
    OTHER = "b" * 16

    def release(self, name, fetched="2026-07-01T12:00:00+00:00", publishable=True, heard=None, model=True):
        """A release kept outside any runs folder: <tmp>/<name>/release, with what it heard one folder up if given."""
        folder = os.path.join(self.tmp.name, name, "release")
        os.makedirs(folder)
        if model:
            open(os.path.join(folder, "quenya_tts.pt"), "w").close()
        voice = {"weights_may_be_published": publishable}
        if fetched:
            voice["recordings_fetched_at"] = fetched
        with open(os.path.join(folder, "voice.json"), "w", encoding="utf8") as f:
            json.dump(voice, f)
        if heard is not None:
            with open(os.path.join(self.tmp.name, name, "training.json"), "w", encoding="utf8") as f:
                json.dump({"corpora": ["Volunteers"], "public": True, "runs": [], "volunteer_recordings": heard}, f)
        return folder

    def check(self, bucket, releases=(), output=None, now=None):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            volunteers.clean_up(bucket, output, None, now or self.NOW, download=False, releases=releases)
        return printed.getvalue()

    def withdrawn_site(self, at="2026-08-01T00:00:00Z"):
        record = {"volunteer": VOLUNTEER, "erased_at": at, "reason": "withdrawn", "consent": {"consent_version": "2026-06-01"}}
        return bucket_with({f"erasures/{VOLUNTEER}.json": (record, {})})

    def test_a_release_kept_elsewhere_is_judged_like_one_in_the_runs_folder_whatever_its_age(self):
        # the withdrawal was in August and it is December: the two months of reminders are long over
        unknown = self.release("unknown")                                  # says nothing about what it heard
        heard = self.release("heard", heard=[f"v{VOLUNTEER[:8]}_r1"])
        others = self.release("others", heard=["vffffffff_r2"])
        later = self.release("later", fetched="2026-09-01T12:00:00+00:00")
        printed = self.check(self.withdrawn_site(), [unknown, heard, others, later])
        self.assertNotIn("withdrew their consent on", printed, "the reminder has run out")
        for folder, gone in ((unknown, True), (heard, True), (others, False), (later, False)):
            with self.subTest(folder=folder):
                self.assertEqual(not os.path.exists(os.path.join(folder, "quenya_tts.pt")), gone)
                self.assertTrue(os.path.exists(os.path.join(folder, "voice.json")))
        self.assertIn(f"!!! deleted {os.path.join(unknown, 'quenya_tts.pt')}: nothing with this release says whom the model learned "
                      "from (no training.json), and a volunteer who may be in it has since withdrawn their consent.", printed)
        self.assertIn(f"!!! deleted {os.path.join(heard, 'quenya_tts.pt')}: the model learned from a volunteer who has since withdrawn", printed)
        self.assertIn(f"checked {os.path.join(others, 'quenya_tts.pt')}: nobody it learned from has withdrawn", printed)
        self.assertIn("since its recordings were fetched on 2026-09-01", printed)

    def test_a_release_kept_elsewhere_after_a_models_consent_was_taken_back(self):
        taken = consent(accepted={**self.AGREED, "models": False}, models_withdrawn_at="2026-08-01T08:00:00Z")
        site = accepted_site({f"volunteers/{VOLUNTEER}/consent.json": (taken, {})})
        ready = self.release("ready")
        audio_only = self.release("audio", publishable=False)
        printed = self.check(site, [ready, audio_only])
        self.assertFalse(os.path.exists(os.path.join(ready, "quenya_tts.pt")))
        self.assertTrue(os.path.exists(os.path.join(audio_only, "quenya_tts.pt")), "never one to publish")
        self.assertIn("taken back their consent to the publication of models", printed)

    def test_a_release_kept_elsewhere_whose_volunteer_was_deleted_by_the_site_is_said(self):
        record = {"volunteer": VOLUNTEER, "erased_at": "2026-08-01T00:00:00Z", "reason": "inactive",
                  "consent": {"consent_version": "2026-06-01"}}
        site = bucket_with({f"erasures/{VOLUNTEER}.json": (record, {})})
        heard = self.release("heard", heard=[f"v{VOLUNTEER[:8]}_r1"])
        unknown = self.release("unknown")
        others = self.release("others", heard=["vffffffff_r2"])
        printed = self.check(site, [heard, unknown, others])
        for folder, said in ((heard, "the model learned from a volunteer whose account was deleted since"),
                             (unknown, "the model may have learned from a volunteer (no training.json says from whom)")):
            path = os.path.join(folder, "quenya_tts.pt")
            self.assertTrue(os.path.exists(path), "if it is published it may stay, and nothing here knows")
            self.assertIn(f"!!! {path}: {said}", printed)
            self.assertNotIn(f"checked {path}", printed)
        self.assertIn(f"checked {os.path.join(others, 'quenya_tts.pt')}: nobody it learned from", printed)

    def test_a_release_that_cannot_be_judged_is_said_so(self):
        undated = self.release("undated", fetched=None)
        empty = self.release("empty", model=False)
        printed = self.check(self.withdrawn_site(), [undated, empty, os.path.join(self.tmp.name, "nowhere")])
        self.assertIn(f"!!! not checked {undated}: its voice.json does not say when its recordings were fetched", printed)
        self.assertIn(f"nothing to check in {empty}: it holds no quenya_tts.pt (any more)", printed)
        self.assertNotIn(f"!!! not checked {empty}", printed, "a release whose model file is gone is nothing left to do")
        self.assertIn(f"!!! not checked {os.path.join(self.tmp.name, 'nowhere')}: there is no release in it", printed)
        self.assertTrue(os.path.exists(os.path.join(undated, "quenya_tts.pt")), "nothing is deleted on a guess")

    def test_the_check_command_takes_releases(self):
        ready = self.release("ready")
        printed = io.StringIO()
        with mock.patch.object(volunteers.Bucket, "from_environment", return_value=self.withdrawn_site()), \
                mock.patch("sys.argv", ["volunteers", "check", "--release", ready, "--release", ready]), \
                contextlib.redirect_stdout(printed):
            volunteers.main()
        self.assertFalse(os.path.exists(os.path.join(ready, "quenya_tts.pt")))
        self.assertIn("!!! deleted", printed.getvalue())
        self.assertIn("nothing to check in", printed.getvalue(), "asked twice: the second time the file is gone")
        self.assertEqual(printed.getvalue().count("!!!"), 2, "one line for the deletion, and the closing sentence")

    def test_a_run_folder_that_cannot_be_dated_is_something_left_to_do(self):
        runs = os.path.join(self.tmp.name, "runs")
        os.makedirs(os.path.join(runs, "my-run", "release"))
        open(os.path.join(runs, "my-run", "release", "quenya_tts.pt"), "w").close()
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            volunteers.clean_up(self.withdrawn_site(), None, runs, self.NOW, download=False)
        self.assertIn(f"!!! not checked {os.path.join(runs, 'my-run')}", printed.getvalue())

    def test_someone_who_deletes_their_account_while_a_download_runs_is_left_out(self):
        site = accepted_site()
        record = {"volunteer": VOLUNTEER, "erased_at": "2026-12-11T23:59:00Z", "reason": "withdrawn",
                  "consent": {"consent_version": "2026-10-18"}}
        keys = site.keys
        read = []
        get = site.client.get_object
        site.client.get_object = lambda Bucket, Key: (read.append(Key), get(Bucket=Bucket, Key=Key))[1]
        listed = []

        def then_erased(prefix):
            found = list(keys(prefix))
            if prefix == "accepted/":
                listed.append(prefix)
                if len(listed) == 2:
                    # the site wrote the record after this download had read the consents; the storage still
                    # holds the consent and the recordings (the deletion is under way, or stopped half-way)
                    site.client.objects.update(bucket_with({f"erasures/{VOLUNTEER}.json": (record, {})}).client.objects)
            return found
        site.keys = then_erased
        result, printed = self.download(site, now=self.NOW)
        self.assertEqual(result, [])
        self.assertIn(f"left out volunteer {VOLUNTEER}: their account was deleted", printed)
        self.assertEqual([key for key in read if key.endswith(".wav")], [], "none of their recordings was fetched")
        self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)))

    def test_a_release_that_does_not_say_whom_it_heard_is_deleted_on_any_withdrawal_since_and_says_so(self):
        fetched = "2026-12-01T12:00:00+00:00"
        # Nothing tries to work out who cannot have been in that download: the site's records do not say it
        # reliably. Someone who deleted their account, came back before the recordings were fetched and was in
        # them still has the record of the old deletion; someone who accepted new terms after the fetch has a
        # consent dated after it.
        came_back = consent(accepted={**self.AGREED, "models": False}, accepted_at="2026-11-25T09:00:00Z",
                            models_withdrawn_at="2026-12-08T08:00:00Z")
        old_record = {"volunteer": VOLUNTEER, "erased_at": "2026-11-21T00:00:00Z", "reason": "withdrawn",
                      "consent": {"consent_version": "2026-10-18"}}
        renewed = consent(accepted={**self.AGREED, "models": False}, accepted_at="2026-12-03T09:00:00Z",
                          models_withdrawn_at="2026-12-08T08:00:00Z",
                          earlier=[{"consent_version": "2026-10-18", "accepted_at": "2026-11-03T09:00:00Z"}])
        for name, site in (
                ("came-back", accepted_site({f"volunteers/{VOLUNTEER}/consent.json": (came_back, {}),
                                             f"erasures/{VOLUNTEER}.json": (old_record, {})})),
                ("renewed", accepted_site({f"volunteers/{VOLUNTEER}/consent.json": (renewed, {})}))):
            with self.subTest(case=name):
                release = self.release(name, fetched=fetched)
                printed = self.check(site, [release])
                self.assertFalse(os.path.exists(os.path.join(release, "quenya_tts.pt")), printed)
                self.assertIn("nothing with this release says whom the model learned from (no training.json), and a "
                              "volunteer who may be in it has since taken back their consent to the publication of models", printed)
                self.assertNotIn("the model learned from a volunteer", printed)
                self.assertNotIn("checked ", printed)
        # with what the model heard one folder up, the check is exact: someone it never heard changes nothing
        release = self.release("exact", fetched=fetched, heard=["vffffffff_r2"])
        printed = self.check(accepted_site({f"volunteers/{VOLUNTEER}/consent.json": (renewed, {})}), [release])
        self.assertTrue(os.path.exists(os.path.join(release, "quenya_tts.pt")))
        self.assertIn("checked ", printed)

    def test_an_account_deleted_while_a_download_runs_gets_what_every_deleted_account_gets(self):
        site = accepted_site()
        record = {"volunteer": VOLUNTEER, "erased_at": "2026-12-11T23:59:00Z", "reason": "withdrawn",
                  "consent": {"consent_version": "2026-10-18"}}
        # a local model and a released model file that learned from them, from before
        model = os.path.join(self.models, "ToucanTTS_Quenya")
        os.makedirs(model)
        with open(os.path.join(model, "training.json"), "w", encoding="utf8") as f:
            json.dump({"corpora": ["Volunteers"], "public": True, "runs": [{"started_at": "2026-11-01T10:00:00+0000"}],
                       "volunteer_recordings": [f"v{VOLUNTEER[:8]}_{RECORDING}"]}, f)
        runs = os.path.join(self.tmp.name, "runs")
        run = os.path.join(runs, "20261101-120000")
        os.makedirs(os.path.join(run, "release"))
        open(os.path.join(run, "release", "quenya_tts.pt"), "w").close()
        with open(os.path.join(run, "training.json"), "w", encoding="utf8") as f:
            json.dump({"corpora": ["Volunteers"], "public": True, "runs": [],
                       "volunteer_recordings": [f"v{VOLUNTEER[:8]}_{RECORDING}"]}, f)
        keys = site.keys
        listed = []

        def then_erased(prefix):
            found = list(keys(prefix))
            if prefix == "accepted/":
                listed.append(prefix)
                if len(listed) == 2:
                    site.client.objects.update(bucket_with({f"erasures/{VOLUNTEER}.json": (record, {})}).client.objects)
            return found
        site.keys = then_erased
        result, printed = self.download(site, runs=runs, now=self.NOW)
        self.assertEqual(result, [])
        self.assertIn(f"!!! volunteer {VOLUNTEER} withdrew their consent on 2026-12-11", printed)
        self.assertFalse(os.path.exists(model), "the local model that learned from them goes in this very run")
        self.assertFalse(os.path.exists(os.path.join(run, "release", "quenya_tts.pt")))

    def test_an_account_deleted_after_its_first_recording_was_fetched_is_taken_out_again(self):
        site = accepted_site()
        record = {"volunteer": VOLUNTEER, "erased_at": "2026-12-11T23:59:00Z", "reason": "withdrawn",
                  "consent": {"consent_version": "2026-10-18"}}
        read = site.read

        def then_erased(key):
            data = read(key)
            if key.endswith("s01_002.wav"):
                # the last of their takes has just left the storage when the site writes the record
                site.client.objects.update(bucket_with({f"erasures/{VOLUNTEER}.json": (record, {})}).client.objects)
            return data
        site.read = then_erased
        result, printed = self.download(site, for_training=False, now=self.NOW)
        self.assertEqual(result, [], "nothing of theirs is in what this download gives to the training")
        self.assertIn(f"left out volunteer {VOLUNTEER}: their account was deleted", printed)
        self.assertIn(f"!!! volunteer {VOLUNTEER} withdrew their consent on 2026-12-11", printed)
        self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)), "and the copies just made are deleted")
        self.assertEqual(self.tsv_rows()[1:], [])

    def test_a_consent_that_does_not_cover_training_any_more_while_their_recordings_are_fetched_takes_them_out(self):
        site = accepted_site()
        other = consent(accepted=self.AGREED)
        read = site.read

        def then_changed(key):
            data = read(key)
            if key.endswith("s01_001.wav"):
                site.client.objects.update(bucket_with({f"volunteers/{VOLUNTEER}/consent.json": (other, {})}).client.objects)
            return data
        site.read = then_changed
        result, printed = self.download(site, now=self.NOW)
        self.assertEqual(result, [])
        self.assertIn(f"left out volunteer {VOLUNTEER}: they did not tick the consent to training and testing", printed)
        self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)))

    def test_a_record_without_a_readable_time_that_appears_while_a_download_runs_does_not_stop_it_half_way(self):
        # a damaged record, or one that is not the site's: the account still counts as gone
        for when in ("before their recordings", "after their recordings"):
            with self.subTest(when=when):
                site = accepted_site()
                bad = {"volunteer": VOLUNTEER, "erased_at": "not a time", "reason": "withdrawn"}
                keys, read = site.keys, site.read
                listed = []

                def keys_then_record(prefix):
                    found = list(keys(prefix))
                    if prefix == "accepted/":
                        listed.append(prefix)
                        if len(listed) == 2 and when == "before their recordings":
                            site.client.objects.update(bucket_with({f"erasures/{VOLUNTEER}.json": (bad, {})}).client.objects)
                    return found

                def read_then_record(key):
                    data = read(key)
                    if key.endswith("s01_002.wav") and when == "after their recordings":
                        site.client.objects.update(bucket_with({f"erasures/{VOLUNTEER}.json": (bad, {})}).client.objects)
                    return data
                site.keys, site.read = keys_then_record, read_then_record
                result, printed = self.download(site, now=self.NOW)
                self.assertEqual(result, [])
                self.assertIn(f"left out volunteer {VOLUNTEER}: the site's record of their deleted account has no time", printed)
                self.assertIn(f"!!! volunteer {VOLUNTEER}: the site's record of their deleted account has no time", printed)
                self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)))
                self.assertEqual(self.tsv_rows()[1:], [], "the list of what was downloaded is written, and is empty")

    def corpus_with(self, speaker, fetched=None):
        self.make_prepared()
        open(os.path.join(self.corpus, f"{speaker}_s01_001.wav"), "w").close()
        if fetched:
            with open(os.path.join(self.corpus, volunteers.GATE_FILE), "w", encoding="utf8") as f:
                json.dump({"at": fetched, "recordings": [speaker]}, f)

    def test_check_keeps_a_corpus_made_after_the_deletion_and_deletes_one_made_before(self):
        site = self.withdrawn_site(at="2026-08-01T00:00:00Z")
        # they came back: the corpus was prepared from a download after their deletion, so it holds only new clips
        self.corpus_with(f"v{VOLUNTEER[:8]}_r9", fetched="2026-12-11T10:00:00+00:00")
        self.check(site)
        self.assertTrue(os.path.isdir(self.corpus))
        self.assertTrue(os.path.isdir(self.cache))
        # one from before it, or one that does not say when it was made, goes with Toucan's cache of it
        for fetched in ("2026-07-01T10:00:00+00:00", None):
            with self.subTest(fetched=fetched):
                import shutil
                shutil.rmtree(self.corpus, ignore_errors=True)
                self.corpus_with(f"v{VOLUNTEER[:8]}_r1", fetched=fetched)
                self.check(site)
                self.assertFalse(os.path.exists(self.corpus))
                self.assertFalse(os.path.exists(self.cache))
        # Toucan's cache without its corpus cannot be judged: it goes
        os.makedirs(self.cache)
        self.check(site)
        self.assertFalse(os.path.exists(self.cache))
        # and without any deleted account nothing is touched
        self.corpus_with("vffffffff_r2")
        self.check(accepted_site())
        self.assertTrue(os.path.isdir(self.corpus))


class DamagedRecordsTest(LocalFolders):
    """
    A record or a consent that opens with the site's key but does not say what the site writes. Nothing stops for
    it before the deletions are done, and what it leaves open is read in the most careful way: the account is
    gone, and everything local counts as from before it.
    """

    NOW = datetime.datetime(2026, 12, 12, tzinfo=UTC)
    PROOF = {"consent_version": "2026-10-18", "accepted_at": "2026-10-18T10:00:00Z"}
    AGREED = {"own_voice": True, "training": True, "terms": True}
    NO_TIME = "the site's record of their deleted account has no time the site can have written"

    def check(self, bucket, output=None, runs=None, releases=()):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            volunteers.clean_up(bucket, output, runs, self.NOW, download=False, releases=releases)
        return printed.getvalue()

    def release_that_heard_them(self, runs, name="20260901-120000", started="2026-09-01T12:00:00+00:00"):
        """A run brought back by quenya_tts.gcore, with a model file to publish that learned from the volunteer."""
        folder = os.path.join(runs, name)
        os.makedirs(os.path.join(folder, "release"))
        open(os.path.join(folder, "release", "quenya_tts.pt"), "w").close()
        with open(os.path.join(folder, "release", "voice.json"), "w", encoding="utf8") as f:
            json.dump({"weights_may_be_published": True}, f)
        with open(os.path.join(folder, "run.json"), "w", encoding="utf8") as f:
            json.dump({"started_at": started}, f)
        with open(os.path.join(folder, "training.json"), "w", encoding="utf8") as f:
            json.dump({"corpora": ["Volunteers"], "public": True, "runs": [],
                       "volunteer_recordings": [f"v{VOLUNTEER[:8]}_{RECORDING}"]}, f)
        return os.path.join(folder, "release", "quenya_tts.pt")

    def appearing(self, site, objects, when):
        """Makes objects appear in the storage while a download runs: right before the volunteer's recordings
        are looked at (the second time the accepted recordings are listed), or while they are fetched (after
        the look that comes right before them)."""
        keys, read, listed = site.keys, site.read, []

        def appear():
            site.client.objects.update(bucket_with(objects).client.objects)

        def keys_then(prefix):
            found = list(keys(prefix))
            if prefix == "accepted/":
                listed.append(prefix)
                if len(listed) == 2 and when == "before their recordings":
                    appear()
            return found

        def read_then(key):
            data = read(key)
            if key.endswith(f"{RECORDING}/recording.json") and when == "while their recordings are fetched":
                appear()
            return data
        site.keys, site.read = keys_then, read_then
        return site

    def test_a_record_without_a_readable_time_at_the_start_of_a_run_deletes_like_any_other(self):
        # the same record that a download works around when it appears half-way must not stop the next run
        for case, time in (("no time", {}), ("not a time", {"erased_at": "not a time"}), ("a number", {"erased_at": 5}),
                           ("empty", {"erased_at": ""}), ("a list", {"erased_at": ["2026-10-19T00:00:00Z"]})):
            with self.subTest(case=case):
                self.download(accepted_site())
                self.assertTrue(os.path.exists(os.path.join(self.out, VOLUNTEER, RECORDING, "s01_001.wav")))
                self.make_prepared()
                record = {"volunteer": VOLUNTEER, "reason": "withdrawn", "consent": self.PROOF, **time}
                result, printed = self.download(accepted_site({f"erasures/{VOLUNTEER}.json": (record, {})}), now=self.NOW)
                self.assertEqual(result, [])
                self.assertIn(f"left out volunteer {VOLUNTEER}: {self.NO_TIME}", printed)
                self.assertEqual(printed.count(f"!!! volunteer {VOLUNTEER}: {self.NO_TIME}"), 1, "said once, with !!!")
                self.assertIn(f"!!! volunteer {VOLUNTEER} withdrew their consent, and the site's record does not say when", printed)
                self.assertIn("stop offering it now", printed)
                self.assertNotIn("9999", printed, "the unknown time is never printed")
                self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)), "their local copies are deleted")
                for folder in (self.corpus, self.cache, self.model):
                    self.assertFalse(os.path.exists(folder), folder)
                self.assertEqual(self.tsv_rows()[1:], [])

    def test_check_deletes_for_a_record_without_a_readable_time_too(self):
        self.download(accepted_site())
        self.make_prepared()
        open(os.path.join(self.corpus, f"v{VOLUNTEER[:8]}_{RECORDING}_s01_001.wav"), "w").close()
        with open(os.path.join(self.corpus, volunteers.GATE_FILE), "w", encoding="utf8") as f:
            json.dump({"at": "2026-12-11T10:00:00+00:00", "recordings": [f"v{VOLUNTEER[:8]}_{RECORDING}"]}, f)
        runs = os.path.join(self.tmp.name, "runs")
        released = self.release_that_heard_them(runs)
        record = {"volunteer": VOLUNTEER, "erased_at": "not a time", "reason": "withdrawn", "consent": self.PROOF}
        printed = self.check(bucket_with({f"erasures/{VOLUNTEER}.json": (record, {})}), output=self.out, runs=runs)
        self.assertIn("does not say when", printed)
        self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)))
        for folder in (self.corpus, self.cache, self.model):
            self.assertFalse(os.path.exists(folder), folder)
        self.assertFalse(os.path.exists(released), "a withdrawal at a time nobody knows counts as one since the run")
        self.assertIn(f"!!! deleted {released}", printed)

    def test_a_withdrawal_or_a_models_consent_taken_back_at_an_unreadable_time_still_counts(self):
        unknown = volunteers.UNKNOWN_TIME
        later = {"volunteer": VOLUNTEER, "erased_at": "2026-08-20T00:00:00Z", "reason": "withdrawn",
                 "withdrawn_at": "soon", "consent": self.PROOF}
        earlier = {"volunteer": VOLUNTEER, "erased_at": "2026-12-01T00:00:00Z", "reason": "ended",
                   "earlier": [{"erased_at": 7, "reason": "withdrawn", "consent": self.PROOF}, "not an entry"]}
        for case, record in (("withdrawn_at", later), ("an earlier deletion", earlier)):
            with self.subTest(case=case):
                self.assertEqual(volunteers.withdrawals([record]), {VOLUNTEER: unknown})
                lines = volunteers.withdrawal_notices([record], self.NOW)
                self.assertEqual(len(lines), 1)
                self.assertIn("does not say when", lines[0])
                # it is said at every run, however long ago: nothing says that the two months are over
                self.assertEqual(len(volunteers.withdrawal_notices([record], self.NOW + datetime.timedelta(days=400))), 1)
        # the same for the consent to the publication of models: in the proof a record keeps, and in a consent
        proof = {**self.PROOF, "accepted": {**self.AGREED, "models": False}, "models_withdrawn_at": "x"}
        ended = {"volunteer": VOLUNTEER, "erased_at": "2026-08-20T00:00:00Z", "reason": "ended", "consent": proof}
        self.assertEqual(volunteers.models_taken({}, [ended]), {VOLUNTEER: unknown})
        self.assertIn("does not say when", volunteers.models_notices({}, self.NOW, records=[ended])[0])
        taken = consent(accepted={**self.AGREED, "models": False}, models_withdrawn_at=12345)
        self.assertEqual(volunteers.models_taken({VOLUNTEER: taken}), {VOLUNTEER: unknown})
        # a proof that is no JSON object, and a list of earlier deletions that is none, stop nothing
        odd = {"volunteer": VOLUNTEER, "erased_at": "2026-08-20T00:00:00Z", "reason": "ended", "consent": "yes", "earlier": 5}
        self.assertEqual(volunteers.models_taken({}, [odd]), {})
        self.assertEqual(volunteers.withdrawals([odd]), {}, "a deletion by the site is no withdrawal")
        self.assertEqual(volunteers.withdrawals([{**odd, "reason": "withdrawn"}]),
                         {VOLUNTEER: datetime.datetime(2026, 8, 20, tzinfo=UTC)}, "a proof that cannot be read is still one")
        # and a model file that learned from them goes, as after any withdrawal
        runs = os.path.join(self.tmp.name, "runs")
        released = self.release_that_heard_them(runs)
        printed = self.check(bucket_with({f"erasures/{VOLUNTEER}.json": (later, {})}), runs=runs)
        self.assertFalse(os.path.exists(released))
        self.assertIn(f"!!! deleted {released}", printed)

    def test_a_time_in_the_future_is_not_counted_from(self):
        record = {"volunteer": VOLUNTEER, "erased_at": "9999-12-31T23:59:59Z", "reason": "withdrawn", "consent": self.PROOF}
        lines = volunteers.withdrawal_notices([record], self.NOW)
        self.assertEqual(len(lines), 1)
        self.assertIn("does not say when", lines[0])
        self.assertNotIn("9999", lines[0])
        self.download(accepted_site())
        result, printed = self.download(accepted_site({f"erasures/{VOLUNTEER}.json": (record, {})}), now=self.NOW)
        self.assertEqual(result, [])
        self.assertIn(f"left out volunteer {VOLUNTEER}: their account was deleted", printed)
        self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)))

    def test_what_is_no_record_of_the_site_is_said_and_not_followed(self):
        self.download(accepted_site())
        for case, body in (("a list", json.dumps([VOLUNTEER]).encode()), ("a text", json.dumps("erased").encode()),
                           ("a number", b"0"), ("nothing", b"null"), ("cut off", b"{"), ("empty", b""),
                           ("no text", b"\xff\xfe")):
            with self.subTest(case=case):
                result, printed = self.download(accepted_site({f"erasures/{VOLUNTEER}.json": (body, {})}), now=self.NOW)
                self.assertEqual(len(result), 1, "it deletes nothing and leaves nobody out")
                self.assertIn(f"!!! 'erasures/{VOLUNTEER}.json' is not a record of a deleted account", printed)
                self.assertTrue(os.path.exists(os.path.join(self.out, VOLUNTEER, RECORDING, "s01_001.wav")))
        # the same when it appears while a download runs: the volunteer's recordings are fetched all the same
        for when in ("before their recordings", "while their recordings are fetched"):
            for body in (json.dumps([1]).encode(), b"{"):
                with self.subTest(when=when, body=body):
                    site = self.appearing(accepted_site(), {f"erasures/{VOLUNTEER}.json": (body, {})}, when)
                    self.assertEqual(len(self.download(site, now=self.NOW)[0]), 1)

    def test_a_consent_that_is_not_what_the_site_writes_is_no_consent(self):
        for body in (b'"yes"', b"{", b""):
            with self.subTest(body=body):
                self.download(accepted_site())
                result, printed = self.download(accepted_site({f"volunteers/{VOLUNTEER}/consent.json": (body, {})}), now=self.NOW)
                self.assertEqual(result, [])
                self.assertIn(f"left out volunteer {VOLUNTEER}: no consent record", printed)
                self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)))
        # what was agreed to must be a JSON object to count
        odd = consent(accepted="everything", models_withdrawn_at="2026-12-01T00:00:00Z")
        result, printed = self.download(accepted_site({f"volunteers/{VOLUNTEER}/consent.json": (odd, {})}), now=self.NOW)
        self.assertEqual(result, [])
        self.assertIn("they did not tick the consent to training and testing", printed)
        # and one that turns into something else while their recordings are fetched takes them out again
        site = self.appearing(accepted_site(), {f"volunteers/{VOLUNTEER}/consent.json": (b"[]", {})},
                              "while their recordings are fetched")
        result, printed = self.download(site, now=self.NOW)
        self.assertEqual(result, [])
        self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)))

    def test_a_local_copy_whose_note_cannot_be_read_goes_with_the_erasure(self):
        for case, note in (("cut off", "{"), ("no date", "{}"), ("not a date", json.dumps({"created_at": "then"})),
                           ("a list", "[]")):
            with self.subTest(case=case):
                self.download(accepted_site())
                with open(os.path.join(self.out, VOLUNTEER, RECORDING, "recording.json"), "w", encoding="utf8") as f:
                    f.write(note)
                erased = bucket_with({f"erasures/{VOLUNTEER}.json": (
                    {"volunteer": VOLUNTEER, "erased_at": "2026-10-19T00:00:00Z"}, {})})
                printed = self.check(erased, output=self.out)
                self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)))
                self.assertIn(f"deleted {VOLUNTEER}/{RECORDING}: the volunteer's account was deleted", printed)

    def test_a_record_or_a_consent_that_does_not_open_stops_the_run_and_deletes_nothing(self):
        # sealed with another key: not the site's. Nothing is deleted on its word, and the run does not go on as
        # if it were not there. It has to be put right by hand.
        self.download(accepted_site())
        self.make_prepared()
        from cryptography.exceptions import InvalidTag
        body = json.dumps({"volunteer": VOLUNTEER, "erased_at": "2026-10-19T00:00:00Z"}).encode()
        for name in (f"erasures/{VOLUNTEER}.json", f"volunteers/{VOLUNTEER}/consent.json"):
            with self.subTest(name=name):
                site = accepted_site()
                site.client.objects[name] = (volunteers.seal(bytes([7] * 32), body, "object", name), {})
                with self.assertRaises(InvalidTag):
                    self.download(site, now=self.NOW)
                with self.assertRaises(InvalidTag):
                    self.check(site, output=self.out)
                self.assertTrue(os.path.exists(os.path.join(self.out, VOLUNTEER, RECORDING, "s01_001.wav")))
                for folder in (self.corpus, self.cache, self.model):
                    self.assertTrue(os.path.exists(folder), folder)

    def test_a_record_without_a_readable_time_that_appears_while_a_download_runs_gets_what_every_deleted_account_gets(self):
        record = {"volunteer": VOLUNTEER, "erased_at": "garbage", "reason": "withdrawn", "consent": self.PROOF}
        for when in ("before their recordings", "while their recordings are fetched"):
            with self.subTest(when=when):
                self.make_prepared()
                runs = os.path.join(self.tmp.name, f"runs {when}")
                released = self.release_that_heard_them(runs)
                site = self.appearing(accepted_site(), {f"erasures/{VOLUNTEER}.json": (record, {})}, when)
                result, printed = self.download(site, runs=runs, now=self.NOW)
                self.assertEqual(result, [])
                self.assertIn(f"left out volunteer {VOLUNTEER}: {self.NO_TIME}", printed)
                self.assertEqual(printed.count(f"!!! volunteer {VOLUNTEER}: {self.NO_TIME}"), 1, "said once, with !!!")
                self.assertIn(f"!!! volunteer {VOLUNTEER} withdrew their consent, and the site's record does not say when", printed)
                self.assertFalse(os.path.exists(self.model), "the local model goes in this very run")
                self.assertFalse(os.path.exists(released), "and so does the model file that learned from them")

    def test_a_reason_that_is_none_of_the_sites_counts_as_a_withdrawal(self):
        at = datetime.datetime(2026, 12, 1, 9, tzinfo=UTC)
        for reason in (None, "", 5, ["withdrawn"], "Withdrawn", "withdrawn"):
            with self.subTest(reason=reason):
                record = {"volunteer": VOLUNTEER, "erased_at": "2026-12-01T09:00:00Z", "reason": reason, "consent": self.PROOF}
                self.assertEqual(volunteers.withdrawals([record]), {VOLUNTEER: at})
                self.assertEqual(len(volunteers.withdrawal_notices([record], self.NOW)), 1)
        for reason in ("ended", "inactive", "unused"):
            with self.subTest(reason=reason):
                record = {"volunteer": VOLUNTEER, "erased_at": "2026-12-01T09:00:00Z", "reason": reason, "consent": self.PROOF}
                self.assertEqual(volunteers.withdrawals([record]), {}, "the site says the deletion was its own")
        # the same in the list of earlier deletions, and without any reason
        record = {"volunteer": VOLUNTEER, "erased_at": "2026-12-05T09:00:00Z", "reason": "ended",
                  "earlier": [{"erased_at": "2026-12-01T09:00:00Z", "reason": None, "consent": self.PROOF}]}
        self.assertEqual(volunteers.withdrawals([record]), {VOLUNTEER: at})
        self.assertEqual(volunteers.withdrawals([{"volunteer": VOLUNTEER, "erased_at": "2026-12-01T09:00:00Z", "consent": self.PROOF}]),
                         {VOLUNTEER: at})

    def test_a_consent_that_does_not_say_its_terms_is_no_consent_and_the_list_stays_whole(self):
        for version in (None, 20261018, "2026-10-18\n", "soon", ["2026-10-18"], ""):
            with self.subTest(version=version):
                self.download(accepted_site())
                self.assertEqual(len(self.tsv_rows()), 2)
                odd = consent(consent_version=version)
                if version is None:
                    del odd["consent_version"]
                result, printed = self.download(accepted_site({f"volunteers/{VOLUNTEER}/consent.json": (odd, {})}), now=self.NOW)
                self.assertEqual(result, [])
                self.assertIn(f"left out volunteer {VOLUNTEER}: their consent does not say which terms it was given to", printed)
                self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)))
                self.assertEqual(self.tsv_rows()[1:], [], "the list was written whole, without them")
        # the list is made whole before the earlier one is touched, whatever a recording or a consent lacks
        self.download(accepted_site())
        before = self.tsv_rows()
        folder = os.path.join(self.out, VOLUNTEER, RECORDING)
        volunteers.write_volunteers(self.out, [(folder, "v01234567_x", {"credit_name": ["Ana"]}, {"status": "accepted"}, ["s01_001"])])
        self.assertEqual(self.tsv_rows()[1], [f"{VOLUNTEER}/{RECORDING}", "v01234567_x", "['Ana']", "", "", "", "1"])
        with self.assertRaises(AttributeError):
            volunteers.write_volunteers(self.out, [(folder, "v01234567_x", None, {}, [])])
        self.assertEqual(self.tsv_rows()[0], before[0], "a list that cannot be made leaves the earlier one as it was")
        self.assertEqual(len(self.tsv_rows()), 2)

    def test_a_record_whose_volunteer_is_no_id_of_the_site_is_said_and_not_followed(self):
        # the id names a folder on this computer: a record with another kind of name must never reach a path
        precious = os.path.join(self.tmp.name, "precious")
        other = "b" * 16
        real = {"volunteer": other, "erased_at": "2026-10-19T00:00:00Z"}
        for case, bad in (("up one folder", "../precious"), ("a whole path", precious), ("a number", 5), ("nothing", None),
                          ("empty", ""), ("capitals", "0123456789ABCDEF"), ("a line end", VOLUNTEER + "\n"),
                          ("too long", VOLUNTEER + "0"), ("a folder in it", VOLUNTEER + "/x")):
            with self.subTest(case=case):
                self.download(accepted_site())
                os.makedirs(os.path.join(precious, "keep-me"), exist_ok=True)
                os.makedirs(os.path.join(self.out, other, "rold123456"), exist_ok=True)
                site = accepted_site({f"erasures/{bad}.json": ({"volunteer": bad, "erased_at": "2026-10-19T00:00:00Z"}, {}),
                                      f"erasures/{other}.json": (real, {})})
                printed = self.check(site, output=self.out)
                self.assertIn("is not a record of a deleted account", printed)
                self.assertTrue(os.path.exists(os.path.join(precious, "keep-me")), "nothing outside the download folder is touched")
                self.assertTrue(os.path.exists(os.path.join(self.out, VOLUNTEER, RECORDING, "s01_001.wav")))
                self.assertFalse(os.path.exists(os.path.join(self.out, other)), "and the record that is one is followed all the same")
                result, printed = self.download(site, now=self.NOW)
                self.assertEqual(len(result), 1)
                self.assertTrue(os.path.exists(os.path.join(precious, "keep-me")))
        # and the deleting itself looks only at folders named like the site's ids
        at = datetime.datetime(2026, 10, 19, tzinfo=UTC)
        for name in ("../precious", precious, "", "."):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(volunteers.remove_erased(self.out, {name: at}), 0)
        self.assertTrue(os.path.exists(os.path.join(precious, "keep-me")))
        self.assertTrue(os.path.exists(os.path.join(self.out, VOLUNTEER, RECORDING, "s01_001.wav")))

    def test_names_from_the_storage_never_leave_the_download_folder(self):
        evil = "../../evil"
        recording = recording_json(review={"s01_001": {"status": "good"}, evil: {"status": "good"}, "s01_002": "good",
                                           "a.b": {"status": "good"}})
        site = accepted_site({
            f"recordings/{VOLUNTEER}/{RECORDING}/recording.json": (recording, {}),
            f"recordings/{VOLUNTEER}/{RECORDING}/{evil}.wav": (b"RIFF-evil", {}),
            f"recordings/{VOLUNTEER}/{RECORDING}/a.b.wav": (b"RIFF-dot", {}),
            "accepted/../rabc123def": (b"", {"seconds": "1.0"}),
            f"accepted/{VOLUNTEER}/..": (b"", {"seconds": "1.0"}),
            f"accepted/{VOLUNTEER}/a/b": (b"", {"seconds": "1.0"}),
            f"accepted/{VOLUNTEER}": (b"", {"seconds": "1.0"}),
            "accepted/0123456789ABCDEF/rabc123def": (b"", {"seconds": "1.0"}),
        })
        result, printed = self.download(site, now=self.NOW)
        self.assertEqual(len(result), 1)
        self.assertEqual(sorted(os.listdir(os.path.join(self.out, VOLUNTEER, RECORDING))), ["recording.json", "s01_001.wav"])
        self.assertEqual(sorted(os.listdir(self.out)), [VOLUNTEER, "rules.json", "volunteers.tsv"])
        self.assertEqual(sorted(os.listdir(self.tmp.name)), ["volunteers"], "nothing was written next to the download folder")
        self.assertIn(f"!!! left out 2 of the lines of {VOLUNTEER}/{RECORDING}: '../../evil' is not a line id", printed)
        for key in ("accepted/../rabc123def", f"accepted/{VOLUNTEER}/..", f"accepted/{VOLUNTEER}/a/b", f"accepted/{VOLUNTEER}",
                    "accepted/0123456789ABCDEF/rabc123def"):
            self.assertEqual(printed.count(f"!!! {key!r} is not a marker of an accepted recording"), 1, key)
        # a recording.json that is no JSON object, or whose review is none, stops nothing
        for case, body in (("cut off", b"{"), ("a list", b"[]")):
            with self.subTest(case=case):
                site = accepted_site({f"recordings/{VOLUNTEER}/{RECORDING}/recording.json": (body, {})})
                result, printed = self.download(site, now=self.NOW)
                self.assertEqual(result, [])
                self.assertIn(f"!!! left out {VOLUNTEER}/{RECORDING}: its recording.json is no JSON object", printed)
        site = accepted_site({f"recordings/{VOLUNTEER}/{RECORDING}/recording.json": (recording_json(review=["s01_001"]), {})})
        result, _ = self.download(site, now=self.NOW)
        self.assertEqual(result[0][4], [], "no line counts as good")

    def test_a_time_the_site_cannot_have_written_is_not_trusted(self):
        left_behind = consent(accepted_at="2026-10-18T10:00:00Z")
        # a deletion dated before the site existed: every consent would look newer than it
        for erased_at in ("1970-01-01T00:00:00.000Z", "0001-01-01T00:00:00+05:00", "2025-12-31T23:59:59Z"):
            with self.subTest(erased_at=erased_at):
                self.assertEqual(volunteers.read_time(erased_at), volunteers.UNKNOWN_TIME)
                self.download(accepted_site())
                record = {"volunteer": VOLUNTEER, "erased_at": erased_at, "reason": "withdrawn", "consent": self.PROOF}
                site = accepted_site({f"erasures/{VOLUNTEER}.json": (record, {}),
                                      f"volunteers/{VOLUNTEER}/consent.json": (left_behind, {})})
                result, printed = self.download(site, now=self.NOW)
                self.assertEqual(result, [])
                self.assertIn(f"left out volunteer {VOLUNTEER}: {self.NO_TIME}", printed)
                self.assertEqual(printed.count(f"!!! volunteer {VOLUNTEER}: {self.NO_TIME}"), 1, "said once, with !!!")
                self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)))
        self.assertEqual(volunteers.read_time("2026-01-01T00:00:00Z"), datetime.datetime(2026, 1, 1, tzinfo=UTC))
        # a consent dated in the future is not someone who came back after a deletion
        record = {"volunteer": VOLUNTEER, "erased_at": "2026-12-01T00:00:00Z", "reason": "withdrawn", "consent": self.PROOF}
        since = recording_json(created_at="2026-12-06T10:00:00Z", review={"s01_001": {"status": "good"}})
        for accepted_at, back in (("2026-12-05T10:00:00Z", True), ("9999-01-01T00:00:00Z", False), ("2026-12-20T00:00:00Z", False),
                                  ("2026-11-30T00:00:00Z", False), ("then", False), (None, False)):
            with self.subTest(accepted_at=accepted_at):
                site = accepted_site({f"erasures/{VOLUNTEER}.json": (record, {}),
                                      f"recordings/{VOLUNTEER}/{RECORDING}/recording.json": (since, {}),
                                      f"volunteers/{VOLUNTEER}/consent.json": (consent(accepted_at=accepted_at), {})})
                result, printed = self.download(site, now=self.NOW)
                self.assertEqual(len(result), 1 if back else 0, printed)
        # and a local copy whose note is dated in the future does not count as made after the erasure
        self.download(accepted_site())
        note = os.path.join(self.out, VOLUNTEER, RECORDING, "recording.json")
        with open(note, "w", encoding="utf8") as f:
            json.dump({"created_at": "9999-01-01T00:00:00Z"}, f)
        erased = bucket_with({f"erasures/{VOLUNTEER}.json": ({"volunteer": VOLUNTEER, "erased_at": "2026-10-19T00:00:00Z"}, {})})
        self.check(erased, output=self.out)
        self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)))

    def test_of_someone_who_came_back_only_what_they_started_since_is_fetched(self):
        # The site deletes what is older before it takes a new consent. Should the storage hold it all the same,
        # it is not fetched: the same rule as for the local copies, which would otherwise be deleted and fetched
        # again at every run.
        record = {"volunteer": VOLUNTEER, "erased_at": "2026-11-01T00:00:00Z", "reason": "inactive", "consent": self.PROOF}
        back = consent(accepted_at="2026-11-15T10:00:00Z")
        new = "rnew123456"
        objects = {
            f"erasures/{VOLUNTEER}.json": (record, {}),
            f"volunteers/{VOLUNTEER}/consent.json": (back, {}),
            f"accepted/{VOLUNTEER}/{new}": (b"", {"seconds": "2.0"}),
            f"recordings/{VOLUNTEER}/{new}/recording.json": (recording_json(id=new, created_at="2026-11-20T10:00:00Z"), {}),
            f"recordings/{VOLUNTEER}/{new}/s01_001.wav": (b"RIFF-new", {}),
        }
        for run in (1, 2):
            with self.subTest(run=run):
                result, printed = self.download(accepted_site(objects), now=self.NOW)
                self.assertEqual([speaker for _, speaker, *_ in result], [f"v01234567_{new}"])
                self.assertIn(f"!!! left out {VOLUNTEER}/{RECORDING}: it is from before the volunteer's account was deleted", printed)
                self.assertEqual(os.listdir(os.path.join(self.out, VOLUNTEER)), [new])
                self.assertEqual([row[0] for row in self.tsv_rows()[1:]], [f"{VOLUNTEER}/{new}"])
        # a recording that does not say when it was started, or says a time the site cannot have written, is older
        for created_at in (None, "then", "2025-01-01T00:00:00Z", "9999-01-01T00:00:00Z", "2026-11-01T00:00:00Z"):
            with self.subTest(created_at=created_at):
                odd = {**objects, f"recordings/{VOLUNTEER}/{new}/recording.json": (recording_json(id=new, created_at=created_at), {})}
                result, _ = self.download(accepted_site(odd), now=self.NOW)
                self.assertEqual(result, [])
        # and without a deletion nothing of this applies
        del objects[f"erasures/{VOLUNTEER}.json"]
        self.assertEqual(len(self.download(accepted_site(objects), now=self.NOW)[0]), 2)

    def test_the_tools_count_from_the_same_moment_as_the_site(self):
        # A later deletion of the same account keeps the first time and notes its own (written_at). The site
        # counts from the later one: a consent or a recording from between the two is not someone coming back.
        utc = lambda *date: datetime.datetime(*date, tzinfo=UTC)
        record = {"volunteer": VOLUNTEER, "erased_at": "2026-11-01T00:00:00Z", "written_at": "2026-11-20T00:00:00Z",
                  "reason": "withdrawn", "consent": self.PROOF}
        self.assertEqual(volunteers.record_time(record), utc(2026, 11, 20))
        self.assertEqual(volunteers.record_time({**record, "written_at": "2026-10-20T00:00:00Z"}), utc(2026, 11, 1))
        self.assertEqual(volunteers.record_time({**record, "written_at": "later"}), volunteers.UNKNOWN_TIME)
        self.assertEqual(volunteers.record_time({"volunteer": VOLUNTEER, "erased_at": "2026-11-01T00:00:00Z"}), utc(2026, 11, 1))
        # the month for a published model still runs from the withdrawal itself
        self.assertEqual(volunteers.withdrawals([record]), {VOLUNTEER: utc(2026, 11, 1)})
        between = recording_json(created_at="2026-11-12T10:00:00Z")
        for accepted_at, expected in (("2026-11-10T10:00:00Z", 0), ("2026-11-25T10:00:00Z", 0)):
            with self.subTest(accepted_at=accepted_at):
                self.download(accepted_site())
                site = accepted_site({f"erasures/{VOLUNTEER}.json": (record, {}),
                                      f"recordings/{VOLUNTEER}/{RECORDING}/recording.json": (between, {}),
                                      f"volunteers/{VOLUNTEER}/consent.json": (consent(accepted_at=accepted_at), {})})
                result, printed = self.download(site, now=self.NOW)
                self.assertEqual(len(result), expected, printed)
                self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)))
        # a local copy started at the very moment of the deletion is not newer than it, as on the site
        at_once = accepted_site({f"recordings/{VOLUNTEER}/{RECORDING}/recording.json": (
            recording_json(created_at="2026-11-20T00:00:00Z"), {})})
        self.download(at_once)
        self.check(bucket_with({f"erasures/{VOLUNTEER}.json": (record, {})}), output=self.out)
        self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)))
        # a local copy started between the two times goes too, also with the check, which fetches nothing
        started_between = accepted_site({f"recordings/{VOLUNTEER}/{RECORDING}/recording.json": (between, {})})
        self.download(started_between)
        self.assertTrue(os.path.exists(os.path.join(self.out, VOLUNTEER, RECORDING)))
        self.check(bucket_with({f"erasures/{VOLUNTEER}.json": (record, {})}), output=self.out)
        self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)))

    def test_a_record_whose_time_cannot_be_used_is_said_whoever_it_is_of(self):
        # also without a proof of consent, with a deletion that was the site's own, or with a time in the future:
        # nothing else would tell the maintainer to look at it
        for case, fields in (("nothing accepted", {"erased_at": "garbage"}),
                             ("ended by an admin", {"erased_at": "garbage", "reason": "ended", "consent": self.PROOF}),
                             ("before the site", {"erased_at": "2025-06-01T00:00:00.000Z", "reason": "inactive"}),
                             ("in the future", {"erased_at": "2027-06-01T00:00:00Z", "reason": "ended"}),
                             ("later than any time", {"erased_at": "9999-12-31T23:59:59-01:00", "reason": "ended"}),
                             ("written at no time", {"erased_at": "2026-11-01T00:00:00Z", "written_at": 7})):
            with self.subTest(case=case):
                self.download(accepted_site())
                site = bucket_with({f"erasures/{VOLUNTEER}.json": ({"volunteer": VOLUNTEER, **fields}, {})})
                printed = self.check(site, output=self.out)
                self.assertEqual(printed.count(f"!!! volunteer {VOLUNTEER}: {self.NO_TIME}"), 1, printed)
                self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)), "and their copies are deleted")
                _, printed = self.download(site, now=self.NOW)
                self.assertEqual(printed.count(f"!!! volunteer {VOLUNTEER}: {self.NO_TIME}"), 1, printed)
        # a record that says its time as the site writes it gets no such line
        fine = bucket_with({f"erasures/{VOLUNTEER}.json": ({"volunteer": VOLUNTEER, "erased_at": "2026-11-01T00:00:00Z",
                                                            "written_at": "2026-11-02T00:00:00Z"}, {})})
        self.assertNotIn("no time the site can have written", self.check(fine, output=self.out))

    def test_json_nested_too_deep_to_read_is_no_object_and_stops_nothing(self):
        deep = b"[" * 200000
        self.download(accepted_site())
        other = "b" * 16
        os.makedirs(os.path.join(self.out, other, "rold123456"))
        erased = {f"erasures/{other}.json": ({"volunteer": other, "erased_at": "2026-10-19T00:00:00Z"}, {})}
        for name in (f"erasures/{VOLUNTEER}.json", f"volunteers/{VOLUNTEER}/consent.json",
                     f"recordings/{VOLUNTEER}/{RECORDING}/recording.json"):
            with self.subTest(name=name):
                os.makedirs(os.path.join(self.out, other, "rold123456"), exist_ok=True)
                site = accepted_site({**erased, name: (deep, {})})
                self.check(site, output=self.out)
                self.assertFalse(os.path.exists(os.path.join(self.out, other)), "the other account's copies are deleted")
                result, printed = self.download(site, now=self.NOW)
                self.assertEqual(len(result), 1 if name.startswith("erasures/") else 0)
                self.assertEqual(self.tsv_rows()[1:] != [], name.startswith("erasures/"))

    def test_the_version_of_the_terms_is_plain_digits(self):
        rules = {"consent_minimum_version": "2026-12-01"}
        self.assertIsNone(volunteers.consent_problem(consent(consent_version="2026-12-12"), rules))
        for version in ("\u0662\u0660\u0662\u0666-\u0661\u0660-\u0661\u0668", "2026-12-1", "2026/12/12", "2026-12-12 "):
            with self.subTest(version=version):
                self.assertEqual(volunteers.consent_problem(consent(consent_version=version), rules),
                                 "their consent does not say which terms it was given to")

    def test_a_stray_file_in_the_folder_of_a_deleted_account_goes_too(self):
        self.download(accepted_site())
        stray = os.path.join(self.out, VOLUNTEER, "notes.txt")
        open(stray, "w").close()
        outside = os.path.join(self.tmp.name, "outside")
        os.makedirs(os.path.join(outside, "keep-me"))
        os.symlink(outside, os.path.join(self.out, VOLUNTEER, "link"))
        erased = bucket_with({f"erasures/{VOLUNTEER}.json": ({"volunteer": VOLUNTEER, "erased_at": "2026-10-19T00:00:00Z"}, {})})
        self.check(erased, output=self.out)
        self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)))
        self.assertTrue(os.path.exists(os.path.join(outside, "keep-me")), "a link goes, not what it points to")

    def test_a_models_consent_whose_time_is_there_but_says_nothing_was_taken_back(self):
        for value in ("", 0, None, False):
            with self.subTest(value=value):
                taken = consent(accepted={**self.AGREED, "models": False}, models_withdrawn_at=value)
                self.assertEqual(volunteers.models_taken({VOLUNTEER: taken}), {VOLUNTEER: volunteers.UNKNOWN_TIME})
                proof = {**self.PROOF, "accepted": {**self.AGREED, "models": False}, "models_withdrawn_at": value}
                ended = {"volunteer": VOLUNTEER, "erased_at": "2026-08-20T00:00:00Z", "reason": "ended", "consent": proof}
                self.assertEqual(volunteers.models_taken({}, [ended]), {VOLUNTEER: volunteers.UNKNOWN_TIME})
        # never agreed, and nothing taken back: the site writes no such time, and nothing is to be done
        self.assertEqual(volunteers.models_taken({VOLUNTEER: consent(accepted={**self.AGREED, "models": False})}), {})
        self.assertEqual(volunteers.models_taken({VOLUNTEER: consent()}), {})
        # given again under the old terms: no yes of those terms counts any more, so the time stands
        again = consent(accepted={**self.AGREED, "models": True}, models_withdrawn_at="2026-12-01T00:00:00Z")
        self.assertEqual(volunteers.models_taken({VOLUNTEER: again}), {VOLUNTEER: datetime.datetime(2026, 12, 1, tzinfo=UTC)})

    def test_the_erasures_apply_when_what_the_training_gate_reads_cannot_be_read(self):
        self.download(accepted_site())
        self.make_prepared()
        record = {"volunteer": VOLUNTEER, "erased_at": "2026-10-19T00:00:00Z"}
        for case, objects in (("the milestones", {"stats/milestones.json": (b"{", {})}),
                              ("a marker's seconds", {f"accepted/{VOLUNTEER}/rzzz999999": (b"", {"seconds": "a lot"})})):
            with self.subTest(case=case):
                self.download(accepted_site())
                self.make_prepared()
                site = accepted_site({f"erasures/{VOLUNTEER}.json": (record, {}), **objects})
                with mock.patch.object(volunteers.Bucket, "from_environment", return_value=site), \
                        mock.patch("sys.argv", ["volunteers", "download", "-o", self.out, "--for-training", "--series", "s1"]), \
                        contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                    volunteers.main()
                self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)), "their copies are deleted all the same")
                for folder in (self.corpus, self.cache, self.model):
                    self.assertFalse(os.path.exists(folder), folder)

    def test_the_download_folder_is_put_right_before_anything_else_can_fail(self):
        record = {"volunteer": VOLUNTEER, "erased_at": "2026-12-11T23:59:00Z", "reason": "withdrawn", "consent": self.PROOF}

        def fails_for_the_late_one(erasures):
            if erasures:
                raise RuntimeError("the disk is full")
        for when in ("before their recordings", "while their recordings are fetched"):
            with self.subTest(when=when):
                self.download(accepted_site())  # copies of theirs from an earlier download
                site = self.appearing(accepted_site(), {f"erasures/{VOLUNTEER}.json": (record, {})}, when)
                printed = io.StringIO()
                with mock.patch.object(volunteers, "remove_models", side_effect=fails_for_the_late_one), \
                        contextlib.redirect_stdout(printed), self.assertRaises(RuntimeError):
                    volunteers.download(site, self.out, now=self.NOW)
                self.assertFalse(os.path.exists(os.path.join(self.out, VOLUNTEER)), "their copies are gone already")
                self.assertEqual(self.tsv_rows()[1:], [], "and the list no longer names them")
                self.assertIn(f"!!! volunteer {VOLUNTEER} withdrew their consent on 2026-12-11", printed.getvalue(),
                              "what is left to do was said before the deleting that failed")


class ReferencesTest(unittest.TestCase):
    """The readings for Listen: made without the storage settings, uploaded without the reader."""

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder, True)
        self.script = os.path.join(self.folder, "script.tsv")
        with open(self.script, "w", encoding="utf8") as f:
            f.write("id\ttext\tsource\tgloss\ns01_001\tAlla!\tbook\t\ns01_002\tAiya!\tbook\t\ns02_001\tMára.\tbook\t\n")
        self.out = os.path.join(self.folder, "readings")

    def arguments(self, **changes):
        return argparse.Namespace(**{"script": self.script, "session": 1, "output": self.out, "upload": False,
                                     "device": "cpu", "bucket": "test", **changes})

    def reading(self, line_id, content=None):
        """Writes a reading into the folder, or returns the one that is there."""
        path = os.path.join(self.out, f"{line_id}.wav")
        if content is not None:
            os.makedirs(self.out, exist_ok=True)
            with open(path, "wb") as f:
                f.write(content)
        with open(path, "rb") as f:
            return f.read()

    def reader(self, loaded):
        """Stand-ins for the two modules that need Toucan and numpy: they note that the reader was loaded."""
        def load_reader(model, device):
            loaded.append((model, device))
            return "tts", lambda text: f"<{text}>"

        def write_generated(path, wave, sr):
            with open(path, "wb") as f:
                f.write(wave)
        return {"quenya_tts.read": types.SimpleNamespace(load_reader=load_reader,
                                                          synthesize=lambda tts, phones: (phones.encode(), 24000)),
                "quenya_tts.watermark": types.SimpleNamespace(write_generated=write_generated)}

    def run_references(self, environment, modules, **changes):
        printed = io.StringIO()
        with mock.patch.dict(os.environ, environment, clear=True), mock.patch.dict(sys.modules, modules), \
                contextlib.redirect_stdout(printed):
            return volunteers.references(self.arguments(**changes)), printed.getvalue()

    def test_makes_only_the_readings_that_are_missing(self):
        loaded = []
        self.reading("s01_001", b"made before")
        problem, printed = self.run_references({}, self.reader(loaded))
        self.assertIsNone(problem)
        self.assertEqual(loaded, [(None, "cpu")])
        self.assertEqual(self.reading("s01_001"), b"made before")
        self.assertEqual(self.reading("s01_002"), "<Aiya!>".encode())
        self.assertFalse(os.path.exists(os.path.join(self.out, "s02_001.wav")), "another session")
        self.assertIn("s01_002: Aiya!", printed)
        self.assertNotIn("s01_001", printed)

    def test_loads_no_reader_when_every_reading_is_there(self):
        loaded = []
        self.reading("s01_001", b"one")
        self.reading("s01_002", b"two")
        problem, printed = self.run_references({}, self.reader(loaded))
        self.assertIsNone(problem)
        self.assertEqual(loaded, [])
        self.assertIn("nothing to make", printed)

    def test_makes_no_reading_where_the_keys_of_the_storage_are_set(self):
        for environment in ({"STORAGE_KEY": "k"}, {"STORAGE_SECRET_ACCESS_KEY": "s"}):
            loaded = []
            problem, _ = self.run_references(environment, self.reader(loaded))
            self.assertIn("made without the storage settings", problem)
            self.assertIn(list(environment)[0], problem)
            self.assertEqual(loaded, [], "the reader is not loaded next to the keys")
            self.assertFalse(os.path.exists(self.out))

    def test_uploads_what_is_there_and_loads_no_reader(self):
        self.reading("s01_001", b"one")
        self.reading("s01_002", b"two")
        sent = {}
        bucket = types.SimpleNamespace(write=lambda key, data, kind: sent.update({key: (data, kind)}))
        # None: importing either module would fail, as on a computer that has only requirements-fetch.txt
        modules = {"quenya_tts.read": None, "quenya_tts.watermark": None}
        with mock.patch.object(volunteers.Bucket, "from_environment", return_value=bucket):
            problem, printed = self.run_references({"STORAGE_KEY": "k", "STORAGE_SECRET_ACCESS_KEY": "s"}, modules,
                                                   upload=True)
        self.assertIsNone(problem)
        self.assertEqual(sent, {"reference/s01_001.wav": (b"one", "audio/wav"),
                                "reference/s01_002.wav": (b"two", "audio/wav")})
        self.assertIn("uploaded s01_002: Aiya!", printed)

    def test_uploads_nothing_while_a_reading_is_missing(self):
        self.reading("s01_001", b"one")
        with mock.patch.object(volunteers.Bucket, "from_environment", side_effect=AssertionError("no storage needed")):
            problem, _ = self.run_references({"STORAGE_KEY": "k"}, {"quenya_tts.read": None}, upload=True)
        self.assertIn("1 of the 2 readings of session 1 are not in", problem)
        self.assertIn("the first is s01_002", problem)
        self.assertIn("--upload makes no reading", problem)

    def test_the_command_ends_with_what_went_wrong(self):
        complaint = io.StringIO()
        command = ["volunteers", "references", "--session", "1", "-o", self.out, "--script", self.script, "--upload"]
        with mock.patch("sys.argv", command), contextlib.redirect_stderr(complaint), \
                self.assertRaises(SystemExit) as ended:
            volunteers.main()
        self.assertEqual(ended.exception.code, 1)
        self.assertIn("2 of the 2 readings of session 1 are not in", complaint.getvalue())

    def test_takes_no_model(self):
        """Only a published model makes the readings: the pretrained one, never one this project trained."""
        complaint = io.StringIO()
        command = ["volunteers", "references", "--session", "1", "-o", self.out, "--script", self.script,
                   "--model", "Models/ToucanTTS_Quenya/best.pt"]
        with mock.patch("sys.argv", command), contextlib.redirect_stderr(complaint), \
                self.assertRaises(SystemExit) as ended:
            volunteers.main()
        self.assertEqual(ended.exception.code, 2)
        self.assertIn("unrecognized arguments: --model", complaint.getvalue())
        self.assertFalse(os.path.exists(self.out), "nothing was made")


if __name__ == "__main__":
    unittest.main()
