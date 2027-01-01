"""
Connects the volunteer recording site (https://github.com/brunopacheco1/quenya-voices) with training: downloads the accepted recordings, and
uploads the reference readings that the site's Listen button plays.

The site keeps everything in Gcore object storage in Luxembourg, encrypted object by object with the site's key
(see the quenya-voices README). This script reads it through the S3 API and decrypts it, with the same settings
as the site (/etc/quenya-voices.env on its server):

    export STORAGE_ENDPOINT=https://luxembourg-2.storage.gcore.dev  STORAGE_REGION=s-ed1
    export STORAGE_ACCESS_KEY_ID=...  STORAGE_SECRET_ACCESS_KEY=...  STORAGE_KEY=...
    pip install boto3 cryptography

Download what reviewers accepted (only the lines they marked good), then build the corpus:

    python -m quenya_tts.volunteers download -o ~/volunteers
    python -m quenya_tts.volunteers download -o ~/volunteers --for-training --series 2027-a   # refuses until allowed
    python -m quenya_tts.volunteers download -o ~/volunteers --for-training --series 2027-a --runs ~/quenya-runs

Each accepted recording lands in its own folder, <volunteer>/<recording>/<line id>.wav, and the command prints the
prepare_corpus call for each. volunteers.tsv says how to credit each volunteer. rules.json keeps the site's rules
(stats/rules.json) that this run followed.

Every run, before it downloads anything:
- deletes the recordings of volunteers whose account was deleted from the download folder;
- deletes what an earlier run prepared from volunteers' recordings: the corpus (Corpora/Quenya/Volunteers) and
  Toucan's cache of it (Corpora/Quenya_Volunteers), so that an erased voice can never be trained on again. The
  printed prepare_corpus calls build the corpus again;
- deletes every local model that learned from a volunteer whose account was deleted since: the folders in
  Models/ whose training.json names the volunteers' corpus, lists a recording of that volunteer (or does not say
  what it heard) and has a run that started before the deletion. A model kept somewhere else (train.py
  --model_dir) is yours to delete;
- with --runs, does the same for what quenya_tts.gcore brought back: the kept checkpoints (<runs>/<run>/private)
  of runs that may hold a deleted voice, and of every run older than --checkpoint-days (90): a checkpoint holds
  a volunteer's voice and is for looking into a run, not for keeping. And the released model file
  (<runs>/<run>/release/quenya_tts.pt) of runs that learned from someone who has since withdrawn their consent,
  or who has since taken back a consent to the publication of models (terms of 2026-12-19 and before). If the site
  deleted the account itself, the file stays and a line that starts with !!! says what that means: a model that is
  not published yet never will be, because nobody is left to say yes to it;
- with --runs too, deletes the released model file whose model test (step 2, quenya_tts.model_tests) ended without a
  yes from everyone. While that test is open, the file stays, also after a no or a yes taken back: it can still be
  changed. It is found by its SHA-256, whatever its folder says.
  A published model is never deleted in silence: a line that starts with !!! says by when it must be taken down, and
  its file goes once that is noted (model_tests close).
And after the download, it deletes the local copies this run does not use: recordings of volunteers who are left
out now, or still in their waiting time. So the folder holds exactly what may be trained on.
So run it before every training.

What the site's records do not say as the site writes them is read in the most careful way. A record of a
deleted account whose time is not one the site can have written (unreadable, from before the site existed, or
in the future) still counts: the account is gone, everything local counts as from before it, and a line that
starts with !!! says so at every run. Of someone who came back after a deletion, only a consent given and
recordings started after it count. A deletion counts as a withdrawal unless its record says it was the site's
own. An object under erasures/ that is
no such record (no JSON object, no volunteer id, or under another name than its volunteer's) is said and not
followed. A consent that is no JSON object, or that does not say which terms it was given to, is no consent.
Names from the storage become folders and files here, so only the site's ids and plain names are taken: a
marker, a recording or a line with another name is said and left out. And a record or a consent that does not
open with the site's key at all stops the run with an error before anything is deleted: nothing is deleted on
the word of an object that is not the site's.

To look without downloading, right before you publish anything or when the site e-mails you about a deletion:

    python -m quenya_tts.volunteers check --runs ~/quenya-runs            # add -o ~/volunteers if you have one
    python -m quenya_tts.volunteers check --release ~/somewhere/release   # a release kept outside the runs folder

It reads the site's records and consents, fetches no recording, says the same things (the lines that start with
!!!) and deletes the same local copies, models, checkpoints and released model files. It leaves the prepared
corpus alone unless it holds a clip of someone whose account was deleted since, and keeps the mark of an earlier
download. The lines about a withdrawal are printed for two months; a model file in --runs or --release is judged
whatever its age.

When a volunteer withdrew their consent in the last weeks and had accepted recordings, it says so, with the day
by which a published model that learned from them must leave the project's pages: one month, as the site's
Privacy Notice promises. It says the same when a volunteer took back only a consent to the publication of the
models, which the terms of 2026-12-19 and before asked for by itself. (An account the site deleted by itself is not a
withdrawal: nobody used it for years, its recordings stayed unused for 12 months, or its invitation was ended. A
published model may stay then, unless the person asks, or had taken back their yes to it before.)

A volunteer is always left out when their consent record is missing, their licence is not "training-only", it
does not say which terms it was given to, they consented to an older version of the terms than the site's
consent_minimum_version, or they did not tick the consent to training and testing (train_and_test). That is step 1
of the consent, and no yes to publishing: the yes of step 2 is asked for each model by itself, once it can be heard.
No consent this download reads is ever one to publish a model. Someone whose invitation to the site was ended while
their data was kept (volunteers/<volunteer>/ended.json) is left out too: they cannot sign in to answer anything.

--for-training enforces the promises on the site's Privacy Notice: no training before the accepted speech of
all volunteers reaches the minimum (minimum_training_minutes in the site's site.json), and none in the waiting
period after it first did (training_wait_days). The site records both in stats/milestones.json when the minimum
is reached; the defaults below are only used to report progress before that. It also leaves out every recording
accepted less than recording_wait_days ago, so that each volunteer has time to change their mind.

It needs --series: every new series of trainings is announced first (quenya_tts.model_tests announce). The site e-mails
the volunteers a notice, and the first training can start about 14 days later. Before that day this refuses, and also when
the notice is too old (START_WITHIN_DAYS in quenya_tts.model_tests). Left out is whoever left their recordings out of
the series, got the notice less than 7 days before that day or not at all, or has paused recordings: they did not answer
in a model test in their time, and since then have not said that the recordings can be used again (is_paused in
quenya_tts.model_tests). This is read again when everything is fetched: whoever left the series meanwhile is taken out. If a
model of the series did not get everyone's yes, the training can be repeated with --without-test <name of its test>:
that takes the recordings that trained that model, and leaves out everyone who said no, took their yes back, is gone, or
let their own time run out without an answer. Whoever still had time when that test was closed stays in. Who said what
is never printed, only how many are left out. Right after the download the size of the group is checked:
with fewer than 5 volunteers, or more than half of the speech from one, no training is allowed. The one exception is
a single volunteer: the maintainer, for a test that is never released (quenya_tts.train --no-release).

Once all of this has passed, it writes training-allowed.json into the download folder, with the series, the list of
the recordings it may train on and the full ids of their volunteers; the printed prepare_corpus calls copy it into the
corpus, quenya_tts.train refuses the volunteers' corpus without it and notes both lists in the model's training.json, and
quenya_tts.publish refuses a model that was trained on other recordings than the download it is given. The ids say
whom to ask in step 2. Keep both files private.

Reference readings for Listen, in two steps that never share a process. They are made only with a published
model: the pretrained multilingual Toucan model, never a model this project trained, so the command
takes no checkpoint. Make them where the storage settings cannot be read (another computer, or another user of
this one); this needs the reader's requirements:

    python -m quenya_tts.volunteers references --session 1 -o ~/references

Then upload them, with the storage settings; this loads no speech model and needs only requirements-fetch.txt. It
uploads whatever is in the folder, so put nothing else there, and make the readings in a new folder:

    python -m quenya_tts.volunteers references --session 1 -o ~/references --upload
"""

import argparse
import base64
import calendar
import csv
import datetime
import json
import os
import re
import shlex
import shutil
import wave

from quenya_tts import toucan
from quenya_tts.corpora import GATE_FILE, VOLUNTEERS, corpus_root

# The site's defaults (site.json in quenya-voices). The values the site saved in stats/milestones.json win.
SITE = {"minimum_training_minutes": 60, "training_wait_days": 30}
# The site's rules for training, used when it has not written stats/rules.json. No consent_minimum_version means
# that every version of the consent is accepted.
RULES = {"consent_minimum_version": None, "recording_wait_days": 30, "minimum_volunteers": 5,
         "maximum_share_percent": 50}
BUCKET = "quenya-recordings"  # the site's bucket, if STORAGE_BUCKET does not name another
PUBLIC_MODEL = "ToucanTTS_Quenya"  # the model folder quenya_tts.train uses for the public model
# Names from the storage become folders and files on this computer, so only what the site writes is taken, as a
# whole (fullmatch): its scrambled volunteer ids, and for a recording or a line one plain name without a dot or
# a slash. Anything else is said and left out, never joined to a path.
VOLUNTEER_ID = re.compile(r"[0-9a-f]{16}")
PLAIN_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
CONSENT_VERSION = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")  # the day of the terms a consent was given to
# The statement a volunteer must have ticked (quenya-voices src/consent.js): the consent to training and testing.
# "training", "models" and "open_model" of earlier terms stood for other texts, and do not count.
CONSENT_STATEMENT = "train_and_test"
# Nothing of the site is older than this: an earlier time in one of its records is not one it wrote.
EARLIEST = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
# How long a checkpoint brought back by quenya_tts.gcore --keep-checkpoint is kept (it holds a volunteer's voice)
CHECKPOINT_DAYS = 90
RELEASE_FILE = "quenya_tts.pt"  # quenya_tts.publish.MODEL_FILE: the released model in a release folder
# How long after a withdrawal of consent a run still says what is to be done about published models
WITHDRAWAL_NOTICE_DAYS = 60
SCRIPT_TSV = os.path.join(os.path.dirname(__file__), "..", "recording", "script.tsv")


# The site's encryption (quenya-voices src/storage.js): "QVE2", a 12-byte IV, then AES-256-GCM ciphertext and tag.
# Metadata is sealed the same way into the object's one metadata value, "sealed" (base64). Each is sealed together
# with the object's name ("object:<name>" or "metadata:<name>" as additional data), so an object that was moved or
# copied to another name inside the storage does not open.
MAGIC = b"QVE2"
OVERHEAD = len(MAGIC) + 12 + 16


def seal(key, data, kind, name):
    """kind: "object" or "metadata"; name: the object's name in the storage."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    iv = os.urandom(12)
    return MAGIC + iv + AESGCM(key).encrypt(iv, data, f"{kind}:{name}".encode())


def unseal(key, data, kind, name):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    if not data.startswith(MAGIC) or len(data) < OVERHEAD:
        raise ValueError("not an object encrypted by the site")
    return AESGCM(key).decrypt(data[4:16], data[16:], f"{kind}:{name}".encode())


def storage_key(text):
    key = base64.b64decode(text or "")
    if len(key) != 32:
        raise ValueError("STORAGE_KEY must be the site's 32-byte key, base64-encoded")
    return key


NOT_AN_OBJECT = "not a JSON object"  # what Bucket.read_object gives for something that opens but is none


class Bucket:
    """The few storage operations this script needs, over the S3 API, decrypting and encrypting like the site."""

    def __init__(self, name, client, key):
        self.name, self.client, self.key = name, client, key

    @classmethod
    def from_environment(cls, name):
        import boto3
        client = boto3.client("s3", endpoint_url=os.environ["STORAGE_ENDPOINT"],
                              region_name=os.environ["STORAGE_REGION"],
                              aws_access_key_id=os.environ["STORAGE_ACCESS_KEY_ID"],
                              aws_secret_access_key=os.environ["STORAGE_SECRET_ACCESS_KEY"])
        return cls(name, client, storage_key(os.environ.get("STORAGE_KEY")))

    def keys(self, prefix):
        """Returns [(key, size)] under prefix; sizes are those of the decrypted objects."""
        found = []
        for page in self.client.get_paginator("list_objects_v2").paginate(Bucket=self.name, Prefix=prefix):
            found.extend((item["Key"], item["Size"] - OVERHEAD) for item in page.get("Contents", []))
        return found

    def read(self, key):
        return unseal(self.key, self.client.get_object(Bucket=self.name, Key=key)["Body"].read(), "object", key)

    def read_json(self, key):
        try:
            return json.loads(self.read(key))
        except self.client.exceptions.NoSuchKey:
            return None

    def read_object(self, key):
        """
        A JSON object of the site (a dict), or None if there is nothing under that name. NOT_AN_OBJECT if what
        is there opens with the site's key but is no JSON object (cut off, empty, a list, a text): the caller
        says so and does not follow it. What does not open at all raises, like read: it is not the site's.
        """
        try:
            data = self.read(key)
        except self.client.exceptions.NoSuchKey:
            return None
        try:
            value = json.loads(data)
        except (ValueError, RecursionError):  # no JSON, or nested deeper than can be read
            return NOT_AN_OBJECT
        return value if isinstance(value, dict) else NOT_AN_OBJECT

    def metadata(self, key):
        sealed = self.client.head_object(Bucket=self.name, Key=key).get("Metadata", {}).get("sealed")
        return json.loads(unseal(self.key, base64.b64decode(sealed), "metadata", key)) if sealed else {}

    def write(self, key, data, content_type):
        sealed = base64.b64encode(seal(self.key, b"{}", "metadata", key)).decode()
        self.client.put_object(Bucket=self.name, Key=key, Body=seal(self.key, data, "object", key),
                               ContentType="application/octet-stream", Metadata={"sealed": sealed})

    def delete(self, key):
        self.client.delete_object(Bucket=self.name, Key=key)


def parse_time(text):
    """Reads an ISO time; a time without a time zone is taken as UTC, so that all times can be compared."""
    moment = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
    return moment if moment.tzinfo else moment.replace(tzinfo=datetime.timezone.utc)


# The time of a deletion, a withdrawal or a consent taken back that its record does not say readably: later than
# every other time, so that everything local counts as from before it. It is only compared, never printed.
UNKNOWN_TIME = datetime.datetime.max.replace(tzinfo=datetime.timezone.utc)


def read_time(text):
    """parse_time for what the site's records say: UNKNOWN_TIME when it is not a readable time, or one from
    before the site existed."""
    try:
        moment = parse_time(text)
    except (TypeError, ValueError, AttributeError):
        return UNKNOWN_TIME
    return moment if moment >= EARLIEST else UNKNOWN_TIME


def said(moment, now):
    """
    Whether a time from a record is one the site can have written, so that it can be printed and counted from:
    readable, and not in the future. A day is allowed for clocks that differ; everywhere this module says "not
    after now", it means that.
    """
    return moment != UNKNOWN_TIME and moment <= now + datetime.timedelta(days=1)


def write_json(path, value):
    with open(path, "w", encoding="utf8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)


def read_rules(bucket):
    """The site's rules for training (stats/rules.json), with the defaults for what it has not written."""
    saved = bucket.read_json("stats/rules.json") or {}
    return {name: saved.get(name, default) for name, default in RULES.items()}


def accepted_seconds(bucket):
    """Accepted speech per volunteer, from the site's accepted/ markers (their metadata holds the seconds)."""
    totals = {}
    for key, _ in bucket.keys("accepted/"):
        volunteer = key.split("/")[1]
        totals[volunteer] = totals.get(volunteer, 0.0) + float(bucket.metadata(key).get("seconds", 0))
    return totals


def training_gate(total_seconds, milestones, now, defaults=SITE):
    """Returns None if training is allowed now, otherwise why not."""
    milestones = milestones or {}
    minimum = milestones.get("minimum_minutes", defaults["minimum_training_minutes"])
    if total_seconds < minimum * 60:
        return f"only {total_seconds / 60:.1f} of the {minimum} minutes of accepted speech needed before any training"
    reached = milestones.get("minimum_reached_at")
    if not reached:
        return "the site has not recorded when the minimum was reached yet (it does so when a reviewer accepts a recording)"
    wait = milestones.get("training_wait_days", defaults["training_wait_days"])
    earliest = parse_time(reached) + datetime.timedelta(days=wait)
    if now < earliest:
        return f"the waiting period after the minimum was reached ends on {earliest.date().isoformat()}"
    return None


def read_erasure_records(bucket):
    """
    The site's records of deleted accounts (erasures/<volunteer>.json): [{volunteer, erased_at, reason?,
    withdrawn_at?, consent?, earlier?}]. A record under another name than its volunteer's is not one the site
    wrote, and is left out.
    """
    records = []
    for key, _ in bucket.keys("erasures/"):
        record = bucket.read_object(key)
        volunteer = record.get("volunteer") if isinstance(record, dict) else None
        # the id names a folder of the download: only one the site writes, under its own name
        if isinstance(volunteer, str) and VOLUNTEER_ID.fullmatch(volunteer) and key == f"erasures/{volunteer}.json":
            records.append(record)
        elif record is not None:
            print(f"!!! {key!r} is not a record of a deleted account as the site writes them (no JSON object, no "
                  "volunteer id, or under another name than its volunteer's): it was not followed. Look at it in "
                  "the storage")
    return records


def read_erasures(records):
    """
    Returns {volunteer id: time of the erasure} from read_erasure_records. A record that does not say
    its time readably gives UNKNOWN_TIME: the account is gone all the same, and nothing here stops for it.
    """
    return {record["volunteer"]: record_time(record) for record in records}


def record_time(record):
    """
    The moment from which nothing of a deleted account counts any more: when its record says the account was
    deleted (erased_at) or, if that is later, when the record was last written by a deletion that had something
    to do (written_at). The site counts from that one too: a consent or a recording is only someone coming back
    if it is newer. UNKNOWN_TIME if either is not a readable time (damaged, or not the site's): such a record
    still means that the account is gone.
    """
    erased_at = read_time(record.get("erased_at"))
    return max(erased_at, read_time(record["written_at"])) if "written_at" in record else erased_at


UNREADABLE_RECORD = ("the site's record of their deleted account has no time the site can have written: look at "
                     "it in the storage")


def unreadable_notices(records, now):
    """One line for each record of a deleted account whose time is not one the site can have written (said): the
    account counts as gone and everything local as from before it, and somebody should look at the record."""
    return [f"volunteer {record['volunteer']}: {UNREADABLE_RECORD}. Their account counts as deleted, and "
            "everything local as from before it"
            for record in records if not said(record_time(record), now)]


def one_month_after(moment):
    """The same day of the next month, or its last day if it is shorter: never later than a calendar month."""
    year, month = (moment.year + 1, 1) if moment.month == 12 else (moment.year, moment.month + 1)
    return moment.replace(year=year, month=month, day=min(moment.day, calendar.monthrange(year, month)[1]))


def record_entries(record):
    """A record of a deleted account and the earlier deletions it keeps of someone who came back, as one list."""
    earlier = record.get("earlier")
    return [record] + [entry for entry in (earlier if isinstance(earlier, list) else []) if isinstance(entry, dict)]


# The reasons the site writes for a deletion that was its own: an invitation that was ended, an account that nobody used,
# recordings that stayed unused for 12 months
NOT_WITHDRAWN = ("ended", "inactive", "unused")


def all_withdrawals(records):
    """
    [(volunteer id, time)] of every withdrawal of consent by someone whose recordings a reviewer had accepted (the
    record keeps a proof of consent then), so that a model may have learned from them. The site notes why an
    account was deleted, and when a later request turned its own deletion into a withdrawal (withdrawn_at); a
    record without a reason counts as a withdrawal. An earlier deletion of someone who came back is kept in the
    record's "earlier" list and counts too: each has its own month for a published model. A time that cannot be
    read is UNKNOWN_TIME: the withdrawal counts, as one made after everything local. And a reason that is none
    of the site's counts as a withdrawal: only a deletion the record says was the site's own (NOT_WITHDRAWN) is not
    one.
    """
    found = []
    for record in records:
        for entry in record_entries(record):
            if entry.get("consent") and entry.get("reason") not in NOT_WITHDRAWN:
                found.append((record["volunteer"], read_time(entry.get("withdrawn_at") or entry.get("erased_at"))))
    return found


def withdrawals(records):
    """{volunteer id: time of their latest withdrawal} (all_withdrawals), for deciding what a model may still hold."""
    found = {}
    for volunteer, at in all_withdrawals(records):
        found[volunteer] = max(at, found.get(volunteer, at))
    return found


def withdrawal_notices(records, now, days=WITHDRAWAL_NOTICE_DAYS):
    """
    What is left to do after the withdrawals of the last `days` days, one line each: a published model that
    learned from that volunteer must leave the project's pages within one month of it.
    """
    lines = []
    for volunteer, at in sorted(all_withdrawals(records), key=lambda item: item[1]):
        if not said(at, now):
            # no day to count the month from: it is said at every run, until the record is put right
            lines.append(f"volunteer {volunteer} withdrew their consent, and the site's record does not say when "
                         "(look at it in the storage): if a published model learned from their recordings, stop "
                         "offering it now, and train the next one without them")
            continue
        if now - at > datetime.timedelta(days=days):
            continue
        lines.append(f"volunteer {volunteer} withdrew their consent on {at.date().isoformat()}: "
                     "if a published model learned from their recordings, stop offering it by "
                     f"{one_month_after(at).date().isoformat()}, and train the next one without them")
    return lines


def read_consents(bucket):
    """{volunteer id: consent record or None} of the volunteers with accepted recordings. No recording is read."""
    consents = {}
    for volunteer, _ in accepted_markers(bucket, say=True):
        if volunteer not in consents:
            consents[volunteer] = read_consent(bucket, volunteer)
    return consents


def accepted_markers(bucket, say=False):
    """
    [(volunteer id, recording id)] of the site's markers of accepted recordings (accepted/<volunteer>/<recording>),
    sorted. Both names become folders on this computer: a marker whose names are not the site's is left out, and
    said if `say`.
    """
    found = []
    for key, _ in sorted(bucket.keys("accepted/")):
        parts = key.split("/")
        if len(parts) == 3 and VOLUNTEER_ID.fullmatch(parts[1]) and PLAIN_NAME.fullmatch(parts[2]):
            found.append((parts[1], parts[2]))
        elif say:
            print(f"!!! {key!r} is not a marker of an accepted recording as the site writes them: it was left out. "
                  "Look at it in the storage")
    return found


def read_consent(bucket, volunteer):
    """A volunteer's consent record, or None: there is none, or what is there is no JSON object (not the site's)."""
    consent = bucket.read_object(f"volunteers/{volunteer}/consent.json")
    return consent if isinstance(consent, dict) else None


def models_taken(consents, records=()):
    """
    {volunteer id: when they took back their consent to the publication of the models} (models_withdrawn_at). Only
    the terms of 2026-12-19 and before asked for that consent by itself, so only old records say it. It stands
    even where the record says it was given again: no old consent counts as a yes to publishing any more.
    consents: {volunteer id: consent record or None}, of the volunteers with accepted recordings. records: the
    site's records of deleted accounts, whose proofs of consent keep that time too: it stands when the account is
    deleted afterwards, whatever for.
    """
    taken = {}
    for volunteer, consent in consents.items():
        # the site writes this time only when the consent was taken back: one that is there counts, also if it
        # cannot be read
        if consent and "models_withdrawn_at" in consent:
            taken[volunteer] = read_time(consent["models_withdrawn_at"])
    for record in records:
        for entry in record_entries(record):
            proof = entry.get("consent")
            if isinstance(proof, dict) and "models_withdrawn_at" in proof:
                at = read_time(proof["models_withdrawn_at"])
                taken[record["volunteer"]] = max(at, taken.get(record["volunteer"], at))
    return taken


def models_notices(consents, now, days=WITHDRAWAL_NOTICE_DAYS, records=()):
    """
    What is left to do after volunteers took back only their consent to the publication of the models in the last
    `days` days (models_taken), one line each: a published model file must go, their recordings stay. A model
    file that was not published yet is not left to a reminder: remove_old_checkpoints deletes it, however long ago.
    """
    taken = models_taken(consents, records)
    lines = []
    for volunteer, at in sorted(taken.items()):
        if not said(at, now):
            lines.append(f"volunteer {volunteer} took back their consent to the publication of models, and the "
                         "site's record does not say when (look at it in the storage): if a published model file "
                         "learned from their recordings, stop offering it now")
            continue
        if now - at > datetime.timedelta(days=days):
            continue
        lines.append(f"volunteer {volunteer} took back their consent to the publication of models on "
                     f"{at.date().isoformat()}: if a published model file learned from their recordings, stop "
                     f"offering it by {one_month_after(at).date().isoformat()}")
    return lines


def remove_erased(output, erasures, now=None):
    """
    Deletes local copies of recordings made before each erasure: what is in the folder of that volunteer, apart
    from a recording whose own note says it was started after the erasure (and not after `now`: the site writes
    no time in the future). Only folders named like the site's ids are looked at, as in remove_unused. Returns
    how many recordings it deleted.
    """
    deleted = 0
    for volunteer, erased_at in erasures.items():
        folder = os.path.join(output, volunteer)
        if not VOLUNTEER_ID.fullmatch(volunteer) or not os.path.isdir(folder):
            continue
        for recording_id in os.listdir(folder):
            path = os.path.join(folder, recording_id)
            try:
                with open(os.path.join(path, "recording.json"), encoding="utf8") as f:
                    created = parse_time(json.load(f)["created_at"])
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                created = None  # no note, or one that cannot be read: it counts as from before the erasure
            if created is not None and now is not None and not said(created, now):
                created = None
            if created is None or created <= erased_at:  # as on the site: only what is later counts as new
                if os.path.isdir(path) and not os.path.islink(path):
                    shutil.rmtree(path)
                else:
                    os.remove(path)  # a file, or a link: the link goes, not what it points to
                deleted += 1
                print(f"deleted {volunteer}/{recording_id}: the volunteer's account was deleted")
        if not os.listdir(folder):
            os.rmdir(folder)
    return deleted


def delete_folder(path, why):
    if os.path.isdir(path):
        shutil.rmtree(path)
        print(f"deleted {path}: {why}")


def read_training_info(folder):
    """The training.json of a model folder (written by quenya_tts.train), or None."""
    try:
        with open(os.path.join(folder, "training.json"), encoding="utf8") as f:
            info = json.load(f)
        return info if isinstance(info, dict) else None
    except (OSError, ValueError):
        return None


def first_run(info):
    """
    The earliest moment a model's training took its recordings from: for each run the time of the download it
    used (downloaded_at, which can be up to a day before the run) or, for a run that does not say, its start
    (training.json keeps "%Y-%m-%dT%H:%M:%S%z"). None when a run has no readable time.
    """
    times = []
    for run in info.get("runs") or []:
        try:
            if run.get("downloaded_at"):
                times.append(parse_time(run["downloaded_at"]))
            else:
                times.append(datetime.datetime.strptime(run["started_at"], "%Y-%m-%dT%H:%M:%S%z"))
        except (KeyError, TypeError, ValueError, AttributeError):
            return None  # a run without a readable time: unknown
    return min(times) if times else None


def heard_since_deleted(info, times, started=None):
    """
    Whether a model may hold the voice of someone in `times` ({volunteer id: when their account was deleted, or
    when they withdrew}): it was trained on the volunteers' corpus, its first run started before that time, and it
    lists a recording of that volunteer (speaker names start with "v" and the first 8 characters of the id).
    What cannot be read counts as yes: a model that does not say what it heard, or when. started: the start of
    the run, when it is known from elsewhere (a run folder's name).
    """
    if info is not None and VOLUNTEERS not in (info.get("corpora") or []):
        return False
    recordings = (info or {}).get("volunteer_recordings")
    # the earlier of what the model's own note says and what is known from elsewhere
    noted = first_run(info) if info else None
    started = min(noted, started) if noted and started else (noted or started)
    for volunteer, at in times.items():
        heard = not recordings or any(str(name).startswith(f"v{volunteer[:8]}_") for name in recordings)
        if heard and (started is None or started < at):
            return True
    return False


def volunteer_models():
    """The local model folders that may have learned from volunteers: the public model's, and every folder in
    Models/ with a training.json (the experimental model included)."""
    found = {os.path.join(toucan.MODEL_DIR, PUBLIC_MODEL)}
    if os.path.isdir(toucan.MODEL_DIR):
        for name in os.listdir(toucan.MODEL_DIR):
            if os.path.exists(os.path.join(toucan.MODEL_DIR, name, "training.json")):
                found.add(os.path.join(toucan.MODEL_DIR, name))
    return sorted(folder for folder in found if os.path.isdir(folder))


def remove_prepared(erasures):
    """
    Deletes what an earlier run prepared from volunteers' recordings: the corpus and Toucan's cache of it, which
    the erasure in the download folder does not reach. The printed prepare_corpus calls build them again from what
    may be used now. And deletes the local models that learned from someone whose account was deleted since
    (heard_since_deleted): decided from the site's records and each model's training.json, not from what this
    download folder happens to hold. erasures: {volunteer id: time of the erasure}.
    """
    delete_folder(corpus_root(VOLUNTEERS), "prepared from an earlier download, it is built again from this one")
    # quenya_tts.train has Toucan keep its cache of each corpus in Corpora/Quenya_<name>
    delete_folder(os.path.join(toucan.CORPORA_DIR, "Quenya_" + VOLUNTEERS), "Toucan's cache of the earlier corpus")
    remove_models(erasures)


def remove_erased_corpus(erasures):
    """
    For a look that downloads nothing (check): deletes the prepared corpus and Toucan's cache of it only when the
    corpus holds a clip of someone whose account was deleted since its recordings were fetched (clips are named
    after their speaker: "v", the first 8 characters of the volunteer's id, "_"). The next download builds it
    again.
    """
    root = corpus_root(VOLUNTEERS)
    cache = os.path.join(toucan.CORPORA_DIR, "Quenya_" + VOLUNTEERS)
    if not erasures:
        return
    if not os.path.isdir(root):
        # the corpus this cache was made from is not here (another QUENYA_CORPORA_DIR, say): nothing says whose
        # voices it holds
        delete_folder(cache, "Toucan's cache of a corpus that is not here; it is built again")
        return
    # A corpus made from a download after the deletion holds only what that volunteer recorded since they came
    # back. The mark of its download says when; a corpus without one counts as older than everything.
    try:
        with open(os.path.join(root, GATE_FILE), encoding="utf8") as f:
            fetched = parse_time(json.load(f)["at"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        fetched = None
    names = os.listdir(root)
    for volunteer, erased_at in erasures.items():
        if (fetched is None or fetched <= erased_at) and any(name.startswith(f"v{volunteer[:8]}_") for name in names):
            delete_folder(root, "it holds recordings of a volunteer whose account was deleted; download and prepare again")
            delete_folder(cache, "Toucan's cache of that corpus")
            return


def remove_models(erasures):
    """Deletes the local models that learned from someone whose account was deleted since (heard_since_deleted)."""
    if not erasures:
        return
    deleted = False
    for folder in volunteer_models():
        if heard_since_deleted(read_training_info(folder), erasures):
            delete_folder(folder, "trained on recordings of a volunteer whose account was deleted; train it again")
            deleted = True
    if deleted:
        print("If you keep a model trained on volunteers' recordings anywhere else (train.py --model_dir, a copy, "
              "a backup), delete it too.")


def remove_unused(output, downloaded):
    """
    Deletes the local copies this download does not use: recordings of volunteers who are left out now (no
    consent to the current terms), or still in their waiting time. So the folder holds exactly what may be trained
    on, which is also what quenya_tts.publish compares a released voice with. Only folders named like the site's ids
    are looked at. Returns how many recordings it deleted. It prints numbers only: next to the line that says why
    people are left out, an id would say who answered what.
    """
    kept = {os.path.normpath(folder) for folder, *_ in downloaded}
    deleted, people = 0, set()
    for volunteer in sorted(os.listdir(output)):
        folder = os.path.join(output, volunteer)
        if not VOLUNTEER_ID.fullmatch(volunteer) or not os.path.isdir(folder):
            continue
        for recording_id in sorted(os.listdir(folder)):
            path = os.path.join(folder, recording_id)
            if os.path.isdir(path) and os.path.normpath(path) not in kept:
                shutil.rmtree(path)
                deleted += 1
                people.add(volunteer)
        if not os.listdir(folder):
            os.rmdir(folder)
    if deleted:
        print(f"deleted the local copies of {deleted} recording{'s' if deleted != 1 else ''} of {len(people)} "
              f"volunteer{'s' if len(people) != 1 else ''}: this download does not use them")
    return deleted


def run_started(folder):
    """
    The start of a quenya_tts.gcore run: from the run.json that gcore writes into its folder (UTC), or else from
    the folder's name (YYYYMMDD-HHMMSS, in the local time of the computer that started it, read here as this
    computer's local time). None when neither can be read.
    """
    try:
        with open(os.path.join(folder, "run.json"), encoding="utf8") as f:
            return parse_time(json.load(f)["started_at"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    try:
        return datetime.datetime.strptime(os.path.basename(os.path.normpath(folder)), "%Y%m%d-%H%M%S").astimezone()
    except ValueError:
        return None


def weights_publishable(release):
    """
    Whether a consent to publishing that was taken back is about this release: no only if its voice.json says that
    the file was never one to publish, as earlier versions of quenya_tts.publish wrote. One that does not say, or
    cannot be read, counts as yes. That is safe here, where yes leads to a deletion: never use it to allow a publication.
    """
    try:
        with open(os.path.join(release, "voice.json"), encoding="utf8") as f:
            return json.load(f).get("weights_may_be_published") is not False
    except (OSError, ValueError, AttributeError):
        return True


def remove_release(released, info, started, withdrawn, taken, gone=None, down=()):
    """
    Deletes a released model file (release/quenya_tts.pt) that may no longer be kept ready to publish: the model
    learned from someone who has since withdrawn their consent, or, unless the file was never one to publish
    (voice.json), from someone who has since taken back their consent to the publication of the models. info: what
    the model heard (training.json, or None: it does not say, and then it counts as having heard everyone in
    withdrawn and taken; the printed line says that this is not known). started: when its recordings were fetched
    or its run began.
    gone: every deleted account ({volunteer id: time}), also those the site deleted by itself. Their models are
    only said, not deleted: one that is published may stay, and nothing here knows whether it is. Unless it is one of
    `down`: the SHA-256 of the published models to which somebody took their yes back (model_tests.to_take_down).
    Returns whether it said anything.
    """
    learned = ("the model learned from a volunteer who has" if info is not None else
               "nothing with this release says whom the model learned from (no training.json), and a volunteer who "
               "may be in it has")
    if os.path.exists(released) and withdrawn and heard_since_deleted(info, withdrawn, started):
        os.remove(released)
        print(f"!!! deleted {released}: {learned} since withdrawn their consent. "
              "If you published it, take it down too.")
    if (os.path.exists(released) and taken and weights_publishable(os.path.dirname(released))
            and heard_since_deleted(info, taken, started)):
        os.remove(released)
        print(f"!!! deleted {released}: {learned} since taken back their "
              "consent to the publication of models, so this file may not be published any more. If you "
              "published it, take it down too. Audio already published with it may stay; publish nothing else made "
              "with it.")
    if not os.path.exists(released):
        return True
    if gone and heard_since_deleted(info, gone, started):
        learned = ("learned from a volunteer whose account was" if info is not None else
                   "may have learned from a volunteer (no training.json says from whom) whose account was")
        if down and toucan.file_sha256(released) in down:
            print(f"!!! {released}: the model {learned} deleted since. It is published, and a yes to it was taken back: "
                  "it may not stay. Another line above says by when it must be down.")
            return True
        print(f"!!! {released}: the model {learned} deleted since. If it is not published yet, it never will be: "
              "nobody is left to say yes to it, so delete the file. If it is published, it may stay unless the "
              "person asks.")
        return True
    return False


def check_release(folder, withdrawn, taken, gone=None, down=()):
    """
    The same for a release kept anywhere else than in a runs folder (check --release): <folder>/quenya_tts.pt.
    Its voice.json says when its recordings were fetched. A training.json in it, or one folder up as in a run
    folder, says what the model heard. Without one it counts as having heard everyone: any withdrawal, or
    models consent taken back, since that day deletes the file, and the printed line says that it is not known
    whom the model learned from. Nothing here tries to work out who cannot have been in that download: the
    site's records do not say it reliably (a record of a deletion stays when its volunteer comes back; the
    time of a consent moves when new terms are accepted), and a file wrongly kept is worse than one to train
    again.
    """
    folder = os.path.normpath(folder)
    released = os.path.join(folder, RELEASE_FILE)
    if not os.path.exists(released):
        if os.path.exists(os.path.join(folder, "voice.json")):
            print(f"nothing to check in {folder}: it holds no {RELEASE_FILE} (any more)")
        else:
            print(f"!!! not checked {folder}: there is no release in it ({RELEASE_FILE} with its voice.json)")
        return
    try:
        with open(os.path.join(folder, "voice.json"), encoding="utf8") as f:
            started = parse_time(json.load(f)["recordings_fetched_at"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        started = run_started(os.path.dirname(folder))
    if started is None:
        print(f"!!! not checked {folder}: its voice.json does not say when its recordings were fetched; "
              "compare it with the lines above by hand")
        return
    info = read_training_info(folder) or read_training_info(os.path.dirname(folder))
    if not remove_release(released, info, started, withdrawn, taken, gone, down):
        print(f"checked {released}: nobody it learned from has withdrawn, or taken back a consent it needs, "
              f"since its recordings were fetched on {started.date().isoformat()}")


def remove_old_checkpoints(runs, erasures, withdrawn=None, now=None, keep_days=CHECKPOINT_DAYS, taken=None, down=()):
    """
    Cleans what quenya_tts.gcore brought back, in every <runs>/<run>:
    - private/ (the checkpoint kept with --keep-checkpoint, which holds a volunteer's voice): deleted when the
      run may hold the voice of someone whose account was deleted since, and in any case keep_days after the run;
    - release/quenya_tts.pt (the model with its artificial voice): deleted when the run learned from someone who
      has since withdrawn their consent. A model published from it must leave the project's pages too: that is
      yours to do. After a deletion that was no withdrawal, a published model may stay and one that is not
      published yet never will be: the file is left, and a line says so (remove_release).
      It is also deleted when the run learned from someone who has since taken back their consent to the
      publication of the models: however long ago that was, so that a file prepared before is not published after.
      The samples made with it stay on this computer; audio already published with the model may stay, and nothing
      else made with it is published.
    A run says what it heard in training.json (in private/, or next to release/); one that does not counts as
    having heard everyone. erasures, withdrawn, taken (models_taken): {volunteer id: time}. down: see remove_release.
    """
    if not os.path.isdir(runs):
        return
    now = now or datetime.datetime.now(datetime.timezone.utc)
    for run in sorted(os.listdir(runs)):
        folder = os.path.join(runs, run)
        private = os.path.join(folder, "private")
        released = os.path.join(folder, "release", RELEASE_FILE)
        if not os.path.isdir(private) and not os.path.exists(released):
            continue
        started = run_started(folder)
        if started is None:
            print(f"!!! not checked {folder}: the folder name does not say when the run started; check it by hand")
            continue
        info = read_training_info(private) or read_training_info(folder)
        if os.path.isdir(private):
            if erasures and heard_since_deleted(info, erasures, started):
                delete_folder(private, "the run is older than an erasure, so its checkpoint may hold an erased voice")
            elif keep_days and now - started > datetime.timedelta(days=keep_days):
                delete_folder(private, f"a kept checkpoint holds a volunteer's voice and is deleted after {keep_days} days")
        remove_release(released, info, started, withdrawn, taken, erasures, down)


def released_files(runs, releases=()):
    """The released model files in a folder of quenya_tts.gcore runs, and in these release folders."""
    names = sorted(os.listdir(runs)) if runs and os.path.isdir(runs) else []
    folders = [os.path.join(runs, run, "release") for run in names] + [os.path.normpath(folder) for folder in releases]
    paths = [os.path.join(folder, RELEASE_FILE) for folder in folders]
    return [path for path in dict.fromkeys(paths) if os.path.exists(path)]


def models_to_take_down(tests, records):
    """The SHA-256 of the published models to which somebody took their yes back (model_tests.to_take_down)."""
    from quenya_tts import model_tests
    names = model_tests.to_take_down(tests, records)
    return {test.test.get("model_sha256") for test in tests if test.name in names}


def say_untested(paths):
    """
    Says which released model files did not pass both automatic checks as they are on the disk. That deletes nothing:
    the file may only need the check that its version of the tools did not have.
    """
    from quenya_tts.publish import automatic_checks_problem
    for path in paths:
        if os.path.exists(path):
            problem = automatic_checks_problem(os.path.dirname(path))
            if problem:
                print(f"!!! {path}: nobody may listen to this model, and it may not be published: {problem}")


def clean_up(bucket, output=None, runs=None, now=None, checkpoint_days=CHECKPOINT_DAYS, consents=None, download=True,
             releases=()):
    """
    Applies what has changed on the site to everything local, and says what is left to do (the lines that start
    with !!!): before any download, and by itself for the check command (download=False), which fetches no
    recording. It deletes the local copies, corpus, models and kept checkpoints that hold the voice of someone
    whose account was deleted, and the released model files that learned from someone who withdrew or took back
    their consent to the publication of models, or whose model test ended without everyone's yes. Before a download
    it also deletes the prepared corpus in any case, and the mark of the earlier download: both are made again.
    consents: read_consents(bucket), if the caller has them. releases: folders of releases kept outside `runs`
    (check_release). Returns {volunteer id: time of the erasure}.
    """
    from quenya_tts import model_tests
    now = now or datetime.datetime.now(datetime.timezone.utc)
    if download:
        os.makedirs(output, exist_ok=True)
    records = read_erasure_records(bucket)
    erasures = read_erasures(records)
    consents = read_consents(bucket) if consents is None else consents
    tests = model_tests.read_tests(bucket)
    for line in (unreadable_notices(records, now) + withdrawal_notices(records, now)
                 + models_notices(consents, now, records=records)
                 + model_tests.take_down_notices(tests, now, records)):
        print(f"!!! {line}")
    if output and os.path.isdir(output):
        remove_erased(output, erasures, now)
    if download:
        remove_prepared(erasures)
    else:
        remove_erased_corpus(erasures)
        remove_models(erasures)
    down = models_to_take_down(tests, records)
    if runs:
        remove_old_checkpoints(runs, erasures, withdrawals(records), now, checkpoint_days, models_taken(consents, records),
                               down)
    for folder in releases:
        check_release(folder, withdrawals(records), models_taken(consents, records), erasures, down)
    released = released_files(runs, releases)
    model_tests.remove_ended(tests, released, now)
    if not download:
        say_untested(released)
    # an earlier download's mark does not cover a new one
    gate = os.path.join(output, GATE_FILE) if output and download else None
    if gate and os.path.exists(gate):
        os.remove(gate)
    return erasures


def consent_problem(consent, rules, erased_at=None, now=None):
    """
    Returns None if the consent allows using the volunteer's recordings to train and test models, otherwise why not.
    It never says that a model may be published: that is asked in step 2, for each model. erased_at: when
    their account was deleted, if it was (UNKNOWN_TIME if its record does not say when). A consent from before
    that is what an interrupted erasure left behind (the site finishes it at its next daily clean-up); only one
    given after it is a new consent, and only if its time is one the site can have written: readable, and not
    after `now` (said).
    """
    if erased_at == UNKNOWN_TIME:
        return UNREADABLE_RECORD  # gone, and nothing says since when: no consent can be shown to be newer
    if not consent:
        return "their account was deleted" if erased_at else "no consent record"
    if erased_at:
        accepted_at = read_time(consent.get("accepted_at"))
        came_back = accepted_at != UNKNOWN_TIME and accepted_at > erased_at and (now is None or said(accepted_at, now))
        if not came_back:
            return "their account was deleted"
    if consent.get("licence") != "training-only":
        return "the licence is not training-only"
    version = consent.get("consent_version")
    if not isinstance(version, str) or not CONSENT_VERSION.fullmatch(version):
        return "their consent does not say which terms it was given to"
    minimum = rules.get("consent_minimum_version")
    # both are YYYY-MM-DD, so comparing the text compares the dates
    if minimum and version < minimum:
        return f"consent to the terms of {version}, older than {minimum}"
    accepted = consent.get("accepted")
    if not isinstance(accepted, dict) or accepted.get(CONSENT_STATEMENT) is not True:
        return f"they did not tick the consent to training and testing ({CONSENT_STATEMENT})"
    return None


def waiting_problem(recording, rules, now):
    """Returns None if the recording was accepted long enough ago to train on, otherwise why not."""
    try:
        reviewed = parse_time(recording["reviewed_at"])
    except (KeyError, TypeError, ValueError, AttributeError):
        return "no date of acceptance"
    if now - reviewed < datetime.timedelta(days=rules["recording_wait_days"]):
        return f"accepted less than {rules['recording_wait_days']} days ago"
    return None


def speaker_name(volunteer, recording_id):
    return f"v{volunteer[:8]}_{recording_id}"


def say_left_out(volunteer, reason):
    """Prints why a volunteer is left out. (What the maintainer has to look at has its own line with !!!.)"""
    print(f"left out volunteer {volunteer}: {reason}")


def volunteer_of(folder):
    """The volunteer id of a downloaded recording's folder (<output>/<volunteer>/<recording>)."""
    return os.path.basename(os.path.dirname(os.path.normpath(folder)))


def not_used(bucket, volunteer, series=None):
    """
    Why the recordings of someone whose consent stands are not used all the same, or None: their invitation to the
    site was ended, or this series of trainings (a model_tests.Series) does not include them. Print it only with a
    number of people, never with an id: it says what somebody did or did not answer.
    """
    if bucket.read_object(f"volunteers/{volunteer}/ended.json") is not None:
        return "their invitation to the site was ended"
    return series.problem(volunteer) if series else None


def download(bucket, output, for_training=False, runs=None, now=None, checkpoint_days=CHECKPOINT_DAYS, series=None):
    """
    Downloads every accepted recording's good lines that may be used. Returns [(folder, speaker, consent,
    recording, lines)]. for_training leaves out recordings still in their waiting time, and needs series: the
    model_tests.Series that says whose recordings, and which of them, this training may use.
    """
    if for_training and series is None:
        raise ValueError("a training needs a series that was announced")
    now = now or datetime.datetime.now(datetime.timezone.utc)
    consents = read_consents(bucket)
    erasures = clean_up(bucket, output, runs, now, checkpoint_days, consents)
    rules = read_rules(bucket)
    # the rules this download followed, for the steps after it, which do not read the storage
    write_json(os.path.join(output, "rules.json"), rules)
    left_out, waiting = {}, {}
    not_included = {}  # {volunteer: why}, of those among them whose reason is only said with a number

    def leave_out(volunteer, consent, erased_at):
        """Leaves this volunteer out if their recordings may not be used. Returns whether their consent is why."""
        reason = consent_problem(consent, rules, erased_at, now)
        if reason:
            say_left_out(volunteer, reason)
        else:
            not_included[volunteer] = not_used(bucket, volunteer, series)
        if reason or not_included[volunteer]:
            left_out[volunteer] = reason or not_included[volunteer]
        return bool(reason)

    for volunteer in sorted(consents):
        leave_out(volunteer, consents[volunteer], erasures.get(volunteer))
    downloaded = []
    deleted_at = {}  # of those who are fetched: when their account was deleted, if it was (they came back since)
    late = []  # the records of accounts deleted while this download ran

    def look_again(volunteer):
        """
        Reads a volunteer's record of a deletion and their consent once more, and leaves them out if their recordings
        may not be used any more. The site writes the record of a deletion first, and a consent from before it is
        over, also while the storage still holds it. Returns (consent, when their account was deleted, if it was).
        """
        record = bucket.read_object(f"erasures/{volunteer}.json")
        theirs = isinstance(record, dict) and record.get("volunteer") == volunteer
        erased_at = record_time(record) if theirs else erasures.get(volunteer)
        consent = read_consent(bucket, volunteer)
        if leave_out(volunteer, consent, erased_at) and theirs and erased_at != erasures.get(volunteer):
            late.append(record)
        return consent, erased_at

    for volunteer, recording_id in accepted_markers(bucket):
        if volunteer in left_out:
            continue
        if volunteer not in consents:
            continue  # accepted while this download was under way: the next one takes it
        if volunteer not in deleted_at:
            # right before their recordings are fetched: someone who left since this download began is left out
            consents[volunteer], erased_at = look_again(volunteer)
            if volunteer in left_out:
                continue
            deleted_at[volunteer] = erased_at
        if series and not series.uses(volunteer, recording_id):
            reason = "the model of the earlier test was not trained on it"
            waiting[reason] = waiting.get(reason, 0) + 1
            continue
        consent = consents[volunteer]
        recording = bucket.read_object(f"recordings/{volunteer}/{recording_id}/recording.json")
        if not isinstance(recording, dict):
            if recording is not None:
                print(f"!!! left out {volunteer}/{recording_id}: its recording.json is no JSON object. Look at it "
                      "in the storage")
            continue  # erased since, or not a recording as the site writes them
        if recording.get("status") != "accepted":
            continue  # not accepted any more
        if deleted_at[volunteer] is not None:
            # Of someone who came back after a deletion, only what they started since: the same rule as for the
            # local copies (remove_erased). The site deletes what is older before it takes a new consent, so
            # this is for a storage that holds what the site would not leave there.
            started = read_time(recording.get("created_at"))
            if not (said(started, now) and started > deleted_at[volunteer]):
                print(f"!!! left out {volunteer}/{recording_id}: it is from before the volunteer's account was "
                      "deleted, and still in the storage. Look at it there")
                continue
        if for_training:
            reason = waiting_problem(recording, rules, now)
            if reason:
                waiting[reason] = waiting.get(reason, 0) + 1
                continue
        marks = recording.get("review")
        marks = marks if isinstance(marks, dict) else {}
        # a line's id becomes a file name here
        odd = sorted(line for line in marks if not PLAIN_NAME.fullmatch(line))
        if odd:
            print(f"!!! left out {len(odd)} of the lines of {volunteer}/{recording_id}: {odd[0]!r} is not a line id")
        good = sorted(line for line, mark in marks.items()
                      if line not in odd and isinstance(mark, dict) and mark.get("status") == "good")
        folder = os.path.join(output, volunteer, recording_id)
        os.makedirs(folder, exist_ok=True)
        sizes = dict(bucket.keys(f"recordings/{volunteer}/{recording_id}/"))
        for line in good:
            remote = f"recordings/{volunteer}/{recording_id}/{line}.wav"
            local = os.path.join(folder, f"{line}.wav")
            if remote not in sizes:
                continue
            if not (os.path.exists(local) and os.path.getsize(local) == sizes[remote]):
                with open(local, "wb") as f:
                    f.write(bucket.read(remote))
        write_json(os.path.join(folder, "recording.json"), recording)
        downloaded.append((folder, speaker_name(volunteer, recording_id), consent, recording, good))
    for reason, count in sorted(waiting.items()):
        print(f"left out {count} recording{'s' if count != 1 else ''}: {reason}")
    # And once more when everything is fetched: someone who deleted their account, or took back a consent this
    # download needs, while their own recordings were being fetched is taken out again, so that the mark of
    # this download never lists them.
    for volunteer in sorted(deleted_at):
        look_again(volunteer)
    downloaded = [entry for entry in downloaded if volunteer_of(entry[0]) not in left_out]
    reasons = [reason for reason in not_included.values() if reason]
    for reason in sorted(set(reasons)):
        print(f"left out {reasons.count(reason)} volunteer{'s' if reasons.count(reason) != 1 else ''}: {reason}")
    # First the download folder and its list, which need nothing but this download: they hold exactly what may be
    # used, whatever happens below. (remove_unused would delete the copies of an account deleted meanwhile too;
    # remove_erased says what they are.)
    gone = read_erasures(late)
    remove_erased(output, gone, now)
    remove_unused(output, downloaded)
    write_volunteers(output, downloaded)
    if late:
        # what the start of this download did for every account deleted before it, for these too: what is left
        # to do is said first, then the models and checkpoints go. (`now` is when this download began: it is
        # taken to last less than the day that said() allows.)
        for line in unreadable_notices(late, now) + withdrawal_notices(late, now):
            print(f"!!! {line}")
        remove_models(gone)
        if runs:
            from quenya_tts import model_tests
            remove_old_checkpoints(runs, gone, withdrawals(late), now, checkpoint_days, models_taken({}, late),
                                   models_to_take_down(model_tests.read_tests(bucket), late))
    return downloaded


def write_volunteers(output, downloaded):
    """
    volunteers.tsv: one row per accepted recording, with how to credit the volunteer and how they share. It says
    nothing about publishing a model: no consent given before a model exists is a yes to that.
    """
    # the rows first: the earlier list is not touched before the new one is whole
    rows = [[os.path.relpath(folder, output), speaker, consent.get("credit_name") or "", consent.get("licence") or "",
             consent.get("consent_version") or "", recording.get("session", ""), len(good)]
            for folder, speaker, consent, recording, good in downloaded]
    with open(os.path.join(output, "volunteers.tsv"), "w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["folder", "speaker", "credit_name", "sharing", "consent_version", "session", "good_lines"])
        writer.writerows(rows)


def allowed_series(bucket, name, without_test, now):
    """
    (the model_tests.Series a training may use now, the seconds of accepted speech of all volunteers). Raises
    model_tests.Refused when no training may start: the rules of the site for every training (training_gate), or those
    of the series. Reads no recording.
    """
    from quenya_tts import model_tests
    total = sum(accepted_seconds(bucket).values())
    reason = training_gate(total, bucket.read_json("stats/milestones.json"), now)
    if reason:
        raise model_tests.Refused(reason)
    return model_tests.Series(bucket, name, now, without_test), total


def training_problem(bucket, name, without_test=None, no_release=False, now=None):
    """
    Why a training of this series would be refused right after its download, or None, as far as it can be known without
    fetching a recording: quenya_tts.gcore asks before it pays for a machine. Here only the people are counted; their
    shares of the speech are looked at after the download. no_release: for a test, which is for one volunteer only
    (quenya_tts.train --no-release). Names nobody.
    """
    from quenya_tts import model_tests
    from quenya_tts.publish import MINIMUM_VOLUNTEERS
    now = now or datetime.datetime.now(datetime.timezone.utc)
    try:
        series, _ = allowed_series(bucket, name, without_test, now)
    except model_tests.Refused as refused:
        return str(refused)
    rules, erasures = read_rules(bucket), read_erasures(read_erasure_records(bucket))
    included = sum(consent_problem(consent, rules, erasures.get(volunteer), now) is None
                   and not_used(bucket, volunteer, series) is None for volunteer, consent in read_consents(bucket).items())
    if included == 1 if no_release else included >= MINIMUM_VOLUNTEERS:
        return None
    return (f"the number of volunteers it could use is {included}, and " + (
        "a test without a release is for the maintainer alone" if no_release else
        f"a release needs at least {MINIMUM_VOLUNTEERS}"))


def downloaded_group_problem(output, repeats=False):
    """
    Why the volunteers in a download are too few for any training, or None. A single volunteer is allowed, for a test
    that is never released, but not when an earlier training is repeated: that is meant for a release.
    """
    from quenya_tts import publish
    try:
        seconds = publish.speech_seconds(output)
        if len(seconds) == 1 and not repeats:
            return None
        return publish.group_problem(seconds, publish.release_rules(output))
    except (OSError, EOFError, ValueError, wave.Error):
        return "it cannot be read how much speech each volunteer has in it"


def write_gate(output, now, accepted_seconds_total, downloaded=(), series=None):
    """
    The mark of a download that passed the training gate, with the recordings it may train on (their speaker
    names) and the full ids of the volunteers who made them: quenya_tts.train notes both in the model's
    training.json, and quenya_tts.publish refuses a model that learned from other recordings than the download it
    is given. The ids say who is to be asked in step 2: keep this file private. series: the model_tests.Series
    it was made for; quenya_tts.train refuses a mark without one. Returns its path, for prepare_corpus --gate.
    """
    path = os.path.abspath(os.path.join(output, GATE_FILE))
    named = {"series": series.name, "series_starts_at": series.record["starts_at"]} if series else {}
    write_json(path, {**named, "at": now.isoformat(), "accepted_minutes": round(accepted_seconds_total / 60, 1),
                      "recordings": sorted(speaker for _, speaker, *_ in downloaded),
                      "volunteer_ids": sorted({volunteer_of(folder) for folder, *_ in downloaded})})
    return path


def references(args):
    """
    The readings behind the site's Listen button, for one session, in two steps that never share a process.
    Without --upload it makes the readings that are not in the output folder yet: that loads the reader (Toucan,
    its packages and its model files), and is refused where the storage's keys are set. The readings are made only
    with a published model: the pretrained model, never a model this project trained. With --upload
    it sends the readings that are there to the storage: that needs the storage settings, and loads no reader.
    Returns what went wrong, or None.
    """
    from quenya_tts.record import session_lines

    lines = session_lines(args.script, args.session)
    paths = {line_id: os.path.join(args.output, f"{line_id}.wav") for line_id, _, _ in lines}
    missing = [line_id for line_id, path in paths.items() if not os.path.exists(path)]
    if args.upload:
        if missing:
            return (f"{len(missing)} of the {len(lines)} readings of session {args.session} are not in "
                    f"{args.output} (the first is {missing[0]}). Make them first, without --upload, where the "
                    "storage settings cannot be read: --upload makes no reading and loads no speech model.")
        bucket = Bucket.from_environment(args.bucket)
        for line_id, text, _ in lines:
            with open(paths[line_id], "rb") as f:
                bucket.write(f"reference/{line_id}.wav", f.read(), "audio/wav")
            print(f"uploaded {line_id}: {text}")
        return None
    held = toucan.storage_secrets_set()
    if held:
        return (f"{' and '.join(held)} {'is' if len(held) == 1 else 'are'} set in this shell. The readings are "
                "made without the storage settings, in another shell, as another user or on another computer, "
                "and uploaded afterwards with --upload.")
    os.makedirs(args.output, exist_ok=True)
    if not missing:
        print(f"Every reading of session {args.session} is in {args.output} already: nothing to make. To make "
              "them again, use a new folder.")
        return None
    from quenya_tts.read import load_reader, synthesize
    from quenya_tts.watermark import write_generated
    tts, phonemize = load_reader(model=None, device=args.device)  # the pretrained model only
    for line_id, text, _ in lines:
        if line_id in missing:
            samples, sr = synthesize(tts, phonemize(text))
            write_generated(paths[line_id], samples, sr)
            print(f"{line_id}: {text}")
    return None


def main():
    parser = argparse.ArgumentParser(description="Download accepted volunteer recordings, look at what has changed "
                                                 "on the site without downloading, or upload reference readings.")
    parser.add_argument("--bucket", default=os.environ.get("STORAGE_BUCKET", BUCKET))
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("download", help="download the accepted recordings")
    get.add_argument("-o", "--output", required=True, help="download folder, kept between runs")
    get.add_argument("--for-training", action="store_true",
                     help="refuse unless training is allowed now, and leave out recordings still in their waiting time "
                          "and everyone who left the series, got no notice in time or is paused. Needs --series")
    get.add_argument("--series", metavar="NAME",
                     help="with --for-training: the series of trainings that was announced to the volunteers "
                          "(quenya_tts.model_tests announce). Refused before its first day")
    get.add_argument("--without-test", metavar="TEST",
                     help="with --series: repeat the training of this model test, with the same recordings but without "
                          "everyone who said no, took their yes back or let their own time run out")
    get.add_argument("--runs", help="folder of quenya_tts.gcore runs: delete kept checkpoints and released models "
                                    "that may hold the voice of someone who has left since")
    get.add_argument("--checkpoint-days", type=int, default=CHECKPOINT_DAYS,
                     help="with --runs: delete kept checkpoints of runs older than this many days (0: keep them)")
    get.add_argument("--script", default=SCRIPT_TSV)
    look = commands.add_parser("check", help="fetch no recording: say who has left or taken a consent back (the "
                                             "lines that start with !!!), and delete what is local and may no "
                                             "longer be kept. Run it right before you publish anything")
    look.add_argument("-o", "--output", help="the download folder, if this computer has one: copies of volunteers "
                                             "whose account was deleted are deleted from it")
    look.add_argument("--runs", help="folder of quenya_tts.gcore runs, as for download")
    look.add_argument("--release", action="append", default=[], metavar="FOLDER",
                      help="a release kept anywhere else (the folder with quenya_tts.pt and voice.json): its model "
                           "file is judged like those in --runs, from the day its recordings were fetched. Can be "
                           "given more than once")
    look.add_argument("--checkpoint-days", type=int, default=CHECKPOINT_DAYS, help="as for download")
    ref = commands.add_parser("references", help="read a session with the TTS, for the site's Listen button: "
                                                 "first make the readings, then upload them with --upload. They "
                                                 "are made only with a published model: the pretrained model, "
                                                 "never a model this project trained")
    ref.add_argument("--session", type=int, required=True)
    ref.add_argument("-o", "--output", required=True, help="the folder of the readings")
    ref.add_argument("--upload", action="store_true",
                     help="upload the readings that are in the folder, whatever made them (it makes none, and needs "
                          "the storage settings): keep only what the command made there")
    ref.add_argument("--script", default=SCRIPT_TSV)
    ref.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "download":
        if args.for_training and not args.series:
            parser.error("--for-training needs --series: no training starts before the volunteers got a notice")
        if not args.for_training and (args.series or args.without_test):
            parser.error("--series and --without-test go with --for-training")

    if args.command == "references":
        problem = references(args)
        if problem:
            parser.exit(1, f"{problem}\n")
        return
    bucket = Bucket.from_environment(args.bucket)
    now = datetime.datetime.now(datetime.timezone.utc)
    if args.command == "check":
        clean_up(bucket, args.output, args.runs, now, args.checkpoint_days, download=False, releases=args.release)
        if not args.runs and not args.release:
            print("No released model file was looked at: give --runs, or --release, for the folders that hold some.")
        print("Checked: no recording was fetched. Every line above that starts with !!! is something left to do.")
        return
    series = gate = None
    if args.for_training:
        from quenya_tts.model_tests import Refused
        try:
            series, total = allowed_series(bucket, args.series, args.without_test, now)
        except Exception as err:
            # the erasures apply even when training must wait, or when it cannot be read whether it must
            clean_up(bucket, args.output, args.runs, now, args.checkpoint_days)
            if isinstance(err, Refused):
                parser.exit(1, f"Training is not allowed yet: {err}.\n")
            raise
    downloaded = download(bucket, args.output, args.for_training, args.runs, now, args.checkpoint_days, series)
    if args.for_training:
        problem = downloaded_group_problem(args.output, bool(args.without_test))
        if problem:
            # without the mark of the gate nothing can be trained on this download
            parser.exit(1, f"No training is allowed on this download: {problem}. Delete the recordings in {args.output} "
                           "if you do not need them.\n")
        try:
            series.check_not_over()  # another series can have been announced while this one was fetched
        except Refused as refused:
            parser.exit(1, f"No training is allowed on this download: {refused}. Delete the recordings in {args.output}.\n")
        gate = write_gate(args.output, now, total, downloaded, series)
    for command in prepare_commands(downloaded, args.script, gate):
        print(command)
    print(f"{len(downloaded)} accepted recordings in {args.output} (credits: volunteers.tsv)")


def prepare_commands(downloaded, script, gate=None):
    """The prepare_corpus call for each downloaded recording, with the mark of the gate when it passed."""
    commands = []
    for folder, speaker, _, _, _ in downloaded:
        command = ["python", "-m", "quenya_tts.prepare_corpus", "--audio", str(folder), "--script", str(script),
                   "--speaker", str(speaker), "--name", VOLUNTEERS]
        if gate:
            command += ["--gate", str(gate)]
        # quoted, so that the printed command is safe to run whatever the names in the bucket
        commands.append(shlex.join(command))
    return commands

if __name__ == "__main__":
    main()
