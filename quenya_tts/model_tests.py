"""
What a training and a publication need to know from the volunteers, on the side of the tools. The recording site
(https://github.com/brunopacheco1/quenya-voices) writes to the people, and this module announces a series of trainings,
opens the model tests, reads what people said and works out what it allows. It needs the storage settings (see
quenya_tts.volunteers) and only the packages of requirements-fetch.txt, and it loads no speech model.

There are two consents: step 1, before recording, to train and test (quenya_tts.volunteers reads it), and step 2, a yes to
one exact model before it is published. The notice before a training is not a third one. It is information, and a way to
leave one's recordings out of one series.

The notice, before a new series of trainings. The site e-mails everyone with accepted recordings about 14 days before the
first training. They do not have to do anything. Whoever leaves their recordings out is not used in that series: an "out"
counts whenever it was given, for every training that has not fetched its recordings yet, and can be undone until the day
the first training can start. Whoever got no notice at least 7 days before that day is not used either, and neither is
anyone whose recordings are paused (is_paused). A notice does not last for ever either: no training starts later than
START_WITHIN_DAYS after that day. A series is one training and, if its model is not published, the trainings that repeat
it with fewer people:

    python -m quenya_tts.model_tests announce --series 2027-a     # the first training can start training_notice_days later
    python -m quenya_tts.model_tests announce --series 2027-b --replace     # ends the one before, without a published model
    python -m quenya_tts.model_tests announced --series 2027-a    # how many got the notice, left, or are paused

There is only one series at a time: the one announced last (why_over). Every other one is over, here and on the site
(src/trainings.js), and its record says so (ended_at): it does not come back when that of the newer one is lost. So "announce" refuses while a model test is open, and while no model of the last series was published,
unless --replace says that this series ends now.

The model test (step 2 of the consent), before a model is published. Everyone whose recordings trained it hears it on
the site and says yes or no to that exact file. All must say yes, or it is not published:

    python -m quenya_tts.model_tests open --release ~/quenya-runs/<run>/release --series 2027-a
    python -m quenya_tts.model_tests list                                 # the tests that are open now
    python -m quenya_tts.model_tests status --test 2027-a-1a2b3c4d
    python -m quenya_tts.model_tests may-publish --release ~/quenya-runs/<run>/release    # exit code 1 unless all holds
    python -m quenya_tts.model_tests published --test 2027-a-1a2b3c4d     # right after you published it
    python -m quenya_tts.model_tests close --test 2027-a-1a2b3c4d         # to end a test, or after a take-down

A no, a yes taken back or someone's silence does not end a test early: everyone can listen, answer and change their answer
until their own time is over. The site ends it at its daily step once nobody has time left, and "close" waits for that too,
unless the model must go for another reason (--early). Only a deleted account or an ended invitation ends it at once.

"open" needs a release that passed both automatic checks, and the private training.json of its run one folder above it,
which says whose recordings trained it. It gives the test its name: the series and the start of the file's SHA-256.
"may-publish" reads everything afresh, from the storage and from the disk: run it right before a publication, never
from memory. What it cannot see is in README.md, under "What is published, and when".

If a model is not published, the training can be repeated without those who said no, took a yes back, are gone, or let
their own time run out without an answer. Whoever still had time when the test was closed (somebody else had deleted their
account, say) did not fail to answer: they stay in. No new notice is needed, nobody and nothing new comes in
(quenya_tts.volunteers download --series 2027-a --without-test <test>), and everybody who is in is asked again about the
new model.

What is stored, encrypted like everything of the site, with one writer for each object:

    trainings/<series>.json                              here: {series, opened_at, starts_at}, and ended_at once another
                                                         series was announced
    volunteers/<v>/trainings/<series>/<stamp>.json       the site: {choice: "out" | "in", at, wording}
    volunteers/<v>/trainings/<series>/mails.json         the site: {notified_at}
    model-tests/<test>.json                              here: {test, series, model_sha256, opened_at, volunteers: how
                                                         many, seconds, results, voice_sha256: that of the release's
                                                         voice.json}. It names nobody
    model-tests/<test>-published.json, <test>-closed.json     here: {at}
    volunteers/<v>/model-tests/<test>/invited.json       here: {test, series, model_sha256, opened_at, recordings: the
                                                         recordings of this person that trained the model}
    volunteers/<v>/model-tests/<test>/heard.json, mails.json, answers/<stamp>.json      the site

What is stored for one person is filled up to one size before it is encrypted, with a field "pad" that nothing here
reads: otherwise its size would show whoever sees a list of the storage what somebody answered, or how much they
recorded (padded here, writePadded in the site's src/storage.js).

The outcome of a test is never stored: it is worked out from these every time (verdict), here and on the site
(src/model-tests.js). Both test suites run the same cases (tests/model-test-cases.json). Whatever is missing, unclear or
cannot be read never gives a yes, here also to a training. Nothing here prints a volunteer's id or name, or what one
of them answered: only numbers.
"""

import argparse
import datetime
import json
import os
import re

from quenya_tts import volunteers

# The name of a series or a test is part of an object's name. The site takes the same ones.
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
SHA256 = re.compile(r"[0-9a-f]{64}")
HASH_IN_NAME = 8  # characters of the model file's SHA-256 in the name of its test
SERIES_LENGTH = 80 - 1 - HASH_IN_NAME  # so that <series>-<hash> is a name too
# How long people have to answer, when the site has not written it (model_test_days in its site.json)
TEST_DAYS = 30
# What the site's texts promise: about how long before the first training of a series the notice leaves, and how long
# before it somebody must have got it to be used (training_notice_days and training_notice_minimum_days in its site.json)
NOTICE_DAYS = 14
NOTICE_MINIMUM_DAYS = 7
# How long a notice holds: a training starts at most this long after the first day of its series, and a repeated one after
# the end of the last model test of the series. Later, people may not remember the notice: it takes a new series
START_WITHIN_DAYS = 60
# What is stored for one person is as long as this, in bytes, or as a multiple of it. The same as on the site
PADDED_TO = 4096
# A recording's speaker name in training.json: "v", the first 8 characters of its volunteer's id, "_", its own id
SPEAKER = re.compile(r"v([0-9a-f]{8})_([A-Za-z0-9_-]{1,64})")


class Refused(Exception):
    """Why something is not done, as a text that names nobody."""


# ---- Times and answers ----

def time_of(text):
    """A time from a record, or None when it is missing or not readable."""
    try:
        return volunteers.parse_time(text)
    except (TypeError, ValueError, AttributeError):
        return None


def stamp(moment):
    return moment.astimezone(datetime.timezone.utc).isoformat(timespec="milliseconds")


def is_after(erasure, text):
    """
    Whether something with this time is from after the deletion that this record stands for: true also without a
    record. A time that is missing or cannot be read is not after anything. (isAfter in the site's src/erasures.js)
    """
    if erasure is None:
        return True
    at, ended = time_of(text), time_of(erasure.get("written_at") or erasure.get("erased_at"))
    return at is not None and ended is not None and at > ended


def newest_answer(answers, yes, field="answer"):
    """
    The newest of these answers, or None (field: where a record says it). One without a readable time counts as the
    newest of all, and of two with the same time the one that is not `yes`: when in doubt, it is not a yes.
    """
    def when(record):
        return time_of(record.get("at")) or volunteers.UNKNOWN_TIME
    best = None
    for record in answers:
        if best is None or when(record) > when(best) or (when(record) == when(best) and best.get(field) == yes):
            best = record
    return best


# ---- The outcome of a model test ----

def counted(record, person, test):
    """What an answer says to this model: "yes" only for this very file and in time, "no", or None: nothing."""
    if record is None:
        return None
    if record.get("answer") != "yes":
        return "no"
    at, closes = time_of(record.get("at")), closes_at(person)
    in_time = at is not None and not (closes is not None and at >= closes)  # the days may not have started yet
    same = record.get("model_sha256") == test.get("model_sha256") == person["invited"].get("model_sha256")
    return "yes" if same and in_time else None


def said(person, test):
    return counted(newest_answer(person["answers"], "yes"), person, test)


def closes_at(person):
    return time_of((person["mails"] or {}).get("closes_at"))


def time_over(person, now):
    closes = closes_at(person)
    return closes is not None and closes <= now


def ran_out(person, closed_at):
    """
    Whether this person's own time was over when the test was closed. Someone who was never asked had no time yet.
    Someone who was asked, but whose record does not say until when, counts as having had all of it.
    """
    mails = person["mails"] or {}
    if mails.get("opened_at") is None and mails.get("closes_at") is None:
        return False
    return closes_at(person) is None or time_over(person, closed_at)


def taken_back_at(answers):
    """
    Since when the newest of these answers is no yes: the time of the first answer after the last yes, because a later
    choice (to keep the recordings, say) does not move that day. None when the newest is a yes, or there is no answer.
    UNKNOWN_TIME when a time is not readable.
    """
    times = [(volunteers.read_time(record.get("at")), record.get("answer") == "yes") for record in answers]
    # a yes without a readable time counts for nothing
    last_yes = max((at for at, yes in times if yes and at != volunteers.UNKNOWN_TIME), default=None)
    since = [at for at, yes in times if not yes and (last_yes is None or at >= last_yes)]
    return volunteers.UNKNOWN_TIME if volunteers.UNKNOWN_TIME in since else min(since, default=None)


def is_gone(person):
    """
    Whether no yes of this person can count any more: their account was deleted (also when they came back since), or
    their invitation to the site was ended.
    """
    erasure = person["erasure"]
    return (person["consent"] is None or person["ended"] is not None
            or not is_after(erasure, person["consent"].get("accepted_at"))
            or not is_after(erasure, person["invited"].get("opened_at")))


def is_stopped(test, closed, people):
    """
    Whether a test is over whatever people answer: it was closed here, the site had begun to tell people so, or
    someone in it is gone (a deletion takes the person's invitation with it, so that fewer are found).
    """
    count = test.get("volunteers")
    return (closed is not None or any((person["mails"] or {}).get("closed_at") for person in people)
            or (isinstance(count, (int, float)) and len(people) < count) or any(map(is_gone, people)))


def verdict(test, closed, people, now):
    """
    The outcome of a test: "yes" (its model may be published), "no" (it may not) or "open". While the test is not over,
    a "no" can still change (ModelTest.stopped). The same as verdict in the site's src/model-tests.js. test: the record
    of the test; closed: that of its end, or None; people: whoever has an invited.json, as [{consent, erasure, ended,
    invited, mails, answers}], each as stored or None.
    """
    if is_stopped(test, closed, people):
        return "no"
    answers = [said(person, test) for person in people]
    if "no" in answers:
        return "no"
    if any(answer != "yes" and time_over(person, now) for person, answer in zip(people, answers)):
        return "no"
    complete = (is_count(test.get("volunteers")) and len(people) == test["volunteers"]
                and is_sha256(test.get("model_sha256")))
    return "yes" if complete and all(answer == "yes" and time_over(person, now)
                                     for person, answer in zip(people, answers)) else "open"


def is_count(value):
    # not isinstance: true is an int in Python. 5.0 is a whole number for the site too
    return (type(value) is int or (type(value) is float and value.is_integer())) and value > 0


def is_sha256(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


# ---- What is stored ----

def read(bucket, key):
    """A JSON object of the storage, or None when there is none. Raises Refused for anything else under that name."""
    value = bucket.read_object(key)
    if value is None or isinstance(value, dict):
        return value
    raise Refused("an object in the storage that this depends on is no JSON object")  # its name can hold an id


def put(bucket, key, value):
    bucket.write(key, json.dumps(value, indent=2).encode(), "application/json")


def padded(values):
    """
    These JSON objects as bytes, all of one length: the smallest multiple of PADDED_TO that the longest one fits in. For
    what is written about several people at once, so that no size says anything about one of them.
    """
    def filled(value, length):
        return json.dumps({**value, "pad": " " * length}, indent=2).encode()
    lengths = [len(filled(value, 0)) for value in values]
    size = -(-max(lengths, default=0) // PADDED_TO) * PADDED_TO
    return [filled(value, size - length) for value, length in zip(values, lengths)]


class ModelTest:
    """A model test as it is stored: its own records, and everything about the people in it."""

    def __init__(self, name, test, published, closed, people):
        self.name, self.test, self.published, self.closed, self.people = name, test, published, closed, people

    def verdict(self, now):
        return verdict(self.test, self.closed, self.people, now)

    def stopped(self):
        """
        Whether it is over for good. A "no" by itself is not: until the test is closed, whoever said it can still change
        it in their own time, and the site can still give days back that were lost on its side.
        """
        return is_stopped(self.test, self.closed, self.people)

    def closed_at(self, now):
        """
        When a test that is over was closed: the earliest time that says so, here or on the site. `now` when none does
        (someone in it is gone, and the site has not closed it yet).
        """
        said = [(self.closed or {}).get("at"), *((person["mails"] or {}).get("closed_at") for person in self.people)]
        return min([now, *map(volunteers.read_time, said)])  # what cannot be read is later than everything

    def time_left(self, now, days):
        """
        Until when those who still have time have it, whatever they answered: their own time, or `days` from the opening of
        the test for whoever has none that can be read (they were never asked, say). Nobody has more than twice as many
        days from the opening. So neither an address that fails nor a time that cannot be read keeps a test open for ever.
        The site's daily step waits in the same way (LONGEST_MS in its src/model-tests.js).
        """
        opened = time_of(self.test.get("opened_at"))
        if opened is None:
            return [end for end in map(closes_at, self.people) if end is not None and end > now]
        latest, longest = (opened + datetime.timedelta(days=times * days) for times in (1, 2))
        ends = [min(closes_at(person) or latest, longest) for person in self.people]
        return [end for end in ends if end > now]

    def problem(self):
        """Why no yes can count under this record, or None: as isUsable in the site's src/model-tests.js."""
        test, results = self.test, self.test.get("results")
        whole = (test.get("test") == self.name and is_sha256(test.get("model_sha256")) and time_of(test.get("opened_at"))
                 and is_count(test.get("volunteers")) and isinstance(results, dict) and results and says_passed(results))
        return None if whole else f"the record of the model test {self.name} is not complete"


def says_passed(results):
    """Whether nothing in the results of a record says that the model did not pass."""
    if isinstance(results, list):
        return all(map(says_passed, results))
    if not isinstance(results, dict):
        return True
    return all(value is True if name == "passed" else says_passed(value) for name, value in results.items())


def test_names(bucket):
    """The names of all model tests."""
    names = [key[len("model-tests/"):-len(".json")] for key, _ in bucket.keys("model-tests/") if key.endswith(".json")]
    return sorted(name for name in names if "/" not in name and not name.endswith(("-published", "-closed")))


def tests_with(bucket, field, value):
    """The names of the model tests whose own record says this."""
    return [name for name in test_names(bucket) if (read(bucket, f"model-tests/{name}.json") or {}).get(field) == value]


def invitations(bucket):
    """{name of a test: the volunteers with an invited.json for it}. The record of a test itself holds no ids."""
    found = {}
    for key, _ in bucket.keys("volunteers/"):
        parts = key.split("/")
        if len(parts) == 5 and parts[2] == "model-tests" and parts[4] == "invited.json":
            found.setdefault(parts[3], []).append(parts[1])
    return found


def read_person(bucket, volunteer, name):
    """Everything stored about one person in a test, as verdict takes it, or None when they are not invited to it."""
    place = f"volunteers/{volunteer}/model-tests/{name}/"
    invited = read(bucket, f"{place}invited.json")
    if invited is None:
        return None
    answers = [read(bucket, key) for key, _ in bucket.keys(f"{place}answers/")]
    return {"volunteer": volunteer, "invited": invited, "answers": [record for record in answers if record is not None],
            "heard": read(bucket, f"{place}heard.json"), "mails": read(bucket, f"{place}mails.json"),
            **read_account(bucket, volunteer)}


def read_account(bucket, volunteer):
    """What says whether a person can still say yes to anything."""
    return {"erasure": read(bucket, f"erasures/{volunteer}.json"),
            "ended": read(bucket, f"volunteers/{volunteer}/ended.json"),
            "consent": read(bucket, f"volunteers/{volunteer}/consent.json")}


def read_test(bucket, name, invited=None):
    """The model test of this name. invited: invitations(bucket), when many are read. Raises Refused without one."""
    test = read(bucket, f"model-tests/{name}.json") if NAME.fullmatch(name) else None
    if test is None or name.endswith(("-published", "-closed")):
        raise Refused(f"there is no model test {name!r}")
    published, closed = (read(bucket, f"model-tests/{name}-{end}.json") for end in ("published", "closed"))
    people = [read_person(bucket, volunteer, name)
              for volunteer in (invitations(bucket) if invited is None else invited).get(name, [])]
    return ModelTest(name, test, published, closed, [person for person in people if person is not None])


# ---- The notice before a series, and who a training may use ----

def read_series(bucket, series):
    """The record of a series of trainings. Raises Refused when there is none, or it is unclear."""
    if not isinstance(series, str) or not NAME.fullmatch(series):
        raise Refused(f"{series!r} is not the name of a series: use letters, digits, dots, hyphens and underscores")
    record = read(bucket, f"trainings/{series}.json")
    if record is None:
        raise Refused(f"no series {series!r} was announced: announce it first (python -m quenya_tts.model_tests "
                      f"announce --series {series})")
    opened, starts = time_of(record.get("opened_at")), time_of(record.get("starts_at"))
    if record.get("series") != series or opened is None or starts is None or not opened < starts:
        raise Refused(f"the record of the series {series} is not complete")
    return record


def newest_series(bucket):
    """
    The record of the series that was announced last, or None. There is only one series at a time, so every other one is
    over. Raises Refused when the record of any series is unclear: it could be the last one.
    """
    records = []
    for key, _ in bucket.keys("trainings/"):
        try:
            records.append(read_series(bucket, key[len("trainings/"):-len(".json")]))
        except Refused as refused:
            raise Refused(f"{key} in the storage cannot be used ({refused}), so it is unknown which series is the last one. "
                          "Look at it and delete it, and then announce a new series") from None
    return max(records, key=lambda record: (time_of(record["opened_at"]), record["series"]), default=None)


def why_over(bucket, record):
    """Why no training of the series of this record starts any more, because of another series, or None."""
    last = newest_series(bucket)["series"]
    if last != record["series"]:
        return f"the series {last} was announced after it, and there is only one at a time"
    if "ended_at" in record:
        return (f"another one was announced on {record['ended_at']}, and there is only one at a time. The record of that one is "
                "gone: announce a new series")
    return None


def start_by(record, closed=()):
    """Until when a training of the series of this record can start. closed: when its model tests were closed."""
    return max([time_of(record["starts_at"]), *closed]) + datetime.timedelta(days=START_WITHIN_DAYS)


def has_left(bucket, volunteer, record, erasure, trained_at=None):
    """
    Whether this person left their recordings out of the series of this record: their newest choice is not "in". An
    "in" only undoes an "out", and only until the day the first training can start; an "out" counts whenever it was given.
    No choice from before a deletion of their account counts (erasure: its record, or None), and a choice without a
    readable time is an "out". trained_at: for a model that is trained already, when its recordings were fetched. What
    was chosen after that is not looked at: the model test asks about the model.
    """
    place, starts = f"volunteers/{volunteer}/trainings/{record['series']}/", time_of(record["starts_at"])
    choices = []
    for key, _ in bucket.keys(place):
        choice = read(bucket, key) if key != f"{place}mails.json" else None
        if choice is None:
            continue
        at = time_of(choice.get("at"))
        if at is None:
            choices.append({"choice": "out"})
        elif (is_after(erasure, choice["at"]) and not (trained_at is not None and at > trained_at)
                and not (choice.get("choice") == "in" and at >= starts)):
            choices.append(choice)
    newest = newest_answer(choices, "in", "choice")
    return newest is not None and newest.get("choice") != "in"


def notified_in_time(bucket, volunteer, record, erasure):
    """Whether the site noted that the notice about this series reached this person early enough, in this account."""
    at = (read(bucket, f"volunteers/{volunteer}/trainings/{record['series']}/mails.json") or {}).get("notified_at")
    latest = time_of(record["starts_at"]) - datetime.timedelta(days=NOTICE_MINIMUM_DAYS)
    return is_after(erasure, at) and volunteers.read_time(at) <= latest


def is_paused(bucket, volunteer, erasure, now):
    """
    Whether this person's recordings are paused at this moment: they let their own time run out in a model test, of any
    series, and have not said since that their recordings can be used. They say it with "Use my recordings again" on the
    site, or by choosing to keep the recordings for later models after a no or a yes taken back. Both are stored as an
    answer with "keep": true. What they say about a model itself ends no pause, a yes included. The same rule as pauseOf
    in the site's src/answers.js (both run tests/pause-cases.json), and stricter where a record is missing or unclear: a
    test that nothing says the end of counts as closed now, because the site notes the end only once nobody in it has time
    left (until then it sends such a person no notice of a new series either, isSilentSoFar in its src/trainings.js); someone
    whose record does not say until when they had time counts as having had all of it; and an answer without a readable
    time counts as none. erasure: as in has_left.
    """
    place = f"volunteers/{volunteer}/model-tests/"
    silent, allowed = [], []
    for name in sorted({key[len(place):].split("/")[0] for key, _ in bucket.keys(place)}):
        answers = [read(bucket, key) or {} for key, _ in bucket.keys(f"{place}{name}/answers/")]
        answers = [(time_of(record.get("at")), record) for record in answers if is_after(erasure, record.get("at"))]
        answers = [(at, record) for at, record in answers if at is not None and at <= now]
        allowed += [at for at, record in answers if record.get("keep") is True and record.get("answer") != "yes"]
        mails = read(bucket, f"{place}{name}/mails.json") or {}
        ends = [mails.get("closed_at")]
        if read(bucket, f"{place}{name}/invited.json") is not None:
            ends.append((read(bucket, f"model-tests/{name}-closed.json") or {}).get("at"))
        elif volunteers.read_time(ends[0]) > now:
            continue  # a restore on the site takes the invitation away: since then they could not answer any more
        end = min(now, *map(volunteers.read_time, ends))
        if not answers and is_after(erasure, mails.get("opened_at")) and ran_out({"mails": mails}, end):
            silent.append(end)
    return bool(silent) and not (allowed and max(allowed) > max(silent))


# Why somebody's recordings are not used in a series. Only ever printed with a number of people
NOT_IN_SERIES = {
    "left": "they left their recordings out of the series {name}",
    "paused": "their recordings are paused: they did not answer in a model test in their time, and since then have not "
              "said that we can use them",
    "no notice": f"they got no notice about the series {{name}} at least {NOTICE_MINIMUM_DAYS} days before its first day"}


def why_not(bucket, volunteer, record, now, trained_at=None):
    """
    Which of NOT_IN_SERIES keeps this person's recordings out of the series of this record, or None. now: when the
    recordings are fetched. trained_at: for a model that is trained already, when they were (has_left).
    """
    erasure = read(bucket, f"erasures/{volunteer}.json")
    if has_left(bucket, volunteer, record, erasure, trained_at):
        return "left"
    if is_paused(bucket, volunteer, erasure, now if trained_at is None else trained_at):
        return "paused"
    return None if notified_in_time(bucket, volunteer, record, erasure) else "no notice"


class Series:
    """
    Whose recordings a training of this series may use: those who got the notice in time, did not leave their recordings
    out, and whose recordings are not paused. When the series had a model test before, whoever said no in it, took a yes
    back, is gone, or let their own time run out is left out too. Raises Refused when no training may start:
    - the first day of the series has not come yet, or it was never announced;
    - another series was announced after it: there is only one at a time;
    - its notice is too old (START_WITHIN_DAYS);
    - a model of the series was published: what comes after it is a new series, with a new notice;
    - a model test of the series is not over yet;
    - there was one, and without_test does not say which training is repeated.
    without_test: the test of that training. Then only the recordings that trained its model count.
    """

    def __init__(self, bucket, name, now, without_test=None, repeats=True):
        """repeats: False to look at a series without training on it (open_test), which needs no without_test."""
        self.bucket, self.record, self.name, self.now = bucket, read_series(bucket, name), name, now
        self.check_not_over()
        if not time_of(self.record["starts_at"]) <= now:
            raise Refused(f"the first training of the series {name} can start on {self.record['starts_at']}, as the notice "
                          "to the volunteers says")
        invited = invitations(bucket)
        self.tests = {test: read_test(bucket, test, invited) for test in tests_with(bucket, "series", name)}
        for test in self.tests.values():
            if test.published is not None:
                raise Refused(f"a model of the series {name} was published: the next training is a new series, with "
                              "a new notice")
            if not test.stopped():
                raise Refused(f"everyone said yes to the model of the test {test.name}" if test.verdict(now) == "yes" else
                              f"the model test {test.name} of this series is not over yet. The site ends it at its daily "
                              "step, once nobody in it has time left")
        # when each was closed: whoever still had time then did not fail to answer
        self.closed_at = {test.name: test.closed_at(now) for test in self.tests.values()}
        if without_test is not None and without_test not in self.tests:
            raise Refused(f"there is no model test {without_test!r} in the series {name}")
        if repeats and self.tests and without_test is None:
            raise Refused(f"the series {name} had a model test already, so a training can only repeat an earlier one "
                          "with fewer people: say which test, with --without-test. The tests of this series: "
                          f"{', '.join(sorted(self.tests))}")
        if repeats:
            latest = start_by(self.record, self.closed_at.values())
            if now > latest:
                raise Refused(f"the notice about the series {name} is too old: a training of it could start until "
                              f"{stamp(latest)}. Announce a new series, with --replace")
        # {volunteer id: the ids of their recordings}, when a training is repeated
        self.repeated = None if without_test is None else self._recordings(self.tests[without_test])

    def check_not_over(self):
        """Raises Refused when another series was announced, also since this one was looked at."""
        reason = why_over(self.bucket, read_series(self.bucket, self.name))
        if reason:
            raise Refused(f"the series {self.name} is over: {reason}")

    @staticmethod
    def _recordings(test):
        found = {}
        for person in test.people:
            names = person["invited"].get("recordings")
            if not isinstance(names, list) or not names or not all(
                    isinstance(name, str) and volunteers.PLAIN_NAME.fullmatch(name) for name in names):
                raise Refused(f"the invitations to the model test {test.name} do not say which recordings trained its "
                              "model, so that training cannot be repeated: announce a new series, with --replace")
            found[person["volunteer"]] = set(names)
        return found

    def problem(self, volunteer, trained_at=None):
        """
        Why this person's recordings may not be used, or None. Reads what they said afresh. Never print it with an id.
        trained_at: for a model that is trained already (why_not).
        """
        try:
            if self.repeated is not None and volunteer not in self.repeated:
                return "their recordings did not train the model of that test"
            for test in self.tests.values():
                person = read_person(self.bucket, volunteer, test.name)
                answer = None if person is None else said(person, test.test)
                if person is not None and (is_gone(person) or answer == "no" or (
                        answer is None and ran_out(person, self.closed_at[test.name]))):
                    return "they said no in a model test of this series, or did not answer in their time"
            reason = why_not(self.bucket, volunteer, self.record, self.now, trained_at)
        except Refused:
            return "what they said cannot be read"
        return NOT_IN_SERIES[reason].format(name=self.name) if reason else None

    def uses(self, volunteer, recording):
        return self.repeated is None or recording in self.repeated.get(volunteer, ())


def announce(bucket, series, now, replace=False):
    """
    Announces a new series: the site sends the notice. Returns its record. There is only one series at a time, so this is
    refused while a model test is open, and while the series before has no published model. replace: that one ends now.
    """
    if not NAME.fullmatch(series) or len(series) > SERIES_LENGTH:
        raise Refused(f"{series!r} cannot be the name of a series: use letters, digits, dots, hyphens and underscores, "
                      f"starting with a letter or a digit, and at most {SERIES_LENGTH} characters")
    if read(bucket, f"trainings/{series}.json") is not None:
        raise Refused(f"a series {series!r} was announced already. Every new series needs a new name")
    if any(f"/trainings/{series}/" in key for key, _ in bucket.keys("volunteers/")):
        raise Refused(f"volunteers have records of a series {series!r} already, but it has none itself. Use another name")
    check_no_open_test(bucket, now)
    last = newest_series(bucket)
    if last is not None and not time_of(last["opened_at"]) < now:
        raise Refused(f"the series {last['series']} was announced on {last['opened_at']}, which is not in the past for this "
                      "computer: look at its clock")
    if last is not None and not replace and "ended_at" not in last and not any(
            read(bucket, f"model-tests/{name}-published.json") is not None
            for name in tests_with(bucket, "series", last["series"])):
        raise Refused(f"the series {last['series']}, announced on {last['opened_at']}, is not over: no model of it was "
                      "published, and there is only one series at a time. With --replace it ends now. Then nothing is fetched "
                      "for a training of it any more, a model that it trained and that had no test yet can never be published, "
                      "and whoever left it must leave the new one too. First stop a training of it that runs, and delete a "
                      "download for it: that one could still be trained on for a day")
    days = (bucket.read_json("stats/rules.json") or {}).get("training_notice_days")
    if type(days) is not int or days < NOTICE_DAYS:
        raise Refused(f"the site's rules (stats/rules.json) do not give people at least {NOTICE_DAYS} days between the "
                      "notice and the training (training_notice_days), so the site that runs cannot send it yet")
    record = {"series": series, "opened_at": stamp(now), "starts_at": stamp(now + datetime.timedelta(days=days))}
    if last is not None and "ended_at" not in last:  # first: if this stops half-way, there is no series, and never two
        put(bucket, f"trainings/{last['series']}.json", {**last, "ended_at": stamp(now)})
    put(bucket, f"trainings/{series}.json", record)
    return record


def check_no_open_test(bucket, now):
    """Raises Refused while a model test is open. What is stored about people in one that was closed or published is not read."""
    invited = invitations(bucket)
    for name in test_names(bucket):
        if any(read(bucket, f"model-tests/{name}-{end}.json") is not None for end in ("published", "closed")):
            continue
        try:
            test = read_test(bucket, name, invited)
        except Refused as refused:
            raise Refused(f"the model test {name} cannot be read, so it may be open: {refused}. Bring that object back, or end "
                          f"the test (close --test {name} --early): its model can then never be published") from None
        if test.stopped():
            continue
        if test.problem():
            say = f"{test.problem()}, so the site cannot end it: close it (close --test {name} --early)"
        elif test.verdict(now) == "yes":
            say = ("Everyone said yes to its model. Publish it and note that (published), or close the test: then this model "
                   "can never be published")
        else:
            say = ("The site ends it once its outcome is a no and nobody has time left, and it waits for answers that are "
                   "missing")
        raise Refused(f"the model test {name} is not over, and there is only one series of trainings at a time. {say}")


def announced(bucket, series, now):
    """Where the notice about a series stands, as lines of text. Numbers only."""
    record = read_series(bucket, series)
    counts, notified = dict.fromkeys((None, *NOT_IN_SERIES), 0), 0
    for volunteer in sorted({volunteer for volunteer, _ in volunteers.accepted_markers(bucket)}):
        account = read_account(bucket, volunteer)
        if is_gone({**account, "invited": {"opened_at": record["starts_at"]}}):
            continue
        mails = read(bucket, f"volunteers/{volunteer}/trainings/{series}/mails.json") or {}
        notified += bool(mails.get("notified_at"))
        counts[why_not(bucket, volunteer, record, now)] += 1
    started = time_of(record["starts_at"]) <= now
    over = why_over(bucket, record)
    return [*([f"This series is over: {over}."] if over else []), f"The series {series} was announced on {record['opened_at']}. Its first training {'could' if started else 'can'} "
            f"start on {record['starts_at']}. After {stamp(start_by(record))} it is too late for it.",
            f"People with accepted recordings whose account and invitation stand: {sum(counts.values())}. Notified by "
            f"e-mail: {notified}.",
            f"In the series as things are now: {counts[None]}. Left out by themselves: {counts['left']}. Paused: "
            f"{counts['paused']}. No notice in time{'' if started else ' yet'}: {counts['no notice']}."]


# ---- Opening a model test ----

def read_release(release):
    """
    (voice.json, {volunteer id: the ids of their recordings that trained the model}, the model's training.json) of a
    release folder. training.json is private, so it is read from the folder above the release. Raises Refused when
    it is not surely the one of this release, or does not name everybody.
    """
    from quenya_tts import publish
    folder = os.path.abspath(release)
    if os.path.exists(os.path.join(folder, "training.json")):
        raise Refused(f"there is a training.json inside {folder}. It holds the ids of volunteers and a release goes out "
                      "whole: move it one folder up")
    info = volunteers.read_training_info(os.path.dirname(folder))
    if info is None:
        raise Refused(f"there is no readable training.json in {os.path.dirname(folder)}, so it is unknown whose "
                      "recordings trained this model. Put the one of its run there")
    problem = publish.release_problem(info)
    if problem:
        raise Refused(problem)
    try:
        voice = publish.read_voice(folder)
        # everything voice.json says about the training comes from training.json: made again, it must be the same
        same = publish.voice_record(info, **{name: value for name, value in voice.items() if name != "training"}) == voice
        ids = info["volunteer_ids"]
        heard = publish.trained_seconds(info, dict.fromkeys(ids, 0.0))
        same = same and voice["volunteers"] == len(heard)
        speakers = [SPEAKER.fullmatch(speaker).groups() for speaker in info["volunteer_recordings"]]
        named = all(volunteers.VOLUNTEER_ID.fullmatch(volunteer) for volunteer in ids)
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        same = False
    if not same:
        raise Refused(f"the training.json in {os.path.dirname(folder)} is not the one of this release")
    people = {volunteer: sorted(recording for start, recording in speakers if start == volunteer[:8]) for volunteer in ids}
    # the names of the recordings hold the start of an id only: it must lead to one person, and everybody to a recording
    if not named or len({volunteer[:8] for volunteer in ids}) != len(ids) \
            or {start for start, _ in speakers} != {volunteer[:8] for volunteer in ids}:
        raise Refused(f"the training.json in {os.path.dirname(folder)} does not name everyone whose recordings trained "
                      "this model, so it is unknown who must be asked")
    return voice, people, info


def open_test(bucket, release, series, now):
    """
    Opens the model test of a release: asks everyone whose recordings trained it. Returns its record.

    One invitation is written for each person, in their own folder, and the test's own record last: until that is
    there, the site shows nothing. Each person's account is looked at before and after their invitation is written
    (a deletion can run at the same time, and it lists what it deletes before it says that it is there). If anything
    is wrong, everything written here is deleted again and there is no test.
    """
    from quenya_tts import publish
    from quenya_tts.toucan import file_sha256
    problem = publish.automatic_checks_problem(release)
    if problem:
        raise Refused(f"nobody may listen to this model: {problem}")
    voice, people, info = read_release(release)
    sha256 = voice["model_sha256"]
    runs = info.get("runs")
    if not runs or runs[-1].get("series") != series:
        raise Refused(f"this model was not trained for the series {series}")
    for test in tests_with(bucket, "model_sha256", sha256):
        raise Refused(f"this model has a test already: {test}. Nobody is asked twice about one model")
    chosen = Series(bucket, series, now, repeats=False)
    name = f"{series}-{sha256[:HASH_IN_NAME]}"
    if not NAME.fullmatch(name) or read(bucket, f"model-tests/{name}.json") is not None:
        raise Refused(f"a test cannot get the name {name!r}")
    opened_at = stamp(now)
    fetched_at = time_of(runs[-1].get("downloaded_at"))

    def look_at(volunteer):
        if is_gone({**read_account(bucket, volunteer), "invited": {"opened_at": opened_at}}):
            raise Refused("the account of someone in this model is gone, or their invitation to the site was ended. They "
                          "cannot say yes, so this model is never published: train again without them")
        # whoever left the series after this training is asked about the model like everyone: a no here stops it
        if chosen.problem(volunteer, fetched_at):
            raise Refused("the recordings of someone in this model could not be used for this series when it was trained "
                          "(they had left it, were paused, or got no notice in time), or they said no or nothing in an "
                          "earlier test of it: train again without them")
    for volunteer in people:
        look_at(volunteer)
    record = {"test": name, "series": series, "model_sha256": sha256, "opened_at": opened_at, "volunteers": len(people),
              "seconds": round(sum((info.get("volunteer_seconds") or {}).values()), 1),
              "results": {"comparison": {"passed": True, **{field: voice[field] for field in (
                              "highest_similarity", "model_audio_highest_similarity", "threshold")}},
                          "imitation": {"passed": True, **{field: voice["imitation_check"][field] for field in (
                              "largest_gain", "limit")}}},
              "voice_sha256": file_sha256(os.path.join(release, "voice.json"))}
    # of one size for everybody: the list of someone's recordings would show how many there are
    invitation = {"test": name, "series": series, "model_sha256": sha256, "opened_at": opened_at}
    invited = dict(zip(people, padded([{**invitation, "recordings": recordings} for recordings in people.values()])))
    written = []
    try:
        for volunteer in sorted(people):
            look_at(volunteer)
            # noted first: an object can arrive although the answer of the storage is lost
            written.append(f"volunteers/{volunteer}/model-tests/{name}/invited.json")
            bucket.write(written[-1], invited[volunteer], "application/json")
            look_at(volunteer)
        for volunteer in people:
            look_at(volunteer)
        written.append(f"model-tests/{name}.json")
        put(bucket, written[-1], record)
    except BaseException:  # Ctrl-C too
        left = 0
        for key in reversed(written):  # the record of the test first
            try:
                bucket.delete(key)
            except Exception:
                left += 1
        if left:
            print(f"!!! {left} of the {len(written)} objects of the test {name} could not be deleted again. No model is "
                  "published on them. Close that test if it exists, and look at the storage")
        raise
    return record


# ---- Looking at a test, and ending it ----

def status(test, now):
    """Where a model test stands, as lines of text: numbers and the verdict only."""
    count, people = test.test.get("volunteers"), test.people
    answers = [said(person, test.test) for person in people]
    gone = sum(map(is_gone, people)) + (max(0, int(count) - len(people)) if is_count(count) else 0)
    mails = [person["mails"] or {} for person in people]
    ends = [closes_at(person) for person in people]
    state = ("published, and taken down" if test.published and test.closed else "published" if test.published else
             "over: the model is not published" if test.stopped() else "open")
    lines = [f"The model test {test.name} of the series {test.test.get('series')}, opened on {test.test.get('opened_at')}: "
             f"{state}.",
             f"Volunteers in the model: {count}. Asked by e-mail: {sum(bool(mail.get('opened_at')) for mail in mails)}. "
             f"Heard it: {sum(person['heard'] is not None for person in people)}.",
             f"Yes: {answers.count('yes')}. No, or a yes taken back: {answers.count('no')}. No answer that counts: "
             f"{answers.count(None)}. Account gone or invitation ended: {gone}."]
    if ends and None not in ends:
        lines.append(f"Everybody's days are over on {stamp(max(ends))}, unless the site adds days that were lost on its "
                     "side.")
    if test.problem():
        lines.append(f"!!! {test.problem()[0].upper()}{test.problem()[1:]}.")
    return lines + [f"Verdict: {test.verdict(now)}"]


def list_open(tests, now):
    """The model tests that are open, one line each: dates and numbers only."""
    lines = []
    for test in tests:
        if test.published is not None or test.stopped():
            continue
        answers = [said(person, test.test) for person in test.people]
        asked = sum(bool((person["mails"] or {}).get("opened_at")) for person in test.people)
        ends = sorted(closes for closes in map(closes_at, test.people) if closes is not None)
        days = "Nobody's days have started" if not ends else (
            f"Days over: the first person's on {stamp(ends[0])}, the last one's on {stamp(ends[-1])}")
        lines.append(f"{test.name}: opened on {test.test.get('opened_at')}. Volunteers: {test.test.get('volunteers')}, asked "
                     f"by e-mail: {asked}. Yes: {answers.count('yes')}. No, or a yes taken back: {answers.count('no')}. No "
                     f"answer that counts: {answers.count(None)}. {days}. Verdict: {test.verdict(now)}")
    others = len(tests) - len(lines)
    return [f"Open model tests: {len(lines)}. Over or published: {others}.", *lines]


VERDICT_PROBLEM = {
    "no": "the verdict of the model test {name} is \"no\": this model may not be published",
    "open": "the verdict of the model test {name} is still open: not everyone has said yes to this file, or somebody's "
            "days are not over yet"}


def publication_problems(bucket, release, now):
    """
    (everything that keeps the model in a release folder from being published, as a list of texts; the name of its
    test or None). Read afresh from the storage and the disk. Whatever cannot be read is a problem.
    """
    from quenya_tts import publish
    from quenya_tts.toucan import file_sha256
    problems, name = publish.check_problems(release), None
    try:
        _, people, _ = read_release(release)
        try:
            sha256 = file_sha256(os.path.join(release, publish.MODEL_FILE))
        except OSError:
            raise Refused("its model file cannot be read") from None
        names = tests_with(bucket, "model_sha256", sha256)
        if len(names) != 1:
            raise Refused(f"{'more than one' if names else 'no'} model test was opened for this exact model file")
        name = names[0]
        test = read_test(bucket, name)
        if test.problem():
            problems.append(test.problem())
        if {person["volunteer"] for person in test.people} != set(people) or test.test.get("volunteers") != len(people):
            problems.append("the people in its model test are not exactly those whose recordings trained it")
        if test.test.get("voice_sha256") != file_sha256(os.path.join(release, "voice.json")):
            problems.append("its voice.json is not the one that the model test was opened with")
        unheard = sum(said(person, test.test) == "yes" and (person["heard"] or {}).get("model_sha256") != sha256
                      for person in test.people)
        if unheard:
            problems.append(f"nothing shows that everyone who said yes had heard this model file: {unheard} of them have no "
                            "note of it in the storage")
        outcome = test.verdict(now)
        if outcome != "yes":
            problems.append(VERDICT_PROBLEM[outcome].format(name=name))
    except Refused as refused:
        problems.append(str(refused))
    return problems, name


def note_published(bucket, name, now):
    """Notes that the model of a test was published, so that the site tells people. Returns what to say."""
    test = read_test(bucket, name)
    if test.closed is not None:
        raise Refused(f"the model test {name} is closed: its model may not be published. If you published it, take it "
                      "down now")
    outcome = test.verdict(now)
    if test.problem() or outcome != "yes":
        raise Refused(f"{test.problem() or VERDICT_PROBLEM[outcome].format(name=name)}. Nothing was noted. If you published "
                      f"this model, take it down now, and then close the test (close --test {name})")
    if test.published is not None:
        return f"This was noted already, on {test.published.get('at')}."
    put(bucket, f"model-tests/{name}-published.json", {"at": stamp(now)})
    return "Noted. The site tells everyone in the model at its next daily step."


def close(bucket, name, now, early=False):
    """
    Ends a test: its model is not published, or was taken down. Returns what to say. early: also while people in it still
    have time, or when something stored about them cannot be read.
    """
    if early and name in test_names(bucket):
        published, closed = (read(bucket, f"model-tests/{name}-{end}.json") for end in ("published", "closed"))
        test = ModelTest(name, {}, published, closed, [])
    else:
        test = read_test(bucket, name)
    if test.closed is not None:
        return f"This test is closed already, since {test.closed.get('at')}."
    if test.published is None and not early and not test.stopped():
        days = (bucket.read_json("stats/rules.json") or {}).get("model_test_days")
        left = test.time_left(now, days if type(days) is int and days > 0 else TEST_DAYS)
        if left:
            raise Refused(f"people in this test who still have time to listen and answer: {len(left)}. Close it after "
                          f"{stamp(max(left))}. A no does not end a test. Only if the model must go for another reason (a "
                          "breach, or the end of the project), add --early")
    put(bucket, f"model-tests/{name}-closed.json", {"at": stamp(now)})
    after = "\"python -m quenya_tts.volunteers check --runs <your runs folder>\" deletes the model file on this computer."
    if test.published is not None:
        return f"Closed: the model counts as taken down. {after}"
    return f"Closed: this model is never published. The site tells everyone who was asked at its next daily step. {after}"


# ---- For quenya_tts.volunteers check ----

def read_tests(bucket):
    """Every model test. One that cannot be read is said, and left out: nothing is deleted or allowed because of it."""
    found, names = [], test_names(bucket)
    invited = invitations(bucket) if names else {}
    for name in names:
        try:
            found.append(read_test(bucket, name, invited))
        except Refused as refused:
            print(f"!!! the model test {name!r} was not looked at: {refused}. Do not publish its model")
    return found


def kept_answers(records, name):
    """
    The answers in this test of people whose account was deleted since, one list for each: the proof of consent in the
    site's record of the deletion keeps them. records: volunteers.read_erasure_records(bucket).
    """
    found = []
    for entry in (entry for record in records for entry in volunteers.record_entries(record)):
        proof = entry.get("consent")
        kept = proof.get("model_tests") if isinstance(proof, dict) else None
        for one in kept if isinstance(kept, list) else ():
            if isinstance(one, dict) and one.get("test") == name and isinstance(one.get("answers"), list):
                found.append([answer for answer in one["answers"] if isinstance(answer, dict)])
    return found


def to_take_down(tests, records=()):
    """
    {name of a test: since when} of the published models whose yes somebody took back, until their test is closed. It
    stays when that person's account is deleted afterwards, whatever for (records: as for kept_answers).
    """
    found = {}
    for test in tests:
        if test.published is None or test.closed is not None:
            continue
        answers = [person["answers"] for person in test.people] + kept_answers(records, test.name)
        times = [at for at in map(taken_back_at, answers) if at is not None]
        if times:
            # one that cannot be read may be the earliest
            found[test.name] = volunteers.UNKNOWN_TIME if volunteers.UNKNOWN_TIME in times else min(times)
    return found


def take_down_notices(tests, now, records=()):
    """One line for each published model whose yes somebody took back: what to do, and by when."""
    lines = []
    for name, since in to_take_down(tests, records).items():
        by = (f"by {volunteers.one_month_after(since).date().isoformat()}" if volunteers.said(since, now) else
              "now (the record does not say since when)")
        lines.append(f"a yes to the published model of the test {name} was taken back: stop offering that model {by}. "
                     f"Audio published with it stays. Then note it: python -m quenya_tts.model_tests close --test {name}")
    return lines


def remove_ended(tests, paths, now):
    """
    Deletes the model files among `paths` that will never be published: the test of that exact file ended without
    everyone's yes. The file of a published model stays until its test is closed (take_down_notices says what to do and
    by when). After a no or a yes taken back in a test that is not over, the file stays too, and a line says so: that
    person can still change it.
    """
    from quenya_tts.toucan import file_sha256
    for path in paths if tests else ():
        if not os.path.exists(path):
            continue
        sha256 = file_sha256(path)
        for test in tests:
            if test.test.get("model_sha256") != sha256:
                continue
            if test.published is not None:
                over, why = test.closed is not None, "it was taken down"
            else:
                over, why = test.stopped(), "its test ended without a yes from everyone"
            if over:
                os.remove(path)
                print(f"!!! deleted {path}: {why} (model test {test.name}). Delete every other copy of it too, also on "
                      "the machine of the model test")
                break
            if test.published is None and test.verdict(now) == "no":
                print(f"!!! {path}: do not publish it. The verdict of the model test {test.name} is \"no\". The site ends "
                      "the test at its daily step, once nobody in it has time left: run this again after that, and the "
                      "file is deleted")


# ---- The commands ----

def main():
    parser = argparse.ArgumentParser(description="Announce a series of trainings to the volunteers, and ask them "
                                                 "before a model is published. It prints numbers, never who.")
    parser.add_argument("--bucket", default=os.environ.get("STORAGE_BUCKET", volunteers.BUCKET))
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, text, **options):
        found = commands.add_parser(name, help=text, description=text)
        for option, meaning in options.items():
            found.add_argument(f"--{option}", required=True, help=meaning)
        return found
    series, test = "the name of the series of trainings", "the name of the model test, as \"open\" gave it"
    release = "the folder that quenya_tts.publish made, with the training.json of its run one folder above it"
    command("announce", "announce a new series of trainings: the site e-mails the notice to everyone with accepted "
                        "recordings, and nothing of the series is trained before its first day. There is only one series "
                        "at a time", series=series).add_argument(
        "--replace", action="store_true", help="end the series before, although no model of it was published")
    command("announced", "how many people got the notice about a series, left their recordings out, or are paused",
            series=series)
    command("open", "open the model test of a release that passed both automatic checks: the site asks everyone whose "
                    "recordings trained it", release=release, series=series)
    command("list", "the model tests that are open now: dates and numbers. It changes nothing")
    command("status", "how many people answered what in a model test, and its verdict", test=test)
    command("may-publish", "whether this exact model file may be published now: exit code 1 unless everything holds",
            release=release)
    command("published", "note that the model of a test was published", test=test)
    command("close", "end a model test: its model is not published, or was taken down", test=test).add_argument(
        "--early", action="store_true", help="also while people in the test still have time: only for a model that must go "
                                             "for another reason than an answer, such as a breach or the end of the project")
    args = parser.parse_args()

    bucket = volunteers.Bucket.from_environment(args.bucket)
    now = datetime.datetime.now(datetime.timezone.utc)
    try:
        if args.command == "announce":
            record = announce(bucket, args.series, now, args.replace)
            print(f"The series {args.series} is announced. Its first training can start on {record['starts_at']}. The site "
                  "e-mails people the notice at its next daily step, and they do not have to do anything. Look at the "
                  f"numbers before you train: python -m quenya_tts.model_tests announced --series {args.series}")
        elif args.command == "announced":
            print("\n".join(announced(bucket, args.series, now)))
        elif args.command == "open":
            record = open_test(bucket, args.release, args.series, now)
            print(f"The model test {record['test']} is open, for {record['volunteers']} volunteers. The site e-mails "
                  "them at its next daily step, once the test voice is ready. Each has their days from that e-mail on.")
        elif args.command == "list":
            print("\n".join(list_open(read_tests(bucket), now)))
        elif args.command == "status":
            print("\n".join(status(read_test(bucket, args.test), now)))
        elif args.command == "may-publish":
            problems, name = publication_problems(bucket, args.release, now)
            for problem in problems:
                print(f"!!! {problem[0].upper()}{problem[1:]}.")
            if problems:
                parser.exit(1, f"This model must NOT be published: {len(problems)} things are missing or wrong.\n")
            print("Everyone whose recordings trained this exact model file said yes to it, everybody's days are over, and "
                  "both automatic checks are passed. This holds now: ask again if you do not publish it right away.\n"
                  "This tool cannot see the rest of what is needed: the updated impact assessment, the qualified view, "
                  "and your new decision (README.md, \"What is published, and when\").\n"
                  f"Right after the publication: python -m quenya_tts.model_tests published --test {name}")
        elif args.command == "published":
            print(note_published(bucket, args.test, now))
        else:
            print(close(bucket, args.test, now, args.early))
    except Refused as refused:
        parser.exit(1, f"Refused: {refused}.\n")


if __name__ == "__main__":
    main()
