"""
The volunteers' two answers that a training and a publication need, on the side of the tools. The recording site
(https://github.com/brunopacheco1/quenya-voices) asks the people, and this module opens the questions, reads the
answers and works out what they allow. It needs the storage settings (see quenya_tts.volunteers) and only the
packages of requirements-fetch.txt, and it loads no speech model.

"Include me", before a new series of trainings. Everyone with accepted recordings is asked by e-mail, and only the
recordings of those who said "in" before the question closed, and did not take it back since, are used. No answer means
no. An "out" counts whenever it was given, also after the closing day: for every training that has not fetched its
recordings yet. A model that is trained already is handled by the model test. A series is one training and, if its model
is not published, the trainings that repeat it with fewer people:

    python -m quenya_tts.model_tests ask --series 2027-a       # opens the question; it closes after include_me_days
    python -m quenya_tts.model_tests asked --series 2027-a     # how many answered what

The model test (step 2 of the consent), before a model is published. Everyone whose recordings trained it hears it on
the site and says yes or no to that exact file. All must say yes, or it is not published:

    python -m quenya_tts.model_tests open --release ~/quenya-runs/<run>/release --series 2027-a
    python -m quenya_tts.model_tests list                                 # the tests that are open now
    python -m quenya_tts.model_tests status --test 2027-a-1a2b3c4d
    python -m quenya_tts.model_tests may-publish --release ~/quenya-runs/<run>/release    # exit code 1 unless all holds
    python -m quenya_tts.model_tests published --test 2027-a-1a2b3c4d     # right after you published it
    python -m quenya_tts.model_tests close --test 2027-a-1a2b3c4d         # to end a test, or after a take-down

"open" needs a release that passed both automatic tests, and the private training.json of its run one folder above it,
which says whose recordings trained it. It gives the test its name: the series and the start of the file's SHA-256.
"may-publish" reads everything afresh, from the storage and from the disk: run it right before a publication, never
from memory. What it cannot see is in README.md, under "What is published, and when".

If a model is not published, the training can be repeated without those who said no, took a yes back, are gone, or let
their own time run out without an answer. Whoever still had time when the test was closed (somebody else had said no,
say) did not fail to answer: they stay in. No new question is needed, nobody and nothing new comes in
(quenya_tts.volunteers download --series 2027-a --without-test <test>), and everybody who is in is asked again about the
new model.

What is stored, encrypted like everything of the site, with one writer for each object:

    trainings/<series>.json                              here: {series, opened_at, closes_at}
    volunteers/<v>/trainings/<series>/<stamp>.json       the site: {answer: "in" | "out", at, wording}
    volunteers/<v>/trainings/<series>/mails.json         the site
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
# How old a no must be before a test is closed for it: until then the person can still change it, as the site's texts say
HOURS_TO_CHANGE_A_NO = 24
# What the site's texts promise at the least for "include me" (include_me_days in its site.json)
INCLUDE_ME_DAYS = 14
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


def newest_answer(answers, yes):
    """
    The newest of these answers, or None. One without a readable time counts as the newest of all, and of two with
    the same time the one that is not `yes`: when in doubt, it is not a yes.
    """
    def when(record):
        return time_of(record.get("at")) or volunteers.UNKNOWN_TIME
    best = None
    for record in answers:
        if best is None or when(record) > when(best) or (when(record) == when(best) and best.get("answer") == yes):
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
    The outcome of a test: "yes" (its model may be published), "no" (it never will be) or "open". The same as verdict
    in the site's src/model-tests.js. test: the record of the test; closed: that of its end, or None; people: whoever
    has an invited.json, as [{consent, erasure, ended, invited, mails, answers}], each as stored or None.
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
        Whether it is over for good. A "no" by itself is not: until the site closes the test, at its next daily step,
        a person can still change their mind, and the site can still give days back that were lost on its side.
        """
        return is_stopped(self.test, self.closed, self.people)

    def closed_at(self, now):
        """
        When a test that is over was closed: the earliest time that says so, here or on the site. `now` when none does
        (someone in it is gone, and the site has not closed it yet).
        """
        said = [(self.closed or {}).get("at"), *((person["mails"] or {}).get("closed_at") for person in self.people)]
        return min([now, *map(volunteers.read_time, said)])  # what cannot be read is later than everything

    def too_new(self, now):
        """
        Until when the person who said no can still change it, or None when nothing keeps this test from being closed:
        nobody said no, one no is old enough, or the test is over for another reason. The site's daily step waits in the
        same way (mayChange in its src/model-tests.js).
        """
        answers = {person["volunteer"]: said(person, self.test) for person in self.people}
        if self.stopped() or any(answers[person["volunteer"]] is None and time_over(person, now) for person in self.people):
            return None
        since = [taken_back_at(person["answers"]) for person in self.people if answers[person["volunteer"]] == "no"]
        ends = [at + datetime.timedelta(hours=HOURS_TO_CHANGE_A_NO) for at in since
                if at is not None and volunteers.said(at, now)]
        return min(ends) if ends and min(ends) > now else None

    def problem(self):
        """Why no yes can count under this record, or None: as isUsable in the site's src/model-tests.js."""
        test, results = self.test, self.test.get("results")
        whole = (test.get("test") == self.name and is_sha256(test.get("model_sha256")) and time_of(test.get("opened_at"))
                 and is_count(test.get("volunteers")) and isinstance(results, dict) and results and says_passed(results))
        return None if whole else f"the record of the model test {self.name} is not complete"

    def taken_back(self):
        """The answers of those whose newest one is no yes (any more)."""
        newest = [newest_answer(person["answers"], "yes") for person in self.people]
        return [record for record in newest if record is not None and record.get("answer") != "yes"]


def says_passed(results):
    """Whether nothing in the results of a record says that the model did not pass."""
    if isinstance(results, list):
        return all(map(says_passed, results))
    if not isinstance(results, dict):
        return True
    return all(value is True if name == "passed" else value == "pass" if name == "verdict" else says_passed(value)
               for name, value in results.items())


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


# ---- "Include me", and who a training may use ----

def read_series(bucket, series):
    """The record of a series of trainings. Raises Refused when there is none, or it is unclear."""
    if not isinstance(series, str) or not NAME.fullmatch(series):
        raise Refused(f"{series!r} is not the name of a series: use letters, digits, dots, hyphens and underscores")
    record = read(bucket, f"trainings/{series}.json")
    if record is None:
        raise Refused(f"nobody was asked about a series {series!r}: open the question first (python -m "
                      f"quenya_tts.model_tests ask --series {series})")
    opened, closes = time_of(record.get("opened_at")), time_of(record.get("closes_at"))
    if record.get("series") != series or opened is None or closes is None or not opened < closes:
        raise Refused(f"the record of the series {series} is not complete: ask again with a new series")
    return record


def training_answer(bucket, volunteer, record, trained_at=None):
    """
    A person's answer to "include me" for the series of this record: "in", "out", or None. A yes counts only from
    before the closing time, a no whenever it was given. The site tells whoever takes a yes back that no training
    prepared after that uses their recordings. So a no that stands under any other series, and is not older than the yes
    to this one, takes that yes back too. Nothing counts from before a
    deletion of their account. trained_at: for a model that is trained already, when its recordings were fetched.
    What was said after that is not looked at: the model test asks about the model.
    """
    place = f"volunteers/{volunteer}/trainings/"
    erasure = read(bucket, f"erasures/{volunteer}.json")
    answers = {}
    for key, _ in bucket.keys(place):
        series, _, name = key[len(place):].partition("/")
        answer = read(bucket, key) if name != "mails.json" else None
        if answer is None or not is_after(erasure, answer.get("at")):
            continue
        if trained_at is not None and (time_of(answer.get("at")) or trained_at) > trained_at:
            continue
        answers.setdefault(series, []).append(answer)

    def standing(series, closes):
        def counts(answer):
            at = time_of(answer.get("at"))
            return answer.get("answer") != "in" or (at is not None and closes is not None and at < closes)
        return newest_answer(filter(counts, answers.get(series, ())), "in")

    own = standing(record["series"], time_of(record["closes_at"]))
    if own is None or own.get("answer") != "in":
        return None if own is None else "out"
    for series in answers.keys() - {record["series"]}:
        other = standing(series, time_of((read(bucket, f"trainings/{series}.json") or {}).get("closes_at")))
        if other is not None and other.get("answer") != "in" and newest_answer([own, other], "in") is other:
            return "out"
    return "in"


class Series:
    """
    Whose recordings a training of this series may use: those who said "include me" before the question closed and did
    not take it back since. When the series had a model test before, whoever said no in it, took a yes back, is gone, or
    let their own time run out is left out too. Raises Refused when no training may start:
    - the question is not closed yet, or was never asked;
    - a model of the series was published: what comes after it is a new series, with a new question;
    - a model test of the series is not over yet;
    - there was one, and without_test does not say which training is repeated.
    without_test: the test of that training. Then only the recordings that trained its model count.
    """

    def __init__(self, bucket, name, now, without_test=None, repeats=True):
        """repeats: False to look at a series without training on it (open_test), which needs no without_test."""
        self.bucket, self.record, self.name = bucket, read_series(bucket, name), name
        if not time_of(self.record["closes_at"]) <= now:
            raise Refused(f"people can still answer \"include me\" for the series {name}, until {self.record['closes_at']}")
        invited = invitations(bucket)
        self.tests = {test: read_test(bucket, test, invited) for test in tests_with(bucket, "series", name)}
        for test in self.tests.values():
            if test.published is not None:
                raise Refused(f"a model of the series {name} was published: the next training is a new series, and "
                              "everyone is asked again")
            if not test.stopped():
                raise Refused(f"everyone said yes to the model of the test {test.name}" if test.verdict(now) == "yes" else
                              f"the model test {test.name} of this series is not over yet. The site ends it at its daily "
                              f"step, once a no is {HOURS_TO_CHANGE_A_NO} hours old or somebody's time is over")
        # when each was closed: whoever still had time then did not fail to answer
        self.closed_at = {test.name: test.closed_at(now) for test in self.tests.values()}
        if without_test is not None and without_test not in self.tests:
            raise Refused(f"there is no model test {without_test!r} in the series {name}")
        if repeats and self.tests and without_test is None:
            raise Refused(f"the series {name} had a model test already, so a training can only repeat an earlier one "
                          "with fewer people: say which test, with --without-test. The tests of this series: "
                          f"{', '.join(sorted(self.tests))}")
        # {volunteer id: the ids of their recordings}, when a training is repeated
        self.repeated = None if without_test is None else self._recordings(self.tests[without_test])

    @staticmethod
    def _recordings(test):
        found = {}
        for person in test.people:
            names = person["invited"].get("recordings")
            if not isinstance(names, list) or not names or not all(
                    isinstance(name, str) and volunteers.PLAIN_NAME.fullmatch(name) for name in names):
                raise Refused(f"the invitations to the model test {test.name} do not say which recordings trained its "
                              "model, so that training cannot be repeated: ask again with a new series")
            found[person["volunteer"]] = set(names)
        return found

    def problem(self, volunteer, trained_at=None):
        """
        Why this person's recordings may not be used, or None. Reads their answers afresh. Never print it with an id.
        trained_at: for a model that is trained already (training_answer).
        """
        try:
            if training_answer(self.bucket, volunteer, self.record, trained_at) != "in":
                return f"they did not say \"include me\" for the series {self.name}, or took it back"
            if self.repeated is not None and volunteer not in self.repeated:
                return "their recordings did not train the model of that test"
            for test in self.tests.values():
                person = read_person(self.bucket, volunteer, test.name)
                answer = None if person is None else said(person, test.test)
                if person is not None and (is_gone(person) or answer == "no" or (
                        answer is None and ran_out(person, self.closed_at[test.name]))):
                    return "they said no in a model test of this series, or did not answer in their time"
        except Refused:
            return "their answers cannot be read"
        return None

    def uses(self, volunteer, recording):
        return self.repeated is None or recording in self.repeated.get(volunteer, ())


def ask(bucket, series, now):
    """Opens the question "include me" for a new series. Returns its record."""
    if not NAME.fullmatch(series) or len(series) > SERIES_LENGTH:
        raise Refused(f"{series!r} cannot be the name of a series: use letters, digits, dots, hyphens and underscores, "
                      f"starting with a letter or a digit, and at most {SERIES_LENGTH} characters")
    if read(bucket, f"trainings/{series}.json") is not None:
        raise Refused(f"people were already asked about a series {series!r}. Every new series needs a new name")
    if any(f"/trainings/{series}/" in key for key, _ in bucket.keys("volunteers/")):
        raise Refused(f"there are answers for a series {series!r} already, but no question. Use another name")
    days = (bucket.read_json("stats/rules.json") or {}).get("include_me_days")
    if type(days) is not int or days < INCLUDE_ME_DAYS:
        raise Refused("the site's rules (stats/rules.json) do not give people at least "
                      f"{INCLUDE_ME_DAYS} days to answer (include_me_days), so the site that runs cannot ask them yet")
    record = {"series": series, "opened_at": stamp(now), "closes_at": stamp(now + datetime.timedelta(days=days))}
    put(bucket, f"trainings/{series}.json", record)
    return record


def asked(bucket, series, now):
    """How many answered what to "include me", as lines of text. Numbers only."""
    record = read_series(bucket, series)
    counts = {"asked": 0, "in": 0, "out": 0, None: 0}
    can_answer = 0
    for volunteer in sorted({volunteer for volunteer, _ in volunteers.accepted_markers(bucket)}):
        account = read_account(bucket, volunteer)
        if is_gone({**account, "invited": {"opened_at": record["closes_at"]}}):
            continue
        can_answer += 1
        mails = read(bucket, f"volunteers/{volunteer}/trainings/{series}/mails.json") or {}
        counts["asked"] += bool(mails.get("asked_at"))
        counts[training_answer(bucket, volunteer, record)] += 1
    closed = time_of(record["closes_at"]) <= now
    return [f"The question for the series {series} {'closed' if closed else 'is open. It closes'} on {record['closes_at']}.",
            f"People with accepted recordings who can still sign in: {can_answer}. Asked by e-mail: {counts['asked']}.",
            f"Include me: {counts['in']}. No, or taken back: {counts['out']}. No answer{'' if closed else ' yet'}: {counts[None]}."]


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
    problem = publish.automatic_tests_problem(release)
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
        # whoever took "include me" back after this training is asked: a no here stops the model
        if chosen.problem(volunteer, fetched_at):
            raise Refused("someone in this model did not say \"include me\" for this series before it was trained, or said "
                          "no or nothing in an earlier test of it: train again without them")
    for volunteer in people:
        look_at(volunteer)
    record = {"test": name, "series": series, "model_sha256": sha256, "opened_at": opened_at, "volunteers": len(people),
              "seconds": round(sum((info.get("volunteer_seconds") or {}).values()), 1),
              "results": {"comparison": {"passed": True, **{field: voice[field] for field in (
                              "highest_similarity", "model_audio_highest_similarity", "threshold")}},
                          "imitation": {field: voice["release_test"][field] for field in ("verdict", "tested_at")}},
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
    "no": "the verdict of the model test {name} is \"no\": this model is never published",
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


def close(bucket, name, now):
    """Ends a test: its model is not published, or was taken down. Returns what to say."""
    test = read_test(bucket, name)
    if test.closed is not None:
        return f"This test is closed already, since {test.closed.get('at')}."
    until = test.too_new(now) if test.published is None else None
    if until:
        raise Refused(f"somebody said no less than {HOURS_TO_CHANGE_A_NO} hours ago, and can still change it: close the test "
                      f"after {stamp(until)}. Its model cannot be published meanwhile")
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
    everyone's yes, or somebody took their yes back. The file of a published model stays until its test is
    closed (take_down_notices says what to do and by when). After a "no" that the site can still see change, the file
    stays too, and a line says so.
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
                back = any(record.get("answer") == "taken_back" for record in test.taken_back())
                over = test.stopped() or back
                why = "a yes to it was taken back" if back else "its test ended without a yes from everyone"
            if over:
                os.remove(path)
                print(f"!!! deleted {path}: {why} (model test {test.name}). Delete every other copy of it too, also on "
                      "the machine of the model test")
                break
            if test.published is None and test.verdict(now) == "no":
                print(f"!!! {path}: do not publish it. The verdict of the model test {test.name} is \"no\". The site ends "
                      f"the test at its daily step, once a no is {HOURS_TO_CHANGE_A_NO} hours old or somebody's time is over: "
                      "run this again after that, and the file is deleted")


# ---- The commands ----

def main():
    parser = argparse.ArgumentParser(description="Ask volunteers before a series of trainings, and before a model is "
                                                 "published. It prints numbers, never who.")
    parser.add_argument("--bucket", default=os.environ.get("STORAGE_BUCKET", volunteers.BUCKET))
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, text, **options):
        found = commands.add_parser(name, help=text, description=text)
        for option, meaning in options.items():
            found.add_argument(f"--{option}", required=True, help=meaning)
    series, test = "the name of the series of trainings", "the name of the model test, as \"open\" gave it"
    release = "the folder that quenya_tts.publish made, with the training.json of its run one folder above it"
    command("ask", "open the question \"include me\" for a new series of trainings: the site e-mails everyone with "
                   "accepted recordings", series=series)
    command("asked", "how many people answered what to \"include me\"", series=series)
    command("open", "open the model test of a release that passed both automatic tests: the site asks everyone whose "
                    "recordings trained it", release=release, series=series)
    command("list", "the model tests that are open now: dates and numbers. It changes nothing")
    command("status", "how many people answered what in a model test, and its verdict", test=test)
    command("may-publish", "whether this exact model file may be published now: exit code 1 unless everything holds",
            release=release)
    command("published", "note that the model of a test was published", test=test)
    command("close", "end a model test: its model is not published, or was taken down", test=test)
    args = parser.parse_args()

    bucket = volunteers.Bucket.from_environment(args.bucket)
    now = datetime.datetime.now(datetime.timezone.utc)
    try:
        if args.command == "ask":
            record = ask(bucket, args.series, now)
            print(f"The question for the series {args.series} is open until {record['closes_at']}. The site e-mails "
                  "people at its next daily step. No training of this series can start before it closes.")
        elif args.command == "asked":
            print("\n".join(asked(bucket, args.series, now)))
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
                  "both automatic tests are passed. This holds now: ask again if you do not publish it right away.\n"
                  "This tool cannot see the rest of what is needed: the updated impact assessment, the qualified view, "
                  "and your new decision (README.md, \"What is published, and when\").\n"
                  f"Right after the publication: python -m quenya_tts.model_tests published --test {name}")
        elif args.command == "published":
            print(note_published(bucket, args.test, now))
        else:
            print(close(bucket, args.test, now))
    except Refused as refused:
        parser.exit(1, f"Refused: {refused}.\n")


if __name__ == "__main__":
    main()
