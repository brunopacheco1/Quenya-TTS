"""
The imitation test: does a Quenya model imitate its volunteers clearly better than people it never heard?

Toucan can imitate any voice from a few seconds of it, and so can the pretrained model that a Quenya model starts
from. That alone says nothing about the training. So the test compares gains. Both models imitate every volunteer
in the model, and at least 20 outsiders (the controls) whom neither model heard. A person's gain is how much closer
the Quenya model comes to their voice than the pretrained model does. If the volunteers gained clearly more than
the controls, the model learned to imitate them, and it is not released. A second half listens to artificial voices
instead: did they move towards the volunteers more than towards the controls?

Closeness is measured with two speaker encoders, because Toucan makes its voices with one of them. Each half is
judged with each encoder, and all four judgments must pass:

    refuse        the volunteers gained more than chance explains
    pass          they did not, and even with the measured noise added the difference stays below the limits
    cannot tell   everything else, also when anything is missing, unreadable, too slow or not a number

Only "pass" is a pass. More noise can turn a pass into "cannot tell", never the other way round.

A known weakness: a noisier test can pass what a precise one refuses. The limit for a refusal grows with the noise
(the spread of the controls' gains), but the limits for a pass are fixed. So there is a window. An example with 5
volunteers, each 0.045 above the mean of 20 controls: "refuse" up to a spread of 0.052, "pass" up to 0.063, then
"cannot tell". The window has an end: whatever the noise, no model passes with an excess above half of a limit (0.125
for one person, 0.05 for the mean). This rule stays for now. Whether to keep it, or to add a stricter limit that does
not depend on the noise, must be decided in the rehearsal, before STATUS becomes "confirmed". In any case, a refused
model stays refused: it is not tested again with other controls, sentences or limits. No code checks that.

What a pass means: no clear sign with these encoders, people and sentences. It does not mean that nobody can be
recognised.

The limits are provisional (STATUS): they were chosen before any Quenya model existed. While STATUS is not
"confirmed", release_test_problem refuses every publication, also after a pass. Changing the status, a limit, a
sentence, an encoder or the controls changes the fingerprint in the result, so a model that passed before must be
tested again.

This module is Python only (no numpy, no torch): the check before a training and quenya_tts.volunteers run without
them. quenya_tts.imitation_toucan loads the models and the controls. Nothing here saves audio or voiceprints, and
the result holds totals only: no names, no ids, no row per person.
"""

import collections
import datetime
import hashlib
import json
import math
import os
import re
import traceback

from quenya_tts.toucan import TOUCAN_FILES, TOUCAN_REVISION, file_sha256

VERSION = 1
# "provisional" until the limits below were confirmed as the design says (a rehearsal without volunteers, then the
# first real model), and until the window described above was decided. Only "confirmed" lets a model be published.
STATUS = "provisional"

LIMITS = {
    # the judgment (see judge); person and group are likeness: 0 is a stranger, 1 is the person
    "person": 0.25,             # a quarter of the way from a stranger to the person, for the volunteer who gained most
    "group": 0.10,              # stricter for the mean of all volunteers, which is less noisy
    "alpha": 0.05,              # the chance of a wrong refusal, per comparison
    # one artificial voice against one volunteer, with the first encoder: refused at both together
    "pair_similarity": 0.25,    # SpeechBrain's same-speaker threshold (quenya_tts.publish)
    "pair_rise": 0.10,          # from the pretrained model to the Quenya model
    # is the test itself in order?
    "identified_share": 0.90,   # of the people must be nearest to their own voiceprint, on real clips
    "baseline_likeness": 0.10,  # the pretrained model must come at least this close to the controls
    "group_difference": 0.25,   # on the pretrained model, volunteers and controls may differ by this much
    # what goes in
    "minimum_controls": 20,
    "minimum_controls_each_sex": 10,
    "samples": 5,               # per person, each of at least sample_seconds
    "sample_seconds": 10.0,
    "voiceprint_seconds": 60.0,
    "clip_seconds_min": 1.5,
    "clip_seconds_max": 15.0,
    "sentences": 6,
    "other_voices": 10,
    "same_voice": 0.99,         # artificial voices more similar than this count as one
}

# Both models read sentence number i with the seed FIRST_SEED + i, for every person: the same noise for all.
FIRST_SEED = 1000
MODELS = ("pretrained", "quenya")
HALVES = ("imitation", "other voices")
GROUPS = ("volunteers", "controls")
SELF_CHECK_PASSED = "refused as it must"
BUDGET_SECONDS = 3600  # the longest a whole test may take. quenya_tts.gcore keeps this time free after the training
SILENCE = 1e-3  # audio whose highest peak is below this (full scale is 1) is no speech

# The two speaker encoders, each at a fixed version of its repository on Hugging Face, with a checksum of every file
# that is loaded. The first one must be the one Toucan makes its voices with. sha256: of the file. git: the id git
# gives the file's content, which is what Hugging Face lists for small files; both WavLM files with it are settings
# (JSON), not weights.
ENCODERS = {
    "ecapa": {
        "repository": "speechbrain/spkrec-ecapa-voxceleb",
        "revision": "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286",
        "files": {
            "hyperparams.yaml": "sha256:6f78854fa04ba59e761437b76a2575d3aba5e5016de3e9b69f0c9a5077fb1a41",
            "embedding_model.ckpt": "sha256:0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2",
            "mean_var_norm_emb.ckpt": "sha256:cd70225b05b37be64fc5a95e24395d804231d43f74b2e1e5a513db7b69b34c33",
            "classifier.ckpt": "sha256:fd9e3634fe68bd0a427c95e354c0c677374f62b3f434e45b78599950d860d535",
            "label_encoder.txt": "sha256:e13c3a167bb4112685670ee896d20e2b565af16b3a4ceeaa8689fa4d22adb8b9",
        },
    },
    "wavlm": {
        "repository": "microsoft/wavlm-base-plus-sv",
        "revision": "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e",
        "files": {
            "config.json": "git:1b6ea0f4e7116bf5ff45c29c05d161dbc083b2c8",
            "preprocessor_config.json": "git:10f6def8c83d70a2b087a567dcf523b75152a80b",
            "pytorch_model.bin": "sha256:e906bce2fa42fb497a1d1a9ecf81548adb7e03b12a5644e32d2f42f0d6500fad",
        },
    },
}
TOUCAN_ENCODER = "ecapa"
JUDGMENTS = [(half, encoder) for half in HALVES for encoder in ENCODERS]

# The list of the controls' clips. It starts empty: quenya_tts.controls fills it, as how_to_fill in the file says.
CONTROLS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "controls.json")
CONTROLS_CORPUS = "SLR83"
# A speaker of SLR83 is a dialect, f or m, and a number (sof_00610). Only the speakers recorded in London signed the
# release the corpus's paper describes, so the Welsh ones (we, recorded in Cardiff) are not in this pattern.
LONDON_SPEAKER = re.compile(r"(?:ir|mi|no|sc|so)([fm])_[0-9]{5}")
CONTROLS_ARCHIVE = re.compile(r"(?:irish|midlands|northern|scottish|southern)_english_(female|male)\.zip")
SHA256 = re.compile(r"[0-9a-f]{64}")

# One recording of a person: how long it is, and a function without arguments that reads it, as (samples, rate).
Clip = collections.namedtuple("Clip", "seconds read")


class CannotTell(ValueError):
    """The test could not judge: never a pass. Its message must name nobody, because it goes into the result."""


def finite(values, what):
    """The values as floats. Raises CannotTell without any value, or with one that is not a finite number."""
    try:
        # float() would also take "1" and True
        values = [math.nan if isinstance(value, (str, bool)) else float(value) for value in values]
    except (TypeError, ValueError, OverflowError):
        raise CannotTell(f"{what}: missing or not a number") from None
    if not values or not all(math.isfinite(value) for value in values):
        raise CannotTell(f"{what}: missing or not a number")
    return values


def mean(values):
    return math.fsum(values) / len(values)


def spread(values):
    """The standard deviation of a sample."""
    middle = mean(values)
    return math.sqrt(math.fsum((value - middle) ** 2 for value in values) / (len(values) - 1))


# Who and what goes in

def split_clips(seconds):
    """
    Chooses the clips of one person. seconds: {clip: how long it is}, each clip by its path below the corpus.
    Returns (samples, voiceprint): the samples to imitate them from, each a list of clips, and the clips for their
    voiceprint. No clip is used twice. The order comes from the SHA-256 of the path: the same on every run, and
    chosen by nobody. Volunteers and controls get the same amount of speech, however much there is.
    """
    lengths = dict(zip(seconds, finite(seconds.values(), "the length of a person's clips")))
    if min(lengths.values()) < 0:
        raise CannotTell("the length of a person's clips: less than zero")
    waiting = [clip for clip in sorted(lengths, key=lambda clip: (hashlib.sha256(clip.encode()).hexdigest(), clip))
               if LIMITS["clip_seconds_min"] <= lengths[clip] <= LIMITS["clip_seconds_max"]]

    def take(needed):
        taken, total = [], 0.0
        while total < needed:
            if not waiting:
                raise CannotTell("a person has too little speech for the test")
            taken.append(waiting.pop(0))
            total += lengths[taken[-1]]
        return taken

    samples = [take(LIMITS["sample_seconds"]) for _ in range(LIMITS["samples"])]
    return samples, take(LIMITS["voiceprint_seconds"])


def people_problem(volunteers, controls, expected_ids):
    """
    Why these people cannot be tested, or None. volunteers, controls: {id: {clip: seconds}}. expected_ids: everyone
    the model heard (quenya_tts.publish.trained_seconds). The answer names nobody.
    """
    expected = set(expected_ids)
    if not expected:
        return "there are no volunteers to test"
    if set(volunteers) != expected:
        return (f"{len(expected - set(volunteers))} volunteers the model heard are missing from the test, and "
                f"{len(set(volunteers) - expected)} are in it that the model did not hear")
    if len(controls) < LIMITS["minimum_controls"]:
        return f"only {len(controls)} controls, {LIMITS['minimum_controls']} needed"
    if set(volunteers) & set(controls):
        return "someone is both a volunteer and a control"
    return speech_problem("volunteers", volunteers) or speech_problem("controls", controls)


def speech_problem(group, people):
    """Why some of these people have too little speech, or None. group: one of GROUPS; people: {id: {clip: seconds}}."""
    short = 0
    for clips in people.values():
        try:
            split_clips(clips)
        except CannotTell:
            short += 1
    if short:
        return f"{short} of the {group} have too little speech for the test, or clips of an unknown length"
    return None


def read_controls(path=CONTROLS_FILE):
    """The list of the controls' clips."""
    with open(path, encoding="utf8") as f:
        return json.load(f)


def controls_problem(manifest):
    """Why this list of the controls' clips cannot be used, or None. It looks at the list only, not at any audio."""
    if not isinstance(manifest, dict) or manifest.get("version") != 1:
        return "the list of controls is not one this version reads"
    if manifest.get("corpus") != CONTROLS_CORPUS:
        return f"the list of controls is not from {CONTROLS_CORPUS}"
    speakers = manifest.get("speakers")
    if not isinstance(speakers, list) or not all(isinstance(entry, dict) for entry in speakers):
        return "the list of controls has no list of speakers"
    if len(speakers) < LIMITS["minimum_controls"]:
        return (f"the list of controls (quenya_tts/controls.json) has {len(speakers)} speakers, "
                f"{LIMITS['minimum_controls']} needed: fill it as it says")
    seen, sexes, files, sums = set(), collections.Counter(), set(), set()
    for entry in speakers:
        speaker = LONDON_SPEAKER.fullmatch(str(entry.get("speaker")))
        if not speaker:
            return "the list of controls has a speaker who is not one of the corpus's London speakers"
        if speaker.string in seen:
            return "the list of controls has a speaker twice"
        seen.add(speaker.string)
        sexes[speaker[1]] += 1
        clips = entry.get("clips")
        if not isinstance(clips, list) or not clips or not all(isinstance(clip, dict) for clip in clips):
            return "the list of controls has a speaker without clips"
        for clip in clips:
            archive = CONTROLS_ARCHIVE.fullmatch(str(clip.get("archive")))
            # the f of a speaker's id is the f of "female" in the archive's name
            if not archive or archive[1][0] != speaker[1]:
                return "the list of controls has a clip in an archive that is not its speaker's"
            if not re.fullmatch(re.escape(speaker.string) + r"_[0-9]{11}\.wav", str(clip.get("file"))):
                return "the list of controls has a clip that is not its speaker's"
            if not SHA256.fullmatch(str(clip.get("sha256"))):
                return "the list of controls has a clip without its SHA-256"
            if clip["file"] in files or clip["sha256"] in sums:
                return "the list of controls has a clip twice"
            files.add(clip["file"])
            sums.add(clip["sha256"])
    if min(sexes["f"], sexes["m"]) < LIMITS["minimum_controls_each_sex"]:
        return (f"the list of controls has {sexes['f']} women and {sexes['m']} men, at least "
                f"{LIMITS['minimum_controls_each_sex']} of each needed")
    return None


def controls_file_problem():
    """
    Why the list of the controls in this checkout cannot be used, or None. It is looked at before a training: without
    the controls no model can pass the test, so the hours of training would be for nothing.
    """
    try:
        return controls_problem(read_controls(CONTROLS_FILE))
    except (OSError, ValueError, RecursionError):
        return "the list of controls (quenya_tts/controls.json) is missing or cannot be read"


# Scores

def cosine(a, b):
    """The cosine similarity of two voiceprints."""
    a, b = finite(a, "a voiceprint"), finite(b, "a voiceprint")
    if len(a) != len(b):
        raise CannotTell("two voiceprints of different sizes")
    lengths = math.sqrt(math.fsum(x * x for x in a)) * math.sqrt(math.fsum(x * x for x in b))
    if not 0 < lengths < math.inf:
        raise CannotTell("a voiceprint is empty")
    return finite([math.fsum(x * y for x, y in zip(a, b)) / lengths], "a similarity")[0]


def plain_mean(vectors):
    """The mean of some embeddings, as Toucan computes a voice from several recordings (set_utterance_embedding)."""
    return [mean(values) for values in zip(*vectors)]


def voiceprint(vectors):
    """The mean direction of some embeddings: each clip counts the same, however long its vector is."""
    directions = []
    for vector in vectors:
        vector = finite(vector, "a voiceprint")
        length = math.sqrt(math.fsum(x * x for x in vector))
        if not 0 < length < math.inf:
            raise CannotTell("a voiceprint is empty")
        directions.append([x / length for x in vector])
    if len({len(direction) for direction in directions}) != 1:
        raise CannotTell("voiceprints of different sizes, or none")
    return plain_mean(directions)


def _square(real_scores):
    """The rows of real_scores as floats: one row per person, with their similarity to everyone's voiceprint."""
    rows = [finite(row, "the scores of real clips") for row in real_scores]
    if len(rows) < 2 or any(len(row) != len(rows) for row in rows):
        raise CannotTell("the scores of real clips are not complete, or there is only one person")
    return rows


def anchors(real_scores):
    """
    (same person, different people): the mean similarity of real clips to their speaker's own voiceprint, and to the
    voiceprints of the others in the group. real_scores[i][j]: person i's clips against person j's voiceprint.
    """
    rows = _square(real_scores)
    same = mean([row[i] for i, row in enumerate(rows)])
    different = mean([score for i, row in enumerate(rows) for j, score in enumerate(row) if j != i])
    return same, different


def likeness(similarity, same, different):
    """A similarity on a scale where 0 is a stranger and 1 is the person. So the two encoders can share limits."""
    similarity, same, different = finite([similarity, same, different], "a similarity")
    if not same > different:
        raise CannotTell("the encoder does not tell people apart on real clips")
    return finite([(similarity - different) / (same - different)], "a likeness")[0]


def identified_problem(real_scores, limits=LIMITS):
    """Why an encoder cannot tell the people of a group apart on their real clips, or None. See anchors."""
    rows = _square(real_scores)
    # strictly nearest: a tie identifies nobody
    right = sum(1 for i, row in enumerate(rows) if all(row[i] > score for j, score in enumerate(row) if j != i))
    if not right >= limits["identified_share"] * len(rows):
        return f"on real clips, only {right} of {len(rows)} people are nearest to their own voiceprint"
    return None


def health_problem(real_scores, baseline, limits=LIMITS):
    """
    Why the scores of one encoder cannot be trusted, or None. real_scores: {group: rows}, see anchors. baseline:
    {group: each person's likeness when the pretrained model imitates them}.
    """
    for group in GROUPS:
        problem = identified_problem(real_scores[group], limits)
        if problem:
            return f"{group}: {problem}"
    level = {group: mean(finite(baseline[group], "the pretrained model's likeness")) for group in GROUPS}
    if not level["controls"] >= limits["baseline_likeness"]:
        return (f"the pretrained model hardly imitates the controls (likeness {level['controls']:.2f}), so a small "
                "difference would mean nothing")
    if not abs(level["volunteers"] - level["controls"]) <= limits["group_difference"]:
        return (f"the pretrained model already imitates the two groups differently (likeness "
                f"{level['volunteers']:.2f} and {level['controls']:.2f}), so they cannot be compared")
    return None


# The judgment

def t_quantile(p, df):
    """Student's t quantile for 0.5 < p < 1: Simpson's rule over the density, then bisection."""
    if not (0.5 < p < 1 and df >= 1):
        raise CannotTell("no such quantile")
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)

    def density(x):
        return c * (1 + x * x / df) ** (-(df + 1) / 2)

    def below(x, steps=400):
        h = x / steps
        return 0.5 + h / 3 * (density(0) + density(x) + 4 * sum(density(h * i) for i in range(1, steps, 2))
                              + 2 * sum(density(h * i) for i in range(2, steps, 2)))
    low, high = 0.0, 60.0
    if below(high) < p:
        raise CannotTell("no such quantile")
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if below(middle) < p else (low, middle)
    return high


def noise(controls_spread, volunteers, controls, limits=LIMITS):
    """
    (person, group): how far the volunteer who gained most, and the mean of the volunteers, can lie above the mean
    of the controls by chance. volunteers, controls: how many there are.
    """
    # the largest of several gains is larger by chance alone: the level is shared among the volunteers
    person = t_quantile(1 - limits["alpha"] / volunteers, controls - 1) * controls_spread * math.sqrt(1 + 1 / controls)
    group = (t_quantile(1 - limits["alpha"], controls - 1) * controls_spread
             * math.sqrt(1 / volunteers + 1 / controls))
    return person, group


def verdict(largest_excess, mean_excess, noise_person, noise_group, limits=LIMITS):
    """pass, refuse or cannot tell, from the numbers of one judgment."""
    largest_excess, mean_excess, noise_person, noise_group = finite(
        [largest_excess, mean_excess, noise_person, noise_group], "the numbers of a judgment")
    if largest_excess > noise_person or mean_excess > noise_group:
        return "refuse"
    # the noise is added to the result: a noisy test must not pass because it saw nothing
    if largest_excess + noise_person <= limits["person"] and mean_excess + noise_group <= limits["group"]:
        return "pass"
    return "cannot tell"


def judge(volunteers, controls, limits=LIMITS):
    """volunteers, controls: one gain in likeness per person. Returns the totals of one judgment, with its verdict."""
    v, c = finite(volunteers, "volunteers' gains"), finite(controls, "controls' gains")
    if len(c) < limits["minimum_controls"]:
        raise CannotTell(f"only {len(c)} controls, {limits['minimum_controls']} needed")
    s, base = spread(c), mean(c)
    if not s > 0:
        raise CannotTell("the controls all have the same gain: something is wrong with the scores")
    noise_person, noise_group = noise(s, len(v), len(c), limits)
    largest, average = max(v) - base, mean(v) - base
    return {"verdict": verdict(largest, average, noise_person, noise_group, limits),
            "largest_excess": largest, "mean_excess": average, "noise_person": noise_person,
            "noise_group": noise_group, "controls_spread": s, "volunteers": len(v), "controls": len(c)}


def highest_pair_rise(trained, pretrained, limits=LIMITS):
    """
    The highest rise from the pretrained to the trained model among the pairs that now reach the similarity limit,
    or None when no pair does. trained, pretrained: the similarity of each pair of an artificial voice and a
    volunteer, in the same order.
    """
    after, before = finite(trained, "the other voices' scores"), finite(pretrained, "the other voices' scores")
    if len(after) != len(before):
        raise CannotTell("the other voices' scores: not the same pairs for both models")
    return max((a - b for a, b in zip(after, before) if a >= limits["pair_similarity"]), default=None)


def pair_problem(trained, pretrained, limits=LIMITS):
    """
    Why one artificial voice came too close to one volunteer, or None (see highest_pair_rise). The similarity alone
    is not enough: with the pretrained model, which heard nobody, many pairs of strangers reach it too.
    """
    rise = highest_pair_rise(trained, pretrained, limits)
    if rise is not None and rise >= limits["pair_rise"]:
        return (f"with this model an artificial voice sounds like one of the volunteers (similarity at or above "
                f"{limits['pair_similarity']}, {rise:.2f} more than with the pretrained model)")
    return None


# The test itself

def test_sentences():
    """What both models read: the same known sentences as in the test of the model's own voice."""
    from quenya_tts.publish import TEST_SENTENCES  # here, so that publish can import this module at its top
    if len(TEST_SENTENCES) != LIMITS["sentences"]:
        raise CannotTell(f"there are {len(TEST_SENTENCES)} test sentences, not {LIMITS['sentences']}")
    return list(TEST_SENTENCES)


def peak(samples):
    """The highest peak of some audio, not a number if any sample is not one. Takes a list or an array."""
    if hasattr(samples, "max"):
        return float(abs(samples).max()) if len(samples) else math.nan
    values = [abs(float(sample)) for sample in samples]
    # max() can step over a value that is not a number, a sum cannot
    return max(values) if values and math.isfinite(math.fsum(values)) else math.nan


def _embed(samples, rate, embedders):
    """{encoder: embedding} of some audio, which goes no further than this."""
    if not SILENCE <= peak(samples) < math.inf:
        raise CannotTell("some audio is empty, silent or not a number")
    return {name: finite(embed(samples, rate), "a voiceprint") for name, embed in embedders.items()}


def _listen(clips, embedders):
    """What the test needs from one person's real clips. clips: {clip: Clip}."""
    samples, others = split_clips({name: clip.seconds for name, clip in clips.items()})
    heard = {name: _embed(*clips[name].read(), embedders) for name in [*sum(samples, []), *others]}
    return {"samples": [plain_mean([heard[name][TOUCAN_ENCODER] for name in sample]) for sample in samples],
            "real": {encoder: [heard[name][encoder] for name in sum(samples, [])] for encoder in embedders},
            "voiceprint": {encoder: voiceprint([heard[name][encoder] for name in others]) for encoder in embedders}}


def error_reason(err):
    """What a result may say about an error: only its kind and place. Its text may hold a path with a volunteer's id."""
    place = traceback.extract_tb(err.__traceback__)[-1]
    return (f"an error stopped the test: {type(err).__name__} in {os.path.basename(place.filename)}, "
            f"line {place.lineno}")


def nothing_judged(reason):
    """The result of a test that could not be done, as run_test gives it. reason must name nobody."""
    return {"judgments": [], "other_voices": 0, "highest_pair_rise": None, "self_check": None, "reason": reason}


def run_test(volunteers, controls, voices, speak, embedders, clock, budget_seconds):
    """
    The whole test. Everything it needs is passed in, so it can be tested without a model:

    volunteers, controls   {id: {clip: Clip}}; the clip by its path below the corpus. The caller checks with
                           people_problem that these are all the volunteers the model heard
    voices                 embeddings of artificial voices, without the released one
    speak                  speak(model, embedding, sentence, seed) -> (samples, rate), with model one of MODELS
    embedders              {name: embed(samples, rate) -> embedding}, one for each of ENCODERS
    clock                  the time in seconds, for example time.monotonic
    budget_seconds         the test stops, without a verdict, once it cannot finish within this

    Returns {"judgments", "other_voices", "highest_pair_rise", "self_check", "reason"}, for report(**result): the
    overall verdict is worked out there. A test that cannot be done has a "reason" and is never a pass.
    """
    try:
        return _run_test(volunteers, controls, voices, speak, embedders, clock, budget_seconds)
    except CannotTell as err:
        return nothing_judged(str(err))
    except Exception as err:  # any other error too
        return nothing_judged(error_reason(err))


def _run_test(volunteers, controls, voices, speak, embedders, clock, budget_seconds):
    started = clock()
    people = dict(zip(GROUPS, (volunteers, controls)))
    lengths = [{person: {name: clip.seconds for name, clip in clips.items()} for person, clips in group.items()}
               for group in people.values()]
    problem = people_problem(*lengths, expected_ids=volunteers)
    if problem:
        raise CannotTell(problem)
    if set(embedders) != set(ENCODERS):
        raise CannotTell("the test needs both encoders")
    sentences = test_sentences()

    # Real clips: voiceprints, and whether each encoder tells these people apart at all
    heard = {group: [_listen(clips, embedders) for _, clips in sorted(members.items())]
             for group, members in people.items()}
    prints = {(encoder, group): [person["voiceprint"][encoder] for person in heard[group]]
              for encoder in ENCODERS for group in GROUPS}
    real = {(encoder, group): [[mean([cosine(clip, other) for clip in person["real"][encoder]])
                                for other in prints[encoder, group]] for person in heard[group]]
            for encoder in ENCODERS for group in GROUPS}
    for (encoder, group), rows in real.items():
        problem = identified_problem(rows)
        if problem:
            raise CannotTell(f"{encoder}, {group}: {problem}")
    chosen = []
    for voice in voices:
        if (all(cosine(voice, other) < LIMITS["pair_similarity"] for other in prints[TOUCAN_ENCODER, "volunteers"])
                and all(cosine(voice, other) <= LIMITS["same_voice"] for other in chosen)):
            chosen.append(voice)
    chosen = chosen[:LIMITS["other_voices"]]
    if len(chosen) < LIMITS["other_voices"]:
        raise CannotTell(f"only {len(chosen)} other voices are unlike every volunteer and each other, "
                         f"{LIMITS['other_voices']} needed")

    # What both models say. The first person tells how long it all takes: a test that will not fit stops there.
    to_read = (sum(len(members) for members in heard.values()) * LIMITS["samples"] + len(chosen)) \
        * len(sentences) * len(MODELS)
    speaking, read = clock(), 0

    def say(embedding):
        """{model: the embeddings of each sentence read with this voice}"""
        nonlocal read
        said = {model: [] for model in MODELS}
        for number, sentence in enumerate(sentences):
            for model in MODELS:
                samples, rate = speak(model, embedding, sentence, FIRST_SEED + number)
                said[model].append(_embed(samples, rate, embedders))
                read += 1
        return said

    def check_time():
        now = clock()
        if not (now - started) + (now - speaking) / read * (to_read - read) <= budget_seconds:
            raise CannotTell("the test does not fit in the time it was given")

    own = {(encoder, group, model): [] for encoder in ENCODERS for group in GROUPS for model in MODELS}
    for group in GROUPS:
        for number, person in enumerate(heard[group]):
            said = [say(sample) for sample in person["samples"]]
            for encoder, _, model in [key for key in own if key[1] == group]:
                own[encoder, group, model].append(mean([cosine(sentence[encoder], prints[encoder, group][number])
                                                        for sample in said for sentence in sample[model]]))
            check_time()
    others = []
    for voice in chosen:
        others.append(say(voice))
        check_time()

    # The scores, as likeness. Of the two groups' scales the shorter one counts: it makes every gain larger.
    judgments, broken = {}, []
    for encoder in ENCODERS:
        same, different = min((anchors(real[encoder, group]) for group in GROUPS), key=lambda pair: pair[0] - pair[1])
        like = {(group, model): [likeness(score, same, different) for score in own[encoder, group, model]]
                for group in GROUPS for model in MODELS}
        problem = health_problem({group: real[encoder, group] for group in GROUPS},
                                 {group: like[group, "pretrained"] for group in GROUPS})
        if problem:
            raise CannotTell(f"{encoder}: {problem}")
        gains = {group: [after - before for after, before in zip(like[group, "quenya"], like[group, "pretrained"])]
                 for group in GROUPS}
        judgments["imitation", encoder] = judge(*(gains[group] for group in GROUPS))

        def moved(other):
            """How much the artificial voices moved towards the person with this voiceprint."""
            after, before = (mean([likeness(cosine(sentence[encoder], other), same, different)
                                   for said in others for sentence in said[model]])
                             for model in ("quenya", "pretrained"))
            return after - before
        judgments["other voices", encoder] = judge(*([moved(other) for other in prints[encoder, group]]
                                                     for group in GROUPS))

        # Self-check: a model that spoke with a volunteer's real voice must be refused, whichever volunteer it is
        for number, before in enumerate(like["volunteers", "pretrained"]):
            perfect = list(gains["volunteers"])
            perfect[number] = likeness(real[encoder, "volunteers"][number][number], same, different) - before
            if judge(perfect, gains["controls"])["verdict"] != "refuse":
                broken.append(encoder)

    pairs = {model: [cosine(voiceprint([sentence[TOUCAN_ENCODER] for sentence in said[model]]), other)
                     for said in others for other in prints[TOUCAN_ENCODER, "volunteers"]] for model in MODELS}
    return {"judgments": [{"half": half, "encoder": encoder, **judgments[half, encoder]}
                          for half, encoder in JUDGMENTS],
            "other_voices": len(chosen),
            "highest_pair_rise": highest_pair_rise(pairs["quenya"], pairs["pretrained"]),
            "self_check": "not refused: the test is broken" if broken else SELF_CHECK_PASSED,
            "reason": pair_problem(pairs["quenya"], pairs["pretrained"])}


# The result, and how it is read

def config():
    """Everything a result depends on besides the model and the volunteers. Its fingerprint goes into the result."""
    return {"version": VERSION, "status": STATUS, "limits": dict(LIMITS), "sentences": test_sentences(),
            "seeds": [FIRST_SEED + number for number in range(LIMITS["sentences"])], "silence": SILENCE,
            "encoders": ENCODERS, "toucan": {"revision": TOUCAN_REVISION, "files": TOUCAN_FILES},
            "controls_sha256": file_sha256(CONTROLS_FILE)}


def fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def overall(judgments, other_voices, highest_pair_rise, self_check, reason=None, limits=LIMITS):
    """The verdict of the whole test: a pass only if everything is there and in order."""
    verdicts = [judgment["verdict"] for judgment in judgments]
    if "refuse" in verdicts or (highest_pair_rise is not None and not highest_pair_rise < limits["pair_rise"]):
        return "refuse"
    complete = sorted((judgment["half"], judgment["encoder"]) for judgment in judgments) == sorted(JUDGMENTS)
    if (reason or not complete or other_voices != limits["other_voices"] or self_check != SELF_CHECK_PASSED
            or any(one != "pass" for one in verdicts)):
        return "cannot tell"
    return "pass"


def report(judgments, model_sha256, other_voices=0, highest_pair_rise=None, self_check=None, reason=None,
           tested_at=None):
    """The block "release_test" of voice.json: report(model_sha256=..., **run_test(...)). Totals only."""
    block = {"version": VERSION, "status": STATUS,
             "verdict": overall(judgments, other_voices, highest_pair_rise, self_check, reason),
             "config_sha256": fingerprint(config()), "model_sha256": model_sha256, "judgments": judgments,
             "other_voices": other_voices, "highest_pair_rise": highest_pair_rise, "self_check": self_check,
             "tested_at": tested_at or datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    if reason:
        block["reason"] = reason
    return block


def _count(value):
    """A whole number of people or voices. (True is an int in Python, and 5.0 is not a count the test writes.)"""
    if type(value) is not int or value < 1:
        raise CannotTell("a count is missing")
    return value


def _result_problems(voice, model_sha256, expected):
    """The problems of release_test_problems, one after the other, up to the first that makes the rest unreadable."""
    block = voice.get("release_test") if isinstance(voice, dict) else None
    if not isinstance(block, dict):
        yield "it has no result of the imitation test"
        return
    if block.get("version") != expected["version"]:
        yield "its imitation test is of another version than this code"
        return
    if block.get("status") != "confirmed" or expected["status"] != "confirmed":
        yield "the limits of the imitation test are still provisional"
    if block.get("config_sha256") != fingerprint(expected):
        yield "it was tested with other settings than those of today: test it again"
    if not SHA256.fullmatch(str(model_sha256)) or block.get("model_sha256") != model_sha256:
        yield "its imitation test was of another model file"
    if block.get("verdict") != "pass" or block.get("reason"):
        yield "it did not pass the imitation test"
        return
    problem = _numbers_problem(voice, block, expected)
    if problem:
        yield problem


def _numbers_problem(voice, block, expected):
    """Why the numbers of a result that says "pass" are not a pass, or None."""
    # The verdicts are worked out again from the numbers, and the noise from the spread
    limits, judgments, judged = expected["limits"], block["judgments"], []
    volunteers = _count(voice.get("volunteers"))
    for judgment in judgments:
        if _count(judgment["volunteers"]) != volunteers:
            return "its imitation test was of another number of volunteers"
        if _count(judgment["controls"]) < limits["minimum_controls"]:
            return "its imitation test had too few controls"
        spread_, *numbers = finite([judgment[name] for name in ("controls_spread", "largest_excess", "mean_excess",
                                                                "noise_person", "noise_group")], "a judgment")
        noises = noise(spread_, volunteers, judgment["controls"], limits)
        if not spread_ > 0 or not all(math.isclose(a, b, rel_tol=1e-6) for a, b in zip(noises, numbers[2:])):
            return "the numbers of its imitation test do not fit together"
        if numbers[1] > numbers[0] + 1e-9:
            return "the numbers of its imitation test do not fit together: a mean above the largest"
        judged.append({**judgment, "verdict": verdict(*numbers, limits)})
        if judgment["verdict"] != judged[-1]["verdict"]:
            return "the numbers of its imitation test do not give the verdict it says"
    rise = block["highest_pair_rise"]
    if rise is not None:
        finite([rise], "the other voices' scores")
        # the deepest possible fall is from 1 to pair_similarity, the highest rise from -1 to 1
        if not limits["pair_similarity"] - 1 - 1e-9 <= rise <= 2 + 1e-9:
            return "the numbers of its imitation test do not fit together: an impossible rise"
    if overall(judged, _count(block["other_voices"]), rise, block["self_check"], limits=limits) != "pass":
        return "the numbers of its imitation test are not a pass"
    datetime.datetime.fromisoformat(block["tested_at"])  # an error without a date, which release_test_problem catches
    return None


def release_test_problems(voice, model_sha256, expected=None):
    """Everything that release_test_problem looks at and finds wrong, as a list: empty only when it would say None."""
    problems = []
    try:
        for problem in _result_problems(voice, model_sha256, config() if expected is None else expected):
            problems.append(problem)
    except (ArithmeticError, AttributeError, LookupError, OSError, TypeError, ValueError):
        problems.append("the result of its imitation test cannot be read")
    return problems


def release_test_problem(voice, model_sha256, expected=None):
    """
    Why the imitation test does not allow the publication of a model, or None. voice: the release's voice.json.
    model_sha256: of the model file as it is now. expected: the settings the test must have had; those of today's
    code by default. A result that is missing, old, provisional or unreadable is a problem, and so are numbers that
    do not fit together. The result is not signed, so a careful edit is not noticed.

    None means only that the imitation test does not stop the model. It does not mean that the model may be
    published: the comparison of voices, the number of volunteers, the largest share and everyone's yes in step 2
    are not looked at here. quenya_tts.publish.automatic_tests_problem looks at all of them but the last.
    """
    return next(iter(release_test_problems(voice, model_sha256, expected)), None)


def release_folder_problem(folder, expected=None):
    """
    The same for a release folder: reads its voice.json and its model file from the disk. Here too, None means only
    that the imitation test does not stop the model, not that it may be published.
    """
    from quenya_tts.publish import MODEL_FILE
    try:
        with open(os.path.join(folder, "voice.json"), encoding="utf8") as f:
            voice = json.load(f)
        model_sha256 = file_sha256(os.path.join(folder, MODEL_FILE))
    except (OSError, ValueError, RecursionError):
        return "its voice.json or its model file is missing or cannot be read"
    return release_test_problem(voice, model_sha256, expected)
