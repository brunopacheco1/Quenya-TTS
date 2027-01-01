"""
The imitation check: does a Quenya model imitate its volunteers much better than the model it started from?

Toucan can imitate any voice from a few seconds of it, and so can the pretrained model that a Quenya model starts
from. So the check looks at the difference. Both models read the same sentences with a sample of a volunteer's voice,
and a speaker encoder says how close each comes to other recordings of the same volunteer. That volunteer's gain is
the mean closeness of the Quenya model minus that of the pretrained model. The model is not released when anybody's
gain is above LIMIT, or when anything is missing, silent or not a number.

A volunteer is only compared with their own voice, never with another volunteer's.

What it cannot do: it is one small measurement with one encoder. Passing it does not mean that the model cannot imitate
a volunteer: the pretrained model already can, a little. LIMIT comes from one small measurement with synthetic voices:
strangers were 0.20 similar and the same person 0.82, and another seed alone moved a result by 0.011. So 0.15 is about
a quarter of the way from a stranger to the person. Look at it again with the first real model.

This module is Python only (no numpy, no torch): quenya_tts.gcore and quenya_tts.volunteers run without them.
quenya_tts.imitation_toucan loads the models. No audio and no voiceprint is saved.
"""

import collections
import hashlib
import math
import os
import traceback

from quenya_tts.toucan import TOUCAN_FILES

LIMIT = 0.15  # the largest gain in cosine similarity that one volunteer may have. No option changes it
SAMPLES = 3  # per volunteer, each of at least SAMPLE_SECONDS
SAMPLE_SECONDS = 10.0
VOICEPRINT_SECONDS = 30.0
CLIP_SECONDS = (1.5, 15.0)  # shorter and longer clips are not used
FIRST_SEED = 1000  # both models read sentence number i with the seed FIRST_SEED + i: the same noise for both
SILENCE = 1e-3  # audio whose highest peak is below this (full scale is 1) is no speech
MODELS = ("pretrained", "quenya")

# The speaker encoder Toucan makes its voices with, at a fixed version of its repository on Hugging Face, with the
# SHA-256 of every file that is loaded
ENCODER = "speechbrain/spkrec-ecapa-voxceleb"
ENCODER_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
ENCODER_FILES = {
    "hyperparams.yaml": "6f78854fa04ba59e761437b76a2575d3aba5e5016de3e9b69f0c9a5077fb1a41",
    "embedding_model.ckpt": "0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2",
    "mean_var_norm_emb.ckpt": "cd70225b05b37be64fc5a95e24395d804231d43f74b2e1e5a513db7b69b34c33",
    "classifier.ckpt": "fd9e3634fe68bd0a427c95e354c0c677374f62b3f434e45b78599950d860d535",
    "label_encoder.txt": "e13c3a167bb4112685670ee896d20e2b565af16b3a4ceeaa8689fa4d22adb8b9",
}

# One recording of a volunteer: how long it is, and a function without arguments that reads it, as (samples, rate).
Clip = collections.namedtuple("Clip", "seconds read")


class CheckFailed(ValueError):
    """The check could not be done: never a pass. Its message must name nobody, because it is written down."""


def finite(values, what):
    """The values as floats. Raises CheckFailed without any value, or with one that is not a finite number."""
    try:
        # float() would also take "1" and True
        values = [math.nan if isinstance(value, (str, bool)) else float(value) for value in values]
    except (TypeError, ValueError, OverflowError):
        raise CheckFailed(f"{what}: missing or not a number") from None
    if not values or not all(math.isfinite(value) for value in values):
        raise CheckFailed(f"{what}: missing or not a number")
    return values


def mean(values):
    return math.fsum(values) / len(values)


def split_clips(seconds):
    """
    Chooses the clips of one volunteer. seconds: {clip: how long it is}, each clip by its path below the download.
    Returns (samples, voiceprint): the samples to imitate them from, each a list of clips, and the clips for their
    voiceprint. No clip is used twice. The order comes from the SHA-256 of the path: the same on every run, and
    chosen by nobody.
    """
    lengths = dict(zip(seconds, finite(seconds.values(), "the length of a volunteer's clips")))
    waiting = [clip for clip in sorted(lengths, key=lambda clip: hashlib.sha256(clip.encode()).hexdigest())
               if CLIP_SECONDS[0] <= lengths[clip] <= CLIP_SECONDS[1]]

    def take(needed):
        taken = []
        while sum(lengths[clip] for clip in taken) < needed:
            if not waiting:
                raise CheckFailed("a volunteer has too little speech for the check")
            taken.append(waiting.pop(0))
        return taken
    return [take(SAMPLE_SECONDS) for _ in range(SAMPLES)], take(VOICEPRINT_SECONDS)


def cosine(a, b):
    """The cosine similarity of two speaker embeddings."""
    if len(a) != len(b):
        raise CheckFailed("two speaker embeddings of different sizes")
    return finite([math.fsum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))], "a similarity")[0]


def gain(clips, speak, embed, sentences):
    """How much closer the Quenya model comes to one volunteer's voice than the pretrained one. See largest_gain."""
    def heard(samples, rate):
        """The speaker embedding of some audio."""
        peaks = [abs(float(sample)) for sample in samples]
        # max() can step over a value that is not a number, a sum cannot
        if not math.isfinite(math.fsum(peaks)) or not max(peaks, default=0) >= SILENCE:
            raise CheckFailed("some audio is empty, silent or not a number")
        return embed(samples, rate)

    def voice(names):
        """The mean embedding of some clips, as Toucan computes a voice from several recordings."""
        return [mean(values) for values in zip(*(heard(*clips[name].read()) for name in names), strict=True)]
    samples, others = split_clips({name: clip.seconds for name, clip in clips.items()})
    own, closeness = voice(others), {model: [] for model in MODELS}
    for sample in map(voice, samples):
        for number, sentence in enumerate(sentences):
            for model in MODELS:
                said = heard(*speak(model, sample, sentence, FIRST_SEED + number))
                closeness[model].append(cosine(said, own))
    return mean(closeness["quenya"]) - mean(closeness["pretrained"])


def largest_gain(volunteers, speak, embed, sentences):
    """
    The gain of the volunteer who gained most. Everything is passed in, so it can be tested without a model:

    volunteers   {id: {clip: Clip}}, everyone the model heard; the clip by its path below the download
    speak        speak(model, embedding, sentence, seed) -> (samples, rate), with model one of MODELS
    embed        embed(samples, rate) -> speaker embedding
    """
    return max(finite([gain(clips, speak, embed, sentences) for clips in volunteers.values()], "the volunteers' gains"))


def error_reason(err):
    """What may be written down about an error: only its kind and place. Its text may hold a path with an id."""
    place = traceback.extract_tb(err.__traceback__)[-1]
    return (f"an error stopped it: {type(err).__name__} in {os.path.basename(place.filename)}, line {place.lineno}")


def record(gained, volunteers, sentences, model_sha256):
    """The block "imitation_check" of voice.json. gained: the largest gain, or None. volunteers: how many."""
    return {"limit": LIMIT, "largest_gain": gained, "volunteers": volunteers, "samples": SAMPLES,
            "sentences": sentences, "encoder": f"{ENCODER}@{ENCODER_REVISION}",
            "pretrained_sha256": TOUCAN_FILES["ToucanTTS.pt"], "model_sha256": model_sha256}


def problems(voice, sentences, model_sha256):
    """
    What keeps a voice.json from showing that this model file passed the check as it is today: a list of texts. The
    result is not signed, so a careful edit is not noticed.
    """
    block = voice.get("imitation_check")
    if not isinstance(block, dict):
        return ["it has no result of the imitation check"]
    found, expected = [], record(block.get("largest_gain"), voice.get("volunteers"), sentences, model_sha256)
    for name, what in (("model_sha256", "model file"), ("volunteers", "number of volunteers")):
        if block.get(name) != expected[name]:
            found.append(f"its imitation check was of another {what}")
    try:
        # a difference of two similarities is never below -2
        passed = -2 <= finite([block.get("largest_gain")], "the largest gain")[0] <= LIMIT and "reason" not in block
    except CheckFailed:
        passed = False
    if not passed:
        found.append("it did not pass the imitation check")
    elif {**block, "model_sha256": model_sha256, "volunteers": voice.get("volunteers")} != expected:
        found.append("its imitation check was done with other settings than those of today")
    return found
