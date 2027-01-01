"""
Prepares a trained Quenya model for release, so that it speaks with an artificial voice and not with the voice
of any volunteer. It never makes a model publishable: that needs the yes of every volunteer in it (see below).

Toucan saves the speaker of the first training clip as a checkpoint's default voice. A checkpoint released as it
is would therefore read with a volunteer's voice. This step replaces that voice with an artificial one from
Toucan's voice generator (a GAN that makes speaker embeddings for voices that do not exist), after checking that
it does not sound like any volunteer: its speaker embedding must be less similar to each volunteer's than
SpeechBrain's own same-speaker threshold. The released file holds only the model weights, its config and that
voice, next to the model card, the licence and the credits (the names volunteers gave on the site).

A model can still sound like a volunteer when it speaks, even with an artificial voice, because it learned from
their recordings. So the model then reads a few fixed Quenya sentences, and the voice of that audio must also
stay below the threshold for every volunteer. If it does not, the model file is deleted and nothing is released. Until
then the file is kept in the system's temporary folder (TMPDIR), never in the output folder. A similarity that is
not a number, or no volunteer to compare with, is never a pass.

All of this is the voice comparison. The other automatic check is the imitation check (quenya_tts.imitation): the
model must not imitate any volunteer much better than the pretrained model it started from. If it does, or if the check
cannot be done, the model file is deleted, and only the numbers and the reason are written next to the output folder
(release/ gives release-test.json).

It also refuses:
- a model whose training was a test (quenya_tts.train --no-release): it can never be published;
- a model trained on anything but the public corpora (training.json, written by quenya_tts.train);
- a model trained on other recordings than the download it is given (--voices): the checks below would then
  look at the wrong voices. training.json lists the recordings of the gated download the model was trained on;
- while MODEL_LICENSE.md still lacks the licence's full text;
- a group that is too small: fewer than 5 volunteers, or one volunteer with more than 50% of the speech. These are
  hard limits: no option lifts them, and the site's rules (rules.json in the download) can only make them stricter.

voice.json in the release records the results and the SHA-256 of the model file. It is made to go out with the
model, so it holds only the fields listed here (VOICE_FIELDS): never an id, or the name of a recording. The full
ids of the volunteers stay in training.json, which is private.

A release is NOT a model that may be published. Volunteers agreed to training and testing only (step 1). In step 2
everyone whose recordings trained the model hears it and says yes to that exact file: quenya_tts.model_tests
decides that, not this module. The other conditions are listed in README.md, under "What is published, and when". The
model and audio made with it are published together, and nothing made with it before.

Use the download the model was trained on (on the GPU machine, the run's own):
    python -m quenya_tts.volunteers download -o ~/volunteers --for-training --series <name>
    python -m quenya_tts.publish --precheck --voices ~/volunteers     # before training: could it be released?
    python -m quenya_tts.publish Models/ToucanTTS_Quenya/best.pt --voices ~/volunteers -o release/
    python -m quenya_tts.publish --check release/     # did this exact file pass both automatic checks?

--precheck only looks at what is known before any training (the licence text, the size of the group, and whether there
is enough speech for the imitation check), so that hours on a GPU are not spent on a model that cannot be released. It
needs no other package than Python itself.
With --no-release it looks at the download for a test instead (quenya_tts.train --no-release): such a model can never
be published, so the download may hold one volunteer only, the maintainer.

--check reads a finished release from the disk, prints everything that is missing, or too much in it, and ends with exit
code 1 as long as anything is. Exit code 0 is not a yes to publishing: it says nothing about step 2.

Then check a reading of the release, which must say "watermarked by Quenya-TTS":
    python -m quenya_tts.read "Elen síla lúmenn' omentielvo" --model release/quenya_tts.pt -o release/sample.wav
    python -m quenya_tts.watermark check release/sample.wav
"""

import argparse
import csv
import datetime
import functools
import glob
import json
import math
import os
import re
import shutil
import tempfile
import wave

from quenya_tts import imitation

# SpeechBrain's verification threshold for its ECAPA speaker embeddings: above this cosine similarity two
# recordings count as the same speaker. The released voice must stay below it for every volunteer.
SAME_SPEAKER_THRESHOLD = 0.25
# How many artificial voices to try, and how many recordings per volunteer to compare with
CANDIDATES = 50
CLIPS_PER_VOLUNTEER = 20
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEASE_FILES = ["MODEL_CARD.md", "MODEL_LICENSE.md"]
MODEL_FILE = "quenya_tts.pt"
# The start of the label that quenya_tts.watermark.write_generated puts into a WAV file. Copied here, because that module
# needs numpy: a WAV without it may be a recording of a person.
AI_LABEL = b"AI-generated speech made with Quenya-TTS"
# The smallest group of a release, and the most of the speech one volunteer may have: what volunteers are promised,
# without exception. The site's rules (rules.json in the download) count only where they are stricter.
MINIMUM_VOLUNTEERS = 5
MAXIMUM_SHARE_PERCENT = 50.0
# Everything voice.json may hold. It is published with the model, so a new field is added here on purpose, after
# checking that it says nothing about any one volunteer.
VOICE_FIELDS = ("voice", "volunteers_compared", "highest_similarity", "threshold", "model_audio_highest_similarity",
                "model_audio_sentences", "volunteers", "largest_share_percent", "rules", "model_sha256",
                "recordings_fetched_at", "training", "imitation_check", "prepared_at")
# ... and what it takes from training.json, which itself is private
TRAINING_FIELDS = ("corpora", "public")
RUN_FIELDS = ("started_at", "downloaded_at", "corpora")
# The sentence MODEL_LICENSE.md holds until the licence's full text is added
LICENCE_MISSING = "Before the first release, add the licence's full text"
# What the model reads for both automatic checks: known texts, together about half a minute of speech, so that the
# speaker embedding has enough to go on
TEST_SENTENCES = [
    "Elen síla lúmenn' omentielvo.",
    "Ma quetilyë Quenya? Quetin Quenya.",
    "Ai! laurië lantar lassi súrinen, yéni únótimë ve rámar aldaron!",
    "Ar Sindanóriello caita mornië i falmalinnar imbë met.",
    "Namárië! Nai hiruvalyë Valimar. Nai elyë hiruva. Namárië!",
    "Et Eärello Endorenna utúlien. Sinome maruvan ar Hildinyar tenn' Ambar-metta!",
]


def training_info(checkpoint):
    """The training.json next to a checkpoint, or None."""
    path = os.path.join(os.path.dirname(os.path.abspath(checkpoint)), "training.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf8") as f:
        return json.load(f)


def release_problem(info):
    """Why a model with this training.json cannot be released, or None."""
    from quenya_tts.corpora import PUBLIC_CORPORA
    if info is None:
        return ("there is no training.json next to the checkpoint, so it is unknown what it was trained on; "
                "train it with quenya_tts.train")
    # the mark of quenya_tts.train --no-release (NEVER_PUBLISH there); anything but a plain "false" counts as it
    if info.get("never_publish", False) is not False:
        return ("it was trained for a test only (--no-release), or from a checkpoint of such a test, and can never be "
                "published; train a new model from the start")
    other = sorted(set(info.get("corpora", [])) - set(PUBLIC_CORPORA))
    if other or not info.get("public"):
        return f"it was trained on corpora that may not be published: {', '.join(other) or 'unknown'}"
    return None


def licence_problem(path=os.path.join(REPO_DIR, "MODEL_LICENSE.md")):
    """Why the model licence cannot go into a release yet, or None."""
    with open(path, encoding="utf8") as f:
        # the sentence may be broken over lines, and an editor may have curled the apostrophe
        text = " ".join(f.read().replace("\u2019", "'").split())
    if LICENCE_MISSING in text:
        return f"{os.path.basename(path)} does not hold the licence's full text yet; add it, word for word, first"
    return None


def release_rules(folder):
    """
    The rules for a release: the hard limits, or the site's own where they are stricter (rules.json in the
    download, written from the site). A value the site left out, or saved as null, changes nothing. Raises
    ValueError for one that is not a number: it may have been meant as a stricter rule.
    """
    path = os.path.join(folder, "rules.json")
    saved = {}
    if os.path.exists(path):
        with open(path, encoding="utf8") as f:
            saved = json.load(f) or {}
        if not isinstance(saved, dict):
            raise ValueError(f"{path} does not hold the site's rules")
    return stricter_rules(saved, path)


def number(value):
    """A value read from JSON as a float, or None when it is not a finite number (true and "5" are not numbers)."""
    try:
        return imitation.finite([value], "a value")[0]
    except imitation.CheckFailed:
        return None


def stricter_rules(saved, source):
    """The hard limits, or the values in saved where they are stricter. See release_rules. source: for the error."""
    def rule(name, hard_limit):
        value = saved.get(name)
        if value is None:
            return hard_limit
        if number(value) is None:
            raise ValueError(f"{name} in {source} is not a number")
        return value
    return {"minimum_volunteers": max(MINIMUM_VOLUNTEERS, math.ceil(rule("minimum_volunteers", MINIMUM_VOLUNTEERS))),
            "maximum_share_percent": min(MAXIMUM_SHARE_PERCENT,
                                         float(rule("maximum_share_percent", MAXIMUM_SHARE_PERCENT)))}


def volunteer_clips(folder, per_volunteer=CLIPS_PER_VOLUNTEER):
    """{volunteer: [wav paths]} from a quenya_tts.volunteers download folder (<volunteer>/<recording>/<line>.wav)."""
    clips = dict()
    for volunteer in sorted(os.listdir(folder)):
        paths = sorted(glob.glob(os.path.join(folder, volunteer, "*", "*.wav")))
        if paths:
            # spread over all their recordings, not only the first
            step = max(1, len(paths) // per_volunteer)
            clips[volunteer] = paths[::step][:per_volunteer]
    return clips


def wav_seconds(path):
    """How long a WAV file is, from its header only (the site keeps 16- or 24-bit PCM)."""
    with wave.open(path, "rb") as f:
        return f.getnframes() / f.getframerate()


def listed(folder):
    """The rows of volunteers.tsv, one per recording the last download listed, or None without that file."""
    path = os.path.join(folder, "volunteers.tsv")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def fetched_at(folder):
    """When the download in folder was made, from the mark of its gate (training-allowed.json), or None."""
    try:
        with open(os.path.join(folder, "training-allowed.json"), encoding="utf8") as f:
            return str(json.load(f)["at"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def recordings_problem(info, folder):
    """
    Why the download in folder is not the one the model was trained on, or None. info: the model's training.json,
    where quenya_tts.train notes the recordings of every gated download it trained on, and the full ids of their
    volunteers. The similarity checks and the size of the group are read from the download: with another one they
    would be about other people. The ids say who must be asked in step 2: a list that leaves someone out is
    refused. The answers name no id, because they are printed.
    """
    trained = info.get("volunteer_recordings")
    if not trained:
        return ("its training.json does not say which volunteer recordings it was trained on; train it after "
                "\"python -m quenya_tts.volunteers download --for-training --series <name>\"")
    rows = listed(folder)
    if rows is None:
        return f"{folder} has no volunteers.tsv: it is not a quenya_tts.volunteers download"
    speakers = {row["speaker"] for row in rows}
    only_model, only_download = set(trained) - speakers, speakers - set(trained)
    if only_model or only_download:
        return (f"it was not trained on the download in {folder}: {len(only_model)} recordings are in the model "
                f"but not in the download, {len(only_download)} in the download but not in the model. Use the "
                "download the model was trained on; if recordings were left out since, train again from the start")
    ids = {str(volunteer) for volunteer in info.get("volunteer_ids") or []}
    # a recording's speaker name starts with "v" and the first 8 characters of its volunteer's id
    if {f"v{volunteer[:8]}" for volunteer in ids} != {str(speaker).split("_")[0] for speaker in trained} \
            or ids != {volunteer_folder(row) for row in rows}:
        return ("its training.json does not name every volunteer whose recordings trained it, so it is unknown who "
                "must be asked before it is published; train it again from the start")
    return None


def volunteer_folder(row):
    """The volunteer id in a row of volunteers.tsv, whose folder is <volunteer>/<recording>."""
    return os.path.normpath(row["folder"]).split(os.sep)[0]


def voices_problem(info, clips):
    """
    Why the checks could not compare the model with everyone it heard, or None. clips: volunteer_clips(folder). A
    volunteer whose speech is in the model but who has no WAV file in the download would be left out in silence.
    """
    missing = trained_seconds(info, dict.fromkeys(info.get("volunteer_ids") or [], 1.0)).keys() - clips.keys()
    if missing:
        return (f"the download holds no recording of {len(missing)} of the volunteers it was trained on, so its voice "
                "cannot be compared with theirs")
    return None


def listed_clips(folder):
    """
    {volunteer: [WAV paths]}: all their clips in a download folder. A folder kept between downloads can still hold
    recordings that the last download left out (and so were not trained on): only those it listed in volunteers.tsv
    count.
    """
    rows = listed(folder)
    used = None if rows is None else {os.path.normpath(row["folder"]) for row in rows}
    clips = {}
    for volunteer in sorted(os.listdir(folder)):
        for recording in sorted(glob.glob(os.path.join(folder, volunteer, "*", ""))):
            recording = os.path.normpath(os.path.relpath(recording, folder))
            if used is not None and recording not in used:
                continue
            for path in sorted(glob.glob(os.path.join(folder, recording, "*.wav"))):
                clips.setdefault(volunteer, []).append(path)
    return clips


def speech_seconds(folder):
    """
    {volunteer: seconds of speech} over their WAV files in a download folder. Only listed_clips count, so that
    recordings the last download left out cannot make the group look larger than it is.
    """
    return {volunteer: sum(wav_seconds(path) for path in paths) for volunteer, paths in listed_clips(folder).items()}


def read_clip(path):
    """(samples, rate) of a recording, as one channel."""
    import soundfile
    samples, rate = soundfile.read(path, dtype="float32", always_2d=True)
    return samples.mean(axis=1), rate


def imitation_clips(folder, volunteers):
    """{volunteer: {path below folder: Clip}}: all the clips of these volunteers of a download, for the imitation check."""
    clips = listed_clips(folder)
    return {volunteer: {os.path.relpath(path, folder).replace(os.sep, "/"):
                        imitation.Clip(wav_seconds(path), functools.partial(read_clip, path))
                        for path in clips.get(volunteer, [])} for volunteer in volunteers}


def imitation_problem(folder, volunteers):
    """Why the imitation check could not be done for a model of these volunteers of a download, or None."""
    short = 0
    for clips in imitation_clips(folder, volunteers).values():
        try:
            imitation.split_clips({name: clip.seconds for name, clip in clips.items()})
        except imitation.CheckFailed:
            short += 1
    if not short:
        return None
    needed = imitation.SAMPLES * imitation.SAMPLE_SECONDS + imitation.VOICEPRINT_SECONDS
    shortest, longest = imitation.CLIP_SECONDS
    return (f"{short} of the volunteers have too little speech for the imitation check. Each needs a little more than "
            f"{needed:.0f} seconds, in clips of {shortest} to {longest:.0f} seconds")


def trained_seconds(info, seconds):
    """
    {volunteer: seconds of their speech the model was really trained on}, for the volunteers of a download
    (seconds: {volunteer id: seconds in the download}). prepare_corpus leaves out lines it cannot match to their
    text, so a volunteer can be in the download with speech that never reached the model: the group is counted
    from what quenya_tts.train noted in training.json (volunteer_seconds, by "v" and the first 8 characters of
    the id). A volunteer the model did not hear is not part of the group. Without that note (a model trained
    before it existed), the download's own seconds are used. A note that names nobody is one: nobody was heard.
    Raises ValueError for a noted value that is not a number of at least 0: that volunteer would be left out in silence.
    """
    noted = (info or {}).get("volunteer_seconds")
    if noted is None:
        return dict(seconds)
    trained = {volunteer: number(noted.get(f"v{volunteer[:8]}", 0)) for volunteer in seconds}
    if not all(value is not None and value >= 0 for value in trained.values()):
        raise ValueError("its training.json does not say how much speech of every volunteer it was trained on")
    return {volunteer: value for volunteer, value in trained.items() if value > 0}


def largest_share(seconds):
    """The largest share of the speech, in percent, that one volunteer has."""
    total = sum(seconds.values())
    if total <= 0:
        return 100.0
    return 100.0 * max(seconds.values()) / total


def group_problem(seconds, rules):
    """
    Why the volunteers in a model are too few to release it, or None. seconds: {volunteer: seconds of speech};
    rules: from release_rules, which never go below the hard limits.

    With few voices, or one voice that makes most of the speech, a model is more likely to sound like a
    volunteer. There is no exception, whatever the volunteers agree to.
    """
    return next(iter(size_problems(len(seconds), largest_share(seconds), rules)), None)


def size_problems(volunteers, share, rules):
    """What is wrong with a group of this size, as a list of texts. share: the largest one, in percent."""
    problems = []
    if not volunteers >= rules["minimum_volunteers"]:
        problems.append(f"only {volunteers} volunteers are in the model, and a release needs at least "
                        f"{rules['minimum_volunteers']}")
    if not share <= rules["maximum_share_percent"]:  # so that a share that is not a number is refused too
        problems.append(f"one volunteer has {share:.0f}% of the speech, and a release allows at most "
                        f"{rules['maximum_share_percent']:.0f}%")
    return problems


def credit_names(folder):
    """The names volunteers gave to be credited by, from the download's volunteers.tsv, sorted and without repeats."""
    return sorted({row["credit_name"].strip() for row in listed(folder) or [] if row["credit_name"].strip()})


def cosine(a, b):
    import numpy as np
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):  # an embedding of zeros gives "not a number": see below
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def highest_similarity(voice, volunteers):
    """
    The highest cosine similarity of a voice to any volunteer (speaker embeddings). Raises ValueError when there is
    nobody to compare with, or a similarity is not a number: a broken embedding is like nobody, and must not pass
    for a voice that is unlike everybody.
    """
    similarities = [cosine(voice, volunteer) for volunteer in volunteers]
    if not similarities:
        raise ValueError("there is no volunteer's voice to compare with")
    if not all(math.isfinite(similarity) for similarity in similarities):
        raise ValueError("a similarity to a volunteer's voice is not a number, so nothing was compared")
    return max(similarities)


def pick_voice(candidates, volunteers, threshold=SAME_SPEAKER_THRESHOLD):
    """
    Returns (index, highest similarity) of the first candidate embedding whose cosine similarity to every
    volunteer embedding is below threshold. Raises ValueError if none is, or if they cannot be compared
    (highest_similarity).
    """
    best = None
    for index, candidate in enumerate(candidates):
        highest = highest_similarity(candidate, volunteers)
        if highest < threshold:
            return index, highest
        best = highest if best is None else min(best, highest)
    if best is None:
        raise ValueError("there is no artificial voice to choose from")
    raise ValueError(f"none of the {len(candidates)} artificial voices is far enough from every volunteer "
                     f"(closest: {best:.2f}, needed below {threshold})")


def model_voice_problem(model_voice, volunteers, threshold=SAME_SPEAKER_THRESHOLD):
    """
    Returns (highest similarity, problem or None) for the speaker embedding of audio the model made: a problem
    unless it is less similar to every volunteer than the threshold. Without a volunteer to compare with, or with a
    similarity that is not a number, there is always a problem, and no similarity (None).
    """
    try:
        highest = highest_similarity(model_voice, volunteers)
    except ValueError as err:
        return None, f"the model's own audio could not be compared with the volunteers: {err}"
    if not highest < threshold:
        return highest, (f"the model's own audio sounds like one of the volunteers (similarity {highest:.2f}, "
                         f"needed below {threshold})")
    return highest, None


def embed_wave(samples, sr, encoder, device="cpu"):
    """The ECAPA speaker embedding of one mono wave, resampled to 16 kHz as Toucan does for a reference voice."""
    import numpy as np
    import torch
    from torchaudio.transforms import Resample
    samples = Resample(orig_freq=sr, new_freq=16000)(torch.tensor(np.asarray(samples, dtype=np.float32)))
    return encoder.encode_batch(wavs=samples.to(device).unsqueeze(0)).squeeze().cpu()


def speaker_embedding(paths, encoder, device="cpu"):
    """The mean ECAPA speaker embedding of some recordings, as Toucan computes it for a reference voice."""
    embeddings = [embed_wave(*read_clip(path), encoder, device) for path in paths]
    return sum(embeddings) / len(embeddings)


def model_voice(model_path, encoder, device="cpu", sentences=TEST_SENTENCES):
    """
    The mean speaker embedding of the model reading the test sentences with its own default voice. Toucan starts
    each reading from random noise. The seed is the number of the sentence, so that testing the same file again on the
    same machine uses the same noise: the test cannot be repeated until it passes by luck.
    """
    import torch

    from quenya_tts.read import load_reader, synthesize
    tts, phonemize = load_reader(model=model_path, device=device)
    embeddings = []
    for number, sentence in enumerate(sentences):
        phones = phonemize(sentence)
        torch.manual_seed(number)
        # no watermark: the audio only goes to the encoder and is never saved
        samples, sr = synthesize(tts, phones, watermark=False)
        embeddings.append(embed_wave(samples, sr, encoder, device))
    return sum(embeddings) / len(embeddings)


def artificial_voices(count, device="cpu"):
    """Speaker embeddings of count artificial voices from Toucan's embedding GAN (the same for every run)."""
    import torch
    from Modules.ControllabilityGAN.GAN import GanWrapper
    from Utility.storage_config import MODEL_DIR

    from quenya_tts.toucan import toucan_file
    path = toucan_file("embedding_gan.pt", MODEL_DIR)
    gan = GanWrapper(path, device=device, num_cached_voices=count)
    voices = []
    for seed in range(count):
        gan.set_latent(seed)
        # the controllability sliders all at 0: the voice as the GAN made it
        voices.append(gan.modify_embed(torch.zeros(6)).squeeze().cpu())
    return voices


def voice_record(info, **results):
    """
    What voice.json holds: exactly VOICE_FIELDS. info: the model's training.json, of which only a few fields go in,
    with the number of recordings and not their names. Raises ValueError when a field is missing or is not on the list.
    """
    training = {name: info[name] for name in TRAINING_FIELDS if name in info}
    training["runs"] = [{name: run[name] for name in RUN_FIELDS if name in run} for run in info.get("runs") or []]
    training["volunteer_recordings"] = len(info["volunteer_recordings"])
    record = {**results, "training": training}
    wrong = sorted(set(record) ^ set(VOICE_FIELDS))
    if wrong:
        raise ValueError(f"voice.json holds exactly the fields of VOICE_FIELDS; look at {', '.join(wrong)}")
    return {name: record[name] for name in VOICE_FIELDS}


def put_model(tested, output, sha256):
    """
    Moves the model file that passed its checks into the output folder, last of all: from there it is copied home
    and taken for a release. It appears under its name only when it is whole. Raises ValueError, and leaves
    nothing, when it is not the file with this SHA-256 any more.
    """
    from quenya_tts.toucan import file_sha256
    path = os.path.join(output, MODEL_FILE)
    arriving = path + ".part"
    try:
        shutil.move(tested, arriving)  # the temporary folder can be on another disk
        if file_sha256(arriving) != sha256:
            raise ValueError("the model file changed while it was moved into the output folder")
        os.replace(arriving, path)
    finally:
        if os.path.exists(arriving):
            os.remove(arriving)


def imitation_check(model_path, sha256, volunteers, folder, encoder, device="cpu"):
    """
    Does the imitation check with a model file. Returns (the block "imitation_check" of voice.json, why the model did not
    pass or None). Whatever goes wrong, it is not a pass. Neither names anybody.

    sha256      of the model file
    volunteers  the ids of everyone the model heard (trained_seconds); folder: their download
    """
    gained = None
    try:
        from quenya_tts.imitation_toucan import load_models
        clips = imitation_clips(folder, volunteers)
        gained = imitation.largest_gain(clips, load_models(model_path, device).speak,
                                        lambda samples, rate: embed_wave(samples, rate, encoder, device).tolist(),
                                        TEST_SENTENCES)
        reason = None if gained <= imitation.LIMIT else (
            f"the model imitates one of the volunteers much better than the pretrained model does (a gain of "
            f"{gained:.3f}, at most {imitation.LIMIT} allowed)")
    except imitation.CheckFailed as err:
        reason = str(err)
    except (Exception, SystemExit) as err:  # toucan_file ends the program when a file is not the expected one
        reason = imitation.error_reason(err)
    return imitation.record(gained, len(volunteers), len(TEST_SENTENCES), sha256), reason


def write_json(path, value):
    with open(path, "w", encoding="utf8") as f:
        json.dump(value, f, indent=2)


def read_voice(folder):
    """The voice.json of a release folder. Raises OSError or ValueError when it cannot be read."""
    with open(os.path.join(folder, "voice.json"), encoding="utf8") as f:
        try:
            voice = json.load(f)
        except RecursionError:
            raise ValueError("voice.json is nested too deeply") from None
    if not isinstance(voice, dict):
        raise ValueError("voice.json holds no results")
    return voice


def comparison_problems(voice):
    """What keeps a voice.json from showing that the voice comparison was passed: a list of texts."""
    problems = []
    threshold = number(voice.get("threshold"))
    if threshold is None or not threshold <= SAME_SPEAKER_THRESHOLD:
        problems.append(f"its voices were not compared with a threshold of at most {SAME_SPEAKER_THRESHOLD}")
        threshold = SAME_SPEAKER_THRESHOLD
    for name, what in (("highest_similarity", "its artificial voice"),
                       ("model_audio_highest_similarity", "the model's own audio")):
        similarity = number(voice.get(name))
        if similarity is None or not -1.001 <= similarity <= 1.001:
            problems.append(f"it is not known how similar {what} is to the volunteers")
        elif not similarity < threshold:
            problems.append(f"{what} sounds like one of the volunteers (similarity {similarity:.3f}, needed below "
                            f"{threshold})")
    compared, volunteers = voice.get("volunteers_compared"), voice.get("volunteers")
    if type(compared) is not int or type(volunteers) is not int or compared < volunteers:
        problems.append("it does not show that its voices were compared with every volunteer in the model")
    if voice.get("model_audio_sentences") != len(TEST_SENTENCES):
        problems.append(f"its own audio was not compared over all {len(TEST_SENTENCES)} test sentences")
    return problems


def group_problems(voice):
    """What keeps a voice.json from showing that the group was large enough, and no share too large: a list of texts."""
    volunteers, share = voice.get("volunteers"), number(voice.get("largest_share_percent"))
    # not isinstance: true is an int in Python
    if type(volunteers) is not int or volunteers < 1 or share is None or not 0 < share <= 100:
        return ["it does not say how many volunteers are in the model, or how large the largest share is"]
    problems, rules = [], voice.get("rules")
    if not isinstance(rules, dict) or any(number(rules.get(name)) is None
                                          for name in ("minimum_volunteers", "maximum_share_percent")):
        problems.append("it does not say which rules for the group it was prepared with")
        rules = {}
    if share < 100 / volunteers - 0.051:  # the share is rounded to one decimal
        problems.append("its largest share is smaller than an equal share, which cannot be")
    return problems + size_problems(volunteers, share, stricter_rules(rules, "voice.json"))


def automatic_checks_problems(folder):
    """
    Everything that keeps the release in folder from having passed both automatic checks, as a list of texts that name
    nobody. Read from the disk: voice.json and the model file as they are now. It looks at the voice comparison, the
    imitation check, the size of the group with its largest share, and whether all of that is about this exact model
    file.
    """
    from quenya_tts.toucan import file_sha256
    try:
        voice = read_voice(folder)
        model_sha256 = file_sha256(os.path.join(folder, MODEL_FILE))
    except (OSError, ValueError):
        return ["its voice.json or its model file is missing or cannot be read"]
    problems = []
    if voice.get("model_sha256") != model_sha256:
        problems.append("its voice.json is about another model file")
    return (problems + comparison_problems(voice) + group_problems(voice)
            + imitation.problems(voice, len(TEST_SENTENCES), model_sha256))


def automatic_checks_problem(folder):
    """
    Why nobody may listen to the release in folder yet, or None: automatic_checks_problems in one text. None means
    only that both automatic checks are passed. It is not a yes to publishing: that is step 2 (quenya_tts.model_tests).
    """
    return "; ".join(automatic_checks_problems(folder)) or None


def is_sample(path):
    """Whether this is a WAV file with the label of audio that quenya_tts made."""
    if not path.lower().endswith(".wav") or not os.path.isfile(path):
        return False
    with open(path, "rb") as f:
        return AI_LABEL in f.read()


def extra_problem(folder):
    """
    What the folder holds that does not belong to a release, or None: a release goes out whole, and a checkpoint or a
    recording in it would go out too. Labelled WAV files (is_sample) may be in it.
    """
    try:
        extra = [name for name in sorted(os.listdir(folder))
                 if name not in (MODEL_FILE, "voice.json", "CREDITS.txt", *RELEASE_FILES)
                 and not is_sample(os.path.join(folder, name))]
    except OSError:
        return "its folder cannot be read"
    if not extra:
        return None
    # a volunteer's id can be in the name of a folder or a recording
    names = ", ".join(re.sub(r"[0-9a-f]{8,}", "...", name) for name in extra)
    return (f"there is more in its folder than a release holds, and a release goes out whole: move this away: {names}. "
            "(Only samples made with quenya_tts.read, as WAV files with its label, may stay)")


def check_problems(folder):
    """
    Everything this module can see that is missing, or too much, before the release in folder may be published: a list of
    texts.
    """
    problems = automatic_checks_problems(folder)
    extra = extra_problem(folder)
    if extra:
        problems.append(extra)
    for name in [*RELEASE_FILES, "CREDITS.txt"]:
        if not os.path.isfile(os.path.join(folder, name)):
            problems.append(f"{name} is missing")
    try:
        licence = licence_problem(os.path.join(folder, "MODEL_LICENSE.md"))
        if licence:
            problems.append(licence)
    except FileNotFoundError:
        pass  # said above
    except (OSError, ValueError):
        problems.append("its MODEL_LICENSE.md cannot be read")
    try:
        trained = release_problem(read_voice(folder)["training"])
        if trained:
            problems.append(trained)
    except (OSError, ValueError, LookupError, AttributeError, TypeError):
        problems.append("it does not say what the model was trained on")
    return problems


STEP_2 = (
    "Step 2 is not checked here: every volunteer whose recordings trained this model must hear this exact file and say "
    "yes to it. \"python -m quenya_tts.model_tests may-publish\" decides that. The other conditions are in README.md, "
    "under \"What is published, and when\".")
NOT_PUBLISHABLE = (
    f"This model is NOT publishable yet: publish neither the model file nor audio made with it. {STEP_2}")


def print_problems(problems):
    for problem in problems:
        print(f"!!! {problem[0].upper()}{problem[1:]}.")


def check(folder):
    """Prints everything that is missing in a release (--check). Returns whether nothing is."""
    problems = check_problems(folder)
    print_problems(problems)
    if problems:
        print(f"The release in {folder} must not be published: see the lines that start with !!!.")
    else:
        print(f"The release in {folder} passed both automatic checks, and nothing is missing in it. This is not a yes "
              "to publishing.")
    print(STEP_2)
    return not problems


def main():
    parser = argparse.ArgumentParser(description="Prepare a trained Quenya model for release with an artificial voice.")
    parser.add_argument("checkpoint", nargs="?", help="the trained model, e.g. Models/ToucanTTS_Quenya/best.pt")
    parser.add_argument("--precheck", action="store_true",
                        help="only check what is known before training: the licence text and the size of the group")
    parser.add_argument("--no-release", action="store_true",
                        help="with --precheck: check the download for a test that is never released "
                             "(quenya_tts.train --no-release), which may hold one volunteer only")
    parser.add_argument("--check", metavar="RELEASE",
                        help="only check a finished release folder: print everything that is missing, with exit code 1 "
                             "as long as anything is. It cannot see step 2, so it never says that a model may be "
                             "published")
    parser.add_argument("--voices",
                        help="the quenya_tts.volunteers download folder the model was trained on: the voices the "
                             "released voice must not resemble")
    parser.add_argument("-o", "--output", default="release")
    parser.add_argument("--threshold", type=float, default=SAME_SPEAKER_THRESHOLD,
                        help="the similarity to every volunteer must be below this; it can only be made stricter "
                             f"(at most {SAME_SPEAKER_THRESHOLD})")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.check is not None:
        if args.checkpoint or args.precheck or args.no_release:
            parser.error("--check goes with a release folder only")
        parser.exit(0 if check(args.check) else 1)
    if not args.voices:
        parser.error("--voices is needed: the download folder the model was trained on")
    if not args.threshold <= SAME_SPEAKER_THRESHOLD:
        parser.error(f"--threshold can only be made stricter: at most {SAME_SPEAKER_THRESHOLD}")

    if args.no_release and not args.precheck:
        parser.error("--no-release goes with --precheck only: a model of such a test is never released")

    if args.precheck and args.no_release:
        from quenya_tts.train import no_release_problem
        problem = no_release_problem({volunteer_folder(row) for row in listed(args.voices) or []})
        if problem:
            parser.exit(1, f"No test can be trained on {args.voices}: {problem}.\n")
        print(f"A test can be trained on {args.voices}: it holds the recordings of one volunteer. This must be the "
              "maintainer, and the model can never be published.")
        return
    if args.precheck:
        seconds = speech_seconds(args.voices)
        try:
            problem = (licence_problem() or (None if seconds else "there are no volunteer recordings")
                       or group_problem(seconds, release_rules(args.voices))
                       or imitation_problem(args.voices, seconds))
        except ValueError as err:
            problem = str(err)
        if problem:
            parser.exit(1, f"A model trained on {args.voices} could not be released: {problem}.\n")
        print(f"A model trained on {args.voices} could be released, if it passes both automatic checks: "
              f"{len(seconds)} volunteers, the largest share {largest_share(seconds):.0f}%. Publishing it needs more: "
              "see README.md, under \"What is published, and when\".")
        return
    if not args.checkpoint:
        parser.error("the checkpoint to release is needed (or --precheck)")
    info = training_info(args.checkpoint)
    problem = release_problem(info) or recordings_problem(info, args.voices) or licence_problem()
    if problem:
        parser.exit(1, f"Not releasing {args.checkpoint}: {problem}.\n")
    clips = volunteer_clips(args.voices)
    downloaded = speech_seconds(args.voices)
    if not clips or not downloaded:
        parser.exit(1, f"No volunteer recordings in {args.voices}: download them first (quenya_tts.volunteers).\n")
    try:
        # the group is what the model really heard, which can be less than the download holds
        seconds = trained_seconds(info, downloaded)
        rules = release_rules(args.voices)
        problem = ((None if seconds else f"its training.json says it heard none of the volunteers in {args.voices}")
                   or group_problem(seconds, rules) or voices_problem(info, clips)
                   or imitation_problem(args.voices, seconds))
    except ValueError as err:
        problem = str(err)
    if problem:
        parser.exit(1, f"Not releasing {args.checkpoint}: {problem}.\n")
    checkpoint_path = os.path.abspath(args.checkpoint)
    output = os.path.abspath(args.output)

    from quenya_tts.imitation_toucan import place_encoder
    from quenya_tts.toucan import file_sha256, setup_toucan
    setup_toucan()
    import torch
    from speechbrain.pretrained import EncoderClassifier

    try:
        encoder_folder = place_encoder()  # the pinned files, before anything loads this encoder
    except ValueError as err:
        parser.exit(1, f"Not releasing: {err}.\n")
    encoder = EncoderClassifier.from_hparams(source=imitation.ENCODER, run_opts={"device": args.device},
                                             savedir=encoder_folder)
    volunteers = [speaker_embedding(paths, encoder, args.device) for paths in clips.values()]
    candidates = artificial_voices(CANDIDATES, args.device)
    try:
        index, highest = pick_voice(candidates, volunteers, args.threshold)
    except ValueError as err:
        parser.exit(1, f"Not releasing: {err}.\n")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    # Kept in the temporary folder until it passes both automatic checks (or deleted there, also after a crash or
    # Ctrl-C). The output folder of a training machine is copied home whatever happens, so an untested model must
    # never be in it, and an earlier release in the same folder stays whole.
    with tempfile.TemporaryDirectory(prefix="quenya-release-") as work:
        untested = os.path.join(work, MODEL_FILE)
        torch.save({"model": checkpoint["model"], "config": checkpoint["config"], "default_emb": candidates[index]},
                   untested)
        # the file that is checked is the file that is released: step 2 asks for a yes to exactly this one
        sha256 = file_sha256(untested)
        model_highest, problem = model_voice_problem(model_voice(untested, encoder, args.device), volunteers,
                                                     args.threshold)
        if problem:
            parser.exit(1, f"Not releasing: {problem}. The model file was deleted.\n")
        block, problem = imitation_check(untested, sha256, seconds, args.voices, encoder, args.device)
        if problem:
            # next to the release and not in it, to be copied home
            result = f"{output}-test.json"
            os.makedirs(os.path.dirname(result), exist_ok=True)
            write_json(result, {**block, "reason": problem})
            parser.exit(1, f"Not releasing: the imitation check was not passed: {problem}. The model file was deleted. The "
                           f"numbers are in {result}.\n")
        record = voice_record(
            info, voice=f"Toucan embedding GAN, voice {index}", volunteers_compared=len(volunteers),
            highest_similarity=round(highest, 6), threshold=args.threshold,
            model_audio_highest_similarity=round(model_highest, 6), model_audio_sentences=len(TEST_SENTENCES),
            volunteers=len(seconds), largest_share_percent=round(largest_share(seconds), 1), rules=rules,
            model_sha256=sha256, imitation_check=block,
            # who has left since then is not known here: look again before publishing
            recordings_fetched_at=fetched_at(args.voices),
            prepared_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))

        os.makedirs(output, exist_ok=True)
        # an earlier model file goes first, so that voice.json never stands next to a file it is not about
        if os.path.exists(os.path.join(output, MODEL_FILE)):
            os.remove(os.path.join(output, MODEL_FILE))
        for name in RELEASE_FILES:
            shutil.copy(os.path.join(REPO_DIR, name), output)
        names = credit_names(args.voices)
        with open(os.path.join(output, "CREDITS.txt"), "w", encoding="utf8") as f:
            f.write(f"Voices: the volunteers of Quenya Voices{', among them' if names else ''}\n")
            f.writelines(f"- {name}\n" for name in names)
        write_json(os.path.join(output, "voice.json"), record)
        try:
            put_model(untested, output, sha256)
        except ValueError as err:
            parser.exit(1, f"Not releasing: {err}.\n")
    print(f"Release prepared in {output}: artificial voice {index}, at most {highest:.2f} similar to any of "
          f"{len(volunteers)} volunteers; the model's own audio at most {model_highest:.2f} "
          f"(threshold {args.threshold}). The largest gain in the imitation check is {block['largest_gain']:.3f} (at most "
          f"{imitation.LIMIT} allowed).")
    print("All of this is as the recordings were fetched. Right before you publish anything, run "
          "\"python -m quenya_tts.volunteers check --runs <your runs folder>\" (or --release <the folder of this "
          "release>, if you keep it elsewhere) and read its lines that start with !!!: a volunteer may have left "
          "since. It fetches no recording, and deletes a model file whose volunteer has withdrawn.")
    print_problems(check_problems(output))  # read again from the disk
    print(NOT_PUBLISHABLE)


if __name__ == "__main__":
    main()
