"""
Prepares a trained Quenya model for release, so that it speaks with an artificial voice and not with the voice
of any volunteer.

Toucan saves the speaker of the first training clip as a checkpoint's default voice. A checkpoint released as it
is would therefore read with a volunteer's voice. This step replaces that voice with an artificial one from
Toucan's voice generator (a GAN that makes speaker embeddings for voices that do not exist), after checking that
it does not sound like any volunteer: its speaker embedding must be less similar to each volunteer's than
SpeechBrain's own same-speaker threshold. The released file holds only the model weights, its config and that
voice, next to the model card, the licence and the credits (the names volunteers gave on the site).

A model can still sound like a volunteer when it speaks, even with an artificial voice, because it learned from
their recordings. So the model then reads a few fixed Quenya sentences, and the voice of that audio must also
stay below the threshold for every volunteer. If it does not, the model file is deleted and nothing is released.

It also refuses:
- a model trained on anything but the public corpora (training.json, written by quenya_tts.train);
- a model trained on other recordings than the download it is given (--voices): the checks below would then
  look at the wrong voices. training.json lists the recordings of the gated download the model was trained on;
- while MODEL_LICENSE.md still lacks the licence's full text;
- a group that is too small: fewer volunteers than the site's minimum, or one volunteer with more than the
  largest share of the speech (rules.json in the download), unless every volunteer agreed separately to a
  release with so few voices (--small-group-consent).

voice.json in the release records the results, and whether every volunteer in the model agreed to the
publication of models (weights_may_be_published). That is one condition for publishing the model. The other
is the whole release test, whose last part (imitation from a short sample) is not built yet. The model and audio
made with it are published together, and nothing made with it before: until the whole test has passed, nothing
is published.

Use the download the model was trained on (on the GPU machine, the run's own):
    python -m quenya_tts.volunteers download -o ~/volunteers --for-training
    python -m quenya_tts.publish --precheck --voices ~/volunteers     # before training: could it be released?
    python -m quenya_tts.publish Models/ToucanTTS_Quenya/best.pt --voices ~/volunteers -o release/

--precheck only looks at what is known before any training (the licence text, the size of the group), so that
hours on a GPU are not spent on a model that cannot be released. It needs no other package than Python itself.

Then check a reading of the release, which must say "watermarked by Quenya-TTS":
    python -m quenya_tts.read "Elen síla lúmenn' omentielvo" --model release/quenya_tts.pt -o release/sample.wav
    python -m quenya_tts.watermark check release/sample.wav
"""

import argparse
import csv
import datetime
import glob
import json
import os
import shutil
import wave

# SpeechBrain's verification threshold for its ECAPA speaker embeddings: above this cosine similarity two
# recordings count as the same speaker. The released voice must stay below it for every volunteer.
SAME_SPEAKER_THRESHOLD = 0.25
# How many artificial voices to try, and how many recordings per volunteer to compare with
CANDIDATES = 50
CLIPS_PER_VOLUNTEER = 20
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEASE_FILES = ["MODEL_CARD.md", "MODEL_LICENSE.md"]
MODEL_FILE = "quenya_tts.pt"
# The site's defaults for a release (stats/rules.json); the values in the download's rules.json win
RULES = {"minimum_volunteers": 5, "maximum_share_percent": 50}
# The sentence MODEL_LICENSE.md holds until the licence's full text is added
LICENCE_MISSING = "Before the first release, add the licence's full text"
# What the model reads for the test of its own voice: known texts, together about half a minute of speech, so
# that the speaker embedding has enough to go on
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
    """The rules for a release from the download's rules.json (written from the site), with the defaults."""
    path = os.path.join(folder, "rules.json")
    saved = {}
    if os.path.exists(path):
        with open(path, encoding="utf8") as f:
            saved = json.load(f) or {}
    # a value the site left out, or saved as null, takes the default
    value = {name: default if saved.get(name) is None else saved[name] for name, default in RULES.items()}
    return {"minimum_volunteers": int(value["minimum_volunteers"]),
            "maximum_share_percent": float(value["maximum_share_percent"])}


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


def listed_recordings(folder):
    """The recording folders ("<volunteer>/<recording>") the last download listed in volunteers.tsv, or None."""
    path = os.path.join(folder, "volunteers.tsv")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf8", newline="") as f:
        return {os.path.normpath(row["folder"]) for row in csv.DictReader(f, delimiter="\t")}


def listed_speakers(folder):
    """The speaker names of the recordings the last download listed in volunteers.tsv, or None without that file."""
    path = os.path.join(folder, "volunteers.tsv")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf8", newline="") as f:
        return {row["speaker"] for row in csv.DictReader(f, delimiter="\t")}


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
    where quenya_tts.train notes the recordings of every gated download it trained on. The similarity checks, the
    size of the group and the agreement to publish the model are all read from the download: with another one
    they would be about other people.
    """
    trained = info.get("volunteer_recordings")
    if not trained:
        return ("its training.json does not say which volunteer recordings it was trained on; train it after "
                "\"python -m quenya_tts.volunteers download --for-training\"")
    listed = listed_speakers(folder)
    if listed is None:
        return f"{folder} has no volunteers.tsv: it is not a quenya_tts.volunteers download"
    only_model, only_download = set(trained) - listed, listed - set(trained)
    if only_model or only_download:
        return (f"it was not trained on the download in {folder}: {len(only_model)} recordings are in the model "
                f"but not in the download, {len(only_download)} in the download but not in the model. Use the "
                "download the model was trained on; if recordings were left out since, train again from the start")
    return None


def speech_seconds(folder):
    """
    {volunteer: seconds of speech} over their WAV files in a download folder. A folder kept between downloads can
    still hold recordings that the last download left out (and so were not trained on): only those it listed in
    volunteers.tsv count, so that they cannot make the group look larger than it is.
    """
    listed = listed_recordings(folder)
    seconds = {}
    for volunteer in sorted(os.listdir(folder)):
        for recording in sorted(glob.glob(os.path.join(folder, volunteer, "*", ""))):
            recording = os.path.normpath(os.path.relpath(recording, folder))
            if listed is not None and recording not in listed:
                continue
            for path in glob.glob(os.path.join(folder, recording, "*.wav")):
                seconds[volunteer] = seconds.get(volunteer, 0.0) + wav_seconds(path)
    return seconds


def trained_seconds(info, seconds):
    """
    {volunteer: seconds of their speech the model was really trained on}, for the volunteers of a download
    (seconds: {volunteer id: seconds in the download}). prepare_corpus leaves out lines it cannot match to their
    text, so a volunteer can be in the download with speech that never reached the model: the group is counted
    from what quenya_tts.train noted in training.json (volunteer_seconds, by "v" and the first 8 characters of
    the id). A volunteer the model did not hear is not part of the group. Without that note (a model trained
    before it existed), the download's own seconds are used.
    """
    noted = (info or {}).get("volunteer_seconds")
    if not noted:
        return dict(seconds)
    trained = {volunteer: float(noted.get(f"v{volunteer[:8]}", 0)) for volunteer in seconds}
    return {volunteer: value for volunteer, value in trained.items() if value > 0}


def largest_share(seconds):
    """The largest share of the speech, in percent, that one volunteer has."""
    total = sum(seconds.values())
    if total <= 0:
        return 100.0
    return 100.0 * max(seconds.values()) / total


def group_problem(seconds, rules, small_group_consent=False):
    """
    Why the volunteers in a model are too few to release it, or None. seconds: {volunteer: seconds of speech}.

    With few voices, or one voice that makes most of the speech, a model is more likely to sound like a
    volunteer. small_group_consent: every volunteer in the group agreed separately to a release with so few voices.
    """
    if small_group_consent:
        return None
    if len(seconds) < rules["minimum_volunteers"]:
        return (f"only {len(seconds)} volunteers are in the model, and a release needs at least "
                f"{rules['minimum_volunteers']}")
    share = largest_share(seconds)
    if share > rules["maximum_share_percent"]:
        return (f"one volunteer has {share:.0f}% of the speech, and a release allows at most "
                f"{rules['maximum_share_percent']:.0f}%")
    return None


def models_agreement(folder, volunteers):
    """
    (agreed, not agreed): how many of these volunteers agreed to the publication of the models themselves, from
    the "models" column of the download's volunteers.tsv (one row per recording). A volunteer without a row, or
    with any row that does not say "yes", counts as not agreed.
    """
    answers = {}
    path = os.path.join(folder, "volunteers.tsv")
    if os.path.exists(path):
        with open(path, encoding="utf8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                volunteer = os.path.normpath(row["folder"]).split(os.sep)[0]
                agreed = (row.get("models") or "").strip().lower() == "yes"
                answers[volunteer] = answers.get(volunteer, True) and agreed
    agreed = sum(1 for volunteer in volunteers if answers.get(volunteer, False))
    return agreed, len(volunteers) - agreed


def credit_names(folder):
    """The names volunteers gave to be credited by, from the download's volunteers.tsv, sorted and without repeats."""
    path = os.path.join(folder, "volunteers.tsv")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf8", newline="") as f:
        return sorted({row["credit_name"].strip() for row in csv.DictReader(f, delimiter="\t") if row["credit_name"].strip()})


def cosine(a, b):
    import numpy as np
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def pick_voice(candidates, volunteers, threshold=SAME_SPEAKER_THRESHOLD):
    """
    Returns (index, highest similarity) of the first candidate embedding whose cosine similarity to every
    volunteer embedding is below threshold. Raises ValueError if none is.
    """
    best = None
    for index, candidate in enumerate(candidates):
        highest = max((cosine(candidate, voice) for voice in volunteers), default=-1.0)
        if highest < threshold:
            return index, highest
        best = highest if best is None else min(best, highest)
    raise ValueError(f"none of the {len(candidates)} artificial voices is far enough from every volunteer "
                     f"(closest: {best:.2f}, needed below {threshold})")


def model_voice_problem(model_voice, volunteers, threshold=SAME_SPEAKER_THRESHOLD):
    """
    Returns (highest similarity, problem or None) for the speaker embedding of audio the model made: a problem if
    it is as similar to any volunteer as the threshold, or more.
    """
    highest = max((cosine(model_voice, voice) for voice in volunteers), default=-1.0)
    if highest >= threshold:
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
    import librosa
    import soundfile
    embeddings = []
    for path in paths:
        samples, sr = soundfile.read(path, dtype="float32", always_2d=True)
        embeddings.append(embed_wave(librosa.to_mono(samples.T), sr, encoder, device))
    return sum(embeddings) / len(embeddings)


def model_voice(model_path, encoder, device="cpu", sentences=TEST_SENTENCES):
    """The mean speaker embedding of the model reading the test sentences with its own default voice."""
    from quenya_tts.read import load_reader, synthesize
    tts, phonemize = load_reader(model=model_path, device=device)
    embeddings = []
    for sentence in sentences:
        # no watermark: the audio only goes to the encoder and is never saved
        samples, sr = synthesize(tts, phonemize(sentence), watermark=False)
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


def main():
    parser = argparse.ArgumentParser(description="Prepare a trained Quenya model for release with an artificial voice.")
    parser.add_argument("checkpoint", nargs="?", help="the trained model, e.g. Models/ToucanTTS_Quenya/best.pt")
    parser.add_argument("--precheck", action="store_true",
                        help="only check what is known before training: the licence text and the size of the group")
    parser.add_argument("--voices", required=True,
                        help="the quenya_tts.volunteers download folder the model was trained on: the voices the "
                             "released voice must not resemble")
    parser.add_argument("-o", "--output", default="release")
    parser.add_argument("--threshold", type=float, default=SAME_SPEAKER_THRESHOLD)
    parser.add_argument("--small-group-consent", action="store_true",
                        help="only when every volunteer in the group agreed separately to a release with so few voices")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.precheck:
        seconds = speech_seconds(args.voices)
        problem = (licence_problem() or (None if seconds else "there are no volunteer recordings")
                   or group_problem(seconds, release_rules(args.voices), args.small_group_consent))
        if problem:
            parser.exit(1, f"A model trained on {args.voices} could not be released: {problem}.\n")
        print(f"A model trained on {args.voices} could be released, if its voice passes the checks: "
              f"{len(seconds)} volunteers, the largest share {largest_share(seconds):.0f}%.")
        return
    if not args.checkpoint:
        parser.error("the checkpoint to release is needed (or --precheck)")
    info = training_info(args.checkpoint)
    problem = release_problem(info) or recordings_problem(info, args.voices) or licence_problem()
    if problem:
        parser.exit(1, f"Not releasing {args.checkpoint}: {problem}.\n")
    clips = volunteer_clips(args.voices)
    downloaded = speech_seconds(args.voices)
    # the group is what the model really heard, which can be less than the download holds
    seconds = trained_seconds(info, downloaded)
    if not clips or not downloaded:
        parser.exit(1, f"No volunteer recordings in {args.voices}: download them first (quenya_tts.volunteers).\n")
    if not seconds:
        parser.exit(1, f"Not releasing {args.checkpoint}: its training.json says it heard none of the volunteers in "
                       f"{args.voices}.\n")
    rules = release_rules(args.voices)
    problem = group_problem(seconds, rules, args.small_group_consent)
    if problem:
        parser.exit(1, f"Not releasing {args.checkpoint}: {problem}.\n")
    # everyone in the download must have agreed, also someone whose lines were all left out of the corpus
    agreed, not_agreed = models_agreement(args.voices, list(downloaded))
    checkpoint_path = os.path.abspath(args.checkpoint)
    output = os.path.abspath(args.output)

    from quenya_tts.toucan import setup_toucan
    setup_toucan()
    import torch
    from speechbrain.pretrained import EncoderClassifier
    from Utility.storage_config import MODEL_DIR

    encoder = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": args.device},
                                             savedir=os.path.join(MODEL_DIR, "Embedding", "speechbrain_speaker_embedding_ecapa"))
    volunteers = [speaker_embedding(paths, encoder, args.device) for paths in clips.values()]
    candidates = artificial_voices(CANDIDATES, args.device)
    try:
        index, highest = pick_voice(candidates, volunteers, args.threshold)
    except ValueError as err:
        parser.exit(1, f"Not releasing: {err}.\n")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    os.makedirs(output, exist_ok=True)
    # Written under another name until it passes the test of its own voice, so that a model that fails is never
    # left where a release is expected, and an earlier release in the same folder stays whole.
    untested = os.path.join(output, "quenya_tts.untested.pt")
    try:
        torch.save({"model": checkpoint["model"], "config": checkpoint["config"], "default_emb": candidates[index]},
                   untested)
        model_highest, problem = model_voice_problem(model_voice(untested, encoder, args.device), volunteers,
                                                     args.threshold)
    except BaseException:
        # a crash or Ctrl-C must not leave an untested model behind
        if os.path.exists(untested):
            os.remove(untested)
        raise
    if problem:
        os.remove(untested)
        parser.exit(1, f"Not releasing: {problem}. The model file was deleted.\n")
    os.replace(untested, os.path.join(output, MODEL_FILE))

    for name in RELEASE_FILES:
        shutil.copy(os.path.join(REPO_DIR, name), output)
    with open(os.path.join(output, "CREDITS.txt"), "w", encoding="utf8") as f:
        f.write("Voices: the volunteers of Quenya Voices, among them\n")
        f.writelines(f"- {name}\n" for name in credit_names(args.voices))
    weights_may_be_published = agreed > 0 and not_agreed == 0
    with open(os.path.join(output, "voice.json"), "w", encoding="utf8") as f:
        json.dump({"voice": f"Toucan embedding GAN, voice {index}", "volunteers_compared": len(volunteers),
                   "highest_similarity": round(highest, 3), "threshold": args.threshold,
                   "model_audio_highest_similarity": round(model_highest, 3),
                   "model_audio_sentences": len(TEST_SENTENCES),
                   "volunteers": len(seconds), "largest_share_percent": round(largest_share(seconds), 1),
                   "rules": rules, "small_group_consent": args.small_group_consent,
                   "volunteers_agreed_to_model_publication": agreed,
                   "volunteers_not_agreed_to_model_publication": not_agreed,
                   "weights_may_be_published": weights_may_be_published,
                   # the answers above are those of this moment: look again before publishing
                   "recordings_fetched_at": fetched_at(args.voices),
                   # without the names of the recordings: they hold a part of each volunteer's id
                   "training": {**{name: value for name, value in info.items()
                                   if name not in ("volunteer_recordings", "volunteer_seconds")},
                                "volunteer_recordings": len(info["volunteer_recordings"])},
                   "prepared_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")},
                  f, indent=2)
    print(f"Released to {output}: artificial voice {index}, at most {highest:.2f} similar to any of "
          f"{len(volunteers)} volunteers; the model's own audio at most {model_highest:.2f} "
          f"(threshold {args.threshold}).")
    print("All of this is as the recordings were fetched. Right before you publish anything, run "
          "\"python -m quenya_tts.volunteers check --runs <your runs folder>\" (or --release <the folder of this "
          "release>, if you keep it elsewhere) and read its lines that start with !!!: a volunteer may have left, "
          "or taken a consent back, since. It fetches no recording, and deletes a model file that may no longer "
          "be published.")
    if weights_may_be_published:
        print(f"All {agreed} volunteers agreed to the publication of models. Publish nothing yet: the model "
              "and audio made with it are published together, once the rest of the release test (imitation "
              "from a short sample), which this tool does not run yet, has passed.")
    else:
        print(f"Publish nothing made with this model, neither the model file nor audio: {not_agreed} of "
              f"{len(downloaded)} volunteers did not agree to the publication of models.")


if __name__ == "__main__":
    main()
