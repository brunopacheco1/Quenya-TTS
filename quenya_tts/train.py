"""
Fine-tunes the pretrained multilingual ToucanTTS model on Quenya.

Transcripts are converted to phonemes with quenya_g2p and given to Toucan as phoneme input, with the
Finnish language embedding, so Toucan itself is used unmodified. The public model is trained only on the
volunteer recordings, which volunteers gave for training; --experimental uses Atanquesta and Glaemscrafu instead,
whose licences do not allow publishing the result. The volunteers' corpus is never trained together with any other
corpus, also not through a checkpoint or a model folder that heard one (mix_problem): the volunteers consented to
training so that a model can be published later, and such a mix never can be. The model folder gets a training.json saying which corpora were used;
quenya_tts.publish refuses to release a model trained on anything but the public corpora. Toucan's progress plots
show its Finnish example sentence, since it has no Quenya one.

The volunteers' corpus is only trained on after a gated download: quenya_tts.volunteers download --for-training
--series <name> leaves its mark (training-allowed.json) in the corpus, and the training refuses to start without a mark
of the last 24 hours: the site's Privacy Notice tells volunteers that a training fetches its recordings at most one day
before it starts. The mark must also name the series of trainings that was announced to the volunteers, and the
download must be from its first day or later. This holds for every training on volunteers' recordings, a test with
--no-release included. It also refuses --wandb with that corpus: training logs of volunteers' voices must not go to an outside
service.

training.json in the model folder says what the model learned from: the corpora, the volunteers' recordings, their
full volunteer ids and how much speech of each volunteer, over all runs, and when each run's recordings were
fetched. It is private: quenya_tts.publish never copies the ids or the names of recordings. A folder that was
trained in more than once counts as having heard everything any of its runs heard, also when a later run started
again from the pretrained model: start a model you mean to release in a folder of its own. A training that starts
from an earlier checkpoint (--resume_checkpoint) takes over that checkpoint's training.json and refuses without
one: quenya_tts.publish must see everything the weights heard. For the same reason a training refuses a model
folder whose own training.json cannot be read or does not say which volunteer recordings were used, and one that
holds checkpoints without a training.json (folder_problem). And whoever is left out of a download must not come back
through an earlier model: a training refuses a checkpoint or a folder that heard recordings which the download it is
given does not hold (heard_more_problem). A training that is repeated without someone starts from the pretrained model.

--no-release is for a test with the maintainer's own voice only: training.json then says that the model is never to
be published (NEVER_PUBLISH), and quenya_tts.publish refuses it. The mark stays: a folder or a checkpoint that has it
passes it on to everything trained from it. So such a model gets a folder of its own. Volunteers agreed only to the
training of models that can be published later, so a training that has the mark is refused when its data, or what the
model heard before, holds more than one volunteer (no_release_problem). Nothing here can tell whose voice the one is.

Run from the repository root, on a machine with a CUDA GPU:
    python -m quenya_tts.train --gpu_id 0
    python -m quenya_tts.train --gpu_id 0 --experimental
    python -m quenya_tts.train --gpu_id 0 --corpora Glaemscrafu --steps 500   # a short test run
"""

import argparse
import datetime
import json
import os
import time

from quenya_tts.corpora import (EXPERIMENTAL_CORPORA, GATE_FILE, PUBLIC_CORPORA, VOLUNTEERS, corpus_root, name_problem,
                                read_phonemized, read_transcripts)

NEVER_PUBLISH = "never_publish"  # in training.json: true after a training with --no-release, and it stays true
GATE_HOURS = 24  # how long the mark of a gated download stays valid (the site's Privacy Notice says one day)


def write_training_info(save_dir, corpora, public, recordings=None, seconds=None, base=None, downloaded_at=None,
                        volunteer_ids=None, no_release=False, series=None):
    """
    Records in the model folder what the model was trained on, over all its runs: the corpora, and, for the
    volunteers' corpus, which recordings (their speaker names, from the mark of the gated download) and how many
    seconds of speech of each volunteer were really in the corpus. quenya_tts.publish compares them with the
    download it is given and counts the group from them. base: the training.json of the checkpoint this training
    starts from (base_info), whose runs, corpora and recordings this model has heard as well. volunteer_ids: the
    full ids of the volunteers behind the recordings, who are the ones to ask before the model is published.
    no_release: marks the model as never publishable; nothing here ever takes that mark away. series: the series of
    trainings this run belongs to, which quenya_tts.model_tests asks for before it opens a test. Keep this file with the
    model, and private.
    """
    path = os.path.join(save_dir, "training.json")
    info = {"corpora": [], "public": True, "runs": []}
    if os.path.exists(path):
        with open(path, encoding="utf8") as f:
            info = json.load(f)
    if no_release or never_publish(info) or never_publish(base):  # the mark must not get lost
        info[NEVER_PUBLISH] = True
    if base:
        info["corpora"] = sorted(set(info["corpora"]) | set(base["corpora"]))
        info["public"] = info["public"] and bool(base.get("public"))
        info["runs"] = [run for run in base.get("runs") or [] if run not in info["runs"]] + info["runs"]
        if VOLUNTEERS in base["corpora"]:
            info["volunteer_recordings"] = sorted(set(info.get("volunteer_recordings", []))
                                                  | set(base["volunteer_recordings"]))
            info["volunteer_ids"] = sorted(set(info.get("volunteer_ids", [])) | set(base.get("volunteer_ids") or []))
            info["volunteer_seconds"] = merge_seconds(info.get("volunteer_seconds"), base.get("volunteer_seconds"))
    info["corpora"] = sorted(set(info["corpora"]) | set(corpora))
    info["public"] = info["public"] and public
    run = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "corpora": list(corpora)}
    # When the recordings of this run were fetched: up to a day before it started. Whoever left in between is in
    # this run, so quenya_tts.volunteers counts from here when it decides whether a model holds a deleted voice.
    if downloaded_at:
        run["downloaded_at"] = downloaded_at
    if series:
        run["series"] = series
    info["runs"].append(run)
    if recordings is not None:
        info["volunteer_recordings"] = sorted(set(info.get("volunteer_recordings", [])) | set(recordings))
    if volunteer_ids is not None:
        info["volunteer_ids"] = sorted(set(info.get("volunteer_ids", [])) | set(volunteer_ids))
    if seconds is not None:
        info["volunteer_seconds"] = merge_seconds(info.get("volunteer_seconds"), seconds)
    with open(path, "w", encoding="utf8") as f:
        json.dump(info, f, indent=2)


def merge_seconds(first, second):
    """Seconds of speech per volunteer over runs: the most that any run held (the runs share most clips)."""
    merged = dict(first or {})
    for volunteer, seconds in (second or {}).items():
        merged[volunteer] = max(float(seconds), float(merged.get(volunteer, 0)))
    return merged


def read_info(folder):
    """The training.json in this folder, or None if there is none that can be read."""
    try:
        with open(os.path.join(folder, "training.json"), encoding="utf8") as f:
            info = json.load(f)
    except (OSError, ValueError):
        return None
    return info if isinstance(info, dict) and isinstance(info.get("corpora"), list) else None


def voices_unknown(info):
    """Whether a training.json names the volunteers' corpus without saying which recordings were used."""
    return VOLUNTEERS in info["corpora"] and not info.get("volunteer_recordings")


def base_info(resume_checkpoint):
    """
    The training.json next to the checkpoint a training starts from: what those weights have already heard.
    Returns (info, problem). A checkpoint without one could hold anyone's voice, so it is refused.
    """
    info = read_info(os.path.dirname(os.path.abspath(resume_checkpoint)))
    if info is None:
        return None, (f"there is no readable training.json next to {resume_checkpoint}, so it is unknown what that "
                      "checkpoint was trained on; start from the pretrained model, or put its training.json there")
    if voices_unknown(info):
        return None, (f"the training.json next to {resume_checkpoint} is from before trainings noted which volunteer "
                      "recordings they used, so it is unknown whose voices that checkpoint holds; start from the "
                      "pretrained model")
    return info, None


def folder_problem(save_dir):
    """
    Why a training cannot add to this model folder, or None. The folder's training.json is taken over (a folder
    counts as having heard everything any of its runs heard). One that cannot be read, or that names the
    volunteers' corpus without saying which recordings, would turn "it is unknown whose voices this folder holds"
    into a list that looks complete; so would checkpoints without any training.json.
    """
    path = os.path.join(save_dir, "training.json")
    elsewhere = "train in another folder (--model_dir), or delete this one"
    if not os.path.exists(path):
        if os.path.isdir(save_dir) and any(name.endswith(".pt") for name in os.listdir(save_dir)):
            return (f"{save_dir} holds checkpoints but no training.json, so it is unknown what they were trained "
                    f"on; {elsewhere}")
        return None
    info = read_info(save_dir)
    if info is None:
        return f"{path} cannot be read, so it is unknown what the checkpoints in that folder were trained on; {elsewhere}"
    if voices_unknown(info):
        return (f"{path} is from before trainings noted which volunteer recordings they used, so it is unknown "
                f"whose voices the checkpoints in that folder hold; {elsewhere}")
    return None


def read_gate(corpora):
    """The mark of the gated download in the Volunteers corpus: {} if it cannot be read, or that corpus is not trained on."""
    if VOLUNTEERS not in corpora:
        return {}
    try:
        with open(os.path.join(corpus_root(VOLUNTEERS), GATE_FILE), encoding="utf8") as f:
            gate = json.load(f)
    except (OSError, ValueError):
        return {}
    return gate if isinstance(gate, dict) else {}


def gate_time(corpora):
    """When the gated download behind the Volunteers corpus was made (the "at" of its mark), or None."""
    return read_gate(corpora).get("at")


def gate_series(corpora):
    """The series of trainings the gated download behind the Volunteers corpus was made for, or None."""
    return read_gate(corpora).get("series")


def volunteer_seconds(transcripts):
    """
    Seconds of speech per volunteer in the corpus that is trained on, from the WAV files' headers: {"v" + the
    first 8 characters of their id: seconds}. prepare_corpus names each clip <speaker>_<line>.wav, and the
    speaker of a volunteer's recording is v<8 characters>_<recording>. A file that cannot be read counts as
    nothing, so the count is never too high.
    """
    import wave
    seconds = {}
    for path in transcripts:
        volunteer = os.path.basename(path).split("_")[0]
        try:
            with wave.open(path, "rb") as f:
                length = f.getnframes() / f.getframerate()
        except (OSError, EOFError, wave.Error, ZeroDivisionError):
            continue
        seconds[volunteer] = seconds.get(volunteer, 0.0) + length
    return {volunteer: round(total, 1) for volunteer, total in seconds.items()}


def gate_recordings(corpora):
    """
    The volunteer recordings this training may use: the list in the mark of the gated download, in the Volunteers
    corpus. None when that corpus is not trained on. Read before Toucan changes the working directory.
    """
    return list(read_gate(corpora).get("recordings") or []) if VOLUNTEERS in corpora else None


def gate_volunteers(corpora):
    """The full ids of the volunteers behind those recordings, from the same mark. None as for gate_recordings."""
    return list(read_gate(corpora).get("volunteer_ids") or []) if VOLUNTEERS in corpora else None


def model_folder(models, public, no_release):
    """
    Where the checkpoints go without --model_dir. Each kind has a folder of its own, so that a test with
    --no-release never leaves its mark on a model that is meant for a release.
    """
    return os.path.join(models, "ToucanTTS_Quenya" + ("_experimental" if not public else
                                                      "_no_release" if no_release else ""))


def mix_problem(corpora):
    """
    Why one model may not learn from all of these corpora, or None. The volunteers' corpus is never trained
    together with any other corpus, the thesis corpora included: a model that learned from another corpus is never
    published, and the volunteers consented to training so that a model can be published later.
    """
    others = sorted(set(corpora) - set(PUBLIC_CORPORA))
    if VOLUNTEERS not in corpora or not others:
        return None
    return (f"the {VOLUNTEERS} corpus is never trained together with {' or '.join(others)}: a model that learned "
            "from any other corpus is never published, and the volunteers consented to training so that a model can "
            f"be published later. Train on {VOLUNTEERS} alone or on the other corpora alone, each in a folder of its own and not "
            "from a checkpoint of the other")


def never_publish(info):
    """Whether a training.json (or None) marks its model as never publishable. Anything but a plain "false" does."""
    return (info or {}).get(NEVER_PUBLISH, False) is not False


def voices_heard(infos, clips=()):
    """
    The volunteers behind some lists of recordings, as the first 8 characters of their ids. infos: training.json
    contents or marks of a gated download, or None; clips: the audio files of the Volunteers corpus. Each names its
    volunteers in its own way, and all of them count.
    """
    found = set()
    for info in infos:
        info = info or {}
        found |= {str(volunteer)[:8] for volunteer in info.get("volunteer_ids") or []}
        speakers = [*(info.get("volunteer_recordings") or []), *(info.get("recordings") or [])]
        found |= {str(speaker).split("_")[0][1:] for speaker in speakers}  # v<8 characters>_<recording>
    return found | {os.path.basename(path).split("_")[0][1:] for path in clips}


def no_release_problem(volunteers):
    """
    Why a model that can never be published may not learn from these volunteers, or None. Volunteers consented to
    training so that a model can be published later. A model with the mark never can be, so it is for one voice, the
    maintainer's own.
    """
    if len(volunteers) == 1:
        return None
    if not volunteers:
        return ("a model that can never be published (--no-release) is only for the maintainer's own voice, and it is "
                "unknown whose recordings these are")
    return (f"a model that can never be published (--no-release) is only for the maintainer's own voice, and these "
            f"are the recordings of {len(volunteers)} volunteers. They consented to training so that a model can be "
            "published later")


def heard_more_problem(recordings, infos):
    """
    Why a training on these recordings may not go on from a model that heard others, or None. infos: the training.json
    of the checkpoint and of the model folder, or None. Those it heard and that are not in the download any more are
    of people who are not included now (they said no, did not answer, or left), and the new model would hold them.
    """
    heard = {speaker for info in infos if info for speaker in info.get("volunteer_recordings") or []}
    left_out = heard - set(recordings or ())
    if not left_out:
        return None
    return (f"the checkpoint or the model folder it goes on from heard {len(left_out)} recordings that are not in this "
            "download: the new model would hold the voices of people who are not included. Start from the pretrained "
            "model, in a new folder (--model_dir)")


def heard_before(save_dir, base=None):
    """
    The corpora the new model counts as having heard before this training: those of the checkpoint it starts from
    (base, from base_info) and those in the model folder's own training.json, which write_training_info takes over.
    """
    # folder_problem refuses a folder whose training.json cannot be read
    return {name for info in (base, read_info(save_dir)) if info for name in info["corpora"]}


def check_corpora(corpora, wandb=False, now=None):
    """Returns None if training on these corpora may start, otherwise why not. Imports nothing heavy, for tests."""
    for name in corpora:
        if name_problem(name):
            return name_problem(name)
    mixed = mix_problem(corpora)
    if mixed:
        return mixed
    if VOLUNTEERS not in corpora:
        return None
    if wandb:
        return "--wandb would send training logs of volunteers' voices to an outside service; train without it"
    again = ("run \"python -m quenya_tts.volunteers download --for-training --series <name>\" first, then the "
             "prepare_corpus commands it prints")
    try:
        at = datetime.datetime.fromisoformat(gate_time(corpora).replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        path = os.path.join(corpus_root(VOLUNTEERS), GATE_FILE)
        return f"the {VOLUNTEERS} corpus has no readable mark of a gated download ({path}): {again}"
    if not at.tzinfo:
        at = at.replace(tzinfo=datetime.timezone.utc)
    now = now or datetime.datetime.now(datetime.timezone.utc)
    if now - at > datetime.timedelta(hours=GATE_HOURS):
        return f"the mark of the gated download in the {VOLUNTEERS} corpus is older than {GATE_HOURS} hours: {again}"
    gate = read_gate(corpora)
    try:
        starts = datetime.datetime.fromisoformat(gate["series_starts_at"].replace("Z", "+00:00"))
        announced = bool(gate["series"]) and isinstance(gate["series"], str) and starts <= at
    except (KeyError, ValueError, AttributeError, TypeError):
        announced = False
    if not announced:
        return (f"the mark of the gated download in the {VOLUNTEERS} corpus names no series of trainings that was "
                f"announced to the volunteers and could start by then: {again}")
    return None


def main():
    parser = argparse.ArgumentParser(description="Fine-tune ToucanTTS on Quenya.")
    parser.add_argument("--gpu_id", default="0", help="which CUDA GPU to use")
    parser.add_argument("--experimental", action="store_true",
                        help="train on Atanquesta and Glaemscrafu instead of the volunteers' recordings (not for "
                             "publishing; never together with them)")
    parser.add_argument("--corpora", nargs="+", default=None,
                        help="train on exactly these corpora instead (e.g. --corpora Glaemscrafu for a test run)")
    parser.add_argument("--resume_checkpoint", default=None, help="continue from this checkpoint instead of the pretrained model")
    parser.add_argument("--resume", action="store_true", help="resume the previous run in the model folder")
    parser.add_argument("--model_dir", default=None,
                        help="where to save checkpoints (default: Models/ToucanTTS_Quenya[_experimental or _no_release])")
    parser.add_argument("--no-release", action="store_true",
                        help="a test with your own voice only: mark the model as never publishable, so that "
                             "quenya_tts.publish refuses it and everything trained from it, for good. Refused with "
                             "the recordings of more than one volunteer")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--checkpoint_every", type=int, default=250,
                        help="save a checkpoint (and best.pt) every this many steps; Toucan's default is once per epoch, "
                             "which on a small corpus means every few steps")
    parser.add_argument("--batch_size", type=int, default=12, help="lower this if the GPU runs out of memory")
    parser.add_argument("--lr", type=float, default=1e-5, help="with more than ~1000 recordings this can go up to 1e-4")
    parser.add_argument("--wandb", action="store_true",
                        help="log to Weights & Biases (refused with the Volunteers corpus)")
    args = parser.parse_args()
    if args.experimental and args.corpora:
        parser.error("pass either --experimental or --corpora")

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    from quenya_tts.toucan import MODEL_DIR, PROXY_LANGUAGE, QuenyaPhonemizer, setup_toucan, toucan_file

    public = not args.experimental and set(args.corpora or PUBLIC_CORPORA) <= set(PUBLIC_CORPORA)
    save_dir = os.path.abspath(args.model_dir) if args.model_dir else model_folder(MODEL_DIR, public, args.no_release)
    resume_checkpoint = os.path.abspath(args.resume_checkpoint) if args.resume_checkpoint else None
    corpora = args.corpora or (EXPERIMENTAL_CORPORA if args.experimental else PUBLIC_CORPORA)
    refused = check_corpora(corpora, args.wandb)
    if refused:
        parser.exit(1, f"Training refused: {refused}.\n")
    recordings = gate_recordings(corpora)
    volunteer_ids = gate_volunteers(corpora)
    downloaded_at = gate_time(corpora)
    series = gate_series(corpora)
    base = None
    if resume_checkpoint:
        base, refused = base_info(resume_checkpoint)
        if refused:
            parser.exit(1, f"Training refused: {refused}.\n")
    refused = folder_problem(save_dir) or mix_problem(set(corpora) | heard_before(save_dir, base))
    if refused:
        parser.exit(1, f"Training refused: {refused}.\n")
    earlier = read_info(save_dir)
    if VOLUNTEERS in set(corpora) | heard_before(save_dir, base) and (
            args.no_release or never_publish(base) or never_publish(earlier)):
        clips = read_transcripts(VOLUNTEERS) if VOLUNTEERS in corpora else ()
        refused = no_release_problem(voices_heard([read_gate(corpora), base, earlier], clips))
        if refused:
            parser.exit(1, f"Training refused: {refused}.\n")
    refused = heard_more_problem(recordings, [base, earlier])
    if refused:
        parser.exit(1, f"Training refused: {refused}.\n")
    phonemize = QuenyaPhonemizer()
    transcripts = {name: read_phonemized(name, phonemize) for name in corpora}  # before changing directory
    seconds = volunteer_seconds(transcripts[VOLUNTEERS]) if VOLUNTEERS in corpora else None

    setup_toucan(change_dir=True)
    import torch
    from torch.utils.data import ConcatDataset

    from Modules.ToucanTTS.ToucanTTS import ToucanTTS
    from Modules.ToucanTTS.toucantts_train_loop_arbiter import train_loop
    from Utility.corpus_preparation import prepare_tts_corpus
    from Utility.storage_config import MODEL_DIR as TOUCAN_MODEL_DIR
    from Utility.storage_config import PREPROCESSING_DIR

    device = torch.device("cuda")
    os.makedirs(save_dir, exist_ok=True)
    write_training_info(save_dir, corpora, public, recordings, seconds, base, downloaded_at, volunteer_ids,
                        args.no_release, series)

    datasets = [prepare_tts_corpus(transcript_dict=transcripts[name],
                                   corpus_dir=os.path.join(PREPROCESSING_DIR, "Quenya_" + name),
                                   lang=PROXY_LANGUAGE,
                                   phone_input=True)
                for name in corpora]
    train_data = ConcatDataset(datasets)

    if args.wandb:
        import wandb
        wandb.init(name=f"ToucanTTS_Quenya_{time.strftime('%Y%m%d-%H%M%S')}")

    pretrained = toucan_file("ToucanTTS.pt", TOUCAN_MODEL_DIR)
    train_loop(net=ToucanTTS(),
               datasets=[train_data],
               device=device,
               save_directory=save_dir,
               batch_size=args.batch_size,
               eval_lang=PROXY_LANGUAGE,
               warmup_steps=500,
               lr=args.lr,
               path_to_checkpoint=resume_checkpoint or pretrained,
               fine_tune=not args.resume,
               resume=args.resume,
               steps=args.steps,
               steps_per_checkpoint=args.checkpoint_every,
               use_wandb=args.wandb,
               train_samplers=[torch.utils.data.RandomSampler(train_data)],
               gpu_count=1)
    if args.wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
