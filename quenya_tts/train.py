"""
Fine-tunes the pretrained multilingual ToucanTTS model on Quenya.

Transcripts are converted to phonemes with quenya_g2p and given to Toucan as phoneme input, with the
Finnish language embedding, so Toucan itself is used unmodified. The public model is trained only on the
volunteer recordings, which volunteers gave for training; --experimental also uses Atanquesta and Glaemscrafu,
whose licences do not allow publishing the result. The model folder gets a training.json saying which corpora
were used; quenya_tts.publish refuses to release a model trained on anything but the public corpora. Toucan's progress plots show its Finnish example sentence, since it has
no Quenya one.

The volunteers' corpus is only trained on after a gated download: quenya_tts.volunteers download --for-training
leaves its mark (training-allowed.json) in the corpus, and the training refuses to start without a mark of the last
24 hours: the site's Privacy Notice tells volunteers that a training fetches its recordings at most one day before
it starts. It also refuses --wandb with that corpus: training logs of volunteers' voices must not go to an outside
service.

training.json in the model folder says what the model learned from: the corpora, the volunteers' recordings and
how much speech of each volunteer, over all runs, and when each run's recordings were fetched. A folder that was
trained in more than once counts as having heard everything any of its runs heard, also when a later run started
again from the pretrained model: start a model you mean to release in a folder of its own. A training that starts from an earlier checkpoint
(--resume_checkpoint) takes over that checkpoint's training.json and refuses without one: quenya_tts.publish
must see everything the weights heard. For the same reason a training refuses a model folder whose own
training.json cannot be read or does not say which volunteer recordings were used, and one that holds
checkpoints without a training.json (folder_problem).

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

GATE_HOURS = 24  # how long the mark of a gated download stays valid (the site's Privacy Notice says one day)


def write_training_info(save_dir, corpora, public, recordings=None, seconds=None, base=None, downloaded_at=None):
    """
    Records in the model folder what the model was trained on, over all its runs: the corpora, and, for the
    volunteers' corpus, which recordings (their speaker names, from the mark of the gated download) and how many
    seconds of speech of each volunteer were really in the corpus. quenya_tts.publish compares them with the
    download it is given and counts the group from them. base: the training.json of the checkpoint this training
    starts from (base_info), whose runs, corpora and recordings this model has heard as well. Keep this file with
    the model, and private.
    """
    path = os.path.join(save_dir, "training.json")
    info = {"corpora": [], "public": True, "runs": []}
    if os.path.exists(path):
        with open(path, encoding="utf8") as f:
            info = json.load(f)
    for earlier in [base] if base else []:
        info["corpora"] = sorted(set(info["corpora"]) | set(earlier.get("corpora") or []))
        info["public"] = info["public"] and bool(earlier.get("public"))
        known = {json.dumps(run, sort_keys=True) for run in info["runs"]}
        info["runs"] = [run for run in earlier.get("runs") or [] if json.dumps(run, sort_keys=True) not in known] + info["runs"]
        if VOLUNTEERS_CORPUS in (earlier.get("corpora") or []):
            info["volunteer_recordings"] = sorted(set(info.get("volunteer_recordings", []))
                                                  | set(earlier.get("volunteer_recordings") or []))
            info["volunteer_seconds"] = merge_seconds(info.get("volunteer_seconds"), earlier.get("volunteer_seconds"))
    info["corpora"] = sorted(set(info["corpora"]) | set(corpora))
    info["public"] = info["public"] and public
    run = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "corpora": list(corpora)}
    # When the recordings of this run were fetched: up to a day before it started. Whoever left in between is in
    # this run, so quenya_tts.volunteers counts from here when it decides whether a model holds a deleted voice.
    if downloaded_at:
        run["downloaded_at"] = downloaded_at
    info["runs"].append(run)
    if recordings is not None:
        info["volunteer_recordings"] = sorted(set(info.get("volunteer_recordings", [])) | set(recordings))
    if seconds is not None:
        info["volunteer_seconds"] = merge_seconds(info.get("volunteer_seconds"), seconds)
    with open(path, "w", encoding="utf8") as f:
        json.dump(info, f, indent=2)


VOLUNTEERS_CORPUS = "Volunteers"  # quenya_tts.corpora.VOLUNTEERS, which this file imports only when it runs


def merge_seconds(first, second):
    """Seconds of speech per volunteer over runs: the most that any run held (the runs share most clips)."""
    merged = dict(first or {})
    for volunteer, seconds in (second or {}).items():
        merged[volunteer] = max(float(seconds), float(merged.get(volunteer, 0)))
    return merged


def base_info(resume_checkpoint):
    """
    The training.json next to the checkpoint a training starts from: what those weights have already heard.
    Returns (info, problem). A checkpoint without one could hold anyone's voice, so it is refused.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(resume_checkpoint)), "training.json")
    try:
        with open(path, encoding="utf8") as f:
            info = json.load(f)
        if not isinstance(info, dict) or not isinstance(info.get("corpora"), list):
            raise ValueError("not a training.json")
    except (OSError, ValueError):
        return None, (f"there is no readable training.json next to {resume_checkpoint}, so it is unknown what that "
                      "checkpoint was trained on; start from the pretrained model, or put its training.json there")
    if VOLUNTEERS_CORPUS in info["corpora"] and not info.get("volunteer_recordings"):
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
    try:
        with open(path, encoding="utf8") as f:
            info = json.load(f)
        if not isinstance(info, dict) or not isinstance(info.get("corpora"), list):
            raise ValueError("not a training.json")
    except (OSError, ValueError):
        return f"{path} cannot be read, so it is unknown what the checkpoints in that folder were trained on; {elsewhere}"
    if VOLUNTEERS_CORPUS in info["corpora"] and not info.get("volunteer_recordings"):
        return (f"{path} is from before trainings noted which volunteer recordings they used, so it is unknown "
                f"whose voices the checkpoints in that folder hold; {elsewhere}")
    return None


def gate_time(corpora):
    """When the gated download behind the Volunteers corpus was made (the "at" of its mark), or None."""
    from quenya_tts.corpora import GATE_FILE, VOLUNTEERS, corpus_root
    if VOLUNTEERS not in corpora:
        return None
    try:
        with open(os.path.join(corpus_root(VOLUNTEERS), GATE_FILE), encoding="utf8") as f:
            return str(json.load(f)["at"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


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
    from quenya_tts.corpora import GATE_FILE, VOLUNTEERS, corpus_root
    if VOLUNTEERS not in corpora:
        return None
    try:
        with open(os.path.join(corpus_root(VOLUNTEERS), GATE_FILE), encoding="utf8") as f:
            return [str(name) for name in json.load(f).get("recordings") or []]
    except (OSError, ValueError, AttributeError, TypeError):
        return []


def check_corpora(corpora, wandb=False, now=None):
    """Returns None if training on these corpora may start, otherwise why not. Imports nothing heavy, for tests."""
    from quenya_tts.corpora import GATE_FILE, VOLUNTEERS, corpus_root
    if VOLUNTEERS not in corpora:
        return None
    if wandb:
        return "--wandb would send training logs of volunteers' voices to an outside service; train without it"
    again = ("run \"python -m quenya_tts.volunteers download --for-training\" first, then the prepare_corpus commands "
             "it prints")
    path = os.path.join(corpus_root(VOLUNTEERS), GATE_FILE)
    try:
        with open(path, encoding="utf8") as f:
            at = datetime.datetime.fromisoformat(json.load(f)["at"].replace("Z", "+00:00"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return f"the {VOLUNTEERS} corpus has no readable mark of a gated download ({path}): {again}"
    if not at.tzinfo:
        at = at.replace(tzinfo=datetime.timezone.utc)
    now = now or datetime.datetime.now(datetime.timezone.utc)
    if now - at > datetime.timedelta(hours=GATE_HOURS):
        return f"the mark of the gated download in the {VOLUNTEERS} corpus is older than {GATE_HOURS} hours: {again}"
    return None


def main():
    parser = argparse.ArgumentParser(description="Fine-tune ToucanTTS on Quenya.")
    parser.add_argument("--gpu_id", default="0", help="which CUDA GPU to use")
    parser.add_argument("--experimental", action="store_true", help="also train on Atanquesta and Glaemscrafu (not for publishing)")
    parser.add_argument("--corpora", nargs="+", default=None,
                        help="train on exactly these corpora instead (e.g. --corpora Glaemscrafu for a test run)")
    parser.add_argument("--resume_checkpoint", default=None, help="continue from this checkpoint instead of the pretrained model")
    parser.add_argument("--resume", action="store_true", help="resume the previous run in the model folder")
    parser.add_argument("--model_dir", default=None, help="where to save checkpoints (default: Models/ToucanTTS_Quenya[_experimental])")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--checkpoint_every", type=int, default=250,
                        help="save a checkpoint (and best.pt) every this many steps; Toucan's default is once per epoch, "
                             "which on a small corpus means every few steps")
    parser.add_argument("--batch_size", type=int, default=12, help="lower this if the GPU runs out of memory")
    parser.add_argument("--lr", type=float, default=1e-5, help="with more than ~1000 recordings this can go up to 1e-4")
    parser.add_argument("--wandb", action="store_true",
                        help="log to Weights & Biases (refused with the Volunteers corpus)")
    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    from quenya_tts.corpora import EXPERIMENTAL_CORPORA, PUBLIC_CORPORA, read_phonemized
    from quenya_tts.toucan import MODEL_DIR, PROXY_LANGUAGE, QuenyaPhonemizer, setup_toucan, toucan_file

    public = not args.experimental and set(args.corpora or PUBLIC_CORPORA) <= set(PUBLIC_CORPORA)
    save_dir = os.path.abspath(args.model_dir) if args.model_dir else os.path.join(
        MODEL_DIR, "ToucanTTS_Quenya" + ("" if public else "_experimental"))
    resume_checkpoint = os.path.abspath(args.resume_checkpoint) if args.resume_checkpoint else None
    corpora = args.corpora or PUBLIC_CORPORA + (EXPERIMENTAL_CORPORA if args.experimental else [])
    refused = check_corpora(corpora, args.wandb)
    if refused:
        parser.exit(1, f"Training refused: {refused}.\n")
    recordings = gate_recordings(corpora)
    downloaded_at = gate_time(corpora)
    base = None
    if resume_checkpoint:
        base, refused = base_info(resume_checkpoint)
        if refused:
            parser.exit(1, f"Training refused: {refused}.\n")
    refused = folder_problem(save_dir)
    if refused:
        parser.exit(1, f"Training refused: {refused}.\n")
    phonemize = QuenyaPhonemizer()
    transcripts = {name: read_phonemized(name, phonemize) for name in corpora}  # before changing directory
    seconds = volunteer_seconds(transcripts[VOLUNTEERS_CORPUS]) if VOLUNTEERS_CORPUS in corpora else None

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
    write_training_info(save_dir, corpora, public, recordings, seconds, base, downloaded_at)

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
