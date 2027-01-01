"""
What the imitation check (quenya_tts.imitation) needs from Toucan: both models, and the speaker encoder at the fixed
version and checksums of quenya_tts.imitation. Nothing is loaded or downloaded when this module is imported.

quenya_tts.publish uses it after every training that is meant for a release. The training loads the same encoder, so
put the checked files in its place before it:

    python -m quenya_tts.imitation_toucan
"""

import os
import shutil
import sys

from quenya_tts.imitation import ENCODER, ENCODER_FILES, ENCODER_REVISION, MODELS, CheckFailed
from quenya_tts.toucan import MODEL_DIR, file_sha256, setup_toucan

# Where Toucan keeps its speaker encoder (InferenceInterfaces/ToucanTTSInterface.py, below its MODEL_DIR)
ENCODER_DIR = os.path.join(MODEL_DIR, "Embedding", "speechbrain_speaker_embedding_ecapa")
# SpeechBrain keeps every weight file under the name it has in hyperparams.yaml, with .ckpt
ENCODER_NAMES = {"label_encoder.txt": "label_encoder.ckpt"}


def place_encoder():
    """
    Puts the pinned speaker encoder where Toucan and SpeechBrain look for it, and returns that folder. SpeechBrain
    0.5.13 cannot be given a version for the weights (its from_hparams passes one on for hyperparams.yaml only, and
    there in the place of another argument), but it takes every file that is already in savedir as it is. So call this
    before anything loads the encoder, ToucanTTSInterface included.
    """
    from huggingface_hub import hf_hub_download
    os.makedirs(ENCODER_DIR, exist_ok=True)
    for file, sha256 in ENCODER_FILES.items():
        path = os.path.join(ENCODER_DIR, ENCODER_NAMES.get(file, file))
        if os.path.isfile(path) and file_sha256(path) == sha256:
            continue
        fetched = hf_hub_download(cache_dir=MODEL_DIR, repo_id=ENCODER, filename=file, revision=ENCODER_REVISION)
        # a copy, not a link to the cache, and checked after copying: what is checked is what is loaded
        new = path + ".new"
        shutil.copyfile(fetched, new)
        if file_sha256(new) != sha256:
            os.remove(new)
            raise CheckFailed(f"{file} of {ENCODER} is not the expected file: not loading it")
        os.replace(new, path)
    # SpeechBrain also asks for custom.py, code of the model's own. The pinned version has none: an empty one here
    # keeps SpeechBrain from asking Hugging Face for it.
    custom = os.path.join(ENCODER_DIR, "custom.py")
    if os.path.lexists(custom):
        os.remove(custom)
    open(custom, "w").close()
    return ENCODER_DIR


class Speaker:
    """One Toucan reader that speaks with either of two models: only the text-to-spectrogram part is exchanged."""

    def __init__(self, tts, phonemize, models):
        self.tts, self.phonemize, self.models = tts, phonemize, models

    def speak(self, model, embedding, sentence, seed):
        """(samples, rate) of the sentence, read by this model with the voice of this speaker embedding."""
        import torch

        from quenya_tts.read import synthesize
        self.tts.phone2mel = self.models[model]
        self.tts.set_utterance_embedding(embedding=torch.tensor(embedding, dtype=torch.float32))
        # Toucan draws the noise it starts a spectrogram from with torch's generator (Modules/ToucanTTS/
        # flow_matching.py) and sets no seed. The same seed gives both models the same numbers; they fall on the
        # same places only while both predict the same length.
        torch.manual_seed(seed)
        # no lead-in: it would be spoken twice. No watermark: the audio only goes to the encoder, and is never saved.
        return synthesize(self.tts, self.phonemize(sentence), lead_seconds=0, watermark=False)


def load_models(quenya_path, device="cpu"):
    """A Speaker with the pretrained model and the Quenya model at quenya_path."""
    from quenya_tts.read import load_reader
    quenya_path = os.path.abspath(quenya_path)
    setup_toucan()
    place_encoder()  # first: Toucan's interface loads it as well
    tts, phonemize = load_reader(device=device)  # without a model: the pretrained one, at its fixed version
    import torch
    from Modules.ToucanTTS.InferenceToucanTTS import ToucanTTS

    # as ToucanTTSInterface.__init__ does it
    checkpoint = torch.load(quenya_path, map_location="cpu")
    quenya = ToucanTTS(weights=checkpoint["model"], config=checkpoint["config"])
    with torch.no_grad():
        quenya.store_inverse_all()
    quenya = quenya.to(torch.device(device)).eval()
    return Speaker(tts, phonemize, dict(zip(MODELS, (tts.phone2mel, quenya))))


def main():
    try:
        place_encoder()
    except (CheckFailed, OSError) as err:
        sys.exit(f"The imitation check could not be done after this training: {err}.")
    print("The speaker encoder of the imitation check is in its place.")


if __name__ == "__main__":
    main()
