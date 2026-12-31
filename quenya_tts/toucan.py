"""
Glue between Quenya and an unmodified IMS-Toucan checkout (the toucan/ git submodule).

Toucan has no Quenya language. Instead of adding one to its code, Quenya text is converted to IPA with
quenya_g2p and handed to Toucan as phonemes, which Toucan accepts for both inference and training.
Quenya borrows the Finnish language embedding, because the pretrained model has none for Quenya.
"""

import logging
import os
import sys
import warnings

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOUCAN_DIR = os.environ.get("TOUCAN_DIR", os.path.join(REPO_DIR, "toucan"))
MODEL_DIR = os.path.join(REPO_DIR, "Models")
CORPORA_DIR = os.path.join(REPO_DIR, "Corpora")

# ISO 639-3 code whose language embedding Quenya borrows
PROXY_LANGUAGE = "fin"

# Toucan's model files that this code fetches itself, at a fixed version of their repository on Hugging Face
# and with the SHA-256 of each: such files are loaded with torch.load, which runs what is in them, on the machine
# that holds the volunteers' recordings. A change to that repository changes nothing here until someone has
# looked at it. The reader hands Toucan its model and its vocoder from here (read.py): left to itself, Toucan
# fetches both at whatever version the repository holds that day. (What Toucan fetches by itself for a training,
# its aligner and its codec, and the phone recogniser are not pinned. Its speaker encoder is, in a run that ends with a
# release: cloud_run.sh has quenya_tts.imitation_toucan put the checked files in its place before the training.)
TOUCAN_REPO = "Flux9665/ToucanTTS"
TOUCAN_REVISION = "e0afe0ef703d2178dd7dc74ec298693ddb10e720"  # of 6 November 2024
TOUCAN_FILES = {
    "ToucanTTS.pt": "b36d5d79669ef2b36b1edbf6196132ba95c9e6b03c799d679191e259fe561a59",
    "Vocoder.pt": "3f4fa1ea04b2f723cdf4b7fed3ccc73b07fd8dd84723f1e8bc7dee80094ffdbf",
    "embedding_gan.pt": "d8e9cdad432cc4ee0301754cce730d000c37b26a4cf3baab21a5c3447b725fc9",
}


def file_sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def toucan_file(name, cache_dir):
    """Downloads one of TOUCAN_FILES at the fixed version (or takes it from the cache) and checks it. Returns its path."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(cache_dir=cache_dir, repo_id=TOUCAN_REPO, filename=name, revision=TOUCAN_REVISION)
    found = file_sha256(path)
    if found != TOUCAN_FILES[name]:
        sys.exit(f"{name} of {TOUCAN_REPO} at {TOUCAN_REVISION} has SHA-256 {found}, not the {TOUCAN_FILES[name]} in "
                 "quenya_tts/toucan.py: not loading it.")
    return path


# The settings that open the site's storage (quenya_tts.volunteers takes them from the environment). Toucan, its
# packages and the model files it loads are not started in a process that has them: they are far more code than
# the few pinned packages that fetch and upload (requirements-fetch.txt), and they need none of these settings.
STORAGE_SECRETS = ("STORAGE_KEY", "STORAGE_SECRET_ACCESS_KEY")


def storage_secrets_set():
    """The names of the storage's secret settings that this process has in its environment."""
    return [name for name in STORAGE_SECRETS if os.environ.get(name)]


def setup_toucan(change_dir=False):
    """
    Makes Toucan's modules importable and points its storage at this repository's Models/ and Corpora/.

    Toucan imports its modules by top-level name (Preprocessing, Modules, Utility, ...) and reads a few
    files by paths relative to its own folder, so training also needs change_dir=True. Call this before
    importing anything from Toucan, and turn user paths into absolute paths before changing directory.

    It refuses in a process that holds the storage's keys (STORAGE_SECRETS).
    """
    held = storage_secrets_set()
    if held:
        sys.exit(f"{' and '.join(held)} {'is' if len(held) == 1 else 'are'} set in this shell, and Toucan is not "
                 "loaded next to the keys of the storage. Run this in a shell, as a user or on a computer that "
                 "does not have them.")
    if not os.path.exists(os.path.join(TOUCAN_DIR, "Preprocessing", "TextFrontend.py")):
        sys.exit(f"IMS-Toucan not found in {TOUCAN_DIR}. Run: git submodule update --init")
    # Toucan and the torch version it pins trigger deprecation notices (torch.load weights_only, weight_norm)
    # on every model load; they are about future torch releases, not about anything going wrong here
    warnings.filterwarnings("ignore", category=FutureWarning)
    # speechbrain (Toucan's speaker embedding) warns that it cannot plot training figures without torchvision;
    # nothing here plots
    logging.getLogger("speechbrain.utils.train_logger").setLevel(logging.ERROR)
    if TOUCAN_DIR not in sys.path:
        sys.path.insert(0, TOUCAN_DIR)
    import Utility.storage_config as storage_config
    storage_config.MODEL_DIR = MODEL_DIR + os.sep
    storage_config.PREPROCESSING_DIR = CORPORA_DIR + os.sep
    if change_dir:
        os.chdir(TOUCAN_DIR)


class QuenyaPhonemizer:
    """Turns Quenya text into the phoneme strings Toucan expects as input (with its pause and end markers)."""

    def __init__(self, device="cpu"):
        setup_toucan()
        from Preprocessing.TextFrontend import ArticulatoryCombinedTextFrontend
        self.frontend = ArticulatoryCombinedTextFrontend(language=PROXY_LANGUAGE, device=device, silent=True)

    def __call__(self, text):
        from quenya_g2p import to_ipa
        ipa = to_ipa(text).rstrip(" ,;:")
        if not ipa.endswith((".", "!", "?")):
            # Toucan copies the pitch and energy of the third-to-last symbol onto the last two (the final pause
            # and the end marker). Without a final punctuation mark that symbol is the last sound, so the
            # pause gets voiced and an extra vowel is heard after the last word ("súrinen,").
            ipa += "."
        return self.frontend.postprocess_phoneme_string(ipa,
                                                        for_feature_extraction=True,
                                                        include_eos_symbol=True,
                                                        for_plot_labels=False)
