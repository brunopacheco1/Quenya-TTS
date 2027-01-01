#!/usr/bin/env bash
# Runs one training on a fresh GPU machine: installs Quenya-TTS, fetches the accepted volunteer recordings from the site's storage,
# trains, tests the model, and writes the release (artificial voice, watermarked samples) to $RUN/out. quenya_tts.gcore sends it
# over SSH, after exports for the variables below; the storage keys therefore never touch the machine's disk.
#
# Everything the run writes (the code, the environments, the recordings, the corpus, the checkpoints, out/) goes to
# $RUN, a disk encrypted with a random key that exists only in the machine's memory. Swap is switched off, so the
# key never reaches the disk either. When the machine powers off, at the time limit at the latest, the key is gone
# and nothing the run wrote can be read again, even if the machine itself is not deleted.
#
# The storage keys can read everything the site holds (and write it, unless they are a read-only pair). So the run
# has two phases, each its own SSH session, and only the first is given them:
#   PHASE=fetch   the encrypted disk; the code, cloned at an exact commit; a small environment with only the
#                 pinned, hash-checked packages of requirements-fetch.txt; the download of the recordings; and a
#                 check that a model trained on them could be released at all, before hours are spent on it. The
#                 run stops here also while quenya_tts/controls.json has no outsiders for the imitation test.
#   PHASE=train   the large requirements, which are not pinned, the corpus, the training and the release. This
#                 session never gets the keys, and the one that had them has ended: no process on the machine
#                 holds them any more, whatever the software installed here does. It also cannot become root:
#                 the fetch phase ends by taking that right away from the user, so that nothing installed here
#                 can read another process's memory or root's files (the watchdog's API key, with --watchdog).
#
#   PHASE           fetch or train
#   BRANCH          Quenya-TTS branch to clone
#   COMMIT          the exact commit to train with (it must be on GitHub)
#   STEPS           training steps
#   BATCH_SIZE      training batch size
#   TRAIN_SECONDS   stop training after this long, so the results can still be copied back before the time limit
#   KEEP_CHECKPOINT 1 copies best.pt to out/private, also when the release is refused (it holds a volunteer's voice:
#                 keep it private, and never publish it)
#   NO_RELEASE      1 trains for a test with the maintainer's own voice and makes no release: the model is marked as
#                 never publishable (train --no-release), so the licence is not checked, and nothing reads with it.
#                 It is refused when the download holds more than one volunteer
#   SERIES          the series of trainings that was announced to the volunteers. The download refuses before its first
#                 day, and leaves out whoever left the series, got no notice in time or is paused
#   WITHOUT_TEST    empty, or the model test whose training this run repeats: the same recordings, without everyone who
#                 said no in that test, took a yes back, is gone, or let their own time run out
#   STORAGE_ENDPOINT, STORAGE_REGION, STORAGE_ACCESS_KEY_ID, STORAGE_SECRET_ACCESS_KEY, STORAGE_KEY   (fetch only)
set -euo pipefail

RUN="$HOME/run"
REPO="$RUN/Quenya-TTS"
PY="$RUN/py311/bin/python"
OUT="$RUN/out"
DISK_FILE="/var/tmp/quenya-run.img"
DISK_NAME="quenya-run"
# Kept free on the boot disk outside the encrypted file (logs, the system), and the least the run needs inside it.
ROOM_MB=10240
MIN_DISK_MB=40960

fail() {
    echo "!!! $*" >&2
    exit 1
}

[[ "${COMMIT:-}" =~ ^[0-9a-f]{40}$ ]] || fail "COMMIT must be a full commit id, not '${COMMIT:-}'."
case "${NO_RELEASE:-0}" in
    0 | 1) ;;
    *) fail "NO_RELEASE must be 0 or 1, not '${NO_RELEASE}'." ;;
esac
NAME='^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$'
[[ "${SERIES:-}" =~ $NAME ]] || fail "SERIES must name the series of trainings that was announced to the volunteers, not '${SERIES:-}'."
DOWNLOAD_OPTIONS=(--for-training --series "$SERIES")
if [ -n "${WITHOUT_TEST:-}" ]; then
    [[ "$WITHOUT_TEST" =~ $NAME ]] || fail "WITHOUT_TEST must name a model test, not '$WITHOUT_TEST'."
    [ "${NO_RELEASE:-0}" = 0 ] || fail "WITHOUT_TEST repeats a training for a release: it does not go with NO_RELEASE=1."
    DOWNLOAD_OPTIONS+=(--without-test "$WITHOUT_TEST")
fi
TRAIN_OPTIONS=()
if [ "${NO_RELEASE:-0}" = 1 ]; then TRAIN_OPTIONS+=(--no-release); fi
case "${PHASE:-}" in
    fetch | train) ;;
    *) fail "PHASE must be fetch or train, not '${PHASE:-}'." ;;
esac

if [ "$PHASE" = fetch ]; then

echo "== Preparing the encrypted disk"
# No swap: memory written to swap would hold the disk's key and pieces of the recordings, unencrypted.
sudo swapoff -a
[ -z "$(swapon --show --noheadings)" ] || fail "could not switch swap off."
sudo DEBIAN_FRONTEND=noninteractive apt-get -qq update > /dev/null
sudo DEBIAN_FRONTEND=noninteractive apt-get -qq install -y git espeak-ng libportaudio2 ffmpeg python3-venv > /dev/null
if ! command -v cryptsetup > /dev/null; then
    sudo DEBIAN_FRONTEND=noninteractive apt-get -qq install -y cryptsetup-bin > /dev/null
fi
command -v cryptsetup > /dev/null \
    || fail "cryptsetup is missing and could not be installed: refusing to write the recordings unencrypted."
mkdir -p "$RUN"
if mountpoint -q "$RUN"; then
    fail "$RUN is already mounted: this script expects a fresh machine."
fi
FREE_MB=$(df --output=avail -BM /var/tmp | tail -1 | tr -dc '0-9')
DISK_MB=$((FREE_MB - ROOM_MB))
if [ "$DISK_MB" -lt "$MIN_DISK_MB" ]; then
    fail "only ${FREE_MB} MB free on the boot disk, $((MIN_DISK_MB + ROOM_MB)) MB needed for the encrypted disk:" \
        "give the machine a larger boot disk."
fi
sudo fallocate -l "${DISK_MB}M" "$DISK_FILE" || fail "could not make the file $DISK_FILE for the encrypted disk."
LOOP=$(sudo losetup --find --show "$DISK_FILE") || fail "could not attach $DISK_FILE as a loop device."
# Plain dm-crypt with a key read from /dev/urandom: the key is never written anywhere, and nobody knows it, so the
# data is lost (unreadable) when the machine powers off. That is the point.
sudo cryptsetup open --type plain --cipher aes-xts-plain64 --key-size 512 \
    --key-file /dev/urandom --keyfile-size 64 "$LOOP" "$DISK_NAME" \
    || fail "could not open the encrypted disk (cryptsetup)."
sudo mkfs.ext4 -q -E nodiscard "/dev/mapper/$DISK_NAME" || fail "could not format the encrypted disk."
sudo mount "/dev/mapper/$DISK_NAME" "$RUN" || fail "could not mount the encrypted disk at $RUN."
sudo chown "$(id -u):$(id -g)" "$RUN"
# Temporary files and caches go to the encrypted disk too, in case a tool keeps audio or text there.
mkdir -p "$OUT" "$RUN/tmp" "$RUN/cache"
export TMPDIR="$RUN/tmp" XDG_CACHE_HOME="$RUN/cache"
export QUENYA_CORPORA_DIR="$RUN/corpora" MPLBACKEND=Agg
df -h "$RUN" | tail -1

echo "== Cloning Quenya-TTS at $COMMIT"
git clone -q --branch "$BRANCH" https://github.com/brunopacheco1/Quenya-TTS.git "$REPO"
cd "$REPO"
if ! git cat-file -e "$COMMIT^{commit}" 2> /dev/null; then
    # not on the branch: GitHub still serves any pushed commit by its full id
    git fetch -q origin "$COMMIT" 2> /dev/null \
        || fail "commit $COMMIT is not on GitHub: push it first."
fi
git -c advice.detachedHead=false checkout -q "$COMMIT"
git submodule update -q --init --recursive
[ "$(git rev-parse HEAD)" = "$COMMIT" ] || fail "checked out $(git rev-parse HEAD) instead of $COMMIT."

echo "== Fetching the accepted recordings"
# Only boto3, cryptography and their dependencies, at exact versions and checked against their hashes, run while
# the storage keys are in the environment. --only-binary: no package runs build code while installing.
python3 -m venv "$RUN/fetch"
"$RUN/fetch/bin/pip" install -q --disable-pip-version-check --require-hashes --only-binary :all: \
    -r requirements-fetch.txt
# It ends with an error, and with it the run, when the series cannot start yet or too few people are left to train on.
"$RUN/fetch/bin/python" -m quenya_tts.volunteers download -o "$RUN/volunteers" "${DOWNLOAD_OPTIONS[@]}" | tee "$OUT/download.log"
# The keys are not needed any more. The rest runs in a session of its own that never gets them (PHASE=train).
unset STORAGE_ENDPOINT STORAGE_REGION STORAGE_ACCESS_KEY_ID STORAGE_SECRET_ACCESS_KEY STORAGE_KEY
if [ "${NO_RELEASE:-0}" = 1 ]; then
    echo "== No release: the model of this run is only a test and can never be published"
    grep -q "^python -m quenya_tts.prepare_corpus" "$OUT/download.log" || fail "nothing to train on (see the message above)."
    # Such a test is for one voice only, the maintainer's own: the consent of the others does not cover it.
    "$RUN/fetch/bin/python" -m quenya_tts.publish --precheck --no-release --voices "$RUN/volunteers" | tee "$OUT/precheck.log"
else
    # Before hours of training: could a model trained on these recordings be released at all?
    "$RUN/fetch/bin/python" -m quenya_tts.publish --precheck --voices "$RUN/volunteers" | tee "$OUT/precheck.log"
fi

# Nothing after this point needs root. The cloud image lets this user become root without a password: take that
# away, so that the software installed in the next phase, which is not pinned, cannot either. (The power-off at
# the time limit and the watchdog were set up as root before and do not depend on it.)
echo "== Giving up root"
# groups that amount to root on such images, if the user is in them (they are read again at the next login)
for group in lxd docker; do sudo gpasswd -d "$(id -un)" "$group" > /dev/null 2>&1 || true; done
# The user's own service manager was started at this login, with the groups of that moment, and would outlive
# this session by some seconds: stop it, so that the next phase cannot ask it to run something in those groups.
# (The next phase checks every process of this user, and refuses if one still has them.)
sudo loginctl disable-linger "$(id -un)" > /dev/null 2>&1 || true
sudo systemctl stop "user@$(id -u).service" > /dev/null 2>&1 || true
sudo sh -c 'grep -lsE "^[[:space:]]*('"$(id -un)"'|%sudo|%admin|ALL)[[:space:]].*NOPASSWD" /etc/sudoers.d/* 2>/dev/null | xargs -r rm -f --'
sudo -k
if sudo -n true 2> /dev/null; then
    fail "this user can still become root without a password (see /etc/sudoers and /etc/sudoers.d on the image):" \
        "the training phase must not run like that."
fi

else # PHASE=train

mountpoint -q "$RUN" || fail "the encrypted disk is not mounted at $RUN: the fetch phase must run first."
for name in STORAGE_ENDPOINT STORAGE_REGION STORAGE_ACCESS_KEY_ID STORAGE_SECRET_ACCESS_KEY STORAGE_KEY; do
    [ -z "${!name:-}" ] || fail "$name was given to the training phase: the storage keys are for the fetch only."
done
export TMPDIR="$RUN/tmp" XDG_CACHE_HOME="$RUN/cache"
export QUENYA_CORPORA_DIR="$RUN/corpora" MPLBACKEND=Agg
cd "$REPO"
[ "$(git rev-parse HEAD)" = "$COMMIT" ] || fail "the code on the machine is at $(git rev-parse HEAD), not at $COMMIT."
if sudo -n true 2> /dev/null; then
    fail "this session can become root: the fetch phase should have taken that away."
fi
if id -nG | tr ' ' '\n' | grep -qxE 'lxd|docker'; then
    fail "this user is in a group that amounts to root (lxd or docker): the fetch phase should have taken that away."
fi
# The same for every process this user already has: one that was started before the groups were taken away (the
# user's service manager, say) keeps them, and the software installed below could ask it to run something.
for group in lxd docker; do
    gid=$(getent group "$group" | cut -d: -f3 || true)
    [ -n "$gid" ] || continue
    for status in /proc/[0-9]*/status; do
        [ -O "${status%/status}" ] || continue
        if grep -qE "^Groups:.*[[:space:]]$gid([[:space:]]|\$)" "$status" 2> /dev/null; then
            fail "a process of this user is still in the group $group, which amounts to root:" \
                "the fetch phase should have ended it."
        fi
    done
done

echo "== Installing"
python3 -m venv "$RUN/tools" && "$RUN/tools/bin/pip" install -q uv
"$RUN/tools/bin/uv" venv -q --seed --python 3.11 "$RUN/py311"
grep -viE '^(pyqt5|pyqtgraph|pynput|PyAutoGUI|gradio)' requirements.txt > "$RUN/requirements.txt"
"$RUN/tools/bin/uv" pip install -q --python "$PY" -r "$RUN/requirements.txt" "transformers>=4.46,<4.50" audioseal
"$PY" -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print(torch.__version__, torch.cuda.get_device_name(0))"

echo "== Building the corpus"
# The downloader prints one quoted prepare_corpus command per recording (with --gate, the mark that training is
# allowed): run each as an argument list, never through a shell, since the paths come from names in the bucket.
"$PY" - "$OUT/download.log" "$PY" <<'EOF'
import shlex, subprocess, sys
commands = [line for line in open(sys.argv[1]) if line.startswith("python -m quenya_tts.prepare_corpus")]
if not commands:
    sys.exit("nothing to train on (see the message above)")
for command in commands:
    subprocess.run([sys.argv[2], *shlex.split(command)[1:], "--device", "cuda"], check=True)
EOF

if [ "${NO_RELEASE:-0}" != 1 ]; then
    echo "== Fetching what the imitation test needs"
    # Before the training: without the outsiders' recordings no model can pass the test. They stay on the encrypted
    # disk and go away with it. Never put them in $OUT, which is copied back.
    "$PY" -m quenya_tts.imitation_toucan "$RUN/controls"
fi

echo "== Training ($STEPS steps, at most $((TRAIN_SECONDS / 60)) min)"
# Toucan saves best.pt every 250 steps, so a run stopped by the time limit still has a model.
timeout --signal=INT "$TRAIN_SECONDS" "$PY" -m quenya_tts.train --gpu_id 0 --corpora Volunteers \
    --steps "$STEPS" --batch_size "$BATCH_SIZE" ${TRAIN_OPTIONS[@]+"${TRAIN_OPTIONS[@]}"} 2>&1 | grep -v Warning | tee "$OUT/train.log" || true
BEST=$(ls Models/ToucanTTS_Quenya*/best.pt | tail -1)

# What the model heard (the recordings by their speaker names, and the volunteers' ids): quenya_tts.volunteers --runs
# reads it later, to tell whether this release learned from someone who has left since. Keep it private, like the
# download itself. It is copied before the release, so that it comes back also when the release is refused.
cp "$(dirname "$BEST")/training.json" "$OUT/training.json"
if [ "${KEEP_CHECKPOINT:-0}" = 1 ]; then
    mkdir -p "$OUT/private" && cp "$BEST" "$(dirname "$BEST")/training.json" "$OUT/private/"
fi
if [ "${NO_RELEASE:-0}" = 1 ]; then
    echo "== Done ($PHASE): no release was made, and this model can never be published"
    exit 0
fi

echo "== Releasing with an artificial voice"
# publish compares voices and does the imitation test, which can take an hour. It writes the totals of that test to
# $OUT/release-test.json, also when the model is refused, and then ends with an error: this script stops there.
# publish keeps the model file in TMPDIR, on the encrypted disk and outside $OUT, until it has passed its checks: what
# is in $OUT is copied back also from a run that failed or reached its time limit. The one exception is the checkpoint
# you ask for with --keep-checkpoint (KEEP_CHECKPOINT, above): it comes back also when the release is refused. It holds
# a volunteer's voice, and is never to be published.
"$PY" -m quenya_tts.publish "$BEST" --voices "$RUN/volunteers" -o "$OUT/release" --controls "$RUN/controls" \
    --device cuda
"$PY" -m quenya_tts.read "Elen síla lúmenn' omentielvo." --model "$OUT/release/quenya_tts.pt" --device cuda \
    -o "$OUT/elen_sila.wav" 2>/dev/null
"$PY" -m quenya_tts.read "Ma quetilyë Quenya? Quetin Quenya." --model "$OUT/release/quenya_tts.pt" --device cuda \
    -o "$OUT/dialogue.wav" 2>/dev/null
"$PY" -m quenya_tts.watermark check "$OUT/elen_sila.wav" "$OUT/dialogue.wav" 2>/dev/null | tee "$OUT/watermark.txt"

fi # PHASE
echo "== Done ($PHASE)"
