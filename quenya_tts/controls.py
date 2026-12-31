"""
Fills quenya_tts/controls.json, the list of the outsiders (the controls) of the imitation test (quenya_tts.imitation),
from archives of SLR83 that are already on this computer. It downloads nothing, and extracts nothing to the disk.

A fixed rule chooses, so that nobody does:

    speakers   only those recorded in London, as many women as men: the first ones by the SHA-256 of their id, among
               those with enough speech for the test
    clips      exactly those the test will use (quenya_tts.imitation.split_clips), each with its SHA-256

The archives in the folder decide who can be chosen, so choose them before you listen to anyone. The list names them.

Do this only when the project's DPIA justifies the use of these recordings. A list that is filled already is not
changed: a model that was refused must not be tested again with other people.

Example, from the repository root:
    python -m quenya_tts.controls --archives /encrypted/disk/slr83
"""

import argparse
import contextlib
import hashlib
import json
import os
import re
import sys
import zipfile

from quenya_tts.imitation import (CONTROLS_ARCHIVE, CONTROLS_FILE, LIMITS, LONDON_SPEAKER, CannotTell,
                                  controls_problem, read_controls, split_clips)
from quenya_tts.publish import wav_seconds

CLIP = re.compile(rf"({LONDON_SPEAKER.pattern})_[0-9]{{11}}\.wav")


def find_clips(archives):
    """{speaker: {file name: (name of the archive, entry in it)}} of the London speakers. archives: {name: ZipFile}."""
    people = {}
    for archive, files in archives.items():
        for entry in files.infolist():
            clip = CLIP.fullmatch(entry.filename.rpartition("/")[2])
            if clip:
                own = people.setdefault(clip[1], {})
                if clip[0] in own:
                    raise CannotTell(f"{clip[0]} is in the archives twice")
                own[clip[0]] = (archive, entry)
    return people


def choose_clips(speaker, clips, archives):
    """The clips of one speaker as controls.json lists them. Raises CannotTell if there is too little speech."""
    lengths = {}
    for file, (archive, entry) in clips.items():
        with archives[archive].open(entry) as f:
            lengths[f"{speaker}/{file}"] = wav_seconds(f)  # the names the clips have in the test
    samples, voiceprint = split_clips(lengths)
    chosen = []
    for name in sorted([*sum(samples, []), *voiceprint]):
        file = name.rpartition("/")[2]
        archive, entry = clips[file]
        chosen.append({"archive": archive, "file": file,
                       "sha256": hashlib.sha256(archives[archive].read(entry)).hexdigest()})
    return chosen


def fill(manifest, folder, count, left_out=()):
    """
    The empty list manifest (quenya_tts.imitation.read_controls), filled with count speakers from the archives in
    folder. left_out: ids of speakers who objected. Raises CannotTell if that cannot be done.
    """
    if manifest["speakers"]:
        raise CannotTell("the list is filled already")
    if count % 2 or count < LIMITS["minimum_controls"]:
        raise CannotTell(f"the number of speakers must be an even number, at least {LIMITS['minimum_controls']}")
    names = sorted(name for name in os.listdir(folder) if CONTROLS_ARCHIVE.fullmatch(name))
    if not names:
        raise CannotTell("there is no archive of London speakers in this folder")
    with contextlib.ExitStack() as opened:
        archives = {name: opened.enter_context(zipfile.ZipFile(os.path.join(folder, name))) for name in names}
        people = find_clips(archives)
        for speaker in left_out:
            if not people.pop(speaker, None):
                raise CannotTell(f"{speaker} is no speaker of this corpus in these archives")
        speakers = []
        for sex, group in (("f", "women"), ("m", "men")):
            found = []
            for speaker in sorted(people, key=lambda speaker: hashlib.sha256(speaker.encode()).hexdigest()):
                if LONDON_SPEAKER.fullmatch(speaker)[1] == sex and len(found) < count // 2:
                    with contextlib.suppress(CannotTell):  # too little speech: the next one
                        found.append({"speaker": speaker, "clips": choose_clips(speaker, people[speaker], archives)})
            if len(found) < count // 2:
                raise CannotTell(f"only {len(found)} {group} in these archives have enough speech, "
                                 f"{count // 2} needed")
            speakers += found
    chosen = (f"by quenya_tts.controls: {count // 2} women and {count // 2} men, the first ones by the SHA-256 of "
              f"their id among those with enough speech, {len(left_out)} left out after an objection. "
              f"Archives: {', '.join(names)}")
    manifest = {**manifest, "chosen": chosen, "speakers": speakers}
    problem = controls_problem(manifest)
    if problem:
        raise CannotTell(problem)
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Fill the list of the imitation test's outsiders from SLR83 archives.")
    parser.add_argument("--archives", required=True, help="folder with the ZIP files, already downloaded")
    parser.add_argument("--speakers", type=int, default=LIMITS["minimum_controls"],
                        help="how many people, half of them women (default: %(default)s, which is also the least)")
    parser.add_argument("--leave-out", nargs="*", default=[], metavar="ID",
                        help="only for speakers who objected to this use")
    args = parser.parse_args()
    try:
        manifest = fill(read_controls(CONTROLS_FILE), args.archives, args.speakers, args.leave_out)
    except CannotTell as err:
        sys.exit(f"Nothing was written: {err}.")
    with open(CONTROLS_FILE + ".new", "w", encoding="utf8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(CONTROLS_FILE + ".new", CONTROLS_FILE)
    clips = sum(len(entry["clips"]) for entry in manifest["speakers"])
    print(f"Wrote {len(manifest['speakers'])} speakers with {clips} clips to {CONTROLS_FILE}.\n"
          "Now delete the archives. Only the list goes into the repository, never any audio.")


if __name__ == "__main__":
    main()
