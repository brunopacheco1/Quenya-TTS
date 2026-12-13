"""The toucan submodule points at the commit whose code was read for this project (toucan.reviewed)."""

import os
import shutil
import subprocess
import unittest

REPO = os.path.join(os.path.dirname(__file__), "..")


def reviewed_commit():
    """The commit named in toucan.reviewed: the first word of its first line that is no comment."""
    with open(os.path.join(REPO, "toucan.reviewed"), encoding="utf8") as f:
        return next(line.split()[0] for line in f if line.strip() and not line.startswith("#"))


def submodule_commit():
    """The commit the repository records for toucan/. It needs git, not the submodule's files."""
    entry = subprocess.run(["git", "ls-tree", "HEAD", "toucan"], cwd=REPO, capture_output=True, text=True, check=True)
    mode, kind, commit, _ = entry.stdout.split()
    assert (mode, kind) == ("160000", "commit"), "toucan is no submodule any more"
    return commit


class ToucanPinTest(unittest.TestCase):

    def test_the_note_names_a_full_commit(self):
        self.assertRegex(reviewed_commit(), r"^[0-9a-f]{40}$")

    @unittest.skipUnless(shutil.which("git") and os.path.exists(os.path.join(REPO, ".git")), "not a git checkout")
    def test_the_submodule_points_at_the_commit_that_was_read(self):
        self.assertEqual(submodule_commit(), reviewed_commit(),
                         "The toucan submodule points at another commit than the one in toucan.reviewed. Read what "
                         "changed in the files quenya_tts reaches, then put the new commit there.")


if __name__ == "__main__":
    unittest.main()
