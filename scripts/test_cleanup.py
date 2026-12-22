"""Tests for scripts/cleanup.sh on a throwaway git repository."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("cleanup.sh")


def git(root, *args):
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
    )


def write(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


class CleanupTest(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.base = Path(self._dir.name).resolve()
        self.root = self.base / "repo"
        self.root.mkdir()
        git(self.root, "init", "-q")
        write(self.root / ".gitignore", "CLAUDE.md\n/synthetic/\npy-itzma/.venv/\npy-itzma/dist/\n")
        write(self.root / "README.md")
        write(self.root / "crates/a/__pycache__/kept.pyc")
        write(self.root / "py-itzma/.venv/bin/python")
        write(self.root / "py-itzma/dist/itzma.whl")
        write(self.root / "synthetic/small/docs.tsv")
        git(self.root, "add", ".gitignore", "README.md", "crates/a/__pycache__/kept.pyc")
        git(self.root, "commit", "-q", "-m", "start")
        write(self.root / "scripts/__pycache__/gone.pyc")
        write(self.root / "run.profraw")
        write(self.root / "notes.log", "owner notes")
        write(self.root / "draft.md", "untracked work")
        write(self.root / "CLAUDE.md", "local guidance")
        write(self.root / ".remember/logs/save-1.log", "session note")

    def run_script(self, step, **extra):
        env = {
            **os.environ,
            "CLEANUP_ROOT": str(self.root),
            "TMPDIR": str(self.base / "tmp"),
            **extra,
        }
        return subprocess.run(
            ["bash", str(SCRIPT), step], env=env, capture_output=True, text=True
        )

    def test_repo_removes_generated_files_and_keeps_tracked_ones(self):
        result = self.run_script("repo")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for gone in ("py-itzma/.venv", "py-itzma/dist", "synthetic", "scripts/__pycache__", "run.profraw"):
            self.assertFalse((self.root / gone).exists(), gone)
        self.assertTrue((self.root / "README.md").exists())
        self.assertTrue((self.root / "crates/a/__pycache__/kept.pyc").exists())

    def test_untracked_work_and_local_guidance_stay(self):
        result = self.run_script("repo")
        self.assertTrue((self.root / "draft.md").exists())
        self.assertTrue((self.root / "CLAUDE.md").exists())
        self.assertTrue((self.root / "notes.log").exists())
        self.assertIn("left, untracked and not ignored: notes.log", result.stdout)

    def test_the_owners_notes_are_never_removed(self):
        self.run_script("repo")
        self.assertTrue((self.root / ".remember/logs/save-1.log").exists())

    def test_dry_run_removes_nothing(self):
        result = self.run_script("repo", DRY="1")
        self.assertIn("would remove", result.stdout)
        self.assertTrue((self.root / "py-itzma/.venv/bin/python").exists())
        self.assertTrue((self.root / "synthetic/small/docs.tsv").exists())
        self.assertTrue((self.root / "run.profraw").exists())

    def test_shared_caches_need_confirmation(self):
        result = self.run_script("caches")
        self.assertIn("skipped", result.stdout)

    def test_unknown_step_is_a_usage_error(self):
        self.assertEqual(self.run_script("nothing").returncode, 2)


if __name__ == "__main__":
    unittest.main()
