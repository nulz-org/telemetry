"""Tests for scripts/check_file_limits.py."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_file_limits.py"


def _write_pyproject(root: Path, *, max_lines: int = 10, test_max_lines: int = 20) -> None:
    (root / "pyproject.toml").write_text(
        "[tool.file_limits]\n"
        f"max_lines = {max_lines}\n"
        f"test_max_lines = {test_max_lines}\n"
        'exclude = [".venv", "generated/auto.py"]\n',
        encoding="utf-8",
    )


def _write_lines(path: Path, count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"x = {i}\n" for i in range(count)), encoding="utf-8")


class FileLimitsScriptTest(unittest.TestCase):
    def test_enforces_prod_test_limits_and_excludes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_pyproject(root, max_lines=10, test_max_lines=20)
            _write_lines(root / "pkg" / "ok.py", 10)
            _write_lines(root / "pkg" / "too_big.py", 11)
            _write_lines(root / "tests" / "test_ok.py", 20)
            _write_lines(root / "tests" / "test_big.py", 21)
            _write_lines(root / "generated" / "auto.py", 50)
            _write_lines(root / ".venv" / "lib.py", 50)

            proc = subprocess.run(  # noqa: S603
                [sys.executable, str(SCRIPT), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("pkg/too_big.py: 11 lines exceeds prod limit of 10", proc.stderr)
            self.assertIn("tests/test_big.py: 21 lines exceeds test limit of 20", proc.stderr)
            self.assertNotIn("ok.py", proc.stderr)
            self.assertNotIn("auto.py", proc.stderr)
            self.assertNotIn(".venv", proc.stderr)

    def test_explicit_paths_pass_and_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_pyproject(root, max_lines=5, test_max_lines=10)
            _write_lines(root / "ok.py", 5)
            _write_lines(root / "bad.py", 6)

            ok_proc = subprocess.run(  # noqa: S603
                [sys.executable, str(SCRIPT), "--root", str(root), "ok.py"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok_proc.returncode, 0)

            bad_proc = subprocess.run(  # noqa: S603
                [sys.executable, str(SCRIPT), "--root", str(root), "bad.py"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad_proc.returncode, 1)
            self.assertIn("bad.py: 6 lines exceeds prod limit of 5", bad_proc.stderr)


if __name__ == "__main__":
    unittest.main()
