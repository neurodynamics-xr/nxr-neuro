"""Checks of tools/tests.py build: it reports `built` only when a dry run of the selection is clean (python3 tools/test_tests_tool.py; synthetic, no build)."""
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests as T  # noqa: E402


def done(out="", code=0):
    return subprocess.CompletedProcess([], code, out, "")


class BuildReportsOnlyWhatIsBuilt(unittest.TestCase):
    def run_build(self, behind, passes):
        """behind: the build is behind CMake at the start. passes: dry-run outputs after each pass (steps listed = still out of date)"""
        plans = []
        dry = iter(passes)

        def fake_sh(cmd, **kw):
            if cmd[0] == "ninja" and cmd[-1] == "build.ninja":
                return done("[1/2] Re-running CMake...\n" if behind else "")
            if cmd[0] == "cmake" and "rebuild_cache" in cmd:
                return done()
            if cmd[0] == "cmake":
                plans.append(cmd[cmd.index("--target") + 1:])
                return done()
            if cmd[0] == "ninja":
                return done(next(dry))
            raise AssertionError(cmd)

        with mock.patch.object(T, "sh", fake_sh), mock.patch.object(T, "targets_of", lambda r: ["new_test"]):
            return T.build("new_test", False), plans

    def test_clean_after_one_pass(self):
        left, plans = self.run_build(True, [""])
        self.assertEqual(left, [])
        self.assertEqual(len(plans), 1)

    def test_stale_after_first_pass_builds_again(self):
        left, plans = self.run_build(False, ["[1/3] Building CXX x.o\n", ""])
        self.assertEqual(left, [])
        self.assertEqual(len(plans), 2)

    def test_never_clean_is_reported_not_built(self):
        left, _ = self.run_build(False, ["[1/3] Linking x\n"] * 3)
        self.assertEqual(left, ["new_test"])


if __name__ == "__main__":
    unittest.main()
