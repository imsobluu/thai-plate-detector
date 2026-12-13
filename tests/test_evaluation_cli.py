"""Tests for the unified `python -m evaluation` CLI and subcommand dispatch."""

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evaluation import ROOT
from evaluation.__main__ import COMMANDS

COCO_SUBCOMMANDS = frozenset(
    {"accuracy", "compare", "external", "sensitivity", "transfer", "vrp-eval"}
)


class EvaluationCliTests(unittest.TestCase):
    def _run(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "evaluation", *args],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

    def test_top_level_help_and_errors(self):
        res = self._run("--help")
        self.assertEqual(res.returncode, 0)
        for cmd in COMMANDS:
            self.assertIn(cmd, res.stdout)

        missing = self._run()
        self.assertEqual(missing.returncode, 2)
        self.assertIn("usage: python -m evaluation", missing.stderr)

        unknown = self._run("nonexistent-command")
        self.assertEqual(unknown.returncode, 2)
        self.assertIn("unknown command", unknown.stderr)

    def test_subcommand_help(self):
        has_coco = importlib.util.find_spec("pycocotools") is not None
        for cmd in COMMANDS:
            if cmd in COCO_SUBCOMMANDS and not has_coco:
                continue
            with self.subTest(command=cmd):
                res = self._run(cmd, "--help")
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                self.assertIn(f"python -m evaluation {cmd}", res.stdout)

    def test_plot_subcommands_reproduce_committed_svgs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            pr_out = tmp_path / "vrp-pr.svg"
            ov_out = tmp_path / "overview.svg"
            res = self._run(
                "plot-vrp",
                "--pr-output",
                str(pr_out),
                "--overview-output",
                str(ov_out),
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertEqual(pr_out.read_text(), (ROOT / "docs/vrp-pr.svg").read_text())
            self.assertEqual(ov_out.read_text(), (ROOT / "docs/overview.svg").read_text())

            ref_out = tmp_path / "reference.svg"
            res = self._run("plot-reference", "--output", str(ref_out))
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertEqual(
                ref_out.read_text(), (ROOT / "docs/reference.svg").read_text()
            )

            cmp_out = tmp_path / "comparison.svg"
            rec_out = tmp_path / "recall.svg"
            res = self._run(
                "plot-comparison",
                "--comparison-output",
                str(cmp_out),
                "--recall-output",
                str(rec_out),
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertEqual(
                cmp_out.read_text(), (ROOT / "docs/comparison.svg").read_text()
            )
            self.assertEqual(
                rec_out.read_text(), (ROOT / "docs/recall.svg").read_text()
            )

    def test_shell_runners_syntax_and_python_m(self):
        for name, subcommand in (
            ("run_comparison.sh", "compare"),
            ("run_reference.sh", "compare-reference"),
            ("run_transfer.sh", "transfer"),
        ):
            runner = ROOT / "evaluation" / name
            self.assertTrue(runner.is_file(), msg=f"Missing {runner}")
            text = runner.read_text()
            self.assertIn(f"-B -m evaluation {subcommand}", text)
            check = subprocess.run(
                ["sh", "-n", str(runner)], check=False, capture_output=True, text=True
            )
            self.assertEqual(check.returncode, 0, msg=check.stderr)
