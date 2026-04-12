import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import cast

from src.omo_rl.types import ExperimentResult


class CliTests(unittest.TestCase):
    def test_train_command_writes_summary_and_svg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir)
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "omo_rl.cli",
                    "train",
                    "--episodes",
                    "30",
                    "--eval-tasks",
                    "12",
                    "--seed",
                    "5",
                    "--output-dir",
                    str(output_dir),
                ],
                check=True,
                text=True,
                capture_output=True,
            )
            self.assertEqual(completed.returncode, 0)

            summary_path = output_dir / "summary.json"
            svg_path = output_dir / "learning_curves.svg"
            self.assertTrue(summary_path.exists())
            self.assertTrue(svg_path.exists())

            summary = cast(
                ExperimentResult, json.loads(summary_path.read_text(encoding="utf-8"))
            )
            self.assertEqual(summary["config"]["train_episodes"], 30)
            self.assertIn("q_learning", summary["evaluation"])

    def test_demo_command_prints_trace(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "omo_rl.cli",
                "demo",
                "--episodes",
                "30",
                "--seed",
                "5",
            ],
            check=True,
            text=True,
            capture_output=True,
        )

        self.assertIn("success=", completed.stdout)
        self.assertIn("trace=", completed.stdout)
