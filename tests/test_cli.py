import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import cast

from src.omo_rl.types import ExperimentResult


ROOT = Path(__file__).resolve().parents[1]


def cli_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    src_path = str(ROOT / "src")
    env["PYTHONPATH"] = src_path if not existing else os.pathsep.join([src_path, existing])
    return env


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
                env=cli_env(),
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
            env=cli_env(),
        )

        self.assertIn("success=", completed.stdout)
        self.assertIn("trace=", completed.stdout)

    def test_train_command_writes_aggregate_seed_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir)
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "omo_rl.cli",
                    "train",
                    "--episodes",
                    "40",
                    "--eval-tasks",
                    "16",
                    "--seed",
                    "5",
                    "--aggregate-seeds",
                    "5",
                    "11",
                    "17",
                    "--output-dir",
                    str(output_dir),
                ],
                check=True,
                text=True,
                capture_output=True,
                env=cli_env(),
            )
            self.assertEqual(completed.returncode, 0)

            summary_path = output_dir / "summary.json"
            summary = cast(
                ExperimentResult, json.loads(summary_path.read_text(encoding="utf-8"))
            )

            self.assertEqual(summary["aggregate"]["seeds"], [5, 11, 17])
            self.assertIn("statistics", summary["aggregate"])
            self.assertIn("q_learning", summary["aggregate"]["statistics"])
