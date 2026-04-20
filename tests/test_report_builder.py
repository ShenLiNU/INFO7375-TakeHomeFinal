import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "build_final_report.py"


def load_report_builder_module():
    spec = importlib.util.spec_from_file_location("report_builder_module", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load report builder from {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReportBuilderTests(unittest.TestCase):
    def test_builder_rejects_report_source_placeholders(self) -> None:
        module = load_report_builder_module()

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            markdown_path = tmp_path / "final_report.md"
            summary_path = tmp_path / "summary.json"
            output_path = tmp_path / "final_report.pdf"

            markdown_path.write_text(
                "# Final Technical Report\n\n{{architecture_diagram}}\n",
                encoding="utf-8",
            )
            summary_path.write_text(
                json.dumps(
                    {
                        "training_curves": {
                            "q_learning": [1.0, 2.0],
                            "ucb_router": [0.5, 1.5],
                        }
                    }
                ),
                encoding="utf-8",
            )

            setattr(module, "MARKDOWN_PATH", markdown_path)
            setattr(module, "SUMMARY_PATH", summary_path)
            setattr(module, "OUTPUT_PATH", output_path)

            with self.assertRaisesRegex(ValueError, "placeholder"):
                module.main()

    def test_builder_generates_pdf_from_clean_report_source(self) -> None:
        module = load_report_builder_module()

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            markdown_path = tmp_path / "final_report.md"
            summary_path = tmp_path / "summary.json"
            output_path = tmp_path / "final_report.pdf"

            markdown_path.write_text(
                "# Final Technical Report\n\n"
                "## Overview\n\n"
                "This report is generated from clean markdown source.\n\n"
                "## Results\n\n"
                "The experiment summary is available in `outputs/summary.json`.\n",
                encoding="utf-8",
            )
            summary_path.write_text(
                json.dumps(
                    {
                        "training_curves": {
                            "q_learning": [1.0, 2.0, 3.0],
                            "ucb_router": [0.5, 1.5, 2.5],
                        }
                    }
                ),
                encoding="utf-8",
            )

            setattr(module, "MARKDOWN_PATH", markdown_path)
            setattr(module, "SUMMARY_PATH", summary_path)
            setattr(module, "OUTPUT_PATH", output_path)

            exit_code = module.main()

            self.assertEqual(exit_code, 0)
            self.assertTrue(output_path.exists())
            self.assertGreater(output_path.stat().st_size, 0)

    def test_builder_generates_pdf_from_submission_shaped_report_source(self) -> None:
        module = load_report_builder_module()

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            markdown_path = tmp_path / "final_report.md"
            summary_path = tmp_path / "summary.json"
            output_path = tmp_path / "final_report.pdf"

            markdown_path.write_text(
                "# Final Technical Report\n\n"
                "## 1. System Architecture\n\n"
                "The live implementation is split into focused modules.\n\n"
                "The standalone architecture artifact is stored with the report package.\n\n"
                "## 4. Experimental Methodology\n\n"
                "The experiment is fully local and reproducible.\n\n"
                "The evaluation protocol is fixed across the aggregate seed bundle.\n\n"
                "The learning curve visualization is written to `outputs/learning_curves.svg`.\n\n"
                "## 5. Results and Statistical Validation\n\n"
                "The benchmark table below is generated directly from `outputs/summary.json`.\n\n"
                "Key observations from the aggregated run are listed below.\n",
                encoding="utf-8",
            )
            summary_path.write_text(
                json.dumps(
                    {
                        "config": {
                            "seed": 7,
                            "aggregate_seeds": [7, 19, 31],
                        },
                        "training_curves": {
                            "q_learning": [1.0] * 25,
                            "ucb_router": [2.0] * 25,
                        },
                        "evaluation": {
                            "random": {
                                "policy_name": "random",
                                "mean_reward": -1.0,
                                "success_rate": 0.2,
                                "average_steps": 5.8,
                                "rewards": [-1.0, -2.0],
                            },
                            "q_learning": {
                                "policy_name": "q_learning",
                                "mean_reward": 3.0,
                                "success_rate": 0.5,
                                "average_steps": 5.0,
                                "rewards": [3.0, 2.0],
                            },
                            "ucb_router": {
                                "policy_name": "ucb_router",
                                "mean_reward": 4.0,
                                "success_rate": 0.9,
                                "average_steps": 4.1,
                                "rewards": [4.0, 4.5],
                            },
                        },
                        "aggregate": {
                            "seeds": [7, 19, 31],
                            "statistics": {
                                "random": {
                                    "mean_reward_ci": {"low": -1.5, "high": -0.5},
                                    "success_rate_ci": {"low": 0.1, "high": 0.3},
                                    "average_steps_ci": {"low": 5.6, "high": 6.0},
                                },
                                "q_learning": {
                                    "mean_reward_ci": {"low": 2.5, "high": 3.5},
                                    "success_rate_ci": {"low": 0.4, "high": 0.6},
                                    "average_steps_ci": {"low": 4.8, "high": 5.2},
                                },
                                "ucb_router": {
                                    "mean_reward_ci": {"low": 3.8, "high": 4.2},
                                    "success_rate_ci": {"low": 0.85, "high": 0.95},
                                    "average_steps_ci": {"low": 4.0, "high": 4.2},
                                },
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            setattr(module, "MARKDOWN_PATH", markdown_path)
            setattr(module, "SUMMARY_PATH", summary_path)
            setattr(module, "OUTPUT_PATH", output_path)

            exit_code = module.main()

            self.assertEqual(exit_code, 0)
            self.assertTrue(output_path.exists())
            self.assertGreater(output_path.stat().st_size, 0)
