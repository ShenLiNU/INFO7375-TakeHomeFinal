import unittest
from typing import cast

from src.omo_rl.training import run_experiment
from src.omo_rl.types import EvaluationPayload


class TrainingTests(unittest.TestCase):
    def test_learning_policies_outperform_random_baseline(self) -> None:
        results = run_experiment(train_episodes=160, eval_tasks=40, seed=11)
        evaluation = cast(dict[str, EvaluationPayload], results["evaluation"])

        self.assertGreater(
            float(evaluation["q_learning"]["success_rate"]),
            float(evaluation["random"]["success_rate"]),
        )
        self.assertGreater(
            float(evaluation["ucb_router"]["mean_reward"]),
            float(evaluation["random"]["mean_reward"]),
        )

    def test_run_experiment_supports_deterministic_multi_seed_aggregation(self) -> None:
        first = run_experiment(
            train_episodes=60,
            eval_tasks=24,
            seed=11,
            aggregate_seeds=(11, 17, 23),
        )
        second = run_experiment(
            train_episodes=60,
            eval_tasks=24,
            seed=11,
            aggregate_seeds=(11, 17, 23),
        )

        self.assertEqual(first["aggregate"]["seeds"], [11, 17, 23])
        self.assertEqual(first["aggregate"], second["aggregate"])
        self.assertEqual(first["evaluation"], second["evaluation"])
        self.assertEqual(
            first["config"]["approaches"],
            ["Double Q-learning", "UCB contextual routing"],
        )
        self.assertEqual(len(first["aggregate"]["per_seed"]), 3)
        self.assertIn("q_learning", first["aggregate"]["statistics"])
        self.assertIn("mean_reward_std", first["aggregate"]["statistics"]["q_learning"])
        self.assertIn("mean_reward_ci", first["aggregate"]["statistics"]["q_learning"])
        self.assertIn(
            "success_rate_ci",
            first["aggregate"]["statistics"]["q_learning"],
        )
