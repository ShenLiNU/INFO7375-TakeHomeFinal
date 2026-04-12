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
