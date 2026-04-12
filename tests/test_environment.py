import unittest

from src.omo_rl.environment import OrchestrationEnv
from src.omo_rl.types import AgentAction, TaskProfile


class EnvironmentTests(unittest.TestCase):
    def test_hard_task_needs_research_deep_work_and_verification(self) -> None:
        task = TaskProfile(
            task_id=1,
            difficulty=2,
            research_need=2,
            verification_need=2,
            time_pressure=0,
            domain="research",
        )
        env = OrchestrationEnv(task)
        initial_state = env.reset()
        self.assertEqual(len(initial_state), 9)
        transition = env.step(AgentAction.SEARCH)

        for action in [
            AgentAction.DEEP,
            AgentAction.DEEP,
            AgentAction.VERIFY,
            AgentAction.VERIFY,
        ]:
            transition = env.step(action)

        self.assertTrue(transition.done)
        self.assertTrue(env.state.success)
        self.assertEqual(env.state.defects, 0)

    def test_premature_verify_penalizes_episode_without_completion(self) -> None:
        task = TaskProfile(
            task_id=2,
            difficulty=1,
            research_need=1,
            verification_need=1,
            time_pressure=2,
            domain="workflow",
        )
        env = OrchestrationEnv(task)
        initial_state = env.reset()
        self.assertEqual(len(initial_state), 9)
        transition = env.step(AgentAction.VERIFY)

        self.assertLess(transition.reward, 0)
        self.assertFalse(transition.done)
        self.assertFalse(env.state.success)
