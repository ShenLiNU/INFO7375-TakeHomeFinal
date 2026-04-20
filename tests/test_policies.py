import unittest

from src.omo_rl.policies import HeuristicCompletionPolicy, QLearningPolicy
from src.omo_rl.types import AgentAction, TaskProfile


class PolicyTests(unittest.TestCase):
    def test_q_learning_uses_double_q_update_when_first_table_selected(self) -> None:
        task = TaskProfile(
            task_id=1,
            difficulty=1,
            research_need=1,
            verification_need=1,
            time_pressure=0,
            domain="workflow",
        )
        state = (1, 1, 1, 0, 0, 0, 0, 0, 6)
        next_state = (1, 1, 1, 0, 2, 1, 0, 0, 5)
        policy = QLearningPolicy(alpha=1.0, gamma=1.0, epsilon=0.0, seed=1)

        policy.q_values_a[(next_state, AgentAction.SEARCH)] = 5.0
        policy.q_values_a[(next_state, AgentAction.DEEP)] = 2.0
        policy.q_values_b[(next_state, AgentAction.SEARCH)] = 7.0
        policy.q_values_b[(next_state, AgentAction.DEEP)] = 1.0

        policy.update(
            state,
            AgentAction.SEARCH,
            reward=1.0,
            next_state=next_state,
            done=False,
            task=task,
        )

        self.assertEqual(policy.q_values_a[(state, AgentAction.SEARCH)], 8.0)
        self.assertEqual(policy.q_values_b[(state, AgentAction.SEARCH)], 0.0)

    def test_q_learning_uses_double_q_update_when_second_table_selected(self) -> None:
        task = TaskProfile(
            task_id=2,
            difficulty=1,
            research_need=1,
            verification_need=1,
            time_pressure=0,
            domain="workflow",
        )
        state = (1, 1, 1, 0, 0, 0, 0, 0, 6)
        next_state = (1, 1, 1, 0, 2, 1, 0, 0, 5)
        policy = QLearningPolicy(alpha=1.0, gamma=1.0, epsilon=0.0, seed=2)

        policy.q_values_b[(next_state, AgentAction.DEEP)] = 4.0
        policy.q_values_b[(next_state, AgentAction.SEARCH)] = 1.0
        policy.q_values_a[(next_state, AgentAction.DEEP)] = 6.0
        policy.q_values_a[(next_state, AgentAction.SEARCH)] = 2.0

        policy.update(
            state,
            AgentAction.DEEP,
            reward=2.0,
            next_state=next_state,
            done=False,
            task=task,
        )

        self.assertEqual(policy.q_values_b[(state, AgentAction.DEEP)], 8.0)
        self.assertEqual(policy.q_values_a[(state, AgentAction.DEEP)], 0.0)

    def test_q_learning_still_falls_back_to_heuristic_when_tables_are_uninformed(self) -> None:
        task = TaskProfile(
            task_id=3,
            difficulty=0,
            research_need=1,
            verification_need=1,
            time_pressure=0,
            domain="tutorial",
        )
        state = (0, 1, 1, 0, 0, 0, 0, 0, 6)
        policy = QLearningPolicy(epsilon=0.0, seed=3)

        self.assertEqual(
            policy.select_action(state, task),
            HeuristicCompletionPolicy().select_action(state, task),
        )
