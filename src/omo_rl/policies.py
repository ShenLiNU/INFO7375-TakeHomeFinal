from __future__ import annotations

from collections import defaultdict
import math
import random
from typing import ClassVar, Final

from .types import AgentAction, Observation, TaskProfile

ALL_ACTIONS: Final[tuple[AgentAction, ...]] = (
    AgentAction.SEARCH,
    AgentAction.QUICK,
    AgentAction.DEEP,
    AgentAction.VERIFY,
)
ROUTING_ACTIONS: Final[tuple[AgentAction, ...]] = (
    AgentAction.SEARCH,
    AgentAction.QUICK,
    AgentAction.DEEP,
)


class RandomPolicy:
    name: ClassVar[str] = "random"
    rng: random.Random

    def __init__(self, seed: int):
        self.rng = random.Random(seed)

    def select_action(self, state: Observation, task: TaskProfile) -> AgentAction:
        return self.rng.choice(ALL_ACTIONS)


class HeuristicCompletionPolicy:
    name: ClassVar[str] = "heuristic"

    def select_action(self, state: Observation, task: TaskProfile) -> AgentAction:
        evidence, implementation, verification, defects = (
            state[4],
            state[5],
            state[6],
            state[7],
        )
        if defects > 0:
            return AgentAction.DEEP
        if evidence < task.evidence_target:
            return AgentAction.SEARCH
        if implementation < task.implementation_target:
            return AgentAction.QUICK if task.difficulty == 0 else AgentAction.DEEP
        if verification < task.verification_target:
            return AgentAction.VERIFY
        return AgentAction.VERIFY


class QLearningPolicy:
    name: ClassVar[str] = "q_learning"
    alpha: float
    gamma: float
    epsilon: float
    rng: random.Random
    heuristic: HeuristicCompletionPolicy

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 0.9,
        epsilon: float = 0.2,
        seed: int = 0,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        self.heuristic = HeuristicCompletionPolicy()
        self.q_values_a: dict[tuple[Observation, AgentAction], float] = defaultdict(float)
        self.q_values_b: dict[tuple[Observation, AgentAction], float] = defaultdict(float)

    @property
    def q_values(self) -> dict[tuple[Observation, AgentAction], float]:
        combined: dict[tuple[Observation, AgentAction], float] = defaultdict(float)
        for key, value in self.q_values_a.items():
            combined[key] += value
        for key, value in self.q_values_b.items():
            combined[key] += value
        return combined

    def select_action(self, state: Observation, task: TaskProfile) -> AgentAction:
        if self.rng.random() < self.epsilon:
            return self.rng.choice(ALL_ACTIONS)
        return self.best_action(state, task)

    def best_action(self, state: Observation, task: TaskProfile) -> AgentAction:
        values = [self._combined_value(state, action) for action in ALL_ACTIONS]
        if max(values) == min(values):
            return self.heuristic.select_action(state, task)
        return max(ALL_ACTIONS, key=lambda action: self._combined_value(state, action))

    def _combined_value(self, state: Observation, action: AgentAction) -> float:
        return self.q_values_a[(state, action)] + self.q_values_b[(state, action)]

    def _best_action_from_table(
        self,
        state: Observation,
        task: TaskProfile,
        table: dict[tuple[Observation, AgentAction], float],
    ) -> AgentAction:
        values = [table[(state, action)] for action in ALL_ACTIONS]
        if max(values) == min(values):
            return self.heuristic.select_action(state, task)
        return max(ALL_ACTIONS, key=lambda action: table[(state, action)])

    def update(
        self,
        state: Observation,
        action: AgentAction,
        reward: float,
        next_state: Observation,
        done: bool,
        task: TaskProfile,
    ) -> None:
        update_first_table = self.rng.random() < 0.5
        selected = self.q_values_a if update_first_table else self.q_values_b
        other = self.q_values_b if update_first_table else self.q_values_a
        current = selected[(state, action)]
        future = 0.0
        if not done:
            next_action = self._best_action_from_table(next_state, task, selected)
            future = other[(next_state, next_action)]
        target = reward + self.gamma * future
        selected[(state, action)] = current + self.alpha * (target - current)


class UCBBanditPolicy:
    name: ClassVar[str] = "ucb_router"
    exploration_weight: float

    def __init__(self, exploration_weight: float = 1.2):
        self.exploration_weight = exploration_weight
        self.counts: dict[tuple[tuple[int, int, int, int], AgentAction], int] = (
            defaultdict(int)
        )
        self.values: dict[tuple[tuple[int, int, int, int], AgentAction], float] = (
            defaultdict(float)
        )

    def select_initial_action(self, task: TaskProfile) -> AgentAction:
        context = task.context_key()
        total = sum(self.counts[(context, action)] for action in ROUTING_ACTIONS)
        if total < len(ROUTING_ACTIONS):
            for action in ROUTING_ACTIONS:
                if self.counts[(context, action)] == 0:
                    return action

        def score(action: AgentAction) -> float:
            count = self.counts[(context, action)]
            mean_value = self.values[(context, action)]
            bonus = self.exploration_weight * math.sqrt(math.log(total) / count)
            return mean_value + bonus

        return max(ROUTING_ACTIONS, key=score)

    def update(self, task: TaskProfile, action: AgentAction, reward: float) -> None:
        context = task.context_key()
        key = (context, action)
        self.counts[key] += 1
        count = self.counts[key]
        current = self.values[key]
        self.values[key] = current + (reward - current) / count
