from __future__ import annotations

import random
from typing import Final

from .types import AgentAction, Observation, TaskProfile, TaskState, Transition

DOMAINS: Final[tuple[str, ...]] = ("research", "workflow", "validation", "tutorial")
MAX_STEPS: Final[int] = 6


def benchmark_tasks(seed: int, count: int) -> list[TaskProfile]:
    rng = random.Random(seed)
    tasks: list[TaskProfile] = []
    for task_id in range(count):
        tasks.append(
            TaskProfile(
                task_id=task_id,
                difficulty=rng.randint(0, 2),
                research_need=rng.randint(0, 2),
                verification_need=rng.randint(1, 2),
                time_pressure=rng.randint(0, 2),
                domain=DOMAINS[rng.randrange(len(DOMAINS))],
            )
        )
    return tasks


class OrchestrationEnv:
    task: TaskProfile
    max_steps: int
    state: TaskState

    def __init__(self, task: TaskProfile, max_steps: int = MAX_STEPS):
        self.task = task
        self.max_steps = max_steps
        self.state = TaskState(plan_created=True)

    def reset(self) -> Observation:
        self.state = TaskState(plan_created=True)
        return self.observe()

    def observe(self) -> Observation:
        remaining_steps = self.max_steps - self.state.step_count
        return (
            self.task.difficulty,
            self.task.research_need,
            self.task.verification_need,
            self.task.time_pressure,
            min(self.state.evidence, self.task.evidence_target + 1),
            min(self.state.implementation, self.task.implementation_target + 1),
            min(self.state.verification, self.task.verification_target),
            min(self.state.defects, 2),
            remaining_steps,
        )

    def step(self, action: AgentAction) -> Transition:
        if self.state.done:
            raise RuntimeError("Cannot step a completed episode")

        reward = self._apply_action(action)
        self.state.step_count += 1
        self.state.history.append(action.value)

        if not self.state.done and self.state.step_count >= self.max_steps:
            self.state.done = True
            self.state.success = False
            reward -= 7.5

        return Transition(
            action=action,
            reward=reward,
            next_state=self.observe(),
            done=self.state.done,
        )

    def _apply_action(self, action: AgentAction) -> float:
        if action is AgentAction.SEARCH:
            evidence_gain = 2 if self.task.research_need > 0 else 1
            self.state.evidence += evidence_gain
            return 1.6 - 0.9

        if action is AgentAction.QUICK:
            implementation_gain = 2 if self.task.difficulty == 0 else 1
            if self.state.evidence < self.task.research_need:
                self.state.defects += 1
                implementation_gain = max(0, implementation_gain - 1)
            self.state.implementation += implementation_gain
            return 1.8 - (0.9 + 0.35 * self.task.difficulty)

        if action is AgentAction.DEEP:
            self.state.evidence += 1 if self.task.research_need > 0 else 0
            self.state.implementation += 2 + int(self.task.difficulty > 0)
            if self.state.defects > 0:
                self.state.defects -= 1
            return 2.4 - 1.4

        self.state.verification += 1
        if self._is_successful_verification():
            self.state.done = True
            self.state.success = True
            return 12.0 - 0.8 * self.state.step_count

        if self.state.implementation < self.task.implementation_target:
            return -2.6
        if self.state.evidence < self.task.evidence_target:
            return -2.2
        if self.state.defects > 0:
            return -3.0
        return -1.5

    def _is_successful_verification(self) -> bool:
        return (
            self.state.implementation >= self.task.implementation_target
            and self.state.evidence >= self.task.evidence_target
            and self.state.verification >= self.task.verification_target
            and self.state.defects == 0
        )
