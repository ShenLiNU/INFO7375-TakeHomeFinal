from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar, Protocol, TypedDict


class AgentAction(str, Enum):
    SEARCH = "search"
    QUICK = "quick"
    DEEP = "deep"
    VERIFY = "verify"


@dataclass(frozen=True)
class TaskProfile:
    task_id: int
    difficulty: int
    research_need: int
    verification_need: int
    time_pressure: int
    domain: str

    @property
    def evidence_target(self) -> int:
        return self.research_need + 1

    @property
    def implementation_target(self) -> int:
        return self.difficulty + 2

    @property
    def verification_target(self) -> int:
        return self.verification_need

    def context_key(self) -> tuple[int, int, int, int]:
        return (
            self.difficulty,
            self.research_need,
            self.verification_need,
            self.time_pressure,
        )


@dataclass
class TaskState:
    evidence: int = 0
    implementation: int = 0
    verification: int = 0
    defects: int = 0
    step_count: int = 0
    done: bool = False
    success: bool = False
    plan_created: bool = False
    history: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Transition:
    action: AgentAction
    reward: float
    next_state: tuple[int, ...]
    done: bool


@dataclass(frozen=True)
class EpisodeResult:
    policy_name: str
    task_id: int
    total_reward: float
    success: bool
    steps: int
    action_trace: tuple[str, ...]


@dataclass(frozen=True)
class EvaluationSummary:
    policy_name: str
    mean_reward: float
    success_rate: float
    average_steps: float
    rewards: tuple[float, ...]


Observation = tuple[int, ...]


class Policy(Protocol):
    name: ClassVar[str]

    def select_action(self, state: Observation, task: TaskProfile) -> AgentAction: ...


class EvaluationPayload(TypedDict):
    policy_name: str
    mean_reward: float
    success_rate: float
    average_steps: float
    rewards: tuple[float, ...]


class ExperimentConfig(TypedDict):
    train_episodes: int
    eval_tasks: int
    seed: int
    aggregate_seeds: list[int]
    approaches: list[str]


class TrainingCurves(TypedDict):
    q_learning: list[float]
    ucb_router: list[float]


class ExperimentResult(TypedDict):
    config: ExperimentConfig
    training_curves: TrainingCurves
    evaluation: dict[str, EvaluationPayload]
    aggregate: "AggregatePayload"


class ConfidenceInterval(TypedDict):
    low: float
    high: float


class AggregatePolicyStats(TypedDict):
    mean_reward_std: float
    mean_reward_ci: ConfidenceInterval
    success_rate_std: float
    success_rate_ci: ConfidenceInterval
    average_steps_std: float
    average_steps_ci: ConfidenceInterval


class SeedEvaluation(TypedDict):
    seed: int
    benchmark_seed: int
    evaluation: dict[str, EvaluationPayload]


class AggregatePayload(TypedDict):
    seeds: list[int]
    per_seed: list[SeedEvaluation]
    statistics: dict[str, AggregatePolicyStats]
