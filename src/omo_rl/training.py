from __future__ import annotations

from dataclasses import asdict
import math
from statistics import mean
from typing import ClassVar

from .environment import OrchestrationEnv, benchmark_tasks
from .policies import (
    HeuristicCompletionPolicy,
    QLearningPolicy,
    RandomPolicy,
    UCBBanditPolicy,
)
from .types import (
    AgentAction,
    EpisodeResult,
    ExperimentConfig,
    EvaluationPayload,
    EvaluationSummary,
    ExperimentResult,
    TaskProfile,
    TrainingCurves,
    AggregatePayload,
    AggregatePolicyStats,
    ConfidenceInterval,
    SeedEvaluation,
)


def run_episode(
    env: OrchestrationEnv, policy: object, task: TaskProfile
) -> EpisodeResult:
    select_action = getattr(policy, "select_action")
    policy_name = str(getattr(policy, "name"))
    state = env.reset()
    total_reward = 0.0
    while True:
        action = select_action(state, task)
        transition = env.step(action)
        total_reward += transition.reward
        state = transition.next_state
        if transition.done:
            break

    return EpisodeResult(
        policy_name=policy_name,
        task_id=task.task_id,
        total_reward=round(total_reward, 4),
        success=env.state.success,
        steps=env.state.step_count,
        action_trace=tuple(env.state.history),
    )


def train_q_learning(episodes: int, seed: int) -> tuple[QLearningPolicy, list[float]]:
    policy = QLearningPolicy(seed=seed)
    rewards: list[float] = []
    tasks = benchmark_tasks(seed=seed, count=episodes)
    for task in tasks:
        env = OrchestrationEnv(task)
        state = env.reset()
        total_reward = 0.0
        while True:
            action = policy.select_action(state, task)
            transition = env.step(action)
            policy.update(
                state,
                action,
                transition.reward,
                transition.next_state,
                transition.done,
                task,
            )
            total_reward += transition.reward
            state = transition.next_state
            if transition.done:
                break
        rewards.append(round(total_reward, 4))
    policy.epsilon = 0.0
    return policy, rewards


def train_ucb_router(episodes: int, seed: int) -> tuple[UCBBanditPolicy, list[float]]:
    policy = UCBBanditPolicy()
    heuristic = HeuristicCompletionPolicy()
    rewards: list[float] = []
    tasks = benchmark_tasks(seed=seed, count=episodes)
    for task in tasks:
        env = OrchestrationEnv(task)
        state = env.reset()
        first_action = policy.select_initial_action(task)
        first_transition = env.step(first_action)
        total_reward = first_transition.reward
        state = first_transition.next_state
        while not first_transition.done:
            action = heuristic.select_action(state, task)
            transition = env.step(action)
            total_reward += transition.reward
            state = transition.next_state
            if transition.done:
                break
        policy.update(task, first_action, total_reward)
        rewards.append(round(total_reward, 4))
    return policy, rewards


def evaluate_policy(policy: object, tasks: list[TaskProfile]) -> EvaluationSummary:
    results = [run_episode(OrchestrationEnv(task), policy, task) for task in tasks]
    policy_name = str(getattr(policy, "name"))
    return EvaluationSummary(
        policy_name=policy_name,
        mean_reward=round(mean(result.total_reward for result in results), 4),
        success_rate=round(sum(result.success for result in results) / len(results), 4),
        average_steps=round(mean(result.steps for result in results), 4),
        rewards=tuple(result.total_reward for result in results),
    )


class UCBExecutionWrapper:
    name: ClassVar[str] = "ucb_router"
    policy: UCBBanditPolicy
    heuristic: HeuristicCompletionPolicy
    first_action_done: bool

    def __init__(self, policy: UCBBanditPolicy):
        self.policy = policy
        self.heuristic = HeuristicCompletionPolicy()
        self.first_action_done = False

    def select_action(self, state: tuple[int, ...], task: TaskProfile) -> AgentAction:
        if not self.first_action_done:
            self.first_action_done = True
            return self.policy.select_initial_action(task)
        return self.heuristic.select_action(state, task)


def evaluate_ucb_policy(
    policy: UCBBanditPolicy, tasks: list[TaskProfile]
) -> EvaluationSummary:
    results: list[EpisodeResult] = []
    for task in tasks:
        wrapper = UCBExecutionWrapper(policy)
        results.append(run_episode(OrchestrationEnv(task), wrapper, task))
    return EvaluationSummary(
        policy_name="ucb_router",
        mean_reward=round(mean(result.total_reward for result in results), 4),
        success_rate=round(sum(result.success for result in results) / len(results), 4),
        average_steps=round(mean(result.steps for result in results), 4),
        rewards=tuple(result.total_reward for result in results),
    )


def _mean_curve(curves: list[list[float]]) -> list[float]:
    return [
        round(mean(values_at_index), 4)
        for values_at_index in zip(*curves, strict=True)
    ]


def _confidence_interval(values: list[float]) -> ConfidenceInterval:
    if len(values) <= 1:
        only = round(values[0], 4)
        return {"low": only, "high": only}
    sample_mean = mean(values)
    variance = sum((value - sample_mean) ** 2 for value in values) / (len(values) - 1)
    margin = 1.96 * math.sqrt(variance / len(values))
    return {
        "low": round(sample_mean - margin, 4),
        "high": round(sample_mean + margin, 4),
    }


def _sample_std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    sample_mean = mean(values)
    variance = sum((value - sample_mean) ** 2 for value in values) / (len(values) - 1)
    return round(math.sqrt(variance), 4)


def _evaluation_payload_from_summary(summary: EvaluationSummary) -> EvaluationPayload:
    return EvaluationPayload(**asdict(summary))


def _aggregate_policy_stats(
    per_seed_results: list[SeedEvaluation], policy_name: str
) -> AggregatePolicyStats:
    payloads = [seed_result["evaluation"][policy_name] for seed_result in per_seed_results]
    mean_rewards = [float(payload["mean_reward"]) for payload in payloads]
    success_rates = [float(payload["success_rate"]) for payload in payloads]
    average_steps = [float(payload["average_steps"]) for payload in payloads]
    return {
        "mean_reward_std": _sample_std(mean_rewards),
        "mean_reward_ci": _confidence_interval(mean_rewards),
        "success_rate_std": _sample_std(success_rates),
        "success_rate_ci": _confidence_interval(success_rates),
        "average_steps_std": _sample_std(average_steps),
        "average_steps_ci": _confidence_interval(average_steps),
    }


def _run_single_seed_experiment(
    train_episodes: int, eval_tasks: int, seed: int
) -> tuple[TrainingCurves, SeedEvaluation]:
    q_policy, q_curve = train_q_learning(train_episodes, seed)
    ucb_policy, ucb_curve = train_ucb_router(train_episodes, seed + 1)
    benchmark_seed = seed + 99
    benchmark = benchmark_tasks(benchmark_seed, eval_tasks)

    random_summary = evaluate_policy(RandomPolicy(seed + 2), benchmark)
    q_summary = evaluate_policy(q_policy, benchmark)
    ucb_summary = evaluate_ucb_policy(ucb_policy, benchmark)

    return (
        {
            "q_learning": q_curve,
            "ucb_router": ucb_curve,
        },
        {
            "seed": seed,
            "benchmark_seed": benchmark_seed,
            "evaluation": {
                "random": _evaluation_payload_from_summary(random_summary),
                "q_learning": _evaluation_payload_from_summary(q_summary),
                "ucb_router": _evaluation_payload_from_summary(ucb_summary),
            },
        },
    )


def _aggregate_training_curves(curves: list[TrainingCurves]) -> TrainingCurves:
    return {
        "q_learning": _mean_curve([curve["q_learning"] for curve in curves]),
        "ucb_router": _mean_curve([curve["ucb_router"] for curve in curves]),
    }


def _aggregate_evaluation(per_seed_results: list[SeedEvaluation]) -> dict[str, EvaluationPayload]:
    policies = tuple(per_seed_results[0]["evaluation"].keys())
    aggregate: dict[str, EvaluationPayload] = {}
    for policy_name in policies:
        payloads = [seed_result["evaluation"][policy_name] for seed_result in per_seed_results]
        rewards = tuple(
            reward
            for payload in payloads
            for reward in payload["rewards"]
        )
        aggregate[policy_name] = {
            "policy_name": policy_name,
            "mean_reward": round(mean(float(payload["mean_reward"]) for payload in payloads), 4),
            "success_rate": round(mean(float(payload["success_rate"]) for payload in payloads), 4),
            "average_steps": round(mean(float(payload["average_steps"]) for payload in payloads), 4),
            "rewards": rewards,
        }
    return aggregate


def _aggregate_payload(
    seeds: tuple[int, ...], per_seed_results: list[SeedEvaluation]
) -> AggregatePayload:
    policies = tuple(per_seed_results[0]["evaluation"].keys())
    return {
        "seeds": list(seeds),
        "per_seed": per_seed_results,
        "statistics": {
            policy_name: _aggregate_policy_stats(per_seed_results, policy_name)
            for policy_name in policies
        },
    }


def run_experiment(
    train_episodes: int = 300,
    eval_tasks: int = 80,
    seed: int = 7,
    aggregate_seeds: tuple[int, ...] | None = None,
) -> ExperimentResult:
    seeds = aggregate_seeds if aggregate_seeds is not None else (seed,)
    per_seed_curves: list[TrainingCurves] = []
    per_seed_results: list[SeedEvaluation] = []
    for current_seed in seeds:
        curves, seed_result = _run_single_seed_experiment(
            train_episodes=train_episodes,
            eval_tasks=eval_tasks,
            seed=current_seed,
        )
        per_seed_curves.append(curves)
        per_seed_results.append(seed_result)

    training_curves = _aggregate_training_curves(per_seed_curves)
    evaluation = _aggregate_evaluation(per_seed_results)
    aggregate = _aggregate_payload(seeds, per_seed_results)
    config: ExperimentConfig = {
        "train_episodes": train_episodes,
        "eval_tasks": eval_tasks,
        "seed": seed,
        "aggregate_seeds": list(seeds),
        "approaches": ["Double Q-learning", "UCB contextual routing"],
    }

    return {
        "config": config,
        "training_curves": training_curves,
        "evaluation": evaluation,
        "aggregate": aggregate,
    }
