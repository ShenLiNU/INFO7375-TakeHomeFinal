from __future__ import annotations

from dataclasses import asdict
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
    EvaluationPayload,
    EvaluationSummary,
    ExperimentResult,
    TaskProfile,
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


def run_experiment(
    train_episodes: int = 300, eval_tasks: int = 80, seed: int = 7
) -> ExperimentResult:
    q_policy, q_curve = train_q_learning(train_episodes, seed)
    ucb_policy, ucb_curve = train_ucb_router(train_episodes, seed + 1)
    benchmark = benchmark_tasks(seed + 99, eval_tasks)

    random_summary = evaluate_policy(RandomPolicy(seed + 2), benchmark)
    q_summary = evaluate_policy(q_policy, benchmark)
    ucb_summary = evaluate_ucb_policy(ucb_policy, benchmark)

    return {
        "config": {
            "train_episodes": train_episodes,
            "eval_tasks": eval_tasks,
            "seed": seed,
            "approaches": ["Q-learning", "UCB contextual routing"],
        },
        "training_curves": {
            "q_learning": q_curve,
            "ucb_router": ucb_curve,
        },
        "evaluation": {
            "random": EvaluationPayload(**asdict(random_summary)),
            "q_learning": EvaluationPayload(**asdict(q_summary)),
            "ucb_router": EvaluationPayload(**asdict(ucb_summary)),
        },
    }
