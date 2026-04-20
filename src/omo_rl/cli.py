from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal, cast

from .environment import OrchestrationEnv, benchmark_tasks
from .reporting import write_json, write_svg_chart
from .training import run_episode, run_experiment, train_q_learning
from .types import ExperimentResult, TrainingCurves


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RL orchestration simulator")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="train and evaluate policies")
    _ = train.add_argument("--episodes", type=int, default=300)
    _ = train.add_argument("--eval-tasks", type=int, default=80)
    _ = train.add_argument("--seed", type=int, default=7)
    _ = train.add_argument("--aggregate-seeds", type=int, nargs="+", default=None)
    _ = train.add_argument("--output-dir", type=Path, default=Path("outputs"))

    demo = subparsers.add_parser(
        "demo", help="run one demo episode with a trained Q-learning policy"
    )
    _ = demo.add_argument("--episodes", type=int, default=300)
    _ = demo.add_argument("--seed", type=int, default=7)

    return parser


def run_train(args: argparse.Namespace) -> int:
    episodes = cast(int, getattr(args, "episodes"))
    eval_tasks = cast(int, getattr(args, "eval_tasks"))
    seed = cast(int, getattr(args, "seed"))
    aggregate_seeds = cast(list[int] | None, getattr(args, "aggregate_seeds"))
    output_dir = cast(Path, getattr(args, "output_dir"))
    results: ExperimentResult = run_experiment(
        train_episodes=episodes,
        eval_tasks=eval_tasks,
        seed=seed,
        aggregate_seeds=tuple(aggregate_seeds) if aggregate_seeds is not None else None,
    )
    training_curves: TrainingCurves = results["training_curves"]
    write_json(output_dir / "summary.json", results)
    write_svg_chart(
        output_dir / "learning_curves.svg",
        {
            "q_learning": _curve_values(training_curves, "q_learning"),
            "ucb_router": _curve_values(training_curves, "ucb_router"),
        },
        "Training reward by episode",
    )
    return 0


def _curve_values(
    training_curves: TrainingCurves, key: Literal["q_learning", "ucb_router"]
) -> list[float]:
    return list(training_curves[key])


def run_demo(args: argparse.Namespace) -> int:
    episodes = cast(int, getattr(args, "episodes"))
    seed = cast(int, getattr(args, "seed"))
    policy, _ = train_q_learning(episodes, seed)
    task = benchmark_tasks(seed + 500, 1)[0]
    result = run_episode(OrchestrationEnv(task), policy, task)
    print(
        f"task={task.domain}:{task.context_key()} success={result.success} reward={result.total_reward}"
    )
    print("trace=" + " -> ".join(result.action_trace))
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "train":
        return run_train(args)
    return run_demo(args)


if __name__ == "__main__":
    raise SystemExit(main())
