# OMO RL

`OMO RL` is a course-scale, `oh-my-openagent`-inspired orchestration simulator. It models a planner/router/worker/verifier team, uses mocked tool interactions, and trains two reinforcement learning approaches: double Q-learning for full workflow sequencing and a UCB contextual router for first-step specialist selection.

This repository now includes the full non-video submission package for the final project: source code, reproducible experiment outputs, a standalone architecture artifact, and a technical report in both Markdown and PDF form.

## Project goals

- Keep everything project-local and reproducible.
- Avoid real LLM, MCP, plugin, or global runtime dependencies.
- Generate runnable experiments, evaluation summaries, and visualization artifacts automatically.

## Local setup

```powershell
python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -e .
```

If you do not want any manual setup, use the one-command runner below. It creates or reuses `.venv`, installs the package locally, runs tests, trains both RL methods, runs a demo episode, and writes a verification log.

## Run training and evaluation

```powershell
& ".\.venv\Scripts\python.exe" -m omo_rl.cli train --episodes 300 --eval-tasks 80 --seed 7
```

Outputs are written to `outputs/summary.json` and `outputs/learning_curves.svg`.

For the submission-grade aggregate evaluation bundle, run:

```powershell
& ".\.venv\Scripts\python.exe" -m omo_rl.cli train --episodes 300 --eval-tasks 80 --seed 7 --aggregate-seeds 7 19 31 43 55
```

## Run a single demo episode

```powershell
& ".\.venv\Scripts\python.exe" -m omo_rl.cli demo --episodes 300 --seed 7
```

## Run tests

```powershell
& ".\.venv\Scripts\python.exe" -m unittest discover -s tests -v
```

## Run everything end to end

```powershell
& ".\.venv\Scripts\python.exe" .\scripts\run_all.py
```

Or, from any Python that can create a local virtual environment:

```powershell
python .\scripts\run_all.py
```

This bootstraps `.venv` if needed, installs locally, runs unit tests, trains both RL approaches across the fixed aggregate seed bundle, writes `outputs/summary.json`, writes `outputs/learning_curves.svg`, runs one demo episode, rebuilds `docs/final_report.pdf`, and records the full workflow in `outputs/verification.log`.

## Submission Artifacts

| Artifact | Path | Purpose |
| --- | --- | --- |
| Technical report source | `docs/final_report.md` | Submission-grade written report with methodology, math, results, ethics, and future work |
| Technical report PDF | `docs/final_report.pdf` | Final PDF deliverable for upload/submission |
| Architecture write-up | `docs/architecture.md` | Module-level architecture explanation tied to the codebase |
| Architecture diagram | `docs/architecture.svg` | Standalone visual system architecture artifact |
| Experiment summary | `outputs/summary.json` | Machine-readable config, curves, and evaluation metrics |
| Learning curves | `outputs/learning_curves.svg` | Training visualization for both RL approaches |
| Verification log | `outputs/verification.log` | End-to-end execution evidence from the automated workflow |

## Build Final Report Only

```powershell
& ".\.venv\Scripts\python.exe" .\scripts\build_final_report.py
```

This reads `docs/final_report.md` and `outputs/summary.json`, then regenerates `docs/final_report.pdf` locally.

## Architecture

- `src/omo_rl/environment.py`: task generation, state transitions, reward shaping, verification gates.
- `src/omo_rl/policies.py`: random baseline, heuristic completion, double Q-learning, UCB routing.
- `src/omo_rl/training.py`: training loops, policy evaluation, experiment bundle creation.
- `src/omo_rl/reporting.py`: JSON and SVG artifact generation.
- `src/omo_rl/cli.py`: project entrypoints for automated runs.
- `scripts/build_final_report.py`: local PDF renderer for the final report.
- `scripts/run_all.py`: one-command project-local verification workflow.
- `tests/test_cli.py`: CLI smoke tests for train/demo behavior.
