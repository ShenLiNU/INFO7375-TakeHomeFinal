# Architecture

## Overview

This project models a simplified orchestration harness inspired by `oh-my-openagent`, but turns it into a clean RL benchmark. The system simulates a planner/router/worker/verifier team using mocked tool interactions and trains two reinforcement learning approaches: double Q-learning for full workflow sequencing and a UCB contextual router for first-step specialist selection.

---

## System Components

### 1. Task Generator (`environment.py`)

The `benchmark_tasks()` function generates a diverse set of task profiles with varying characteristics:

- **Domains**: `research`, `workflow`, `validation`, `tutorial`
- **Task Attributes**:
  - `difficulty`: 0-2 (affects implementation targets and rewards)
  - `research_need`: 0-2 (determines evidence requirements)
  - `verification_need`: 1-2 (sets verification steps required)
  - `time_pressure`: 0-2 (implicit in step budget constraints)

Each task profile derives targets:
- `evidence_target = research_need + 1`
- `implementation_target = difficulty + 2`
- `verification_target = verification_need`

### 2. Environment Core (`environment.py`)

The `OrchestrationEnv` class implements the RL environment interface:

**State Representation** (9-dimensional observation tuple):
```python
Observation = (
    difficulty,           # Task difficulty level
    research_need,        # Required research depth
    verification_need,    # Required verification steps
    time_pressure,        # Time constraints
    evidence_progress,    # Current evidence collected
    implementation_progress,  # Current implementation done
    verification_progress,    # Current verification count
    defect_count,         # Number of defects
    remaining_steps       # Steps left in episode
)
```

**Action Space** (`AgentAction` enum from `types.py`):
- `SEARCH`: Research work - increases evidence (+2 if research_need > 0, else +1)
- `QUICK`: Quick implementation - increases progress (+2 if difficulty=0, else +1), may introduce defects if insufficient research
- `DEEP`: Deep work - combined research and implementation (+2 to +3), fixes defects
- `VERIFY`: Verification attempt - checks if success criteria met

**Reward Structure**:
- Progress rewards: `+1.6` to `+2.4` for productive work
- Cost penalties: `-0.9` to `-1.4` for action costs
- Success bonus: `+12.0` minus step penalty for successful verification
- Failure penalties: `-1.5` to `-3.0` for premature verification or defect accumulation
- Timeout penalty: `-7.5` for exhausting step budget

**State Transition** (`TaskState`):
- Tracks evidence, implementation, verification progress
- Counts defects and steps
- Records action history
- Done flag with success/failure status

### 3. Policy Layer (`policies.py`)

Implements five policy variants for action selection:

**A. RandomPolicy** (baseline)
- Uniform random selection from all actions
- Used for baseline comparisons

**B. HeuristicCompletionPolicy** (rule-based)
- Implements deterministic completion strategy:
  1. If defects > 0 → `DEEP` (fix defects)
  2. If evidence < target → `SEARCH` (gather evidence)
  3. If implementation < target → `QUICK` or `DEEP` (build)
  4. Else → `VERIFY` (attempt completion)

**C. QLearningPolicy** (double-table RL)
- Maintains two value tables: `Q_A(state, action)` and `Q_B(state, action)`
- Parameters: `α=0.25` (learning rate), `γ=0.9` (discount), `ε=0.2` (exploration)
- Uses ε-greedy: random action with probability ε, else best combined value
- Double update rule alternates target selection and evaluation across the two tables to reduce optimistic bias
- Falls back to heuristic policy when Q-values are tied

**D. UCBBanditPolicy** (contextual bandit)
- Selects only first action using UCB (Upper Confidence Bound) algorithm
- Context: `task.context_key() = (difficulty, research_need, verification_need, time_pressure)`
- UCB score: `mean_reward + c·√(ln(total_pulls) / action_count)` with `c=1.2`
- After first action, hands off to `HeuristicCompletionPolicy` for remaining steps
- Updates based on total episode reward

### 4. Training Module (`training.py`)

**A. Episode Runner**
```python
run_episode(env, policy, task) → EpisodeResult
```
- Resets environment
- Loops: select action → step → accumulate reward until done
- Returns policy name, task ID, total reward, success flag, step count, action trace

**B. Value-Based Training**
```python
train_q_learning(episodes, seed) → (QLearningPolicy, reward_curve)
```
- Creates fresh policy
- For each episode: create task, run episode with online double-table updates after each step
- Records per-episode total reward
- Sets ε=0 (greedy) for evaluation

**C. UCB Router Training**
```python
train_ucb_router(episodes, seed) → (UCBBanditPolicy, reward_curve)
```
- Creates UCB policy + heuristic completion wrapper
- For each episode:
  1. Select first action using UCB
  2. Hand off to heuristic for remaining steps
  3. Update UCB with total episode reward

**D. Policy Evaluation**
```python
evaluate_policy(policy, tasks) → EvaluationSummary
```
- Runs policy on all evaluation tasks
- Computes: mean reward, success rate, average steps
- Returns full reward distribution

**E. Experiment Runner**
```python
run_experiment(train_episodes, eval_tasks, seed) → ExperimentResult
```
1. Train Q-learning policy
2. Train UCB router policy
3. Generate benchmark evaluation tasks
4. Evaluate all policies (random, Q-learning, UCB)
5. Bundle per-seed and aggregate summaries into a JSON-serializable result dict

### 5. Reporting (`reporting.py`)

**A. JSON Serialization**
```python
write_json(path, payload)
```
- Creates parent directories if needed
- Writes pretty-printed JSON

**B. SVG Learning Curves**
```python
write_svg_chart(path, series_dict, title)
```
- Generates 900×420 SVG line chart
- Plots multiple series with distinct colors
- Auto-scales Y-axis to data range
- Adds legend and axis labels

### 6. CLI Entry Points (`cli.py`)

**A. Parser Setup**
```
omo_rl.cli train --episodes 300 --eval-tasks 80 --seed 7 --output-dir outputs
omo_rl.cli demo --episodes 300 --seed 7
```

**B. Train Command**
- Parses arguments
- Calls `run_experiment()`
- Writes `outputs/summary.json`
- Writes `outputs/learning_curves.svg`
- Returns exit code 0

**C. Demo Command**
- Trains Q-learning policy
- Runs single demo episode on new task
- Prints task info, success, reward, action trace

---

## Data Flow

```
1. Task Generator → TaskProfile
        ↓
2. Environment.reset() → Initial Observation
        ↓
3. Policy.select_action(state, task) → AgentAction
        ↓
4. Environment.step(action) → Transition (reward, next_state, done)
        ↓
5. Policy.update(...) → Learn from transition (if applicable)
        ↓
6. If done: EpisodeResult → Accumulate for evaluation
   If not done: Goto step 3
        ↓
7. EvaluationSummary → JSON + SVG outputs
```

---

## Module-to-Component Mapping

| Component | Primary Module | Secondary Modules |
|-----------|---------------|-------------------|
| Task Generator | `environment.py` | `types.py` (TaskProfile) |
| Environment Core | `environment.py` | `types.py` (TaskState, Transition) |
| Observation | `environment.py` | `types.py` (Observation) |
| Action Space | `types.py` | `environment.py` (step logic) |
| Random Policy | `policies.py` | - |
| Heuristic Policy | `policies.py` | - |
| Q-Learning Policy | `policies.py` | `training.py` (updates) |
| UCB Router Policy | `policies.py` | `training.py` (updates) |
| Episode Runner | `training.py` | - |
| Q-Learning Trainer | `training.py` | `policies.py` |
| UCB Router Trainer | `training.py` | `policies.py` |
| Policy Evaluator | `training.py` | - |
| Experiment Runner | `training.py` | All above |
| JSON Reporting | `reporting.py` | - |
| SVG Chart Generation | `reporting.py` | - |
| Train CLI | `cli.py` | `training.py`, `reporting.py` |
| Demo CLI | `cli.py` | `training.py` |
| Workflow Runner | `scripts/run_all.py` | All above |

---

## Verification & Testing

**Unit Tests** (`tests/`):
- `test_environment.py`: Environment state transitions, reward calculation, verification logic
- `test_training.py`: Episode running, policy evaluation, experiment bundling
- `test_policies.py`: Double Q-learning update semantics and heuristic fallback behavior
- `test_cli.py`: CLI argument parsing, command execution
- `test_report_builder.py`: Report-source validation and PDF generation behavior

**Integration Test** (`scripts/run_all.py`):
1. Creates/isolates virtual environment
2. Installs package in editable mode
3. Runs all unit tests
4. Trains both RL approaches across the fixed aggregate seed bundle
5. Generates outputs (JSON, SVG)
6. Runs demo episode
7. Records full log to `outputs/verification.log`

---

## Artifacts

| Artifact | Location | Description |
|----------|----------|-------------|
| Summary JSON | `outputs/summary.json` | Experiment config, training curves, evaluation metrics |
| Learning Curves | `outputs/learning_curves.svg` | Training reward progression for both methods |
| Verification Log | `outputs/verification.log` | Full execution trace from `run_all.py` |
| Architecture Doc | `docs/architecture.md` | This document |
| Architecture SVG | `docs/architecture.svg` | Visual system diagram |
