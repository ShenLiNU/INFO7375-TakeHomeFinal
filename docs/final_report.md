# Final Technical Report

## OMO RL Final Project

This project is a simplified, oh-my-openagent-inspired orchestration simulator that turns multi-agent workflow routing into a reinforcement learning benchmark. The system models a planner-router-worker-verifier loop, keeps all execution local, and evaluates two learning strategies: double Q-learning for full workflow control and UCB contextual routing for the first dispatch decision.

## 1. System Architecture

The live implementation is split into a small set of focused modules. The environment generates synthetic benchmark tasks, the policies choose actions, the training loop runs episodes and evaluation, and the reporting layer writes the experiment artifacts.

The standalone architecture artifact for submission is `docs/architecture.svg`, while `docs/architecture.md` explains how each diagram component maps to the live codebase. The PDF version embeds a generated architecture figure aligned with the same module boundaries.

```text
benchmark_tasks(seed, count)
        |
        v
OrchestrationEnv
  - observation vector
  - reward shaping
  - terminal success gate
        |
        v
Policy layer
  - Q-learning across all actions
  - UCB contextual router for the first action
        |
        v
Training and evaluation
  - run_experiment()
  - random baseline
  - held-out benchmark tasks
        |
        v
outputs/summary.json
outputs/learning_curves.svg
outputs/verification.log
```

The environment tracks evidence, implementation progress, verification progress, defect count, and remaining budget. A task is successful only when evidence, implementation, and verification targets are all met with zero defects before the step budget is exhausted.

## 2. Mathematical Formulation

### 2.1 State and action space

Each task is encoded as a compact observation vector:

```text
s = (difficulty, research_need, verification_need, time_pressure,
     evidence, implementation, verification, defects, remaining_steps)
```

The action set is:

```text
A = {search, quick, deep, verify}
```

The task context used by the contextual router is the 4-tuple:

```text
c = (difficulty, research_need, verification_need, time_pressure)
```

### 2.2 Double Q-learning

The value-based controller uses a double-table variant of Q-learning. During training it keeps two tabular estimators, uses epsilon-greedy exploration, and switches to greedy evaluation after learning.

```text
Q_A(s, a) <- Q_A(s, a) + alpha * [r + gamma * Q_B(s', argmax_a' Q_A(s', a')) - Q_A(s, a)]
Q_B(s, a) <- Q_B(s, a) + alpha * [r + gamma * Q_A(s', argmax_a' Q_B(s', a')) - Q_B(s, a)]
```

In this project, the learning rate is alpha = 0.25, the discount factor is gamma = 0.9, and the training exploration rate is epsilon = 0.2. Action selection uses the combined score from both tables, while each update step writes to only one table and evaluates the next-state target through the other.

### 2.3 UCB contextual routing

The contextual bandit learns which first specialist to dispatch for a given task context. It only chooses the initial action from {search, quick, deep}, then hands off to a deterministic heuristic for completion.

```text
UCB(c, a) = mean_reward(c, a) + beta * sqrt(log N(c) / n(c, a))
```

Here beta = 1.2, N(c) is the total number of observed trials for context c, and n(c, a) is the action count for the same context-action pair.

### 2.4 Reward shaping

The environment uses shaped rewards to make workflow learning tractable:

- `search` reward = 1.6 - 0.9
- `quick` reward = 1.8 - (0.9 + 0.35 * difficulty)
- `deep` reward = 2.4 - 1.4
- successful `verify` reward = 12.0 - 0.8 * step_count
- premature `verify` penalties range from -1.5 to -3.0 depending on missing evidence, missing implementation, or remaining defects
- exceeding the step budget applies an additional -7.5 penalty

This design encourages efficient progress, discourages premature verification, and gives the router a clear terminal signal.

## 3. Design Choices

- The state space is deliberately small so tabular Q-learning stays practical and transparent.
- The workflow has a hard six-step budget, which keeps the benchmark focused on efficient routing instead of long-horizon planning.
- `search`, `quick`, and `deep` represent distinct cost and progress tradeoffs, so the policy must learn when shallow work is enough and when deeper work is worth the extra cost.
- Verification is explicit, not implicit, because the project needs a clear success gate and a realistic failure mode for premature stopping.
- The UCB method only controls the first dispatch, because the biggest uncertainty in this benchmark is the opening move, while the rest of the workflow can be completed with a stable heuristic.
- The value-based learner falls back to the heuristic completion policy when action values are tied, which reduces early training churn and keeps early episodes stable.
- Double-table updates reduce the optimistic bias of a single-table bootstrap target without changing the compact state or action space.

## 4. Experimental Methodology

The experiment is fully local and reproducible.

| Setting | Value |
| --- | --- |
| Training episodes | 300 |
| Evaluation tasks | 80 |
| Aggregate training seeds | 7, 19, 31, 43, 55 |
| Held-out benchmark seeds | 106, 118, 130, 142, 154 |
| Approaches | Double Q-learning, UCB contextual routing |

The evaluation protocol is:

- Train one double Q-learning controller and one UCB router for each fixed seed in the aggregate bundle.
- Evaluate each learned policy on its matching held-out benchmark of 80 tasks generated from the corresponding benchmark seed.
- Compare each learned policy against a random baseline on the same benchmark tasks for that seed.
- Aggregate mean reward, success rate, and average steps across the fixed seed bundle.
- Record the aggregate statistics, confidence intervals, per-seed summaries, and reward traces in `outputs/summary.json`.

The learning curve visualization is written to `outputs/learning_curves.svg` and shows the full 300-episode reward trace for both methods. The PDF version includes the same learning-curve view as an embedded figure generated from `outputs/summary.json`.

## 5. Results and Statistical Validation

The benchmark table below is generated directly from `outputs/summary.json`. Mean reward, success rate, and average-step intervals summarize variation across the fixed seed bundle using the stored aggregate statistics.

Key observations from the aggregated run are listed below.

A qualitative example from `outputs/verification.log` shows the demo policy solving a workflow task with the trace `search -> search -> deep -> verify` and reward 12.0.

## 6. Challenges and Solutions

- Sparse terminal feedback, solved by reward shaping that gives intermediate progress signals for search, quick work, and deep work.
- Premature verification, solved by explicit penalties when the agent tries to stop before evidence, implementation, or defect requirements are satisfied.
- Over-optimistic value updates, reduced by keeping two value tables and evaluating each bootstrap target through the opposite table.
- Credit assignment for the router, solved by restricting UCB to the first action so the bandit only learns the hardest routing decision.
- Keeping the project local and reproducible, solved by avoiding real LLM, MCP, or external service dependencies entirely.

## 7. Future Work

- Add a policy gradient baseline such as REINFORCE to compare against the current value-based and bandit methods.
- Expand the state space with richer task metadata, such as tool availability or agent specialization confidence.
- Expand the aggregate seed bundle and compare whether the same policy ranking holds under broader task draws.
- Replace the deterministic completion heuristic with a learned multi-step controller and measure whether end-to-end learning improves the final reward.
- Add ablation studies for reward shaping, step budget, and exploration weight.
- Add a stronger statistical comparison, such as paired bootstrap confidence intervals or a permutation test over episode returns.

## 8. Ethical Considerations

- The benchmark is synthetic, so the results should not be treated as proof of real-world agent safety or general competence.
- Learned routing policies can hide decision logic behind scores, so the project keeps the state space and reward design explicit and readable.
- An orchestration system can over-optimize for proxy rewards instead of real user value, so the report documents the exact success gate and its limits.
- The system stays local and does not call external models or services, which reduces privacy and dependency risks.
- Any real deployment would need human oversight, audit logs, and a fallback path for failed or uncertain workflows.

## 9. Reproducibility and Regeneration

The PDF in this package is generated from the live report markdown and the checked-in experiment outputs.

```powershell
python scripts/build_final_report.py
```

That command reads `docs/final_report.md`, pulls the learning-curve data from `outputs/summary.json`, and writes `docs/final_report.pdf`.
