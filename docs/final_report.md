# Final Technical Report

## OMO RL Final Project

This project is a simplified, oh-my-openagent-inspired orchestration simulator that turns multi-agent workflow routing into a reinforcement learning benchmark. The system models a planner-router-worker-verifier loop, keeps all execution local, and evaluates two learning strategies: tabular Q-learning for full workflow control and UCB contextual routing for the first dispatch decision.

## 1. System Architecture

The live implementation is split into a small set of focused modules. The environment generates synthetic benchmark tasks, the policies choose actions, the training loop runs episodes and evaluation, and the reporting layer writes the experiment artifacts.

The standalone architecture artifact for submission is `docs/architecture.svg`, while `docs/architecture.md` explains how each diagram component maps to the live codebase.

{{architecture_diagram}}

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

### 2.2 Q-learning

The tabular Q-learning policy learns a value function over state-action pairs. During training it uses epsilon-greedy exploration, then switches to greedy evaluation after learning.

```text
Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]
```

In this project, the learning rate is alpha = 0.25, the discount factor is gamma = 0.9, and the training exploration rate is epsilon = 0.2.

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
- Q-learning falls back to the heuristic completion policy when action values are tied, which reduces early training churn and makes the first learned policy usable sooner.

## 4. Experimental Methodology

The experiment is fully local and reproducible.

| Setting | Value |
| --- | --- |
| Training episodes | 300 |
| Evaluation tasks | 80 |
| Training seed | 7 |
| Evaluation benchmark seed | 106 |
| Approaches | Q-learning, UCB contextual routing |

The evaluation protocol is:

- Train Q-learning on 300 generated tasks with seed 7.
- Train the UCB router on 300 generated tasks with seed 8.
- Evaluate both learned policies on the same held-out benchmark of 80 tasks generated with seed 106.
- Compare each learned policy against a random baseline on the same benchmark.
- Record rewards, success rates, average steps, and full reward traces in `outputs/summary.json`.

The learning curve visualization is written to `outputs/learning_curves.svg` and shows the full 300-episode reward trace for both methods.

{{learning_curves_chart}}

## 5. Results and Statistical Validation

The table below reports the benchmark results from `outputs/summary.json`. Mean reward confidence intervals use a 95 percent t interval. Success rate confidence intervals use a 95 percent Wilson interval.

| Policy | Mean reward | 95% CI | Success rate | 95% CI | Avg. steps |
| --- | --- | --- | --- | --- | --- |
| Random | -4.3338 | [-5.9560, -2.7115] | 16.25% | [9.75%, 25.84%] | 5.90 |
| Q-learning | 5.7363 | [4.0854, 7.3871] | 60.00% | [49.05%, 70.04%] | 4.95 |
| UCB contextual routing | 10.9887 | [10.7213, 11.2562] | 100.00% | [95.42%, 100.00%] | 4.20 |

Concrete takeaways from the live run:

- Q-learning improved mean reward by 10.0701 points over the random baseline and raised success rate by 43.75 percentage points.
- UCB contextual routing improved mean reward by 15.3225 points over the random baseline and raised success rate by 83.75 percentage points.
- UCB also used fewer steps on average, 4.20 versus 5.90 for the random baseline, which shows better workflow efficiency.
- The mean reward intervals are clearly separated, which supports the conclusion that both learned methods outperform the random baseline on this benchmark.

The training curves show different learning dynamics:

- Q-learning was useful but noisy, with a first-20-episode mean of 7.48, a last-20-episode mean of 5.515, and a final episode reward of -2.3.
- UCB routing was stable, with a first-20-episode mean of 10.72, a last-20-episode mean of 10.715, and a final episode reward of 9.2.

A qualitative example from `outputs/verification.log` shows the demo policy solving a workflow task with the trace `search -> deep -> verify` and reward 12.1.

## 6. Challenges and Solutions

- Sparse terminal feedback, solved by reward shaping that gives intermediate progress signals for search, quick work, and deep work.
- Premature verification, solved by explicit penalties when the agent tries to stop before evidence, implementation, or defect requirements are satisfied.
- Noisy Q-learning updates, solved by a compact state space and a heuristic tie-breaker during action selection.
- Credit assignment for the router, solved by restricting UCB to the first action so the bandit only learns the hardest routing decision.
- Keeping the project local and reproducible, solved by avoiding real LLM, MCP, or external service dependencies entirely.

## 7. Future Work

- Add a policy gradient baseline such as REINFORCE or PPO to compare against the current value-based and bandit methods.
- Expand the state space with richer task metadata, such as tool availability or agent specialization confidence.
- Add more benchmark tasks and run multiple random seeds so the report can include variance across repeated trials.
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
