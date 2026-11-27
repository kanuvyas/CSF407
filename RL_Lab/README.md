# Reinforcement Learning Lab: Q-learning and DQN in a Warehouse

Tabular Q-learning and a Deep Q-Network for one robot in a 5x5 two-room warehouse, then a
joint-action DQN for two robots that must pass through the same doorway.

## Layout

| Path | Contents |
|---|---|
| `src/q_learning.py` | environment, tabular agent, manual test mode |
| `src/dqn.py` | one-robot DQN, two-robot environment and joint DQN |
| `src/run_lab.py` | runs all experiments and writes `results/` |
| `tests/test_rl_lab.py` | 26 tests: environment, update, loss and collision checks |
| `results/` | run log, test log and figures |
| `REPORT.md` | write-up: Tasks 1-8 |
| `prompts.md` | LLM prompts and corrections |
| `run_all.sh` | runs everything and the tests |

## Run (from this folder)

```bash
pip install -r requirements.txt     # CPU PyTorch is enough
./run_all.sh                        # regenerates everything in results/

python3 src/q_learning.py --test 2 3 right     # manual test of one environment step
```

## Headline results

* Tabular Q-learning (seed 7, 1,500 episodes): the greedy route reaches the goal in 4 steps, the shortest possible.
* One-robot DQN (seed 7, 12,000 steps): same 4-step route from the default start.
* Two robots, required run (seed 7, 60,000 steps): the greedy rollout times out. Seed 8 with 60,000 steps also times out.
* Two robots, extra run (seed 7, 120,000 steps): success in 7 steps (a single seed).
