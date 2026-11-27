# Laboratory Report: Reinforcement Learning and Deep RL (CS F407)

**Versions:** Python 3.13.18, NumPy 2.5.3, Matplotlib 3.11.2, PyTorch 2.15.0+cu132 (run on CPU, 1 thread), pytest 9.1.1
**Seeds and budgets:** Q-learning seed 7, 1,500 episodes. One-robot DQN seed 7, 12,000 steps. Two-robot DQN seed 7, 60,000 steps (required run), plus seed 8 with 60,000 and seed 7 with 120,000.
**Reproduce:** `./run_all.sh` from this folder. It writes `results/run_output.txt`, the figures and `results/pytest.txt`.

| File | Contents |
|---|---|
| `src/q_learning.py` | environment, tabular agent, manual test mode |
| `src/dqn.py` | one-robot DQN, two-robot environment and joint DQN |
| `tests/test_rl_lab.py` | environment, update, loss and collision tests |
| `src/run_lab.py` | all experiments and figures |

## 1. Single-robot MDP (Task 1)

| Component | Specification |
|---|---|
| State | robot position (r, c), a free cell of the 5×5 grid (21 free cells) |
| Actions | 0 up, 1 down, 2 left, 3 right, 4 wait |
| Transition rule | deterministic one-cell move; obstacle or boundary moves leave the robot in place |
| Reward | +10 reaching the goal; −1 invalid move; −0.1 any other valid action (mutually exclusive) |
| Initial state | (2, 0) |
| Terminal outcome | reaching (2, 4). The 40-step cutoff is truncation, not termination |

Discount γ = 0.95.

- **(a)** Everything that affects future transitions and rewards and can change during an episode: here, the robot's position.
- **(b)** The map, goal and rules never change, so the next state and reward depend only on position and action (Markov property). The step counter only controls data collection.
- **(c)** Yes.
- **(d)** Four moves: (2,0) → (2,1) → (2,2) → (2,3) → (2,4), all "right".
- **(e)** No. Search uses a known model to plan a path. Q-learning is not given a path or queried for a model; it estimates action values from sampled (s, a, r, s′) experience.

## 2. Agent design (Task 2)

1. **Representation:** obstacles are a set of coordinates; position is a tuple (r, c).
2. **Environment:** `reset(pos=None)` sets the position (default start) and clears the step counter. `step(a)` returns next state, reward, terminated, truncated and an invalid-move count.
3. **Q-table:** shape 25×5, row index 5r + c. Obstacle rows are unused.
4. **Epsilon-greedy:** with probability ε a uniform action over all five; otherwise a maximal action, ties broken randomly.
5. **Terminal flag:** target is r if terminated, else r + γ max Q(s′, ·). The truncation flag does not enter the target.
6. **Episode end:** termination or truncation at 40 steps. The update uses s′ from before the reset.
7. **Training vs evaluation:** training explores and updates. Evaluation uses ε = 0, no updates, and breaks ties by the lowest action code.

Recorded: episode return, success, timeout, invalid moves, ε, episode length, and the greedy trajectory.

Settings: α = 0.2, zero initial table, ε linear from 1 to 0.05 over the first 1,200 of 1,500 episodes.

## 3. Prompts and corrections (Task 3)

See `prompts.md`.

## 4. Tests (Task 4)

All 26 tests passed (full output in `results/pytest.txt`).

### Environment

| Position | Action | Result | Pass |
|---|---|---|---|
| (0,0) | up | stays (0,0), −1, not terminal | yes |
| (1,1) | right | stays (1,1), −1, not terminal | yes |
| (2,1) | right | moves to (2,2), −0.1 | yes |
| (2,1) | wait | stays (2,1), −0.1 | yes |
| (2,3) | right | reaches (2,4), +10, terminated | yes |

An unfinished rollout reports truncation exactly at step 40. Reaching the goal on step 40 reports termination only.

### Q-learning update (Q = 0.4, α = 0.2, γ = 0.95, next max = 2)

| Case | Target y | Updated Q = 0.4 + 0.2(y − 0.4) | Program |
|---|---|---|---|
| non-terminal, r = 1 | 1 + 0.95·2 = 2.9 | 0.9 | matches |
| terminal, r = 5 | 5 | 1.32 | matches |
| truncated, r = 1 | 2.9 | 0.9 | matches |

Only the **terminal** case ignores the next-state value. The tests also check that no other table entry changes.

### Where the concepts are in the program

| Concept | Location |
|---|---|
| State and action representation | `ACTIONS`, `MOVES`, `state_index` in `src/q_learning.py` |
| Reward and termination | `Warehouse.step` |
| Epsilon-greedy choice | `epsilon_greedy` |
| TD target and table update | `td_target`, `q_update` |
| Training and greedy evaluation | `train`, `evaluate_greedy`, `rollout` |

## 5. Q-learning results (Task 5)

![Q-learning training](results/q_learning_training.png)

Moving-average window: 50 episodes. Over the last 100 training episodes, success was 100% and mean return 9.654.

![Greedy trajectory](results/q_greedy_trajectory.png)

Greedy path from (2,0): (2,0) → (2,1) → (2,2) → (2,3) → (2,4). It has **4 steps**, equal to the shortest route, with return 9.70. The learned Q((2,0), right) = 8.288 agrees with the discounted return of that route, −0.1(1 + 0.95 + 0.95²) + 0.95³·10 ≈ 8.29.

| Measure | Random policy (100 episodes) | Greedy Q-policy (one rollout) |
|---|---|---|
| Goal reached | 0.18 | yes |
| Steps to goal, if successful | 26.94 (mean) | 4 |
| Timeouts | 0.82 | none |
| Invalid moves | 986 total, 9.86 per episode | 0 |

- **(a)** ε stays at 0.05 after the decay, so random actions still add detours and wall hits. The moving average also covers a finite number of episodes.
- **(b)** No. Training return mixes in exploration, averages past versions of the policy, and says little about states rarely visited. The greedy policy must be evaluated separately.
- **(c)** α sets how far a Q estimate moves toward its target. ε sets how often a random action is tried. One controls learning from data, the other which data is collected.

### Optional: exploration study

| Seed | Exploration | Training successes /1500 | Training invalid moves | Greedy from (2,0) | Greedy from (0,0) |
|---|---|---|---|---|---|
| 7 | ε-greedy | 1334 | 2590 | 4 steps | success |
| 7 | none | 1497 | 16 | 4 steps | fail |
| 8 | ε-greedy | 1352 | 2588 | 4 steps | success |
| 8 | none | 1497 | 15 | 4 steps | success |
| 9 | ε-greedy | 1343 | 2781 | 4 steps | success |
| 9 | none | 1497 | 17 | 4 steps | fail |

No exploration did not fail from the default start: random tie-breaking on a zero table, with negative step rewards, still made the agent try different actions. It scored more training successes, but in two of three seeds it did not work from (0,0), whereas ε-greedy worked in all three. Three seeds is a small sample.

## 6. DQN for one robot (Task 6)

**Changed:** the table becomes a network (25 → 64 ReLU → 64 ReLU → 5 linear) with one-hot input, replay buffer, target network, Adam and a minibatch loss. **Unchanged:** environment, rewards, start, goal, γ, termination and truncation rules.

Settings: replay 20,000; batch 64; 500 warm-up steps; one update every 4 steps; target copy every 250 updates; Adam 0.001; ε from 1 to 0.05 over the first 80% of 12,000 steps.

### Loss test before training

The test uses real networks with fixed outputs (all weights zero, chosen output biases).

| Transition | Target | Q(s, recorded a) | Squared error |
|---|---|---|---|
| non-terminal, r = 1, next max 2 | 2.9 | 0.4 | 6.25 |
| terminal, r = 5 | 5.0 | 0.3 | 22.09 |
| truncated, r = 1, next max 2 | 2.9 | 0.5 | 5.76 |

Expected loss = 34.10 / 3 ≈ 11.367, which the program matches. The targets carry no gradient, the target network receives none, and unrecorded output actions get zero output-bias gradient.

### Code locations (`src/dqn.py`)

| Concept | Location |
|---|---|
| Replay buffer and batch sampling | `ReplayBuffer.add`, `ReplayBuffer.sample` |
| TD target (`torch.no_grad`) | `td_targets` |
| Recorded action selected for the loss | `gather` in `dqn_loss` |
| Optimizer step | `train_dqn`, `optimizer.step()` |
| Target synchronisation | `train_dqn`, `target_net.load_state_dict(...)` |

### Results

![DQN training](results/dqn_training.png)

2,875 optimizer updates; success over the last 100 training episodes was 100%, mean return 9.659.

- Greedy from (2,0): 4 steps, 0 invalid moves, the **same route as the Q-table**.
- Greedy from (0,0): success in 6 steps. The route goes right first, whereas the table's goes down first; both have the same length and return.
- Q-values at (2,0) [up, down, left, right, wait]: table [7.285, 7.285, 6.874, 8.288, 7.774]; DQN [7.252, 7.217, 6.817, 8.277, 7.743].

The training budgets differ, so this does not compare sample efficiency. A table is sufficient for this problem.

## 7. Two robots (Task 7)

### Design

- **(a)** A's position alone does not say where B is, so the same observation could require different actions. Collisions could not be predicted.
- **(b)** State (p_A, p_B), encoded as two concatenated one-hot vectors (50 inputs).
- **(c)** 5² = 25 joint actions, j = 5·a_A + a_B, decoded with `divmod(j, 5)`.
- **(d), (e)** One hand-designed collision-free route (B yields in the right room). It is used only to test the environment and is never given to the learner.

| t | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| A | (2,0) | (2,1) | (2,2) | (2,3) | (2,4) | (2,4) | (2,4) | (2,4) | (2,4) |
| B | (2,4) | (1,4) | (1,4) | (1,4) | (1,3) | (2,3) | (2,2) | (2,1) | (2,0) |

### Movement and reward rules

Both moves are proposed from the same old state. Invalid moves become stays; an arrived robot stays whatever it requests. A same-cell collision (equal proposals) or swap collision ends the episode with reward −10 and positions unchanged. Following into a vacated cell is allowed. Otherwise r = −0.1 − b + 5k + 5I, where b counts invalid moves by robots not yet arrived, k new arrivals, and I = 1 when both are at their goals. Termination: collision or both arrived. Truncation: 40 joint steps.

### Predictions and tests

| Old A, B | A | B | Prediction | Observed |
|---|---|---|---|---|
| (2,1),(2,3) | right | left | same-cell collision, −10, terminate | as predicted |
| (2,1),(2,2) | right | left | swap collision, −10, terminate | as predicted |
| (2,1),(2,2) | right | right | move to (2,2),(2,3), −0.1 | as predicted |
| (2,1),(2,2) | up | wait | move to (1,1),(2,2), −0.1 | as predicted |

Also tested: entering a waiting robot's cell, collision with an arrived robot, an arrived robot staying with no repeated reward, first and simultaneous arrivals, per-robot invalid counts, and truncation. No path planner or action filter is used.

### Training results

| Run | Last 200 training episodes: success / collision / timeout | Greedy from default starts |
|---|---|---|
| seed 7, 60k (required) | 0.160 / 0.040 / 0.800 | **timeout** (40 steps, 2 invalid) |
| seed 8, 60k | 0.000 / 0.065 / 0.935 | **timeout** (40 steps, 0 invalid) |
| seed 7, 120k | 0.985 / 0.015 / 0.000 | **success** (7 steps, 0 invalid) |

![Two-robot trajectories](results/two_robot_trajectory.png)

**Required run (failed), greedy positions.** After t = 12, B alternates between the two cells until the cutoff.

| t | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14…40 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | (2,0) | (2,0) | (2,1) | (2,2) | (2,2) | (2,3) | (2,4) | (2,4) | (2,4) | (2,4) | (2,4) | (2,4) | (2,4) | (2,4) | (2,4) |
| B | (2,4) | (2,3) | (1,3) | (2,3) | (1,3) | (0,3) | (0,3) | (1,3) | (2,3) | (2,2) | (2,1) | (1,1) | (0,1) | (0,0) | alternates (0,1), (0,0) |

**Successful 120k run, greedy positions.**

| t | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| A | (2,0) | (2,1) | (2,2) | (2,3) | (2,4) | (2,4) | (2,4) | (2,4) |
| B | (2,4) | (2,4) | (1,4) | (1,3) | (2,3) | (2,2) | (2,1) | (2,0) |

- **(a)** A entered the passage first in both: t = 3 in the required run, t = 2 in the successful one.
- **(b)** Required run: B stepped up from (2,3) to (1,3), twice, and continued to (0,3) while A passed. It later crossed the doorway but never reached (2,0). Successful run: B waited one step, moved to (1,4) then (1,3), and re-entered row 2 once A left (2,3).
- **(c)** No. Both 60k runs ended without a collision and still failed, because B never delivered.
- **(d)** 5³ = 125 joint actions (and 75 one-hot inputs).

**Interpreting the failures.** A reached its goal in all three greedy runs; B did not finish in either 60k run. Possible reasons are that joint success is reached less often during exploration, there are many more state–action pairs than for one robot, and the −10 collision penalty favours cautious behaviour. These experiments do not isolate the cause. The 120k run also stretches the ε schedule, and it is a single seed, so it does not show that 120k steps are reliably enough.

## 8. Evaluation and reflection (Task 8)

### Comparison (greedy, learning disabled, default starts)

| Measure | Q-table, one robot | DQN, one robot | DQN, two robots (required) | DQN, two robots (extra) | DQN, two robots (extra) |
|---|---|---|---|---|---|
| Budget and seed | 1,500 ep, seed 7 | 12k steps, seed 7 | 60k steps, seed 7 | 60k steps, seed 8 | 120k steps, seed 7 |
| Success / collision / timeout | 1 / 0 / 0 | 1 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 1 | 1 / 0 / 0 |
| Steps, if successful | 4 | 4 | – | – | 7 |
| Invalid moves | 0 | 0 | 2 | 0 | 0 |

Each entry is one deterministic rollout, not an estimate over independent trials. One-robot and two-robot returns are not compared because their rewards differ.

