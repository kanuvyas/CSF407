# Prompts and corrections


### Task 3: tabular Q-learning
- 5×5 grid, obstacles {(0,2), (1,2), (3,2), (4,2)}, start (2,0), goal (2,4).
- Actions up, down, left, right, wait; invalid moves stay in place.
- Rewards +10 / −1 / −0.1, mutually exclusive.
- Separate environment, action selection, update, training and evaluation functions.
- α = 0.2, γ = 0.95, zero table, seed 7, 1,500 episodes, ε 1 → 0.05 over 1,200.
- 40-step truncation; bootstrap at truncation but not at termination.
- Manual test mode; no path search or RL library.

### Task 6: DQN
- Same environment; 25 → 64 → 64 → 5, ReLU hidden layers, linear output.
- Replay 20,000, batch 64, 500 warm-up steps, update every 4, target copy every 250 updates.
- Adam 0.001, mean squared TD error, detached targets.
- 12,000 steps, seed 7, ε 1 → 0.05 over 80%.
- Loss test with non-terminal, terminal and truncated transitions.

### Task 7: two robots
- State (p_A, p_B), 50 inputs, 25 joint actions j = 5·a_A + a_B.
- Simultaneous moves, same-cell and swap collisions, team reward, arrived robots stay.
- 60,000 steps, seed 7; no planner or action filter.

## Corrections

Kept truncation as a rollout stop only; the replay record masks bootstrapping only for terminated=True.
Made two-robot movement simultaneous and checked both equal destinations and swaps; following a vacated cell remains legal.
Counted goal arrivals once and kept a robot at its goal as an occupant.
Added deterministic greedy tie-breaking and separate evaluation routines with no learning updates.
Tested expected transition/reward and synthetic TD-target cases before running the training budgets.
