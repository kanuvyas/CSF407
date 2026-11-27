"""Tabular Q-learning for the two-room warehouse (Part I).

Manual test mode (no training):
    python src/q_learning.py --test 2 3 right
Train and show the greedy route:
    python src/q_learning.py
"""
import argparse

import numpy as np

SIZE = 5
OBSTACLES = {(0, 2), (1, 2), (3, 2), (4, 2)}
START, GOAL = (2, 0), (2, 4)
ACTIONS = ["up", "down", "left", "right", "wait"]
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]
GAMMA = 0.95
ALPHA = 0.2
MAX_STEPS = 40


def propose(pos, action):
    """Return (new_position, invalid). An invalid move leaves the robot in place."""
    r, c = pos[0] + MOVES[action][0], pos[1] + MOVES[action][1]
    if not (0 <= r < SIZE and 0 <= c < SIZE) or (r, c) in OBSTACLES:
        return pos, True
    return (r, c), False


class Warehouse:
    """Single-robot environment."""

    def __init__(self, start=START, goal=GOAL, max_steps=MAX_STEPS):
        self.start, self.goal, self.max_steps = start, goal, max_steps
        self.reset()

    def reset(self, pos=None):
        self.pos = self.start if pos is None else pos
        self.t = 0
        return self.pos

    def step(self, action):
        """Return next_state, reward, terminated, truncated, info."""
        self.pos, invalid = propose(self.pos, action)
        self.t += 1
        terminated = self.pos == self.goal
        if terminated:
            reward = 10.0
        elif invalid:
            reward = -1.0
        else:
            reward = -0.1
        truncated = not terminated and self.t >= self.max_steps
        return self.pos, reward, terminated, truncated, {"invalid": int(invalid)}


def state_index(pos):
    return SIZE * pos[0] + pos[1]


def epsilon_greedy(q_values, epsilon, rng):
    """Random action with probability epsilon, else greedy with random tie-breaking."""
    if rng.random() < epsilon:
        return int(rng.integers(len(q_values)))
    best = np.flatnonzero(q_values == np.max(q_values))
    return int(rng.choice(best))


def td_target(reward, next_max, terminated, gamma=GAMMA):
    """Only true termination removes the continuation term."""
    return reward if terminated else reward + gamma * next_max


def q_update(q, s, a, reward, s_next, terminated, alpha=ALPHA, gamma=GAMMA):
    """Update the single entry q[s, a] in place and return the target."""
    y = td_target(reward, np.max(q[s_next]), terminated, gamma)
    q[s, a] += alpha * (y - q[s, a])
    return y


def linear_epsilon(i, decay_length, start=1.0, end=0.05):
    return start + (end - start) * min(i / decay_length, 1.0)


def train(episodes=1500, decay_episodes=1200, seed=7, explore=True):
    rng = np.random.default_rng(seed)
    env = Warehouse()
    q = np.zeros((SIZE * SIZE, len(ACTIONS)))
    log = {k: [] for k in ("return", "success", "timeout", "invalid", "epsilon", "steps")}
    for episode in range(episodes):
        epsilon = linear_epsilon(episode, decay_episodes) if explore else 0.0
        s = state_index(env.reset())
        total, invalid, done = 0.0, 0, False
        while not done:
            a = epsilon_greedy(q[s], epsilon, rng)
            pos, reward, terminated, truncated, info = env.step(a)
            s_next = state_index(pos)  # taken before any reset
            q_update(q, s, a, reward, s_next, terminated)
            s = s_next
            total += reward
            invalid += info["invalid"]
            done = terminated or truncated
        for key, value in zip(log, (total, terminated, truncated, invalid, epsilon, env.t)):
            log[key].append(value)
    return q, log


def rollout(choose_action, start=START):
    """Run one episode without any learning."""
    env = Warehouse()
    pos = env.reset(start)
    path, actions, invalid, total = [pos], [], 0, 0.0
    # A start on the goal is already finished.
    terminated, truncated = pos == env.goal, False
    while not (terminated or truncated):
        a = choose_action(pos)
        pos, reward, terminated, truncated, info = env.step(a)
        path.append(pos)
        actions.append(ACTIONS[a])
        invalid += info["invalid"]
        total += reward
    return {"success": terminated, "timeout": truncated, "steps": env.t,
            "invalid": invalid, "return": total, "path": path, "actions": actions}


def evaluate_greedy(q, start=START):
    """Greedy rollout: epsilon = 0, ties go to the lowest action code, q is not changed."""
    return rollout(lambda pos: int(np.argmax(q[state_index(pos)])), start)


def evaluate_random(episodes=100, seed=7):
    rng = np.random.default_rng(seed)
    return [rollout(lambda pos: int(rng.integers(len(ACTIONS)))) for _ in range(episodes)]


def manual_test(r, c, action):
    """Set the position, take one action and print the outcome."""
    if not (0 <= r < SIZE and 0 <= c < SIZE) or (r, c) in OBSTACLES:
        raise SystemExit(f"({r}, {c}) is not a free cell")
    env = Warehouse()
    env.reset((r, c))
    pos, reward, terminated, truncated, info = env.step(ACTIONS.index(action))
    print(f"({r}, {c}) --{action}--> {pos}  reward={reward}  terminated={terminated}  "
          f"truncated={truncated}  invalid={info['invalid']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", nargs=3, metavar=("ROW", "COL", "ACTION"))
    args = parser.parse_args()
    if args.test:
        manual_test(int(args.test[0]), int(args.test[1]), args.test[2].lower())
    else:
        table, _ = train()
        result = evaluate_greedy(table)
        print("success:", result["success"], "steps:", result["steps"])
        print(" -> ".join(map(str, result["path"])))
