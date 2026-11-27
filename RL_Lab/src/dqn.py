"""DQN for one robot (Part II) and a joint controller for two robots (Part III).

    python src/dqn.py single
    python src/dqn.py two
"""
import argparse
import copy

import numpy as np
import torch
from torch import nn

from q_learning import (ACTIONS, GAMMA, GOAL, MAX_STEPS, SIZE, START, Warehouse,
                        epsilon_greedy, linear_epsilon, propose, state_index)

N_CELLS = SIZE * SIZE
N_ACTIONS = len(ACTIONS)
STARTS2 = ((2, 0), (2, 4))
GOALS2 = ((2, 4), (2, 0))


# ---------------------------------------------------------------- two robots
class TwoRobotWarehouse:
    """Joint environment: state (pA, pB), joint action j = 5*aA + aB."""

    def __init__(self, starts=STARTS2, goals=GOALS2, max_steps=MAX_STEPS):
        self.starts, self.goals, self.max_steps = starts, goals, max_steps
        self.reset()

    def reset(self, positions=None):
        self.pos = tuple(self.starts if positions is None else positions)
        self.t = 0
        return self.pos

    def step(self, joint_action):
        """Move both robots simultaneously from the same old state."""
        old = self.pos
        at_goal = [old[i] == self.goals[i] for i in range(2)]
        new, invalid = [], 0
        for i, action in enumerate(divmod(joint_action, N_ACTIONS)):
            if at_goal[i]:  # an arrived robot stays, whatever it requests
                new.append(old[i])
                continue
            cell, bad = propose(old[i], action)
            new.append(cell)
            invalid += int(bad)
        same_cell = new[0] == new[1]
        swap = new[0] == old[1] and new[1] == old[0]
        collision = same_cell or swap
        self.t += 1
        if collision:
            reward, terminated, arrivals = -10.0, True, 0  # old positions are kept
        else:
            self.pos = tuple(new)
            arrivals = sum(not at_goal[i] and new[i] == self.goals[i] for i in range(2))
            both = all(new[i] == self.goals[i] for i in range(2))
            reward = -0.1 - invalid + 5 * arrivals + 5 * both
            terminated = both
        truncated = not terminated and self.t >= self.max_steps
        info = {"invalid": invalid, "collision": collision,
                "kind": "same-cell" if same_cell else "swap" if swap else None,
                "success": terminated and not collision, "arrivals": arrivals}
        return self.pos, reward, terminated, truncated, info


# ---------------------------------------------------------------- DQN
def encode_single(pos):
    x = np.zeros(N_CELLS, dtype=np.float32)
    x[state_index(pos)] = 1.0
    return x


def encode_pair(positions):
    return np.concatenate([encode_single(p) for p in positions])


def make_network(n_inputs, n_outputs):
    return nn.Sequential(nn.Linear(n_inputs, 64), nn.ReLU(),
                         nn.Linear(64, 64), nn.ReLU(),
                         nn.Linear(64, n_outputs))  # linear outputs: Q-values


class ReplayBuffer:
    """Fixed-size ring buffer of (s, a, r, s', terminated)."""

    def __init__(self, capacity, n_inputs):
        self.s = np.zeros((capacity, n_inputs), dtype=np.float32)
        self.s2 = np.zeros((capacity, n_inputs), dtype=np.float32)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.d = np.zeros(capacity, dtype=np.float32)
        self.capacity, self.size, self.next = capacity, 0, 0

    def add(self, s, a, r, s2, terminated):
        i = self.next
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i] = s, a, r, s2, terminated
        self.next = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        idx = rng.choice(self.size, batch_size, replace=False)
        arrays = (self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx])
        return tuple(torch.from_numpy(x) for x in arrays)


def td_targets(target_net, r, s2, d, gamma=GAMMA):
    """y = r + gamma * (1 - d) * max_a' Q_target(s', a'), with no gradient."""
    with torch.no_grad():
        return r + gamma * (1.0 - d) * target_net(s2).max(dim=1).values


def dqn_loss(online, target_net, batch, gamma=GAMMA):
    s, a, r, s2, d = batch
    # gather selects the output belonging to the recorded action
    q_taken = online(s).gather(1, a.unsqueeze(1)).squeeze(1)
    return nn.functional.mse_loss(q_taken, td_targets(target_net, r, s2, d, gamma))


def train_dqn(env, encode, n_actions, total_steps, seed=7, capacity=20_000,
              batch_size=64, warmup=500, update_every=4, sync_every=250, lr=1e-3):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    n_inputs = len(encode(env.reset()))
    online = make_network(n_inputs, n_actions)
    target_net = copy.deepcopy(online).requires_grad_(False)
    optimizer = torch.optim.Adam(online.parameters(), lr=lr)
    buffer = ReplayBuffer(capacity, n_inputs)
    log = {k: [] for k in ("return", "success", "collision", "timeout", "invalid",
                           "epsilon", "steps", "end_step")}
    losses, updates = [], 0
    s = encode(env.reset())
    total, invalid = 0.0, 0
    for step in range(1, total_steps + 1):
        epsilon = linear_epsilon(step - 1, 0.8 * total_steps)
        with torch.no_grad():
            q_values = online(torch.from_numpy(s)).numpy()
        a = epsilon_greedy(q_values, epsilon, rng)
        state, reward, terminated, truncated, info = env.step(a)
        s2 = encode(state)  # next state from before any reset
        buffer.add(s, a, reward, s2, terminated)  # truncation is not stored as done
        s = s2
        total += reward
        invalid += info["invalid"]

        # learning starts after the warm-up steps have been collected
        if step > warmup and step % update_every == 0:
            loss = dqn_loss(online, target_net, buffer.sample(batch_size, rng))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            updates += 1
            losses.append(loss.item())
            if updates % sync_every == 0:
                target_net.load_state_dict(online.state_dict())

        if terminated or truncated:
            row = (total, info.get("success", terminated), info.get("collision", False),
                   truncated, invalid, epsilon, env.t, step)
            for key, value in zip(log, row):
                log[key].append(value)
            s = encode(env.reset())
            total, invalid = 0.0, 0
    log["loss"], log["updates"] = losses, updates
    return online, log


def greedy_action(net, x):
    with torch.no_grad():
        return int(torch.argmax(net(torch.from_numpy(x))))


def q_table_from_net(net):
    with torch.no_grad():
        return net(torch.eye(N_CELLS)).numpy()


def train_single(seed=7, total_steps=12_000):
    return train_dqn(Warehouse(), encode_single, N_ACTIONS, total_steps, seed)


def train_two(seed=7, total_steps=60_000):
    return train_dqn(TwoRobotWarehouse(), encode_pair, N_ACTIONS ** 2, total_steps, seed)


def evaluate_two(net, starts=STARTS2):
    """One greedy rollout of the joint policy: no exploration, updates or filtering."""
    env = TwoRobotWarehouse()
    state = env.reset(starts)
    rows = [{"t": 0, "A": state[0], "B": state[1], "aA": "-", "aB": "-", "reward": 0.0}]
    invalid, total = 0, 0.0
    terminated = truncated = False
    info = {"success": False, "collision": False, "kind": None}
    while not (terminated or truncated):
        j = greedy_action(net, encode_pair(state))
        a_a, a_b = divmod(j, N_ACTIONS)
        state, reward, terminated, truncated, info = env.step(j)
        invalid += info["invalid"]
        total += reward
        rows.append({"t": env.t, "A": state[0], "B": state[1], "aA": ACTIONS[a_a],
                     "aB": ACTIONS[a_b], "reward": reward})
    return {"success": info["success"], "collision": info["collision"],
            "kind": info["kind"], "timeout": truncated, "steps": env.t,
            "invalid": invalid, "return": total, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["single", "two"])
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.mode == "single":
        from q_learning import evaluate_greedy
        network, _ = train_single(args.seed)
        print(evaluate_greedy(q_table_from_net(network), START))
    else:
        network, _ = train_two(args.seed)
        print(evaluate_two(network))
