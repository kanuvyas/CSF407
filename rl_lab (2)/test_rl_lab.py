"""Environment, update-rule and loss tests. Run: python -m pytest -v test_rl_lab.py"""
import numpy as np
import pytest
import torch

from dqn import (ReplayBuffer, TwoRobotWarehouse, dqn_loss, encode_pair, encode_single,
                 make_network, td_targets)
from q_learning import ACTIONS, Warehouse, evaluate_greedy, q_update

UP, DOWN, LEFT, RIGHT, WAIT = range(5)


# ------------------------------------------------------------ one robot
@pytest.mark.parametrize("start, action, end, reward, terminal", [
    ((0, 0), "up", (0, 0), -1.0, False),
    ((1, 1), "right", (1, 1), -1.0, False),
    ((2, 1), "right", (2, 2), -0.1, False),
    ((2, 1), "wait", (2, 1), -0.1, False),
    ((2, 3), "right", (2, 4), 10.0, True),
])
def test_single_transitions(start, action, end, reward, terminal):
    env = Warehouse()
    env.reset(start)
    pos, r, terminated, truncated, _ = env.step(ACTIONS.index(action))
    assert (pos, r, terminated, truncated) == (end, reward, terminal, False)


def test_truncation_after_40_steps():
    env = Warehouse()
    env.reset()
    for step in range(1, 41):
        _, _, terminated, truncated, _ = env.step(WAIT)
        assert not terminated
        assert truncated == (step == 40)


def test_goal_on_step_40_is_termination_only():
    env = Warehouse()
    env.reset((2, 3))
    env.t = 39
    _, _, terminated, truncated, _ = env.step(RIGHT)
    assert terminated and not truncated


# ------------------------------------------------------------ tabular update
@pytest.mark.parametrize("reward, terminated, truncated, target, updated", [
    (1.0, False, False, 2.9, 0.9),
    (5.0, True, False, 5.0, 1.32),
    (1.0, False, True, 2.9, 0.9),   # truncation still bootstraps
])
def test_q_update(reward, terminated, truncated, target, updated):
    q = np.zeros((25, 5))
    q[0, 3] = 0.4
    q[1, 2] = 2.0
    before = q.copy()
    # q_update takes only `terminated`; the truncation flag never enters the target
    y = q_update(q, 0, 3, reward, 1, terminated, alpha=0.2, gamma=0.95)
    assert y == pytest.approx(target)
    assert q[0, 3] == pytest.approx(updated)
    before[0, 3] = q[0, 3]
    assert np.array_equal(q, before)  # no other entry changed


def test_greedy_evaluation_does_not_change_table():
    q = np.random.default_rng(0).random((25, 5))
    before = q.copy()
    evaluate_greedy(q)
    assert np.array_equal(q, before)


# ------------------------------------------------------------ DQN
def test_encoding_and_network_shape():
    x = encode_single((2, 3))
    assert x.shape == (25,) and x[13] == 1 and x.sum() == 1
    assert make_network(25, 5)(torch.from_numpy(x)).shape == (5,)
    pair = encode_pair(((2, 0), (2, 4)))
    assert pair.shape == (50,) and list(np.flatnonzero(pair)) == [10, 39]


def constant_net(outputs):
    """Real network whose outputs equal `outputs` for every input."""
    net = make_network(25, 5)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net[-1].bias.copy_(torch.tensor(outputs))
    return net


def test_dqn_targets_loss_and_gradients():
    online = constant_net([0.4, 0.1, 0.2, 0.3, 0.5])
    target = constant_net([2.0, 1.0, 0.0, -1.0, 0.5])
    s = torch.eye(25)[:3]
    a = torch.tensor([0, 3, 4])
    r = torch.tensor([1.0, 5.0, 1.0])
    d = torch.tensor([0.0, 1.0, 0.0])  # non-terminal, terminal, truncated (d = 0)
    y = td_targets(target, r, s, d)
    assert torch.allclose(y, torch.tensor([2.9, 5.0, 2.9]))
    assert not y.requires_grad

    loss = dqn_loss(online, target, (s, a, r, s, d))
    expected = ((0.4 - 2.9) ** 2 + (0.3 - 5.0) ** 2 + (0.5 - 2.9) ** 2) / 3
    assert loss.item() == pytest.approx(expected, rel=1e-6)

    loss.backward()
    assert all(p.grad is None for p in target.parameters())
    grad = online[-1].bias.grad
    assert grad[1] == 0 and grad[2] == 0  # actions never recorded
    assert all(grad[i] != 0 for i in (0, 3, 4))


def test_replay_buffer_wraps():
    buf = ReplayBuffer(3, 25)
    for i in range(5):
        buf.add(encode_single((0, 0)), i, 0.0, encode_single((0, 0)), False)
    assert buf.size == 3 and sorted(buf.a.tolist()) == [2, 3, 4]


# ------------------------------------------------------------ two robots
@pytest.mark.parametrize("old, a_a, a_b, new, reward, kind", [
    (((2, 1), (2, 3)), RIGHT, LEFT, ((2, 1), (2, 3)), -10.0, "same-cell"),
    (((2, 1), (2, 2)), RIGHT, LEFT, ((2, 1), (2, 2)), -10.0, "swap"),
    (((2, 1), (2, 2)), RIGHT, RIGHT, ((2, 2), (2, 3)), -0.1, None),
    (((2, 1), (2, 2)), UP, WAIT, ((1, 1), (2, 2)), -0.1, None),
    (((2, 1), (2, 2)), RIGHT, WAIT, ((2, 1), (2, 2)), -10.0, "same-cell"),
])
def test_two_robot_moves(old, a_a, a_b, new, reward, kind):
    env = TwoRobotWarehouse()
    env.reset(old)
    pos, r, terminated, truncated, info = env.step(5 * a_a + a_b)
    assert pos == new and r == pytest.approx(reward) and info["kind"] == kind
    assert terminated == (kind is not None) and not truncated


def test_arrived_robot_stays_and_is_rewarded_once():
    env = TwoRobotWarehouse()
    env.reset(((2, 3), (4, 0)))
    pos, r, terminated, _, info = env.step(5 * RIGHT + WAIT)
    assert pos[0] == (2, 4) and r == pytest.approx(4.9) and info["arrivals"] == 1
    for action in (LEFT, UP, DOWN, RIGHT, WAIT):
        pos, r, terminated, _, info = env.step(5 * action + WAIT)
        assert pos[0] == (2, 4) and r == pytest.approx(-0.1)
        assert info["arrivals"] == 0 and info["invalid"] == 0 and not terminated


def test_both_arrive():
    env = TwoRobotWarehouse()
    env.reset(((2, 3), (1, 0)))
    _, r, terminated, _, info = env.step(5 * RIGHT + DOWN)
    assert terminated and info["success"] and r == pytest.approx(14.9)


def test_last_arrival():
    env = TwoRobotWarehouse()
    env.reset(((2, 4), (2, 1)))
    _, r, terminated, _, info = env.step(5 * WAIT + LEFT)
    assert terminated and info["success"] and r == pytest.approx(9.9)


def test_invalid_moves_are_counted_per_robot():
    env = TwoRobotWarehouse()
    env.reset(((0, 0), (4, 4)))
    _, r, _, _, info = env.step(5 * UP + DOWN)
    assert info["invalid"] == 2 and r == pytest.approx(-2.1)


def test_collision_with_arrived_robot():
    env = TwoRobotWarehouse()
    env.reset(((2, 4), (1, 4)))
    pos, r, terminated, _, info = env.step(5 * WAIT + DOWN)
    assert terminated and info["collision"] and r == -10.0 and pos == ((2, 4), (1, 4))


def test_two_robot_truncation():
    env = TwoRobotWarehouse()
    env.reset()
    for step in range(1, 41):
        _, _, terminated, truncated, _ = env.step(5 * WAIT + WAIT)
        assert not terminated and truncated == (step == 40)


def test_hand_designed_route_is_valid():
    """Checks the Task 7 design sketch only; the learner never sees this route."""
    a = [RIGHT] * 4 + [WAIT] * 4
    b = [UP, WAIT, WAIT, LEFT, DOWN, LEFT, LEFT, LEFT]
    env = TwoRobotWarehouse()
    env.reset()
    for a_a, a_b in zip(a, b):
        _, _, terminated, _, info = env.step(5 * a_a + a_b)
        assert not info["collision"] and info["invalid"] == 0
    assert info["success"] and env.t == 8
