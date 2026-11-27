"""Run every experiment, then write results/run_output.txt and the four figures.

    python src/run_lab.py
"""
import contextlib
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle

import dqn
import q_learning as ql

BLUE, ORANGE = "#0072B2", "#D55E00"
WINDOW = 50
RESULTS = Path(__file__).resolve().parent.parent / "results"
TWO_RUNS = [(7, 60_000), (8, 60_000), (7, 120_000)]  # first entry is the required run
ALT_SINGLE = (0, 0)
ALT_PAIR = ((0, 0), (4, 4))


def moving_average(values, window=WINDOW):
    return np.convolve(np.asarray(values, float), np.ones(window) / window, mode="valid")


def training_plot(log, filename, title):
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    series = [("return", "Return"), ("success", "Success fraction")]
    for ax, (key, label) in zip(axes, series):
        avg = moving_average(log[key])
        ax.plot(np.arange(WINDOW, WINDOW + len(avg)), avg, color=BLUE)
        ax.set_ylabel(label)
    axes[2].plot(np.arange(1, len(log["epsilon"]) + 1), log["epsilon"], color=ORANGE)
    axes[2].set_ylabel("Epsilon")
    axes[2].set_xlabel("Training episode")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].set_title(f"{title} ({WINDOW}-episode moving average)")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def draw_grid(ax):
    for r in range(ql.SIZE):
        for c in range(ql.SIZE):
            colour = "#9a9a9a" if (r, c) in ql.OBSTACLES else "white"
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fc=colour, ec="black", lw=0.8))
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(4.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")


def draw_path(ax, path, colour):
    for (r0, c0), (r1, c1) in zip(path, path[1:]):
        if (r0, c0) != (r1, c1):
            ax.annotate("", xy=(c1, r1), xytext=(c0, r0),
                        arrowprops=dict(arrowstyle="->", color=colour, lw=1.8))
    times = {}
    for t, cell in enumerate(path):
        times.setdefault(cell, []).append(t)
    for (r, c), ts in times.items():
        shown = ts if len(ts) <= 3 else [ts[0], "…", ts[-1]]
        ax.text(c, r + 0.27, "t=" + ",".join(map(str, shown)), ha="center", va="center",
                fontsize=7, color=colour, bbox=dict(fc="white", ec="none", pad=0.5))
    for cell, marker in ((path[0], "o"), (path[-1], "s")):
        ax.plot(cell[1], cell[0] - 0.22, marker, color=colour, ms=7)


def single_plot(result, filename):
    fig, ax = plt.subplots(figsize=(5, 5))
    draw_grid(ax)
    draw_path(ax, result["path"], BLUE)
    ax.text(-0.32, 1.72, "S", ha="center", fontsize=13)
    ax.text(3.68, 1.72, "G", ha="center", fontsize=13)
    ax.set_title(f"Greedy Q-policy: {result['steps']} steps\ncircle = start, square = end")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def outcome(res):
    if res["success"]:
        return "success"
    if res["collision"]:
        return f"{res['kind']} collision"
    return "timeout"


def two_robot_plot(runs, filename):
    fig, axes = plt.subplots(len(runs), 2, figsize=(9, 4.4 * len(runs)), squeeze=False)
    for row, ((seed, budget), res) in zip(axes, runs):
        for ax, name, colour in zip(row, "AB", (BLUE, ORANGE)):
            draw_grid(ax)
            draw_path(ax, [x[name] for x in res["rows"]], colour)
            ax.set_title(f"Robot {name} | seed {seed}, {budget:,} steps\n"
                         f"{outcome(res)} at t={res['steps']}")
    fig.suptitle("Greedy two-robot trajectories (equal t = same instant)\n"
                 "circle = start, square = end", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(filename, dpi=130)
    plt.close(fig)


def describe_single(name, res):
    print(f"{name}: success={res['success']} timeout={res['timeout']} steps={res['steps']} "
          f"invalid={res['invalid']} return={res['return']:.2f}")
    print("  path:", " -> ".join(map(str, res["path"])))


def describe_two(name, res):
    print(f"{name}: {outcome(res)} | success={res['success']} collision={res['collision']} "
          f"timeout={res['timeout']} steps={res['steps']} invalid={res['invalid']} "
          f"return={res['return']:.2f}")
    print(f"  {'t':>2}  {'A':8} {'B':8} {'aA':6} {'aB':6} reward")
    for x in res["rows"]:
        print(f"  {x['t']:>2}  {str(x['A']):8} {str(x['B']):8} {x['aA']:6} {x['aB']:6} "
              f"{x['reward']:+.1f}")


def training_summary(log, last):
    print(f"  episodes={len(log['return'])}; last {last} training episodes: "
          f"mean return={np.mean(log['return'][-last:]):.3f}, "
          f"success={np.mean(log['success'][-last:]):.3f}, "
          f"timeout={np.mean(log['timeout'][-last:]):.3f}"
          + (f", collision={np.mean(log['collision'][-last:]):.3f}" if "collision" in log else ""))
    print(f"  all training: successes={int(np.sum(log['success']))}, "
          f"timeouts={int(np.sum(log['timeout']))}, invalid moves={int(np.sum(log['invalid']))}")


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, "
          f"Matplotlib {matplotlib.__version__}, PyTorch {torch.__version__} (CPU, 1 thread)")

    print("\n=== Part I: tabular Q-learning (seed 7, 1500 episodes) ===")
    q, qlog = ql.train()
    training_summary(qlog, 100)
    q_res = ql.evaluate_greedy(q)
    describe_single("Greedy Q, start (2,0)", q_res)
    describe_single("Greedy Q, start (0,0)", ql.evaluate_greedy(q, ALT_SINGLE))
    rand = ql.evaluate_random(100, seed=7)
    ok = [x["steps"] for x in rand if x["success"]]
    print(f"Random policy, 100 episodes (seed 7): success={len(ok) / 100:.2f} "
          f"timeout={np.mean([x['timeout'] for x in rand]):.2f} "
          f"mean steps if successful={np.mean(ok) if ok else float('nan'):.2f} "
          f"invalid total={sum(x['invalid'] for x in rand)} "
          f"mean per episode={np.mean([x['invalid'] for x in rand]):.2f}")
    training_plot(qlog, RESULTS / "q_learning_training.png", "Tabular Q-learning")
    single_plot(q_res, RESULTS / "q_greedy_trajectory.png")

    print("\n=== Optional: exploration study (1500 episodes each) ===")
    for seed in (7, 8, 9):
        for explore in (True, False):
            table, log = ql.train(seed=seed, explore=explore)
            res = ql.evaluate_greedy(table)
            first = log["success"].index(True) + 1 if any(log["success"]) else None
            print(f"seed={seed} {'eps-greedy ' if explore else 'no explore '} "
                  f"first success episode={first} train successes={sum(log['success'])} "
                  f"train invalid={sum(log['invalid'])} greedy success={res['success']} "
                  f"steps={res['steps']} greedy from (0,0)="
                  f"{ql.evaluate_greedy(table, ALT_SINGLE)['success']}")

    print("\n=== Part II: one-robot DQN (seed 7, 12000 steps) ===")
    net, log = dqn.train_single()
    training_summary(log, 100)
    print(f"  optimizer updates={log['updates']}, mean loss over last 100 updates="
          f"{np.mean(log['loss'][-100:]):.5f}")
    table = dqn.q_table_from_net(net)
    describe_single("Greedy DQN, start (2,0)", ql.evaluate_greedy(table))
    describe_single("Greedy DQN, start (0,0)", ql.evaluate_greedy(table, ALT_SINGLE))
    training_plot(log, RESULTS / "dqn_training.png", "One-robot DQN")
    print("  Q-values at (2,0) [up, down, left, right, wait]")
    print("    table:", np.round(q[10], 3), "\n    DQN:  ", np.round(table[10], 3))

    print("\n=== Part III: two-robot DQN ===")
    plotted = []
    for seed, budget in TWO_RUNS:
        print(f"\n--- seed {seed}, {budget} environment steps ---")
        net, log = dqn.train_two(seed, budget)
        training_summary(log, 200)
        print(f"  optimizer updates={log['updates']}")
        res = dqn.evaluate_two(net)
        describe_two("Greedy, default starts", res)
        describe_two("Greedy, A=(0,0) B=(4,4)", dqn.evaluate_two(net, ALT_PAIR))
        plotted.append(((seed, budget), res))
    two_robot_plot(plotted, RESULTS / "two_robot_trajectory.png")


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    log = RESULTS / "run_output.txt"
    with log.open("w") as f, contextlib.redirect_stdout(f):
        main()
    print(log.read_text())
