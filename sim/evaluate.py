"""Compare the learned policy with the hand-coded baseline.

Protocol (same as the planned bench test): source at -60..+60 deg in 15 deg
steps, N trials each, on three test plumes: puff (steady, easy), filament
(thin, meandering, bursty) and gusty (stronger meander, long gaps).

    python evaluate.py --policy runs/policy_mem.zip --trials 10
Writes results/eval.csv and results/eval.png
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from nosebot.baseline import DifferentialBaseline
from nosebot.env import CONTROL_DT, NoseBotEnv

ANGLES = range(-60, 61, 15)
TOL_DEG = 15.0
PLUMES = ("puff", "filament", "gusty")


def run_episode(env, controller, seed):
    obs, _ = env.reset(seed=seed)
    if hasattr(controller, "reset"):
        controller.reset()
    err, done = [], False
    while not done:
        action, _ = controller.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(action)
        err.append(abs(info["error_deg"]))
        done = term or trunc
    err = np.array(err)
    final = err[-int(5 / CONTROL_DT):].mean()                 # mean error over the last 5 s
    outside = np.nonzero(err > TOL_DEG)[0]
    settle = (outside[-1] + 1) * CONTROL_DT if len(outside) else 0.0
    converged = settle < len(err) * CONTROL_DT - 5.0          # inside tolerance for the last 5 s
    return final, (settle if converged else np.nan)


def evaluate(controllers, trials):
    rows = []
    for plume in PLUMES:
        for angle in ANGLES:
            env = NoseBotEnv(plume=plume, fixed={"source_angle": float(angle)})
            for name, ctrl in controllers.items():
                for k in range(trials):
                    final, settle = run_episode(env, ctrl, seed=10_000 + 100 * (angle + 60) + k)
                    rows.append(dict(plume=plume, angle=angle, controller=name, trial=k,
                                     final_err_deg=final, settle_s=settle))
    return rows


def summarise(rows):
    print(f"{'plume':9s}{'controller':10s}{'mean err':>9s}{'median':>8s}{'within 15deg':>14s}{'settle s':>10s}")
    for plume in PLUMES:
        for name in sorted({r["controller"] for r in rows}):
            sel = [r for r in rows if r["plume"] == plume and r["controller"] == name]
            e = np.array([r["final_err_deg"] for r in sel])
            s = np.array([r["settle_s"] for r in sel])
            ok = ~np.isnan(s)
            settle = f"{np.median(s[ok]):10.1f}" if ok.any() else f"{'-':>10s}"
            print(f"{plume:9s}{name:10s}{e.mean():9.1f}{np.median(e):8.1f}{100 * ok.mean():13.0f}%{settle}")


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = sorted({r["controller"] for r in rows})
    fig, axes = plt.subplots(1, len(PLUMES), figsize=(14, 3.8), sharey=True)
    for ax, plume in zip(axes, PLUMES):
        for name in names:
            mean = [np.mean([r["final_err_deg"] for r in rows
                             if r["plume"] == plume and r["controller"] == name and r["angle"] == a])
                    for a in ANGLES]
            ax.plot(list(ANGLES), mean, marker="o", label=name)
        ax.set_title(f"{plume} plume")
        ax.set_xlabel("source angle [deg]")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean final error [deg]")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="runs/policy_mem.zip")
    p.add_argument("--trials", type=int, default=10)
    args = p.parse_args()

    controllers = {"baseline": DifferentialBaseline()}
    if Path(args.policy).exists():
        from stable_baselines3 import PPO
        controllers["learned"] = PPO.load(args.policy, device="cpu")
    else:
        print("no policy at", args.policy, "- evaluating the baseline only")

    rows = evaluate(controllers, args.trials)
    Path("results").mkdir(exist_ok=True)
    with open("results/eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    summarise(rows)
    plot(rows, "results/eval.png")
    print("wrote results/eval.csv and results/eval.png")
