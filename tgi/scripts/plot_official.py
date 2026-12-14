"""Plot the official Isaac Lab/Newton training log (tgi/logs/official/train_log.csv)."""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plots import read_csv  # noqa: E402


def main(log_dir=os.path.join(ROOT, "tgi", "logs", "official")):
    d = read_csv(os.path.join(log_dir, "train_log.csv"))
    if d is None or len(d["iteration"]) < 2:
        print("no data yet")
        return
    it = d["iteration"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    ax[0, 0].plot(it, d["wm_loss"])
    ax[0, 0].set_yscale("log"); ax[0, 0].set_title("world-model loss"); ax[0, 0].grid(alpha=.3)
    ax[0, 1].plot(it, d["wm_err8"], label="8-step state error")
    ax[0, 1].plot(it, d["contact_acc"], label="contact accuracy")
    ax[0, 1].set_ylim(0, 1.05); ax[0, 1].legend(); ax[0, 1].grid(alpha=.3); ax[0, 1].set_title("world model")
    ax[0, 2].plot(it, d["vel_err"], label="velocity error (m/s)")
    ax[0, 2].plot(it, d["terrain_level"], label="mean terrain level")
    ax[0, 2].legend(); ax[0, 2].grid(alpha=.3); ax[0, 2].set_title("collection")
    ax[1, 0].plot(it, d["pi_loss"], label="policy loss (-J)")
    ax[1, 0].plot(it, d["imag_rew"], label="imagined reward")
    ax[1, 0].legend(); ax[1, 0].grid(alpha=.3); ax[1, 0].set_title("imagination")
    ax[1, 1].plot(it, d["imag_survival"], label="imagined survival")
    ax[1, 1].plot(it, d["term_frac"], label="termination share")
    ax[1, 1].legend(); ax[1, 1].grid(alpha=.3)
    ax[1, 2].plot(it, d["it_per_s"])
    ax[1, 2].set_title("iterations/s"); ax[1, 2].grid(alpha=.3)
    for a in ax.ravel():
        a.set_xlabel("iteration")
    plt.tight_layout()
    out = os.path.join(ROOT, "artifacts", "results", "official_training.png")
    plt.savefig(out, dpi=120)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "tgi", "logs", "official"))
