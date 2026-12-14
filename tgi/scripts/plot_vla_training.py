"""Plot the pi0.5 training curve from a StarVLA training log.

Usage: python tgi/scripts/plot_vla_training.py --log /tmp/train_5k.log --out artifacts/results/vla_training.png
"""

import argparse
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse(log_path, step_offset=0):
    steps, losses, grads, lrs = [], [], [], []
    # the LR key differs per framework (base / qwen_vl_interface / paligemma)
    pat = re.compile(r"Step (\d+) \| action_dit_loss=([-\d.eE]+) grad_norm=([-\d.eE]+).*?learning_rate/[a-z_]+=([-\d.eE]+)")
    for line in open(log_path, errors="ignore"):
        m = pat.search(line)
        if m:
            steps.append(int(m.group(1)) + step_offset)
            losses.append(float(m.group(2)))
            grads.append(float(m.group(3)))
            lrs.append(float(m.group(4)))
    return np.array(steps), np.array(losses), np.array(grads), np.array(lrs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, nargs="+", help="one or more logs (continuations are concatenated)")
    ap.add_argument("--offsets", type=int, nargs="*", default=[], help="per-log step offsets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="pi0.5 on TGI G1 locomotion data")
    args = ap.parse_args()
    parts = [parse(p, args.offsets[i] if i < len(args.offsets) else 0) for i, p in enumerate(args.log)]
    s = np.concatenate([x[0] for x in parts])
    l = np.concatenate([x[1] for x in parts])
    g = np.concatenate([x[2] for x in parts])
    lr = np.concatenate([x[3] for x in parts])
    if len(s) == 0:
        raise SystemExit("no steps parsed")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    w = max(1, len(l) // 200)
    k = np.ones(w) / w
    axes[0].plot(s, l, alpha=0.25, lw=0.6, label="raw")
    axes[0].plot(s[min(w - 1, len(l) - 1):], np.convolve(l, k, mode="valid"), lw=1.8, label=f"moving avg ({w})")
    axes[0].set_xlabel("optimisation step")
    axes[0].set_ylabel("flow-matching loss")
    axes[0].set_title(args.title)
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].plot(s, g, alpha=0.5, lw=0.8, color="tab:orange")
    axes[1].set_xlabel("optimisation step")
    axes[1].set_ylabel("grad norm")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"[INFO] {len(s)} steps, final mean loss {l[-50:].mean():.4f} -> {args.out}")


if __name__ == "__main__":
    main()
