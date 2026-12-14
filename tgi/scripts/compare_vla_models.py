"""Compare the pi0.5 and QwenGR00T runs on the TGI G1 locomotion dataset.

Reads the training logs and the offline-evaluation JSONs and writes
  * ``artifacts/results/vla_model_comparison.png`` - loss curves + action-error bars
  * ``artifacts/results/vla_model_comparison.json`` - the numbers in one place

Usage:
  python tgi/scripts/compare_vla_models.py \
      --pi05-log /tmp/train_5k.log /tmp/train_cont.log --pi05-offsets 0 2000 \
      --pi05-eval artifacts/results/vla_offline_eval.json \
      --gr00t-log /tmp/train_gr00t.log --gr00t-eval artifacts/results/vla_offline_eval_gr00t.json
"""

import argparse
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_logs(paths, offsets):
    steps, losses = [], []
    pat = re.compile(r"Step (\d+) \| action_dit_loss=([-\d.eE]+)")
    for i, p in enumerate(paths):
        off = offsets[i] if i < len(offsets) else 0
        for line in open(p, errors="ignore"):
            m = pat.search(line)
            if m:
                steps.append(int(m.group(1)) + off)
                losses.append(float(m.group(2)))
    order = np.argsort(steps)
    return np.array(steps)[order], np.array(losses)[order]


def smooth(x, w):
    if w <= 1 or len(x) < w:
        return x
    k = np.ones(w) / w
    return np.convolve(x, k, mode="valid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pi05-log", nargs="+", required=True)
    ap.add_argument("--pi05-offsets", type=int, nargs="*", default=[])
    ap.add_argument("--pi05-eval", required=True)
    ap.add_argument("--gr00t-log", nargs="+", required=True)
    ap.add_argument("--gr00t-offsets", type=int, nargs="*", default=[])
    ap.add_argument("--gr00t-eval", required=True)
    ap.add_argument("--out", default="artifacts/results/vla_model_comparison.png")
    args = ap.parse_args()

    s1, l1 = parse_logs(args.pi05_log, args.pi05_offsets)
    s2, l2 = parse_logs(args.gr00t_log, args.gr00t_offsets)
    e1 = json.load(open(args.pi05_eval))
    e2 = json.load(open(args.gr00t_eval))

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for s, l, label, color in ((s1, l1, "pi0.5 (3.6B, pretrained action expert)", "tab:blue"),
                               (s2, l2, "QwenGR00T (2B VLM + GR00T head)", "tab:orange")):
        w = max(1, len(l) // 150)
        axes[0].plot(s[w - 1:], smooth(l, w), lw=1.6, color=color, label=label)
    axes[0].set_xlabel("optimisation step")
    axes[0].set_ylabel("flow-matching loss (moving avg)")
    axes[0].set_title("training loss on TGI G1 locomotion data")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[0].set_ylim(0, 1.2)

    names = ["pi0.5", "QwenGR00T", "keep pose", "zero action"]
    vals = [e1["model_l1"], e2["model_l1"], e1["hold_baseline_l1"], e1["zero_baseline_l1"]]
    colors = ["tab:blue", "tab:orange", "gray", "lightgray"]
    bars = axes[1].bar(names, vals, color=colors)
    for b, v in zip(bars, vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", fontsize=8)
    axes[1].set_ylabel("action L1 (normalised)")
    axes[1].set_title("offline action error (lower is better)")
    axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(args.out, dpi=140)

    summary = dict(
        pi05=dict(steps=int(s1[-1]), final_loss=float(np.mean(l1[-50:])), **{k: e1[k] for k in
                   ("model_l1", "hold_baseline_l1", "zero_baseline_l1", "improvement_over_hold", "first_step_l1")}),
        qwengr00t=dict(steps=int(s2[-1]), final_loss=float(np.mean(l2[-50:])), **{k: e2[k] for k in
                   ("model_l1", "hold_baseline_l1", "zero_baseline_l1", "improvement_over_hold", "first_step_l1")}),
    )
    with open(args.out.replace(".png", ".json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
