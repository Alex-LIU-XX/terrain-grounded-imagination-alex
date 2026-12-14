"""Summarize policy evaluations (demo and TGI checkpoints) into a markdown table and a bar chart."""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "artifacts", "results")
FAMILIES = ("flat", "stairs", "stairs_inv", "stones", "gaps", "pit", "rough", "blocks")


def main(names_paths):
    data = {n: json.load(open(p)) for n, p in names_paths}
    names = list(data)
    lines = ["| 指标 | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    rows = (("episodes", lambda d: d["overall"]["episodes"]),
            ("success", lambda d: f"{100 * d['overall']['success']:.1f}%"),
            ("survived", lambda d: f"{100 * d['overall']['survived']:.1f}%"),
            ("mean distance (m)", lambda d: f"{d['overall']['mean_dist']:.2f}"),
            ("velocity error (m/s)", lambda d: f"{d['overall']['vel_err']:.3f}"),
            ("mean peak sole force (N)", lambda d: f"{d['overall']['mean_peak_force']:.0f}"),
            ("hard impacts >450 N", lambda d: f"{100 * d['overall']['hard_impact_share']:.0f}%"))
    for label, f in rows:
        lines.append("| " + label + " | " + " | ".join(str(f(data[n])) for n in names) + " |")
    print("\n".join(lines))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(FAMILIES))
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        d = data[n]
        ax[0].bar(x + i * w - 0.4 + w / 2, [100 * d["by_family"].get(f, {}).get("success", 0) for f in FAMILIES], w, label=n)
        ax[1].bar(x + i * w - 0.4 + w / 2, [d["by_family"].get(f, {}).get("vel_err", 0) for f in FAMILIES], w, label=n)
    for a, title in zip(ax, ("success (%)", "velocity error (m/s)")):
        a.set_xticks(x, FAMILIES, rotation=30, ha="right")
        a.set_title(title);
        a.grid(alpha=0.3, axis="y")
    ax[0].legend()
    plt.tight_layout()
    out = os.path.join(RES, "policy_comparison.png")
    plt.savefig(out, dpi=120)
    print("wrote", out)
    open(os.path.join(RES, "policy_table.md"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    pairs = []
    for arg in sys.argv[1:]:
        name, _, path = arg.partition("=")
        pairs.append((name, path))
    main(pairs)
