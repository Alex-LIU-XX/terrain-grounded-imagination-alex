"""Plots and markdown tables for the reproduction report (run from the repository root)."""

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


COLUMNS = ("iteration,wall_h,sim_steps,wm_loss,wm_err8,contact_acc,fpm_loss,pi_loss,v_loss,imag_rew,pi_gradnorm,"
           "imag_survival,sim_rew,vel_err,ep_len,ep_rew,term_frac,terrain_level,it_per_s,lr").split(",")


def read_csv(path):
    lines = [r for r in open(path).read().strip().split("\n") if r]
    if not lines:
        return None
    has_header = not lines[0].lstrip("-")[0].isdigit()
    head = lines[0].split(",") if has_header else COLUMNS  # the logger omits the header on resume
    rows = lines[1:] if has_header else lines
    if not rows:
        return None
    data = {k: [] for k in head}
    for r in rows:
        for k, v in zip(head, r.split(",")):
            data[k].append(float(v))
    return {k: np.array(v) for k, v in data.items()}


def plot_training(log_dir: str, out: str):
    d = read_csv(os.path.join(log_dir, "train_log.csv"))
    if d is None or len(d["iteration"]) < 2:
        return
    it = d["iteration"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    ax[0, 0].plot(it, d["wm_loss"], label="total")
    ax[0, 0].set_title("world model loss"); ax[0, 0].set_yscale("log"); ax[0, 0].grid(alpha=.3)
    ax[0, 1].plot(it, d["wm_err8"], label="8-step state error (normalized)")
    ax[0, 1].plot(it, d["contact_acc"], label="contact accuracy")
    ax[0, 1].legend(); ax[0, 1].grid(alpha=.3); ax[0, 1].set_title("world model")
    ax[0, 2].plot(it, d["vel_err"], label="sim velocity error (m/s)")
    ax[0, 2].plot(it, d["terrain_level"], label="mean terrain level")
    ax[0, 2].legend(); ax[0, 2].grid(alpha=.3); ax[0, 2].set_title("collection")
    ax[1, 0].plot(it, d["pi_loss"], label="policy objective")
    ax[1, 0].plot(it, d["imag_rew"], label="imagined reward")
    ax[1, 0].legend(); ax[1, 0].grid(alpha=.3); ax[1, 0].set_title("imagination")
    ax[1, 1].plot(it, d["imag_survival"], label="imagined survival")
    ax[1, 1].plot(it, d["term_frac"], label="termination share")
    ax[1, 1].legend(); ax[1, 1].grid(alpha=.3)
    ax[1, 2].plot(it, d["it_per_s"], label="iterations/s")
    ax[1, 2].grid(alpha=.3); ax[1, 2].set_title("speed")
    for a in ax.ravel():
        a.set_xlabel("iteration")
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    print("wrote", out)


def parse_extras(path: str):
    """Force errors and imagined/simulated impacts from a training stdout."""
    import re

    it, cur, rows = None, None, []
    for line in open(path, errors="ignore"):
        m = re.match(r"it (\d+) \|", line)
        if m:
            it = int(m.group(1))
            continue
        for key in ("f_err N", "fz_err N", "impact sim", "impact wm"):
            if line.strip().startswith(key) and it is not None:
                rows.append((it, key, float(line.split()[-1])))
    return rows


def plot_extras(path: str, out: str):
    rows = parse_extras(path)
    if not rows:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    keys = ("f_err N", "fz_err N", "impact sim", "impact wm")
    for k in keys:
        pts = [(i, v) for i, kk, v in rows if kk == k]
        if pts:
            ax[0].plot(*zip(*pts), label=k)
    ax[0].set_xlabel("iteration"); ax[0].legend(); ax[0].grid(alpha=.3); ax[0].set_title("contact/force model")
    sim = [(i, v) for i, k, v in rows if k == "impact sim"]
    wm = [(i, v) for i, k, v in rows if k == "impact wm"]
    if sim and wm:
        ax[1].plot([v for _, v in sim], [v for _, v in wm], "o-")
        ax[1].set_xlabel("impact in simulation (x100 N)"); ax[1].set_ylabel("impact predicted by the world model")
        ax[1].set_title("impact correlation"); ax[1].grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    print("wrote", out)


def plot_wm_eval(path: str, out: str):
    d = json.load(open(path))
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    for name, color in (("full", "C0"), ("no_terrain", "C1")):
        if name not in d:
            continue
        rows = d[name]
        h = [r["h"] for r in rows]
        for i, key in enumerate(("pos_m", "rot_rad", "contact_acc", "force_err_N")):
            a = ax[i]
            a.plot(h, [r[key] for r in rows], "o-", color=color, label=name)
            a.set_title(key); a.set_xlabel("imagined step"); a.grid(alpha=.3); a.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    print("wrote", out)


def policy_table(paths: dict[str, str]):
    """Markdown table of policy success by terrain family."""
    names = list(paths)
    data = {n: json.load(open(p)) for n, p in paths.items()}
    lines = ["| terrain | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for fam in FAMILIES:
        row = [fam]
        for n in names:
            v = data[n]["by_family"].get(fam)
            row.append(f"{v['success'] * 100:.0f}% ({v['episodes']})" if v else "-")
        lines.append("| " + " | ".join(row) + " |")
    row = ["**overall**"] + [f"{data[n]['overall']['success'] * 100:.1f}% ({data[n]['overall']['episodes']})" for n in names]
    lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def sim2sim_table(path: str):
    d = json.load(open(path))["summary"]
    lines = ["| course | episodes | survived | crossed | lin err (m/s) |", "|---|---|---|---|---|"]
    for k, v in d.items():
        lines.append(f"| {k} | {v['episodes']} | {v['survival'] * 100:.0f}% | {v['crossed'] * 100:.0f}% | {v['lin_err']:.3f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    for log_dir, name in ((os.path.join(ROOT, "artifacts/logs/main"), "main"),
                          (os.path.join(ROOT, "artifacts/logs/tune1"), "tune"),
                          (os.path.join(ROOT, "artifacts/logs/ablate_nocut"), "nocut"),
                          (os.path.join(ROOT, "artifacts/logs/ablate_noimpact"), "noimpact")):
        if os.path.exists(os.path.join(log_dir, "train_log.csv")):
            plot_training(log_dir, os.path.join(RES, f"training_{name}.png"))
        for tag, f in (("main", "main.out"), ("tune", "tune1.out"), ("nocut", "ablate_nocut.out"),
                       ("noimpact", "ablate_noimpact.out")):
            if tag == name and os.path.exists(os.path.join(ROOT, "artifacts", "logs", f)):
                plot_extras(os.path.join(ROOT, "artifacts", "logs", f), os.path.join(RES, f"forces_{name}.png"))
    for p, name in ((os.path.join(RES, "wm_eval_main.json"), "wm_eval"),
                    (os.path.join(RES, "wm_eval_250.json"), "wm_eval_250")):
        if os.path.exists(p):
            plot_wm_eval(p, os.path.join(RES, f"{name}.png"))
    print(open(os.path.join(ROOT, "artifacts/results/tables.md"), "w").write("") if False else "")
