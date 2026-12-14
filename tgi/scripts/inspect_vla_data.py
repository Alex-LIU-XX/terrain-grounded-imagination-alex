"""Quality report for the collected VLA episodes: instruction coverage, terrain mix, signal ranges.

Reads the ``ep_*.npz`` shards written by ``collect_vla_data.py`` and writes

  * ``<src>/qa/summary.json``                 - aggregate statistics
  * ``<src>/qa/ego_grid.png``                 - one egocentric frame per episode (a 6x6 sample)
  * ``<src>/qa/ego_sequence.png``             - a frame sequence from one episode (both cameras)
  * ``<src>/qa/action_proprio.svg``           - action / proprio distributions

Usage: python tgi/scripts/inspect_vla_data.py --src artifacts/vla_data/main
"""

import argparse
import glob
import json
import os
from collections import Counter

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2


def load_frame(blob, ptr, i):
    return cv2.imdecode(np.frombuffer(blob[ptr[i]:ptr[i + 1]], np.uint8), cv2.IMREAD_COLOR)[..., ::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--grid", type=int, default=36)
    args = ap.parse_args()
    src = args.src
    qa = os.path.join(src, "qa")
    os.makedirs(qa, exist_ok=True)

    files = sorted(glob.glob(os.path.join(src, "ep_*.npz")))
    if not files:
        raise SystemExit("no episodes")
    metas, acts, props, cmds, terrains, langs, outcomes = [], [], [], [], Counter(), Counter(), Counter()
    for f in files:
        z = np.load(f, allow_pickle=False)
        m = json.loads(str(z["meta"]))
        metas.append(m)
        acts.append(z["joint_pos_target"])
        props.append(z["proprio"])
        # the stored `command` field predates a collector fix in some runs; proprio[9:12]
        # (velocity command block of the system_state observation) is authoritative
        cmds.append(z["proprio"][0, 9:12])
        terrains[m["terrain"]] += 1
        chances = m.get("lang") or m.get("lang_vel") or ""
        langs[chances.split(" at ")[0]] += 1
        outcomes[m["outcome"]] += 1
    A = np.concatenate(acts)
    P = np.concatenate(props)
    C = np.stack(cmds)

    summary = dict(
        episodes=len(metas),
        steps=int(sum(m["num_steps"] for m in metas)),
        mean_steps=float(np.mean([m["num_steps"] for m in metas])),
        ego_frames=int(sum(m["num_ego_frames"] for m in metas)),
        follow_frames=int(sum(m["num_follow_frames"] for m in metas)),
        terrains=dict(terrains),
        outcomes=dict(outcomes),
        unique_instructions=len(langs),
        top_instruction_prefixes=dict(langs.most_common(12)),
        action=dict(dim=int(A.shape[1]), min=float(A.min()), max=float(A.max()),
                    mean=float(A.mean()), std=float(A.std())),
        proprio_shape=list(P.shape[1:]),
        command=dict(vx=[float(C[:, 0].min()), float(C[:, 0].max())],
                     vy=[float(C[:, 1].min()), float(C[:, 1].max())],
                     wz=[float(C[:, 2].min()), float(C[:, 2].max())]),
    )
    with open(os.path.join(qa, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2)[:2500])

    # --- ego grid: one frame per sampled episode ---
    n = min(args.grid, len(files))
    idx = np.linspace(0, len(files) - 1, n).astype(int)
    cols = 6
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.1, rows * 1.6))
    for k, ax in enumerate(np.ravel(axes)):
        ax.axis("off")
        if k >= n:
            continue
        z = np.load(files[idx[k]], allow_pickle=False)
        m = json.loads(str(z["meta"]))
        ptr, step = z["img_ego_ptr"], z["img_ego_step"]
        pick = int(np.clip(len(step) // 2, 0, max(len(step) - 1, 0)))
        img = load_frame(z["img_ego_jpeg"], ptr, pick)
        ax.imshow(img)
        ax.set_title(f"{m['terrain']} | v=({z['proprio'][0, 9]:.1f},{z['proprio'][0, 10]:.1f})", fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(qa, "ego_grid.png"), dpi=110)
    plt.close(fig)

    # --- one episode, both cameras through time ---
    z = np.load(files[len(files) // 2], allow_pickle=False)
    m = json.loads(str(z["meta"]))
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.2))
    for cams, row in (("img_ego", 0), ("img_follow", 1)):
        ptr, step = z[cams + "_ptr"], z[cams + "_step"]
        picks = np.linspace(0, max(len(step) - 1, 0), 6).astype(int)
        for c, p in enumerate(picks):
            ax = axes[row, c]
            ax.axis("off")
            if len(step):
                ax.imshow(load_frame(z[cams + "_jpeg"], ptr, p))
            ax.set_title(f"{cams.split('_')[1]} t={int(step[p]) if len(step) else 0}", fontsize=7)
    fig.suptitle(m.get("lang", ""), fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(qa, "ego_sequence.png"), dpi=110)
    plt.close(fig)

    # --- distributions ---
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    axes[0].hist(C[:, 0], bins=40, alpha=0.7, label="vx")
    axes[0].hist(C[:, 1], bins=40, alpha=0.7, label="vy")
    axes[0].set_title("velocity command")
    axes[0].legend(fontsize=7)
    axes[1].hist(A.mean(axis=1), bins=60)
    axes[1].set_title("mean joint target [rad]")
    axes[2].imshow(np.corrcoef(A.T), cmap="coolwarm", vmin=-1, vmax=1)
    axes[2].set_title("action correlation")
    fig.tight_layout()
    fig.savefig(os.path.join(qa, "action_proprio.png"), dpi=110)
    plt.close(fig)
    print(f"[INFO] wrote QA artifacts to {qa}")


if __name__ == "__main__":
    main()
