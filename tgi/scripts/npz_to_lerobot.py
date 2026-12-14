"""Convert the collected npz episode shards into a LeRobot v3 dataset for StarVLA / pi05.

Input:  the directory written by ``collect_vla_data.py`` (``ep_*.npz`` + ``index.jsonl``).
Output: ``<out>/<dataset_name>/`` laid out as LeRobot v3, which is what
        ``starVLA.dataloader.gr00t_lerobot`` expects:

        meta/info.json                  dataset-level metadata (paths, fps, features)
        meta/modality.json              state/action/video/annotation key -> column + slice
        meta/tasks.parquet              task_index -> instruction string (index = instruction)
        meta/episodes/chunk-000/file-000.parquet
                                        per-episode bookkeeping (length, chunk/file index, ...)
        data/chunk-000/file-000.parquet
                                        one row per control sample; images are stored as
                                        JPEG bytes in ``observation.images.*`` columns, which
                                        StarVLA loads directly (no mp4 needed).

Samples are taken at ``--sample_hz`` (default 10 Hz) from the 50 Hz rollout. Each row stores
the proprioceptive state, the applied joint targets as the action, the language instruction,
and the two camera frames (nearest past frame for each camera).

Usage:
  python tgi/scripts/npz_to_lerobot.py --src artifacts/vla_data/runA --out artifacts/vla_data/lerobot \
      --name tgi_g1_13terrain --sample_hz 10
"""

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def load_episodes(src: Path) -> list[dict]:
    files = sorted(glob.glob(str(src / "ep_*.npz")))
    if not files:
        raise SystemExit(f"no ep_*.npz under {src}")
    eps = []
    for f in files:
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        meta["_npz"] = f
        eps.append((meta, z))
    eps.sort(key=lambda mz: mz[0]["episode_id"])
    return eps


def decode_frames(blob: np.ndarray, ptr: np.ndarray, steps: np.ndarray) -> dict[int, bytes]:
    out = {}
    for i, s in enumerate(steps.tolist()):
        out[int(s)] = blob[ptr[i]:ptr[i + 1]].tobytes()
    return out


def nearest_leq(sorted_steps: list[int], t: int) -> int:
    """Index of the newest frame at or before step t (falls back to the first frame)."""
    if not sorted_steps:
        return -1
    lo, hi = 0, len(sorted_steps) - 1
    if t < sorted_steps[0]:
        return 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sorted_steps[mid] <= t:
            lo = mid
        else:
            hi = mid - 1
    return lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="collector output directory with ep_*.npz")
    ap.add_argument("--out", required=True, help="output root directory")
    ap.add_argument("--name", required=True, help="dataset name (a subdirectory of --out)")
    ap.add_argument("--sample_hz", type=float, default=10.0, help="row rate; rollout is 50 Hz")
    ap.add_argument("--min_steps", type=int, default=50, help="skip shorter episodes")
    ap.add_argument("--drop_falls", action="store_true", help="skip episodes that ended in a fall")
    ap.add_argument("--task_field", choices=("lang_vel", "lang"), default="lang",
                    help="which instruction text becomes the task string")
    args = ap.parse_args()

    src = Path(args.src)
    root = Path(args.out) / args.name
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    fps = 50.0
    stride = max(1, int(round(fps / args.sample_hz)))
    row_hz = fps / stride

    episodes = load_episodes(src)
    rows = []
    ep_records = []
    tasks: list[str] = []
    task_index: dict[str, int] = {}
    n_skipped = 0

    for meta, z in episodes:
        if meta["num_steps"] < args.min_steps:
            n_skipped += 1
            continue
        if args.drop_falls and meta.get("outcome") == "fall":
            n_skipped += 1
            continue
        task = meta.get(args.task_field) or meta.get("lang") or "walk forward"
        if task not in task_index:
            task_index[task] = len(tasks)
            tasks.append(task)

        ego = decode_frames(z["img_ego_jpeg"], z["img_ego_ptr"], z["img_ego_step"])
        fol = decode_frames(z["img_follow_jpeg"], z["img_follow_ptr"], z["img_follow_step"])
        ego_steps, fol_steps = sorted(ego), sorted(fol)
        state = z["proprio"].astype(np.float32)            # (T, 70)
        action = z["joint_pos_target"].astype(np.float32)  # (T, 29)
        T = state.shape[0]
        idx = np.arange(0, T, stride)
        ep_rows = []
        for t in idx:
            ei = nearest_leq(ego_steps, int(t))
            fi = nearest_leq(fol_steps, int(t))
            ep_rows.append(dict(
                episode_index=len(ep_records),
                frame_index=len(ep_rows),
                timestamp=float(t) / fps,
                state=state[t].tolist(),
                action=action[t].tolist(),
                task_index=task_index[task],
                ego=ego[ego_steps[ei]] if ei >= 0 else b"",
                follow=fol[fol_steps[fi]] if fi >= 0 else b"",
            ))
        rows.extend(ep_rows)
        ep_records.append(dict(
            episode_index=len(ep_records),
            length=len(ep_rows),
            task=task,
            terrain=meta.get("terrain", ""),
            command=meta.get("command", [0.0, 0.0, 0.0]),
            outcome=meta.get("outcome", "alive"),
            n_ego_frames=len(ego_steps),
            n_follow_frames=len(fol_steps),
            dataset_from_index=len(rows) - len(ep_rows),
            dataset_to_index=len(rows),
        ))

    if not rows:
        raise SystemExit("no usable episodes")

    # ---------------- data parquet (one row per sample) ----------------
    data_tbl = pa.table({
        "episode_index": pa.array([r["episode_index"] for r in rows], pa.int64()),
        "frame_index": pa.array([r["frame_index"] for r in rows], pa.int64()),
        "timestamp": pa.array([r["timestamp"] for r in rows], pa.float32()),
        "task_index": pa.array([r["task_index"] for r in rows], pa.int64()),
        "observation.state": pa.array([r["state"] for r in rows], pa.list_(pa.float32())),
        "action": pa.array([r["action"] for r in rows], pa.list_(pa.float32())),
        "observation.images.ego": pa.array([{"bytes": r["ego"], "path": None} for r in rows],
                                           pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        "observation.images.follow": pa.array([{"bytes": r["follow"], "path": None} for r in rows],
                                              pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
    })
    pq.write_table(data_tbl, root / "data" / "chunk-000" / "file-000.parquet", compression="zstd")

    # ---------------- episodes parquet ----------------
    ep_tbl = pa.table({
        "episode_index": pa.array([e["episode_index"] for e in ep_records], pa.int64()),
        "length": pa.array([e["length"] for e in ep_records], pa.int64()),
        "dataset_from_index": pa.array([e["dataset_from_index"] for e in ep_records], pa.int64()),
        "dataset_to_index": pa.array([e["dataset_to_index"] for e in ep_records], pa.int64()),
        "tasks": pa.array([[e["task"]] for e in ep_records], pa.list_(pa.string())),
        "terrain": pa.array([e["terrain"] for e in ep_records], pa.string()),
        "outcome": pa.array([e["outcome"] for e in ep_records], pa.string()),
        "command": pa.array([e["command"] for e in ep_records], pa.list_(pa.float32())),
        "data/chunk_index": pa.array([0] * len(ep_records), pa.int64()),
        "data/file_index": pa.array([0] * len(ep_records), pa.int64()),
        "videos/observation.images.ego/chunk_index": pa.array([0] * len(ep_records), pa.int64()),
        "videos/observation.images.ego/file_index": pa.array(np.zeros(len(ep_records), np.int64), pa.int64()),
        "videos/observation.images.follow/chunk_index": pa.array([0] * len(ep_records), pa.int64()),
        "videos/observation.images.follow/file_index": pa.array(np.zeros(len(ep_records), np.int64), pa.int64()),
    })
    pq.write_table(ep_tbl, root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

    # ---------------- tasks parquet ----------------
    # LeRobot v3 stores the instruction string as the parquet *index* and `task_index` as a
    # column; StarVLA's v3 loader does read_parquet -> reset_index -> rename(index -> task),
    # so writing "task" as a plain column too would produce two same-named columns.
    import pandas as pd

    pd.DataFrame({"task_index": np.arange(len(tasks), dtype=np.int64)},
                 index=pd.Index(tasks)).to_parquet(root / "meta" / "tasks.parquet")

    # ---------------- info.json ----------------
    ego_shape = [240, 320, 3]
    fol_shape = [180, 320, 3]
    info = {
        "codebase_version": "v3.0",
        "robot_type": "g1_locomotion",
        "total_episodes": len(ep_records),
        "total_frames": len(rows),
        "total_tasks": len(tasks),
        "total_videos": 0,
        "fps": row_hz,
        "chunks_size": 1,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "splits": {"train": f"0:{len(ep_records)}"},
        "features": {
            "observation.state": {"dtype": "float32", "shape": [70], "names": None},
            "action": {"dtype": "float32", "shape": [29], "names": None},
            "observation.images.ego": {"dtype": "image", "shape": ego_shape,
                                       "names": ["height", "width", "channels"]},
            "observation.images.follow": {"dtype": "image", "shape": fol_shape,
                                          "names": ["height", "width", "channels"]},

            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        },
    }
    with open(root / "meta" / "info.json", "w") as f:
        json.dump(info, f, indent=2)

    # ---------------- modality.json ----------------
    # pi0.5 only accepts max_state_dim = 32 values of proprioception, so the 70-d state vector
    # (lin/ang vel, gravity, command, joint pos, joint vel) is exposed as a 32-d slice:
    # joint positions (12:41) + the velocity command (9:12).
    modality = {
        "state": {
            "joint_pos": {"start": 12, "end": 41, "original_key": "observation.state", "absolute": True},
            "velocity_cmd": {"start": 9, "end": 12, "original_key": "observation.state", "absolute": True},
        },
        "action": {
            "joint_target": {"start": 0, "end": 29, "original_key": "action", "absolute": True},
        },
        "video": {
            "ego_image": {"original_key": "observation.images.ego"},
            "follow_image": {"original_key": "observation.images.follow"},
        },
        "annotation": {
            "human.task_description": {"original_key": "task_index"},
        },
    }
    with open(root / "meta" / "modality.json", "w") as f:
        json.dump(modality, f, indent=2)

    summary = dict(dataset=str(root), episodes=len(ep_records), frames=len(rows), tasks=len(tasks),
                   skipped=n_skipped, row_hz=row_hz, bytes=int(sum((root / p).stat().st_size
                                                                     for p in ("data/chunk-000/file-000.parquet",))))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
