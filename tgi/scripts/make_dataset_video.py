"""Turn collected npz episodes into mp4 clips (ego + follow side by side, annotated).

The collector stores JPEG frames as a flat byte buffer + offset table, so a clip is just a
decode-and-lay-out loop. Playback at 10 fps reproduces real time (the ego camera runs at 10 Hz).

Modes:
  --episodes N        write N individual episode clips
  --montage            one clip that walks through all 13 terrain types

Usage:
  python tgi/scripts/make_dataset_video.py --src artifacts/vla_data/main --out-dir artifacts/videos/dataset \
      --episodes 4 --montage
"""

import argparse
import io
import json
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw

TERRAIN_ORDER = [
    "pyramid_stairs", "pyramid_stairs_inv", "boxes", "random_rough", "hf_pyramid_slope",
    "hf_pyramid_slope_inv", "stepping_stones", "pallets", "wave", "discrete_obstacles",
    "random_uniform", "concentric_gaps", "flat",
]


def decode_frames(blob, ptr):
    return [Image.open(io.BytesIO(blob[ptr[i]:ptr[i + 1]])).convert("RGB") for i in range(len(ptr) - 1)]


def load_episode(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    ego = decode_frames(z["img_ego_jpeg"], z["img_ego_ptr"])
    fol = decode_frames(z["img_follow_jpeg"], z["img_follow_ptr"])
    return meta, ego, fol, z


def compose(ego, fol, text, sub, scale=1):
    """Stack the two views vertically (ego on top, follow below) plus a caption bar."""
    w = max(fol.width, ego.width)
    h = ego.height + fol.height
    canvas = Image.new("RGB", (w, h + 40), (18, 18, 18))
    canvas.paste(ego, (0, 0))
    canvas.paste(fol, (0, ego.height))
    d = ImageDraw.Draw(canvas)
    d.text((6, h + 5), text[:100], fill=(255, 255, 255))
    d.text((6, h + 22), sub[:100], fill=(150, 215, 255))
    if scale != 1:
        canvas = canvas.resize((int(canvas.width * scale), int(canvas.height * scale)), Image.LANCZOS)
    return canvas


def write_clip(frames, out_path, fps):
    tmp = tempfile.mkdtemp(prefix="dsvid_")
    for i, f in enumerate(frames):
        f.save(os.path.join(tmp, f"f_{i:05d}.png"))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
                    "-i", os.path.join(tmp, "f_%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out_path], check=True)
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    return len(frames)


def pick_per_terrain(entries, max_frames=40):
    """One representative episode per terrain (the longest one), trimmed to max_frames."""
    best = {}
    for e in entries:
        t = e["terrain"]
        if t not in best or e["num_steps"] > best[t]["num_steps"]:
            best[t] = e
    return [best[t] for t in TERRAIN_ORDER if t in best]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--montage", action="store_true")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--scale", type=float, default=1.6, help="upscale factor for readability")
    ap.add_argument("--max-frames", type=int, default=40, help="frames per clip in the montage")
    args = ap.parse_args()

    entries = [json.loads(line) for line in open(os.path.join(args.src, "index.jsonl"))]
    entries.sort(key=lambda e: e["episode_id"])
    written = []

    # individual clips: prefer diverse terrains
    seen = set()
    picks = []
    for e in entries:
        if e["terrain"] in seen or e["num_steps"] < 200:
            continue
        seen.add(e["terrain"])
        picks.append(e)
        if len(picks) >= args.episodes:
            break
    for e in picks:
        meta, ego, fol, z = load_episode(e["path"])
        cmd = z["proprio"][0, 9:12]
        frames = []
        for i, (a, b) in enumerate(zip(ego, fol)):
            frames.append(compose(
                a, b,
                f"[{meta['terrain']}] {meta.get('lang_vel', '')}",
                f"t={i * 0.1:4.1f}s  cmd=({cmd[0]:+.2f},{cmd[1]:+.2f}) m/s  "
                f"steps={meta['num_steps']}  outcome={meta['outcome']}",
                args.scale))
        out = os.path.join(args.out_dir, f"ep_{e['episode_id']:04d}_{meta['terrain']}.mp4")
        n = write_clip(frames, out, args.fps)
        print(f"[video] {out}  ({n} frames, {n / args.fps:.1f}s)")
        written.append(out)

    # montage: one episode per terrain
    if args.montage:
        frames = []
        for e in pick_per_terrain(entries):
            meta, ego, fol, z = load_episode(e["path"])
            cmd = z["proprio"][0, 9:12]
            for i, (a, b) in enumerate(zip(ego[: args.max_frames], fol[: args.max_frames])):
                frames.append(compose(
                    a, b,
                    f"[{meta['terrain']}] {meta.get('lang_vel', '')}",
                    f"t={i * 0.1:4.1f}s  cmd=({cmd[0]:+.2f},{cmd[1]:+.2f}) m/s  "
                    f"episode {meta['episode_id']} of {len(entries)}",
                    args.scale))
        out = os.path.join(args.out_dir, "montage_13terrains.mp4")
        n = write_clip(frames, out, args.fps)
        print(f"[video] {out}  ({n} frames, {n / args.fps:.1f}s, 13 terrains)")
        written.append(out)

    print(f"\nwrote {len(written)} clips to {args.out_dir}")


if __name__ == "__main__":
    main()
