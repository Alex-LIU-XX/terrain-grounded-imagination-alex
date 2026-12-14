"""Build a side-by-side comparison video: TGI teacher vs QwenGR00T vs pi0.5 closed-loop rollouts.

Inputs are the mp4s written by ``tgi/scripts/rollout_vla.py`` (same terrain, same command).  Shorter
rollouts are padded by freezing their last frame, so all three lanes share one timeline, and the
whole thing is slowed down so the ~1 s VLA rollouts are readable.

Usage:
  python tgi/scripts/make_video_compare.py \
      --clips artifacts/videos/teacher_stones.mp4:artifacts/videos/gr00t_stones.mp4:artifacts/videos/pi05_stones.mp4 \
      --labels TGI\ teacher:QwenGR00T:pi0.5 \
      --out artifacts/videos/vla_closed_loop_compare.mp4 --slowdown 5
"""

import argparse
import os
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw


def extract(mp4, out_dir, prefix):
    os.makedirs(out_dir, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4,
                    os.path.join(out_dir, f"{prefix}_%05d.png")], check=True)
    return sorted(f for f in os.listdir(out_dir) if f.startswith(prefix))


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True, help="colon separated mp4 paths")
    ap.add_argument("--labels", required=True, help="colon separated labels")
    ap.add_argument("--out", required=True)
    ap.add_argument("--slowdown", type=int, default=5, help="playback slowdown factor")
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()

    clips = args.clips.split(":")
    labels = args.labels.split(":")
    if len(clips) != len(labels):
        raise SystemExit("clips and labels must have the same count")

    tmp = tempfile.mkdtemp(prefix="vla_cmp_")
    seqs = [extract(c, tmp, f"c{i}") for i, c in enumerate(clips)]
    frames = [[load_rgb(os.path.join(tmp, f)) for f in seq] for seq in seqs]
    n = max(len(f) for f in frames)
    print(f"[compare] frames per clip: {[len(f) for f in frames]} -> padded to {n}")

    # pad short clips by freezing their last frame
    for i, fr in enumerate(frames):
        while len(fr) < n:
            fr.append(fr[-1].copy())

    h = max(fr[0].shape[0] for fr in frames)
    w = sum(fr[0].shape[1] for fr in frames)
    out_seq = os.path.join(tmp, "out")
    os.makedirs(out_seq, exist_ok=True)
    for k in range(n):
        canvas = Image.new("RGB", (w, h), (0, 0, 0))
        x = 0
        for i, fr in enumerate(frames):
            img = Image.fromarray(fr[k])
            canvas.paste(img, (x, 0))
            d = ImageDraw.Draw(canvas)
            d.rectangle([x + 4, 4, x + 120, 22], fill=(0, 0, 0))
            d.text((x + 8, 7), labels[i], fill=(255, 255, 120))
            if k >= len(seqs[i]):
                d.text((x + 8, h - 20), "episode terminated", fill=(255, 90, 90))
            x += img.size[0]
        canvas.save(os.path.join(out_seq, f"f_{k:05d}.png"))

    out_fps = max(1, args.fps // max(1, args.slowdown))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(out_fps),
                    "-i", os.path.join(out_seq, "f_%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", args.out], check=True)
    print(f"[compare] wrote {args.out} ({n} frames @ {out_fps} fps)")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
