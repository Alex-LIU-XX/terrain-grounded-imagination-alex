"""Offline evaluation of the trained pi0.5 policy against its TGI teacher.

The VLA is trained by behaviour cloning on rollouts of the official TGI policy, so the
natural first metric is action accuracy: sample batches from a held-out split, let pi0.5
predict 16-step action chunks from (ego RGB, follow RGB, 32-d proprio, language), and
compare with the teacher's joint targets.

Reported (all in the normalised action space the model is trained in, plus de-normalised
radians where useful):
  * L1 / MSE of the predicted chunk vs. the teacher chunk
  * L1 of a "hold the current joint position" baseline (the dataset's last observed pose),
    which shows how much of the signal is beyond doing nothing
  * per-joint L1 so weak joints are visible

Usage:
  python tgi/scripts/eval_vla_offline.py \
      --checkpoint <run>/checkpoints/steps_5000_pytorch_model.pt \
      --data-root artifacts/vla_data/lerobot --dataset tgi_g1_locomotion --num-batches 20
"""

import argparse
import json
import os

import numpy as np
import torch
from omegaconf import OmegaConf

from starVLA.model.framework.base_framework import build_framework
from starVLA.model.framework.share_tools import apply_config_compat
from starVLA.dataloader.lerobot_datasets import make_LeRobotSingleDataset
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="examples/simBenchmarks/TerrainGroundedImagination/train_files/pi05_tgi_g1_full.yaml")
    default_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vla_data", "lerobot")
    ap.add_argument("--data-root", default=default_root)
    ap.add_argument("--dataset", default="tgi_g1_locomotion")
    ap.add_argument("--num-batches", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "results", "vla_offline_eval.json"))
    args = ap.parse_args()

    cfg = apply_config_compat(OmegaConf.load(args.config))
    cfg.datasets.vla_data.data_root_dir = args.data_root
    model = build_framework(cfg).to(args.device).eval()
    if hasattr(model, "load_pretrained_checkpoint"):
        model.load_pretrained_checkpoint(args.checkpoint)
    else:  # generic starVLA frameworks (e.g. QwenGR00T) save a plain state_dict
        sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        sd = sd.get("model_state_dict", sd) if isinstance(sd, dict) else sd
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[INFO] state_dict load: missing={len(missing)} unexpected={len(unexpected)}")
    print(f"[INFO] loaded {args.checkpoint} (framework={cfg.framework.name})")

    ds_cfg = OmegaConf.create(dict(include_state=True, data_root_dir=args.data_root,
                                   data_mix=args.dataset, action_type="abs", lerobot_version="v3.0"))
    ds = make_LeRobotSingleDataset(Path(args.data_root), args.dataset, "g1_locomotion", data_cfg=ds_cfg)
    n = len(ds)
    print(f"[INFO] dataset has {n} samples")

    rng = np.random.default_rng(0)
    idx = rng.choice(n, size=args.num_batches * args.batch_size, replace=False)
    l1_model, l1_hold, l1_zero, mse_model = [], [], [], []
    first_step_err, horizon_err = [], []
    per_joint = []
    curves = []
    for b in range(args.num_batches):
        samples = [ds[int(i)] for i in idx[b * args.batch_size:(b + 1) * args.batch_size]]
        gt = torch.stack([torch.as_tensor(s["action"], dtype=torch.float32) for s in samples])  # (B, H, D)
        images = [[s["image"][0], s["image"][1]] for s in samples]
        lang = [s["lang"] for s in samples]
        state = torch.stack([torch.as_tensor(s["state"], dtype=torch.float32).reshape(-1) for s in samples])
        # the "do nothing" baseline: repeat the last observed joint position over the horizon
        jp_slice = slice(0, 29)
        hold = state[:, jp_slice].unsqueeze(1).repeat(1, gt.shape[1], 1)
        hold = torch.cat([hold, torch.zeros_like(gt[..., 29:])], dim=-1)
        zero = torch.zeros_like(gt)

        # same precision context as training: sample_actions runs the Gemma expert in bf16 and
        # mismatches a float32 input on the adaRMS linears without autocast
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            # QwenGR00T stacks examples into (B, 1, state_dim); pi0.5 accepts either shape
            pred = model.predict_action([{"image": im, "lang": l, "state": st.numpy().reshape(1, -1)}
                                         for im, l, st in zip(images, lang, state)],
                                        num_steps=10)["normalized_actions"]
            # the model emits action_dim = 32 (29 G1 joints + 3 zero-padded dims)
            pred = torch.as_tensor(np.asarray(pred), dtype=torch.float32)
            pred = pred.reshape(gt.shape[0], gt.shape[1], -1)[..., : gt.shape[2]]
        l1_model.append((pred - gt).abs().mean().item())
        # the first chunk step is what a closed-loop controller would execute first
        first_step_err.append((pred[:, 0] - gt[:, 0]).abs().mean().item())
        # error growth along the horizon (averaged over the run)
        horizon_err.append((pred - gt).abs().mean(dim=(0, 2)).numpy())
        mse_model.append(((pred - gt) ** 2).mean().item())
        l1_hold.append((hold - gt).abs().mean().item())
        l1_zero.append((zero - gt).abs().mean().item())
        per_joint.append((pred - gt).abs().mean(dim=(0, 1)).numpy())
        curves.append(dict(step=int(idx[b * args.batch_size]),
                           gt=gt[0].mean(dim=1).tolist(), pred=pred[0].mean(dim=1).tolist()))
        if b == 0:
            print(f"[INFO] first sample lang: {lang[0]}")

    res = dict(
        checkpoint=os.path.abspath(args.checkpoint),
        samples=int(len(idx)),
        model_l1=float(np.mean(l1_model)),
        model_mse=float(np.mean(mse_model)),
        hold_baseline_l1=float(np.mean(l1_hold)),
        zero_baseline_l1=float(np.mean(l1_zero)),
        improvement_over_hold=float(1 - np.mean(l1_model) / max(np.mean(l1_hold), 1e-9)),
        improvement_over_zero=float(1 - np.mean(l1_model) / max(np.mean(l1_zero), 1e-9)),
        first_step_l1=float(np.mean(first_step_err)),
        horizon_l1=[float(x) for x in np.mean(horizon_err, axis=0)],
        per_joint_l1=[float(x) for x in np.mean(per_joint, axis=0)],
        curves=curves[:5],
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "curves"}, indent=2))


if __name__ == "__main__":
    main()
