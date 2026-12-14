"""Evaluate the learned world model on held-out MuJoCo transitions.

Collects fresh closed-loop transitions with the checkpoint's policy (no action or observation noise), then rolls the
world model out autoregressively from the recorded states and compares against the simulator, per horizon.  Also runs
the same rollout with the terrain features zeroed, which isolates how much the terrain-grounded inputs contribute.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from tgi.mujoco_backend.sim import MujocoLocoSim  # noqa: E402
from tgi.constants import CONTACT_BODIES, SOLE_HALF  # noqa: E402
from tgi.mdp.interface import XY_DRIFT, Z_DRIFT  # noqa: E402
from tgi.mdp.mdp import RewardCfg, normalize_xi, unflatten_state  # noqa: E402
from tgi.mdp.rotations import so3_log  # noqa: E402
from tgi.policy_io import build_mdp, bootstrap_footholds, make_policy, perceive  # noqa: E402
from tgi.world_model import ImpulseWorldModel  # noqa: E402


def load_policy(ck, dev, mdp, sim):
    pi = make_policy(dev)
    pi.load_state_dict(ck.get("pi_ema") or ck["pi"])
    pi.eval()
    from tgi.foot_pred import FootholdPredictor

    fpm = FootholdPredictor().to(dev)
    fpm.load_state_dict(ck["fpm"])
    fpm.eval()

    def act(S, K, cmd, xi, a_prev):
        o = mdp.proprio(S, a_prev, cmd, xi, noise=False)
        fh = fpm(mdp.system_state(S, cmd))
        extra = perceive(mdp, S, K, fh, noise=False)
        return mdp.jmap.to_mj(pi(o.unsqueeze(1), extra))

    return act


def load_demo_act(dev, mdp):
    sd = torch.load(os.path.join(ROOT, "fpm", "demo", "model_10000.pt"), map_location="cpu", weights_only=False)["model_state_dict"]
    idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("actor.")})
    layers = []
    for j, i in enumerate(idx):
        w = sd[f"actor.{i}.weight"]
        lin = torch.nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data.copy_(w)
        lin.bias.data.copy_(sd[f"actor.{i}.bias"])
        layers += [lin] if j == len(idx) - 1 else [lin, torch.nn.ELU()]
    actor = torch.nn.Sequential(*layers).to(dev).eval()
    fpm = torch.jit.load(os.path.join(ROOT, "fpm", "demo", "foot_model_10002.pt"), map_location=dev).eval()

    def act(S, K, cmd, xi, a_prev):
        o = mdp.proprio(S, a_prev, cmd, xi, noise=False)
        fh = fpm(mdp.system_state(S, cmd)[:, None, :]).view(*S[0].shape[:-1], 2, 2)
        extra = perceive(mdp, S, K, fh, noise=False)
        return mdp.jmap.to_mj(actor(torch.cat((o, extra), -1)))

    return act


@torch.no_grad()
def collect(sim, mdp, act, steps: int):
    keys = ("s", "a", "a_prev", "s1", "c1", "f1", "xi", "done")
    buf = {k: [] for k in keys}
    for i in range(sim.N):
        sim.reset_to(i, i // sim.cols % sim.rows, i % sim.cols)
    for _ in range(steps):
        S = sim.state()
        cmd, xi = sim.command(), sim.xi()
        K = mdp.context(S)
        a = act(S, K, cmd, xi, sim.a_prev)
        out = sim.step(a)
        for k in keys:
            buf[k].append(out[k].clone())
        if out["done"].any():
            ids = out["done"].nonzero().flatten()
            for i in ids.tolist():
                sim.reset_to(i, i // sim.cols % sim.rows, i % sim.cols)
    return {k: torch.stack(v) for k, v in buf.items()}


def windows(data, H: int, n: int, seed: int = 0):
    """Start indices whose next H steps stay in one episode."""
    T, N = data["done"].shape[:2]
    gen = torch.Generator().manual_seed(seed)
    # a start at t is usable if no episode ends in t .. t+H-2 (the s1 of a terminal step is followed by a reset)
    bad = data["done"].clone()
    for h in range(1, H - 1):
        bad[: T - h] |= data["done"][h:]
    ok = (~bad).nonzero()
    ok = ok[(ok[:, 0] + H) < T]
    sel = ok[torch.randperm(len(ok), generator=gen).to(ok.device)[:n]]
    return sel[:, 1], sel[:, 0]  # env, start


@torch.no_grad()
def rollout(wm, mdp, data, env, t0, H: int, zero_terrain: bool):
    dev = data["s"].device
    idx = (torch.arange(H, device=dev).unsqueeze(1) + t0.unsqueeze(0)).T  # (B, H)
    S = unflatten_state(data["s"][t0, env])
    preds = []
    for t in range(H):
        a = data["a"][idx[:, t], env]
        a_prev = data["a_prev"][idx[:, t], env]
        xi = data["xi"][idx[:, t], env]
        tf, geo = mdp.wm_inputs(S)
        if zero_terrain:
            tf = torch.zeros_like(tf)
        S, logits, F, _ = wm.step_full(S, tf, mdp.joint_target(a), mdp.joint_target(a_prev), normalize_xi(xi), geo)
        St = unflatten_state(data["s1"][idx[:, t], env])
        preds.append((S, logits, F, St))
    return preds, data["c1"][idx, env[:, None]], data["f1"][idx, env[:, None]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--demo", action="store_true", help="collect with the demo policy instead of the checkpoint's")
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--starts", type=int, default=256)
    ap.add_argument("--collect_steps", type=int, default=150)
    ap.add_argument("--num_envs", type=int, default=32)
    ap.add_argument("--phys_hz", type=float, default=250.0)
    ap.add_argument("--res", type=float, default=0.025)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = "cuda:0"
    torch.manual_seed(0)
    sim = MujocoLocoSim(args.num_envs, dev, seed=0, rows=4, cols=8, episode_s=10.0, threads=args.threads,
                        pushes=False, phys_hz=args.phys_hz, res=args.res)
    mdp = build_mdp(sim, dev, RewardCfg(), hm_res=args.res)
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    wm = ImpulseWorldModel(mdp.terrain.wm_dim, tuple(ck["args"].get("wm_hidden", (1024, 1024, 1024))),
                           mdp.kin.joint_mask(CONTACT_BODIES), SOLE_HALF).to(dev)
    wm.load_state_dict(ck["wm"])
    wm.eval()
    act = load_demo_act(dev, mdp) if args.demo else load_policy(ck, dev, mdp, sim)
    print("collecting transitions...", flush=True)
    data = collect(sim, mdp, act, args.collect_steps)
    print(f"{data['s'].shape[0]} x {data['s'].shape[1]} transitions", flush=True)
    env, t0 = windows(data, args.horizon, args.starts, seed=1)
    out = {}
    for name, zt in (("full", False), ("no_terrain", True)):
        preds, c_true, f_true = rollout(wm, mdp, data, env, t0, args.horizon, zt)
        rows = []
        for h, (S, logits, F, St) in enumerate(preds):
            err = wm.state_error(S, St)
            pos = err[:, :3].norm(dim=-1)
            rot = so3_log(St[1].transpose(-1, -2) @ S[1]).norm(dim=-1)
            vel = err[:, 6:9].norm(dim=-1)
            q = err[:, 12:41].abs().mean(-1)
            c = c_true[:, h]
            cacc = ((torch.sigmoid(logits) > 0.5).float() == c).float().mean().item()
            ferr = (F - f_true[:, h]).norm(dim=-1).mean().item()
            rows.append({"h": h + 1, "pos_m": pos.mean().item(), "rot_rad": rot.mean().item(),
                         "vel_mps": vel.mean().item(), "q_rad": q.mean().item(),
                         "contact_acc": cacc, "force_err_N": ferr, "contact_rate": c.mean().item()})
        out[name] = rows
        print(name, "  ".join(f"h{r['h']}: pos {r['pos_m']:.3f} rot {r['rot_rad']:.3f} cacc {r['contact_acc']:.2f} "
                              f"f {r['force_err_N']:.0f}N" for r in rows[:: max(1, args.horizon // 4)]), flush=True)
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
