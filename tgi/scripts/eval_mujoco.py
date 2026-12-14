"""Evaluate a TGI checkpoint (or the released demo policy) in the MuJoCo backend.

Closed loop with the repository's MDP, perception and policy; fixed terrain tiles so different policies see the same
courses.  Reports, per terrain type and level: episodes, success share (upright and at least 70 % of the commanded
distance), survival, distance, mean peak sole force and the share of episodes with a sole force above 450 N.

    python tgi/scripts/eval_mujoco.py --demo --num_envs 64
    python tgi/scripts/eval_mujoco.py --ckpt artifacts/logs/run/ckpt_002000.pt --num_envs 64
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from tgi.mujoco_backend.sim import MujocoLocoSim  # noqa: E402
from tgi.foot_pred import FootholdPredictor  # noqa: E402
from tgi.mdp.mdp import RewardCfg, unflatten_state  # noqa: E402
from tgi.policy_io import build_mdp, make_policy, perceive  # noqa: E402

FAMILIES = ("flat", "stairs", "stairs_inv", "stones", "gaps", "pit", "rough", "blocks")


def load_demo(dev):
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

    def policy(mdp, S, K, cmd, a_prev, xi):
        o = mdp.proprio(S, a_prev, cmd, xi, noise=False)
        fh = fpm(mdp.system_state(S, cmd)[:, None, :]).view(*S[0].shape[:-1], 2, 2)
        extra = perceive(mdp, S, K, fh, noise=False)
        return actor(torch.cat((o, extra), -1))

    return policy


def load_tgi(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    pi = make_policy(dev)
    pi.load_state_dict(ck.get("pi_ema") or ck["pi"])
    pi.eval()
    fpm = FootholdPredictor().to(dev)
    fpm.load_state_dict(ck["fpm"])
    fpm.eval()

    def policy(mdp, S, K, cmd, a_prev, xi):
        o = mdp.proprio(S, a_prev, cmd, xi, noise=False)
        fh = fpm(mdp.system_state(S, cmd))
        extra = perceive(mdp, S, K, fh, noise=False)
        return pi(o.unsqueeze(1), extra)

    return policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--num_envs", type=int, default=64)
    ap.add_argument("--episodes", type=int, default=1, help="episodes per environment (each env keeps its tile)")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--phys_hz", type=float, default=250.0)
    ap.add_argument("--res", type=float, default=0.025)
    ap.add_argument("--out", default=None)
    ap.add_argument("--video", default=None)
    args = ap.parse_args()
    dev = "cuda:0"
    torch.manual_seed(0)
    t0 = time.time()
    sim = MujocoLocoSim(args.num_envs, dev, seed=0, rows=args.rows, cols=args.cols, episode_s=args.seconds,
                        threads=args.threads, pushes=False, sgs_spawns=1, sgs_dirs=1, phys_hz=args.phys_hz,
                        res=args.res)
    sim.max_ep_len = int(round(args.seconds / sim.dt))
    mdp = build_mdp(sim, dev, RewardCfg(), hm_res=args.res)
    # fixed tiles: all (row, col) combinations, round robin over the environments
    tiles = [(r, c) for r in range(args.rows) for c in range(args.cols)]
    sim.eval_tiles = np.array([tiles[i % len(tiles)] for i in range(args.num_envs)], np.int64)
    sim.episode_stats.clear()
    for i in range(args.num_envs):
        sim.reset_to(i, *tiles[i % len(tiles)])
        sim.cmd_base[i] = [args.speed, 0.0, 0.0]
        sim.heading[i] = 0.0
        sim.cmd_dist[i] = 0.0
        sim.ep_len[i] = 0
        sim.a_prev[i] = 0.0
        sim.max_force[i] = 0.0
        sim.start_xy[i] = torch.as_tensor(sim._root_xy()[i], device=sim.device)
    if args.demo:
        policy, name = load_demo(dev), "demo"
    else:
        policy, name = load_tgi(args.ckpt, dev), os.path.basename(args.ckpt or "")
    n_steps = sim.max_ep_len * args.episodes
    renderer = None
    frames = []
    if args.video:
        renderer = __import__("mujoco").Renderer(sim.m, 360, 640)
        cam = __import__("mujoco").MjvCamera()
        cam.type = __import__("mujoco").mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = sim.pelvis
        cam.distance, cam.elevation, cam.azimuth = 3.0, -20.0, 130.0
    for step in range(n_steps):
        S = sim.state()
        cmd, xi = sim.command(), sim.xi()
        K = mdp.context(S)
        with torch.no_grad():
            a = mdp.jmap.to_mj(policy(mdp, S, K, cmd, sim.a_prev, xi))
        out = sim.step(a)
        if renderer is not None and step % 2 == 0 and step < 400:
            renderer.update_scene(sim.d[0], cam)
            frames.append(renderer.render())
        if (step + 1) % 100 == 0:
            print(f"  {step + 1}/{n_steps} steps, {len(sim.episode_stats)} episodes", flush=True)
    if args.video and frames:
        import mediapy

        mediapy.write_video(args.video, frames, fps=25)
        print(f"video -> {args.video}", flush=True)
    st = sim.episode_stats
    print(f"{name}: {len(st)} episodes in {time.time() - t0:.0f} s")
    table = {}
    for r in range(args.rows):
        for c, fam in enumerate(FAMILIES[: args.cols]):
            ep = [e for e in st if e["level"] == r and e["type"] == c]
            if not ep:
                continue
            ep_arr = {k: np.array([e[k] for e in ep]) for k in ("dist", "commanded", "success", "survived", "max_force", "steps", "vel_err")}
            table[f"{fam}/L{r}"] = {
                "episodes": len(ep), "success": float(ep_arr["success"].mean()),
                "survived": float(ep_arr["survived"].mean()), "dist": float(ep_arr["dist"].mean()),
                "commanded": float(ep_arr["commanded"].mean()), "mean_peak_force": float(ep_arr["max_force"].mean()),
                "hard_impact_share": float((ep_arr["max_force"] > 450).mean()),
                "vel_err": float(ep_arr["vel_err"].mean()),
            }
    by_family = {}
    for c, fam in enumerate(FAMILIES[: args.cols]):
        ep = [e for e in st if e["type"] == c]
        if ep:
            by_family[fam] = {"episodes": len(ep), "success": float(np.mean([e["success"] for e in ep])),
                              "survived": float(np.mean([e["survived"] for e in ep])),
                              "mean_peak_force": float(np.mean([e["max_force"] for e in ep])),
                              "vel_err": float(np.mean([e.get("vel_err", 0.0) for e in ep]))}
    overall = {"episodes": len(st), "success": float(np.mean([e["success"] for e in st])),
               "survived": float(np.mean([e["survived"] for e in st])),
               "mean_peak_force": float(np.mean([e["max_force"] for e in st])),
               "hard_impact_share": float(np.mean([e["max_force"] > 450 for e in st])),
               "vel_err": float(np.mean([e.get("vel_err", 0.0) for e in st])),
               "mean_dist": float(np.mean([e["dist"] for e in st]))}
    print(json.dumps({"overall": overall, "by_family": by_family, "by_tile": table}, indent=1))
    if args.out:
        json.dump({"overall": overall, "by_family": by_family, "by_tile": table, "name": name,
                   "args": vars(args)}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
