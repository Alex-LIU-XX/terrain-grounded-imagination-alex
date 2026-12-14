"""Run the repository's TGI trainer with the MuJoCo backend (reduced scale reproduction).

Everything except the simulator is the repository's own training code: ``tgi.training.trainer.Trainer``,
``ImpulseWorldModel``, ``Policy``, ``Critic``, ``FootholdPredictor``, the terrain-grounded MDP/rewards/terminations and
the imagination update with the gradient cut and impact penalty.

    python tgi/scripts/train_mujoco.py --iterations 3000 --num_envs 128 ... [backend args]

The backend adds ``--init_ckpt`` (initialise the policy/FPM from the released demo policy) and terrain/grid options
that the original parser does not have.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from tgi.mujoco_backend.sim import MujocoLocoSim  # noqa: E402
from tgi.training.config import parse_args  # noqa: E402

DEFAULT_INIT = os.path.join(ROOT, "fpm", "demo", "model_10000.pt")
DEFAULT_FPM = os.path.join(ROOT, "fpm", "demo", "foot_model_10002.pt")


def load_actor_state(path: str) -> dict:
    sd = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
    out = {}
    for k, v in sd.items():
        if k.startswith("actor."):
            out[k[len("actor."):]] = v
    return out


def init_from_demo(tr, policy_ckpt: str, fpm_ckpt: str):
    """Start the TGI policy/FPM from the released demo (an rsl-rl actor + TorchScript FPM), exactly.

    The demo actor is a plain MLP on raw observations.  TGI's ``Policy`` applies running normalization before its MLP,
    so the normalisers are set to the identity (counting them as frozen at their maximum sample count) and the demo's
    weights are copied in.  TGI's FPM is the same network as the demo's, so its weights and input normaliser are
    copied as well.
    """
    tr.pi.net.load_state_dict(load_actor_state(policy_ckpt))
    for norm in (tr.pi.obs_norm, tr.pi.extra_norm):
        norm.mean.zero_()
        norm.var.fill_(1.0 - norm.eps**2)  # sqrt(var + eps^2) == 1: identity
        norm.count.fill_(norm.max_count)  # frozen
    tr.pi_ema.load_state_dict(tr.pi.state_dict())
    fm = torch.jit.load(fpm_ckpt, map_location="cpu").eval()
    sd = fm.state_dict()
    tr.fpm.net.load_state_dict({k[len("model.net."):]: v for k, v in sd.items() if k.startswith("model.net.")})
    tr.fpm.norm.mean.copy_(fm.in_mean)
    tr.fpm.norm.var.copy_((fm.in_std**2 - tr.fpm.norm.eps**2).clamp_min(1e-8))
    tr.fpm.norm.count.fill_(tr.fpm.norm.max_count)
    print(f"[tgi-mujoco] policy and FPM initialised from {policy_ckpt} and {fpm_ckpt}", flush=True)


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--rows", type=int, default=4, help="terrain difficulty rows")
    ap.add_argument("--cols", type=int, default=8, help="terrain families (flat, stairs, stairs_inv, stones, gaps, pit, rough, blocks)")
    ap.add_argument("--tile", type=float, default=8.0)
    ap.add_argument("--episode_s", type=float, default=12.0)
    ap.add_argument("--threads", type=int, default=12, help="MuJoCo worker threads")
    ap.add_argument("--pushes", type=int, default=1)
    ap.add_argument("--phys_hz", type=float, default=250.0, help="physics rate (the paper's env runs at 200 Hz)")
    ap.add_argument("--res", type=float, default=0.025, help="terrain height image / heightmap resolution (m)")
    ap.add_argument("--init_ckpt", type=str, default=DEFAULT_INIT, help="demo policy to initialise from; '' = scratch")
    ap.add_argument("--init_fpm", type=str, default=DEFAULT_FPM)
    backend, rest = ap.parse_known_args()

    cfg = parse_args(rest)
    cfg.async_collect = 0  # the MuJoCo backend is synchronous (CPU physics, no CUDA stream)
    bkw = dict(rows=backend.rows, cols=backend.cols, tile=backend.tile, episode_s=backend.episode_s,
               threads=backend.threads, pushes=bool(backend.pushes), phys_hz=backend.phys_hz, res=backend.res)

    import tgi.training.trainer as trainer_mod

    class Sim(MujocoLocoSim):
        def __init__(self, num_envs, device, **kw):
            kw.update(bkw)
            super().__init__(num_envs, device, **kw)

    trainer_mod.IsaacLocoSim = Sim
    tr = trainer_mod.Trainer(cfg)
    if backend.init_ckpt:
        init_from_demo(tr, backend.init_ckpt, backend.init_fpm)
    tr.run()


if __name__ == "__main__":
    main()
