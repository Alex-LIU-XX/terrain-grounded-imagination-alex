"""Export the repository's released demo policy and FPM to the deployment layout (ONNX + deploy.json).

This is the simulator-free part of ``tgi/scripts/export.py`` for an rsl-rl 3.x checkpoint (the demo in ``fpm/demo``).
It writes ``artifacts/demo_export/exported/{policy.onnx, foot_model.onnx, deploy.json}``, which is exactly what
``tgi/scripts/sim2sim.py`` and ``tgi/deploy/controller.py`` expect.
"""

from __future__ import annotations

import json
import os
import re

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys  # noqa: E402

sys.path.insert(0, ROOT)

from tgi.mdp.interface import ACTION_SCALE, DEFAULT_POSE, ISAAC_JOINTS, POLICY_OBS_DIM, SYSTEM_STATE_DIM  # noqa: E402


def load_actor(path: str) -> torch.nn.Sequential:
    sd = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
    idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("actor.")})
    layers = []
    for j, i in enumerate(idx):
        w = sd[f"actor.{i}.weight"]
        lin = torch.nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data.copy_(w)
        lin.bias.data.copy_(sd[f"actor.{i}.bias"])
        layers += [lin] if j == len(idx) - 1 else [lin, torch.nn.ELU()]
    return torch.nn.Sequential(*layers).eval()


def main():
    out = os.path.join(ROOT, "artifacts", "demo_export", "exported")
    os.makedirs(out, exist_ok=True)
    actor = load_actor(os.path.join(ROOT, "fpm", "demo", "model_10000.pt"))
    assert actor[0].in_features == POLICY_OBS_DIM, actor[0].in_features
    torch.onnx.export(actor, (torch.zeros(1, POLICY_OBS_DIM),), os.path.join(out, "policy.onnx"),
                      input_names=["obs"], output_names=["actions"], dynamo=False)
    fpm = torch.jit.load(os.path.join(ROOT, "fpm", "demo", "foot_model_10002.pt"), map_location="cpu").eval()
    assert fpm(torch.zeros(1, 1, SYSTEM_STATE_DIM)).shape == (1, 4)
    torch.onnx.export(fpm, (torch.zeros(1, 1, SYSTEM_STATE_DIM),), os.path.join(out, "foot_model.onnx"),
                      input_names=["obs"], output_names=["pred"],
                      dynamic_axes={"obs": {0: "batch_size"}, "pred": {0: "batch_size"}}, dynamo=False)
    g = json.load(open(os.path.join(ROOT, "tgi", "src", "tgi", "deploy", "g1_gains.json")))
    cfg = {k: g[k] for k in ("kp", "kd", "effort_limit")}
    cfg.update({
        "interface": "fpm G1 locomotion env (released demo checkpoint)",
        "joint_names": ISAAC_JOINTS,
        "default_q": [next((v for p, v in DEFAULT_POSE.items() if re.fullmatch(p, j)), 0.0) for j in ISAAC_JOINTS],
        "action_scale": ACTION_SCALE, "control_dt": 0.02,
        "source": "fpm/demo/model_10000.pt, fpm/demo/foot_model_10002.pt",
    })
    json.dump(cfg, open(os.path.join(out, "deploy.json"), "w"), indent=1)
    print(f"exported demo policy and FPM to {out}")


if __name__ == "__main__":
    main()
