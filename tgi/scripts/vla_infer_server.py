"""VLA inference server — runs in the StarVLA venv and serves action chunks over a socket.

The trained VLA (pi0.5 or QwenGR00T) cannot be loaded inside the Isaac Lab process: the two
venvs pin different torch (2.11 vs 2.6) and transformers (5.10 vs 4.57) versions.  This server
keeps the policy in the StarVLA process; ``tgi/scripts/rollout_vla.py`` drives the Isaac Lab sim in its
own process and talks to it over localhost.

Protocol (both directions): 8-byte little-endian payload length, then a pickled dict.

  request : {ego: jpeg bytes, follow: jpeg bytes, state: np.float32[32], lang: str}
  response: {actions: np.float32[horizon, 29], ok: True}   # de-normalised joint targets [rad]

Usage:
  python tgi/scripts/vla_infer_server.py \
      --config <starvla>/examples/simBenchmarks/TerrainGroundedImagination/train_files/qwengr00t_tgi_g1.yaml \
      --checkpoint artifacts/vla_logs/qwengr00t_tgi_g1/<ts>/checkpoints/steps_5000_pytorch_model.pt \
      --stats artifacts/vla_logs/qwengr00t_tgi_g1/<ts>/dataset_statistics.json \
      --port 5601
"""

import argparse
import io
import json
import pickle
import socket
import struct
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from starVLA.model.framework.base_framework import build_framework
from starVLA.model.framework.share_tools import apply_config_compat


def recv_msg(conn):
    hdr = b""
    while len(hdr) < 8:
        part = conn.recv(8 - len(hdr))
        if not part:
            return None
        hdr += part
    (n,) = struct.unpack("<Q", hdr)
    data = b""
    while len(data) < n:
        part = conn.recv(n - len(data))
        if not part:
            return None
        data += part
    return pickle.loads(data)


def send_msg(conn, obj):
    data = pickle.dumps(obj)
    conn.sendall(struct.pack("<Q", len(data)) + data)


def load_statistics(path):
    """min/max per modality key from the StarVLA dataset_statistics.json."""
    d = json.load(open(path))["new_embodiment"]
    out = {}
    for mod in ("action", "state"):
        out[mod] = (np.asarray(d[mod]["min"], dtype=np.float32).ravel(),
                    np.asarray(d[mod]["max"], dtype=np.float32).ravel())
    return out


def normalize(x, lo, hi):
    return 2.0 * (x - lo) / np.maximum(hi - lo, 1e-6) - 1.0


def denormalize(x, lo, hi):
    return (x + 1.0) * 0.5 * (hi - lo) + lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--port", type=int, default=5601)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--action_scale", type=float, default=0.25,
                    help="env action -> joint target scale (must match env_cfg.actions.joint_pos.scale)")
    args = ap.parse_args()

    cfg = apply_config_compat(OmegaConf.load(args.config))
    model = build_framework(cfg).to(args.device).eval()
    if hasattr(model, "load_pretrained_checkpoint"):
        model.load_pretrained_checkpoint(args.checkpoint)
    else:
        sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        sd = sd.get("model_state_dict", sd) if isinstance(sd, dict) else sd
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[server] state_dict missing={len(missing)} unexpected={len(unexpected)}")
    print(f"[server] loaded {cfg.framework.name} from {args.checkpoint}")

    stats = load_statistics(args.stats)
    act_lo, act_hi = stats["action"]
    st_lo, st_hi = stats["state"]

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", args.port))
    srv.listen(1)
    print(f"[server] listening on 127.0.0.1:{args.port}", flush=True)

    while True:
        conn, _ = srv.accept()
        print("[server] client connected", flush=True)
        n_req = 0
        try:
            while True:
                req = recv_msg(conn)
                if req is None:
                    break
                t0 = time.time()
                ego = Image.open(io.BytesIO(req["ego"])).convert("RGB")
                follow = Image.open(io.BytesIO(req["follow"])).convert("RGB")
                state = normalize(np.asarray(req["state"], np.float32), st_lo, st_hi)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model.predict_action(
                        [{"image": [ego, follow], "lang": req["lang"], "state": state.reshape(1, -1)}]
                    )
                a = np.asarray(out["normalized_actions"], dtype=np.float32)
                a = a.reshape(a.shape[0], a.shape[1], -1)[0][:, : act_lo.shape[0]]  # (H, 29)
                actions = denormalize(a, act_lo, act_hi)
                send_msg(conn, {"actions": actions.astype(np.float32), "ok": True})
                n_req += 1
                if n_req % 10 == 0:
                    print(f"[server] {n_req} requests, last {time.time() - t0:.2f}s/infer", flush=True)
        finally:
            conn.close()
            print(f"[server] client gone after {n_req} requests", flush=True)


if __name__ == "__main__":
    main()
