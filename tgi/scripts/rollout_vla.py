"""Closed-loop rollout of a trained VLA policy in Isaac Lab, recorded to video.

The policy lives in another process (see ``tgi/scripts/vla_infer_server.py``) because the StarVLA and
Isaac Lab venvs pin incompatible torch/transformers versions. This script:

  1. builds the same environment + cameras as ``collect_vla_data.py`` (1 env, chosen terrain column),
  2. every ``--infer_every`` control steps sends (ego jpeg, follow jpeg, 32-d state, instruction)
     to the inference server and gets a 16-step joint-target chunk back,
  3. converts the first target to an env action ``(target - default_joint_pos) / scale`` and steps,
  4. saves annotated frames and muxes them into an mp4 with ffmpeg.

The control interface is deliberately configurable, because the interesting question is not only
"did the policy learn the right action" but "can a 10 Hz action interface steer a biped at all":

  --teacher-control     reference rollout of the official TGI policy
  --infer-every N       re-plan every N control steps (1 = 50 Hz, 5 = 10 Hz)
  --interp              interpolate between plans instead of zero-order hold
  --vla-chunk-steps N   consume the 16-step VLA chunk sequentially
  --mix-alpha A         hierarchical probe: A*VLA + (1-A)*teacher action

Usage (inference server must already be listening):
  OMNI_KIT_ACCEPT_EULA=YES /root/isaac_l/bin/python tgi/scripts/rollout_vla.py \
      --teacher tgi/logs/official/export_020000/model_20000.pt \
      --num-envs 4 --server-port 5601 --terrain-col 6 --pin-terrain \
      --steps 300 --speed 0.5 --out artifacts/videos/rollout.mp4
"""

import argparse
import io
import os
import pickle
import socket
import struct
import subprocess
import sys
import tempfile
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="FPM-G1-Validate-Locomotion-v0")
parser.add_argument("--teacher", type=str, required=True,
                    help="official TGI exporter used for the velocity command / FPM obs")
parser.add_argument("--server-port", type=int, default=5601)
parser.add_argument("--terrain-col", type=int, default=6, help="0..12, see LOCOMOTION_TERRAIN_NAMES")
parser.add_argument("--num-envs", type=int, default=1, help="envs in the sim (only env 0 is recorded)")
parser.add_argument("--pin-terrain", action="store_true",
                    help="pin the single env to --terrain-col (default: keep the env's natural assignment)")
parser.add_argument("--steps", type=int, default=500, help="control steps (50 Hz) to record")
parser.add_argument("--infer-every", type=int, default=5, help="re-plan every N control steps (10 Hz at 5)")
parser.add_argument("--speed", type=float, default=0.6, help="forward velocity command [m/s]")
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--fps", type=int, default=25)
parser.add_argument("--frames-dir", type=str, default=os.path.join(tempfile.gettempdir(), "vla_frames"))
parser.add_argument("--verbose", action="store_true", help="print per-step diagnostics")
parser.add_argument("--target-smoothing", type=float, default=0.0,
                    help="EMA factor for the new target chunk: target = a*new + (1-a)*prev (0 disables)")
parser.add_argument("--max-target-step", type=float, default=0.0,
                    help="clamp |target - previous target| per replan to this many radians (0 disables)")
parser.add_argument("--interp", action="store_true",
                    help="linearly interpolate joint targets between plans instead of zero-order hold")
parser.add_argument("--vla-chunk-steps", type=int, default=0,
                    help="consume N control steps per action-chunk element (0 = old behaviour: "
                         "use chunk[0] and re-plan every --infer-every steps)")
parser.add_argument("--pin-spawn", action="store_true",
                    help="freeze the spawn pose (note: the terrain origin itself can be a bad stand point)")
parser.add_argument("--mix-alpha", type=float, default=0.0,
                    help="0 = pure teacher (balanced), 1 = pure VLA; in between the VLA target is "
                         "blended over the teacher's 50 Hz action (hierarchical control probe)")
parser.add_argument("--teacher-control", action="store_true",
                    help="drive with the official TGI policy instead of the VLA (reference video)")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO_ROOT, "fpm", "scripts"))
simulation_app = AppLauncher(args_cli, enable_cameras=True).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from common import hydra_task_config, make_env_and_policy  # noqa: E402

import fpm.tasks  # noqa: F401  (registers the tasks)
from fpm.terrains import LOCOMOTION_TERRAIN_NAMES  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vla_common import command_to_language, make_camera_cfgs  # noqa: E402

CAMERA_EGO_CFG, CAMERA_FOLLOW_CFG = make_camera_cfgs()

# ---------------------------------------------------------------- socket client


def send_msg(sock, obj):
    data = pickle.dumps(obj)
    sock.sendall(struct.pack("<Q", len(data)) + data)


def recv_msg(sock):
    hdr = b""
    while len(hdr) < 8:
        part = sock.recv(8 - len(hdr))
        if not part:
            raise RuntimeError("server closed")
        hdr += part
    (n,) = struct.unpack("<Q", hdr)
    data = b""
    while len(data) < n:
        part = sock.recv(n - len(data))
        if not part:
            raise RuntimeError("server closed")
        data += part
    return pickle.loads(data)


def jpeg_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def annotate(ego: np.ndarray, follow: np.ndarray, text: str, sub: str) -> np.ndarray:
    """Side-by-side frame: follow view (larger) with the ego view inset top-left."""
    h = max(follow.shape[0], ego.shape[0])
    canvas = np.zeros((h + 44, follow.shape[1], 3), np.uint8)
    canvas[: follow.shape[0], : follow.shape[1]] = follow
    eh, ew = ego.shape[:2]
    canvas[:eh, :ew] = ego
    img = Image.fromarray(canvas)
    d = ImageDraw.Draw(img)
    d.rectangle([0, h, canvas.shape[1], canvas.shape[0]], fill=(20, 20, 20))
    d.text((6, h + 6), text[:110], fill=(255, 255, 255))
    d.text((6, h + 24), sub[:110], fill=(180, 220, 255))
    return np.array(img)


def main():
    @hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    def run(env_cfg, agent_cfg):
        out_path = os.path.abspath(args_cli.out)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        frames_dir = args_cli.frames_dir
        os.makedirs(frames_dir, exist_ok=True)
        for f in os.listdir(frames_dir):
            if f.endswith(".png"):
                os.remove(os.path.join(frames_dir, f))

        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.scene.camera_ego = CAMERA_EGO_CFG
        env_cfg.scene.camera_follow = CAMERA_FOLLOW_CFG
        env_cfg.episode_length_s = max(args_cli.steps / 50.0 + 1.0, 12.0)
        cmd_cfg = env_cfg.commands.base_velocity
        cmd_cfg.debug_vis = False
        # pin the velocity command to the SAME value the VLA is instructed with; otherwise the
        # teacher tracks a random command while the VLA follows the fixed instruction and the two
        # fight each other in mix mode.
        cmd_cfg.ranges.lin_vel_x = (args_cli.speed, args_cli.speed)
        cmd_cfg.ranges.lin_vel_y = (0.0, 0.0)
        cmd_cfg.ranges.ang_vel_z = (0.0, 0.0)
        cmd_cfg.rel_standing_envs = 0.0
        cmd_cfg.rel_turning_envs = 0.0
        cmd_cfg.resampling_time_range = (1e9, 1e9)  # hold one command for the whole clip
        if args_cli.pin_spawn:
            env_cfg.events.reset_base.params["pose_range"].update({"x": (0.0, 0.0), "y": (0.0, 0.0),
                                                                   "yaw": (0.0, 0.0)})
        env_cfg.events.base_com.params["com_range"]["x"] = [0.0, 0.0]
        env_cfg.events.base_com.params["com_range"]["y"] = [0.0, 0.0]
        env_cfg.events.base_com.params["com_range"]["z"] = [0.0, 0.0]
        env_cfg.events.default_joint_pos_offset.params["position_range"] = [0.0, 0.0]

        env, teacher, _ = make_env_and_policy(
            args_cli.task, env_cfg, agent_cfg, args_cli.teacher, args_cli.device
        )
        u = env.unwrapped
        device = u.device
        # pin the single env to the requested terrain column and reset onto it
        col = int(np.clip(args_cli.terrain_col, 0, len(LOCOMOTION_TERRAIN_NAMES) - 1))
        if args_cli.pin_terrain:
            try:
                lvl = int(u.scene.terrain.terrain_levels[0].item())
            except Exception:
                lvl = 0
            print(f"[rollout] pinning: level={lvl} col={col} "
                  f"origins_before={u.scene.terrain.env_origins[0].tolist()}", flush=True)
            # only env 0 is pinned (the others keep their natural assignment and run the teacher)
            u.scene.terrain.terrain_types[0] = col
            u.scene.terrain.env_origins[0] = u.scene.terrain.terrain_origins[lvl, col].to(device)
            env.reset()
        print(f"[rollout] robot_root={u.scene['robot'].data.root_pos_w.torch[0].tolist()} "
              f"terrain_types={u.scene.terrain.terrain_types.tolist()}", flush=True)
        terrain = LOCOMOTION_TERRAIN_NAMES[col]

        scale = float(u.action_manager.get_term("joint_pos")._scale) if hasattr(
            u.action_manager.get_term("joint_pos"), "_scale") else float(env_cfg.actions.joint_pos.scale)
        default_joint = u.scene["robot"].data.default_joint_pos.torch.clone()

        sock = None
        if not args_cli.teacher_control:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            for _ in range(60):
                try:
                    sock.connect(("127.0.0.1", args_cli.server_port))
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError(f"could not connect to inference server on {args_cli.server_port}")
        print(f"[rollout] connected; terrain={terrain} scale={scale} mode="
              f"{'teacher' if args_cli.teacher_control else 'vla'}", flush=True)

        # one fixed instruction for the whole clip, rendered from the velocity command
        vx = args_cli.speed
        lang_vel, lang_terrain = command_to_language(vx, 0.0, 0.0, terrain)
        lang = lang_terrain
        n = 1
        frame_id = 0
        n_infer = 0
        infer_ms = []
        vel_err = []

        def grab():
            ego = u.scene["camera_ego"].data.output["rgb"].torch[0, :, :, :3].cpu().numpy()
            fol = u.scene["camera_follow"].data.output["rgb"].torch[0, :, :, :3].cpu().numpy()
            return ego, fol

        obs = env.get_observations()
        schedule = None      # (K, 29) joint targets for the next K control steps
        plan_idx = 0
        prev_target = None

        def make_schedule(new_target, k_steps):
            """Build a (k_steps, 29) per-control-step target schedule ending at new_target."""
            nonlocal prev_target
            new_target = new_target.reshape(-1)  # (29,)
            if args_cli.interp and prev_target is not None and k_steps > 1:
                d = new_target - prev_target
                seq = torch.stack([prev_target + d * (float(i + 1) / k_steps) for i in range(k_steps)])
            else:
                seq = new_target.unsqueeze(0).expand(k_steps, -1).clone()
            prev_target = seq[-1].clone()
            return seq

        for step in range(args_cli.steps):
            need_plan = schedule is None or plan_idx >= schedule.shape[0]
            if need_plan:
                if args_cli.teacher_control:
                    with torch.inference_mode():
                        a = teacher(obs)
                    new_t = default_joint[0] + scale * a[0]
                    schedule = make_schedule(new_t, args_cli.infer_every)
                else:
                    sys_state = obs["system_state"].float()[0].cpu().numpy()
                    state32 = np.concatenate([sys_state[12:41], sys_state[9:12]]).astype(np.float32)
                    ego, fol = grab()
                    t0 = time.time()
                    send_msg(sock, dict(ego=jpeg_bytes(ego), follow=jpeg_bytes(fol), state=state32, lang=lang))
                    resp = recv_msg(sock)
                    infer_ms.append((time.time() - t0) * 1000)
                    n_infer += 1
                    chunk = np.asarray(resp["actions"], np.float32)  # (16, 29) joint targets [rad]
                    chunk = torch.as_tensor(chunk, dtype=torch.float32, device=device)
                    if args_cli.vla_chunk_steps > 0:
                        # walk the chunk: each element covers `vla_chunk_steps` control steps
                        k = args_cli.vla_chunk_steps
                        first = chunk[0]
                        if args_cli.target_smoothing > 0 and prev_target is not None:
                            first = args_cli.target_smoothing * first + (1 - args_cli.target_smoothing) * prev_target
                        schedule = make_schedule(first, k)
                        for i in range(1, chunk.shape[0]):
                            nxt = chunk[i]
                            if args_cli.max_target_step > 0:
                                nxt = schedule[-1] + torch.clamp(nxt - schedule[-1], -args_cli.max_target_step,
                                                                 args_cli.max_target_step)
                            schedule = torch.cat([schedule, make_schedule(nxt, k)], dim=0)
                    else:
                        first = chunk[0]
                        if args_cli.target_smoothing > 0 and prev_target is not None:
                            first = args_cli.target_smoothing * first + (1 - args_cli.target_smoothing) * prev_target
                        if args_cli.max_target_step > 0 and prev_target is not None:
                            first = prev_target + torch.clamp(first - prev_target,
                                                              -args_cli.max_target_step, args_cli.max_target_step)
                        schedule = make_schedule(first, args_cli.infer_every)
                plan_idx = 0
            target = schedule[plan_idx]
            plan_idx += 1
            vla_action = torch.clamp((target.unsqueeze(0) - default_joint[0:1]) / max(scale, 1e-6), -100.0, 100.0)
            if args_cli.mix_alpha > 0.0 and not args_cli.teacher_control:
                # hierarchical: the teacher keeps balance at 50 Hz, the VLA shifts the intent
                with torch.inference_mode():
                    a_teacher = teacher(obs)
                action = (1.0 - args_cli.mix_alpha) * a_teacher + args_cli.mix_alpha * vla_action
                if args_cli.num_envs > 1:
                    action = torch.cat([action[0:1], a_teacher[1:].clone()], dim=0)
            elif (not args_cli.teacher_control) and args_cli.num_envs > 1:
                with torch.inference_mode():
                    base = teacher(obs)
                action = torch.cat([vla_action, base[1:].clone()], dim=0)
            else:
                action = vla_action
            with torch.inference_mode():
                obs, rew, dones, extras = env.step(action)

            if args_cli.verbose and step < 3:
                po = obs["policy"][0].float()
                print(f"[diag] obs policy[{po.shape[0]}] body_mean={po[:99].mean():+.3f} "
                      f"body_std={po[:99].std():.3f} patch_abs_mean={po[99:].abs().mean():.3f} "
                      f"patch_abs_max={po[99:].abs().max():.3f}", flush=True)
            if args_cli.verbose and step % 10 == 0:
                z = float(u.scene["robot"].data.root_pos_w.torch[0, 2])
                gz = float(obs["system_state"][0, 8])
                tm = getattr(u, "termination_manager", None)
                active = getattr(tm, "active_terms", None)
                print(f"[diag] step={step:3d} base_z={z:.2f} gravity_z={gz:+.2f} "
                      f"dones={bool(dones[0])} active_terms={active}", flush=True)
            v_now = float(u.scene["robot"].data.root_lin_vel_b.torch[0, 0])
            vel_err.append(v_now - vx)
            ego, fol = grab()
            if step % 2 == 0:  # save at 25 Hz
                vel = u.scene["robot"].data.root_lin_vel_b.torch[0, :2].cpu().numpy()
                frame = annotate(
                    ego, fol, f"[{terrain}] {lang}",
                    f"t={step * 0.02:4.1f}s  v=({vel[0]:+.2f},{vel[1]:+.2f}) m/s  "
                    f"cmd vx={vx:+.1f}  infer={np.mean(infer_ms) if infer_ms else 0:.0f}ms")
                Image.fromarray(frame).save(os.path.join(frames_dir, f"f_{frame_id:05d}.png"))
                frame_id += 1
            if bool(dones[0]):
                print(f"[rollout] extras keys={list(extras.keys())} time_outs={extras.get('time_outs')} "
                      f"episode_len={u.episode_length_buf[0].item()}", flush=True)
                term = extras.get("terminated", None)
                fell = bool(term[0]) if term is not None else None
                print(f"[rollout] episode ended at step {step} (terminated={fell})", flush=True)
                break

        if sock is not None:
            sock.close()
        print(f"[rollout] {frame_id} frames, {n_infer} inferences, "
              f"mean {np.mean(infer_ms):.0f} ms/inference, "
              f"speed_err={np.mean(np.abs(vel_err)):.3f} m/s", flush=True)
        if frame_id:
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args_cli.fps),
                "-i", os.path.join(frames_dir, "f_%05d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out_path,
            ]
            subprocess.run(cmd, check=True)
            print(f"[rollout] wrote {out_path}", flush=True)
        env.close()

    run()


if __name__ == "__main__":
    main()
    simulation_app.close()
