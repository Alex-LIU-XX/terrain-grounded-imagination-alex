"""Collect VLA demonstration data (RGB + states + actions + language) with the official TGI policy.

The official 20k-iteration TGI export (``tgi/logs/official/export_020000``) rolls out the
``FPM-G1-Validate-Locomotion-v0`` environment (13 terrain columns, the paper's locomotion
validation suite) while two RGB cameras watch the robot:

* ``camera_ego``  - chest-mounted egocentric camera, 10 Hz, looking forward-down at the feet.
* ``camera_follow`` - trailing third-person camera on the pelvis, 5 Hz.

Each env records, at the full 50 Hz control rate: the 201-d policy observation, the 70-d
proprioceptive state, base/feet world poses, feet contacts and forces, the applied joint
targets and the policy's raw action.  Every episode (10 s) gets one velocity command which is
turned into a natural-language instruction ("walk forward at 0.8 m/s over the stepping stones").

Data is written as one ``.npz`` shard per episode, JPEG-compressed images stored as a flat
byte buffer + offset table (no pickle).  A ``index.jsonl`` line is appended per episode.

Usage (headless, needs the Isaac Lab venv):

  OMNI_KIT_ACCEPT_EULA=YES /root/isaac_l/bin/python tgi/scripts/collect_vla_data.py \
      --headless --enable_cameras --device cuda:0 \
      --checkpoint tgi/logs/official/export_020000/model_20000.pt \
      --num_envs 26 --num_steps 6000 --out artifacts/vla_data/runA
"""

import argparse
import json
import os
import sys
import time
import warnings

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="FPM-G1-Validate-Locomotion-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=26)
parser.add_argument("--num_steps", type=int, default=1100)
parser.add_argument("--out", type=str, default="artifacts/vla_data/run")
parser.add_argument("--episode_length_s", type=float, default=10.0)
parser.add_argument("--ang_vel_range", type=float, default=0.0,
                    help="Half-range of the yaw-rate command sampled per episode (0 keeps the"
                         " official validation protocol: no turning commands).")
parser.add_argument("--jpeg_quality", type=int, default=90)
parser.add_argument("--debug_frames", type=int, default=4,
                    help="Save this many raw PNG frames per camera at inspection time.")
parser.add_argument("--max_episodes", type=int, default=100000)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO_ROOT, "fpm", "scripts"))  # for `common.py`
# Isaac Lab 3.0's launcher has no --enable_cameras flag; the camera app experience (which loads
# omni.replicator.core) is selected only through this launcher keyword.
simulation_app = AppLauncher(args_cli, enable_cameras=True).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common import hydra_task_config, make_env_and_policy, terrain_column  # noqa: E402

import fpm.tasks  # noqa: F401  (registers the tasks)
from fpm.terrains import LOCOMOTION_TERRAIN_NAMES  # noqa: E402

CTRL_HZ = 50.0

# Cameras and language live in vla_common so other scripts can reuse them without
# re-triggering this module's AppLauncher side effect.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vla_common import command_to_language, make_camera_cfgs  # noqa: E402

CAMERA_EGO_CFG, CAMERA_FOLLOW_CFG = make_camera_cfgs()


class EpisodeBuffer:
    """Accumulates one env's episode on CPU and flushes it to an .npz shard."""

    def __init__(self, env_id: int):
        self.env_id = env_id
        self.clear()

    def clear(self):
        self.policy_obs, self.proprio, self.base_pose_w = [], [], []
        self.feet_pose_w, self.feet_pos_b, self.feet_contact, self.feet_force_w = [], [], [], []
        self.action, self.joint_pos_target, self.command, self.reward = [], [], [], []
        self.sim_time, self.done_kind = [], []
        self.ego = []  # (step_idx, jpeg_bytes, sim_time)
        self.follow = []
        self.lang_vel, self.lang, self.terrain_name = "", "", ""
        self.cmd_tuple = (0.0, 0.0, 0.0)

    def push_step(self, policy_obs, proprio, base_pose_w, feet_pose_w, feet_pos_b, feet_contact,
                  feet_force_w, action, joint_pos_target, command, sim_time):
        self.policy_obs.append(policy_obs)
        self.proprio.append(proprio)
        self.base_pose_w.append(base_pose_w)
        self.feet_pose_w.append(feet_pose_w)
        self.feet_pos_b.append(feet_pos_b)
        self.feet_contact.append(feet_contact)
        self.feet_force_w.append(feet_force_w)
        self.action.append(action)
        self.joint_pos_target.append(joint_pos_target)
        self.command.append(command)
        self.reward.append(0.0)
        self.sim_time.append(sim_time)
        self.done_kind.append(0)

    @staticmethod
    def _pack(frames):
        """[(step, jpeg, t)] -> flat buffer + offsets + step index + times."""
        if not frames:
            return (np.zeros(0, np.uint8), np.zeros(1, np.int64),
                    np.zeros(0, np.int64), np.zeros(0, np.float32))
        ptr = np.zeros(len(frames) + 1, np.int64)
        for i, (_, jpg, _) in enumerate(frames):
            ptr[i + 1] = ptr[i] + len(jpg)
        buf = np.concatenate([np.frombuffer(j, np.uint8) for _, j, _ in frames])
        steps = np.array([s for s, _, _ in frames], np.int64)
        times = np.array([t for _, _, t in frames], np.float32)
        return buf, ptr, steps, times

    def flush(self, out_dir: str, episode_id: int, meta_extra: dict) -> dict | None:
        T = len(self.action)
        if T < 10:  # too short to be useful
            self.clear()
            return None
        fall = int(self.done_kind[-1]) == 2
        ego_buf, ego_ptr, ego_step, ego_time = self._pack(self.ego)
        fol_buf, fol_ptr, fol_step, fol_time = self._pack(self.follow)
        meta = dict(
            episode_id=episode_id,
            env_id=self.env_id,
            num_steps=T,
            fps=CTRL_HZ,
            command=[float(x) for x in self.cmd_tuple],
            lang_vel=self.lang_vel,
            lang=self.lang,
            terrain=self.terrain_name,
            outcome="fall" if fall else "alive",
            num_ego_frames=len(ego_step),
            num_follow_frames=len(fol_step),
            **meta_extra,
        )
        path = os.path.join(out_dir, f"ep_{episode_id:06d}.npz")
        np.savez_compressed(
            path,
            policy_obs=np.stack(self.policy_obs).astype(np.float32),
            proprio=np.stack(self.proprio).astype(np.float32),
            base_pose_w=np.stack(self.base_pose_w).astype(np.float32),
            feet_pose_w=np.stack(self.feet_pose_w).astype(np.float32),
            feet_pos_b=np.stack(self.feet_pos_b).astype(np.float32),
            feet_contact=np.stack(self.feet_contact).astype(np.float32),
            feet_force_w=np.stack(self.feet_force_w).astype(np.float32),
            action=np.stack(self.action).astype(np.float32),
            joint_pos_target=np.stack(self.joint_pos_target).astype(np.float32),
            command=np.stack(self.command).astype(np.float32),
            reward=np.stack(self.reward).astype(np.float32),
            sim_time=np.array(self.sim_time, np.float32),
            done_kind=np.array(self.done_kind, np.int8),
            img_ego_jpeg=ego_buf,
            img_ego_ptr=ego_ptr,
            img_ego_step=ego_step,
            img_ego_time=ego_time,
            img_follow_jpeg=fol_buf,
            img_follow_ptr=fol_ptr,
            img_follow_step=fol_step,
            img_follow_time=fol_time,
            meta=json.dumps(meta),
        )
        summary = dict(path=path, **{k: meta[k] for k in
                                     ("episode_id", "env_id", "num_steps", "command", "lang", "terrain", "outcome",
                                      "num_ego_frames", "num_follow_frames")})
        self.clear()
        return summary


def main():
    @hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    def run(env_cfg, agent_cfg):
        out_dir = os.path.abspath(args_cli.out)
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(os.path.join(out_dir, "debug"), exist_ok=True)

        # ---- env config: official validation protocol + cameras -------------------
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.scene.camera_ego = CAMERA_EGO_CFG
        env_cfg.scene.camera_follow = CAMERA_FOLLOW_CFG
        env_cfg.episode_length_s = args_cli.episode_length_s
        from isaaclab.sim.spawners.materials import PreviewSurfaceCfg

        env_cfg.scene.terrain.visual_material = PreviewSurfaceCfg(diffuse_color=(0.32, 0.33, 0.35),
                                                                 roughness=0.6, metallic=0.0)
        # the sky dome is bright (intensity 750) and the terrain is white, which clips the RGB
        env_cfg.scene.sky_light.spawn.intensity = 350.0
        cmd_cfg = env_cfg.commands.base_velocity
        cmd_cfg.debug_vis = False  # the command arrows/ball would show up in the RGB frames
        cmd_cfg.resampling_time_range = (args_cli.episode_length_s, args_cli.episode_length_s)
        if args_cli.ang_vel_range > 0.0:
            cmd_cfg.ranges.ang_vel_z = (-args_cli.ang_vel_range, args_cli.ang_vel_range)
        # official full-validation protocol: zero the startup randomization
        env_cfg.events.base_com.params["com_range"]["x"] = [0.0, 0.0]
        env_cfg.events.base_com.params["com_range"]["y"] = [0.0, 0.0]
        env_cfg.events.base_com.params["com_range"]["z"] = [0.0, 0.0]
        env_cfg.events.default_joint_pos_offset.params["position_range"] = [0.0, 0.0]

        env, policy, run_dir = make_env_and_policy(
            args_cli.task, env_cfg, agent_cfg, args_cli.checkpoint, args_cli.device
        )
        u = env.unwrapped
        n = u.num_envs
        device = u.device
        print(f"[INFO] num_envs={n} device={device}")

        import cv2  # after app start; isaacsim ships a headless opencv
        from concurrent.futures import ThreadPoolExecutor
        from PIL import Image
        pool = ThreadPoolExecutor(max_workers=8)

        def encode_jpegs(rgba_np: np.ndarray) -> list[bytes]:
            return list(pool.map(
                lambda a: cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, args_cli.jpeg_quality])[1].tobytes(),
                rgba_np))

        foot_ids, _ = u.scene["contact_forces"].find_bodies(".*ankle_roll.*")
        terrain_ids = terrain_column(env).cpu()
        buffers = [EpisodeBuffer(i) for i in range(n)]
        episode_id = 0
        index_fh = open(os.path.join(out_dir, "index.jsonl"), "a")
        stats = {"episodes": 0, "falls": 0, "t0": time.time(), "last_print": time.time()}

        ep_step = torch.zeros(n, dtype=torch.long)
        sim_t = 0.0
        last_ego_frame = torch.full((n,), -1, dtype=torch.long, device=device)
        last_fol_frame = torch.full((n,), -1, dtype=torch.long, device=device)

        def set_episode_metadata(env_i: int):
            """Language/terrain for the episode that is about to (or just) start."""
            cmd = u.command_manager.get_command("base_velocity")[env_i, :3].float().cpu()
            buf = buffers[env_i]
            buf.cmd_tuple = tuple(cmd.tolist())
            buf.terrain_name = LOCOMOTION_TERRAIN_NAMES.get(
                int(terrain_ids[env_i]), f"terrain_{int(terrain_ids[env_i])}")
            buf.lang_vel, buf.lang = command_to_language(
                cmd[0].item(), cmd[1].item(), cmd[2].item(), buf.terrain_name)

        def record_frames(step_idx_ahead: torch.Tensor):
            """Read camera buffers; new frames are attributed to ``step_idx_ahead`` per env."""
            nonlocal last_ego_frame, last_fol_frame
            ego_cam, fol_cam = u.scene["camera_ego"], u.scene["camera_follow"]
            ego_rgb = ego_cam.data.output["rgb"]  # lazy-updates due sensors first
            fol_rgb = fol_cam.data.output["rgb"]
            ego_frame = ego_cam.frame.torch.clone()
            fol_frame = fol_cam.frame.torch.clone()
            new_ego = (ego_frame != last_ego_frame).nonzero(as_tuple=False).squeeze(-1)
            new_fol = (fol_frame != last_fol_frame).nonzero(as_tuple=False).squeeze(-1)
            last_ego_frame, last_fol_frame = ego_frame, fol_frame
            if len(new_ego):
                jpgs = encode_jpegs(ego_rgb.torch[new_ego].cpu().numpy()[..., :3])
                for env_i, jpg in zip(new_ego.tolist(), jpgs):
                    buffers[env_i].ego.append((int(step_idx_ahead[env_i]), jpg, float(sim_t)))
            if len(new_fol):
                jpgs = encode_jpegs(fol_rgb.torch[new_fol].cpu().numpy()[..., :3])
                for env_i, jpg in zip(new_fol.tolist(), jpgs):
                    buffers[env_i].follow.append((int(step_idx_ahead[env_i]), jpg, float(sim_t)))

        def flush_env(env_i: int):
            nonlocal episode_id
            summary = buffers[env_i].flush(out_dir, episode_id, dict(
                sim_dt=float(u.step_dt), checkpoint=os.path.abspath(args_cli.checkpoint)))
            if summary is not None:
                index_fh.write(json.dumps(summary) + "\n")
                index_fh.flush()
                episode_id += 1
                stats["episodes"] += 1
                stats["falls"] += int(summary["outcome"] == "fall")

        warnings.filterwarnings("ignore", message=".*total contact force.*")
        obs = env.get_observations()
        print(f"[INFO] policy obs dim: {obs['policy'].shape[-1]}")
        for i in range(n):
            set_episode_metadata(i)  # first episode's language
        record_frames(ep_step.clone())  # frame at t=0

        if args_cli.debug_frames > 0:
            for cam_name in ("camera_ego", "camera_follow"):
                rgb = u.scene[cam_name].data.output["rgb"].torch.cpu().numpy()
                for k in range(min(args_cli.debug_frames, n)):
                    Image.fromarray(rgb[k][..., :3]).save(
                        os.path.join(out_dir, "debug", f"{cam_name}_env{k}.png"))

        for step in range(args_cli.num_steps):
            with torch.inference_mode():
                action = policy(obs)  # (N, 29) raw policy action
            # ---- record the source state of the transition (before stepping) --------
            sys_state = obs["system_state"].float().cpu()
            sys_pose = obs["system_pose"].float().cpu()
            sys_contact = obs["system_contact"].float().cpu()
            feet_force = u.scene["contact_forces"].data.net_forces_w.torch[:, foot_ids, :].reshape(n, -1).float().cpu()
            jpt = u.scene["robot"].data.joint_pos_target.torch.float().cpu()
            pol = obs["policy"].float().cpu()
            act = action.float().cpu()
            for i in range(n):
                buffers[i].push_step(
                    policy_obs=pol[i], proprio=sys_state[i],
                    base_pose_w=sys_pose[i, :7], feet_pose_w=sys_pose[i, 7:21],
                    feet_pos_b=sys_pose[i, 21:27], feet_contact=sys_contact[i],
                    feet_force_w=feet_force[i], action=act[i], joint_pos_target=jpt[i],
                    command=sys_state[i, 9:12], sim_time=sim_t)
            # ---- step ------------------------------------------------------------------
            with torch.inference_mode():
                obs, rew, dones, extras = env.step(action)
            sim_t += float(u.step_dt)
            done_mask = dones.bool().cpu()
            term = extras.get("terminated", None)
            term_mask = term.bool().cpu() if term is not None else torch.zeros_like(done_mask)
            rew_cpu = rew.float().cpu()
            for i in done_mask.nonzero(as_tuple=False).squeeze(-1).tolist():
                buffers[i].reward[-1] = float(rew_cpu[i])
                buffers[i].done_kind[-1] = 2 if bool(term_mask[i]) else 1  # 2 = fall, 1 = timeout
            # frames rendered during this step show the state *after* the action
            record_frames(ep_step + 1)
            ep_step += 1
            # ---- flush finished episodes, then seed the next one -----------------------
            for i in done_mask.nonzero(as_tuple=False).squeeze(-1).tolist():
                flush_env(i)
                ep_step[i] = 0
                set_episode_metadata(i)
            stats["steps"] = step + 1
            if time.time() - stats["last_print"] > 30.0:
                dt = time.time() - stats["t0"]
                print(f"[INFO] sim_steps={step + 1}/{args_cli.num_steps} episodes={stats['episodes']} "
                      f"falls={stats['falls']} wall={dt / 60:.1f} min rate={(step + 1) / dt:.2f} it/s", flush=True)
                stats["last_print"] = time.time()
            if stats["episodes"] >= args_cli.max_episodes:
                print("[INFO] reached --max_episodes, stopping")
                break

        for i in range(n):
            flush_env(i)
        index_fh.close()
        pool.shutdown()
        print(f"[INFO] done: {stats['episodes']} episodes ({stats['falls']} falls) -> {out_dir}")
        env.close()

    run()


if __name__ == "__main__":
    main()
    simulation_app.close()
