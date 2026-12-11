"""MuJoCo substitute for ``tgi.env.sim.IsaacLocoSim`` (same public interface, same state/action conventions).

Robot: Unitree's G1 (29 DoF) from ``tgi/assets/unitree_g1``.  Terrain: the 2.5D bank of ``terrain.TerrainBank``, used
both as the MuJoCo height field and as the differentiable heightmap.  Physics and control follow the deployment
controller of the repository: 50 Hz control (20 ms), 200 Hz physics (4 substeps), PD torques
``kp (q0 + 0.25 a - q) - kd qd`` clipped to the effort limits, up to 4 physics steps (20 ms) of actuation lag,
encoder bias (observation only), pushes; contact labels are the per-foot net contact wrench averaged over the
control step, as ``net_forces_w_history`` in the base env.
"""

from __future__ import annotations

import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from tgi.constants import G1_MJCF, MAX_LAG, NUM_J
from tgi.env.sgs import SuccessGuidedSampler
from tgi.mdp.heightmap import HeightMap
from tgi.mdp.interface import DEFAULT_POSE, ACTION_SCALE

from .terrain import TerrainBank

ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tgi", "src", "tgi",
                      "assets", "unitree_g1")
SCENE = os.path.join(ASSETS, "g1_29dof.xml")  # Unitree's G1 with mesh colliders (the model sim2sim uses)
GAINS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tgi", "src", "tgi",
                     "deploy", "g1_gains.json")


def build_model(bank: TerrainBank) -> mujoco.MjModel:
    """Unitree's G1 (mesh colliders, motors) on a MuJoCo height field built from the terrain bank.

    The training MDP (FK, sole geometry, contact Jacobian) uses ``g1_kinematics.xml`` (the mjlab G1, capsule colliders).
    Its capsule feet generate hundreds of contacts against a triangulated height field, so the simulator uses the
    Unitree MJCF with 4 sphere contacts per sole instead, as the repository's own MuJoCo sim2sim does.
    """
    data, nrow, ncol, size, pos = bank.hfield()
    xml = f'''<mujoco>
<include file="{SCENE}"/>
<compiler meshdir="{os.path.join(ASSETS, 'meshes')}"/>
<asset><hfield name="terrain" nrow="{nrow}" ncol="{ncol}" size="{size[0]} {size[1]} {size[2]} {size[3]}"/></asset>
<worldbody><geom name="terrain" type="hfield" hfield="terrain" pos="{pos[0]} {pos[1]} {pos[2]}" group="2"
  friction="0.8 0.005 0.0001"/></worldbody>
</mujoco>'''
    m = mujoco.MjModel.from_xml_string(xml)
    m.opt.timestep = 0.005
    m.hfield_data[:] = data  # post-compile: the XML path does not renormalise, so this is the exact height image
    return m


class MujocoLocoSim:
    def __init__(self, num_envs: int, device: str, seed: int = 0, stones_share: float = 0.6,
                 push_interval_s=(1.0, 3.0), sgs_spawns: int = 1, sgs_dirs: int = 1, sgs_window: int = 16,
                 sgs_neighbor: float = 0.25, sgs_target: float = 0.8, pit_step: float = 0.0, phys: str = "",
                 rows: int = 4, cols: int = 8, tile: float = 8.0, res: float = 0.025, episode_s: float = 12.0,
                 threads: int = 12, pushes: bool = True, action_noise: float = 0.0, phys_hz: float = 250.0):
        self.device, self.N = device, num_envs
        self.seed = seed
        self.dt = 0.02
        self.decimation = max(1, int(round(self.dt * phys_hz)))
        self.sim_dt = self.dt / self.decimation
        self.max_ep_len = int(round(episode_s / self.dt))
        self.terrain_size = tile
        self.pushes = pushes
        self.bank = TerrainBank(rows=rows, cols=cols, tile=tile, res=res, seed=seed)
        self.m = build_model(self.bank)
        self.m.opt.timestep = self.sim_dt
        self.rows, self.cols = rows, cols
        self.d = [mujoco.MjData(self.m) for _ in range(num_envs)]
        self.threads = max(1, min(threads, num_envs))
        self._pool = ThreadPoolExecutor(max_workers=self.threads)

        # joint order: MJCF (the state and the actions), exactly as in the base env
        self.kin_model = mujoco.MjModel.from_xml_path(G1_MJCF)
        self.joint_names = [self.kin_model.joint(i).name for i in range(self.kin_model.njnt)
                            if self.kin_model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
        assert sorted(self.joint_names) == sorted(
            self.m.joint(i).name for i in range(self.m.njnt) if self.m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE)
        self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(n).id] for n in self.joint_names])
        self.vadr = np.array([self.m.jnt_dofadr[self.m.joint(n).id] for n in self.joint_names])
        self.act = np.array([[a for a in range(self.m.nu) if self.m.actuator_trnid[a, 0] == self.m.joint(n).id][0]
                             for n in self.joint_names])
        gains = json.load(open(GAINS))
        order = [gains["joint_names"].index(n) for n in self.joint_names]
        self.kp = np.array(gains["kp"])[order]
        self.kd = np.array(gains["kd"])[order]
        self.eff = np.array(gains["effort_limit"])[order]
        self.default_q_np = np.array([next((v for p, v in DEFAULT_POSE.items() if re.fullmatch(p, n)), 0.0)
                                      for n in self.joint_names], np.float32)
        self.default_q = torch.tensor(self.default_q_np, device=device)
        self.action_scale = torch.full((NUM_J,), ACTION_SCALE, device=device)
        lo = np.array([self.m.jnt_range[self.m.joint(n).id][0] for n in self.joint_names], np.float32)
        hi = np.array([self.m.jnt_range[self.m.joint(n).id][1] for n in self.joint_names], np.float32)
        self.soft_limits = (torch.tensor(lo, device=device), torch.tensor(hi, device=device))

        # feet / torso bodies
        self.feet = [self.m.body("left_ankle_roll_link").id, self.m.body("right_ankle_roll_link").id]
        self.torso = self.m.body("torso_link").id
        self.pelvis = self.m.body("pelvis").id
        self._prev_target = [np.zeros(NUM_J, np.float32) for _ in range(num_envs)]

        # curriculum over terrain cells x spawn patches x travel directions, as the base env's success-guided sampler
        self.sgs_spawns, self.sgs_dirs = sgs_spawns, sgs_dirs
        self.k = sgs_spawns * sgs_dirs
        self.col_type = torch.arange(cols, device=device)  # terrain family of a column
        col_of_config = torch.arange(rows * cols * self.k, device=device) // self.k % cols
        prev = torch.where(torch.arange(rows * cols * self.k, device=device) >= cols * self.k,
                           torch.arange(rows * cols * self.k, device=device) - cols * self.k, -1)
        self._sgs = SuccessGuidedSampler(rows * cols * self.k, device, group=col_of_config, prev=prev,
                                         group_prior=torch.full((cols,), 1.0 / cols, device=device),
                                         window=sgs_window, neighbor=sgs_neighbor, target=sgs_target)
        self.cfg_id = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.terrain_levels = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.terrain_types = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.start_xy = torch.zeros(num_envs, 2, device=device)
        self.cmd_dist = torch.zeros(num_envs, device=device)

        # domain randomisation that only shows up in the observations: encoder bias and actuation lag
        rng = np.random.default_rng(seed)
        self.bias = rng.uniform(-0.015, 0.015, (num_envs, NUM_J)).astype(np.float32)
        self.lag = rng.integers(0, MAX_LAG + 1, num_envs).astype(np.int64)
        self.a_prev = torch.zeros((num_envs, NUM_J), device=device)
        self.ep_ret = np.zeros(num_envs, np.float32)
        self.ep_len = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.t = np.zeros(num_envs, np.float32)
        self.next_push = rng.uniform(*push_interval_s, num_envs).astype(np.float32)
        self.push_interval = push_interval_s
        self.push_vel = np.array([0.5, 0.5, 0.4, 0.52, 0.52, 0.78], np.float32)
        self.heading = np.zeros(num_envs, np.float32)
        self.cmd_base = np.zeros((num_envs, 3), np.float32)
        self._rng = rng
        self.env = SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(
            terrain_levels=self.terrain_levels, terrain_types=self.terrain_types)))
        self.cfg = SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(
            terrain_generator=SimpleNamespace(size=(tile, tile),
                                              sub_terrains={f: object() for f in self.bank.families}))))
        self.extra_termination = None
        self.eval_tiles = None  # (N, 2) fixed (row, col) tiles for evaluation; None = success-guided sampling
        self.episode_stats: list[dict] = []
        self.max_force = np.zeros(num_envs, np.float32)
        self.vel_err_acc = np.zeros(num_envs, np.float32)
        self._reset(np.arange(num_envs))
        self.start_xy[:] = torch.as_tensor(self._root_xy()[:, :2], device=device)

    # ------------------------------------------------------------------ naming / config
    @property
    def terrain_names(self):
        return list(self.bank.families)

    def sgs_stats(self):
        return self._sgs.stats()

    def sgs_profile(self):
        P, p = self._sgs.probs().view(self.rows, self.cols, self.k), self._sgs.success_rate().view(self.rows, self.cols, self.k)
        n = self._sgs.count.view(self.rows, self.cols, self.k).float()
        out = {}
        for t in range(self.cols):
            Pt = P[:, t].sum(-1)
            out[t] = (p[:, t].mean(-1), Pt / Pt.sum().clamp(min=1e-12), n[:, t].mean(-1))
        return out

    # ------------------------------------------------------------------ terrain / MDP hooks
    def heightmap(self, device: str, res: float = 0.04):
        h = torch.tensor(self.bank.h, dtype=torch.float32, device=device)
        return HeightMap(h, (0.0, 0.0), res)

    def lava_mask(self, hm):
        return torch.tensor(self.bank.lava, dtype=torch.float32, device=hm.h.device)

    # ------------------------------------------------------------------ state
    def _root_xy(self):
        return np.array([[d.qpos[0], d.qpos[1]] for d in self.d], np.float32)

    def _states(self) -> np.ndarray:
        """(N, 71) state: p, quat(wxyz), v_w, w_w, q, qd (all MJCF order)."""
        out = np.empty((self.N, 3 + 4 + 3 + 3 + NUM_J + NUM_J), np.float32)
        for i, d in enumerate(self.d):
            R = d.xmat[self.pelvis].reshape(3, 3)
            out[i, :3] = d.qpos[:3]
            out[i, 3:7] = d.qpos[3:7]
            out[i, 7:10] = d.qvel[:3]
            out[i, 10:13] = R @ d.qvel[3:6]  # MuJoCo free-joint angular velocity is body-local
            out[i, 13:42] = d.qpos[self.qadr]
            out[i, 42:71] = d.qvel[self.vadr]
        return out

    def flat_state(self) -> torch.Tensor:
        return torch.as_tensor(self._states(), device=self.device)

    def state(self):
        from tgi.mdp.mdp import unflatten_state

        return unflatten_state(self.flat_state())

    def command(self) -> torch.Tensor:
        """Body-frame velocity command [vx, vy, wz]; wz is the heading controller's output."""
        yaw = np.zeros(self.N, np.float32)
        for i, d in enumerate(self.d):
            R = d.xmat[self.pelvis].reshape(3, 3)
            yaw[i] = math.atan2(R[1, 0], R[0, 0])
        err = np.arctan2(np.sin(self.heading - yaw), np.cos(self.heading - yaw))
        cmd = self.cmd_base.copy()
        cmd[:, 2] = np.clip(0.5 * err, -1.0, 1.0)
        return torch.as_tensor(cmd, device=self.device)

    def xi(self) -> torch.Tensor:
        xi = np.zeros((self.N, 38), np.float32)
        xi[:, 0] = 0.8  # foot friction (fixed: one model for all environments)
        xi[:, 4:4 + NUM_J] = self.bias
        xi[:, 4 + NUM_J] = 0.2  # joint friction
        xi[:, 4 + NUM_J + 2] = 1.0  # armature scale
        xi[:, 4 + NUM_J + 3] = self.lag
        return torch.as_tensor(xi, device=self.device)

    # ------------------------------------------------------------------ physics
    def _forward_envs(self, ids, q_target, f_acc):
        """One control step for environment ``ids``: 4 physics substeps with PD torques and actuation lag."""
        for i in ids:
            d = self.d[i]
            prev_target = self._prev_target[i]
            f = np.zeros((2, 3), np.float32)
            for k in range(self.decimation):
                target = self.default_q_np + ACTION_SCALE * (prev_target if k < self.lag[i] else q_target[i])
                tau = np.clip(self.kp * (target - d.qpos[self.qadr]) - self.kd * d.qvel[self.vadr], -self.eff, self.eff)
                d.ctrl[self.act] = tau
                mujoco.mj_step(self.m, d)
                f += self._foot_force(d)
            self._prev_target[i] = q_target[i]
            f_acc[i] = f / self.decimation

    def _foot_force(self, d) -> np.ndarray:
        f = np.zeros((2, 3), np.float32)
        for ci in range(d.ncon):
            c = d.contact[ci]
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if b1 not in self.feet and b2 not in self.feet:
                continue
            w = np.zeros(6)
            mujoco.mj_contactForce(self.m, d, ci, w)
            fw = c.frame.reshape(3, 3) @ w[:3]
            for fi, fb in enumerate(self.feet):
                if b1 == fb:
                    f[fi] += fw
                elif b2 == fb:
                    f[fi] -= fw
        return f

    def pre_step(self):
        push = self.t >= self.next_push
        ids = np.nonzero(push)[0]
        for i in ids:
            d = self.d[i]
            vel = d.qvel[:6].copy()
            vel += (2 * self._rng.random(6) - 1) * self.push_vel
            d.qvel[:6] = vel
            self.t[i] = 0.0
            self.next_push[i] = self._rng.uniform(*self.push_interval)
        return torch.as_tensor(push, device=self.device)

    def step(self, a: torch.Tensor) -> dict:
        """a: actions in MJCF joint order (q_target = q0 + 0.25 a)."""
        a_np = a.detach().float().cpu().numpy()
        if a_np.ndim != 2:
            raise ValueError(a_np.shape)
        cmd = self.command()
        xi = self.xi()
        a_prev = self.a_prev.clone()
        s = self.flat_state()
        self.cmd_dist += cmd[:, :2].norm(dim=-1) * self.dt
        f_acc = np.zeros((self.N, 2, 3), np.float32)
        ids = list(range(self.N))
        chunk = max(1, math.ceil(self.N / self.threads))
        list(self._pool.map(lambda c: self._forward_envs(ids[c * chunk:(c + 1) * chunk], a_np, f_acc),
                            range(self.threads)))
        s1 = self.flat_state()
        f1 = torch.as_tensor(f_acc, device=self.device)
        c1 = (f1.norm(dim=-1) > 1.0).float()
        np.maximum(self.max_force, np.linalg.norm(f_acc, axis=-1).max(-1), out=self.max_force)
        from tgi.mdp.rotations import quat_to_mat

        R1 = quat_to_mat(s1[:, 3:7])
        v_b = (R1.transpose(-1, -2) @ s1[:, 7:10].unsqueeze(-1)).squeeze(-1)
        self.vel_err_acc += (v_b[:, :2] - cmd[:, :2]).norm(dim=-1).cpu().numpy()

        # terminations: tilt, the trainer's terrain terminations (hole / lava) and time-out
        term = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        q = s1[:, 3:7]
        up = q[:, 0] ** 2 - q[:, 1] ** 2 - q[:, 2] ** 2 + q[:, 3] ** 2  # R[2,2] from the wxyz quaternion
        term |= up < math.cos(0.7)
        if self.extra_termination is not None:
            from tgi.mdp.mdp import unflatten_state

            term |= self.extra_termination(unflatten_state(s1))
        ep_step = self.ep_len.to(torch.int32)
        self.ep_len += 1
        timeout = self.ep_len >= self.max_ep_len
        done = term | timeout
        ids_done = done.nonzero().flatten().tolist()
        out = {"s": s, "a": a.clone(), "a_prev": a_prev, "s1": s1, "c1": c1, "f1": f1, "cmd": cmd, "xi": xi,
               "r_sim": torch.zeros(self.N, device=self.device), "term": term.clone(), "done": done.clone(),
               "ep_step": ep_step}
        if ids_done:
            self._record(np.asarray(ids_done))
            out["ep_len"] = self.ep_len[ids_done].float()
            out["ep_ret"] = torch.as_tensor(self.ep_ret[ids_done].copy(), device=self.device)
            out["ep_level"] = self.terrain_levels[ids_done].clone()
            out["ep_type"] = self.col_type[(self.terrain_types[ids_done] % self.cols)].clone()
            out["ep_ids"] = torch.as_tensor(ids_done, device=self.device)
            out["episode_log"] = {"Episode_Termination/tilt": torch.as_tensor(
                term[ids_done].float().mean().item(), device=self.device)}
            self.ep_len[ids_done] = 0
            self.t[ids_done] = 0.0
            self.cmd_dist[ids_done] = 0.0
            self._reset(np.asarray(ids_done))
            self.start_xy[torch.as_tensor(ids_done, device=self.device)] = torch.as_tensor(
                self._root_xy()[ids_done], device=self.device)
        self.a_prev = a.clone()
        self.t += self.dt
        if self.pushes:
            self.pre_step()
        out["log_step"] = {}
        return out

    # ------------------------------------------------------------------ episodes / curriculum
    def _root_pose(self, i):
        d = self.d[i]
        return d.qpos[:3].copy(), d.qpos[3:7].copy(), d.xmat[1].reshape(3, 3)

    def _reset(self, ids):
        ns = self._sgs.sample(len(ids)).tolist()
        for i, n in zip(ids, ns):
            fixed = self.eval_tiles[i] if self.eval_tiles is not None else None
            if fixed is not None:
                r, c = int(fixed[0]), int(fixed[1])
                n = r * self.cols * self.k + c * self.k
            self.cfg_id[i] = n
            c = n // self.k % self.cols
            r = n // (self.cols * self.k)
            self.terrain_levels[i] = r
            self.terrain_types[i] = c
            x, y = self.bank.world_spawn(r, c)
            x += self._rng.uniform(-0.05, 0.05)
            y += self._rng.uniform(-0.05, 0.05)
            yaw = self._rng.uniform(-math.pi, math.pi) if self.sgs_dirs > 1 else self._rng.uniform(-0.05, 0.05)
            z = self.bank.height_at(x, y) + 0.78
            d = self.d[i]
            d.qpos[:] = 0.0
            d.qvel[:] = 0.0
            d.qpos[:3] = [x, y, z]
            d.qpos[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
            d.qpos[self.qadr] = self.default_q_np
            d.qvel[:6] = (2 * self._rng.random(6) - 1) * np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1], np.float32)
            mujoco.mj_forward(self.m, d)
            self._prev_target[i] = np.zeros(NUM_J, np.float32)
            self.a_prev[i] = 0.0
            self.ep_len[i] = 0
            self.ep_ret[i] = 0.0
            self.t[i] = 0.0
            self.cmd_dist[i] = 0.0
            self.cmd_base[i] = [self._rng.uniform(0.4, 1.0), 0.0, 0.0]
            self.heading[i] = yaw + self._rng.uniform(-0.2, 0.2)
            self.next_push[i] = self._rng.uniform(*self.push_interval)
            self.bias[i] = self._rng.uniform(-0.015, 0.015, NUM_J)
            self.lag[i] = self._rng.integers(0, MAX_LAG + 1)
            self.max_force[i] = 0.0
            self.vel_err_acc[i] = 0.0

    def _record(self, ids):
        """Success-guided curriculum outcomes of the finishing episodes (before the reset)."""
        e = self.ep_len.cpu().numpy()[ids]
        xy = self._root_xy()[ids]
        dist = np.linalg.norm(xy - self.start_xy.cpu().numpy()[ids], axis=-1)
        time_left = np.maximum(self.max_ep_len - e, 0) * self.dt
        commanded = self.cmd_dist.cpu().numpy()[ids] + np.linalg.norm(self.cmd_base[ids, :2], axis=-1) * time_left
        walked = dist > np.clip(0.8 * commanded, None, self.terrain_size / 2)
        survived = e >= self.max_ep_len - 1
        success = np.where(commanded >= 1.0, walked, survived).astype(np.float32)
        self._sgs.record(self.cfg_id[torch.as_tensor(ids, device=self.device)], torch.as_tensor(success, device=self.device))
        types = self.terrain_types[torch.as_tensor(ids, device=self.device)].cpu().numpy()
        levels = self.terrain_levels[torch.as_tensor(ids, device=self.device)].cpu().numpy()
        for k, i in enumerate(ids):
            self.episode_stats.append({"type": int(types[k]), "level": int(levels[k]), "dist": float(dist[k]),
                                       "commanded": float(commanded[k]), "steps": int(e[k]),
                                       "survived": bool(survived[k]), "success": float(success[k]),
                                       "max_force": float(self.max_force[i]),
                                       "vel_err": float(self.vel_err_acc[i] / max(int(e[k]), 1))})

    # ------------------------------------------------------------------ helpers used by tests / evaluation
    def reset_to(self, i: int, row: int, col: int, x: float | None = None, y: float | None = None, yaw: float = 0.0):
        d = self.d[i]
        sp = self.bank.world_spawn(row, col)
        x = sp[0] if x is None else x
        y = sp[1] if y is None else y
        d.qpos[:] = 0.0
        d.qvel[:] = 0.0
        d.qpos[:3] = [x, y, self.bank.height_at(x, y) + 0.78]
        d.qpos[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        d.qpos[self.qadr] = self.default_q_np
        mujoco.mj_forward(self.m, d)
        self.a_prev[i] = 0.0
        self.ep_len[i] = 0
        self.cmd_base[i] = [0.6, 0.0, 0.0]
        self.heading[i] = yaw
        self.terrain_levels[i] = row
        self.terrain_types[i] = col
        self.cfg_id[i] = row * self.cols * self.k + col * self.k
        self.max_force[i] = 0.0

    def __del__(self):
        try:
            self._pool.shutdown(wait=False)
        except Exception:
            pass
