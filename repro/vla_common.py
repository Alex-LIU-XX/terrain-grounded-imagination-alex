"""Shared, side-effect-free helpers for the VLA data collection and rollout scripts.

Importing this module must NOT start Kit: ``collect_vla_data.py`` builds its cameras at module
level and calls ``AppLauncher`` at import time, so anything that needs to reuse those settings
(e.g. the closed-loop rollout) has to live here instead.
"""

import numpy as np

CTRL_HZ = 50.0

# ---------------------------------------------------------------- cameras
# OffsetCfg convention "world": forward +X, up +Z (of the parent frame).
EGO_PITCH_DEG = 35.0  # look forward-down at the ground ahead of the feet
EGO_POS = (0.22, 0.0, 0.18)  # chest, slightly above the torso link origin
EGO_FOCAL_MM = 14.0
FOLLOW_POS = (-2.6, 0.0, 1.35)  # behind and above the pelvis, robot frame
FOLLOW_FOCAL_MM = 14.0


def ego_quat():
    a = np.deg2rad(EGO_PITCH_DEG) / 2
    return (0.0, float(np.sin(a)), 0.0, float(np.cos(a)))


def follow_quat():
    # convention "world" looks along the local +X: R_y(theta) maps +X to (cos t, 0, -sin t),
    # so the pitch that aims at the robot is atan2(+z, -x) of the camera position.
    pitch = float(np.degrees(np.arctan2(FOLLOW_POS[2], -FOLLOW_POS[0])))
    a = np.deg2rad(pitch) / 2
    return (0.0, float(np.sin(a)), 0.0, float(np.cos(a)))


def make_camera_cfgs():
    """(ego CameraCfg, follow CameraCfg). Call only after the Kit app has started."""
    from isaaclab.sensors import CameraCfg
    from isaaclab.sim import PinholeCameraCfg

    ego = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link/camera_ego",
        update_period=0.1,  # 10 Hz
        height=240,
        width=320,
        data_types=["rgb"],
        spawn=PinholeCameraCfg(focal_length=EGO_FOCAL_MM, focus_distance=400.0, clipping_range=(0.05, 12.0)),
        offset=CameraCfg.OffsetCfg(pos=EGO_POS, rot=ego_quat(), convention="world"),
    )
    follow = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/pelvis/camera_follow",
        update_period=0.2,  # 5 Hz
        height=180,
        width=320,
        data_types=["rgb"],
        spawn=PinholeCameraCfg(focal_length=FOLLOW_FOCAL_MM, focus_distance=400.0, clipping_range=(0.05, 12.0)),
        offset=CameraCfg.OffsetCfg(pos=FOLLOW_POS, rot=follow_quat(), convention="world"),
    )
    return ego, follow


# ---------------------------------------------------------------- language
TERRAIN_PHRASES = {
    "pyramid_stairs": "up the stairs",
    "pyramid_stairs_inv": "down the stairs",
    "boxes": "over the boxes",
    "random_rough": "over the rough ground",
    "hf_pyramid_slope": "up the slope",
    "hf_pyramid_slope_inv": "down the slope",
    "stepping_stones": "across the stepping stones",
    "pallets": "across the pallets",
    "wave": "over the wavy ground",
    "discrete_obstacles": "around the blocks",
    "random_uniform": "over the bumpy terrain",
    "concentric_gaps": "across the gaps",
    "flat": "on flat ground",
}


def command_to_language(vx: float, vy: float, wz: float, terrain_name: str | None = None):
    """Natural-language rendering of a base-velocity command -> (velocity-only, velocity+terrain)."""
    speed = float(np.hypot(vx, vy))
    segs = []
    if speed < 0.15:
        if abs(wz) > 0.3:
            segs.append(f"turn {'left' if wz > 0 else 'right'} in place")
        else:
            segs.append("stand still")
    elif abs(vx) >= abs(vy):
        segs.append(f"walk {'forward' if vx > 0 else 'backward'} at {speed:.1f} m/s")
        if abs(vy) > 0.15:
            segs.append(f"veering {'left' if vy > 0 else 'right'}")
    else:
        segs.append(f"walk sideways to the {'left' if vy > 0 else 'right'} at {speed:.1f} m/s")
    if speed >= 0.15 and abs(wz) > 0.25:
        segs.append(f"turning {'left' if wz > 0 else 'right'}")
    lang_vel = "The robot should " + ", ".join(segs) + "."
    if terrain_name is not None:
        phrase = TERRAIN_PHRASES.get(terrain_name, "across the terrain")
        if speed < 0.15 and abs(wz) <= 0.3:
            lang = f"The robot should {segs[0]} on this terrain ({phrase})."
        else:
            lang = f"The robot should {', '.join(segs)} {phrase}."
    else:
        lang = lang_vel
    return lang_vel, lang
