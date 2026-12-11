"""MuJoCo backend for a reduced-scale reproduction of Terrain-Grounded Imagination (TGI).

The original code trains on Isaac Lab 3 / Newton, which is not available here.  This package reproduces the same
training loop (``tgi.training.trainer.Trainer``) with a MuJoCo substitute for ``tgi.env.sim.IsaacLocoSim``:

* ``terrain.TerrainBank``: a 2.5D terrain bank of flat, stair, stepping-stone, gap, pit, rough and block tiles,
  generated as a height image that is used *both* as the MuJoCo height field and as the differentiable heightmap the
  MDP, rewards and terminations query (so terrain is read from the simulator, exactly as in the paper).
* ``sim.MujocoLocoSim``: the G1 (Unitree MJCF) on that terrain with PD torque control, contact-force labels, pushes,
  encoder bias and actuation lag, plus the success-guided curriculum and episode management that ``Trainer`` expects.

Only the simulator is replaced; the MDP, world model, policy, critic, FPM and the imagination update are the
repository's own code.
"""
