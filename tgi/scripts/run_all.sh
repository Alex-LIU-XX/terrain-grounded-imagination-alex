#!/bin/bash
# Reproduce both paths of docs/reproduction.md on a machine without Isaac Lab (MuJoCo only).
# Usage: bash tgi/scripts/run_all.sh [STAGE]   STAGE: all | sim2sim | demo | train | eval | plots
set -e
cd "$(dirname "$0")/../.."
STAGE=${1:-all}
PY=${PYTHON:-python}
export PYTHONPATH=$PWD

if [ "$STAGE" = all ] || [ "$STAGE" = sim2sim ]; then
  echo "== export the released demo policy and FPM to ONNX =="
  $PY tgi/scripts/export_demo.py
  echo "== the repository's MuJoCo sim2sim courses =="
  ( cd tgi && $PY scripts/sim2sim.py --export_dir ../artifacts/demo_export --workers 10 --repeats 2 \
      --terrains flat drop:0.10 drop:0.15 drop:0.20 stairs stairs:0.15 stairs:0.20 stairs:0.25 blocks blocks:0.22 \
        stones:0.10 stones:0.20 stones:0.10:0.35 stones:0.17:0.28 stones:0.25:0.20 \
        fpmstones:0.3 fpmstones:0.6 fpmstones:0.9 fpmstones:1.0 pit:0.10 pit:0.20 pit:0.30 pit:0.40 \
        stones:0.20:0.20 noise:0.15:0.1 noise:0.20:0.2 \
      --out ../artifacts/results/sim2sim_full.json )
fi

if [ "$STAGE" = all ] || [ "$STAGE" = demo ]; then
  echo "== demo policy in the reduced MuJoCo TGI environment =="
  $PY tgi/scripts/eval_mujoco.py --demo --num_envs 32 --seconds 8 --speed 0.5 --episodes 2 --threads 10 \
    --phys_hz 250 --res 0.025 --out artifacts/results/eval_demo_8s.json
fi

if [ "$STAGE" = all ] || [ "$STAGE" = train ]; then
  echo "== world-model pretraining (250 iterations, world model only) =="
  $PY tgi/scripts/train_mujoco.py --num_envs 64 --iterations 250 --warmup_steps 32 --buffer_steps 200 \
    --wm_window 8 --wm_batches 4 --wm_batch 512 --horizon 12 --pi_batch 256 --utd 0.5 \
    --wm_only_iters 250 --fpm_steps 0 --log_every 20 --ckpt_every 250 --compile 0 --amp none \
    --sgs_dirs 1 --sgs_spawns 1 --pushes 0 --phys_hz 250 --res 0.025 --hm_res 0.025 \
    --log_dir artifacts/logs/main
  echo "== TGI fine-tuning from the demo policy (750 imagined updates) =="
  $PY tgi/scripts/train_mujoco.py --resume artifacts/logs/main/last.pt --num_envs 64 --iterations 1000 \
    --warmup_steps 32 --buffer_steps 200 --wm_window 8 --wm_batches 4 --wm_batch 512 --horizon 12 \
    --pi_batch 256 --critic_epochs 2 --critic_minibatches 2 --wm_only_iters 0 --fpm_steps 0 \
    --utd 0.5 --log_every 20 --ckpt_every 200 --compile 0 --amp none --action_noise 0.05 \
    --sgs_dirs 1 --sgs_spawns 1 --pushes 0 --phys_hz 250 --res 0.025 --hm_res 0.025 \
    --pi_lr 3e-5 --pi_muon_mult 1 --pi_mult_decay 0 --lr_coef 0 --lr 1e-4 --log_dir artifacts/logs/tune1
fi

if [ "$STAGE" = all ] || [ "$STAGE" = ablate ]; then
  echo "== ablation: no gradient cut (pg_event 0) =="
  $PY tgi/scripts/train_mujoco.py --resume artifacts/logs/main/last.pt --num_envs 48 --iterations 1000 \
    --wm_only_iters 0 --wm_batches 4 --wm_batch 512 --wm_window 8 --horizon 12 --pi_batch 256 \
    --utd 0.5 --action_noise 0.05 --sgs_dirs 1 --sgs_spawns 1 --pushes 0 --phys_hz 250 --res 0.025 \
    --hm_res 0.025 --pi_lr 3e-5 --pi_muon_mult 1 --pi_mult_decay 0 --lr_coef 0 --lr 1e-4 \
    --pg_event 0 --compile 0 --amp none --log_dir artifacts/logs/ablate_nocut
  echo "== ablation: no impact penalty (w_impact 0) =="
  $PY tgi/scripts/train_mujoco.py --resume artifacts/logs/main/last.pt --num_envs 48 --iterations 1000 \
    --wm_only_iters 0 --wm_batches 4 --wm_batch 512 --wm_window 8 --horizon 12 --pi_batch 256 \
    --utd 0.5 --action_noise 0.05 --sgs_dirs 1 --sgs_spawns 1 --pushes 0 --phys_hz 250 --res 0.025 \
    --hm_res 0.025 --pi_lr 3e-5 --pi_muon_mult 1 --pi_mult_decay 0 --lr_coef 0 --lr 1e-4 \
    --w_impact 0 --compile 0 --amp none --log_dir artifacts/logs/ablate_noimpact
fi

if [ "$STAGE" = all ] || [ "$STAGE" = eval ]; then
  $PY tgi/scripts/eval_mujoco.py --ckpt artifacts/logs/tune1/ckpt_001000.pt --num_envs 32 --seconds 8 --speed 0.5 \
    --episodes 2 --threads 10 --phys_hz 250 --res 0.025 --out artifacts/results/eval_tune1_1000.json
  $PY tgi/scripts/eval_mujoco.py --ckpt artifacts/logs/ablate_nocut/ckpt_001000.pt --num_envs 32 --seconds 8 --speed 0.5 \
    --episodes 2 --threads 10 --phys_hz 250 --res 0.025 --out artifacts/results/eval_nocut_1000.json
  $PY tgi/scripts/eval_mujoco.py --ckpt artifacts/logs/ablate_noimpact/ckpt_001000.pt --num_envs 32 --seconds 8 --speed 0.5 \
    --episodes 2 --threads 10 --phys_hz 250 --res 0.025 --out artifacts/results/eval_noimpact_1000.json
  $PY tgi/scripts/eval_world_model.py --ckpt artifacts/logs/tune1/ckpt_001000.pt --horizon 16 --starts 192 --collect_steps 100 \
    --num_envs 24 --threads 6 --phys_hz 250 --res 0.025 --out artifacts/results/wm_eval_main.json
  $PY tgi/scripts/summarize.py demo=artifacts/results/eval_demo_8s.json TGI=artifacts/results/eval_tune1_1000.json \
    no-cut=artifacts/results/eval_nocut_1000.json no-impact=artifacts/results/eval_noimpact_1000.json
fi

if [ "$STAGE" = all ] || [ "$STAGE" = plots ]; then
  $PY tgi/scripts/plots.py
fi
