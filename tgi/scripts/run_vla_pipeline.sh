#!/usr/bin/env bash
# One-shot VLA data pipeline for TGI:  collect -> convert to LeRobot v3 -> (optionally) train pi0.5.
#
#   bash tgi/scripts/run_vla_pipeline.sh collect     # roll out the official TGI policy with cameras
#   bash tgi/scripts/run_vla_pipeline.sh convert     # npz shards -> LeRobot v3 dataset for StarVLA
#   bash tgi/scripts/run_vla_pipeline.sh train       # pi0.5 training on the converted dataset
#
# Env overrides:
#   NUM_ENVS=26 NUM_STEPS=26000 MAX_EPISODES=1600   collection scale
#   RUN_NAME=main                                    output name under artifacts/vla_data/
#   ISAAC_PY=/root/isaac_l/bin/python                Isaac Lab venv (collection)
#   VLA_PY=<starvla>/.venv-pi05/bin/python          StarVLA venv (convert/train)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ISAAC_PY="${ISAAC_PY:-/root/isaac_l/bin/python}"
STARVLA_ROOT="${STARVLA_ROOT:-/root/workspace/starvla}"
VLA_PY="${VLA_PY:-${STARVLA_ROOT}/.venv-pi05/bin/python}"
RUN_NAME="${RUN_NAME:-main}"
OUT="${REPO}/artifacts/vla_data/${RUN_NAME}"
DATASET_NAME="${DATASET_NAME:-tgi_g1_locomotion}"
LEROBOT_ROOT="${REPO}/artifacts/vla_data/lerobot"
ISAAC_EXTSCACHE="$(dirname $(dirname "${ISAAC_PY}"))/lib/python3.12/site-packages/isaacsim/extscache"

cmd="${1:-all}"
case "${cmd}" in
  collect)
    cd "${REPO}"
    OMNI_KIT_ACCEPT_EULA=YES PYTHONHASHSEED=0 "${ISAAC_PY}" tgi/scripts/collect_vla_data.py \
      --device cuda:0 \
      --checkpoint tgi/logs/official/export_020000/model_20000.pt \
      --num_envs "${NUM_ENVS:-26}" --num_steps "${NUM_STEPS:-26000}" \
      --max_episodes "${MAX_EPISODES:-1600}" \
      --out "${OUT}" --debug_frames 4 \
      --kit_args "--ext-folder=${ISAAC_EXTSCACHE}"
    ;;
  convert)
    "${VLA_PY}" "${REPO}/tgi/scripts/npz_to_lerobot.py" --src "${OUT}" \
      --out "${LEROBOT_ROOT}" --name "${DATASET_NAME}" --sample_hz 10
    # StarVLA resolves `data_mix` entries as directory names under data_root_dir
    ln -sfn "${LEROBOT_ROOT}/${DATASET_NAME}" "${LEROBOT_ROOT}/${DATASET_NAME}"
    echo "[INFO] dataset ready: ${LEROBOT_ROOT}/${DATASET_NAME}"
    ;;
  train)
    cd "${STARVLA_ROOT}"
    WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "${VLA_PY}" starVLA/training/train_starvla.py \
        --config_yaml examples/simBenchmarks/TerrainGroundedImagination/train_files/${TRAIN_YAML:-pi05_tgi_g1_full.yaml} \
        --run_id "${TRAIN_RUN_ID:-pi05_tgi_g1_full}" \
        --run_root_dir "${REPO}/artifacts/vla_logs"
    ;;
  all) "$0" collect && "$0" convert && "$0" train ;;
  *) echo "usage: $0 {collect|convert|train|all}"; exit 1 ;;
esac
