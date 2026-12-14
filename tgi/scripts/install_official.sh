#!/bin/bash
# Install the official TGI training stack on a Linux + RTX GPU machine (no Isaac Sim docker image needed).
#
#   bash tgi/scripts/install_official.sh [/path/to/venv]
#
# Produces: Python 3.12 venv with torch 2.11.0+cu130, Isaac Sim 6.1.0.0, Isaac Lab 3.0.0, Newton 1.6.1, warplang 1.17.0.
# Verified on: Ubuntu 22.04, driver 595.104.02, RTX 4090 46 GB.
#
# Gotchas found while doing this the first time:
#  * Isaac Sim 6.1 requires Python 3.12 exactly (the older 4.5 wheels are cp310).
#  * The public PyPI snapshot used by the cluster's pip config only had isaacsim 4.5; the Aliyun mirror also serves
#    6.1.0.0 (and 6.2).  Use the mirror for speed and `--extra-index-url https://pypi.nvidia.com` for NVIDIA-only wheels
#    (e.g. opencv-python-headless-noffmpeg==4.14.0.94rc1) that are not on PyPI.
#  * Install to a local disk if possible: the CPFS `/mnt/data` filesystem was ~100x slower for the many small wheels
#    (~250 KB/s vs ~50 MB/s), and pip's `[all]` install took >30 min there.
#  * The Kit EULA must be accepted non-interactively: OMNI_KIT_ACCEPT_EULA=YES.
#  * Isaac Lab 3.0.0 on PyPI pins isaacsim 6.2 only in its optional `[isaacsim]` extra; 6.1.0.0 works with the repo.
set -euo pipefail

VENV=${1:-/root/isaac_l}
MIRROR=https://mirrors.cloud.aliyuncs.com/pypi/simple
NVIDIA=https://pypi.nvidia.com
export TMPDIR=${TMPDIR:-/tmp} PIP_CACHE_DIR=${PIP_CACHE_DIR:-/root/.cache/pip_local}
export PIP_TIMEOUT=120 PIP_DEFAULT_TIMEOUT=120 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y

# Python 3.12 (uv can fetch a standalone build; apt has only 3.10 on Ubuntu 22.04)
command -v uv >/dev/null || pip install uv
uv python install 3.12
uv venv --python 3.12 "$VENV"
PY="$VENV/bin/python"
"$PY" -m ensurepip --upgrade

# Vulkan loader + headless GL (Isaac Sim uses Vulkan; no X server needed)
if command -v apt-get >/dev/null; then
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libvulkan1 vulkan-tools libgl1 libegl1 libxrandr2 libxt6 \
    libxi6 libxcursor1 libxinerama1 libglu1-mesa || true
fi

IDX=(--index-url "$MIRROR" --extra-index-url "$NVIDIA")
PIP=("$PY" -m pip install --no-compile --progress-bar off --timeout 120 --retries 3)

# torch 2.11 (Isaac Lab 3 pins this) and torchvision
"${PIP[@]}" "${IDX[@]}" torch==2.11.0 torchvision==0.26.0

# Isaac Sim 6.1 (the repo's tested version); [all] pulls the Kit app, RL, sensor, robot, ROS packages
"${PIP[@]}" "${IDX[@]}" "isaacsim[all]==6.1.0.0"

# Isaac Lab 3.0.0 (pulls newton[sim]==1.6.1, warp-lang==1.17.0, rsl-rl-lib, etc.)
"${PIP[@]}" "${IDX[@]}" "isaaclab==3.0.0"

# pin the exact physics versions the repo expects
"${PIP[@]}" "${IDX[@]}" newton==1.6.1 warp-lang==1.17.0

echo "installed. verify with:"
echo "  $PY -c 'import torch, warp, newton, isaacsim, isaaclab; print(torch.__version__, warp.__version__, newton.__version__, isaacsim.__version__, isaaclab.__version__)'"
echo "then, from the repo:"
echo "  $PY tgi/scripts/convert_g1_usd.py"
echo "  cd tgi && OMNI_KIT_ACCEPT_EULA=YES $PY scripts/train.py --log_dir logs/run --num_envs 2048 --vram_gb 40"
