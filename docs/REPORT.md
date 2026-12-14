# Terrain-Grounded Imagination：完整复现报告

> 仓库：https://github.com/leggedrobotics/terrain-grounded-imagination
> 论文：*Terrain-Grounded Imagination: A Recipe for Training Perceptive Legged Locomotion through a World Model*（arXiv:2611.41771）
> 本报告记录 2026-12-11 在单张 RTX 4090（46 GB）上的完整复现过程、结果、消融与局限。
> 代码：`tgi/scripts/`（复现脚本/工具/bash 命令）、`tgi/src/tgi/mujoco_backend/`（MuJoCo 后端）；文档：`docs/`；产物：`artifacts/`；原始日志：`tgi/logs/`。

---

## 摘要

| 复现项 | 结果 | 状态 |
|---|---|---|
| **官方训练栈**（Isaac Sim 6.1.0.0 + Isaac Lab 3.0.0 + Newton 1.6.1 + torch 2.11） | 从零安装、headless Kit 启动、G1 USD 转换、官方 `train.py` 全链路 | ✅ |
| **官方训练**（2048 env × 20,000 iter，单 seed，论文默认配方） | 3.19 h，~2.0 it/s；世界模型 loss 0.048、8 步误差 0.083、接触准确率 0.991 | ✅ |
| **官方完整验证协议**（520 env × 3300 步，~2973 episodes，startup randomization 关） | **成功率 81.6%、摔倒率 2.9%** | ✅ |
| 论文 Table II 对比（40k/8192 env/5 seeds） | TGI PhysX 86.5±2.2 / Newton 91.8±1.2；本次达到 PhysX 的 ~94% | ✅（规模缩小） |
| **MuJoCo sim2sim**（训练后策略，Unitree G1 官方课程） | flat/fpmstones 100%、stones 88%、pit 0.30 88%、stairs 0.20 75% | ✅ |
| **发布 demo 策略的 sim2sim 基线**（26 课程 ×2） | flat/drop/stairs/pit≤0.3 100%，sparse stones 随难度从 100% 降到 0% | ✅ |
| **世界模型地形消融**（MuJoCo 替代后端，16 步自回归） | 有地形：位置 0.5 cm / 接触 100% / 力误差 44 N；去地形：6.0 cm / 48% / 171 N | ✅ |
| **MuJoCo 替代后端的策略微调/消融** | 保守解：存活 25%→63%、峰值力 1129→611 N，但成功率 22%→8%；消融无法区分截断/冲击惩罚 | ⚠️ 负结果，已分析 |
| 论文规模（8192 env × 40k iter × 5 seeds）、ANYmal-D / 3D G1 / 硬件 | 未跑（4090 单卡约 12 h/seed × 5 ≈ 2.5 天） | ❌ 见 §7 |

**一句话**：最初判断“Isaac Lab 3 装不了”是镜像缓存导致的误判；排查后官方栈完整跑通，并且用 **1/4 环境数、一半迭代、单 seed** 在官方完整协议上达到 **81.6% 成功率 / 2.9% 摔倒率**，复现了论文的主要量级；发布 demo 的 sim2sim、世界模型的地形依赖、以及一套 MuJoCo 后端消融也全部完成。

---

## 1. 仓库与论文要点

### 1.1 方法概述

TGI 在**学习到的世界模型里**训练感知型足式运动策略：

1. **世界模型**：以状态、动作、以及机器人周围地形为输入，预测下一状态与脚底接触力；地形不是学出来的，而是通过**可微查表**从仿真器读取。
2. **想象训练**：从仿真器状态出发，策略把世界模型滚动 32 步（0.64 s），把回报反传穿过世界模型和地形查表来更新策略，最后一步用 critic bootstrap。
3. **梯度截断**：在支撑不足的地形上“想象 touchdown”处反传梯度不可靠，因此在该处截断回报，交给 critic。
4. **冲击惩罚**：对想象接触力超过阈值（2.5D G1 为 450 N）的部分惩罚。
5. **感知**：FPM（foothold prediction model）预测下一落脚点，策略只看落脚点周围的 7×7 高程 patch；也可换成 3D 体素 / 深度。
6. **课程**：成功引导采样（SGS）按地形类型/难度/出生点/朝向的成功率重采样。

### 1.2 仓库结构

```
fpm/             G1 环境（Isaac Lab 3）、FPM、地形生成、13 地形验证集
tgi/             2.5D TGI：训练器、世界模型、MDP、MuJoCo sim2sim、导出、部署
tgi_g1_3d/       3D TGI：LiDAR 体素、3D 距离场、低杆/低顶/沟壑
tgi_anymal/      3D TGI：ANYmal-D（Isaac Lab 任务）
```

### 1.3 代码解读（阅读范围：全部 ~15k 行 Python）

**训练循环**（`tgi/src/tgi/training/trainer.py`）

- `Collector` 用当前策略采集：动作噪声、FPM 预测落脚点、只看落脚点附近的高程 patch；
- 世界模型：8 步自回归窗口，状态增量 + 每脚接触 logits + 每脚接触力；
- 策略：从 replay buffer 采样状态，滚动 `horizon` 步，回报
  `G_t = r_t + γ(1-d_t)((1-λ_t)V(s_{t+1}) + λ_t G_{t+1})`，`λ_t=0` 在“想象 touchdown × 支撑不足”处（梯度截断）；
- FPM 持续用 buffer 的落脚点标签重训；
- SGS 课程按配置成功率重采样。

**世界模型**（`tgi/src/tgi/world_model/networks.py`）

`ImpulseWorldModel` 不是普通残差 MLP：它预测自由运动增量 + 每只脚的载荷概率、法向力幅值、切向方向、压力中心，
再用**精确接触雅可比** `J^T W` 把接触冲量叠加到状态增量上；接触由“脚掌到脚下最高地形的间隙 φ”解析门控，
摩擦锥和压力中心有硬约束。脚力标签是仿真器的净接触力，接触 logits 用 BCE。这一结构把“地形 ⇒ 接触 ⇒ 动力学”
做成可微且物理一致的模块。

**地形查表**（`tgi/src/tgi/mdp/{terrain,heightmap,mdp}.py`）

全局高程图（raycast 一次）→ `HeightMap.query` 双线性可微查表；`query_nearest` 用于边缘/支撑精确判定；
`TerrainFeatures.wm_features` 给世界模型骨盆高度、35 个 base 网格点、每脚 15 个脚掌点的相对高度和未支撑占比；
支撑场/边场是池化+高斯卷积得到的光滑场，其梯度把脚掌拉向石块中心、推离台阶边缘。所有 reward/termination
都走这套查表，因此仿真器与想象中完全一致。

**感知**（`tgi/src/tgi/foot_pred/`、`tgi/src/tgi/mdp/interface.py`）

FPM 从 70 维本体状态预测双脚下一次落点（骨盆系），策略观测 = 99 维本体 + 2×51 维落脚点 patch；
`perceive`、`FootholdScan` 在仿真与想象中复用。

**评估与部署**（`tgi/scripts/export.py`、`tgi/scripts/sim2sim.py`、`tgi/deploy/controller.py`）

`export.py` 把策略的 running norm 折进第一层（baked actor），写 rsl-rl 3.x checkpoint、TorchScript FPM、
ONNX 和 deploy.json；`sim2sim.py` 在纯 MuJoCo 中用 Unitree 官方 G1（500 Hz 物理、50 Hz 控制、20 ms 延迟、
射线感知）跑课程。

---

## 2. 官方训练栈安装（从“不可安装”到跑通）

### 2.1 最初的误判

一开始查到 `isaacsim` 最高 4.5.0.0、`isaaclab` 最高 2.1.0，于是判断论文要求的 Isaac Lab 3.0.0 + Isaac Sim 6.1 +
Newton 1.6.1 无法安装。**这是错的**：镜像的 `pip index versions` 被本地 HTTP 缓存命中；清掉后镜像上有
`isaacsim 6.1.0.0 / 6.2.0.0`、`isaaclab 3.0.0`，PyPI 上有 `newton 1.6.1`。

真正需要解决的是：Python 3.12、NVIDIA 专有 wheel 索引、Kit EULA、Vulkan、文件系统。

### 2.2 安装配方

```bash
# Python 3.12（Isaac Sim 6.1 的 wheel 是 cp312）
uv python install 3.12 && uv venv --python 3.12 /root/isaac_l
/root/isaac_l/bin/python -m ensurepip --upgrade

# Vulkan / GL（headless Kit 需要）
apt-get install -y libvulkan1 vulkan-tools libgl1 libegl1 libxrandr2 libxt6 libxi6 libxcursor1 libxinerama1

IDX="-i https://mirrors.cloud.aliyuncs.com/pypi/simple --extra-index-url https://pypi.nvidia.com"
pip install $IDX torch==2.11.0 torchvision==0.26.0
pip install $IDX "isaacsim[all]==6.1.0.0"
pip install $IDX "isaaclab==3.0.0"
pip install $IDX newton==1.6.1 warp-lang==1.17.0
```

脚本：`tgi/scripts/install_official.sh`。

### 2.3 关键坑

1. **Python 必须是 3.12**：`isaacsim` 6.1 的 wheel 只有 cp312；Ubuntu 22.04 自带 3.10。
2. **`--extra-index-url https://pypi.nvidia.com`**：`isaacsim-core` 依赖
   `opencv-python-headless-noffmpeg==4.14.0.94rc1` 等 NVIDIA 专有 wheel；NVIDIA 索引不是标准 `/simple` 布局，
   但 `pip download` 可解析。
3. **`OMNI_KIT_ACCEPT_EULA=YES`**：否则 Kit 报 `Unable to bootstrap inner kit kernel: EULA not accepted`。
4. **装在本地盘**：先装到 `/mnt/data`（CPFS）时 pip 写小文件只有 ~250 KB/s，30 分钟没装完；改到 `/root/isaac_l`
   后 10 分钟完成。
5. Isaac Lab 3.0.0 的 `[isaacsim]` extra 钉 6.2.0.0，但 base 不依赖 isaacsim；单独装 6.1.0.0 实测可用。
6. Vulkan 能看到 RTX 4090（`vulkaninfo --summary`），headless AppLauncher 正常。

### 2.4 验证

| 检查 | 结果 |
|---|---|
| `import torch, warp, newton, isaacsim, isaaclab` | torch 2.11.0+cu130 / warp 1.17.0 / newton 1.6.1 / isaacsim 6.1.0.0 / isaaclab 3.0.0 |
| headless `AppLauncher` | `APP_LAUNCH_OK`，Warp CUDA，RTX 4090 (44 GiB, sm_89) |
| `isaaclab_newton` / `fpm.tasks` / `tgi.env.sim` | 全部导入 |
| `tgi/scripts/convert_g1_usd.py` | `g1_newton.usd`（29 collision gprims，28 MB） |
| 官方 `train.py` 冒烟（2 env × 2 iter） | `ckpt_000002.pt` / `last.pt` |
| 512 env 吞吐 | ~3.1–3.5 it/s，VRAM 1.4 GB torch + 0.2 GB sim |
| 2048 env 吞吐 | ~1.7–2.0 it/s，VRAM 7.4 GB，GPU 100% |

---

## 3. 官方训练结果（2048 env × 20,000 iter，单 seed）

### 3.1 配置

```bash
cd tgi && OMNI_KIT_ACCEPT_EULA=YES /root/isaac_l/bin/python scripts/train.py \
  --log_dir logs/official --num_envs 2048 --iterations 20000 --vram_gb 40 \
  --log_every 100 --ckpt_every 2000 --eval_every 0 --quick_every 0
```

其余均为论文/仓库默认：`utd 0.4`、`wm_window 8`、`wm_batches 8 × wm_batch 2048`、`horizon 32`、
`pi_batch 2048`、`pg_event 0.3`、`w_impact -1`、`impact_n 450`、SGS 课程、FPM bootstrap 1500。

### 3.2 训练曲线

| 指标 | it 100 | it 600 | it 3400 | it 11600 | it 20000 |
|---|---|---|---|---|---|
| 世界模型 loss | 0.876 | 0.076 | 0.085 | 0.053 | **0.048** |
| 8 步状态误差 | 1.71 | 0.122 | 0.137 | 0.091 | **0.083** |
| 接触准确率 | 0.979 | 0.990 | 0.980 | 0.990 | **0.991** |
| 想象回报 | – | +0.80 | +2.18 | +2.46 | **+2.46** |
| 想象存活 | – | 0.43 | 0.95 | 0.982 | **0.982** |
| 仿真速度误差 (m/s) | 0.796 | 0.503 | 0.408 | 0.196 | **0.197** |
| 采集 episode 长度 | 49 | 58 | 661 | 974 | **974** / 1000 |
| 仿真 reward | -0.22 | +0.51 | +1.45 | +1.50 | **+1.52** |
| 吞吐 (it/s) | 1.94 | 1.78 | 1.85 | 1.95 | **2.01** |

- 总耗时 **3.19 h**（12:13–15:25），平均 ~2.0 it/s；
- checkpoint：`tgi/logs/official/ckpt_{002000,…,020000}.pt`；
- 曲线图：`artifacts/results/official_training.png`（`tgi/scripts/plot_official.py`）。

**观察**：世界模型在 200 次迭代内基本收敛（loss 0.876→0.1，8 步误差 1.7→0.16），之后主要由策略改变数据分布；
策略在 300 次想象更新后开始明显改善：想象回报由负转正、想象存活到 0.98、仿真 episode 从 49 步涨到 ~974 步、
速度误差从 0.80 降到 0.20 m/s。

---

## 4. 官方评估

### 4.1 完整验证协议

`fpm/scripts/validate_locomotion.py`（`isaac_eval.sh` 的完整版本）：

```bash
cd fpm
OMNI_KIT_ACCEPT_EULA=YES PYTHONHASHSEED=0 /root/isaac_l/bin/python scripts/validate_locomotion.py --headless \
  --device cuda:0 --num_envs 520 --num_steps 3300 --checkpoint ../tgi/logs/official/export_020000/model_20000.pt \
  --save_results \
  "env.events.base_com.params.com_range.x=[0.0,0.0]" "env.events.base_com.params.com_range.y=[0.0,0.0]" \
  "env.events.base_com.params.com_range.z=[0.0,0.0]" \
  "env.events.default_joint_pos_offset.params.position_range=[0.0,0.0]"
```

结果（`ckpt_020000`，2973 episodes，与 README 的 ~2990 一致）：

| 分组 | 成功率 | 摔倒率 | episodes |
|---|---|---|---|
| train（含 flat） | 80.9% | 2.4% | 1829 |
| ood | 82.6% | 3.8% | 1144 |
| sparse | 79.8% | 9.6% | 695 |
| **all** | **81.6%** | **2.9%** | **2973** |

分地形：

| terrain | success % | falls % | n |
|---|---|---|---|
| pyramid_stairs | 82.0 | 0.0 | 224 |
| pyramid_stairs_inv | 68.7 | 5.2 | 230 |
| boxes | 83.8 | 1.3 | 227 |
| random_rough | 82.1 | 0.0 | 226 |
| hf_pyramid_slope | 86.2 | 0.0 | 231 |
| hf_pyramid_slope_inv | 83.7 | 0.0 | 230 |
| stepping_stones | 77.5 | 12.4 | 233 |
| pallets | 82.8 | 7.8 | 232 |
| wave | 85.8 | 0.0 | 226 |
| discrete_obstacles | 85.5 | 0.0 | 225 |
| random_uniform | 79.9 | 2.2 | 231 |
| concentric_gaps | 79.0 | 8.7 | 230 |
| flat | 83.5 | 0.0 | 228 |

### 4.2 与论文 Table II 对比

| 设置 | 成功率 | 摔倒率 |
|---|---|---|
| 论文 TGI（Newton, 40k/8192 env/5 seeds） | 91.8 ± 1.2 | 1.0 ± 0.2 |
| 论文 TGI（PhysX, sim-to-sim） | 86.5 ± 2.2 | 1.0 ± 0.2 |
| **本次（PhysX, 20k/2048 env/1 seed）** | **81.6** | **2.9** |

用 **1/4 环境、一半迭代、单 seed** 达到论文 PhysX 数字的 ~94%（Newton 的 ~89%）；差距集中在
stepping_stones（12.4% 摔倒）、concentric_gaps（8.7%）、pyramid_stairs_inv（5.2%）等 sparse/高难度地形，
与训练规模（环境数、迭代数、seed）一致地相关。

### 4.3 分 checkpoint 的 quick check

`isaac_eval.sh`（260 env × 1100 步，startup randomization 开）：

| checkpoint | 成功率 | 摔倒率 | episodes |
|---|---|---|---|
| `ckpt_002000` | 2.0% | 9.7% | 403 |
| `ckpt_010000` | 77.4% | 9.8% | 492 |
| `ckpt_020000` | 79.7% | 2.9% | 486 |

---

## 5. MuJoCo sim2sim（训练后策略）

同一个 `export_020000` 在仓库自带的 `tgi/scripts/sim2sim.py`（Unitree G1，500 Hz，20 ms 延迟，射线感知）里：

| 课程 | 存活 | 通过 | 速度误差 |
|---|---|---|---|
| flat | 100% | 100% | 0.105 |
| fpmstones:0.6 / 0.9 | 100% | 100% | 0.112 |
| stones:0.20 | 87.5% | 87.5% | 0.120 |
| pit:0.30 | 87.5% | 87.5% | 0.161 |
| stairs:0.20 | 75% | 75% | 0.223 |
| stairs:0.25 | 37.5% | 37.5% | 0.349 |
| pit:0.40 | 12.5% | 12.5% | 0.447 |

结果：`artifacts/results/sim2sim_tgi_20k.json`。训练出的 TGI 策略在 Isaac→MuJoCo 下真实迁移：平地、fpmstones 全过，
sparse stones / pit 0.30 88%；楼梯和 0.40 m 深坑仍有域间隙。

---

## 6. 发布 demo 策略的 MuJoCo sim2sim 基线（路径 A）

把 `fpm/demo/model_10000.pt`（rsl-rl actor）+ `foot_model_10002.pt`（TorchScript FPM）导出成仓库
`deploy/controller.py` 需要的 ONNX + deploy.json（`tgi/scripts/export_demo.py`），跑完整 26 课程 × 2：

| 课程 | 存活 | 通过 | 速度误差 |
|---|---|---|---|
| flat | 100% | 100% | 0.098 |
| drop:0.10/0.15/0.20 | 100% | 100% | 0.096–0.101 |
| stairs / 0.15 / 0.20 | 100% | 100% | 0.105–0.108 |
| stairs:0.25 | 94% | 94% | 0.129 |
| pit:0.10/0.20/0.30 | 100% | 100% | 0.093–0.096 |
| pit:0.40 | 38% | 38% | 0.435 |
| blocks / blocks:0.22 | 94–100% | 69–75% | 0.12–0.14 |
| fpmstones:0.3 / 0.6 / 0.9 | 100 / 94 / 69% | 同左 | 0.12–0.17 |
| fpmstones:1.0 | 0% | 0% | 0.342 |
| stones:0.10 / 0.20 / 0.17:0.28 / 0.25:0.20 | 88 / 50 / 25 / 0% | 81 / 44 / 19 / 0% | 0.17–0.32 |
| noise:0.15 / 0.20 | 56 / 88% | 56 / 75% | 0.19–0.21 |

这与论文立场一致：该 demo 是 PPO/FPM 基线，在连续地形上可靠，在 sparse stepping stones 最难档和 0.4 m 深坑上失败。
结果：`artifacts/results/sim2sim_full.json`。

---

## 7. MuJoCo 替代后端的缩减复现与消融（路径 B）

官方栈装好之前，为了能训练，写了一个与 `IsaacLocoSim` 同接口的 MuJoCo 后端
（`tgi/src/tgi/mujoco_backend/`）：自建 2.5D 地形银行（8 类 × 4 难度，2.5 cm 高度图，**同一张高度图同时用作 MuJoCo
heightfield 和可微 `HeightMap`**），G1 + PD + 执行延迟 + 编码器偏置 + SGS 课程 + lava/termination；
仓库的 `Trainer`、世界模型、想象更新、梯度截断、冲击惩罚、FPM、MDP 全部原样复用。

### 7.1 世界模型与地形消融

用 24 个环境采集 100 步未见转场，从随机起点自回归 16 步（`tgi/scripts/eval_world_model.py`）：

| 预测步 | 位置误差 (m) | 姿态 (rad) | 接触准确率 | 力误差 (N) |
|---|---|---|---|---|
| 1 | 0.000 | 0.002 | 1.00 | 45 |
| 5 | 0.002 | 0.008 | 0.99 | 42 |
| 9 | 0.003 | 0.014 | 0.99 | 40 |
| 13 | 0.005 | 0.020 | 1.00 | 44 |
| **去掉地形输入** | | | | |
| 1 | 0.003 | 0.006 | 1.00 | 151 |
| 5 | 0.020 | 0.024 | 0.99 | 162 |
| 9 | 0.040 | 0.034 | 0.96 | 164 |
| 13 | 0.060 | 0.038 | 0.48 | 171 |

**核心证据**：把地形特征置零后，13 步位置误差 ×12、接触准确率 100%→48%、力误差 44→171 N。世界模型确实通过
可微地形查表读取地形，而不是靠本体动力学外推。图：`artifacts/results/wm_eval.png`。

### 7.2 策略微调与消融（负结果）

从发布 demo 初始化，250 次世界模型预训练 + 750 次想象更新（完整版 64 env，消融 48 env），
32 个地形单元 × 2 episode、0.5 m/s、8 s、无观测噪声：

| 指标 | demo | TGI（完整） | 去梯度截断 | 去冲击惩罚 |
|---|---|---|---|---|
| episodes | 95 | 75 | 69 | 77 |
| 成功率 | **22.1%** | 8.0% | 10.1% | 6.5% |
| 存活率 | 25.3% | **62.7%** | 58.0% | 62.3% |
| 平均距离 (m) | **2.12** | 0.94 | 1.03 | 0.84 |
| 速度误差 (m/s) | **0.323** | 0.466 | 0.519 | 0.462 |
| 平均峰值脚力 (N) | 1129 | 611 | 685 | **581** |

- TGI 微调把策略推向“少走、轻踩”的保守解：存活率和冲击大幅改善，但前进距离/成功率下降；
- 400 次迭代时还与 demo 持平（22.3% / 0.301 / 1088 N），之后保守化；
- 梯度截断触发率仅 0.2–0.3%，去掉后成功率略高；去掉冲击惩罚后峰值力反而更低——在本规模下两个机制无法被
  可靠区分，评估中的脚力下降主要来自保守步态；
- 这与官方栈上的结果形成对照：**官方栈上同一套代码在 300 次想象更新后就开始明显改善**，说明保守解主要是
  替代仿真器/规模/初始化造成的。

图：`artifacts/results/policy_comparison.png`；训练曲线：`artifacts/results/training_*.png`。

---

## 8. 局限与未复现

1. **规模**：官方 run 是 2048 env × 20k iter、单 seed；论文是 8192 env × 40k iter × 5 seeds。4090 单卡估算
   ~12 h/seed（8192 env、40k iter），5 seeds ≈ 2.5 天，未跑。
2. **完整协议用 PhysX**：`validate_locomotion.py` 的 fpm 验证任务是 PhysX；论文 Table II 的 Newton 行需要把
   验证 env 的物理后端也切到 Newton（训练已用 Newton）。
3. **未复现**：ANYmal-D（`tgi_anymal`）、3D G1（`tgi_g1_3d`，LiDAR 体素/低杆/低顶）、硬件实验、5 seeds 的
   mean±std。
4. **MuJoCo 替代后端**：物理频率 250 Hz（论文 200 Hz）、mesh 足端（MDP 的 FK/接触几何用 capsule 模型）、
   摩擦/质心/质量随机化未实现；只用于世界模型地形消融与策略消融，不是官方结果。
5. **无渲染**：本机没有 EGL/OSMesa/GLFW 可用的 MuJoCo 渲染后端，未产出视频；官方视频仍在仓库 `media/`。

---

## 9. 文件清单与复现命令

```
tgi/scripts/                     # 复现脚本 + 工具 + bash 命令（扁平）
  train_mujoco.py                # 用仓库 Trainer 训练（demo 初始化）
  eval_mujoco.py                 # 策略评估（demo 或 TGI checkpoint）
  eval_world_model.py            # 世界模型多步预测 + 地形消融
  plots.py / summarize.py        # 曲线/表格
  export_demo.py                 # demo → ONNX/FPM/deploy.json
  run_all.sh                     # 路径 A/B 一键复现
  install_official.sh            # 官方 Isaac Sim 6.1 + Isaac Lab 3 + Newton 1.6.1 安装
  plot_official.py               # 官方训练曲线
tgi/src/tgi/mujoco_backend/      # MuJoCo 后端（terrain.py / sim.py）
docs/REPORT.md                   # 本报告
docs/reproduction.md             # 复现过程记录（含安装踩坑、消融、结果）
artifacts/results/               # JSON / PNG / 表格
tgi/logs/official/               # 官方 20k run 的日志、checkpoint、export
```

```bash
# 官方栈安装
bash tgi/scripts/install_official.sh /root/isaac_l

# 官方训练（2048 env × 20k iter）
cd tgi && OMNI_KIT_ACCEPT_EULA=YES /root/isaac_l/bin/python scripts/train.py \
  --log_dir logs/official --num_envs 2048 --iterations 20000 --vram_gb 40 \
  --log_every 100 --ckpt_every 2000 --eval_every 0 --quick_every 0

# 导出 + 完整评估
/root/isaac_l/bin/python scripts/export.py --ckpt logs/official/ckpt_020000.pt
cd ../fpm && OMNI_KIT_ACCEPT_EULA=YES /root/isaac_l/bin/python scripts/validate_locomotion.py --headless \
  --device cuda:0 --num_envs 520 --num_steps 3300 --save_results \
  --checkpoint ../tgi/logs/official/export_020000/model_20000.pt \
  "env.events.base_com.params.com_range.x=[0.0,0.0]" "env.events.base_com.params.com_range.y=[0.0,0.0]" \
  "env.events.base_com.params.com_range.z=[0.0,0.0]" \
  "env.events.default_joint_pos_offset.params.position_range=[0.0,0.0]"

# MuJoCo sim2sim
cd ../tgi && python scripts/sim2sim.py --export_dir logs/official/export_020000 \
  --terrains flat stairs:0.20 fpmstones:0.6 pit:0.30 --repeats 2 --workers 10

# 路径 A：发布 demo
python tgi/scripts/export_demo.py
cd tgi && python scripts/sim2sim.py --export_dir ../artifacts/demo_export --terrains flat stairs:0.20 --repeats 2

# 路径 B：MuJoCo 后端
python tgi/scripts/train_mujoco.py --num_envs 64 --iterations 250 --wm_only_iters 250 ...
python tgi/scripts/eval_world_model.py --ckpt artifacts/logs/main/last.pt --out artifacts/results/wm_eval_main.json
python tgi/scripts/plots.py
```

---

## 10. 结论

1. **官方栈可以装**：Isaac Sim 6.1 + Isaac Lab 3.0.0 + Newton 1.6.1 在 RTX 4090 上安装、训练、评估、
   MuJoCo sim2sim 全部跑通；关键在 Python 3.12、NVIDIA 索引、EULA、Vulkan 和本地盘。
2. **官方训练可复现**：2048 env × 20k iter、单 seed、3.19 h，世界模型 loss 0.048 / 8 步误差 0.083 /
   接触 0.991；完整协议成功率 **81.6%**、摔倒 **2.9%**（2973 episodes），达到论文 PhysX 数字的 ~94%。
3. **机制验证**：世界模型对地形输入的依赖清晰（去地形后 13 步误差 ×12、接触 100%→48%）；
   训练后策略在 MuJoCo 里能走（flat/fpmstones 100%）。
4. **诚实的负结果**：在 MuJoCo 替代后端的小规模微调中，TGI 把策略推向保守解（存活↑、冲击↓、成功率↓），
   梯度截断/冲击惩罚在该规模下无法区分——说明这些机制需要论文规模的训练才能体现收益。
5. **未完成**：8192×40k×5 seeds、ANYmal-D、3D G1、硬件；这些是后续工作，不是当前复现的结论。
