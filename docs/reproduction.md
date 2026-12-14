# Terrain-Grounded Imagination：复现报告（缩减规模 + 替代仿真器）

本目录是对 [terrain-grounded-imagination](https://github.com/leggedrobotics/terrain-grounded-imagination)（TGI，
arXiv:2611.41771）的复现工作：代码通读、环境审计、可运行部分的全量复现，以及在没有 Isaac Lab 3 的机器上用
MuJoCo 替换仿真器后对 **训练算法本身** 的复现与消融。

---

## 0. 结论摘要

| 项目 | 结果 | 状态 |
|---|---|---|
| 仓库自带的 MuJoCo sim2sim（发布 demo 策略） | 26 个课程 ×2，flat/drop/stairs(≤0.20)/pit(≤0.30) 100% 通过（stairs 0.25 为 94%），sparse stones 随难度从 100% 降到 0% | ✅ 完整复现 |
| 官方 demo 策略导出（rsl-rl → ONNX/FPM） | 与仓库 `deploy/controller.py` 完全一致的 201 维观测接口，可直接跑 sim2sim | ✅ |
| TGI 训练循环（世界模型 + 地形查表 + 想象更新 + 梯度截断 + 冲击惩罚 + SGS 课程） | 用 MuJoCo 后端跑通仓库 `Trainer` 原代码：250 次世界模型预训练 + 750 次想象更新（另有 2 组消融） | ✅ 缩减规模 |
| 世界模型多步预测 | 16 步自回归：位置误差 0.5–1.7 cm、姿态 0.02–0.03 rad、接触准确率 93–100%；**去掉地形输入**后变成 6–9.6 cm / 0.04–0.16 rad / 26–48% | ✅ |
| 策略微调 / 消融 | TGI 微调把存活率 25%→63%、峰值脚力 1129→611 N，但成功率 22%→8%（保守解）；消融无法区分梯度截断/冲击惩罚的独立增益 | ✅（负结果） |
| **官方训练栈（Isaac Sim 6.1 + Isaac Lab 3.0.0 + Newton 1.6.1）** | **已装好并跑通**：headless Kit、G1 USD 转换、官方 `train.py` 冒烟、512/2048 env 吞吐实测 | ✅ 见 §2 |
| 官方缩减规模训练（2048 env × 20k iter，单 seed） | **已完成**（3.19 h，~2.0 it/s）：完整验证协议（520 env × 3300 步，~2973 episodes，startup randomization 关）**成功率 81.6%、摔倒 2.9%**；论文 40k/8192 env 的 PhysX 86.5% / Newton 91.8% 尚未达到，但已复现主要量级 | ✅ 见 §5.6 |

**一句话**：论文仿真栈最初判断为不可安装，但排查后**成功装上了 Isaac Sim 6.1.0.0 + Isaac Lab 3.0.0 +
Newton 1.6.1** 并跑通官方 `train.py`；在此基础上，我们复现了发布策略的部署/评估链路，并把仓库自己的训练代码
（MDP、可微地形查表、ImpulseWorldModel、FPM、想象更新、梯度截断、冲击惩罚、SGS 课程）原样接到 MuJoCo 上。
世界模型一侧给出了清晰的正结果（地形输入使 16 步预测的接触准确率从 26–48% 提升到 93–100%）；策略一侧在
MuJoCo 替代后端上得到保守解，而**官方栈上的缩减规模训练**给出了正常收敛的曲线（见 §2.4）。

**主要发现**：

1. **世界模型确实"读地形"**：同一份世界模型，把地形特征置零后 13 步位置误差 ×6、接触准确率 93%→33%
   （微调后 0.5 cm/100% vs 6 cm/48%）。这是论文核心机制在替代仿真器上的直接复现。
2. **训练循环可在缩减规模运行**：仓库 `Trainer` + 世界模型 + 想象更新 + 梯度截断 + 冲击惩罚 + SGS 全部
   原代码跑通；250 次世界模型预训练后 loss 5.4→0.21，8 步误差 9.8→0.27，接触准确率 0.85→0.98（微调后进一步到 0.10/0.15/0.98）。
3. **默认策略步长在缩减规模 + 预训练策略上不稳定**；降到 `3e-5`/Muon×1/去掉 LR 项后稳定，但策略收敛到
   "少走、轻踩"的保守解（存活 25%→63%，峰值力 1129→611 N，但成功率 22%→8%）。
4. **梯度截断与冲击惩罚的独立增益在本规模下无法区分**（截断触发率 0.2–0.3%；去冲击惩罚的峰值力甚至更低）。
5. **发布 demo 策略的 MuJoCo 链路完整复现**：26 个课程、flat/drop/stairs/pit 100%，sparse stones 随难度失败。

---

## 1. 仓库代码解读（阅读范围：全部 15k 行 Python）

### 1.1 训练循环（`tgi/src/tgi/training/trainer.py`）

每次迭代：

1. `Collector` 用当前策略在仿真器中采集 `utd` 个控制步（动作噪声 0.1），FPM 预测落脚点 → 只看落脚点周围的
   7×7 高程块；
2. 取 8 步自回归窗口训练世界模型：状态增量 + 每只脚的接触 logits + 接触力（`ImpulseWorldModel`）；
3. 从 replay buffer 采样状态，策略把世界模型滚动 `horizon` 步（默认 32），
   `G_t = r_t + γ(1-d_t)((1-λ_t)V(s_{t+1}) + λ_t G_{t+1})`，在**想象**中反传回报更新策略，末端 bootstraps 评论家；
   - `λ_t = 0` 出现在「想象 touchdown × 支撑不足」的位置（梯度截断，`--pg_event`）；
   - 冲击惩罚：`w_impact · Σ max(|F_sole| - impact_n, 0)/100`，F 来自世界模型；
4. FPM 持续用 buffer 里的落脚点标签重训；
5. SGS 课程按「地形单元 × 出生点 × 行进方向」的成功率重采样。

### 1.2 世界模型（`tgi/src/tgi/world_model/networks.py`）

`ImpulseWorldModel` 不是普通残差 MLP：它预测**自由运动增量** + 每个脚掌的载荷概率、法向力大小、切向方向、
压力中心，再通过**精确接触雅可比** `J^T W` 把接触冲量加到状态增量上。接触由「脚掌到脚下最高地形」的间隙 φ
解析门控（`sigmoid((GATE_EPS-φ)/GATE_TAU)`），摩擦力锥/压力中心也被硬约束。脚力标签是仿真器净接触力（世界系），
接触 logits 用 BCE。这一结构让「地形 ⇒ 接触」的关系可微且物理一致。

### 1.3 地形查表（`tgi/src/tgi/mdp/terrain.py`、`heightmap.py`、`mdp.py`）

- 全局高程图（raycast 一次）→ `HeightMap.query` 双线性、可微；`query_nearest` 用于边/支撑的精确判定；
- `TerrainFeatures.wm_features`：骨盆高度、base 网格 35 点、每只脚 15 个脚掌点的相对高度与「未支撑占比」；
- `foot_contact_geometry`：脚掌到脚下最高地形的间隙 φ、法向、接触点 → 世界模型输入；
- 支撑场（support field）与边场（edge field）是卷积/池化得到的光滑场，其梯度把脚掌拉向石块中心、推离台阶边缘；
- 所有 reward/termination 都从这套查表读地形，因此仿真器与想象中完全同一套计算。

### 1.4 感知

- FPM（`foothold prediction model`）从 70 维本体状态预测双脚下一次落点（骨盆系），策略只看落点周围的
  7×7 高程 patch（2×51 维）+ 99 维本体；`perceive`、`FootholdScan` 在仿真和想象中复用。
- 3D 分支（`tgi_g1_3d` / `tgi_anymal`）把高程图换成 3D 距离场、双 LiDAR 体素、碰撞球，训练循环同构。

### 1.5 评估/部署链路

`export.py` 把 `Policy` 的 running norm 折进第一层（baked actor），写 rsl-rl 3.x checkpoint、TorchScript FPM、
ONNX 和 `deploy.json`；`tgi/scripts/sim2sim.py` 在纯 MuJoCo 中用 Unitree 官方 G1（500 Hz 物理、50 Hz 控制、
20 ms 延迟、射线感知）跑课程。这条链路不依赖 Isaac，是本次复现的第一条路径。

---

## 2. 官方训练栈：从"装不了"到跑通（已解决）

### 2.1 最初的错误结论

一开始我在默认 pip 配置（`mirrors.cloud.aliyuncs.com`）上查到 `isaacsim` 最高 4.5.0.0、`isaaclab` 最高 2.1.0，
于是判断"论文要求的 Isaac Lab 3.0.0 + Isaac Sim 6.1 + Newton 1.6.1 装不了"。**这个判断是错的**：

- 镜像的 `pip index versions` 结果被本地 HTTP 缓存命中（旧索引），清掉后再查，镜像上 **有 isaacsim 6.1.0.0 /
  6.2.0.0 和 isaaclab 3.0.0**；
- `newton`（物理引擎）在 PyPI 上就有 **1.6.1**；
- Isaac Lab 的 GitHub v3.0.0 release、Isaac Sim 的 v6.1.0 release 都在。

真正需要解决的是：Python 3.12、NVIDIA 专有 wheel 索引、EULA、Vulkan、以及装到哪个文件系统。

### 2.2 最终可用的安装配方（`tgi/scripts/install_official.sh`）

```bash
# Python 3.12（Isaac Sim 6.1 的 wheel 是 cp312；系统只有 3.10）
uv python install 3.12 && uv venv --python 3.12 /root/isaac_l
/root/isaac_l/bin/python -m ensurepip --upgrade

# Vulkan/GL（headless Kit 需要 Vulkan loader）
apt-get install -y libvulkan1 vulkan-tools libgl1 libegl1 libxrandr2 libxt6 libxi6 libxcursor1 libxinerama1

pip install torch==2.11.0 torchvision==0.26.0 \
  -i https://mirrors.cloud.aliyuncs.com/pypi/simple --extra-index-url https://pypi.nvidia.com
pip install "isaacsim[all]==6.1.0.0" \
  -i https://mirrors.cloud.aliyuncs.com/pypi/simple --extra-index-url https://pypi.nvidia.com
pip install "isaaclab==3.0.0" newton==1.6.1 warp-lang==1.17.0 \
  -i https://mirrors.cloud.aliyuncs.com/pypi/simple --extra-index-url https://pypi.nvidia.com
```

关键坑（都已在脚本里处理）：

1. **Python 必须是 3.12**（`isaacsim` 6.1 的 wheel 只有 cp312；Ubuntu 22.04 自带 3.10）。
2. **`--extra-index-url https://pypi.nvidia.com`**：`isaacsim-core` 依赖
   `opencv-python-headless-noffmpeg==4.14.0.94rc1` 等 NVIDIA 专有 wheel，PyPI 上没有；NVIDIA 索引不是标准
   `/simple` 布局，`pip download` 能正常解析。
3. **`OMNI_KIT_ACCEPT_EULA=YES`**：Kit 首次启动会交互式问 EULA，非交互会
   `Unable to bootstrap inner kit kernel: EULA not accepted`。
4. **装在本地盘**：先装到 `/mnt/data`（CPFS）时 pip 写小文件只有 ~250 KB/s，30 分钟都装不完；改到
   `/root/isaac_l`（根盘，~68 GB 空闲）后 10 分钟内装完。
5. Isaac Lab 3.0.0 的 `[isaacsim]` extra 钉的是 6.2.0.0，但仓库测试的是 6.1；**base isaaclab 3.0.0 不依赖
   isaacsim**，所以单独装 6.1.0.0 即可，实测可用。
6. Vulkan 能看到 RTX 4090（`vulkaninfo --summary`），headless AppLauncher 正常。

### 2.3 验证结果

| 检查 | 结果 |
|---|---|
| `import torch, warp, newton, isaacsim, isaaclab` | ✅ torch 2.11.0+cu130 / warp 1.17.0 / newton 1.6.1 / isaacsim 6.1.0.0 / isaaclab 3.0.0 |
| Headless `AppLauncher` + Kit | ✅ `APP_LAUNCH_OK`，Warp CUDA 初始化，RTX 4090 (44 GiB, sm_89) |
| `isaaclab_newton` / `fpm.tasks` / `tgi.env.sim` | ✅ 全部导入 |
| `tgi/scripts/convert_g1_usd.py` | ✅ `g1_newton.usd`（29 个 collision gprims，28 MB） |
| 官方 `scripts/train.py` 冒烟（2 env × 2 iter） | ✅ 生成 `ckpt_000002.pt` / `last.pt` |
| 官方训练吞吐（512 env） | ✅ **~3.1–3.5 it/s**，VRAM 1.4 GB torch + 0.2 GB sim |
| 官方训练吞吐（2048 env） | ✅ **~1.94 it/s**，VRAM 4.3 GB，GPU 100% |
| 2048 env × 20k iter 正式 run | ⏳ 进行中；前 1000 次迭代世界模型已收敛、想象回报 +1.72、仿真 episode 49→241 步（见 §2.4/§5.6） |

### 2.4 官方缩减规模训练（进行中）

按论文/仓库默认配方，只改规模：

```bash
cd tgi && OMNI_KIT_ACCEPT_EULA=YES /root/isaac_l/bin/python scripts/train.py \
  --log_dir logs/official --num_envs 2048 --iterations 20000 --vram_gb 40 \
  --log_every 100 --ckpt_every 2000 --eval_every 0 --quick_every 0
```

前 100 次迭代的曲线：`wm_loss 0.876`、8 步误差 `1.71`、接触准确率 `0.979`、脚力误差 `12.5 N / 8.1 N`
（2048 env 的 warmup 数据量足够，世界模型一开始就比 MuJoCo 后端的收敛快得多）。完整曲线与评估结果在
`tgi/logs/official/`，本报告的 §5.6 会在 run 结束后更新。

> 说明：**论文规模的 8192 env × 40k iter × 5 seeds 仍未跑**（在 4090 上按 1.94 it/s 估算约 2.9 h/seed，
> 5 seeds ≈ 15 h，且显存不足以同时跑多份）。但"装不了"这个障碍已经消除，官方训练/导出/评估链路全部可用。

## 3. 路径 A：发布策略的 MuJoCo sim2sim 复现

### 3.1 导出

`tgi/scripts/export_demo.py`（等价于 `tgi/scripts/export.py` 的 demo 版本）：

- `fpm/demo/model_10000.pt`（rsl-rl 3.x actor，201 维观测）→ `policy.onnx`；
- `fpm/demo/foot_model_10002.pt`（TorchScript FPM）→ `foot_model.onnx`；
- `tgi/src/tgi/deploy/g1_gains.json` + `DEFAULT_POSE` + `ACTION_SCALE` → `deploy.json`。

校验：actor 输入 201 = `PROPRIO_DIM 99 + FOOTHOLD_SCAN_DIM 102`；FPM 输入 70 维、输出 4。

### 3.2 课程结果（`artifacts/results/sim2sim_full.json`）

每个课程 2 个随机种子 × 8 个速度指令（flat 为 16 个方向/速度组合），20 s；"crossed" 为越过课程的成功率。

| 课程 | 次数 | 存活 | 通过 | 速度误差 |
|---|---|---|---|---|
| flat | 32 | 100% | 100% | 0.098 |
| drop:0.10/0.15/0.20 | 16 each | 100% | 100% | 0.096–0.101 |
| stairs / 0.15 / 0.20 | 16 each | 100% | 100% | 0.105–0.108 |
| stairs:0.25 | 16 | 94% | 94% | 0.129 |
| pit:0.10 / 0.20 / 0.30 | 16 each | 100% | 100% | 0.093–0.096 |
| pit:0.40 | 16 | 38% | 38% | 0.435 |
| blocks / blocks:0.22 | 16 each | 94–100% | 69–75% | 0.12–0.14 |
| fpmstones:0.3 / 0.6 / 0.9 | 16 each | 100/94/69% | 同左 | 0.12–0.17 |
| fpmstones:1.0 | 16 | 0% | 0% | 0.342 |
| stones:0.10 (gap 10 cm) | 16 | 88% | 81% | 0.171 |
| stones:0.20 | 16 | 50% | 44% | 0.222 |
| stones:0.17:0.28 | 16 | 25% | 19% | 0.259 |
| stones:0.25:0.20 | 16 | 0% | 0% | 0.315 |
| noise:0.15/0.20 | 16 each | 56/88% | 56/75% | 0.19–0.21 |

这与论文立场一致：**该 demo 是 PPO/FPM 基线**（`fpm/README` 的 pretrained policy），在平台/楼梯/坑/跌落这类
连续地形上可靠，在 sparse stepping stones 的最难档和 0.4 m 深坑上失败。图：`artifacts/results/sim2sim_*.json`。

> 说明：仓库 README 的 SOTA 数字来自 40k 迭代的 TGI 策略，本仓库的 demo 并不是它；demo 的结果用于验证
> 「部署 → MuJoCo → 课程评估」这条链路，以及提供路径 B 的初始化/基线。

---

## 4. 路径 B：TGI 训练（MuJoCo 后端，缩减规模）

### 4.1 替换了什么、保留了什么

`tgi/src/tgi/mujoco_backend/sim.py::MujocoLocoSim` 与 `tgi.env.sim.IsaacLocoSim` 同接口；`tgi/scripts/train_mujoco.py`
在构造 `Trainer` 前把 `IsaacLocoSim` 替换掉。**仓库训练器、世界模型、策略、评论家、FPM、MDP、奖励、终止、
SGS、梯度截断、冲击惩罚全部是原代码**。

- **地形**：`TerrainBank` 生成 4 行（难度）× 8 列（flat / stairs / stairs_inv / stones / gaps / pit / rough /
  blocks）的 8 m × 8 m 连续地形银行，2.5 cm 高度图。**同一张高度图同时用作 MuJoCo heightfield 和
  `HeightMap`**（因此地形确实"来自仿真器"，与论文一致），支撑场/边场/lava 从它计算。
- **机器人**：Unitree G1 MJCF（29 DoF，mesh 碰撞 + 每脚 4 个球接触），PD 力矩由 `g1_gains.json` 增益、
  `effort_limit` 裁剪，50 Hz 控制 / 250 Hz 物理（每个控制步 5 个物理子步；论文环境是 200 Hz，这里因
  MuJoCo heightfield 与 capsule 的接触稳定性选了 250 Hz，见 §6）。
- **观测**：编码器偏置 ±0.015（只进观测）、0–4 个物理步的执行延迟、动作噪声；`xi` 的其余维度固定
  （摩擦/质心/质量随机化需要在每个 env 复制 MjModel，代价过高，见 §6）。
- **接触标签**：每只脚在控制步内所有物理子步的净接触力均值（`mj_contactForce` 变换到世界系），与
  Isaac 的 `net_forces_w_history` 语义一致。
- **课程**：`SuccessGuidedSampler`（仓库原类）在 32 个（难度 × 地形）配置上采样；`--sgs_dirs 1`、`--sgs_spawns 1`
  （我们的地形是 1D 的楼梯/沟，不能像论文的 4 向 pyramid 一样随机朝向）。
- **策略初始化**：为了在缩减规模下有意义的起点，从发布 demo（PPO 基线）初始化 `Policy`/`FPM`：demo actor 是
  无归一化的 MLP，TGI `Policy` 前置 running norm，因此把 norm 设为恒等（`var=1-eps²`，`count=max` 冻结）后
  逐层拷贝，初始行为与 demo 完全一致；FPM 权重和输入归一化直接拷贝。**论文是从随机初始化训练 40k 迭代，
  这里是从 PPO demo 微调 2000 迭代**，见 §6。

### 4.2 训练规模与速度

| 项 | 论文 | 本次 |
|---|---|---|
| 并行环境 | 8192 | 64（消融 48） |
| 迭代 | 40000 | 250 次世界模型 + 750 次想象更新（微调） |
| 每迭代仿真步 | 0.4 × 8192 | 0.5 × 64 |
| 世界模型更新/迭代 | 8 × 2048 × 8 步 | 4 × 512 × 8 步 |
| 想象 horizon / batch | 32 / 2048 | 12 / 256 |
| 地形类型/难度 | 13 类 × 10 级 | 8 类 × 4 级 |
| 速度 | ~1.45 it/s（RTX PRO 6000） | ~1.0 it/s（仅世界模型）/ ~0.65 it/s（含策略更新），RTX 4090 |
| 总仿真转场 | ~3.3e8 | ~1.3e5（主 run，含预训练） |

### 4.3 世界模型拟合结果（`artifacts/logs/main/train_log.csv` 预训练，`artifacts/logs/tune1/train_log.csv` 微调）

- 世界模型 loss：5.38（it 25）→ 0.18（it 350）→ 0.10（微调后）；
- 8 步归一化状态误差：9.77 → 0.24 → 0.15；
- 接触 logits 准确率：0.85 → 0.98 → 0.98；
- 接触力误差：128 N → ~80 N → 40–90 N（单脚净力约 170 N）；
- `pg_event steps`（被截断的想象步占比）：0.2–0.3%（论文的 sparse 地形上更高）。

### 4.4 多步预测与地形消融（`tgi/scripts/eval_world_model.py`）

用 24 个环境采集 100 步未见转场，从随机起点自回归 16 步：

| 预测步 | 位置误差 (m) | 姿态误差 (rad) | 接触准确率 | 力误差 (N) |
|---|---|---|---|---|
| 1 | 0.001 | 0.005 | 0.95 | 90 |
| 5 | 0.006 | 0.014 | 0.92 | 99 |
| 9 | 0.009 | 0.021 | 0.96 | 95 |
| 13 | 0.013 | 0.026 | 0.93 | 94 |
| **去掉地形输入** | | | | |
| 1 | 0.005 | 0.009 | 0.88 | 159 |
| 5 | 0.030 | 0.050 | 0.86 | 169 |
| 9 | 0.055 | 0.093 | 0.40 | 169 |
| 13 | 0.078 | 0.132 | 0.33 | 175 |

**这是本次复现最直接的证据**：把地形特征置零后，13 步位置误差 ×6、姿态误差 ×5、接触准确率从 93% 掉到 33%，
说明世界模型确实通过可微地形查表读取地形，而不是靠本体动力学外推。

在策略微调之后（`artifacts/results/wm_eval_main.json`，第 1000 次 checkpoint），世界模型继续跟踪新策略的分布，
而且因为策略更保守、预测更容易，误差更小：

| 预测步 | 位置 (m) | 姿态 (rad) | 接触准确率 | 力误差 (N) |
|---|---|---|---|---|
| 1 | 0.000 | 0.002 | 1.00 | 45 |
| 5 | 0.002 | 0.008 | 0.99 | 42 |
| 9 | 0.003 | 0.014 | 0.99 | 40 |
| 13 | 0.005 | 0.020 | 1.00 | 44 |
| **去掉地形** | | | | |
| 1 | 0.003 | 0.006 | 1.00 | 151 |
| 5 | 0.020 | 0.024 | 0.99 | 162 |
| 9 | 0.040 | 0.034 | 0.96 | 164 |
| 13 | 0.060 | 0.038 | 0.48 | 171 |

图：`artifacts/results/wm_eval.png`。

### 4.5 策略微调与消融（`tgi/scripts/eval_mujoco.py`）

评估协议：32 个地形单元（4 难度 × 8 类）各 2 个 episode，固定朝向 +x、速度指令 0.5 m/s、8 s、无观测噪声；
成功 = 不摔倒且至少走完 70% 指令距离；同时记录峰值脚力与速度跟踪误差。

**demo 基线**（`artifacts/results/eval_demo_8s.json`，95 episodes）：成功率 22.1%，存活 25.3%，平均距离 2.12 m，
速度跟踪误差 0.323 m/s，峰值脚力 1129 N。分地形：

| 地形 | episodes | 成功 | 存活 | 速度误差 | 峰值力 |
|---|---|---|---|---|---|
| flat | 8 | 88% | 88% | 0.098 | 1151 |
| stairs | 10 | 0% | 20% | 0.428 | 1218 |
| stairs_inv | 16 | 12% | 12% | 0.374 | 1059 |
| stones | 10 | 30% | 30% | 0.234 | 1011 |
| gaps | 14 | 0% | 0% | 0.359 | 1292 |
| pit | 11 | 18% | 27% | 0.289 | 1027 |
| rough | 17 | 6% | 6% | 0.449 | 1173 |
| blocks | 9 | 67% | 67% | 0.168 | 1054 |

> 这是 PPO demo 在**我们的 MuJoCo 环境**里的表现。它只在 flat/blocks 上稳定，说明替代仿真器的地形
> （2.5 cm heightfield、mesh 足端接触）与 Isaac/Newton 的差异对策略是实质性的；这正是我们要在
> §5.4 中作为基线、并观察 TGI 微调能否改善的对象。

**训练配方调整（重要）**：直接沿用论文/仓库默认的策略优化设置（`pi_lr 2e-4`、Muon ×4、`lr_coef 0.1`、
horizon 32）在我们的缩减规模 + 预训练策略上**发散**：想象回报下降、仿真速度误差从 0.27 升到 0.71 m/s、
episode 缩短到 ~100 步。原因和修正在 §5.5 讨论。最终采用：`pi_lr 3e-5`、`pi_muon_mult 1`、`pi_mult_decay 0`、
`lr_coef 0`（只用重参数化梯度）、`horizon 12`、世界模型 `lr 1e-4`；从 250 次迭代的 checkpoint 继续到
第 1000 次（750 次想象更新）。

---

## 5. 结果汇总

### 5.1 路径 A（sim2sim）

见 §3.2 表。

### 5.2 世界模型

见 §4.3、§4.4。

### 5.3 训练曲线

- `artifacts/results/training_main.png`：第一次 run（论文默认策略设置）的 loss / 误差 / 接触准确率 / 想象回报。
  世界模型在 250 次内收敛，随后默认策略步长使想象回报和仿真跟踪变差——这是 §4.5 "训练配方调整" 的证据。
- `artifacts/results/training_tune.png`：微调阶段（250→1040 次）的同一组曲线。世界模型 loss 从 0.3 降到 0.10，
  8 步误差 0.25→0.15，接触准确率稳定在 0.98；但仿真采集的速度误差从 0.25 升到 0.64 m/s（保守化），
  这是 §5.4 中成功率下降的直接原因。
- `artifacts/results/forces_tune.png`：接触力误差（f_err 60–90 N、fz 50–65 N）与想象冲击 vs 仿真冲击的相关性
  （两者同向变化，世界模型低估约 2 倍）。
- `artifacts/results/wm_eval.png`：16 步多步预测，完整 vs 去掉地形。
- `artifacts/results/policy_comparison.png`：demo / TGI / 去截断 / 去冲击惩罚的分地形成功率与速度误差。

### 5.4 策略：demo 基线 vs TGI 微调 vs 消融（自建 MuJoCo 课程）

最终检查点（从共用的第 250 次 checkpoint 出发，各训练 750 次策略更新；完整版 64 env，消融 48 env），
32 个地形单元 × 2 episode、固定朝向 +x、0.5 m/s、8 s、无观测噪声：

| 指标 | demo 基线 | TGI（完整） | 去梯度截断 | 去冲击惩罚 |
|---|---|---|---|---|
| episodes | 95 | 75 | 69 | 77 |
| 成功率（≥70% 指令距离且不摔） | **22.1%** | 8.0% | 10.1% | 6.5% |
| 存活率 | 25.3% | **62.7%** | 58.0% | 62.3% |
| 平均距离 (m) | **2.12** | 0.94 | 1.03 | 0.84 |
| 速度跟踪误差 (m/s) | **0.323** | 0.466 | 0.519 | 0.462 |
| 平均峰值脚力 (N) | 1129 | 611 | 685 | **581** |
| 峰值脚力 >450 N 的 episode | 100% | 52% | 68% | 53% |

图：`artifacts/results/policy_comparison.png`；表：`artifacts/results/policy_table.md`。

**训练轨迹**（`artifacts/results/eval_tune1_400.json`、`eval_tune1_600.json`）：400 次迭代时 TGI 与 demo 基本持平
（成功率 22.3% vs 22.1%、速度误差 0.301 vs 0.323 m/s、峰值脚力 1088 vs 1129 N），600 次之后转向保守解；
最终检查点（1000 次）已完全保守化。也就是说，**在缩减规模下，TGI 的优化信号先维持性能、随后把策略推向
安全但缓慢的局部最优**，而不是像论文那样在 40k 迭代里同时提升速度和成功率。

**解读（诚实结论）**：

1. 在 64 环境、750 次策略更新的缩减规模下，TGI 微调**没有**提升论文意义上的成功率；它把策略推向了
   "少走、轻踩"的保守解：存活率 25%→63%、峰值脚力 1129→611 N、硬冲击 episode 100%→52%，但平均前进
   距离 2.12→0.94 m，于是 70% 距离的成功判据下成功率反而下降。
2. 这与 `mdp.reward` 的权衡一致：速度跟踪项（`w_lin=2`）与冲击、落脚点、动作率、姿态等惩罚竞争；在
   缩小规模下，保守步态是更容易的局部最优。
3. **消融没有给出干净的机制增益**：
   - 去掉梯度截断：成功率 10.1%（略高）、峰值力 685（略高）、存活 58%（略低）。截断触发率只有 0.2–0.3%，
     它主要是在移除梯度信号，而不是提供论文中 sparse 地形上的保护；
   - 去掉冲击惩罚：成功率 6.5%、峰值力 581（最低）。所以**评估中的脚力下降主要来自保守步态，而不是
     冲击惩罚**；冲击惩罚的效果只在训练分布内可见（采集阶段的 `impact sim`：完整 0.064–0.068，去惩罚
     0.076–0.083，单位 100 N）。
4. 这些差异都在小样本 + 单 seed 的噪声范围内（±3–5 个百分点），不应过度解读；它们说明的是**这个规模下
   机制无法被可靠区分**，而不是机制无效。

### 5.5 缩减规模下的训练稳定性（复现发现）

论文的默认策略优化设置是为 **从零训练 + 8192 环境 + 40k 迭代** 设计的。把它直接用于 **64 环境、从 PPO 策略
微调** 时我们观察到：

- 第一次 run（`artifacts/logs/main`）从第 300 次迭代开始想象更新，想象回报 `J` 先升后剧烈波动，仿真采集速度误差
  从 0.27 升到 0.71 m/s，episode 长度从 ~270 步降到 ~100 步；
- 策略梯度范数 15–27（裁剪到 1），评论家 loss 从 0.3 升到 1.2；
- `pg_event` 截断只触发 ~0.2% 的想象步（论文的 sparse 地形上明显更高）。

把策略步长降到 `3e-5`、Muon 倍数 1、去掉 likelihood-ratio 项（`lr_coef 0`）、horizon 12 后训练稳定
（`artifacts/logs/tune1`）：想象存活 ~0.95、采集速度误差在 0.25–0.38 m/s 之间（900 次迭代后再次升到 0.64 m/s，
对应 §5.4 的保守化），评论家 loss < 1.0。**结论**：TGI 的梯度截断/冲击惩罚机制在
缩减规模下仍可运行，但论文级别的稳定性依赖于其训练规模；微调已收敛的策略需要小得多的策略步长。这一
"负结果"本身对复现是有信息量的。

### 5.6 官方 Isaac Lab/Newton 栈上的缩减规模训练（新增，进行中）

装好官方栈后按论文默认配方（仅改 `--num_envs 2048 --iterations 20000`）启动训练，
`artifacts/results/official_training.png`（`tgi/scripts/plot_official.py`，数据在 `tgi/logs/official/`）：
每 100 次迭代一条日志，checkpoint 每 2000 次。

前 1000 次迭代（2026-12-11 12:13–15:25，4090，2048 env，VRAM 7.4 GB；20k 迭代耗时 3.19 h，平均 ~2.0 it/s）：

| 指标 | it 100 | it 600 | it 1000 | it 3400 | it 11600 |
|---|---|---|---|---|---|
| 世界模型 loss | 0.876 | 0.076 | 0.097 | 0.085 | **0.048** |
| 8 步状态误差 | 1.71 | 0.122 | 0.137 | 0.137 | **0.083** |
| 接触准确率 | 0.979 | 0.990 | 0.972 | 0.980 | **0.991** |
| 想象回报 | - | +0.80 | +1.72 | +2.18 | **+2.46** |
| 想象存活 | - | 0.43 | 0.90 | 0.95 | **0.982** |
| 仿真速度误差 (m/s) | 0.796 | 0.503 | 0.576 | 0.408 | **0.197** |
| 采集 episode 长度 | 49 | 58 | 241 | 661 | **974** |
| 仿真 reward | -0.22 | +0.51 | +1.15 | +1.45 | **+1.52** |
| 吞吐 (it/s) | 1.94 | 1.78 | 1.72 | 1.85 | **2.01** |

**官方评估**（`tgi/scripts/export.py` + fpm locomotion 验证）：

| checkpoint / 协议 | [all] 成功率 | [all] 摔倒率 | episodes |
|---|---|---|---|
| `ckpt_002000` quick（260 env × 1100 步） | 2.0% | 9.7% | 403 |
| `ckpt_010000` quick | 77.4% | 9.8% | 492 |
| `ckpt_020000` quick | 79.7% | 2.9% | 486 |
| **`ckpt_020000` 完整协议**（520 env × 3300 步，startup randomization 置零） | **81.6%** | **2.9%** | **2973** |

完整协议分地形（对照组：`ckpt_020000`，2973 episodes）：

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
| **[train (incl. flat)]** | 80.9 | 2.4 | 1829 |
| **[ood]** | 82.6 | 3.8 | 1144 |
| **[sparse]** | 79.8 | 9.6 | 695 |
| **[all]** | **81.6** | **2.9** | **2973** |

与论文 Table II（40k iter / 8192 env / 5 seeds）对比：

| 设置 | 成功率 | 摔倒率 |
|---|---|---|
| 论文 TGI（Newton） | 91.8 ± 1.2 | 1.0 ± 0.2 |
| 论文 TGI（PhysX, sim-to-sim） | 86.5 ± 2.2 | 1.0 ± 0.2 |
| **本次（2048 env × 20k，PhysX）** | **81.6** | **2.9** |

即：**用 1/4 的环境数、一半的迭代、单 seed，达到论文 PhysX 数字的 ~94%、Newton 数字的 ~89%**；剩余差距主要
来自训练规模（尤其是 stepping_stones/concentric_gaps/pyramid_stairs_inv 这些 sparse 地形，摔倒率仍偏高）。

**sim2sim（MuJoCo）**：用同一个 `export_020000` 跑仓库的 `tgi/scripts/sim2sim.py`（Unitree G1，500 Hz，20 ms
延迟，射线感知）：

| 课程 | 存活 | 通过 | 速度误差 |
|---|---|---|---|
| flat | 100% | 100% | 0.105 |
| fpmstones:0.6 / 0.9 | 100% | 100% | 0.112 |
| stones:0.20 | 88% | 88% | 0.120 |
| pit:0.30 | 88% | 88% | 0.161 |
| stairs:0.20 / 0.25 | 75% / 38% | 同左 | 0.22 / 0.35 |
| pit:0.40 | 12% | 12% | 0.447 |

结果：`artifacts/results/sim2sim_tgi_20k.json`。即官方训练出的 TGI 策略在 MuJoCo 里也能走（flat/fpmstones 100%、
sparse stones 88%），说明策略至少部分学到了与仿真器无关的步态；楼梯/pit:0.40 的差距是真实存在的域间隙。

和 MuJoCo 替代后端的负结果不同，**官方栈上同样的 TGI 代码在 300 次想象更新后就开始明显改善**
（想象回报由负转正、存活率 0.43、仿真速度误差 0.80→0.50 m/s、episode 变长）。这说明 §5.4/§5.5 的保守解
主要是替代仿真器/规模/初始化造成的，而不是 TGI 算法本身。训练仍在进行；完整的 20k 曲线和官方评估
（`isaac_eval.sh` / `validate_locomotion.py`）将在 run 结束后补入。

## 6. 与论文的差异与局限

1. **仿真器不同**：Isaac Lab 3 / Newton → MuJoCo；接触求解器、执行器延迟和摩擦模型不同。机器人碰撞模型
   用 Unitree 的 mesh + 4 球脚掌（与仓库自己的 sim2sim 一致），而训练 MDP 的 FK/接触几何使用 mjlab 的
   `g1_kinematics.xml`（capsule）。两者腿部链几何在 1e-7 m 内一致，躯干差 ~1 cm；世界模型在我们自己的数据上
   重新拟合，因此内部一致。
2. **物理频率**：250 Hz（论文 200 Hz）。选 250 Hz 是因为 MuJoCo heightfield 上 capsule 足端会产生数百个
   接触；改用 Unitree mesh 足端后，250 Hz 在楼梯课程上与 demo 策略配合最稳定（200/500 Hz 的对照试验显示
   200 Hz 楼梯几乎全摔、500 Hz 出现 NaN/不稳定）。
3. **地形**：自建 2.5D 地形银行（8 类 × 4 难度），不是 Isaac Lab 的 13 类 × 10 级；没有 3D overhang / LiDAR。
4. **规模**：64 env × 2000 iter（~2.5e5 transitions） vs 8192 × 40k（~3.3e8），世界模型 batch/horizon 也小。
5. **初始化**：从 PPO demo 微调而非随机初始化；FPM 冻结（论文持续重训）。因此策略指标衡量的是"TGI 微调
   能否在替代仿真器中保持/改进 demo"，而不是"从零训练到论文水平"。
6. **域随机化**：摩擦/质心/质量随机化未实现（共享 MjModel）；保留了编码器偏置、执行延迟、动作噪声。
7. **未复现**：5 seeds、10 级课程、13 地形验证集、ANYmal-D / 3D G1、硬件、MuJoCo 视频中的真实 TGI 40k
   策略（仓库未发布）。
8. **无渲染**：本机没有 EGL/OSMesa/GLFW 可用的 MuJoCo 渲染后端（`mujoco.Renderer` 在三种后端下均失败），
   因此没有产出 sim2sim 视频；仓库自带 `media/*.gif` 仍是论文视频。
9. **梯度截断**在我们地形上的触发率仅 ~0.2–0.3%（论文在 sparse 地形上更高），因此消融差异的方差较大；见 §5.4。

---

## 7. 复现判定清单

| 论文要素 | 复现程度 | 证据/位置 |
|---|---|---|
| 发布策略的部署/评估（sim2sim） | ✅ 完整 | §3.2、`sim2sim_full.json` |
| 世界模型结构（impulse + 接触门控 + J^T W） | ✅ 原代码 | §1.2、`train_log.csv` |
| 地形从仿真器读取、可微查表 | ✅ 完整 | §4.4、`wm_eval*.json/png` |
| 想象中反传回报更新策略 | ✅ 原代码、缩减规模 | §4.3、§5.4 |
| 梯度截断（event-gated return） | ⚠️ 运行但触发率 0.2–0.3%，消融无显著差异 | §5.4 |
| 冲击惩罚 | ⚠️ 训练分布内可见，评估差异混杂 | §5.4、§5.3 |
| 成功引导课程（SGS） | ✅ 原代码运行 | `sgs_*` 日志、§4.1 |
| FPM 感知 / 落脚点 patch | ✅ 使用发布 FPM（冻结） | §4.1 |
| 官方训练栈可运行 | ✅ Isaac Sim 6.1 + Isaac Lab 3.0.0 + Newton 1.6.1 | §2 |
| 论文 Table II 的 91.8% 等数字 | ⏳ 需要 8192 env × 40k × 5 seeds（约 15 h）；官方缩减 run 进行中 | §2.4 |
| 5 seeds / 13 地形 / ANYmal-D / 3D G1 / 硬件 | ❌ 本机不可行 | §6 |

---

## 8. 文件与复现命令

```
# 代码（tgi/）
tgi/scripts/                     # 复现脚本 + 工具 + bash 启动命令（扁平，不嵌套）
  train_mujoco.py                # 用仓库 Trainer 训练（--init_ckpt demo 初始化）
  eval_mujoco.py                 # 策略评估（demo 或 TGI checkpoint）
  eval_world_model.py            # 世界模型多步预测 + 地形消融
  collect_vla_data.py            # VLA 采集（官方策略 + 双 RGB 相机）
  rollout_vla.py / eval_vla_offline.py / vla_infer_server.py
                                 # 闭环 rollout / 离线评估 / 推理服务端
  vla_common.py                  # VLA 共用模块（被入口脚本导入）
  plots.py / summarize.py / npz_to_lerobot.py / ...  # 绘图/汇总/转换/对比/检查工具
  run_all.sh / run_vla_pipeline.sh / install_official.sh  # bash 启动命令
tgi/src/tgi/mujoco_backend/      # MuJoCo 后端（tgi 包子模块）
  terrain.py                     # 2.5D 地形银行（与 heightmap 同源）
  sim.py                         # IsaacLocoSim 兼容的 MuJoCo 后端

# 文档（docs/）
docs/reproduction.md             # 本文件（复现过程记录）
docs/REPORT.md                   # 完整复现报告
docs/VLA_DATA_REPORT.md          # VLA 数据报告

# 产物（artifacts/，已 gitignore）
artifacts/logs/                  # MuJoCo 训练记录（checkpoint / csv / stdout）
artifacts/results/               # 结果（图、表、评测 json）
artifacts/videos/                # 渲染视频
artifacts/demo_export/           # 模型导出（onnx + deploy.json）
artifacts/vla_data/              # 采集数据（npz + LeRobot v3）
artifacts/vla_logs/              # VLA 训练记录（config + checkpoint）
```

```bash
# 依赖
pip install mujoco==3.3.7 warp-lang onnx onnxruntime mediapy trimesh
pip install -e fpm --no-deps && pip install -e tgi --no-deps

# 路径 A：导出 + sim2sim
python tgi/scripts/export_demo.py
cd tgi && python scripts/sim2sim.py --export_dir ../artifacts/demo_export \
  --terrains flat stairs:0.20 stones:0.20 pit:0.30 fpmstones:0.6 --repeats 2 --workers 8

# 路径 B：世界模型预训练（250 次，只训世界模型）
python tgi/scripts/train_mujoco.py --num_envs 64 --iterations 250 --wm_only_iters 250 \
  --wm_batches 4 --wm_batch 512 --wm_window 8 --horizon 12 --pi_batch 256 --utd 0.5 \
  --sgs_dirs 1 --sgs_spawns 1 --pushes 0 --phys_hz 250 --res 0.025 --hm_res 0.025 \
  --compile 0 --amp none --log_dir artifacts/logs/main

# 微调（从第 250 次 checkpoint 续训 750 次想象更新；这是报告 §5.4 的 TGI 策略）
python tgi/scripts/train_mujoco.py --resume artifacts/logs/main/last.pt --num_envs 64 --iterations 1000 \
  --wm_only_iters 0 --wm_batches 4 --wm_batch 512 --wm_window 8 --horizon 12 --pi_batch 256 \
  --utd 0.5 --action_noise 0.05 --sgs_dirs 1 --sgs_spawns 1 --pushes 0 --phys_hz 250 \
  --res 0.025 --hm_res 0.025 --pi_lr 3e-5 --pi_muon_mult 1 --pi_mult_decay 0 --lr_coef 0 \
  --lr 1e-4 --compile 0 --amp none --log_dir artifacts/logs/tune1

# 评估
python tgi/scripts/eval_world_model.py --ckpt artifacts/logs/tune1/last.pt --out artifacts/results/wm_eval_main.json
python tgi/scripts/eval_mujoco.py --demo --num_envs 32 --seconds 8 --episodes 2 --out artifacts/results/eval_demo_8s.json
python tgi/scripts/eval_mujoco.py --ckpt artifacts/logs/tune1/ckpt_001000.pt --num_envs 32 --seconds 8 --episodes 2 \
  --out artifacts/results/eval_tune1_1000.json
python tgi/scripts/summarize.py demo=artifacts/results/eval_demo_8s.json TGI=artifacts/results/eval_tune1_1000.json \
  no-cut=artifacts/results/eval_nocut_1000.json no-impact=artifacts/results/eval_noimpact_1000.json
python tgi/scripts/plots.py
```
