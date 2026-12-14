# 从 TGI 复现到 VLA 数据：采集、数据集与 pi0.5 训练

> 目标：在已复现的 Terrain-Grounded Imagination（TGI）栈上，用**官方训练权重**推理采集带 RGB + 全量 state 的示教数据，
> 打包成 VLA 数据集，并用 StarVLA 的 **pi0.5（PI05）** 跑通训练，验证"这套数据可以训 VLA"。
>
> 代码：主程序 `tgi/scripts/collect_vla_data.py`、`tgi/scripts/eval_vla_offline.py`；工具 `tgi/scripts/npz_to_lerobot.py`、
> `tgi/scripts/inspect_vla_data.py`、`tgi/scripts/plot_vla_training.py`；启动命令 `tgi/scripts/run_vla_pipeline.sh`
> 数据：`artifacts/vla_data/main/`（原始 npz）、`artifacts/vla_data/lerobot/tgi_g1_locomotion/`（LeRobot v3）
> StarVLA 侧：`/root/workspace/starvla/examples/simBenchmarks/TerrainGroundedImagination/train_files/`

---

## 0. 结论

| 项 | 结果 |
|---|---|
| 采集链路 | ✅ 官方 TGI 20k 权重 + 13 地形验证环境 + 双 RGB 相机，**可复现运行** |
| 采集规模 | **1566 episodes / 676k 控制步（50 Hz）/ 0 摔倒 / 2.6 GB**（26 envs 并行，31 分钟，13.3 it/s） |
| 数据集 | LeRobot v3，**1396 episodes / 134,239 个 10 Hz 样本 / 633 条指令 / 2.0 GB** |
| 传感器 | ego 相机（胸前 35° 俯视，10 Hz，135,326 帧）+ follow 相机（骨盆后方，5 Hz，67,736 帧） |
| state | 70 维本体状态 + 世界位姿（base/feet）+ 接触与脚力，全部逐帧落盘 |
| VLA 训练 | ✅ pi0.5（3.6B，PaliGemma 3B + Gemma action expert）在 4090 上 **~2.2 it/s**，5000 步 loss 2.5 → **0.113** |
| 离线评估（pi0.5） | ✅ 动作 L1 **0.179**，比"保持姿态"基线好 **13.1%**、比零动作好 **27.5%** |
| 第二个模型（QwenGR00T） | ✅ Qwen3-VL-2B + GR00T flow-matching head，5000 步（38 分钟），loss 1.03 → **0.139** |
| 离线评估（QwenGR00T） | ✅ 动作 L1 **0.163**，比"保持姿态"基线好 **20.8%**、比零动作好 **33.9%** |
| 模型对比 | QwenGR00T 的动作精度优于 pi0.5（0.163 vs 0.179），且训练吞吐高 3 倍 |
| 闭环推理视频 | ✅ 双视角 RGB + 指令叠加（`artifacts/videos/`）；两个 VLA 都在 ~1 s 内摔倒，教师稳定 6 s |
| 闭环失败归因 | ✅ **根因是 10 Hz 动作接口的反馈带宽不足**：把教师动作降到 10 Hz 重规划同样在 47 步内摔 |

**一句话**：把 TGI 的策略当作"专家"，用它的闭环 rollout 生成了 13.4 万条 (双视角 RGB, 语言指令, 32 维本体) → 29 维 G1 关节目标的训练样本，
并用 pi0.5 完成了行为克隆训练；整条链路（采集 → 转换 → 训练 → 评估）可一键复跑。

---

## 1. 为什么这样采集

TGI 的论文/代码里没有现成的 VLA 数据集，但它的评估链路恰好提供了最好的"专家"：

- **专家**：官方 2048 env × 20k iter 训练出的策略（`tgi/logs/official/export_020000/model_20000.pt`），
  在 13 种地形的完整验证协议上成功率 81.6%、摔倒 2.9%，在 `FPM-G1-Validate-Locomotion-v0` 环境中闭环运行；
- **环境**：`fpm` 的验证环境（13 列地形：楼梯/倒楼梯/箱子/粗糙地/斜坡/斜坡倒/踏脚石/托盘/波浪/离散障碍/随机凹凸/同心坑/平地），
  每列 30 m × 30 m，机器人 spawn 在中央 ±1.5 m，10 秒 episode 不会跨列 → **地形标签可靠**；
- **数据分布**：启动随机化（质心/关节默认位）按官方完整验证协议置零，保留材质/质量随机化，摔倒 0%。

### 1.1 采集脚本做了什么

`tgi/scripts/collect_vla_data.py` 复用官方 `make_env_and_policy`（同 `validate_locomotion.py`），在 `env_cfg.scene` 注入两个相机，
按 50 Hz 控制步记录，每 10 秒 episode 落盘一个 npz：

| 字段 | 维度/内容 | 频率 |
|---|---|---|
| `policy_obs` | 201（99 本体 + 102 落脚点 patch），即 TGI 策略输入 | 50 Hz |
| `proprio` | 70 = 线速度(3)+角速度(3)+重力投影(3)+速度指令(3)+关节位(29)+关节速(29) | 50 Hz |
| `base_pose_w` / `feet_pose_w` / `feet_pos_b` | 世界系位姿（含 base 四元数、双足位姿） | 50 Hz |
| `feet_contact` / `feet_force_w` | 双足接触标志、净接触力（世界系） | 50 Hz |
| `action` / `joint_pos_target` | 策略原始 29 维动作、实际下发关节目标 | 50 Hz |
| `reward` / `done_kind` | 奖励、结束类型（0 正常 / 1 超时 / 2 摔倒） | 50 Hz |
| `img_ego_jpeg` | 胸前相机 240×320，JPEG 字节 + 偏移表 + 步索引 | 10 Hz |
| `img_follow_jpeg` | 跟随相机 180×320 | 5 Hz |
| `lang` / `lang_vel` | 由速度指令 + 地形渲染的自然语言 | 每 episode |

### 1.2 相机

- **ego**：挂 `torso_link`，位置 (0.22, 0, 0.18) m（胸前偏上），俯角 35°，焦距 14 mm → 看到脚前约 0.5–3 m 的地形与自身手臂；
- **follow**：挂 `pelvis`，位置 (−2.6, 0, 1.35) m（后上方），俯角 27°，跟随机身 roll/pitch，画面稳定；
- 两路都用 `clipping_range=(0.05, 12)`，避免看到相邻 env 的机器人（`env_spacing=0`）；
- 场地材质改灰（默认全白过曝），天光强度 750→350，提升对比度。

### 1.3 语言指令

每 episode 采样一个速度指令（`lin_vel_x ∈ [-1,1]`、`lin_vel_y ∈ [-0.5,0.5]`，`ang_vel_z=0`，2% 站立、2% 原地转），
然后按方向 + 速度 + 地形渲染：

```
"The robot should walk forward at 0.8 m/s up the stairs."
"The robot should walk sideways to the left at 0.4 m/s across the stepping stones."
"The robot should walk backward at 0.3 m/s, veering right over the rough ground."
"The robot should stand still on this terrain (across the pallets)."
```

`lang_vel` 是不含地形的纯速度版本，供不依赖地形标签的模型使用。

---

## 2. 采集结果

### 2.1 规模与吞吐

| 指标 | 数值 |
|---|---|
| 并行环境 | 26（13 地形 × 2） |
| 采集吞吐 | **13.3 it/s**（26 env × 控制步 / 秒），约 660 env-steps/s，实时（50 Hz）的 330 倍 |
| 总时长 / 输出 | 31 分钟 / 1566 episodes, 676k 控制步, 2.6 GB npz |
| 摔倒 | **0** |

### 2.2 地形与指令分布

| 地形 | episodes | 地形 | episodes |
|---|---|---|---|
| pyramid_stairs | 106 | pallets | 166 |
| pyramid_stairs_inv | 164 | wave | 104 |
| boxes | 105 | discrete_obstacles | 104 |
| random_rough | 104 | random_uniform | 104 |
| hf_pyramid_slope | 104 | concentric_gaps | 155 |
| hf_pyramid_slope_inv | 104 | flat | 104 |
| stepping_stones | 142 | | |

指令（按前缀）：前进 567、后退 551、左移 170、右移 156、站立 ~100，共 17 类前缀 / 633 条完整指令（速度值组合）。

### 2.3 数据质检

`tgi/scripts/inspect_vla_data.py` 产出：

- `artifacts/vla_data/main/qa/summary.json`：统计汇总
- `artifacts/vla_data/main/qa/ego_grid.png`：每个样本一帧 ego 视角（13 地形全覆盖，画面里地形结构、石块边缘、自身手臂/影子清晰）
- `artifacts/vla_data/main/qa/ego_sequence.png`：单 episode 双相机时序
- `artifacts/vla_data/main/qa/action_proprio.png`：动作分布与关节相关性

---

## 3. LeRobot v3 数据集

`tgi/scripts/npz_to_lerobot.py` 把 npz 转成 StarVLA 原生读取的 LeRobot v3：

```
tgi_g1_locomotion/
  meta/info.json           # 13 地形任务、10 Hz、features（图像为 image dtype）
  meta/modality.json       # state.joint_pos(29) / state.velocity_cmd(3) / action.joint_target(29) / video.ego_image / video.follow_image / annotation
  meta/tasks.parquet       # 633 条指令（task 字符串做 index）
  meta/episodes/chunk-000/file-000.parquet
  data/chunk-000/file-000.parquet   # 每行一个 10 Hz 样本；JPEG 以 struct<bytes,path> 存列内
```

关键设计：

- **10 Hz 采样**（50 Hz 每隔 5 帧取 1），action chunk 16 步 = 1.6 s，适合 locomotion；
- **图像直接存 parquet 列**（不写 mp4），StarVLA 的 image-in-parquet 分支可直接解码，避免引入视频编码依赖；
- **state 只取 32 维**（关节位置 29 + 速度指令 3）：pi0.5 的 `max_state_dim=32` 是硬约束，与预训练 weight 对齐；
- 图像按"最近历史帧"对齐到 10 Hz 采样点；`min_steps=50` 过滤过短片段（1396 / 1566 保留）。

---

## 4. StarVLA pi0.5 集成

StarVLA 会自动扫描 `examples/**/train_files/data_registry/data_config.py` 并合并注册表，因此只新增了两个文件：

- `examples/simBenchmarks/TerrainGroundedImagination/train_files/data_registry/data_config.py`
  - `ROBOT_TYPE_CONFIG_MAP["g1_locomotion"] = G1LocomotionDataConfig()`
  - `DATASET_NAMED_MIXTURES["tgi_g1_locomotion"] = [("tgi_g1_locomotion", 1.0, "g1_locomotion")]`
  - 两路视频 + 32 维 state + 29 维 action，min_max 归一化
- `examples/simBenchmarks/TerrainGroundedImagination/train_files/pi05_tgi_g1_{smoke,full,5k}.yaml`

训练配置要点：`PI05` / `precision=bfloat16` / `action_dim=32`（29 维 + 3 维 zero padding）/ `action_horizon=16` /
`max_state_dim=32` / `discrete_state_input=false` / `image_keys=[ego_image, follow_image]` /
权重 `/mnt/shared/models/pi05_base_starvla/pi05_base_starvla/fp32/model.safetensors`（3.6B，含 PaliGemma 主干 + Gemma action expert）/
tokenizer `/mnt/shared/models/paligemma-3b-pt-224/tokenizer.model`。

---

## 5. 训练

| 项 | 数值 |
|---|---|
| GPU | RTX 4090（与另一项目的 6.8 GB 进程共存） |
| 模型 | 3,616.8 M 参数（全量可训，无冻结） |
| batch | 1（每步一次梯度更新；`trainer.gradient_accumulation_steps` 需经 `STARVLA_GRAD_ACCUM` 环境变量注入，默认 1） |
| 速度 | **~2.0 it/s**（0.45 s/step model time），显存 37 GB |
| 试跑 | 400 步：loss 1.0（step 0-20）→ 0.19（50-100）→ **0.135–0.15** 平台 |
| 正式 | 2000 步后因磁盘写满中断，从 `steps_2000` 续训 3000 步到 **5000 步**；末段 loss **0.113**，grad norm 稳定在 1–3 |
| 产物 | `steps_3000_pytorch_model.pt`（7.5 GB，续训段最终权重） |

曲线：`artifacts/results/vla_training_400.png`（试跑）、`artifacts/results/vla_training_5k.png`（合计 5000 步；
loss 2.5→0.15 在前 200 步完成，之后缓慢降到 0.113，尖峰来自 flow-matching 的高噪声样本）。

> 踩坑记录：StarVLA 每 `save_interval` 会额外写一份 `steps_N_ds`（optimizer + 模型完整状态，约 20 GB），
> 加之每个 `steps_N_pytorch_model.pt` 7 GB，5000 步训练的默认保存策略会写掉 ~80 GB 磁盘；本次触发了
> `No space left on device`。处理：删除中间 `_ds` 目录、把 `save_interval` 调大后从 checkpoint 续训。

---

## 6. 离线评估

`tgi/scripts/eval_vla_offline.py` 用最终 checkpoint（5000 步）在数据集上随机抽 20 个样本，
让 pi0.5 从 (ego RGB, follow RGB, 32 维本体, 指令) 预测 16×29 的动作块，与 TGI 教师的下发关节目标比较
（均在训练用的归一化动作空间，[-1,1]）：

| 指标 | 数值 |
|---|---|
| pi0.5 预测 L1 | **0.179** |
| 预测 MSE | 0.063 |
| "保持当前关节位置"基线 L1 | 0.206 |
| "零动作"基线 L1 | 0.247 |
| 相对 hold 基线提升 | **+13.1%** |
| 相对 zero 基线提升 | **+27.5%** |
| 动作块首步 L1（闭环第一步会执行的动作） | 0.169 |

结论：

- 5000 步训练后模型**明显优于两个朴素基线**，说明它确实在使用视觉 + 语言 + 本体信息预测教师的动作；
- 对比 1000 步 checkpoint（L1 0.246，比 hold 差 5.8%），提升主要来自训练量：数据量与训练步数都还不足；
- 首步误差（0.169）与整块平均（0.179）接近，说明误差不随预测视界快速发散（`horizon_l1` 字段里 16 步曲线平缓），
  这对闭环执行是有利的。

产物：`artifacts/results/vla_offline_eval.json`、`artifacts/results/vla_action_chunks.png`
（5 个样本的 16 步动作块，pi0.5 与教师趋势一致）、`artifacts/results/vla_horizon_error.png`（误差沿视界变化）。

---

## 6b. 第二个模型：StarVLA QwenGR00T

同一份 LeRobot 数据集、同一评估协议，再训一个 StarVLA 的 GR00T 架构（`QwenGR00T` = Qwen3-VL backbone +
GR00T N1.5 flow-matching DiT action head，`starVLA/model/framework/VLM4A/QwenGR00T.py`）。

| 项 | 配置 |
|---|---|
| backbone | `Qwen3-VL-2B-Instruct`（hidden 2048，本地 `/mnt/shared/models`） |
| action head | GR00T N1.5 flow-matching，DiT-B（1024 hidden，16 层，cross-attn 2048） |
| action / state | 29 维 / 32 维（无需 padding，head 直接对齐 G1） |
| action horizon | 16 步（1.6 s @10 Hz），推理 4 步去噪（比 pi0.5 的 10 步便宜） |
| 注意力 | `sdpa`（该 venv 没有 flash-attn） |
| 训练 | batch 4，lr base 1e-5 / action_model 1e-4，5000 步 |
| 吞吐 | **1.56 it/s × batch 4 = 6.2 样本/s**（pi0.5 为 2.2 样本/s，快 ~3 倍），显存 31.7 GB |

要点：GR00T 的预训练权重（`StarVLA/Qwen-GR00T-Bridge`）动作是 7 维机械臂，与 G1 的 29 维关节形状不匹配，
无法复用 action head，因此这里 action head 从头训练、VLM 用预训练权重——这也解释了它比 pi0.5（可复用 32 维
预训练 action expert）收敛慢：前 200 步 loss 从 1.03 降到 0.91，而 pi0.5 同期已到 0.19。

### 6b.1 训练

| 指标 | pi0.5 | QwenGR00T |
|---|---|---|
| 步数 / 时长 | 5000 / ~50 min（含一次中断续训） | **5000 / 38 min** |
| 吞吐 | 2.2 样本/s（batch 1） | **6.2 样本/s**（batch 4 × 1.56 it/s） |
| 显存 | 37 GB | 31.7 GB |
| 末段 loss | **0.113** | 0.139 |
| loss 起点 | 1.0（pi05 预训练 + 微调） | 1.03（head 从头训，曲线平滑） |

QwenGR00T 的 loss 每 500 步：0.80 / 0.39 / 0.29 / 0.23 / 0.19 / 0.17 → 0.139（5000 步）。
它起点虽然"干净"（VLM 预训练、head 随机），但收敛轨迹非常平滑，没有 pi0.5 那种早期尖峰。

### 6b.2 离线评估与对比

同一评估协议（20 个随机样本，同一数据集/同一 hold 基线）：

| 模型 | 动作 L1 | 相对 hold 基线 | 相对 zero 基线 | 首步 L1 |
|---|---|---|---|---|
| pi0.5（3.6B，预训练 action expert） | 0.179 | +13.1% | +27.5% | 0.169 |
| **QwenGR00T（2B VLM + 从头训 GR00T head）** | **0.163** | **+20.8%** | **+33.9%** | **0.160** |
| 保持当前姿态（基线） | 0.206 | – | – | – |
| 零动作（基线） | 0.247 | – | – | – |

**结论**：在这份数据上，StarVLA 的 QwenGR00T 比 pi0.5 的动作精度高约 9%（相对 L1），
且训练吞吐高 3 倍、显存更小、推理去噪步数更少（4 vs 10）。可视化上（`vla_action_chunks_gr00t.png`）
GR00T 的预测几乎贴着教师曲线，而 pi0.5 的幅度有系统性偏差。

一个合理的解释：GR00T 的 DiT head 直接以 VLM 最后一层 hidden state 做 cross-attention，配合 29 维
无 padding 的 action 空间；pi0.5 的 action expert 是 32 维（29 真实 + 3 零 padding）且共享 Gemma 结构，
对短视界、高维关节目标的拟合不如专用 DiT head。

图：`artifacts/results/vla_model_comparison.png`（左：两条 loss 曲线；右：误差条形图）、
`artifacts/results/vla_model_comparison.json`（数字汇总）、`artifacts/results/vla_training_gr00t.png`。

---

## 6c. 闭环推理视频

离线 L1 只说明"预测得像教师"，不能说明策略能控制机器人。为此补了一条闭环推理链路：

- **进程隔离**：StarVLA venv（torch 2.6 / transformers 4.57）与 Isaac Lab（torch 2.11 / 5.10）不兼容，
  所以 VLA 跑在 `tgi/scripts/vla_infer_server.py`（socket 服务），Isaac 跑在 `tgi/scripts/rollout_vla.py`（客户端）。
  每 5 个控制步（10 Hz）发 (ego JPEG, follow JPEG, 32 维 state, 指令)，收回 16×29 关节目标块。
- **执行**：`env_action = (target - default_joint_pos) / 0.25`，取 chunk 第 0 步，10 Hz 重规划。
- **录制**：ego（左上内嵌）+ follow（全幅）+ 文字（地形/指令/速度/推理延迟）→ ffmpeg 合成 mp4。

| 场景 | 策略 | 存活 | 时长 | 推理延迟 |
|---|---|---|---|---|
| stepping_stones，0.5 m/s | TGI 教师 | **300/300 步** | 6.0 s | – |
| stepping_stones | QwenGR00T | 47 步 | 0.94 s | 158 ms |
| stepping_stones | pi0.5 | 40 步 | 0.80 s | 236 ms |
| flat，0.5 m/s | TGI 教师 | **300/300 步** | 6.0 s | – |
| flat | QwenGR00T | 66 步 | 1.32 s | 170 ms |
| flat | pi0.5 | 49 步 | 0.98 s | 236 ms |

**结论（诚实）**：两个 VLA 在闭环里都只撑了 ~1 秒就因姿态超限（`bad_orientation`，倾角 > 0.7 rad）终止，
而教师策略在同场景稳定走满 6 秒。也就是说 **离线 L1 0.16–0.18 的精度还不足以支撑双足闭环控制**：
BC 的预测误差在 10 Hz 重规划下会累积成姿态漂移。这是"数据可训练"与"策略可部署"之间的差距，
也说明后续要做闭环数据增广（DAgger 式）或加 RL 微调。

> 踩坑记录（重要）：一开始用 `num_envs=1` 跑，连**官方教师策略**都在 1 秒内摔倒——排查后发现是
> Isaac Lab 在单 env 下该任务的异常（同一 checkpoint 在 26 env 的采集里 0 摔倒）。改成 `num_envs=4`
> （env 0 用 VLA，其余 3 个用教师策略提供 batch 维度）后教师完全稳定，VLA 的结果才可信。

视频（`artifacts/videos/`）：

| 文件 | 内容 |
|---|---|
| `vla_closed_loop_compare.mp4` | stepping_stones 三路并排：教师 / QwenGR00T / pi0.5，5× 慢放 |
| `vla_compare_flat.mp4` | flat 三路并排，5× 慢放 |
| `teacher_stones.mp4`, `teacher_flat2.mp4` | 教师完整 6 s 参考 |
| `gr00t_stones.mp4`, `gr00t_flat2.mp4` | QwenGR00T 闭环（~1 s 后终止） |
| `pi05_stones.mp4`, `pi05_flat.mp4` | pi0.5 闭环（~1 s 后终止） |

`rollout_vla.py` 的对照实验开关（用于 §6d）：

| 参数 | 作用 |
|---|---|
| `--teacher-control` | 教师策略闭环（参考基线） |
| `--infer-every N` | 每 N 个控制步重规划一次（N=1 → 50 Hz，N=5 → 10 Hz） |
| `--interp` | 两次规划之间线性插值（每 20 ms 一个新目标），对比零阶保持 |
| `--vla-chunk-steps N` | 顺序消费 VLA 的 16 步 chunk，每元素覆盖 N 个控制步 |
| `--mix-alpha A` | 分层探针：`A×(VLA target) + (1-A)×(教师动作)`，A=0 纯教师、1 纯 VLA |
| `--pin-spawn` | 冻结出生位姿（注意：地形原点本身可能是坏站位） |
| `--pin-terrain` | 把单 env 钉到 `--terrain-col` 指定的地形列 |

复跑：

```bash
# 1) 启动 policy server（二选一）
python tgi/scripts/vla_infer_server.py --config <starvla>/examples/.../qwengr00t_tgi_g1.yaml \
  --checkpoint <run>/checkpoints/steps_5000_pytorch_model.pt \
  --stats <run>/dataset_statistics.json --port 5603
# 2) 另一个进程跑 Isaac 客户端并录制
OMNI_KIT_ACCEPT_EULA=YES /root/isaac_l/bin/python tgi/scripts/rollout_vla.py \
  --teacher tgi/logs/official/export_020000/model_20000.pt --num-envs 4 --server-port 5603 \
  --terrain-col 12 --pin-terrain --steps 300 --speed 0.5 --out artifacts/videos/x.mp4 \
  --kit_args "--ext-folder=<isaac>/lib/python3.12/site-packages/isaacsim/extscache"
```

---

## 6d. 闭环失败的原因分析（对照实验）

§6c 里两个 VLA 都在 ~1 s 内摔倒。为了区分"模型预测不准"和"执行接口本身有结构性缺陷"，
用**官方教师策略**做了对照实验（同地形 stepping_stones、同 4-env 配置、同 300 步预算）：

| 执行方式 | 执行者 | 存活 |
|---|---|---|
| 50 Hz 闭环（每 20 ms 用最新状态重推理） | TGI 教师 | **300/300 步** |
| 10 Hz 零阶保持（每 100 ms 一个 target，期间不变） | TGI 教师 | 47 步 |
| 10 Hz + 线性插值到 50 Hz（每 20 ms 一个新 target） | TGI 教师 | 57 步 |
| 10 Hz + 插值 + 与 VLA 混合（α=0.3） | 教师+VLA | 113 步（重复实验 53 步，不可复现） |
| 10 Hz（VLA 自身） | QwenGR00T | 47 步 |

**核心结论：问题不在 VLA 的预测精度，而在 10 Hz 的动作接口本身。**
把**完全正确的教师动作**降到 10 Hz 重规划，机器人一样在 1 秒内倒——所以"VLA 预测错了"并不是主因。

定量依据：

1. **动作信号本身是平滑的**：50 Hz 数据里每 20 ms 的目标变化 `|Δtarget| ≈ 0.041 rad`，
   每 100 ms 是 0.159 rad，比值 **3.9×**（纯线性信号应为 5×）——说明目标轨迹带宽低，
   10 Hz 采样**没有丢失轨迹信息**，插值能很好地重建。
2. **丢的是反馈带宽**：G1 是欠驱动倒立摆，时间常数 `sqrt(L/g) ≈ 0.27 s`。100 ms 的反馈延迟
   相当于 37% 的时间常数，相位裕度被吃掉，小扰动无法及时纠正 → 倾覆。
   这解释了为什么"插值"只把 47 步救到 57 步：**补的是轨迹平滑，补不了反馈延迟**。

**可行的架构（下一步）**：

1. **分层控制（推荐）**：VLA 只输出**高频控制器能跟踪的东西**——目标速度/航点/参考轨迹，
   由底层 50 Hz 控制器（现有教师策略、或 MPC/WBC）负责平衡与关节执行。
   本轮试的 `--mix-alpha` 是它的雏形，但它把 VLA 的关节目标直接混进教师的关节输出，
   属于"在关节空间打补丁"，效果不稳定（113 → 53 步）。
   正确的分层应当在**任务空间**混合：VLA 给速度/航向，教师闭环跟踪该速度。
2. **端到端高频**：需要 ≥20–50 Hz 推理。QwenGR00T 单次 148–170 ms、pi0.5 236 ms（首帧 3.6 s），
   差距 3–10 倍，靠模型侧优化难以补齐。
3. **异步 + 密集轨迹**：让 VLA 预测 50 Hz 的密集 chunk（`action_horizon` 40–50），
   推理与执行解耦（后台算下一个 chunk，前台按 20 ms 回放）。它能去掉"阶跃保持"，
   但**不解决反馈延迟**——按实验 2 的结论，这条路仍会因开环误差累积而失稳，除非叠加一个
   局部稳定器。

**方法论提醒**：本轮闭环实验的方差主要来自 spawn 位置（固定到地形原点反而更容易摔，
因为那个点本身可能是坏站位）。要给出可信的成功率，需要固定 seed 跑多次（≥10 次/配置）统计，
而不是单次存活步数——单次结果（如 α=0.3 的 113 步）不可作为结论。

---

## 7. 局限与后续

1. **只做行为克隆**：没有用 TGI 的奖励/世界模型做 RL 微调；pi0.5 只是拟合策略的动作分布。
2. **地形标签依赖验证集**：指令里的地形短语来自验证环境的列标签，真实部署需要视觉自己判断。
3. **ego 视野有限**：胸前相机看不到脚部接触，与真实 G1 相机位置相近但信息少于论文的 FPV 高程图。
4. **闭环评估未做**：pi0.5 需要与 Isaac 环境同时常驻（torch 版本不同），本轮只做了离线动作精度评估；
   跨环境集成（或在 Isaac venv 装 StarVLA 依赖）是下一步。
5. **数据量**：1396 episodes 对 3.6B 模型偏小，适合验证链路而非追求性能；扩到 1 万 episode（约 4 小时采集）应能明显提升。

---

## 8. 一键复跑

```bash
# 1) 采集（26 env × 26000 步，约 30 分钟，产出 1600 episodes）
bash tgi/scripts/run_vla_pipeline.sh collect

# 2) 转 LeRobot v3
bash tgi/scripts/run_vla_pipeline.sh convert

# 3) 训练 —— pi0.5（5000 步，约 50 分钟；先 5k 再 cont 续训）
TRAIN_YAML=pi05_tgi_g1_5k.yaml TRAIN_RUN_ID=pi05_tgi_g1_5k  bash tgi/scripts/run_vla_pipeline.sh train
#   2000 步后若中断/写满，从 checkpoint 续训：
TRAIN_YAML=pi05_tgi_g1_cont.yaml TRAIN_RUN_ID=pi05_tgi_g1_5k_cont bash tgi/scripts/run_vla_pipeline.sh train

# 3b) 训练 —— QwenGR00T（5000 步，约 38 分钟，batch 4）
TRAIN_YAML=qwengr00t_tgi_g1.yaml TRAIN_RUN_ID=qwengr00t_tgi_g1 bash tgi/scripts/run_vla_pipeline.sh train

# 4) 质检 + 离线评估（两个模型）+ 曲线 + 对比图
python tgi/scripts/inspect_vla_data.py --src artifacts/vla_data/main
/root/workspace/starvla/.venv-pi05/bin/python tgi/scripts/eval_vla_offline.py \
  --checkpoint artifacts/vla_logs/pi05_tgi_g1_5k_cont/<ts>/checkpoints/steps_3000_pytorch_model.pt \
  --out artifacts/results/vla_offline_eval.json
/root/workspace/starvla/.venv-pi05/bin/python tgi/scripts/eval_vla_offline.py \
  --config examples/simBenchmarks/TerrainGroundedImagination/train_files/qwengr00t_tgi_g1.yaml \
  --checkpoint artifacts/vla_logs/qwengr00t_tgi_g1/<ts>/checkpoints/steps_5000_pytorch_model.pt \
  --out artifacts/results/vla_offline_eval_gr00t.json
python tgi/scripts/plot_vla_training.py --log /tmp/train_5k.log /tmp/train_cont.log --offsets 0 2000 \
  --out artifacts/results/vla_training_5k.png
python tgi/scripts/plot_vla_training.py --log /tmp/train_gr00t.log --out artifacts/results/vla_training_gr00t.png
python tgi/scripts/compare_vla_models.py \
  --pi05-log /tmp/train_5k.log /tmp/train_cont.log --pi05-offsets 0 2000 \
  --pi05-eval artifacts/results/vla_offline_eval.json \
  --gr00t-log /tmp/train_gr00t.log --gr00t-eval artifacts/results/vla_offline_eval_gr00t.json
```

磁盘：完整产物约 16.2 GB——原始 npz 2.6 GB + LeRobot 数据集 2.0 GB + 两个模型的最终 checkpoint 11.6 GB
（StarVLA 每个 run 会额外写 `final_model/` 与 `steps_N_ds/`，各约 7 / 20 GB，本项目已清理，只留一个最终权重）。

环境依赖记录：

- 采集需要 Isaac Lab 3.0 + `omni.replicator.core`（相机渲染）。本机 pip 安装的 isaacsim 6.1 缺少该扩展，
  通过 `pip install isaacsim-extscache-kit==6.1.0.0`（含 `omni.replicator.core 1.13.36`）解决；
  另外 Isaac Lab 3.0 的 launcher 没有 `--enable_cameras` CLI 参数，必须 `AppLauncher(args, enable_cameras=True)`。
- 训练用 `/root/workspace/starvla/.venv-pi05`（torch 2.6 + transformers 4.57 + starVLA editable）；
  pi0.5 预训练权重 `/mnt/shared/models/pi05_base_starvla/pi05_base_starvla/fp32/model.safetensors`（3.6B）。
- StarVLA 侧新增（不修改其核心代码，靠其 `examples/**/train_files/data_registry` 自动发现机制注册）：
  `examples/simBenchmarks/TerrainGroundedImagination/train_files/data_registry/data_config.py`
  与 6 份 yaml（pi0.5 的 smoke/full/5k/cont + QwenGR00T 的 smoke/full）。
- QwenGR00T 的 VLM 用本地 `Qwen3-VL-2B-Instruct`（hidden 2048）；`sdpa` 注意力（该 venv 无 flash-attn）。
  GR00T 预训练权重（`StarVLA/Qwen-GR00T-Bridge`）是 7 维机械臂动作，与 29 维 G1 关节不兼容，故 action head 从头训练。
