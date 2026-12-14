# 文档目录

本目录存放 Terrain-Grounded Imagination 的复现文档。仓库入口说明见根目录 [`README.md`](../README.md)。

| 文档 | 内容 |
|---|---|
| [`reproduction.md`](reproduction.md) | 复现过程记录：安装踩坑、MuJoCo 后端、消融与结果汇总（复现工作的总入口） |
| [`REPORT.md`](REPORT.md) | 完整复现报告：官方栈安装、路径 A（sim2sim）、路径 B（MuJoCo 后端训练）、消融与局限 |
| [`VLA_DATA_REPORT.md`](VLA_DATA_REPORT.md) | 从 TGI 复现到 VLA 数据：采集、LeRobot v3 数据集、pi0.5 / QwenGR00T 训练与评估 |

## 目录组织

- **代码**：`tgi/scripts/`（复现脚本 / 工具 / bash 启动命令）、`tgi/src/tgi/mujoco_backend/`（MuJoCo 后端子模块）。
- **产物**：`artifacts/`（logs、results、videos、demo_export、vla_data、vla_logs，已 gitignore）。
- **技能集合**：`agent_skill/`（git-commit、repo-layout 等，独立 git 仓库）。

管理规范见 [`agent_skill/repo-layout/`](../agent_skill/repo-layout/)。
