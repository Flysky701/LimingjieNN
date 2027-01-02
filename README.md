<div align="center">

# LimingjieNN · 黎明界战斗神经网络与全局规划系统

面向《公主连结 Re:Dive》（国服）黎明界高分场景的离线双塔战斗估值训练、  
Path B 官方结算分规划参考实现与 ONNX 模型发布仓库。

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square)](pyproject.toml)
[![ONNX Protocol](https://img.shields.io/badge/Export-ONNX_v3_%28opset_17%29-EE4C2C?style=flat-square)](models/r4_cn_set_v3_a128_b128_s45/README.md)
[![Bundle Budget](https://img.shields.io/badge/Dual--Tower-%3C10_MB-6952d5?style=flat-square)](#已发布模型)
[![Companion Repo](https://img.shields.io/badge/Desktop-LimingjieDesktop-2ea44f?style=flat-square)](https://github.com/Flysky701/LimingjieDesktop)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC_BY--NC--SA_4.0-D97706?style=flat-square)](LICENSE)

[已发布模型](#已发布模型) · [核心架构](#核心架构) · [仓库结构](#仓库结构) · [快速开始](#快速开始) · [与桌面端集成](#与桌面端集成) · [协议与引用](#协议与引用) · [云端训练任务书](TASK.md) · [桌面端 LimingjieDesktop](https://github.com/Flysky701/LimingjieDesktop)

</div>

> [!NOTE]
> 本仓库作为 [LimingjieDesktop](https://github.com/Flysky701/LimingjieDesktop) 策略决策层的离线模型训练、数学规划参考实现与发布源。桌面端运行时边界、已知限制与实机验证清单维护在 [LimingjieDesktop/docs/KNOWN_LIMITATIONS.md](https://github.com/Flysky701/LimingjieDesktop/blob/main/docs/KNOWN_LIMITATIONS.md)。

## 已发布模型

| 发布包 | 协议版本 | 状态 | 核心特性与实测表现 | 体量与 CPU 延迟 | 详情 |
| --- | --- | --- | --- | --- | --- |
| **`r4_cn_set_v3_a128_b128_s45`**（Round 4 · CN SET） | `limingjie_twotower_onnx_v3` | **最新 CN `202612111840` 纯 SET 发布** | 国服 `202612111840` 纯 SET（310 角色全解锁，schema v2 **49 / 14 / 24** 维）；R3 按 ID 热启 + 5 阶段 48.9 万行 / 196 万子局纯 SET 重训；256 场景纯 SET 确认胜率 **91.44%**（Suite 1 **99.22%** / 0 Regret，估值 MAE **0.0345** vs R3 `0.1336`），纯 SET S4 封存 AUROC **0.9865** / ECE **0.0152**（temp） | 双塔 **9,958,185 字节**（9.50 MiB）<br>512 候选估算 **p95 66.16 ms** | [发布说明](models/r4_cn_set_v3_a128_b128_s45/README.md) |
| `r3_v3_a128_b128_dist4_s45`（Round 3 · AUTO） | `limingjie_twotower_onnx_v3` | 历史兼容（原桌面默认） | 国服 `202611131613` AUTO 蒸馏学生；schema v2 角色 / 敌人 / 遗物特征 **49 / 14 / 24** 维；8-Query 遗物池化、跨环境注意力重排、分桶校准，新增速度契合分、普通关卡四簇胜率、余时离散度与胜率认知不确定性；256 场景 AUTO 确认胜率 **79.20%**（高难 Suite 2 **66.96%**），S4 封存 AUROC **0.98954** / 胜率 Brier **0.03668** | 双塔 **9,957,161 字节**（9.50 MiB）<br>512 候选估算 **p95 53.96 ms** | [发布说明](models/r3_v3_a128_b128_dist4_s45/README.md) |
| `r2b_cross_vpi_seed43`（Round 2b） | `limingjie_twotower_onnx_v2` | 历史兼容 | Cross-Rerank + 4-Query 遗物池化 + `state_value`（VPI）头与组内成对排序损失；256 场景确认胜率 **79.45%**（相对 v1 **+7.04 pp**）、Regret **0.0454**（-60.8%）、高难残局估值 MAE **0.0485** | 双塔 **9.078 MiB**<br>512 候选 **p95 53.16 ms** | [发布说明](models/r2b_cross_vpi_seed43/README.md) |
| `s4_m2b_r1_seed43`（Round 1） | `limingjie_twotower_onnx_v1` | 基线兼容 | 国服锁库 `202611131613`（5 层 D5）单模型基线；S5 32k 全局 AUROC **0.9914**、胜率 ECE **0.0085** | 双塔 **7.915 MiB**<br>512 候选 **p95 53.54 ms** | [发布说明](models/s4_m2b_r1_seed43/README.md) |

> `LimingjieDesktop` 的 `BattleOnnxBundle` 已同时兼容 `v1` / `v2` / `v3` 三代 ONNX 协议，最新国服 `202612111840` 纯 SET 发布包为 **`r4_cn_set_v3_a128_b128_s45`**（见其[桌面端 4 处接入清单](models/r4_cn_set_v3_a128_b128_s45/README.md#数值验收与桌面端接入清单)，打包逐文件校验 SHA-256；未启用或校验失败时自动回退规则评分）。

## 核心架构

系统由 **Level 1 晚交互双塔战斗估值网络（`V_battle`）** 与 **Path B 官方结算分精确规划器** 两层构成：

```mermaid
flowchart LR
  subgraph Offline["离线数据与训练流水线"]
    DB["国服锁库 master_cn.db"] --> Catalog["特征目录构建（catalog · schema v2）"]
    Catalog --> Sampler["离线模拟采样与主动挖掘（data / active_mining）"]
    Sampler --> Train["双塔训练、对比排序与蒸馏（train）"]
    Train --> Export["ONNX 导出、分桶校准与黄金对齐（export）"]
  end

  subgraph Runtime["双塔推理与 Path B 决策栈"]
    TowerA["Tower A · ContextRosterEncoder（每局编组运行 1 次）"] -->|"roster_ctx · env_tokens · 契合分 · state_value"| TowerB["Tower B · SlotAwareTeamHead（批量候选重排）"]
    TowerB -->|"胜负概率 · 伤害 · 余时 · 不确定性"| PathB["Path B 全局规划器（route_dp / shop_dp / marginal_eval）"]
    PathB <-->|"匿名回放 replays.jsonl 对照"| Env["离线地图回放沙盒（env/run_env.py）"]
  end

  Export -->|"SHA-256 校验发布包（models/）"| TowerA
  Export -.->|"打包内置 · ORT Java 加载"| Desktop["LimingjieDesktop 桌面端"]
```

### 1. Level 1 · 双塔晚交互战斗网络（`V_battle`）

- **Tower A（`ContextRosterEncoder`）**：每次进入编组仅运行 1 次，联合编码敌方波次、持有遗物集合（内置永不掩码 `[NULL_RELIC]` Sink Token，v2 升级 4-Query、v3 升级 8-Query 结构化遗物池化）、5 系印记、强化节点、金币及完整持有池，输出角色上下文表征、单兵胜率/速度契合分、`env_tokens`/`env_mask` 及局面估值（`state_value` / `state_value_rem_time`）。
- **Tower B（`SlotAwareTeamHead`）**：5 槽轻量交互头，严格按 `(search_area_width, unit_id)` 升序排位，注入带符号成对站位差与全队协同特征，并结合 `team_reads_env` 跨环境注意力重排候选队伍，输出 `(p_win, p_timeout, p_wipe)` 校准概率、伤害均值与标准差、胜场余时分布、普通关卡四簇独立胜率与认知不确定性标准差。
- **可归因演进与扩展性**：覆盖 `m0 → m1 → m2a → m2b`、`version_b_cross_vpi` 与 Round 3 教师蒸馏流水线；词表边界（`max_areas=16`, `max_difficulties=10`）动态读取 `master_cn.db`，可直接平滑扩展至十层多队玩法。完整张量契约与分桶校准公式见 [v3 发布说明](models/r3_v3_a128_b128_dist4_s45/README.md#输入输出张量契约limingjie_twotower_onnx_v3)。

### 2. Path B · 全局官方结算分精确规划器

- **`route_dp.py`**：以分数最大公约数构建离散概率 DAG 反向 DP，覆盖 `t=0` 开局筛图、`T=0` 稳健清票与 `T>0` 冲榜早停门禁。
- **`shop_dp.py` & `marginal_eval.py`**：支持折扣叠加（`#21` + `40003`）、递增刷新费与持币遗物耦合的期望 DP，以及选角、遗物、事件的官方结算分同尺度边际估值。
- **`env/run_env.py`**：基于真实匿名回放（`replays.jsonl`）的离线地图重演与多策略 A/B 对照沙盒。

## 仓库结构

```text
LimingjieNN/
├── configs/                         # 采样、模拟与多档模型训练配置
├── docs/                            # AGENT_SUPERVISION_RULES.md 等规则文档
├── models/
│   ├── r4_cn_set_v3_a128_b128_s45/  # Round 4 CN 202612111840 纯 SET ONNX v3 最新发布包
│   ├── r3_v3_a128_b128_dist4_s45/   # Round 3 ONNX v3 发布包（AUTO 202611131613）
│   ├── r2b_cross_vpi_seed43/        # Round 2b ONNX v2 发布包
│   └── s4_m2b_r1_seed43/            # Round 1 ONNX v1 基线发布包
├── notebooks/                       # Colab 端到端训练流水线 Notebook
├── scripts/                         # 离线模拟器初始化、本地基准与 Round 3 训练/导出脚本
├── src/labyrinth_nn/                # catalog / data / models / train / export / planning / env / active_mining
├── tests/                           # 纯标准库单测 + PyTorch / ONNX Runtime 数值对齐测试
├── CITATION.cff                     # GitHub 标准引用元数据（Cite this repository）
├── LICENSE                          # CC BY-NC-SA 4.0 协议全文
├── pyproject.toml                   # Python 3.11+ 包元信息与 train / dev 依赖分组
└── TASK.md                          # 云端训练目录约定、封存门禁与预算储备
```

## 快速开始

### 环境准备与本地验证

需要 **Python 3.11+**；完整训练、导出与对齐测试需安装 `train` 与 `dev` 可选依赖：

```powershell
# 创建并激活虚拟环境后安装可编辑包与依赖
python -m venv .venv
.\.venv\Scripts\pip.exe install -e ".[train,dev]"

# 运行测试套件（标准库单测 + Torch / ONNX Runtime 对齐）
$env:PYTHONPATH = (Resolve-Path -LiteralPath ".\src").Path
.\.venv\Scripts\python.exe -m pytest tests
```

### 特征目录构建与采样干跑

需自行准备离线锁定的国服主库 `master_cn.db`：

```powershell
$env:PYTHONPATH = (Resolve-Path -LiteralPath ".\src").Path

# 构建 schema v2 特征目录
.\.venv\Scripts\python.exe -m labyrinth_nn.catalog.build_catalog `
  --db ".\master_cn.db" `
  --db-version 202611131613 `
  --schema-version 2 `
  --out "artifacts/feature_pack_v2.json"

# 采样器干跑检查
.\.venv\Scripts\python.exe -m labyrinth_nn.data.sampler `
  --catalog "artifacts/feature_pack_v2.json" `
  --dry-run 2000
```

### 主库更新后比较特征目录

用上面的命令从新主库生成独立的 `artifacts/feature_pack_v2.json`，把 `--db-version` 改成新库的实际版本。保留原发布包，在仓库根目录运行以下只读检查。此步骤只需 Python 3.11+ 标准库。

```powershell
$env:PYTHONPATH = (Resolve-Path -LiteralPath ".\src").Path
python -m labyrinth_nn.catalog.compare_catalogs `
  --baseline "models/r3_v3_a128_b128_dist4_s45/feature_pack.json" `
  --candidate "artifacts/feature_pack_v2.json"
```

退出码 `0` 表示两个目录的内容哈希相同，`1` 表示有差异，两者都向标准输出写入 JSON。输入文件不可读、内容不完整或 `catalog_sha256` 校验失败时返回 `2`，错误写入标准错误。

先看 `tables` 中角色、敌人、关卡和遗物的 `added_ids`、`removed_ids` 和 `reindexed`。词表按 ID 升序从 1 编号，在中间插入 ID 会让旧 ID 指向不同的嵌入行。即使只在末尾新增，旧权重也没有为新 ID 训练对应的行。

`changed_ids` 和 `changed_fields` 分别列出已有记录中发生变化的 ID 和各字段变化的记录数。`feature_layout_changes` 包含特征列顺序的变化，`other_changed_sections` 包含计分规则等其余数据的变化。报告用于定位差异，不能据此直接替换旧模型的特征目录。更新发布包前仍需按训练、导出和对齐流程验证。

### 训练、导出与离线回放

- **Round 3 训练与导出**：入口脚本见 [scripts/train_round3_colab.py](scripts/train_round3_colab.py)，云端目录与各轮验收门禁见 [TASK.md](TASK.md)，Colab 端到端流水线见 [notebooks/colab_labyrinth_pipeline.ipynb](notebooks/colab_labyrinth_pipeline.ipynb)。
- **离线回放策略对照**：桌面端导出的匿名 `replays.jsonl` 可直接接入 `labyrinth_nn.env.run_env` 的 `PathBReplayPolicy` 与 `compare_policies` 进行对照评估（示例命令见 [TASK.md](TASK.md#3-复现回放与停机红线)）。

> [!IMPORTANT]
> **仓库卫生约束**：仅验收通过的轻量化发布包允许提交至 `models/<release_id>/`（含 `SHA256SUMS.txt` 与 `golden_io.json`）。`master_cn.db`、原始采样分片（`*.jsonl` / `*.parquet`）、训练权重（`*.pt` / `*.pth`）及未验收的临时 `*.onnx` 严禁入库 Git。

## 与桌面端集成

1. **打包内置与 SHA-256 校验**：[LimingjieDesktop](https://github.com/Flysky701/LimingjieDesktop) 执行 `:app:packagePortableZip` 时默认读取同级仓库 `LimingjieNN/models/r3_v3_a128_b128_dist4_s45`（亦支持通过 `-PlimingjieNnBundleDir` 或 `LIMINGJIE_NN_BUNDLE` 覆盖），打包前逐文件核对 SHA-256 并在运行时由设备独立 Worker JVM 复用单个 `OrtEnvironment` 加载。
2. **多代协议与安全回退**：桌面端 `BattleOnnxBundle` 已接入 `v1` / `v2` / `v3` 张量契约、图外分桶校准、Tower A 缓存与失败分档回退，并在 `BattleOnnxGoldenTest` 中执行黄金对齐验收。
3. **Path B 跨语言对齐**：桌面端 Kotlin 生产实现（`desktop/core/.../kernel/planning/`）与本仓 Python 参考实现通过 [CrossLanguagePathBParityTest.kt](https://github.com/Flysky701/LimingjieDesktop/blob/main/desktop/core/src/test/kotlin/com/landosol/toolbox/labyrinth/kernel/planning/CrossLanguagePathBParityTest.kt) 保持离线数值一致。
4. **后续迭代方向**：桌面端导出真实匿名 `replays.jsonl` 后可回填 `env/run_env.py` 完成端到端回放对照；新国服数据库变动、分布偏移或十层多队扩展时，可启用 [TASK.md](TASK.md) 中预留的算力储备重新采样训练并更新桌面模型哈希锁。

## 文档导航

| 文档 | 说明 |
| --- | --- |
| [r4_cn_set_v3_a128_b128_s45 发布说明](models/r4_cn_set_v3_a128_b128_s45/README.md) | 最新国服 `202612111840` 纯 SET ONNX v3 发布包、封存/A/B 基准与桌面接入清单 |
| [r3_v3_a128_b128_dist4_s45 发布说明](models/r3_v3_a128_b128_dist4_s45/README.md) | Round 3（AUTO `202611131613`）ONNX v3 模型的张量契约、分桶校准、A/B 基准与校验清单 |
| [r2b_cross_vpi_seed43 发布说明](models/r2b_cross_vpi_seed43/README.md) | ONNX v2（Cross-Rerank + VPI）发布包指标与契约说明 |
| [s4_m2b_r1_seed43 发布说明](models/s4_m2b_r1_seed43/README.md) | ONNX v1 单模型基线发布包说明 |
| [云端训练与自动监督任务书](TASK.md) | 云端目录约定、各轮基线记录、封存发布门禁与算力储备 |
| [台服 D7–D10 纯 SET 训练方案](docs/TW_D7_D10_TRAINING_PLAN.md) | 台服 `tw_620030` D7–D10 纯 SET 单机（7800X3D + 4070 Ti Super）云端 Agent 端到端执行手册 |
| [自动监督规则](docs/AGENT_SUPERVISION_RULES.md) | 云端自动化训练监督约束与异常停机规范 |
| [LimingjieDesktop 桌面客户端](https://github.com/Flysky701/LimingjieDesktop) | Windows 桌面端源码、便携包发布与[开发说明](https://github.com/Flysky701/LimingjieDesktop/blob/main/docs/DEVELOPMENT.md) |

## 协议与引用

Copyright © 2026 **Flysky701**. All rights reserved except as granted under the license below.

本仓库全部内容（包括源代码、训练与规划脚本、文档及 `models/` 下发布的 ONNX 模型与发布包）统一采用 **[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/)** 协议授权，完整协议文本见 [LICENSE](LICENSE)。

在遵守本协议的前提下，你可以自由使用、引用、修改与分享本项目，但必须同时满足以下条件：

- **署名（BY）**：在项目文档、视频、文章或二次开发作品中引用本项目代码、思路或模型权重时，需清晰注明原作者 **Flysky701**、项目名称 **LimingjieNN** 及原始仓库地址（`https://github.com/Flysky701/LimingjieNN`），并标明是否进行了修改。
- **非商业性使用（NC）**：**禁止任何商业用途**（包括但不限于集成至付费软件/插件、收费代打或在线收费服务、商业引流等）。如需商业授权，请联系作者 **Flysky701**。
- **相同方式共享（SA）**：基于本项目修改、集成或微调产生的衍生代码与衍生模型，必须同样以 **CC BY-NC-SA 4.0** 协议公开共享，**禁止闭源**。

### 引用格式

GitHub 仓库页面可直接点击右侧 **“Cite this repository”**（元数据见 [CITATION.cff](CITATION.cff)），或参考以下格式：

```markdown
本项目引用了 Flysky701 的 [LimingjieNN](https://github.com/Flysky701/LimingjieNN)（基于 CC BY-NC-SA 4.0 协议）。
```

```bibtex
@software{Flysky701_LimingjieNN_2026,
  author  = {Flysky701},
  title   = {{LimingjieNN}},
  year    = {2026},
  url     = {https://github.com/Flysky701/LimingjieNN},
  license = {CC-BY-NC-SA-4.0}
}
```
