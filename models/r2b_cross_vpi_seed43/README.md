# `r2b_cross_vpi_seed43` 模型发布说明

## 模型概览与溯源

本包为 Round 2b 训练发布的 `version_b_cross_vpi`（`limingjie_twotower_onnx_v2`）模型，在原双塔架构基础上新增 **Tower B 跨环境交叉注意力重排（Cross-Rerank）**、**4-Query 遗物池化** 与 **Tower A 状态估值头（State-Value / VPI）**，并结合组内对比排序损失与高难对比数据大幅提升 Boss 战与紧卡池场景的选队与局面估值表现。

| 项目 | 发布值 |
| --- | --- |
| 发布标识 | `r2b_cross_vpi_seed43` |
| 导出格式 | `limingjie_twotower_onnx_v2`，ONNX opset 17 |
| 模型版本 / 消融 | `version_b_cross_vpi`（`ablation_mode = m2b_r1`，`use_cross_rerank=true`，`use_state_value_head=true`，`n_relic_queries=4`） |
| 来源 | `r2b / seed_43`，epoch 15（早停最佳），全局温度 `T = 1.064691424369812`（另附 `bucket_calibration` 分桶校准参数） |
| `checkpoint_sha256` | `68d5d58c2a3c071ef74fba47fb49af03b980f9e36114f227e13a3ec16caf8b89` |
| S4 冻结上下文切分 | 301,000 条（训练 256,065、验证选择 11,293、验证校准 11,223、测试 22,419） |
| R2 对比训练切分 | 9,600 上下文 / 76,800 条（训练 8,480 上下文 / 67,840 条、验证选择 560 上下文 / 4,480 条、验证校准 560 上下文 / 4,480 条） |
| 国服锁定 DB | `202611131613` |
| `db_sha256` | `c54dccbe32fc91a1c79ba70330d5ca63f21516d6e1cd51af278d2a0586d17016` |
| `catalog_sha256` | `e356c66a68c09da1c43ac2c5cf4492777c856850259c65429b952526f0839259` |
| 特征目录覆盖 | 308 角色、1,171 敌人、289 关卡、101 遗物，`max_area=5`、`max_difficulty=5` |

### 选模说明（为何发布 `r2b_s43` 单模型）

在 256 场景真实模拟器 A/B 基准中对比了 `r2b_s43`、`r2b_s44` 与双模型集成 `r2b_ens`：
- `r2b_s43` 在综合确认胜率（**79.45%**）、综合 Regret（**0.0454**）、S4 冻结测试集 AUROC（**0.9894**）与成对排序准确率（**85.94%**）、以及综合状态估值 MAE（**0.0516**）上均为最优，同时单模型体积（**9.078 MiB**）满足 `< 10 MB` 桌面分发门禁且推理延迟更低。
- `r2b_ens` 综合胜率为 **79.28%**（Regret **0.0471**），CPU 延迟约 1.7×，未超过 `r2b_s43` 单模型，故本次发布 `r2b_s43`。

## 文件清单

MiB 以 1,048,576 字节为单位，表内保留六位小数。

| 文件 | 字节数 | MiB | 用途 | 文件 SHA256 |
| --- | ---: | ---: | --- | --- |
| `tower_a.onnx` | 6,795,598 | 6.480787 | 编码上下文、持有角色池、环境交叉表征与局面 `state_value` | `0830e2953d847a0acbc7c8e9fc8aa4c02ab6be1bcafa71096b508a8f29c1a108` |
| `tower_b.onnx` | 2,723,423 | 2.597259 | 结合 `env_tokens`/`env_mask` 批量评分候选队伍 | `4c7b6f240e44934e69b0996661ee08318cfa8dd81eb623fd65dde8f54b19217f` |
| `manifest.json` | 12,838 | 0.012243 | 模型版本、数据指纹、v2 张量契约、分桶校准参数及导出验收 | `30579a05c479d8eba7ff86d862ff4bc2fdbee3fc9b8a42ad85179e484db2899c` |
| `golden_io.json` | 3,252,236 | 3.101574 | 双塔端到端黄金输入与预期输出（含 `env_tokens`/`env_mask`/`state_value`） | `a06734db3ab4e33805cfd6c59928beaed21396e9975c1a05b41b5bb8bd1c2868` |
| `feature_pack.json` | 1,544,895 | 1.473327 | 打包的国服锁库特征目录 | `5a1492aaef32d2588eb5e29a2a9ad740b73118a2965c11484dd841f4e57fded5` |
| `eval_summary.json` | 56,176 | 0.053574 | 离线评测、256 场景真实模拟基准、导出校验与 CPU 延迟摘要 | `47eeccdd765d596f40f5f666bc73dc37d059f1ba42d294bcd271fe58799ab039` |
| `SHA256SUMS.txt` | — | — | 发布包文件校验清单 | 随发布包生成 |

两个 ONNX 文件合计 **9,519,021 bytes**（**9.078 MiB < 10 MB**）。

## 输入输出张量契约（`limingjie_twotower_onnx_v2`）

### Tower A 输入（12 个，与 v1 完全一致）

| 张量 | Dtype | 形状 |
| --- | --- | --- |
| `quest_idx` | `tensor(int64)` | `[batch]` |
| `area_idx` | `tensor(int64)` | `[batch]` |
| `difficulty_idx` | `tensor(int64)` | `[batch]` |
| `enemy_ids` | `tensor(int64)` | `[batch, 5]` |
| `enemy_mask` | `tensor(bool)` | `[batch, 5]` |
| `roster_unit_ids` | `tensor(int64)` | `[batch, 64]` |
| `roster_mask` | `tensor(bool)` | `[batch, 64]` |
| `relic_ids` | `tensor(int64)` | `[batch, 32]` |
| `relic_mask` | `tensor(bool)` | `[batch, 32]` |
| `enemy_feats` | `tensor(float)` | `[batch, 5, 11]` |
| `roster_unit_feats` | `tensor(float)` | `[batch, 64, 27]` |
| `global_feats` | `tensor(float)` | `[batch, 41]` |

### Tower A 输出（6 个，在 v1 基础上新增后 3 个）

| 张量 | Dtype | 形状 | 说明 |
| --- | --- | --- | --- |
| `roster_ctx` | `tensor(float)` | `[batch, 64, 128]` | 编码后持有角色上下文表征 |
| `unit_affinity` | `tensor(float)` | `[batch, 64]` | 单兵契合分 |
| `context_summary` | `tensor(float)` | `[batch, 128]` | 全局上下文汇总向量 |
| `env_tokens` | `tensor(float)` | `[batch, 37, 128]` | 敌方 5 槽 + 遗物 32 槽环境交叉表征，供 Tower B 读取 |
| `env_mask` | `tensor(bool)` | `[batch, 37]` | 环境有效槽掩码（全空时第 0 槽置为 true 作为 sink） |
| `state_value` | `tensor(float)` | `[batch, 1]` | 当前上下文最高预期胜率估值 `[0, 1]`，可直接用于 VPI / 路线规划 |

### Tower B 输入（8 个，在 v1 6 个输入末尾追加 `env_tokens` 与 `env_mask`）

| 张量 | Dtype | 形状 |
| --- | --- | --- |
| `roster_ctx` | `tensor(float)` | `[batch, 64, 128]` |
| `context_summary` | `tensor(float)` | `[batch, 128]` |
| `team_roster_pos` | `tensor(int64)` | `[batch, 5]` |
| `team_slot_mask` | `tensor(bool)` | `[batch, 5]` |
| `team_pos_matrix` | `tensor(float)` | `[batch, 5, 5, 3]` |
| `team_synergy` | `tensor(float)` | `[batch, 17]` |
| `env_tokens` | `tensor(float)` | `[batch, 37, 128]` |
| `env_mask` | `tensor(bool)` | `[batch, 37]` |

### Tower B 输出（4 个）

| 张量 | Dtype | 形状 | 说明 |
| --- | --- | --- | --- |
| `outcome_probs` | `tensor(float)` | `[batch, 3]` | 列顺序为 `[win, timeout, wipe]`，图内已应用全局温度缩放 `T = 1.064691424369812` |
| `damage_mean` | `tensor(float)` | `[batch, 1]` | 截断聚合伤害代理均值 |
| `damage_std` | `tensor(float)` | `[batch, 1]` | 截断聚合伤害代理标准差 |
| `win_rem_time` | `tensor(float)` | `[batch, 1]` | 胜利条件下的剩余时间比 |

### 可选后处理：分桶仿射概率校准（`manifest.tower_b.bucket_calibration`）

`manifest.json` 的 `tower_b.bucket_calibration` 保存了在验证校准集上拟合的各桶 `(temperature, bias)`。若桌面端需要做分桶校准，按 `apply_bucket_calibration` 口径对 `outcome_probs` 执行：
- `other = p_timeout + p_wipe`，`log_odds = log(p_win) - log(other)`
- `p_win' = sigmoid(log_odds / T_bucket + bias_bucket)`，同时按原比例缩放 `(p_timeout, p_wipe)` 使三类和为 1。

## 真实模拟器 A/B 基准与离线评测

### 1. 256 场景真实模拟基准（21 个确认种子 `30001..30021`）

基准包含 **Suite 1（128 常规诊断场景）** 与 **Suite 2（128 高难紧卡池场景：8–18 角色、≤8 遗物）**，对比旧版发布基线 `s4_m2b_r1_seed43`（`baseline`）与 `teacher` 上限：

| 基准集 | 策略 | 确认胜率 | 稳过率 (≥70%) | Regret ↓ | 对比 `baseline` |
| --- | --- | ---: | ---: | ---: | --- |
| **Combined (256)** | `baseline` (`s4_m2b_r1_seed43`) | 0.7241 | 71.9% | 0.1157 | — |
| | **`r2b_s43` (本发布模型)** | **0.7945** | **78.9%** | **0.0454** | **+7.04 pp** |
| | *`teacher` (参考上限)* | *0.8281* | *82.4%* | *0.0117* | *+10.40 pp* |
| **Suite 1 (128 常规)** | `baseline` | 0.8687 | 86.7% | 0.0874 | — |
| | **`r2b_s43`** | **0.9211** | **92.2%** | **0.0350** | **+5.24 pp** |
| **Suite 2 (128 高难)** | `baseline` | 0.5796 | 57.0% | 0.1440 | — |
| | **`r2b_s43`** | **0.6678** | **65.6%** | **0.0558** | **+8.82 pp** |

重点 Boss 桶确认胜率对比（每桶 `N = 32`）：
- Suite 1 `boss_3f_d5`：0.7217 → **0.8125**（+9.08 pp）
- Suite 1 `boss_5f_d5`：0.7842 → **0.9033**（+11.91 pp）
- Suite 2 `boss_3f_d5`：0.7217 → **0.8616**（+13.99 pp）
- Suite 2 `boss_5f_d5`：0.6429 → **0.8006**（+15.77 pp）
- Suite 2 `robot_ex`：0.9226 → **0.9747**（+5.21 pp）

### 2. 状态估值（`state_value` vs 旧版 `part_b_48`）

| 基准集 | 估值方式 | MAE ↓ | Pearson ↑ | Spearman ↑ | `<5%` 识别率 | CPU ms/context |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Combined (256)** | `part_b_48` (旧版近似) | 0.1416 | 0.6955 | 0.5900 | 0.0234 | 3.35 ms |
| | **`r2b_s43` (`state_value`)** | **0.0516** | **0.8758** | **0.6565** | **0.1562** | 4.60 ms |
| **Suite 2 (128 高难)** | `part_b_48` (旧版近似) | 0.1955 | 0.7167 | 0.6619 | 0.0156 | 3.05 ms |
| | **`r2b_s43` (`state_value`)** | **0.0485** | **0.9245** | **0.7745** | **0.2578** | 4.39 ms |

### 3. 离线评估对比（`offline_eval_summary`）

| 评测集 | 模型 | AUROC | 胜率 Brier ↓ | 三类准确率 | 成对排序准确率 ↑ | Top-1 Regret ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| S4 冻结测试集 (`22,419`) | `baseline` | 0.9896 | 0.0351 | 92.64% | 85.10% | 0.0208 |
| | **`r2b_s43`** | **0.9894** | 0.0366 | 92.43% | **85.94%** | **0.0192** |
| R2 对比验证集 (`4,480` / 560 局) | `baseline` | 0.9396 | 0.0933 | 82.25% | 85.57% | 0.0905 |
| | **`r2b_s43`** | **0.9742** | **0.0600** | **88.10%** | **91.02%** | **0.0473** |

## 数值一致性与桌面 CPU 延迟

- **导出对齐校验**：`golden_io.json` 覆盖 6 个单样本用例（`batch = 1`）与 `batch_6`（`batch = 6`），PyTorch 与 ONNX Runtime（CPU）串联实测全局 `max_abs_diff = 8.58306884765625e-06 < 1e-4`（布尔输出 `env_mask` 完全一致）。
- **单线程 CPU 延迟实测**：使用 ONNX Runtime `1.23.2`（`intra_op_num_threads=1`、`inter_op_num_threads=1`、`enable_mem_pattern=False`）在 200 个真实上下文上实测：

| 指标 | 实测值 | 发布门禁 |
| --- | ---: | ---: |
| `cold_load` | 92.15 ms | — |
| `tower_a` p50 / p95 | 1.34 ms / **1.67 ms** | ≤ 25 ms |
| `tower_b_64` p50 / p95 | 5.92 ms / **6.55 ms** | ≤ 30 ms |
| `full_512`（1× A + 8× B_64）p50 / p95 | 48.00 ms / **53.16 ms** | ≤ 500 ms |

## 接入 `LimingjieDesktop` 说明

- 本发布包使用 **`limingjie_twotower_onnx_v2`** 格式：Tower A 新增输出 `env_tokens`、`env_mask`、`state_value`，Tower B 新增输入 `env_tokens`、`env_mask`。
- `LimingjieDesktop` 的 `BattleOnnxBundle` 已原生兼容 `limingjie_twotower_onnx_v1` / `v2` / `v3` 签名，可直接加载本包并将 `state_value` 暴露给上层规划器；当前桌面发行版默认内置更新的 Round 3 v3 发布包 [`models/r3_v3_a128_b128_dist4_s45`](../r3_v3_a128_b128_dist4_s45/README.md)。
- 仓库架构及桌面交接待办见 [项目 README](../../README.md)，各阶段状态见 [TASK.md](../../TASK.md)。
