# `r3_v3_a128_b128_dist4_s45` 模型发布说明

## 模型概览与溯源

本包为 Round 3 的蒸馏学生模型。Tower A 使用 8-Query 遗物池化，同时估计当前局面的胜率和胜场余时。Tower B 使用跨环境注意力重排候选队伍，并输出余时离散度、普通关卡四簇胜率与胜率认知不确定性。

| 项目 | 发布值 |
| --- | --- |
| 发布标识 | `r3_v3_a128_b128_dist4_s45`，A/B 基准中的策略名为 `r3_a128_dist4_s45` |
| 导出格式 | `limingjie_twotower_onnx_v3`，ONNX opset 17 |
| 训练来源 | `diag_v3_loss`（`ablation_mode = r3_diag_v3_loss`），Tower A / B 宽度 128 / 128，seed 45，最佳 epoch 12 |
| `checkpoint_sha256` | `e3d1a601f3bc3097008077ba7d8af7edb87b3f465deb199b6b1096ee349c7c0b` |
| `split_digest` | `bcf4620b79a42178708828d6683371e88280d51e5ace23a6159f920ed9dfa8fc` |
| 国服锁定 DB | `202611131613` |
| `db_sha256` | `c54dccbe32fc91a1c79ba70330d5ca63f21516d6e1cd51af278d2a0586d17016` |
| `catalog_sha256` | `57a47ae47bde9517cc6112ee35592f66060bd919e6dff00c95cb6ef2341bbf85` |
| 特征目录 | `catalog_schema_version = 2`，角色 / 敌人 / 遗物特征维度为 **49 / 14 / 24**，全局 / 协同特征维度为 41 / 17 |
| 目录覆盖 | 308 角色、1,171 敌人、289 关卡、101 遗物，`max_area = 5`、`max_difficulty = 5` |

## 文件清单

MiB 以 1,048,576 字节为单位。两座 ONNX 塔合计 **9,957,161 字节**（**9.495889 MiB**），满足 **< 10,000,000 字节**的发布门禁。

| 文件 | 字节数 | MiB | 用途 | SHA-256 |
| --- | ---: | ---: | --- | --- |
| `tower_a.onnx` | 7,228,620 | 6.893749 | 编码持有角色池和环境，输出单兵契合分与局面估值 | `59855f37f402a69967c5f158f3033720c10ce9c6da64025280db87db610ed078` |
| `tower_b.onnx` | 2,728,541 | 2.602139 | 批量评分候选队伍，输出胜负、伤害、余时和不确定性 | `a8d457ee5d50b7e1f5604f2a3b5fb4f57d905ef01bf3ce0ea1812fb60829a316` |
| `manifest.json` | 16,759 | 0.015983 | v3 张量契约、模型参数、目录指纹与校准参数 | `903851c7e99c86c22613bc1b2145665f09adefb3683710de5ed0ad4285257a93` |
| `golden_io.json` | 3,897,773 | 3.717206 | 双塔串联的黄金输入与预期输出 | `89f9a04e25dc772d22018e726aa0c068cae12c74c747a82248446f9522d2fb48` |
| `feature_pack.json` | 1,917,794 | 1.828951 | schema v2 国服锁库特征目录 | `b8c6d76ae0278cd37daa24fd69bbf2ee7b987625af269642f6dda8b362c4b7de` |
| `eval_summary.json` | 11,640 | 0.011101 | 训练溯源、选择集与校准集指标及导出对齐摘要 | `e89f27e1166ca5b7b8573f0204e6fe606d2bb158c73207703863ded87c4d327d` |

发布文件可按 [SHA256SUMS.txt](SHA256SUMS.txt) 校验。

## 输入输出张量契约（`limingjie_twotower_onnx_v3`）

以下按 ONNX 的输入输出顺序列出。批大小可变。特征顺序以 [feature_pack.json](feature_pack.json) 中的特征名列表为准。

### Tower A 输入（13 个）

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
| `enemy_feats` | `tensor(float)` | `[batch, 5, 14]` |
| `roster_unit_feats` | `tensor(float)` | `[batch, 64, 49]` |
| `global_feats` | `tensor(float)` | `[batch, 41]` |
| `relic_feats` | `tensor(float)` | `[batch, 32, 24]` |

### Tower A 输出（8 个）

| 张量 | Dtype | 形状 | 说明 |
| --- | --- | --- | --- |
| `roster_ctx` | `tensor(float)` | `[batch, 64, 128]` | 持有角色上下文表征 |
| `unit_affinity` | `tensor(float)` | `[batch, 64]` | 单兵胜率契合分 |
| `context_summary` | `tensor(float)` | `[batch, 128]` | 全局上下文汇总向量 |
| `env_tokens` | `tensor(float)` | `[batch, 37, 128]` | 敌方 5 槽与遗物 32 槽，ONNX 签名将第 2 轴记为 `Concatenv_tokens_dim_1` |
| `env_mask` | `tensor(bool)` | `[batch, 37]` | 环境槽掩码，全空时启用第 0 槽作为注意力占位 |
| `state_value` | `tensor(float)` | `[batch, 1]` | 局面胜率估值 |
| `unit_affinity_speed` | `tensor(float)` | `[batch, 64]` | 单兵速度契合分 |
| `state_value_rem_time` | `tensor(float)` | `[batch, 1]` | 局面胜场余时比估值 |

### Tower B 输入（8 个）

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

### Tower B 输出（7 个）

| 张量 | Dtype | 形状 | 说明 |
| --- | --- | --- | --- |
| `outcome_probs` | `tensor(float)` | `[batch, 3]` | 列顺序为 `[win, timeout, wipe]`，图内已应用全局温度 `T = 1.1585781574249268` |
| `damage_mean` | `tensor(float)` | `[batch, 1]` | 聚合伤害代理均值 |
| `damage_std` | `tensor(float)` | `[batch, 1]` | 聚合伤害代理标准差 |
| `win_rem_time` | `tensor(float)` | `[batch, 1]` | 胜场剩余时间比 |
| `win_rem_time_std` | `tensor(float)` | `[batch, 1]` | 胜场剩余时间比的标准差 |
| `cluster_win_probs` | `tensor(float)` | `[batch, 4]` | 普通关卡四簇的独立胜率，顺序为 `[regular, phys_wall, blue_golem, miyako]` |
| `p_win_epistemic_std` | `tensor(float)` | `[batch, 1]` | 蒸馏得到的胜率认知不确定性标准差 |

图外分桶校准参数存放在 `manifest.tower_b.bucket_calibration`。按桶选择 `(temperature, bias)`，缺桶时使用 `global`。令 `other = p_timeout + p_wipe`，用 `sigmoid((log(p_win) - log(other)) / T_bucket + bias_bucket)` 得到新胜率，两项失败概率按原比例分配剩余概率质量。实现见 [apply_bucket_calibration](../../src/labyrinth_nn/train/losses.py)。

## 真实模拟器 A/B 基准

来源为 `artifacts/round3_drive/ab_benchmark_r3_all4.json`。Suite 1 为 128 个常规诊断场景，Suite 2 为 128 个高难紧卡池场景，每个场景使用 21 个确认种子（`30001..30021`）。

| 基准集 | 策略 | 平均确认胜率 | 稳过率（≥70%） | 平均 Regret ↓ |
| --- | --- | ---: | ---: | ---: |
| 合计（256） | `r2b_s43` | 79.45% | 78.91% | 0.04539 |
| 合计（256） | **`r3_a128_dist4_s45`** | **79.20%** | **78.91%** | **0.04781** |
| Suite 1（128） | `r2b_s43` | 92.11% | 92.19% | 0.03497 |
| Suite 1（128） | `r3_a128_dist4_s45` | 91.44% | 91.41% | 0.04167 |
| Suite 2（128） | `r2b_s43` | 66.78% | 65.63% | 0.05580 |
| Suite 2（128） | `r3_a128_dist4_s45` | 66.96% | 66.41% | 0.05394 |

在双方均达到 70% 确认胜率的 197 个场景上，本包胜场平均余时为 **43.47 秒**，Round 2b 为 **42.67 秒**，差值 **+0.80 秒**。单线程 CPU 上，本包搜索耗时均值 **82.05 ms**、p95 **93.95 ms**。256 场景的状态估值 MAE 为 **0.06513**，Pearson / Spearman 为 **0.88330 / 0.64891**，平均 **2.70 ms/场景**。

## S4 封存评测与 CPU 延迟

来源为 `artifacts/round3_drive/eval_r3_dist4_bcal_epi.json`。S4 冻结测试集包含 **22,419 条样本 / 4,764 个上下文**。封存报告的 NLL 从仅用全局温度时的 **0.17934** 降至叠加分桶校准后的 **0.17632**。

| 输入及校准 | AUROC ↑ | 胜率 Brier ↓ | 胜率 ECE ↓ | 三类准确率 ↑ | 上下文 Top-1 胜率 Regret ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始输入，全局温度 | 0.98928 | 0.03676 | 0.02029 | 92.66% | 0.01525 |
| 原始输入，叠加分桶校准 | 0.98954 | 0.03668 | 0.02120 | 92.60% | 0.01525 |
| 遮蔽金币，全局温度 | 0.98936 | 0.03653 | 0.01979 | 92.73% | 0.01504 |
| 遮蔽金币，叠加分桶校准 | 0.98962 | 0.03660 | 0.02131 | 92.52% | 0.01504 |

`p_win_epistemic_std` 的 p50 为 **0.00796**、p90 为 **0.07792**，与绝对误差的 Pearson / Spearman 相关系数为 **0.62790 / 0.89809**。

| ONNX CPU 延迟 | p50 | p95 |
| --- | ---: | ---: |
| Tower A | 0.86 ms | 1.07 ms |
| Tower B（64 个候选） | 6.33 ms | 6.61 ms |
| 512 个候选（封存报告按 1 次 A + 8 次 B 的 p95 估算） | — | 53.96 ms |

## 数值验收与桌面接入

- 本地用 ONNX Runtime 1.32.0 的 CPU 执行后端串联双塔，对 7 个单样本以及由这 7 个样本组成的批量输入逐项比较。实测全局 `max_abs_diff = 7.62939453125e-06 < 1e-4`，布尔输出 `env_mask` 完全一致。已验收发布文件中的历史键名 `batch_6` 对应批量大小 7，实际批大小由 `validation.batch_sizes` 给出。
- `LimingjieDesktop` 的 `BattleOnnxBundle` 已完成 v3 签名与 schema v2 特征目录适配，并默认随 Windows 便携包内置本发布包（打包时逐文件校验 SHA-256）。运行时每个上下文执行一次 Tower A，再将 `roster_ctx`、`context_summary`、`env_tokens`、`env_mask` 传给 Tower B 评分各候选队伍。仓库架构与发布基线见 [项目 README](../../README.md) 和 [TASK.md](../../TASK.md)。
