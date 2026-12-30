# `r4_cn_set_v3_a128_b128_s45` 模型发布说明

本次发布的 R4 部署包适配 [黎明界助手 Windows 桌面版 2.2.0-beta.1](https://github.com/Flysky701/LimingjieDesktop/releases/tag/desktop-v2.2.0-beta.1)。

## 模型概览与溯源

本包为 Round 4 国服 `202612111840` **纯 SET 战斗模式**（`IsAutoMode=false, IsSetMode=true, IsSemanMode=false`）ONNX v3 轻量化更新包。模型保持与 `r3_v3_a128_b128_dist4_s45` 完全一致的 `limingjie_twotower_onnx_v3` 张量契约与 `schema v2` 特征维度（角色 / 敌人 / 遗物 `49 / 14 / 24` 维），从 R3 蒸馏权重按实体 ID 精确重映射热启（14 名老角色索引顺移 `295..308 -> 297..310` 对齐，新增角色 `136301 / 136401` 零初始化由静态特征驱动，冻结已蒸馏的 `tower_b.epistemic_log_std` 头防止权重衰减漂移），并在 5 阶段全纯 SET 数据集（**488,927 行 / 1,963,557 子局**）上完成本地 RTX 5070 端到端重训与独立校准。

| 项目 | 发布值 |
| --- | --- |
| 发布标识 | `r4_cn_set_v3_a128_b128_s45`，A/B 基准中的策略名为 `r4_set` |
| 导出格式 | `limingjie_twotower_onnx_v3`，ONNX opset 17 |
| 战斗模式 | 纯 SET 模式（`IsAutoMode=false, IsSetMode=true, IsSemanMode=false`） |
| 模拟器版本 | `cc004/PCRCalculator` `master` `b47c750`（`CharacterVersionJP=10067700`，`BossVersionJP=10067700`，`BossVersionCN=202612111840`） |
| 训练来源 | `diag_v3_loss`（`ablation_mode = r3_diag_v3_loss`），Tower A / B 宽度 128 / 128，R3 `best.pt` 按 ID 热启，seed 45，最佳 epoch 10 |
| `checkpoint_sha256` | `72d1e324ce160615b088543280eeec25a70e60b238ffe9d575097f0c986930db` |
| `data_fingerprint` | `3175e286e549436b0c2e9cba4ccbbe4630a31f875b029381930d23acdde0597d` |
| `split_digest` | `ab7715f9618ac28e3233c3b754b26924d93ca95c8da8561b7788f21b377282c6` |
| 国服锁定 DB | `202612111840` |
| `db_sha256` | `35f25626a449884582db9ed40712e6b3f965c858d30d44643ce831c3cdc34bc0` |
| `catalog_sha256` | `8fdfcdf7ca5693c0e8ea7e46e7047f7b70c4ceedfa69fa57d4f833f745ac5acd` |
| 特征目录 | `catalog_schema_version = 2`，角色 / 敌人 / 遗物特征维度为 **49 / 14 / 24**，全局 / 协同特征维度为 41 / 17 |
| 目录覆盖 | **310 角色**（新增 `136301 / 136401`、5 名实装 UE1/UE2 变更、全量 310/310 解锁含 `136001 / 136201 / 137401`）、1,171 敌人、289 关卡、101 遗物，`max_area = 5`、`max_difficulty = 5` |

### 5 阶段纯 SET 数据集规模

- 训练集 / 选择集 / 校准集 / 封存集（按规范 `parent_state_id` 严格隔离，0 泄漏）：`388,488 / 38,197 / 38,223 / 24,019` 行。
- 5 个纯 SET 子阶段总计 **488,927 行 / 1,963,557 子局**：`relabel_3a`（384,000 行 / 1,152,000 子局）、`relabel_3an`（8,000 行 / 460,800 子局）、`explore_set`（32,000 行 / 96,000 子局，严格排除旧 AUTO 候选池）、`new_units`（19,992 行 / 119,952 子局，定向覆盖新增 2 人 + 专武变动 5 人 + 新解锁 3 人）、`s4_eval`（44,935 行 / 134,805 子局，按 `s4_input_lock.json` 严格复现 `test -> sealed` 22,419 行及 `val_calib`/`val_select`）。

## 文件清单

MiB 以 1,048,576 字节为单位。两座 ONNX 塔合计 **9,958,185 字节**（**9.496865 MiB**），满足 **< 10,000,000 字节**的发布门禁。

| 文件 | 字节数 | MiB | 用途 | SHA-256 |
| --- | ---: | ---: | --- | --- |
| `tower_a.onnx` | 7,229,644 | 6.894726 | 编码持有角色池和环境，输出单兵契合分与局面估值 | `8d0334575a45c9baf658c0e25ecb5f852a0929eacc9b43812b8d248c8355bf59` |
| `tower_b.onnx` | 2,728,541 | 2.602139 | 批量评分候选队伍，输出胜负、伤害、余时和不确定性 | `ddbe57842855e1e4b1c78e12cf6983d61d61193e10ac9321385e08d0a04d863c` |
| `manifest.json` | 16,722 | 0.015947 | v3 张量契约、模型参数、目录指纹与校准参数 | `35ac630e5fa9d93ccf584013da44854dd51f5c94173a50628d6f47dfeb78b13b` |
| `golden_io.json` | 3,909,368 | 3.728264 | 双塔串联的 7 组黄金输入与预期输出 | `04e69749da0b3cbf04fac6a1329a66c805db1906084aaf85430a58994d7a6908` |
| `feature_pack.json` | 1,923,145 | 1.834054 | schema v2 国服 `202612111840` 锁库特征目录 | `e6f8bde87eb63ce605ded65735ea6540421cbc894d348ecf34490aa64553b3be` |
| `eval_summary.json` | 36,746 | 0.035044 | 训练溯源、选择/校准集与封存评测及导出对齐摘要 | `fd120e49dd3fe56ffb88bfe7eddbce34ee02e25542dea32806f7685e97ea8dc1` |

发布文件可按 [SHA256SUMS.txt](SHA256SUMS.txt) 校验（`SHA256SUMS.txt` SHA-256：`cb1741b8c5a6d20bd667e50bbf8df97994b109f9b40eecbba32f9dc081c7cd01`）。

## 输入输出张量契约（`limingjie_twotower_onnx_v3`）

与 [r3_v3_a128_b128_dist4_s45](../r3_v3_a128_b128_dist4_s45/README.md#输入输出张量契约limingjie_twotower_onnx_v3) **100% 兼容**：

- Tower A 13 路输入 / 8 路输出、Tower B 8 路输入 / 7 路输出，批大小动态可变，仅 `dimensions.num_units` 由 `309` 增至 `311`（310 角色 + 0 占位）。
- `outcome_probs` 图内已应用全局温度 `T = 1.6102367639541626`；图外 7 桶仿射校准参数存放在 `manifest.tower_b.bucket_calibration`（覆盖 `normal`、`unknown_normal`、`other_ex`、`robot_ex`、`special_dual_ex`、`boss_3f_d5`、`boss_5f_d5` 与 `global`）。

## 纯 SET 真实模拟器 A/B 基准（256 场景 × 21 确认种子）

来源为 `artifacts/round4_cn_set/ab_benchmark_cn_set.json`，在同一 `PCRCalculator` `master b47c750` 纯 SET 服务器（`202612111840`）上以 21 个确认种子（`30001..30021`）正面对比旧 AUTO 模型 `r3_auto`（`r3_v3_a128_b128_dist4_s45`）与本包 `r4_set`。

| 基准集 | 策略 | 平均确认胜率 ↑ | 稳过率（≥70%）↑ | 平均 Regret ↓ | 胜场余时（胜/全） | 局面估值 MAE ↓ | 估值 Pearson ↑ | CPU ms/场景 ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 合计（256） | `r3_auto` | 90.94% | 90.6% | 0.0164 | 50.25s / 46.13s | 0.1336 | 0.6261 | 6.02 |
| 合计（256） | **`r4_set`** | **91.44%** | **91.0%** | **0.0113** | 49.47s / 45.80s | **0.0345** | **0.8620** | **5.30** |
| Suite 1（128） | `r3_auto` | 98.44% | 98.4% | 0.0078 | 53.67s / 52.84s | 0.0810 | 0.3367 | 5.77 |
| Suite 1（128） | **`r4_set`** | **99.22%** | **99.2%** | **0.0000** | 53.02s / 52.61s | **0.0055** | **0.8942** | **5.03** |
| Suite 2（128） | `r3_auto` | 83.44% | 82.8% | 0.0249 | 46.30s / 39.43s | 0.1862 | 0.6549 | 6.27 |
| Suite 2（128） | **`r4_set`** | **83.67%** | **82.8%** | **0.0227** | 45.37s / 38.99s | **0.0636** | **0.8485** | **5.57** |

`r4_set` 在 7/8 个 `suite × bucket` 切片达到 **0.0000 Regret**，并把 256 场景局面估值 MAE 由 `0.1336` 压低至 `0.0345`（-74.2%）。

## 纯 SET 封存评测与 CPU 延迟

来源为 `artifacts/round4_cn_set/eval_r4_cn_set_sealed.json`。全量封存集共 **24,019 条**（S4 纯 SET 封存测试集 **22,419 条 / 4,764 上下文** + 3A-N `unknown_normal` 封存 **1,600 条**），全量封存 NLL（raw / temp / bcal）为 **0.16438 / 0.14451 / 0.14817**，`unknown_normal` 宫子簇 MAE 为 **0.0030**。

| S4 纯 SET 封存评测（22,419 条） | NLL ↓ | AUROC ↑ | 胜率 Brier ↓ | 胜率 ECE-15 ↓ | 三类准确率 ↑ | 上下文 Top-1 Regret ↓ | 遮蔽金币 ΔNLL / ΔECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始输入，原始 logits | 0.17464 | 0.98648 | 0.03859 | 0.02703 | 93.86% | 0.01448 | −0.00030 / −0.00024 |
| 原始输入，全局温度（`T = 1.6102`） | 0.15349 | 0.98654 | 0.03655 | 0.01524 | 93.86% | 0.01448 | −0.00029 / −0.00025 |
| 原始输入，叠加 7 桶校准 | 0.15732 | 0.98652 | 0.03794 | 0.02341 | 93.60% | 0.01448 | −0.00031 / −0.00007 |

冻结热启的 `p_win_epistemic_std` 在封存集上 `p10 / p50 / p90` 为 **0.0040 / 0.0130 / 0.0874**，与绝对误差的 Pearson / Spearman 相关系数为 **0.6856 / 0.9371**。

| 单线程 CPU ONNX 延迟（ORT 1.32.0） | p50 | p95 |
| --- | ---: | ---: |
| Tower A | 1.51 ms | 1.67 ms |
| Tower B（64 个候选） | 7.59 ms | 8.06 ms |
| 512 个候选（按 1 次 A + 8 次 B p95 估算） | — | 66.16 ms |

## 数值验收与桌面端接入清单

- **黄金对齐验收**：导出端（Linux ORT 1.32.0）7 个黄金用例串联 `max_abs_diff = 9.060e-06 < 1e-4`；Windows 本机 CPU ORT 1.32.0 复测 `max_abs_diff = 8.583e-06 < 1e-4`，`SHA256SUMS.txt` 6/6 全通过。
- **`LimingjieDesktop` 接入更新清单（4 处）**：
  1. `desktop/app/build.gradle.kts`：更新 `bundledBattleModelName` 为 `"r4_cn_set_v3_a128_b128_s45"` 及 6 项 `bundledBattleModelChecksums`。
  2. `desktop/app/src/main/kotlin/com/landosol/toolbox/desktop/app/strategy/DesktopBattleModel.kt`：更新 `DEFAULT_BATTLE_BUNDLE_NAME` 为 `"r4_cn_set_v3_a128_b128_s45"`，并将 `"r3_v3_a128_b128_dist4_s45"` 前置加入 `LEGACY_BATTLE_BUNDLE_NAMES`。
  3. `.github/workflows/desktop-ci.yml`：更新 `$modelCommit` 与默认 `$bundle` 路径 `models/r4_cn_set_v3_a128_b128_s45`。
  4. `desktop/app/src/test/kotlin/com/landosol/toolbox/desktop/app/strategy/BattleOnnxGoldenTest.kt`：将 `meta.dbVersion` 断言更新为 `"202612111840"`。
