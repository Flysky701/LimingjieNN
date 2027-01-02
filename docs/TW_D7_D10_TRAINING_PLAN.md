# 台服（`tw_620030`）D7–D10 纯 SET 云端自动监督训练方案

本文档面向 **单台专用台式机（AMD Ryzen 7 7800X3D + NVIDIA RTX 4070 Ti Super 16 GB VRAM）** 上的 **人类运维者** 与 **云端自主监督 Agent**，提供台服（`tw-sonet`）黎明界 **D7–D10 纯 SET 模式**（`IsAutoMode=false, IsSetMode=true, IsSemanMode=false`）从环境搭建、模拟器编译与探针验收、锁库特征构建、Plan-First 采集、双轨对比训练（Plan A / Plan B / 可选 Plan C）、256×21 真实模拟器决胜到可选 Tier 2 扩容、Phase 2 蒸馏与 `LimingjieDesktop` 桌面端验收的端到端执行手册。

> [!IMPORTANT]
> 本方案严格沿用 [自动监督规则](AGENT_SUPERVISION_RULES.md) 的工程纪律：**锁定 Git 提交、唯一机器可读回执、严格断点续跑、硬门禁放行、触红线即停、严禁大文件与未验收权重入库 Git**。本方案运行在专用 7800X3D + 4070 Ti Super 机器（原生 Linux 或 WSL2 Ubuntu）上，不占用用户日常游戏本。

---

## 目录

1. [一页速览与硬件配置](#1-一页速览与硬件配置)
2. [Stage 0：环境初始化、TW 模拟器编译、`10070600` JP 库核对与探针门禁](#2-stage-0环境初始化tw-模拟器编译10070600-jp-库核对与探针门禁)
3. [Stage 1：构建锁定 D7–D10 特征目录与 Plan-First 冻结计划](#3-stage-1构建锁定-d7d10-特征目录与-plan-first-冻结计划)
4. [Stage 2：Tier 1 纯 SET 采集（7800X3D 单服分段续采）](#4-stage-2tier-1-纯-set-采集7800x3d-单服分段续采)
5. [Stage 3：原始 JSONL 合片锁指纹与 4070 Ti Super 训练矩阵](#5-stage-3原始-jsonl-合片锁指纹与-4070-ti-super-训练矩阵)
6. [Stage 4：4×6 封存评测、校准门禁与 256×21 真实模拟器 A/B 决胜](#6-stage-446-封存评测校准门禁与-25621-真实模拟器-ab-决胜)
7. [Stage 5：可选 Tier 2 扩容、Phase 2 蒸馏、ONNX v3 导出与桌面端验收](#7-stage-5可选-tier-2-扩容phase-2-蒸馏onnx-v3-导出与桌面端验收)
8. [云端 Agent 自动监督规范、唯一回执、停机红线与 Git 卫生](#8-云端-agent-自动监督规范唯一回执停机红线与-git-卫生)

---

## 1. 一页速览与硬件配置

### 1.1 任务边界与核心锁定项

| 维度 | 锁定规范 | 说明 |
| --- | --- | --- |
| **目标服与主库** | `tw-sonet` · `master_tw_unhash_620030_2026-12-28.db` | 47,841,280 B；特征目录 `db_version="tw_620030"`，模拟器数值版本 `sim_db_version=620030`（双版本解耦） |
| **目标难度与限时** | **D7–D10**（`difficulty ∈ {7, 8, 9, 10}`） | D7–D9 `limit_time=90s`，**D10 `limit_time=85s`**（超时帧数 `<= 5100`）；`max_difficulties=16`（杜绝 D10→D9 截断） |
| **特征目录策略** | **D7–D10 过滤目录**（`schema_version=2`） | 1,016 关 / 1,137 敌（含 4 环境敌 `770900701..770901001`）/ 333 角色 / 109 遗物 / 14 公会 / 81 强化节点 / `max_area=5` / `max_difficulty=10`；沿用 6 规范桶，跳过 3A-N |
| **战斗模式** | **纯 SET**（`IsAutoMode=false, IsSetMode=true, IsSemanMode=false`） | 与国服 R4 保持一致；满练度 `ToMaxUnitAttr=true` + 全部 81 强化节点 |
| **模拟器基线** | `cc004/PCRCalculator` `master` `5ab6e77` + `patches/pcrcalculator_tw_master.patch` | 搭配 `CharacterVersionJP=BossVersionJP=10070600`、`BossVersionCN=620030` 与非空 dummy `manifest_ob620030.json` |
| **数据集设计** | **两档严格累加**（Tier 1 → 可选 Tier 2） | Tier 1 约 **169k 行 / 553k 子局**（快速公平决胜）；Tier 2 约 **530k 行 / 1.65M 子局**（零浪费增量超集） |
| **模型对比矩阵** | **Plan A (`tw_a128_b128`)** vs **Plan B (`tw_a96_b128`)** + 可选 **Plan C (`tw_a112_b112`)** | 共用同一锁定 `feature_pack.json`、`data_fingerprint` 与 `split_digest`；最终上线前必须经 Phase 2 多模型蒸馏校准 `p_win_epistemic_std` |

### 1.2 端到端流水线总览

```mermaid
flowchart LR
  S0["Stage 0: 编译 TW 模拟器 5ab6e77+补丁 / 核对 JP 10070600 / 离线缓存 / probe --tw-d7-d10"] --> S1["Stage 1: 构建 D7-D10 特征目录 tw_620030 / Plan-First 冻结 eval+train 计划"]
  S1 --> S2["Stage 2: 7800X3D 单服纯 SET 采集 Tier 1 (~169k 行 / ~553k 子局)"]
  S2 --> S3["Stage 3: 原始 JSONL 合片锁指纹 / 4070 Ti Super bf16 跑 Plan A/B/C"]
  S3 --> S4["Stage 4: 4x6 封存评测 + 校准门禁 / 256x21 真实模拟 A/B 决胜"]
  S4 --> S5["Stage 5: 可选 Tier 2 扩容 / Phase 2 蒸馏 + ONNX v3 / Desktop models/tw-sonet 验收"]
```

### 1.3 硬件配置、推荐参数与预计耗时

- **目标主机**：AMD Ryzen 7 7800X3D（8 核 16 线程）+ NVIDIA RTX 4070 Ti Super（16 GB VRAM，Ada Lovelace 原生 `bf16`）+ 原生 Linux 或 WSL2 Ubuntu（**所有运行目录必须落在原生 ext4 SSD，如 `~/work/...` 与 `/tmp/...`，严禁放在 WSL2 `/mnt/c`、`/mnt/d` NTFS 或网盘 FUSE 上**）。
- **模拟器并发铁律**：`PCRCalculatorServer` 内部 `ThreadController` 默认调度全部逻辑核，单机**严格只启动 1 个服务端实例**（监听空闲端口如 `18080`），Python 采集端固定 `--workers 12 --batch-size 32`；禁止同机多开服务端进程导致线程争抢掉速。
- **GPU 训练推荐参数**：`--device cuda --amp-dtype bf16 --batch-size 512 --num-workers 4 --auto-resume`。16 GB VRAM 足以宽松运行 `tw_a128_b128` / `tw_a96_b128` / `tw_a112_b112`，建议按顺序逐个运行（确定性最高、日志最清晰、便于自动监督）。

| 阶段 | 执行设备与关键参数 | 数据规模 / 任务量 | 预计耗时（7800X3D + 4070 TiS） |
| --- | --- | --- | --- |
| **Stage 0** | CPU 编译 + 预热 + 探针 | .NET publish + 333 角色 / 284 波次预热 + `probe_simulator --tw-d7-d10` | **20–40 min** |
| **Stage 1** | 纯 CPU | 构建 `tw_620030` D7–D10 目录 + 冻结 `tw_eval_plan.json` / `tw_train_plan.json` | **< 1 min** |
| **Stage 2（Tier 1）** | 7800X3D 单服 `--workers 12 --batch-size 32` | `tw_sealed`（48k）+ `tw_new_units_t1`（36.8k）+ `tw_base_t1`（432k）≈ **516.8k 子局** | **~10–14 h**（3h 分段无人值守续采） |
| **Stage 3（Tier 1）** | 4070 Ti Super `bf16` `bs=512` | 合片锁指纹 + 5 个必跑实验（`A_ws_s43/45`, `A_scratch_s43`, `B_s43/45`）+ 1 可选 `C_a112_s43`（单次 12–18 min） | **~1.5–2.0 h** |
| **Stage 4（Tier 1）** | GPU 评测 + 7800X3D A/B 模拟 | 4×6 封存评测 + ONNX 导出计时 + 256 场景 × 21 种子真实模拟 A/B（~36k 子局） | **~1.0–1.5 h** |
| **Tier 1 端到端合计** | 单机全自动 | 完成双轨决胜与完整证据链 | **~13–18 h** |
| **Stage 5（可选 Tier 2）** | 7800X3D 增量 + 4070 TiS | 增量 `+~361k 行 / +~1.10M 子局`（~18–26h）+ 教师重训与 Phase 2 蒸馏（~2–3h）+ 导出验收 | **~20–30 h**（若跳过 Tier 2 直接 Phase 2 蒸馏发布仅需 **~1.5 h**） |

### 1.4 推荐目录结构与统一环境变量

建议将源码仓库与数据/权重工作区物理隔离，彻底避免误提交大文件到 Git：

```text
~/work/
├── LimingjieNN/                               # Git 仓库（锁定 feat/tw-server 提交，保持工作区干净）
└── tw_d7_d10_workspace/                       # $TW_WORK_ROOT（完全在 Git 仓之外，原生 ext4 SSD）
    ├── inputs/                                # 2 个必拷前置文件（只读）
    │   ├── master_tw_unhash_620030_2026-12-28.db
    │   └── r4_cn_set_best.pt
    ├── cache/                                 # 离线模拟器 zip、persistent_offline_tw_620030.tar、wheelhouse
    ├── catalog/                               # feature_pack_tw_620030_d7_d10.json + .sha256
    ├── plans/                                 # tw_eval_plan.json、tw_train_plan.json（及可选 Tier 2 计划）
    ├── raw_shards/                            # 原始采集分片 raw_shards/<stage>/worker_0/
    ├── merged/                                # 合片后只读数据 merged/<stage>/ + tw_dataset_lock.json
    ├── runs/                                  # 训练 Checkpoint、eval 报告、teacher_targets_tw.pt
    ├── exports/                               # 候选 ONNX v3 导出包（验收前存放于此）
    ├── ab_bench/                              # 256×21 真实模拟器 A/B 报告
    └── status/
        └── latest_receipt_tw.json             # 唯一机器可读监督回执
```

在每个 Shell 会话（或监督 Agent 执行命令前）先加载如下统一环境变量：

```bash
export REPO_DIR="$HOME/work/LimingjieNN"
export TW_WORK_ROOT="$HOME/work/tw_d7_d10_workspace"
export VENV_PY="$REPO_DIR/.venv/bin/python"
export PYTHONPATH="$REPO_DIR/src"

export TW_DB="$TW_WORK_ROOT/inputs/master_tw_unhash_620030_2026-12-28.db"
export CN_R4_BEST_PT="$TW_WORK_ROOT/inputs/r4_cn_set_best.pt"
export CN_R4_CATALOG="$REPO_DIR/models/r4_cn_set_v3_a128_b128_s45/feature_pack.json"

export TW_CATALOG="$TW_WORK_ROOT/catalog/feature_pack_tw_620030_d7_d10.json"
export TW_PROFILE="$REPO_DIR/configs/sim_profile_tw_set.json"
export TW_PORT="18080"
export TW_SIM_URL="http://127.0.0.1:${TW_PORT}"
export TW_RECEIPT="$TW_WORK_ROOT/status/latest_receipt_tw.json"

export TW_SERVER_ZIP="$TW_WORK_ROOT/cache/PCRCalculator-tw-master-5ab6e77-server-linux.zip"
export TW_PERSISTENT_TAR="$TW_WORK_ROOT/cache/persistent_offline_tw_620030.tar"
```

### 1.5 两个必拷前置文件与精确 SHA-256 核对

> [!CAUTION]
> 以下两个本地前置文件**严禁提交到 Git**，需在启动云端 Agent 前人工安全拷贝至 `$TW_WORK_ROOT/inputs/`，Agent 在 Stage 0 第一步必须做逐字节大小与 SHA-256 校验；任一不匹配**立即停机**。

| 文件 | 建议目标路径 | 精确字节数 | 精确 SHA-256 | 用途 |
| --- | --- | ---: | --- | --- |
| **TW 锁定主库** | `$TW_WORK_ROOT/inputs/master_tw_unhash_620030_2026-12-28.db` | `47,841,280` | `47e073211d69320d6b25918dc807ac67b753c5b60481a622d2bf9d19ca1a3928` | 构建 D7–D10 特征目录、挂载为模拟器 `prod620030.db`、核对 JP `10070600` 库 |
| **CN R4 热启权重** | `$TW_WORK_ROOT/inputs/r4_cn_set_best.pt` | `9,812,423` | `72d1e324ce160615b088543280eeec25a70e60b238ffe9d575097f0c986930db` | Plan A (`tw_a128_b128`) 按实体 ID 重映射热启源（配对目录已在 Git：`models/r4_cn_set_v3_a128_b128_s45/feature_pack.json`） |

*可选冷启加速*：若本机已有 CN R4 的 `persistent_offline_202612111840.tar`（SHA-256 `9d55c35addfe2d8fe57c62972bca41b8f186152ab44d2f76f0bb4c2b0c9be325`），可预先解压其内容寻址 `Pool/` 目录作为预热底包，省去 ~90% 重复下载。

**前置文件核对命令（必过，退出码非 0 立即中止）**：

```bash
mkdir -p "$TW_WORK_ROOT"/{inputs,cache,catalog,plans,raw_shards,merged,runs,exports,ab_bench,status}

sha256sum -c - <<EOF
47e073211d69320d6b25918dc807ac67b753c5b60481a622d2bf9d19ca1a3928  $TW_DB
72d1e324ce160615b088543280eeec25a70e60b238ffe9d575097f0c986930db  $CN_R4_BEST_PT
e6f8bde87eb63ce605ded65735ea6540421cbc894d348ecf34490aa64553b3be  $CN_R4_CATALOG
EOF

test "$(stat -c '%s' "$TW_DB")" -eq 47841280
test "$(stat -c '%s' "$CN_R4_BEST_PT")" -eq 9812423
```

---

## 2. Stage 0：环境初始化、TW 模拟器编译、`10070600` JP 库核对与探针门禁

### 2.1 为何严禁复用旧版 CN `b47c750` + `jp10067700.db`

前置红队实测已确认，旧版国服模拟器 `b47c750` 配 `jp10067700.db` 在台服 `620030` 上属于**严格 NO-GO**：

1. **`action_type=134`（`FOLLOW_UP_DAMAGE`）硬崩溃**：TW 角色 `139801`（雪菲（真龍））、`140501`（烏爾姆（烈龍））及 `【會心】15` 印记技能 `2999189` 触发即抛异常。
2. **`action_type=104`（`EVERY_ATTACK_CRITICAL`）硬崩溃**：TW 角色 `138901`（格蕾斯（兔女郎））出战即崩。
3. **12 个周期性遗物/印记静默失效**：`b47c750` 不读 `relic_skill_exec_time` 的 `repeat_interval/repeat_count`，导致 `40014` 等周期技能整场仅触发 1 次。
4. **缺 `labyrinth_skill_action_replace` 与 `action_type=128` 读错**：D8–D10 `increase_dot_interval` 环境机制与 6 条自伤替换均失真。
5. **JP 底库版本过旧**：`jp10067700.db` 缺 18 名 TW 角色、Rank 40–42、CR 1–15 与强化节点 42–81。

上游 `cc004/PCRCalculator` `master` 提交 `5ab6e77` 已修复上述全部 5 项并新增 PR `#261`（逐敌开战/终战 HP 快照 `Validation.EnemyHpSnapshots`）；叠加本仓 `patches/pcrcalculator_tw_master.patch`（`MainManager.cs` 约 15 行补丁，使 `useJP=false` 时对迷宫/遗物/强化/替换/ConnectRank 表优先用 `masterRef` 即 TW 库 `OverrideWith`）即可彻底消除 JP 数值静默覆盖 TW 的风险。

### 2.2 系统依赖、Python 环境锁定与基线自检

```bash
# 1) 系统共享库与 .NET SDK（如未安装 .NET 8 SDK，先按 Ubuntu 官方源安装 dotnet-sdk-8.0）
sudo apt-get update -qq
sudo apt-get install -y -qq libsqlite3-0 libsqlite3-dev libicu-dev unzip curl git jq

# 2) 核对 CUDA / GPU（确认 RTX 4070 Ti Super 可见）与 .NET SDK
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
dotnet --version

# 3) 锁定代码提交并安装可编辑依赖（先检查工作区干净）
cd "$REPO_DIR"
git checkout feat/tw-server
git status -sb
export LOCKED_COMMIT="$(git rev-parse HEAD)"
echo "LOCKED_COMMIT=$LOCKED_COMMIT"

python3 -m venv .venv
"$VENV_PY" -m pip install --upgrade pip
"$VENV_PY" -m pip install -e ".[train,dev]"

# 4) 验证 PyTorch CUDA bf16 与完整单测基线
"$VENV_PY" -c "import torch, onnx, onnxruntime; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print('CUDA OK:', torch.cuda.get_device_name(0), 'ORT:', onnxruntime.__version__)"
PYTHONPATH="$REPO_DIR/src" "$VENV_PY" -m pytest tests/test_catalog_and_data.py tests/test_critic_and_onnx.py tests/test_collect_tw_set.py tests/test_r3_v3_pipeline.py
```

### 2.3 编译打补丁的 TW 模拟器（`5ab6e77` + `patches/pcrcalculator_tw_master.patch`）

> 首次执行前建议运行 `bash scripts/build_tw_simulator.sh --help` 核对脚本支持的路径参数（默认为 `cc004/PCRCalculator` `5ab6e77` + `patches/pcrcalculator_tw_master.patch` 输出 linux-x64 自包含发布 zip 及 `.sha256`）。

```bash
cd "$REPO_DIR"
bash scripts/build_tw_simulator.sh \
  --out "$TW_SERVER_ZIP"

sha256sum -c "${TW_SERVER_ZIP}.sha256"
```

### 2.4 首次冷启拉取 `10070600` JP 库并执行 `verify_tw_jp_db.py` 硬核对

`colab_setup_simulator.sh` 已将模拟器的数值版本号 `--sim-db-version 620030` 与目录字符串 `tw_620030` 解耦，并会自动生成合法非空的 dummy `manifest_ob620030.json`（阻止 `AssetManagerCN.cs` 在离线模式下请求 CN CDN 404）。

```bash
cd "$REPO_DIR"

# 1) 启动 TW 模拟器（首次不传 --persistent-tar，让服务端按 10070600 拉取并反哈希 jp10070600.db）
bash scripts/colab_setup_simulator.sh \
  --cache-dir "$TW_WORK_ROOT/cache" \
  --server-zip "$TW_SERVER_ZIP" \
  --db-path "$TW_DB" \
  --db-sha256 47e073211d69320d6b25918dc807ac67b753c5b60481a622d2bf9d19ca1a3928 \
  --sim-db-version 620030 \
  --char-version-jp 10070600 \
  --boss-version-jp 10070600 \
  --port "$TW_PORT"

# 2) 硬门禁：核对反哈希后的 jp10070600.db 与 TW 620030 主库
"$VENV_PY" scripts/verify_tw_jp_db.py \
  --jp-db "/tmp/pcr_calc_persistent_${TW_PORT}/jp10070600.db" \
  --tw-db "$TW_DB" \
  > "$TW_WORK_ROOT/status/verify_tw_jp_db.json"
cat "$TW_WORK_ROOT/status/verify_tw_jp_db.json"
```

**`verify_tw_jp_db.py` 硬门槛（退出码必须为 `0`）**：
- 333 / 333 名 TW NPC 角色全部命中（0 缺失）
- `max_rank >= 42`
- `connect_rank >= 15`

> [!WARNING]
> **版本回退梯队**：若 `10070600` 实测未达 `max_rank >= 42` 或 `connect_rank >= 15`，依次尝试 `10070700` → `10070800` 重新拉库与 `verify_tw_jp_db.py`；**严禁跨越到 `>= 10070900`**（该版本会引入超前 TW 进度的日服角色 `140601`）。若最终核定为 `10070700` 或 `10070800`，必须在进入 Stage 1 前同步锁定 `configs/sim_profile_tw_set.json` 并记录到 `latest_receipt_tw.json`。

### 2.5 全量预热、离线打包与 `probe_simulator --tw-d7-d10` 硬门禁

先生成 Stage 1 的锁定 D7–D10 目录（见 §3.1），再对全部 **333 角色 + 284 个 D7–D10 唯一波次**完成一次预热下载，随后打包为自包含离线 tar 并纯离线重启验证：

```bash
cd "$REPO_DIR"

# 1) 构建 D7-D10 特征目录（详细断言见 §3.1，Stage 0 预热需提前使用该目录）
"$VENV_PY" -m labyrinth_nn.catalog.build_catalog \
  --db "$TW_DB" \
  --db-version tw_620030 \
  --schema-version 2 \
  --difficulty-range 7-10 \
  --out "$TW_CATALOG"

# 2) 单线程预热全部 333 角色 + 284 个 D7-D10 唯一波次（一次性下载全部缺失 AB 资源）
"$VENV_PY" - <<'PY'
import json, os
from pathlib import Path
from labyrinth_nn.catalog.schema import FeatureCatalog
from labyrinth_nn.data.sim_client import SimClient, SimulationConfig

cat = FeatureCatalog.load(Path(os.environ["TW_CATALOG"]))
prof = json.loads(Path(os.environ["TW_PROFILE"]).read_text(encoding="utf-8"))
client = SimClient(os.environ["TW_SIM_URL"], cat, prof)

valid = cat.sorted_unit_ids()
q_norm = next(q for q in sorted(cat.quests.values(), key=lambda x: x.quest_id) if q.bucket == "normal" and q.area == 1)
teams = [valid[i:i+5] for i in range(0, len(valid) - 4, 5)]
if len(valid) % 5:
    teams.append(valid[-5:])

cfgs = [
    SimulationConfig(quest=q_norm, team_unit_ids=t, owned_unit_ids=t, relic_ids=[], alpha_rupee=0,
                     difficulty=getattr(q_norm, "difficulty", 7) or 7, runs=1,
                     use_fixed_random_seed=True, run_seeds=[30001])
    for t in teams
]
seen = set()
t0 = valid[:5]
for q in sorted(cat.quests.values(), key=lambda x: x.quest_id):
    if q.canonical_wave_sig not in seen:
        seen.add(q.canonical_wave_sig)
        cfgs.append(SimulationConfig(
            quest=q, team_unit_ids=t0, owned_unit_ids=t0, relic_ids=[], alpha_rupee=0,
            difficulty=getattr(q, "difficulty", 7) or 7, runs=1,
            use_fixed_random_seed=True, run_seeds=[30001],
        ))

failed = 0
for i in range(0, len(cfgs), 16):
    chunk = cfgs[i:i+16]
    try:
        client.simulate_batch_single_runs(chunk)
    except Exception:
        for single in chunk:
            try:
                client.simulate_batch_single_runs([single])
            except Exception as exc:
                failed += 1
                print(f"[warmup-fail] quest={single.quest.quest_id} team={single.team_unit_ids}: {exc}")
print(f"[warmup] done: units={len(valid)} unique_waves={len(seen)} failed={failed}")
assert failed == 0, f"Warmup had {failed} failures; fix before packing offline cache!"
PY

# 3) 停服 -> 打包离线缓存 tar + .sha256 -> 纯离线从 tar 重启
bash scripts/colab_setup_simulator.sh --port "$TW_PORT" --stop-only

bash scripts/pack_persistent_cache.sh \
  --persistent-dir "/tmp/pcr_calc_persistent_${TW_PORT}" \
  --out "$TW_PERSISTENT_TAR"
sha256sum -c "${TW_PERSISTENT_TAR}.sha256"

# 清空 /tmp 旧缓存，证明完全可从 tar 冷启复原
rm -rf "/tmp/pcr_calc_persistent_${TW_PORT}"
bash scripts/colab_setup_simulator.sh \
  --cache-dir "$TW_WORK_ROOT/cache" \
  --server-zip "$TW_SERVER_ZIP" \
  --db-path "$TW_DB" \
  --db-sha256 47e073211d69320d6b25918dc807ac67b753c5b60481a622d2bf9d19ca1a3928 \
  --sim-db-version 620030 \
  --char-version-jp 10070600 \
  --boss-version-jp 10070600 \
  --persistent-tar "$TW_PERSISTENT_TAR" \
  --port "$TW_PORT"

# 4) Stage 0 硬门禁探针（必须全绿退出码 0，且服务端日志 0 次 CDN 下载）
"$VENV_PY" -m labyrinth_nn.data.probe_simulator \
  --catalog "$TW_CATALOG" \
  --profile "$TW_PROFILE" \
  --url "$TW_SIM_URL" \
  --bench-count 64 \
  --tw-d7-d10 \
  > "$TW_WORK_ROOT/status/probe_tw_d7_d10.json"

# 确认离线零缓存击穿
! grep -iE 'downloading from|download failed|cacheunavailable|dependencyunavailable' "/tmp/pcr_calc_server_${TW_PORT}.log"
```

**Stage 0 放行门禁（全部满足方可更新回执进入 Stage 1）**：
1. `probe_tw_d7_d10.json` 中 `"passed": true`：
   - D7–D10 环境敌 `770900701..770901001` 四档梯度生效（含 D8+ DoT 延长）；
   - D10 `BattleTime=85` 超时帧数 `<= 5100` 且 `outcome_class == 1`；
   - 强化节点 `1..41` vs `1..81` 存在预期战力/伤害正差；
   - 高危单位 `138901`（type 104）、`139801`（type 134）、`140501`（type 134）+ `【會心】15`（`2999189`）+ 周期遗物 `40014` 零报错跑通；
   - `benchmark.sims_per_sec` 正常（记录 7800X3D 实测吞吐，据此校核 Stage 2 预计耗时）。
2. `/tmp/pcr_calc_server_18080.log` 中 `downloading from` / `cacheunavailable` 计数严格为 `0`。

---

## 3. Stage 1：构建锁定 D7–D10 特征目录与 Plan-First 冻结计划

### 3.1 为什么锁定 D7–D10 过滤特征目录（而非全 D1–D10）

1. **零改 Desktop 的安全阀**：`LimingjieDesktop` 的 `DesktopBattleModel.supports()` 校验 `catalog.quests[questId]` 但无 `minDifficulty` 检查。过滤掉 D1–D6（543 关）后，玩家在台服打 D1–D6 时 Desktop 会自动安全回退台服规则评分，彻底防止未训练的 D1–D6 吃进 OOD 预测。
2. **敌方特征归一化更干净**：剔除全 TW 极端/未引用敌人后，D7–D10 非环境敌的 `def_z` / `magic_def_z` 标准差恢复至 `1.000`（全 TW 会将 D7–D10 防御方差压缩到 `0.11–0.14`），同时利于 Plan A 热启与 Plan B 冷启。
3. **节省 ~915 KB ONNX 体积**：D7–D10 目录将 Plan A FP32 ONNX 从 `~11.23 MB` 压至 `~10.31 MB`（`9.84 MiB < 10 MiB`），Plan B 压至 `~7.61 MB`。
4. **沿用 6 规范桶，跳过 3A-N**：D7–D10 的 3F/5F Boss 归入 `boss_3f_d5` / `boss_5f_d5`（兼容 Desktop `ShadowBattleSample.kt` 正则，同时保留 `quest.difficulty ∈ {7..10}` 供 4×6 评测与独立 `diff_emb[7..10]` 使用）；台服桌面已关闭 `supportsUnknownNormal`，直接跳过 3A-N 节省 23.5% 算力。

### 3.2 验证锁定特征目录断言（必过）

```bash
"$VENV_PY" - <<'PY'
import math, os
from collections import Counter
from pathlib import Path
from labyrinth_nn.catalog.schema import FeatureCatalog

cat = FeatureCatalog.load(Path(os.environ["TW_CATALOG"]))
assert cat.db_version == "tw_620030", cat.db_version
assert cat.schema_version == 2, cat.schema_version
assert cat.max_area == 5 and cat.max_difficulty == 10
assert len(cat.units) == 333, len(cat.units)
assert len(cat.relics) == 109, len(cat.relics)
assert len(cat.guilds) == 14, len(cat.guilds)
assert len(cat.enhance_node_ids) == 81, len(cat.enhance_node_ids)
assert len(cat.quests) == 1016, len(cat.quests)
assert len(cat.enemies) == 1137, len(cat.enemies)
assert {770900701, 770900801, 770900901, 770901001}.issubset(set(cat.enemies))

buckets = Counter(q.bucket for q in cat.quests.values())
expected_buckets = {
    "normal": 720, "other_ex": 120, "robot_ex": 120,
    "special_dual_ex": 16, "boss_3f_d5": 20, "boss_5f_d5": 20,
}
assert dict(buckets) == expected_buckets, dict(buckets)

d10_quests = [q for q in cat.quests.values() if getattr(q, "difficulty", 0) == 10]
assert len(d10_quests) == 254 and all(q.limit_time == 85 for q in d10_quests)

# 客观遗物规则非零校验（杜绝繁体文本失配导致特征归零）
assert sorted(r.relic_id for r in cat.relics.values() if r.gold_scaling) == [50003, 50009]
assert sorted(r.relic_id for r in cat.relics.values() if r.owned_unit_scaling) == [50001, 50010]
assert sorted(r.relic_id for r in cat.relics.values() if r.front_pdef_to_atk_mult > 0) == [14002, 24002, 34002]
assert sorted(r.relic_id for r in cat.relics.values() if r.front_mdef_to_atk_mult > 0) == [14003, 24003, 34003]
assert sorted(r.relic_id for r in cat.relics.values() if r.element_bonus_amp > 0) == [30001, 40002]
assert sorted(r.relic_id for r in cat.relics.values() if r.is_revive) == [50002]
assert sorted(r.relic_id for r in cat.relics.values() if r.is_shop_discount) == [40003]

# 非环境敌防 z-score 方差健康检查（通过列名定位 def_z / magic_def_z）
env_ids = set(cat.environment_enemy_ids)
non_env = [e for eid, e in cat.enemies.items() if eid not in env_ids]
for col in ("def_z", "magic_def_z"):
    idx = cat.enemy_feat_names.index(col)
    vals = [e.static_feats[idx] for e in non_env]
    mean = sum(vals) / len(vals)
    std = math.sqrt(sum((x - mean) ** 2 for x in vals) / len(vals))
    assert 0.85 <= std <= 1.15, f"Unexpected {col} std={std:.4f}"

print("TW D7-D10 catalog OK | catalog_sha256 =", cat.catalog_sha256 or cat.compute_sha256())
PY

sha256sum "$TW_CATALOG" > "${TW_CATALOG}.sha256"
```

### 3.3 Plan-First 冻结 Tier 1 评测与训练计划

在任何大规模模拟前，用纯 CPU（< 5 秒）一次性生成并冻结不可变的 `tw_eval_plan.json` 与 `tw_train_plan.json`。两份计划使用**双键隔离黑名单**——同时阻断 `parent_state_id` 与无难度 `physical_state_key`（基于 `(owned, relics, gold)`），杜绝同一物理池跨难度（如 D7 进 train、D10 进 sealed）泄漏：

```bash
cd "$REPO_DIR"
"$VENV_PY" scripts/collect_tw_set.py plan \
  --catalog "$TW_CATALOG" \
  --profile "$TW_PROFILE" \
  --out-dir "$TW_WORK_ROOT/plans" \
  --tier 1 \
  --seed 20270102

sha256sum "$TW_WORK_ROOT/plans/tw_eval_plan.json" "$TW_WORK_ROOT/plans/tw_train_plan.json" \
  > "$TW_WORK_ROOT/plans/plans_tier1.sha256"
```

**Tier 1 冻结数据集组成（总计 ~169k 行 / ~553k 子局，含 A/B 确认子局）**：

| 阶段名（`--stage`） | 计划文件 | 上下文数与难度配比 | 队伍 × 种子设计 | 行数 / 子局数 | 备注 |
| --- | --- | --- | --- | ---: | --- |
| **`tw_sealed`** | `tw_eval_plan.json` | **2,000 ctx**（D7–D10 各 500） | 8 队 × 3 固定种子（`55001..55003`） | **16,000 行 / 48,000 子局** | 全程锁定 `split="sealed"`，永不参与训练/选模/校准 |
| **`ab_bench`** | `tw_eval_plan.json` | **256 ctx**（D7–D10 各 64，50% 常规/50% 紧张池） | 21 确认种子（`60001..60021`） | **— / ~36,000 子局** | 仅 Stage 4/5 真实模拟器 A/B 基准使用 |
| **`tw_base_t1`** | `tw_train_plan.json` | **12,000 ctx**（D7–D10 各 3,000） | 12 队（2 anchor + Top-3 × 4 confirm，含 `policy_state_value_*`） | **144,000 行 / 432,000 子局** | 难度内 6 桶配比均衡，25% 紧张练度池，10% `alpha_rupee=None` |
| **`tw_new_units_t1`** | `tw_train_plan.json` | **1,150 ctx**（23 名 TW 新角色 × 50 ctx/人） | 8 队（5 含目标新角 + 3 不含）× 4 种子 | **9,200 行 / 36,800 子局** | 反事实隔离学习 23 名 CN R4 未见角色 |

> 冻结后立即调用 `update-receipt` 将 `catalog_sha256`、`tw_eval_plan.json` SHA-256 与 `tw_train_plan.json` SHA-256 写入 `$TW_RECEIPT`。本轮训练内**严禁重新运行 `plan` 覆盖已有计划**。

---

## 4. Stage 2：Tier 1 纯 SET 采集（7800X3D 单服分段续采）

### 4.1 推荐采集顺序与单服命令

按**先封存验证、再小阶段、后大阶段**的顺序执行，可在前 1 小时内完成整条采集/落盘链路端到端验证并尽早锁死封存集：

1. **`tw_sealed`**（约 45–60 min）：验证端到端写片、`split="sealed"` 落盘与 `worker_0.manifest.json`。
2. **`tw_new_units_t1`**（约 40–55 min）：覆盖 23 名 TW 新角色。
3. **`tw_base_t1`**（约 8–11 h）：采用 `--max-seconds 10800 --resume` 按 3 小时/段自动接力，支持任意断点恢复。

```bash
cd "$REPO_DIR"

# 1) 采集封存测试集 tw_sealed（一次性跑完，或同样加 --max-seconds 10800 --resume）
"$VENV_PY" scripts/collect_tw_set.py run \
  --plan "$TW_WORK_ROOT/plans/tw_eval_plan.json" \
  --stage tw_sealed \
  --catalog "$TW_CATALOG" \
  --profile "$TW_PROFILE" \
  --sim-url "$TW_SIM_URL" \
  --out-dir "$TW_WORK_ROOT/raw_shards/tw_sealed" \
  --workers 12 \
  --batch-size 32 \
  --worker-id 0 \
  --num-workers 1 \
  --max-seconds 10800 \
  --resume

# 2) 采集 23 新角色反事实集 tw_new_units_t1
"$VENV_PY" scripts/collect_tw_set.py run \
  --plan "$TW_WORK_ROOT/plans/tw_train_plan.json" \
  --stage tw_new_units_t1 \
  --catalog "$TW_CATALOG" \
  --profile "$TW_PROFILE" \
  --sim-url "$TW_SIM_URL" \
  --out-dir "$TW_WORK_ROOT/raw_shards/tw_new_units_t1" \
  --workers 12 \
  --batch-size 32 \
  --worker-id 0 \
  --num-workers 1 \
  --max-seconds 10800 \
  --resume

# 3) 分段接力采集主训练集 tw_base_t1（每次运行 3 小时原子落盘，直到 receipt.json 报告全部完成）
"$VENV_PY" scripts/collect_tw_set.py run \
  --plan "$TW_WORK_ROOT/plans/tw_train_plan.json" \
  --stage tw_base_t1 \
  --catalog "$TW_CATALOG" \
  --profile "$TW_PROFILE" \
  --sim-url "$TW_SIM_URL" \
  --out-dir "$TW_WORK_ROOT/raw_shards/tw_base_t1" \
  --workers 12 \
  --batch-size 32 \
  --worker-id 0 \
  --num-workers 1 \
  --max-seconds 10800 \
  --resume
```

### 4.2 分段接力、防超时与异常恢复纪律

- **计划内 3 小时接力（不计入异常配额）**：每段触达 `--max-seconds 10800` 正常落盘退出后，Agent 检查 `raw_shards/<stage>/worker_0/receipt.json`：
  - 若 `completed_contexts < target_contexts`：先用 `bash scripts/colab_setup_simulator.sh --port "$TW_PORT" --stop-only` 干净重启模拟器（释放 Mono 堆碎片），核对 0 缓存击穿，更新 `$TW_RECEIPT` 后用完全相同的 `--resume` 命令进入下一段。
  - 若 `completed_contexts == target_contexts`：进入下一个 stage。
- **遇 `SimulationTimeoutError` 强制处置流程（严禁自动重发或二分拆批）**：
  1. 立即执行 `bash scripts/colab_setup_simulator.sh --port "$TW_PORT" --stop-only` 停止模拟器；
  2. 检查 `/tmp/pcr_calc_server_18080.log` 尾部与 `worker_0/worker_0.manifest.json`，确认无孤儿分片、无 CDN 下载报错；
  3. 从已校验的 `$TW_PERSISTENT_TAR` 重启模拟器并跑一次快速探针（`--bench-count 16 --tw-d7-d10`）；
  4. 记录异常恢复计数 `+1` 到 `$TW_RECEIPT`（**全轮上限 3 次**，第 4 次立即停机告警），随后用 `--resume` 续采。
- **可选多机扩展说明（如后续加机）**：`collect_tw_set.py` 原生支持 `--worker-id k --num-workers W` 按 `plan_index % W == k` 取模分机，每台机器只写各自 `worker_<k>/` 目录，且**始终按完整 `parent_state_id` 归属单机（严禁按模拟种子拆机）**。

---

## 5. Stage 3：原始 JSONL 合片锁指纹与 4070 Ti Super 训练矩阵

### 5.1 原始 JSONL 合片与双键 0 泄漏锁定（`merge_tw_shards.py`）

> [!CAUTION]
> **严禁使用 `BattleSample.from_dict() / read_samples() / write_samples()` 进行合片！** `BattleSample` 会静默丢弃 `split="sealed"`、`parent_state_id`、`physical_state_key`、`policy_state_value_*` 等扩展字段，导致封存测试集整批泄漏进训练集。必须统一使用 `scripts/merge_tw_shards.py` 对原始 JSONL 字典直接校验合并。

```bash
cd "$REPO_DIR"

# 1) 合并 tw_sealed
"$VENV_PY" scripts/merge_tw_shards.py \
  --plan "$TW_WORK_ROOT/plans/tw_eval_plan.json" \
  --stage tw_sealed \
  --worker-dirs "$TW_WORK_ROOT/raw_shards/tw_sealed/worker_0" \
  --out-dir "$TW_WORK_ROOT/merged/tw_sealed" \
  --eval-plan "$TW_WORK_ROOT/plans/tw_eval_plan.json"

# 2) 合并 tw_new_units_t1（交叉校验与 tw_eval_plan 0 泄漏）
"$VENV_PY" scripts/merge_tw_shards.py \
  --plan "$TW_WORK_ROOT/plans/tw_train_plan.json" \
  --stage tw_new_units_t1 \
  --worker-dirs "$TW_WORK_ROOT/raw_shards/tw_new_units_t1/worker_0" \
  --out-dir "$TW_WORK_ROOT/merged/tw_new_units_t1" \
  --eval-plan "$TW_WORK_ROOT/plans/tw_eval_plan.json"

# 3) 合并 tw_base_t1（交叉校验与 tw_eval_plan 0 泄漏）
"$VENV_PY" scripts/merge_tw_shards.py \
  --plan "$TW_WORK_ROOT/plans/tw_train_plan.json" \
  --stage tw_base_t1 \
  --worker-dirs "$TW_WORK_ROOT/raw_shards/tw_base_t1/worker_0" \
  --out-dir "$TW_WORK_ROOT/merged/tw_base_t1" \
  --eval-plan "$TW_WORK_ROOT/plans/tw_eval_plan.json"
```

**合片硬门禁（任一失败立即停机）**：
- `plan_sha256`、`catalog_sha256`、`profile_sha256`、`db_version="tw_620030"`、`sim_mode="set"` 全分片 100% 一致；
- `plan_index` `0..N-1` 100% 连续覆盖、按 `(stage, plan_index, team_index)` 确定性排序；
- `tw_sealed` 全部行保留 `split == "sealed"`，所有行显式带合法 `difficulty ∈ {7,8,9,10}` 与 `limit_time`；
- `tw_base_t1` / `tw_new_units_t1` 与 `tw_eval_plan.json`（含 `tw_sealed` 与 `ab_bench`）在 **`parent_state_id` 与无难度 `physical_state_key` 双键上交集严格为 `0`**；
- 生成冻结的 `tw_dataset_lock.json` 并把各 stage manifest SHA-256 写入 `$TW_RECEIPT`。

> 采集完成后如暂不跑 A/B，可先停掉模拟器（`--stop-only`）释放内存与 CPU 供训练使用。

### 5.2 4070 Ti Super `bf16` 双轨对比训练矩阵（Plan A / Plan B / 可选 Plan C）

所有训练均统一通过已修复的 `scripts/train_round3_colab.py` 执行，自动启用以下 P0 保障：
- **`max_difficulties=16`**：D7–D10 拥有独立 `diff_emb[7..10]`，彻底杜绝 D10→D9 截断。
- **安全 `diff_emb` 热启**：Plan A 从 CN R4 `best.pt`（`(10, 128)`）扩维至 `(16, 128)` 时仅拷贝 `0..5`，**将 `6..15` 初始化为 `diff_emb[5] + 0.01ε`**（绝不沿用 CN 未训练随机行 `6..9`），同时精确重映射 310/333 共享角色与 101/109 共享遗物，全量端到端微调不冻结骨干。
- **未蒸馏 `epistemic_log_std` 中性化**：Phase 1 中未热启且 `distill_epistemic_weight == 0` 的从零训练（`A_scratch_s43`、`B_s43/45`、`C_a112_s43`）自动将 `tower_b.epistemic_log_std` 权重清零、偏置设为 `-6.0`（`exp(-6) ≈ 0.00248 < 0.02`）并冻结，避免桌面端 LCB 误扣胜率。
- **D10 `85.0s` 精确换算 + 确定性样本顺序 + `--bcal-gate` 校准门禁**。

| 实验 ID | Preset | 初始化方式 | Seeds | 超参要点（4070 TiS `bf16`） | 预估 FP32 ONNX | 单次耗时 | 目的 |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| **`A_ws_s43`** / **`A_ws_s45`** | `tw_a128_b128` | CN R4 `best.pt` ID 重映射热启 | `43`, `45` | `lr=7e-4`, `ep=18`, `bs=512` | `~10.31 MB`（`9.84 MiB`；桌面 FP16 包 `~5.3 MB`） | ~12–14 min | 主力 **Plan A**（2 seeds 测方差） |
| **`A_scratch_s43`** | `tw_a128_b128` | 从零训练 | `43` | `lr=1e-3`, `ep=24`, `bs=512` | `~10.31 MB` | ~15–17 min | 消融对照：剥离 R4 热启净收益 |
| **`B_s43`** / **`B_s45`** | `tw_a96_b128` | 从零训练 | `43`, `45` | `lr=1e-3`, `ep=24`, `bs=512` | **`~7.61 MB`**（`7.26 MiB < 10M`） | ~14–16 min | 主力 **Plan B**（充裕 `<10M` 余量） |
| **`C_a112_s43`** *(可选加测)* | `tw_a112_b112` | 从零训练 | `43` | `lr=1e-3`, `ep=24`, `bs=512` | **`~8.12 MB`**（`7.74 MiB < 10M`） | ~14–16 min | 无 adapter 瓶颈、CPU 推理快 ~15% |

**顺序训练命令（16 GB VRAM 全程稳定，约 1.5–2 小时跑完全部 6 组；全部共用 `--split-seed 42`）**：

```bash
cd "$REPO_DIR"

COMMON_SAMPLES=(
  "$TW_WORK_ROOT/merged/tw_base_t1"
  "$TW_WORK_ROOT/merged/tw_new_units_t1"
  "$TW_WORK_ROOT/merged/tw_sealed"
)
COMMON_ARGS=(
  --catalog "$TW_CATALOG"
  --samples "${COMMON_SAMPLES[@]}"
  --split-seed 42
  --batch-size 512
  --device cuda
  --amp-dtype bf16
  --num-workers 4
  --bcal-gate
  --auto-resume
)

# 1) Plan A 热启 2 seeds（s43, s45）
for SEED in 43 45; do
  "$VENV_PY" scripts/train_round3_colab.py train \
    --preset tw_a128_b128 \
    --seed "$SEED" \
    --epochs 18 \
    --lr 7e-4 \
    --init-from-checkpoint "$CN_R4_BEST_PT" \
    --init-from-catalog "$CN_R4_CATALOG" \
    --out-dir "$TW_WORK_ROOT/runs/A_ws_s${SEED}" \
    "${COMMON_ARGS[@]}"
done

# 2) Plan A 从零对照（剥离热启收益）
"$VENV_PY" scripts/train_round3_colab.py train \
  --preset tw_a128_b128 \
  --seed 43 \
  --epochs 24 \
  --lr 1e-3 \
  --out-dir "$TW_WORK_ROOT/runs/A_scratch_s43" \
  "${COMMON_ARGS[@]}"

# 3) Plan B 从零 2 seeds（s43, s45）
for SEED in 43 45; do
  "$VENV_PY" scripts/train_round3_colab.py train \
    --preset tw_a96_b128 \
    --seed "$SEED" \
    --epochs 24 \
    --lr 1e-3 \
    --out-dir "$TW_WORK_ROOT/runs/B_s${SEED}" \
    "${COMMON_ARGS[@]}"
done

# 4) 可选 Plan C（a112/b112，从零 1 seed）
"$VENV_PY" scripts/train_round3_colab.py train \
  --preset tw_a112_b112 \
  --seed 43 \
  --epochs 24 \
  --lr 1e-3 \
  --out-dir "$TW_WORK_ROOT/runs/C_a112_s43" \
  "${COMMON_ARGS[@]}"
```

**Stage 3 训练后强制一致性核对（退出码必须为 `0`）**：

```bash
"$VENV_PY" - <<'PY'
import os, torch
from pathlib import Path

runs = ["A_ws_s43", "A_ws_s45", "A_scratch_s43", "B_s43", "B_s45", "C_a112_s43"]
root = Path(os.environ["TW_WORK_ROOT"]) / "runs"
fps, splits = set(), set()
for name in runs:
    p = root / name / "best.pt"
    if not p.is_file():
        if name == "C_a112_s43":
            continue
        raise FileNotFoundError(p)
    ck = torch.load(p, map_location="cpu", weights_only=False)
    fps.add(ck["data_fingerprint"])
    splits.add(ck["split_digest"])
    print(f"{name:14s} | ep={ck.get('epoch')} | fp={ck['data_fingerprint'][:12]} | split={ck['split_digest'][:12]} | ws={bool(ck.get('warm_start'))}")

assert len(fps) == 1 and len(splits) == 1, f"Fair-comparison mismatch: fps={fps}, splits={splits}"
print("ALL RUNS SHARE IDENTICAL data_fingerprint & split_digest!")
PY
```

---

## 6. Stage 4：4×6 封存评测、校准门禁与 256×21 真实模拟器 A/B 决胜

### 6.1 封存集 4×6（`D7–D10 × 6 桶`）评测与候选 ONNX 导出

对全部 5–6 个 checkpoint 运行 `eval`，输出全量及 **`D7 / D8 / D9 / D10 × 6 桶`** 的 `raw / temp / temp+bcal` 对比指标（AUROC、NLL、胜率 Brier、ECE-15、三类准确率、上下文 Top-1 Regret、遮蔽金币 ΔNLL），并为每个轨道的较优种子导出候选 ONNX 以实测单线程 CPU 延迟与体积：

```bash
cd "$REPO_DIR"

COMMON_SAMPLES=(
  "$TW_WORK_ROOT/merged/tw_base_t1"
  "$TW_WORK_ROOT/merged/tw_new_units_t1"
  "$TW_WORK_ROOT/merged/tw_sealed"
)

# 1) 全量封存 4x6 评测
for RUN in A_ws_s43 A_ws_s45 A_scratch_s43 B_s43 B_s45 C_a112_s43; do
  CKPT="$TW_WORK_ROOT/runs/${RUN}/best.pt"
  [[ -f "$CKPT" ]] || continue
  "$VENV_PY" scripts/train_round3_colab.py eval \
    --catalog "$TW_CATALOG" \
    --checkpoint "$CKPT" \
    --samples "${COMMON_SAMPLES[@]}" \
    --split-seed 42 \
    --device cuda \
    --amp-dtype bf16 \
    --out "$TW_WORK_ROOT/runs/${RUN}/eval_sealed.json"
done

# 2) 按 val_select / sealed 选出各轨道代表种子（下例以 s45/s43 为例，Agent 按实际最优种子替换）并导出候选 ONNX
# 注意：bundle_id 严禁包含独立 cn 词元（如 tw_from_cn_...），否则 export_onnx 将拒绝导出！
"$VENV_PY" scripts/train_round3_colab.py export \
  --catalog "$TW_CATALOG" \
  --checkpoint "$TW_WORK_ROOT/runs/A_ws_s45/best.pt" \
  --out-dir "$TW_WORK_ROOT/exports/tw_t1_plan_a" \
  --bundle-id "tw_set_v3_a128_b128_t1_s45" \
  --max-onnx-bytes 11000000 \
  --eval-report "$TW_WORK_ROOT/runs/A_ws_s45/eval_sealed.json"

"$VENV_PY" scripts/train_round3_colab.py export \
  --catalog "$TW_CATALOG" \
  --checkpoint "$TW_WORK_ROOT/runs/B_s45/best.pt" \
  --out-dir "$TW_WORK_ROOT/exports/tw_t1_plan_b" \
  --bundle-id "tw_set_v3_a96_b128_t1_s45" \
  --max-onnx-bytes 10000000 \
  --eval-report "$TW_WORK_ROOT/runs/B_s45/eval_sealed.json"

if [[ -f "$TW_WORK_ROOT/runs/C_a112_s43/best.pt" ]]; then
  "$VENV_PY" scripts/train_round3_colab.py export \
    --catalog "$TW_CATALOG" \
    --checkpoint "$TW_WORK_ROOT/runs/C_a112_s43/best.pt" \
    --out-dir "$TW_WORK_ROOT/exports/tw_t1_plan_c" \
    --bundle-id "tw_set_v3_a112_b112_t1_s43" \
    --max-onnx-bytes 10000000 \
    --eval-report "$TW_WORK_ROOT/runs/C_a112_s43/eval_sealed.json"
fi

# 3) 对导出包补充单线程 ORT CPU 延迟测速
for PAIR in "A_ws_s45:tw_t1_plan_a" "B_s45:tw_t1_plan_b" "C_a112_s43:tw_t1_plan_c"; do
  RUN="${PAIR%%:*}"; EXP="${PAIR##*:}"
  [[ -d "$TW_WORK_ROOT/exports/${EXP}" ]] || continue
  "$VENV_PY" scripts/train_round3_colab.py eval \
    --catalog "$TW_CATALOG" \
    --checkpoint "$TW_WORK_ROOT/runs/${RUN}/best.pt" \
    --samples "${COMMON_SAMPLES[@]}" \
    --split-seed 42 \
    --onnx-dir "$TW_WORK_ROOT/exports/${EXP}" \
    --out "$TW_WORK_ROOT/runs/${RUN}/eval_sealed_with_onnx.json"
done
```

### 6.2 校准门禁（`--bcal-gate`）审查规则

吸取 CN R4 中 `val_calib` 偏置反而使分桶校准劣化 NLL/ECE 的教训，本方案启用严格校准门禁：
- 仅当 `temp+bcal` 在 **全局 NLL** 与 **至少 3/4 个活跃难度（D7–D10）** 上同时严格优于仅全局温度 `temp` 时，才启用非单位 `bucket_calibration`；
- 否则保留全局 `log_temperature`，并将 `bucket_calibration` 写为单位映射（`T=1.0, bias=0.0`），确保校准绝不反向劣化概率质量。

### 6.3 256 场景 × 21 种子真实模拟器 A/B 决胜基准

确认离线模拟器已启动（若 Stage 3 期间曾停服，先从 `$TW_PERSISTENT_TAR` 启动并核对 0 缓存击穿），在同一搜索预算下使用 `tw_eval_plan.json` 锁定的 256 场景（每难度 64 场景，按 `(p_win, win_rem_time)` 排序排除 Phase 1 未蒸馏 `epistemic` 干扰，使用真实 `difficulty` 与 D10 `85s` 限时）正面对比 Plan A / Plan B /（可选 Plan C）与纯 SET 启发式基线：

```bash
cd "$REPO_DIR"

# 如模拟器未运行，从离线 tar 重启
bash scripts/colab_setup_simulator.sh \
  --cache-dir "$TW_WORK_ROOT/cache" \
  --server-zip "$TW_SERVER_ZIP" \
  --db-path "$TW_DB" \
  --db-sha256 47e073211d69320d6b25918dc807ac67b753c5b60481a622d2bf9d19ca1a3928 \
  --sim-db-version 620030 \
  --char-version-jp 10070600 \
  --boss-version-jp 10070600 \
  --persistent-tar "$TW_PERSISTENT_TAR" \
  --port "$TW_PORT"

AB_BUNDLES=(
  --bundle "plan_a=$TW_WORK_ROOT/exports/tw_t1_plan_a"
  --bundle "plan_b=$TW_WORK_ROOT/exports/tw_t1_plan_b"
)
if [[ -d "$TW_WORK_ROOT/exports/tw_t1_plan_c" ]]; then
  AB_BUNDLES+=(--bundle "plan_c=$TW_WORK_ROOT/exports/tw_t1_plan_c")
fi

"$VENV_PY" scripts/local_ab_benchmark.py \
  --tw-eval-plan "$TW_WORK_ROOT/plans/tw_eval_plan.json" \
  --catalog "$TW_CATALOG" \
  --sim-profile "$TW_PROFILE" \
  "${AB_BUNDLES[@]}" \
  --include-heuristic \
  --sim-url "$TW_SIM_URL" \
  --out "$TW_WORK_ROOT/ab_bench/ab_benchmark_tw_t1.json"
```

### 6.4 硬门禁与 Plan A / B / C 决胜判据

#### 硬发布门禁（任一不过即拒发，不得进入 Stage 5 发布）

| 门禁项 | Go 阈值 | 说明 |
| --- | --- | --- |
| **双键零泄漏** | `parent_state_id` 与 `physical_state_key` 跨切分交集均为 `0` | 覆盖 `train / val_select / val_calib / sealed / ab_bench` |
| **封存区分能力** | 全局 AUROC **≥ 0.960**（Tier 1）/ **≥ 0.975**（Tier 2） | 同时检查 D7/D8/D9/D10 × 6 桶无空桶或单桶崩塌 |
| **概率校准质量** | 全局及 **D10 单独**胜率 ECE-15 **≤ 0.030**；遮蔽金币 ΔNLL **≤ +0.005** | 对比 `raw / temp / temp+bcal` 择优放行 |
| **D10 85s 与 Boss 稳健性** | D10 及 `boss_3f_d5` / `boss_5f_d5` 的 `context_top1_win_regret` 无系统性崩塌 | D10 相对 D7 退化可控，且显著优于 heuristic 基线 |
| **ONNX 数值与延迟** | 7 组黄金用例（含 D10 85s）双塔串联 `max_abs_diff < 1e-4`；单线程 CPU 512 候选 **p95 < 100 ms** | Plan B / C 双塔 FP32 `< 10,000,000 B`；Plan A `< 11,000,000 B`（桌面 FP16 包约 `5.3 MB`） |
| **认知不确定性（Stage 5 必检）** | Phase 2 蒸馏后 `epistemic_std.spearman_with_abs_err ≥ 0.75` | 防止桌面 LCB 惩罚失效或误杀 |

#### 架构决胜规则（基于 256×21 真实模拟器确认胜率）

1. **优先选 Plan B（`tw_a96_b128`，FP32 `~7.61 MB < 10M`）**：当 Plan B 与 Plan A（`tw_a128_b128`，FP32 `~10.31 MB`）的 **256 场景合计确认胜率差距 `≤ 0.5 pp`**，且 **D9 与 D10 任意单档差距均 `≤ 1.0 pp`** 时，选 Plan B（严格满足 `< 10M` 门禁且留 2.39 MB 未来更新余量）。
   - 若可选 **Plan C（`tw_a112_b112`，FP32 `~8.12 MB < 10M`）** 在合计与 D9/D10 均不劣于 Plan B 且单线程 512 候选 p95 明显更快（约快 15%），可用 Plan C 替代 Plan B。
2. **选 Plan A（`tw_a128_b128`）并批准 `--max-onnx-bytes 11000000`**：当 Plan A 在 **合计确认胜率领先 `> 0.5 pp`**，或在 **D9 / D10 高难 Boss 上领先 `> 1.0 pp`** 时，选 Plan A（Desktop `ReleasePackageOptimizer` 发布期 FP16+Cast 打包后实际双塔仅 `~5.3 MB`）。
3. **热启净收益审计**：同步对比 `A_ws_s43` vs `A_scratch_s43` 的封存 NLL / Regret，将 CN R4 迁移净收益记入 `$TW_RECEIPT` 作为后续 Tier 2 与迭代依据。

---

## 7. Stage 5：可选 Tier 2 扩容、Phase 2 蒸馏、ONNX v3 导出与桌面端验收

### 7.1 Step 5A（可选）：Tier 2 增量扩容（严格超集，零浪费 Tier 1）

若 Tier 1 决胜后希望将模型拉满至与 CN R4 同量级的生产精度（目标封存 AUROC `≥ 0.975`），直接按严格增量追加 Tier 2，**100% 复用 Tier 1 全部已采集分片与同一锁定 `tw_eval_plan.json`**：

| 增量阶段 | 新增规模（累加至 Tier 2 总计） | 预计增量耗时（7800X3D） |
| --- | --- | ---: |
| `tw_base_t2` | 增量 **+16,000 ctx**（总计 28,000 ctx：`D7:5.5k / D8:6.5k / D9:7.5k / D10:8.5k` × 16 队） | ~16–22 h |
| `tw_new_units_t2` | 增量 **+1,150 ctx**（总计 2,300 ctx：100 ctx/新角色 × 8 队 × 6 种子） | ~1.5–2.5 h |
| `tw_hard_t2` *(可选)* | **4,000 ctx**（每难度 1,000，重配 Boss/EX，用 Tier 1 胜出模型 Top-K 互斥队伍 × 3 种子） | ~2.5–3.5 h |
| **Tier 2 全量总计** | **~530k 行 / ~1.65M 子局**（100% 复用 Tier 1 ~553k 子局） | 增量 **~18–26 h** |

```bash
# 生成 Tier 2 增量计划（保持同一 --seed 20270102 与同一 tw_eval_plan.json 黑名单）
"$VENV_PY" scripts/collect_tw_set.py plan \
  --catalog "$TW_CATALOG" \
  --profile "$TW_PROFILE" \
  --out-dir "$TW_WORK_ROOT/plans_t2" \
  --tier 2 \
  --seed 20270102

# 按与 Stage 2 / Stage 3 完全一致的 run (--max-seconds 10800 --resume) + merge_tw_shards.py 流程采集并合片
# 随后将 merged/tw_base_t2、merged/tw_new_units_t2（及可选 merged/tw_hard_t2）追加到 --samples 重训 3-4 个教师模型
```

### 7.2 Step 5B（上线前必做）：Phase 2 多模型教师蒸馏（校准 `p_win_epistemic_std`）

> [!IMPORTANT]
> **切勿跳过 Phase 2 直接发布 Phase 1 单模型！** Phase 1 的 Plan B / Plan C / `A_scratch` 为了公平对比已将 `epistemic_log_std` 中性化为 `~0.00248`，而 Plan A 冻结的 CN R4 认知不确定性头在台服 D7–D10 域迁移后容易失准。发布前必须用 Phase 1（或 Tier 2）产出的 **3–4 个异构/多种子 TW 教师模型**（例如 `A_ws_s43` + `A_ws_s45` + `B_s43` + `B_s45`）执行蒸馏，同时获得集成增益与 TW 域校准的 `p_win_epistemic_std`。

```bash
cd "$REPO_DIR"

# 依据是否执行 Tier 2 选择最终训练样本目录列表
FINAL_SAMPLES=(
  "$TW_WORK_ROOT/merged/tw_base_t1"
  "$TW_WORK_ROOT/merged/tw_new_units_t1"
  "$TW_WORK_ROOT/merged/tw_sealed"
  # 若启用 Tier 2，取消注释以下目录：
  # "$TW_WORK_ROOT/merged/tw_base_t2"
  # "$TW_WORK_ROOT/merged/tw_new_units_t2"
)

# 1) 生成 4 教师软目标（含集成胜率均值与认知不确定性方差目标）
"$VENV_PY" scripts/train_round3_colab.py make-teacher-targets \
  --catalog "$TW_CATALOG" \
  --checkpoints \
    "$TW_WORK_ROOT/runs/A_ws_s43/best.pt" \
    "$TW_WORK_ROOT/runs/A_ws_s45/best.pt" \
    "$TW_WORK_ROOT/runs/B_s43/best.pt" \
    "$TW_WORK_ROOT/runs/B_s45/best.pt" \
  --samples "${FINAL_SAMPLES[@]}" \
  --split-seed 42 \
  --batch-size 512 \
  --num-workers 4 \
  --device cuda \
  --out "$TW_WORK_ROOT/runs/teacher_targets_tw.pt"

# 2) 用胜出架构训练最终蒸馏学生（替换 WINNER_PRESET 为 tw_a96_b128 / tw_a128_b128 / tw_a112_b112）
export WINNER_PRESET="tw_a96_b128"       # 按 Stage 4 胜出者设置
export WINNER_MAX_BYTES="10000000"       # Plan B/C 用 10000000；Plan A 用 11000000
export WINNER_BUNDLE_ID="tw_set_v3_a96_b128_dist4_s45"  # 严禁含独立 cn 词元！

"$VENV_PY" scripts/train_round3_colab.py train \
  --preset "$WINNER_PRESET" \
  --catalog "$TW_CATALOG" \
  --samples "${FINAL_SAMPLES[@]}" \
  --distill-targets "$TW_WORK_ROOT/runs/teacher_targets_tw.pt" \
  --distill-kl-weight 0.35 \
  --distill-time-weight 0.25 \
  --distill-epistemic-weight 0.15 \
  --distill-cluster-weight 0.0 \
  --seed 45 \
  --split-seed 42 \
  --epochs 24 \
  --batch-size 512 \
  --device cuda \
  --amp-dtype bf16 \
  --num-workers 4 \
  --bcal-gate \
  --auto-resume \
  --out-dir "$TW_WORK_ROOT/runs/winner_dist4_s45"
```

*注*：若胜出者为 Plan A（`tw_a128_b128`），可在上述蒸馏命令中附带 `--init-from-checkpoint "$CN_R4_BEST_PT" --init-from-catalog "$CN_R4_CATALOG" --lr 7e-4 --epochs 20`（当 `--distill-epistemic-weight > 0` 时脚本会自动解冻 `epistemic_log_std` 在 TW 教师目标上重新校准）。

### 7.3 Step 5C：最终 ONNX v3 导出、复测与发布包核验

```bash
cd "$REPO_DIR"

# 1) 封存 4x6 评测（重点核验 epistemic_std.spearman_with_abs_err >= 0.75）
"$VENV_PY" scripts/train_round3_colab.py eval \
  --catalog "$TW_CATALOG" \
  --checkpoint "$TW_WORK_ROOT/runs/winner_dist4_s45/best.pt" \
  --samples "${FINAL_SAMPLES[@]}" \
  --split-seed 42 \
  --device cuda \
  --amp-dtype bf16 \
  --out "$TW_WORK_ROOT/runs/winner_dist4_s45/eval_sealed.json"

# 2) 导出最终 ONNX v3 候选发布包
"$VENV_PY" scripts/train_round3_colab.py export \
  --catalog "$TW_CATALOG" \
  --checkpoint "$TW_WORK_ROOT/runs/winner_dist4_s45/best.pt" \
  --out-dir "$TW_WORK_ROOT/exports/${WINNER_BUNDLE_ID}" \
  --bundle-id "$WINNER_BUNDLE_ID" \
  --max-onnx-bytes "$WINNER_MAX_BYTES" \
  --eval-report "$TW_WORK_ROOT/runs/winner_dist4_s45/eval_sealed.json"

# 3) 补测导出包单线程 ORT CPU 延迟 + 256x21 最终真实模拟器复核
"$VENV_PY" scripts/train_round3_colab.py eval \
  --catalog "$TW_CATALOG" \
  --checkpoint "$TW_WORK_ROOT/runs/winner_dist4_s45/best.pt" \
  --samples "${FINAL_SAMPLES[@]}" \
  --split-seed 42 \
  --onnx-dir "$TW_WORK_ROOT/exports/${WINNER_BUNDLE_ID}" \
  --out "$TW_WORK_ROOT/runs/winner_dist4_s45/eval_sealed_final.json"

"$VENV_PY" scripts/local_ab_benchmark.py \
  --tw-eval-plan "$TW_WORK_ROOT/plans/tw_eval_plan.json" \
  --catalog "$TW_CATALOG" \
  --sim-profile "$TW_PROFILE" \
  --bundle "winner_dist4=$TW_WORK_ROOT/exports/${WINNER_BUNDLE_ID}" \
  --bundle "phase1_a=$TW_WORK_ROOT/exports/tw_t1_plan_a" \
  --bundle "phase1_b=$TW_WORK_ROOT/exports/tw_t1_plan_b" \
  --include-heuristic \
  --sim-url "$TW_SIM_URL" \
  --out "$TW_WORK_ROOT/ab_bench/ab_benchmark_tw_final.json"

# 4) 发布包 SHA-256 与清单硬检查（严禁独立 cn 词元！）
(cd "$TW_WORK_ROOT/exports/${WINNER_BUNDLE_ID}" && sha256sum -c SHA256SUMS.txt)
"$VENV_PY" - <<'PY'
import json, os, re
from pathlib import Path

bdir = Path(os.environ["TW_WORK_ROOT"]) / "exports" / os.environ["WINNER_BUNDLE_ID"]
manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
fp = json.loads((bdir / "feature_pack.json").read_text(encoding="utf-8"))
assert manifest["format"] == "limingjie_twotower_onnx_v3"
assert manifest["db_version"] == "tw_620030" and fp["db_version"] == "tw_620030"
assert manifest["dimensions"]["max_difficulties"] >= 16
assert float(manifest["validation"]["max_abs_diff"]) < 1e-4
bid = manifest.get("bundle_id", "")
assert bid.startswith("tw") and not re.search(r"(^|[._-])cn([._-]|$)", bid, re.I), f"Illegal TW bundle_id: {bid}"
print("FINAL TW RELEASE BUNDLE VERIFIED:", bid)
PY
```

全部门禁通过后，仅将以下 **7 个轻量化发布文件 + `README.md`** 复制进仓库 `models/${WINNER_BUNDLE_ID}/`（体积 `< 15 MB` 级轻量化发布包）：
`tower_a.onnx`、`tower_b.onnx`、`manifest.json`、`golden_io.json`、`feature_pack.json`、`eval_summary.json`、`SHA256SUMS.txt`、`README.md`。

### 7.4 Step 5D：`LimingjieDesktop` `models/tw-sonet` 集成与实机验收清单

> [!WARNING]
> **切勿只看桌面启动或自检绿灯！** `LimingjieDesktop` 的 `DesktopSelfTest.kt` 允许台服在未打包 TW 模型时跳过 NN 自检直接返回绿灯。正式上线前必须完成以下全部 5 项实机/构建验收：

1. **Gradle 显式注入台服发布包**：
   - 使用 `-PserverRegion=tw -PlimingjieTwNnBundleDir=<path/to/models/${WINNER_BUNDLE_ID}>` 打包，确认产物落地至 `models/tw-sonet/`（`ReleasePackageOptimizer` 会将 ONNX 双塔进一步以 FP16+Cast 压缩至 Plan A `~5.3 MB` / Plan B `~4.3 MB`）。
2. **`bundle_id` 与 `db_version` 地区隔离校验**：
   - 确认 `feature_pack.json["db_version"] == "tw_620030"`、`manifest.json["db_version"] == "tw_620030"`，且目录名与 `manifest.json["bundle_id"]` **绝对不含独立 `cn` 词元**（避免触发 Desktop `(^|[._-])cn([._-]|$)` 拦截）。
3. **核实战斗决策来源显式为 `MODEL`**：
   - 在真实台服 D7–D10 关卡（含 Normal、EX、3F/5F Boss 与 D10 85s 关卡）运行编队搜索，核对桌面诊断日志/UI 中决策来源明确显示 **`MODEL`**（而非台服规则回退），且单次 512 候选推荐延迟 `< 500 ms`。
4. **核实 D1–D6 自动安全回退**：
   - 在 D1–D6 关卡验证 Desktop 因 `catalog.quests[questId]` 未包含 D1–D6 而自动输出「模型未覆盖台服当前关卡或难度，使用台服规则评分」，零报错、零 OOD 预测。
5. **建议随 TW 发版同步合入的 Desktop P1 配套补丁**（不阻塞训练，推荐在发版前落地以消除 D10 余时 +5.9% 换算偏差）：
   - D10 `limitSeconds=85.0` 透传：`LabyrinthRunPlanningContext.kt`、`OfficialRouteSolver.kt`、`ModelGuidedBattleTeamSearcher.kt`（含 `EnhancementEffects(..., valueContext.difficulty)`）、`LabyrinthEntryRecognitionSession.kt`、`BattleIncomeRules.kt`；
   - `BattleOnnxBundle.kt` 将 `max_difficulties >= catalog.maxDifficulty` 收紧为 `>`；
   - `ShadowBattleSample.kt` 与 `LabyrinthShadowBattleRecorder.kt` 放宽 `DB_VERSION_REGEX` 支持 `tw_620030`（并可预放宽 `BUCKET_REGEX` 支持 `boss_[0-9]+f_d[0-9]+`）。

---

## 8. 云端 Agent 自动监督规范、唯一回执、停机红线与 Git 卫生

### 8.1 自主监督 Agent 核心纪律

1. **先锁后跑，同轮冻结**：Stage 0 启动前锁定 `LOCKED_COMMIT = $(git rev-parse HEAD)`；Stage 1 完成后冻结 `catalog_sha256`、`tw_eval_plan.json` 与 `tw_train_plan.json`，同一轮内严禁修改代码、目录或计划。
2. **单机单服，本地高速盘**：每台机器同时最多 1 个 `PCRCalculatorServer` 实例（端口 `18080`）；`$TW_WORK_ROOT` 与 `/tmp/pcr_calc_*` 必须在原生 ext4 SSD，严禁符号链接到网盘 FUSE 或 WSL2 `/mnt/c` NTFS。
3. **阶段推进必须落盘回执**：每完成一个阶段、每完成一次 3 小时采集接力、每次发生异常恢复或触发停机红线，**必须立即原子更新唯一回执 `$TW_WORK_ROOT/status/latest_receipt_tw.json`**，所有对外状态汇报一律直接引用该回执的事实字段。
4. **收尾清理**：每个采集/A/B 阶段结束后立即 `--stop-only` 关闭模拟器并确认无残留 `PCRCalculatorServer` 进程。

### 8.2 唯一机器可读回执格式（`status/latest_receipt_tw.json`）

统一复用本仓已有的原子回执工具 `python -m labyrinth_nn.data.s0_preburn update-receipt` 维护 `$TW_WORK_ROOT/status/latest_receipt_tw.json`（每次调用可写入一组 `--artifact-key` / `--artifact-value`，记录多个指纹时按顺序多次调用即可，每次均原子合并落盘）：

```bash
# 示例：Stage 1 冻结后原子更新唯一回执
"$VENV_PY" -m labyrinth_nn.data.s0_preburn update-receipt \
  --receipt "$TW_RECEIPT" \
  --locked-commit "$LOCKED_COMMIT" \
  --current-stage "stage_1_catalog_and_plans" \
  --stage-name "stage_1_catalog_and_plans" \
  --stage-status "passed" \
  --artifact-key "catalog_sha256" \
  --artifact-value "<actual_catalog_sha256>" \
  --clear-blocker \
  --note "7800X3D+4070TiS: locked tw_620030 D7-D10 catalog and Tier 1 eval/train plans"
```

推荐回执中 `stages` 与 `artifacts` 的标准键名如下（便于跨会话恢复与自动验收）：

```json
{
  "schema_version": 1,
  "updated_at_utc": "2027-01-02T12:00:00+00:00",
  "locked_commit": "<40-char-git-sha>",
  "current_stage": "stage_2_collect_tier1",
  "stages": {
    "stage_0_env_sim_probe": { "status": "passed" },
    "stage_1_catalog_and_plans": { "status": "passed" },
    "stage_2_collect_tier1": { "status": "in_progress" },
    "stage_3_merge_and_train": { "status": "pending" },
    "stage_4_eval_and_ab": { "status": "pending" },
    "stage_5_distill_export_release": { "status": "pending" }
  },
  "artifacts": {
    "hardware_profile": "Ryzen 7 7800X3D (8C/16T) + RTX 4070 Ti Super 16GB",
    "tw_db_sha256": "47e073211d69320d6b25918dc807ac67b753c5b60481a622d2bf9d19ca1a3928",
    "cn_r4_best_pt_sha256": "72d1e324ce160615b088543280eeec25a70e60b238ffe9d575097f0c986930db",
    "sim_server_zip_sha256": "<sha256>",
    "jp_db_version_verified": "10070600",
    "persistent_tar_sha256": "<sha256>",
    "catalog_sha256": "<sha256>",
    "eval_plan_sha256": "<sha256>",
    "train_plan_sha256": "<sha256>",
    "merged_data_fingerprint": "<sha256>",
    "merged_split_digest": "<sha256>",
    "abnormal_recovery_count": "0/3",
    "phase1_winner": "<plan_a|plan_b|plan_c>",
    "ab_t1_report": "<path>",
    "final_bundle_id": "<tw_set_v3_...>",
    "final_bundle_dir": "<path>"
  },
  "blocker": null,
  "notes": []
}
```

### 8.3 立即停机红线（触发任一条即停服、写 `blocker`、上报人工，严禁盲目重试）

1. **前置/模拟器失真红线**：2 个前置文件任一 SHA-256 或字节数不匹配；`verify_tw_jp_db.py` 退出非 0；`probe_simulator --tw-d7-d10` 任意一项失败；或模拟器反复崩溃退出。
2. **离线缓存击穿或恢复超额红线**：离线运行阶段 `/tmp/pcr_calc_server_18080.log` 出现任何 `downloading from` / `download failed` / `cacheunavailable`；或全轮异常恢复计数超过 **3 次**（计划内 `--max-seconds 10800` 接力不计入）。
3. **数据损坏或泄漏红线**：`merge_tw_shards.py` 报告任何分片哈希/行数失配、`plan_index` 缺口、跨 split 的 `parent_state_id` 或 `physical_state_key` 交集 `> 0`、缺失 `difficulty`、或 `tw_sealed` 丢失 `split="sealed"`。
4. **训练数值或公平性红线**：任一训练出现 `NaN` / `Inf` loss/NLL、`--auto-resume` 无法推进，或 Plan A / Plan B / Plan C 产出的 `data_fingerprint` / `split_digest` 不完全一致。
5. **评测与 A/B 退化红线**：封存集全局 AUROC `< 0.960`（Tier 1）/ `< 0.975`（Tier 2）、全局或 D10 ECE-15 `> 0.030`、遮蔽金币 ΔNLL `> +0.005`、Phase 2 蒸馏后 `epistemic` Spearman `< 0.75`，或模型在 256×21 A/B 中劣于启发式基线。
6. **ONNX 导出与地区合规红线**：双塔串联 `max_abs_diff >= 1e-4`、超出 `--max-onnx-bytes`（Plan B/C `10,000,000 B`；Plan A `11,000,000 B`）、单线程 CPU 512 候选 `p95 >= 100 ms`、`db_version != "tw_620030"`，或 `bundle_id` 含独立 `cn` 词元。

### 8.4 Git 仓库卫生约束

- **严禁入库 Git**：`*.db`、`*.sqlite*`、`*.jsonl`、`*.jsonl.gz`、`*.parquet`、`*.pt`、`*.pth`、`*.tar`、`*.zip`、未验收临时 `*.onnx`、采集/训练日志与 `$TW_WORK_ROOT` 下的全部工作目录。
- **允许入库 Git**：代码/配置/脚本/文档变更，以及**通过全部 Stage 4/5 硬门禁**后的最终轻量化发布包 `models/<tw_bundle_id>/`（仅含 `tower_a.onnx`、`tower_b.onnx`、`manifest.json`、`golden_io.json`、`feature_pack.json`、`eval_summary.json`、`SHA256SUMS.txt`、`README.md`）。
- **提交前强制检查**：每次提交前必须执行 `git status --short` 核对暂存文件清单，严禁在未经用户明确授权时执行 `git push`。
