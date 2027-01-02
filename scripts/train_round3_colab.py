"""Round 3 Colab A100/H100/L4 Training, Diagnostic Ablation, Teacher Distillation & ONNX v3 Export Suite.

Audit-hardened guarantees (P0/P1/P2 fixes verified):
  - P0 S4 Frozen Test Protection: automatically verifies s4_input_lock.json and recovers exact S4 folds
    via build_s2_holdout_registry, mapping test -> sealed and quarantining the ENTIRE canonical parent_state_id
    across ALL input sources (S4 + R2/R2b + Stage 3A + Stage 3A-N + Stage 3B).
  - Manifest-verified Round 3 loading: Stage 3A/3A-N directories are loaded strictly from verified manifests
    (SHA-256 + row count), rejecting partial uploads or corrupted shards.
  - Canonical parent recomputation & split-precedence deduplication (sealed > val_calib > val_select > train).
  - Full split/data/catalog provenance verification on auto-resume AND teacher soft-target distillation,
    plus atomic temporary-sibling checkpoint replacement on Drive.
  - persistent_workers=False so set_epoch() updates augmentation RNGs every epoch cleanly.
  - Per-bucket affine calibration across ALL 7 buckets including 'unknown_normal', and full eval_summary.json export.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import inspect
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from labyrinth_nn.active_mining.identity import build_s2_holdout_registry, sha256_file, write_json_atomic
from labyrinth_nn.catalog.schema import FeatureCatalog
from labyrinth_nn.data.dataset import build_vocab_maps, collate_battle_batch, featurize_sample
from labyrinth_nn.data.sample_schema import BattleSample, OUTCOME_WIN
from labyrinth_nn.models.critic import CriticConfig, TwoTowerBattleCritic, TwoTowerEnsemble
from labyrinth_nn.train.losses import (
    apply_bucket_calibration,
    batch_to_device,
    compute_critic_loss,
    fit_bucket_calibration,
    fit_temperature,
)
from labyrinth_nn.train.metrics import EVAL_BUCKETS, evaluate_by_difficulty, evaluate_predictions

ALL_BUCKETS = ("normal", "unknown_normal", "other_ex", "robot_ex", "special_dual_ex", "boss_3f_d5", "boss_5f_d5")
SPLIT_RANK = {"train": 0, "val": 1, "val_select": 2, "val_calib": 3, "sealed": 4}
KNOWN_STAGE_MANIFESTS = (
    "stage3a.manifest.json",
    "stage3an.manifest.json",
    "stage3b.manifest.json",
    "relabel_3a.manifest.json",
    "relabel_3an.manifest.json",
    "explore_set.manifest.json",
    "new_units.manifest.json",
    "s4_eval.manifest.json",
    "tw_base_t1.manifest.json",
    "tw_base_t2.manifest.json",
    "tw_new_units_t1.manifest.json",
    "tw_new_units_t2.manifest.json",
    "tw_hard_t2.manifest.json",
    "tw_sealed.manifest.json",
)
AREA_ROLLOUT_ROUNDS = frozenset({"r3an", "r4_set_3an"})
CONTRAST_GROUP_ROUNDS = frozenset({
    "r3a", "r3b", "r4_set_3a", "r4_set_explore", "r4_set_new_units",
    "tw_base_t1", "tw_base_t2", "tw_new_units_t1", "tw_new_units_t2", "tw_hard_t2",
})
ENTITY_EMBEDDING_SPECS = (
    ("tower_a.unit_emb.weight", "unit_to_idx", "unit"),
    ("tower_a.enemy_emb.weight", "enemy_to_idx", "enemy"),
    ("tower_a.quest_emb.weight", "quest_to_idx", "quest"),
    ("tower_a.relic_emb.weight", "relic_to_idx", "relic"),
)
DIFF_EMB_KEY = "tower_a.diff_emb.weight"
DIFF_EMB_WARM_START_NOISE_STD = 0.01
DIFF_EMB_WARM_START_SEED = 20270102
STANDALONE_CN_TOKEN_RE = re.compile(r"(^|[._-])cn([._-]|$)", re.IGNORECASE)

PRESETS: dict[str, dict[str, Any]] = {
    "diag_old_loss": {
        "ablation_mode": "r3_diag_old_loss",
        "d_model": 128, "n_heads": 4, "n_context_layers": 2,
        "d_team": 128, "n_team_heads": 4, "n_team_layers": 2,
        "n_relic_queries": 4, "dropout": 0.10,
        "use_cross_rerank": True, "use_state_value_head": True,
        "use_relic_static_feats": False, "use_v3_heads": False,
        "damage_loss_mode": "masked_nll", "damage_loss_weight": 0.25,
        "time_loss_weight": 0.25, "affinity_loss_weight": 0.10,
        "ranking_loss_weight": 0.40, "state_value_loss_weight": 0.25,
        "lr": 1.0e-3, "weight_decay": 1.0e-2, "lr_schedule": "cosine", "warmup_ratio": 0.05,
        "grad_clip_norm": 1.0, "epochs": 14, "batch_size": 512,
    },
    "diag_v3_loss": {
        "ablation_mode": "r3_diag_v3_loss",
        "d_model": 128, "n_heads": 4, "n_context_layers": 2,
        "d_team": 128, "n_team_heads": 4, "n_team_layers": 2,
        "n_relic_queries": 8, "dropout": 0.10,
        "use_cross_rerank": True, "use_state_value_head": True,
        "use_relic_static_feats": True, "use_v3_heads": True,
        "damage_loss_mode": "masked_nll", "damage_loss_weight": 0.25,
        "time_loss_weight": 0.50, "time_nll_weight": 0.08,
        "expected_income_loss_weight": 0.60,
        "affinity_loss_weight": 0.10, "speed_affinity_loss_weight": 0.15,
        "ranking_loss_weight": 0.50, "speed_ranking_loss_weight": 0.80, "speed_ranking_min_diff": 0.04,
        "cluster_win_loss_weight": 0.40,
        "state_value_loss_weight": 0.25, "state_value_rem_time_loss_weight": 0.25,
        "lr": 1.0e-3, "weight_decay": 1.5e-2, "lr_schedule": "cosine", "warmup_ratio": 0.05,
        "grad_clip_norm": 1.0, "epochs": 16, "batch_size": 512,
    },
    "student_a192_b128": {
        "ablation_mode": "r3_student_a192_b128",
        "d_model": 192, "n_heads": 6, "n_context_layers": 3,
        "d_team": 128, "n_team_heads": 4, "n_team_layers": 2,
        "n_relic_queries": 8, "dropout": 0.10,
        "use_cross_rerank": True, "use_state_value_head": True,
        "use_relic_static_feats": True, "use_v3_heads": True,
        "damage_loss_mode": "masked_nll", "damage_loss_weight": 0.25,
        "time_loss_weight": 0.50, "time_nll_weight": 0.08,
        "expected_income_loss_weight": 0.60,
        "affinity_loss_weight": 0.10, "speed_affinity_loss_weight": 0.15,
        "ranking_loss_weight": 0.50, "speed_ranking_loss_weight": 0.80, "speed_ranking_min_diff": 0.04,
        "cluster_win_loss_weight": 0.40,
        "state_value_loss_weight": 0.25, "state_value_rem_time_loss_weight": 0.25,
        "lr": 8.0e-4, "weight_decay": 2.0e-2, "lr_schedule": "cosine", "warmup_ratio": 0.05,
        "grad_clip_norm": 1.0, "epochs": 18, "batch_size": 512,
    },
    "student_a256_b192": {
        "ablation_mode": "r3_student_a256_b192",
        "d_model": 256, "n_heads": 8, "n_context_layers": 4,
        "d_team": 192, "n_team_heads": 6, "n_team_layers": 2,
        "n_relic_queries": 8, "dropout": 0.12,
        "use_cross_rerank": True, "use_state_value_head": True,
        "use_relic_static_feats": True, "use_v3_heads": True,
        "damage_loss_mode": "masked_nll", "damage_loss_weight": 0.25,
        "time_loss_weight": 0.50, "time_nll_weight": 0.08,
        "expected_income_loss_weight": 0.60,
        "affinity_loss_weight": 0.10, "speed_affinity_loss_weight": 0.15,
        "ranking_loss_weight": 0.50, "speed_ranking_loss_weight": 0.80, "speed_ranking_min_diff": 0.04,
        "cluster_win_loss_weight": 0.40,
        "state_value_loss_weight": 0.25, "state_value_rem_time_loss_weight": 0.25,
        "lr": 6.0e-4, "weight_decay": 2.0e-2, "lr_schedule": "cosine", "warmup_ratio": 0.05,
        "grad_clip_norm": 1.0, "epochs": 18, "batch_size": 512,
    },
    "teacher_a256_b256": {
        "ablation_mode": "r3_teacher_a256_b256",
        "d_model": 256, "n_heads": 8, "n_context_layers": 4,
        "d_team": 256, "n_team_heads": 8, "n_team_layers": 3,
        "n_relic_queries": 8, "dropout": 0.12,
        "use_cross_rerank": True, "use_state_value_head": True,
        "use_relic_static_feats": True, "use_v3_heads": True,
        "damage_loss_mode": "masked_nll", "damage_loss_weight": 0.25,
        "time_loss_weight": 0.50, "time_nll_weight": 0.08,
        "expected_income_loss_weight": 0.60,
        "affinity_loss_weight": 0.10, "speed_affinity_loss_weight": 0.15,
        "ranking_loss_weight": 0.50, "speed_ranking_loss_weight": 0.80, "speed_ranking_min_diff": 0.04,
        "cluster_win_loss_weight": 0.40,
        "state_value_loss_weight": 0.25, "state_value_rem_time_loss_weight": 0.25,
        "lr": 5.0e-4, "weight_decay": 2.5e-2, "lr_schedule": "cosine", "warmup_ratio": 0.06,
        "grad_clip_norm": 1.0, "epochs": 20, "batch_size": 512,
    },
    "teacher_a320_b256": {
        "ablation_mode": "r3_teacher_a320_b256",
        "d_model": 320, "n_heads": 8, "n_context_layers": 4,
        "d_team": 256, "n_team_heads": 8, "n_team_layers": 3,
        "n_relic_queries": 8, "dropout": 0.15,
        "use_cross_rerank": True, "use_state_value_head": True,
        "use_relic_static_feats": True, "use_v3_heads": True,
        "damage_loss_mode": "masked_nll", "damage_loss_weight": 0.25,
        "time_loss_weight": 0.55, "time_nll_weight": 0.10,
        "expected_income_loss_weight": 0.70,
        "affinity_loss_weight": 0.10, "speed_affinity_loss_weight": 0.15,
        "ranking_loss_weight": 0.55, "speed_ranking_loss_weight": 0.90, "speed_ranking_min_diff": 0.04,
        "cluster_win_loss_weight": 0.45,
        "state_value_loss_weight": 0.25, "state_value_rem_time_loss_weight": 0.25,
        "lr": 4.5e-4, "weight_decay": 3.0e-2, "lr_schedule": "cosine", "warmup_ratio": 0.06,
        "grad_clip_norm": 1.0, "epochs": 20, "batch_size": 512,
    },
    "tw_a128_b128": {
        "ablation_mode": "tw_set_a128_b128",
        "d_model": 128, "n_heads": 4, "n_context_layers": 2,
        "d_team": 128, "n_team_heads": 4, "n_team_layers": 2,
        "max_difficulties": 16,
        "n_relic_queries": 8, "dropout": 0.10,
        "use_cross_rerank": True, "use_state_value_head": True,
        "use_relic_static_feats": True, "use_v3_heads": True,
        "damage_loss_mode": "masked_nll", "damage_loss_weight": 0.25,
        "time_loss_weight": 0.50, "time_nll_weight": 0.08,
        "expected_income_loss_weight": 0.60,
        "affinity_loss_weight": 0.10, "speed_affinity_loss_weight": 0.15,
        "ranking_loss_weight": 0.50, "speed_ranking_loss_weight": 0.80, "speed_ranking_min_diff": 0.04,
        "cluster_win_loss_weight": 0.40,
        "state_value_loss_weight": 0.25, "state_value_rem_time_loss_weight": 0.25,
        "lr": 7.0e-4, "weight_decay": 1.5e-2, "lr_schedule": "cosine", "warmup_ratio": 0.06,
        "grad_clip_norm": 1.0, "epochs": 18, "batch_size": 512,
    },
    "tw_a96_b128": {
        "ablation_mode": "tw_set_a96_b128",
        "d_model": 96, "n_heads": 4, "n_context_layers": 2,
        "d_team": 128, "n_team_heads": 4, "n_team_layers": 2,
        "max_difficulties": 16,
        "n_relic_queries": 8, "dropout": 0.10,
        "use_cross_rerank": True, "use_state_value_head": True,
        "use_relic_static_feats": True, "use_v3_heads": True,
        "damage_loss_mode": "masked_nll", "damage_loss_weight": 0.25,
        "time_loss_weight": 0.50, "time_nll_weight": 0.08,
        "expected_income_loss_weight": 0.60,
        "affinity_loss_weight": 0.10, "speed_affinity_loss_weight": 0.15,
        "ranking_loss_weight": 0.50, "speed_ranking_loss_weight": 0.80, "speed_ranking_min_diff": 0.04,
        "cluster_win_loss_weight": 0.40,
        "state_value_loss_weight": 0.25, "state_value_rem_time_loss_weight": 0.25,
        "lr": 1.0e-3, "weight_decay": 1.5e-2, "lr_schedule": "cosine", "warmup_ratio": 0.05,
        "grad_clip_norm": 1.0, "epochs": 24, "batch_size": 512,
    },
    "tw_a112_b112": {
        "ablation_mode": "tw_set_a112_b112",
        "d_model": 112, "n_heads": 4, "n_context_layers": 2,
        "d_team": 112, "n_team_heads": 4, "n_team_layers": 2,
        "max_difficulties": 16,
        "n_relic_queries": 8, "dropout": 0.10,
        "use_cross_rerank": True, "use_state_value_head": True,
        "use_relic_static_feats": True, "use_v3_heads": True,
        "damage_loss_mode": "masked_nll", "damage_loss_weight": 0.25,
        "time_loss_weight": 0.50, "time_nll_weight": 0.08,
        "expected_income_loss_weight": 0.60,
        "affinity_loss_weight": 0.10, "speed_affinity_loss_weight": 0.15,
        "ranking_loss_weight": 0.50, "speed_ranking_loss_weight": 0.80, "speed_ranking_min_diff": 0.04,
        "cluster_win_loss_weight": 0.40,
        "state_value_loss_weight": 0.25, "state_value_rem_time_loss_weight": 0.25,
        "lr": 1.0e-3, "weight_decay": 1.5e-2, "lr_schedule": "cosine", "warmup_ratio": 0.05,
        "grad_clip_norm": 1.0, "epochs": 24, "batch_size": 512,
    },
}


def _is_tw_row(row: dict[str, Any]) -> bool:
    for key in ("db_version", "round_id", "stage"):
        val = str(row.get(key) or "").strip().lower()
        if val.startswith("tw"):
            return True
    return False


def _extract_row_difficulty(row: dict[str, Any]) -> int:
    raw_diff = row.get("difficulty")
    if _is_tw_row(row):
        if raw_diff is None or int(raw_diff) <= 0:
            raise ValueError(
                f"TW sample {row.get('sample_id', '<unknown>')} is missing a valid positive 'difficulty': {raw_diff!r}"
            )
        return int(raw_diff)
    return 5 if raw_diff is None else int(raw_diff)


def _normalize_sim_mode(value: str | None) -> str:
    val = str(value or "").strip().lower()
    if val in ("pure_set", "set"):
        return "set"
    return val


def compute_parent_state_id(row: dict[str, Any]) -> str:
    """Always recompute canonical wave-free physical parent ID from row content (rejecting forged aliases)."""
    difficulty = _extract_row_difficulty(row)
    payload = {
        "area": int(row.get("area", 0)),
        "difficulty": difficulty,
        "owned": sorted(int(u) for u in row.get("owned_unit_ids", ())),
        "relics": sorted(int(r) for r in row.get("relic_ids", ())),
        "gold": None if row.get("alpha_rupee") is None else int(row["alpha_rupee"]),
        "revive": bool(row.get("revive_available", False)),
    }
    computed = "ps_" + hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]
    stored = row.get("parent_state_id")
    if stored and str(stored) != computed:
        raise ValueError(f"Stored parent_state_id {stored} disagrees with canonical content {computed}")
    return computed


def _atomic_torch_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _normalize_explicit_split(value: str | None) -> str | None:
    if value is None:
        return None
    val = str(value).strip().lower()
    if not val:
        return None
    if val == "test":
        return "sealed"
    if val in SPLIT_RANK:
        return val
    raise ValueError(f"Unknown explicit split label: {value!r}")


def _iter_s4_locked_rows(s4_dir: Path):
    """P0 fix: verify s4_input_lock.json and recover exact frozen S4 folds (test -> sealed)."""
    lock_path = s4_dir / "s4_input_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    s2_samples: list[BattleSample] = []
    s3_samples: list[BattleSample] = []
    raw_by_sid: dict[str, dict[str, Any]] = {}
    shard_hashes: list[tuple[str, str]] = []

    for shard in lock["ordered_shards"]:
        fp = s4_dir / shard["archive_name"]
        data = fp.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha != shard["sha256"]:
            raise ValueError(f"S4 frozen shard SHA-256 mismatch: {fp}")
        shard_hashes.append((shard["archive_name"], sha))
        rows = []
        for line in data.splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            raw_runs = raw.pop("runs", None) or []
            raw["n_runs"] = len(raw_runs) if raw_runs else sum(raw.get("outcome_counts") or [0])
            wt = [float(r["rem_time_ratio"]) for r in raw_runs if int(r.get("outcome_class", -1)) == 0]
            if len(wt) >= 2:
                raw["win_rem_time_std"] = float(np.std(wt))
            bs = BattleSample.from_dict(raw)
            rows.append(bs)
            raw_by_sid[bs.sample_id] = raw
        if len(rows) != int(shard["rows"]):
            raise ValueError(f"S4 frozen shard row count mismatch: {fp}")
        (s2_samples if shard["source"] == "s2" else s3_samples).extend(rows)

    registry, folds = build_s2_holdout_registry(
        s2_samples, catalog_sha256=lock["catalog_sha256"], expected_split_sha256=lock["s2_split_sha256"]
    )
    if len(s2_samples) != int(lock["s2_rows"]) or len(s2_samples) + len(s3_samples) != int(lock["total_rows"]):
        raise ValueError("S4 source row totals differ from s4_input_lock.json")
    folds["train"].extend(sorted(s3_samples, key=lambda s: (s.sample_id, s.physical_state_key())))
    counts = {k: len(v) for k, v in folds.items()}
    if counts != lock["folds"]:
        raise ValueError(f"Reconstructed S4 folds {counts} differ from lock {lock['folds']}")

    fold_map = {"train": "train", "val_select": "val_select", "val_calib": "val_calib", "test": "sealed"}
    out_rows = []
    for fname, samples in folds.items():
        mapped = fold_map[fname]
        for s in samples:
            raw = dict(raw_by_sid[s.sample_id])
            raw["split"] = mapped
            out_rows.append(raw)
    print(f"[s4-lock] Verified {lock_path.name}: {counts} (test={counts['test']} -> sealed quarantine)")
    return out_rows, shard_hashes


def _iter_verified_source_rows(
    paths: list[Path],
    *,
    expected_catalog_sha256: str | None = None,
    expected_db_version: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Loads all input sources with manifest/lock verification and returns (rows, data_fingerprint)."""
    all_rows: list[dict[str, Any]] = []
    fingerprints: list[tuple[str, str]] = []
    seen_meta: dict[str, tuple[str, str]] = {}

    def _check_manifest_meta(mp: Path, manifest: dict[str, Any]) -> None:
        checks = (
            ("db_version", str(manifest.get("db_version") or "").strip(), expected_db_version),
            ("catalog_sha256", str(manifest.get("catalog_sha256") or "").strip(), expected_catalog_sha256),
            ("sim_mode", _normalize_sim_mode(manifest.get("sim_mode")), None),
        )
        for field, val, expected in checks:
            if not val:
                continue
            if expected and val != expected:
                raise ValueError(f"Manifest {mp} {field} ({val}) disagrees with expected ({expected})")
            prev = seen_meta.get(field)
            if prev is not None and prev[0] != val:
                raise ValueError(
                    f"Manifest {field} mismatch across stages: {prev[1]} has {prev[0]!r} vs {mp.name} has {val!r}"
                )
            seen_meta[field] = (val, mp.name)

    for p in sorted(paths, key=lambda item: str(item)):
        if p.is_dir():
            if (p / "s4_input_lock.json").is_file():
                s4_rows, s4_fp = _iter_s4_locked_rows(p)
                all_rows.extend(s4_rows)
                fingerprints.extend(s4_fp)
                continue
            r3_manifests = sorted(
                (p / n for n in KNOWN_STAGE_MANIFESTS if (p / n).is_file()),
                key=lambda mp: mp.name,
            )
            if r3_manifests:
                for mp in r3_manifests:
                    m = json.loads(mp.read_text(encoding="utf-8"))
                    _check_manifest_meta(mp, m)
                    for sname, smeta in sorted(m.get("shards", {}).items()):
                        fp = p / sname
                        if not fp.is_file():
                            raise FileNotFoundError(f"Manifest-listed Round 3 shard missing: {fp}")
                        sha = sha256_file(fp)
                        if sha != smeta["sha256"]:
                            raise ValueError(f"Round 3 shard SHA-256 mismatch: {fp}")
                        fingerprints.append((sname, sha))
                        cnt = 0
                        opener = gzip.open if fp.suffix == ".gz" else open
                        with opener(fp, "rt", encoding="utf-8") as fh:
                            for line in fh:
                                if line.strip():
                                    all_rows.append(json.loads(line))
                                    cnt += 1
                        if cnt != int(smeta["rows"]):
                            raise ValueError(f"Round 3 shard row count mismatch: {fp}")
                continue
            files = sorted(
                list(p.glob("*.jsonl")) + list(p.glob("*.jsonl.gz")),
                key=lambda fp: fp.name,
            )
        else:
            if (p.parent / "s4_input_lock.json").is_file():
                raise ValueError(
                    f"Cannot load S4 shard {p} as a standalone --samples input. "
                    f"Pass its directory {p.parent} containing s4_input_lock.json."
                )
            files = [p]

        for fp in files:
            sha = sha256_file(fp)
            fingerprints.append((fp.name, sha))
            opener = gzip.open if fp.suffix == ".gz" else open
            with opener(fp, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        all_rows.append(json.loads(line))

    fp_hash = hashlib.sha256(json.dumps(sorted(fingerprints), separators=(",", ":")).encode("utf-8")).hexdigest()
    return all_rows, fp_hash


def load_round3_records(
    paths: list[Path],
    *,
    expected_catalog_sha256: str | None = None,
    expected_db_version: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Loads verified rows, recomputes canonical parent_state_id, and deduplicates with split precedence."""
    raw_rows, data_fp = _iter_verified_source_rows(
        paths,
        expected_catalog_sha256=expected_catalog_sha256,
        expected_db_version=expected_db_version,
    )
    by_sid: dict[str, dict[str, Any]] = {}

    for raw in raw_rows:
        sid = str(raw["sample_id"])
        counts = raw.get("outcome_counts") or [0, 0, 0]
        if sum(counts) <= 0:
            continue
        difficulty = _extract_row_difficulty(raw)
        pid = compute_parent_state_id(raw)
        exp_split = _normalize_explicit_split(raw.get("split"))
        round_id = str(raw.get("round_id") or raw.get("stage") or "")

        runs = raw.get("runs") or []
        n_runs = int(raw.get("n_runs") or (len(runs) if runs else sum(counts)))
        time_std = raw.get("win_rem_time_std")
        if time_std is None and runs:
            wt = [float(r["rem_time_ratio"]) for r in runs if int(r.get("outcome_class", -1)) == 0]
            if len(wt) >= 2:
                time_std = float(np.std(wt))

        probs_est = raw.get("outcome_probs_exact") or raw.get("outcome_probs_estimated")
        if probs_est is not None:
            p_clean = [max(0.0, min(1.0, float(x))) for x in probs_est]
            ps = sum(p_clean)
            probs_est = [x / ps for x in p_clean] if ps > 0 else [0.0, 0.0, 1.0]

        rec = {
            "sample": BattleSample(
                sample_id=sid,
                round_id=round_id,
                source=str(raw.get("source", "sim")),
                db_version=str(raw.get("db_version", "")),
                quest_id=int(raw["quest_id"]),
                canonical_wave_sig=str(raw.get("canonical_wave_sig", "")),
                bucket=str(raw["bucket"]),
                area=int(raw["area"]),
                difficulty=difficulty,
                guild_id=int(raw.get("guild_id", 0)),
                team_unit_ids=[int(u) for u in raw["team_unit_ids"]],
                owned_unit_ids=[int(u) for u in raw["owned_unit_ids"]],
                owned_unit_count=int(raw.get("owned_unit_count", len(raw["owned_unit_ids"]))),
                owned_role_counts=[int(x) for x in raw.get("owned_role_counts", [0] * 8)],
                owned_talent_counts=[int(x) for x in raw.get("owned_talent_counts", [0] * 5)],
                relic_ids=[int(r) for r in raw.get("relic_ids", ())],
                mark_stacks=[int(x) for x in raw.get("mark_stacks", [0] * 5)],
                alpha_rupee=None if raw.get("alpha_rupee") is None else int(raw["alpha_rupee"]),
                revive_available=bool(raw.get("revive_available", False)),
                runs=[],
                outcome_counts=[int(x) for x in counts],
                mean_damage_ratio=float(raw.get("mean_damage_ratio", 0.0)),
                mean_win_rem_time=None if raw.get("mean_win_rem_time") is None else float(raw["mean_win_rem_time"]),
                context_id=str(raw.get("context_id") or ""),
            ),
            "parent_state_id": pid,
            "explicit_split": exp_split,
            "n_runs": max(1, n_runs),
            "win_rem_time_std": None if time_std is None else float(time_std),
            "cluster_win_probs": raw.get("cluster_win_probs"),
            "outcome_probs_exact": probs_est,
            "policy_state_value_win": raw.get("policy_state_value_win"),
            "policy_state_value_rem_time": raw.get("policy_state_value_rem_time"),
            "plan_index": None if raw.get("plan_index") is None else int(raw["plan_index"]),
            "team_index": None if raw.get("team_index") is None else int(raw["team_index"]),
        }
        prev = by_sid.get(sid)
        if prev is not None:
            if prev["parent_state_id"] != pid:
                raise ValueError(f"Conflicting duplicate sample_id {sid} with different parent states")
            # Merge with strict split precedence (sealed > val_calib > val_select > val > train)
            old_sp, new_sp = prev["explicit_split"], exp_split
            if old_sp and new_sp and old_sp != new_sp and "sealed" not in (old_sp, new_sp):
                raise ValueError(f"Conflicting split assignments for duplicate sample_id {sid}: {old_sp} vs {new_sp}")
            if new_sp is not None and (old_sp is None or SPLIT_RANK[new_sp] > SPLIT_RANK[old_sp]):
                prev["explicit_split"] = new_sp
        else:
            by_sid[sid] = rec
    ordered = sorted(
        by_sid.values(),
        key=lambda r: (
            r["sample"].round_id,
            r["plan_index"] is None,
            r["plan_index"] if r["plan_index"] is not None else 0,
            r["team_index"] is None,
            r["team_index"] if r["team_index"] is not None else 0,
            r["sample"].sample_id,
        ),
    )
    return ordered, data_fp


def split_by_parent_state(
    records: list[dict[str, Any]],
    *,
    val_select_ratio: float = 0.06,
    val_calib_ratio: float = 0.06,
    seed: int = 42,
) -> tuple[dict[str, list[dict[str, Any]]], str]:
    """Strict zero-leakage split by canonical parent_state_id across all sources with sealed precedence."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    explicit_assignment: dict[str, str] = {}
    for rec in records:
        pid = rec["parent_state_id"]
        groups[pid].append(rec)
        exp = _normalize_explicit_split(rec.get("explicit_split"))
        if exp is not None:
            prev = explicit_assignment.get(pid)
            if prev is None:
                explicit_assignment[pid] = exp
            elif prev != exp:
                if "sealed" in (prev, exp):
                    explicit_assignment[pid] = "sealed"
                elif {prev, exp} == {"val_select", "val_calib"}:
                    raise ValueError(f"Conflicting frozen validation folds for parent {pid}: {prev} vs {exp}")
                elif SPLIT_RANK[exp] > SPLIT_RANK[prev]:
                    explicit_assignment[pid] = exp

    out: dict[str, list[dict[str, Any]]] = {"train": [], "val_select": [], "val_calib": [], "sealed": []}
    unassigned_pids: list[str] = []
    explicit_val_pids: list[str] = []
    for pid in sorted(groups):
        exp = explicit_assignment.get(pid)
        if exp == "sealed":
            out["sealed"].extend(groups[pid])
        elif exp == "val_select":
            out["val_select"].extend(groups[pid])
        elif exp == "val_calib":
            out["val_calib"].extend(groups[pid])
        elif exp == "val":
            explicit_val_pids.append(pid)
        elif exp == "train":
            out["train"].extend(groups[pid])
        else:
            unassigned_pids.append(pid)

    def hash_key(pid: str) -> str:
        return hashlib.sha256(f"{seed}|{pid}".encode("utf-8")).hexdigest()

    explicit_val_pids.sort(key=hash_key)
    half = len(explicit_val_pids) // 2
    for pid in explicit_val_pids[:half]:
        out["val_select"].extend(groups[pid])
    for pid in explicit_val_pids[half:]:
        out["val_calib"].extend(groups[pid])

    unassigned_pids.sort(key=hash_key)
    n = len(unassigned_pids)
    n_sel = int(round(n * val_select_ratio))
    n_cal = int(round(n * val_calib_ratio))
    if n >= 4:
        if val_select_ratio > 0 and n_sel == 0:
            n_sel = 1
        if val_calib_ratio > 0 and n_cal == 0:
            n_cal = 1
    for pid in unassigned_pids[:n_sel]:
        out["val_select"].extend(groups[pid])
    for pid in unassigned_pids[n_sel : n_sel + n_cal]:
        out["val_calib"].extend(groups[pid])
    for pid in unassigned_pids[n_sel + n_cal :]:
        out["train"].extend(groups[pid])

    # Hard canonical-parent disjointness verification
    pid_sets = {k: {r["parent_state_id"] for r in v} for k, v in out.items()}
    for a in pid_sets:
        for b in pid_sets:
            if a < b and (pid_sets[a] & pid_sets[b]):
                raise RuntimeError(f"Parent leakage between {a} and {b}")

    digest_payload = {
        k: sorted(r["sample"].sample_id if r.get("sample") is not None else r["parent_state_id"] for r in v)
        for k, v in sorted(out.items())
    }
    split_digest = hashlib.sha256(json.dumps(digest_payload, separators=(",", ":")).encode("utf-8")).hexdigest()
    return out, split_digest


class Round3Dataset:
    def __init__(
        self,
        catalog: FeatureCatalog,
        records: list[dict[str, Any]],
        config: CriticConfig,
        *,
        training: bool = False,
        seed: int = 42,
        teacher_map: dict[str, dict[str, Any]] | None = None,
    ):
        self.catalog = catalog
        self.records = records
        self.config = config
        self.maps = build_vocab_maps(catalog)
        self.training = training
        self.seed = seed
        self.epoch = 0
        self.teacher_map = teacher_map or {}

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        sample: BattleSample = rec["sample"]
        rng = random.Random(f"{self.seed}|{self.epoch}|{idx}") if self.training else None
        row = featurize_sample(
            self.catalog, sample, **self.maps,
            roster_max_len=self.config.roster_max_len,
            relic_max_len=self.config.relic_max_len,
            training=self.training,
            unit_id_dropout=self.config.unit_id_dropout if self.training else 0.0,
            relic_id_mask_prob=self.config.relic_id_mask_prob if self.training else 0.0,
            relic_stack_noise_prob=self.config.relic_stack_noise_prob if self.training else 0.0,
            gold_mask_prob=self.config.gold_mask_prob if self.training else 0.0,
            rng=rng,
        )
        if rec.get("outcome_probs_exact") is not None:
            row["outcome_probs_target"] = [float(x) for x in rec["outcome_probs_exact"]]
        # Explicit reliability weight: cap area rollouts at 1.5 and multi-seed single quests at [0.7, 2.0]
        if sample.round_id in AREA_ROLLOUT_ROUNDS:
            row["sample_reliability_weight"] = 1.5
        else:
            n_runs = rec.get("n_runs", 1)
            row["sample_reliability_weight"] = float(min(2.0, max(0.7, math.sqrt(n_runs / 2.0))))
        if rec.get("win_rem_time_std") is not None:
            row["win_rem_time_std_target"] = float(rec["win_rem_time_std"])
            row["has_time_std_target"] = True
        if rec.get("cluster_win_probs") is not None:
            row["cluster_win_target"] = [float(x) for x in rec["cluster_win_probs"]]
            row["has_cluster_win_target"] = True
        if rec.get("policy_state_value_win") is not None:
            row["state_value_target"] = float(rec["policy_state_value_win"])
            row["has_state_value_target"] = True
        if rec.get("policy_state_value_rem_time") is not None:
            row["state_value_rem_time_target"] = float(rec["policy_state_value_rem_time"])
            row["has_state_value_rem_time_target"] = True
        t_soft = self.teacher_map.get(sample.sample_id)
        if t_soft is not None:
            row["teacher_outcome_probs"] = [float(x) for x in t_soft["outcome_probs"]]
            row["teacher_win_rem_time"] = float(t_soft["win_rem_time"])
            row["teacher_p_win_std"] = float(t_soft["p_win_std"])
            row["has_teacher_target"] = True
            if "cluster_win_probs" in t_soft and t_soft["cluster_win_probs"] is not None:
                row["teacher_cluster_win_probs"] = [float(x) for x in t_soft["cluster_win_probs"]]
                row["has_teacher_cluster_target"] = True
        return row


class ContextGroupedBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        records: list[dict[str, Any]],
        batch_size: int,
        *,
        seed: int = 42,
        r3a_upsample: int = 2,
        r3an_upsample: int = 8,
    ):
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        groups: dict[str, list[int]] = defaultdict(list)
        singles: list[int] = []
        for idx, rec in enumerate(records):
            cid = rec["sample"].context_id
            if cid:
                groups[cid].append(idx)
            else:
                singles.append(idx)
        self.units: list[list[int]] = []
        for cid, idxs in groups.items():
            rd = records[idxs[0]]["sample"].round_id
            rep = r3an_upsample if rd in AREA_ROLLOUT_ROUNDS else (r3a_upsample if rd in CONTRAST_GROUP_ROUNDS else 1)
            for _ in range(rep):
                self.units.append(idxs)
        for i in range(0, len(singles), 8):
            self.units.append(singles[i : i + 8])

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 1009)
        order = list(self.units)
        rng.shuffle(order)
        batch: list[int] = []
        for grp in order:
            if batch and len(batch) + len(grp) > self.batch_size:
                yield batch
                batch = []
            batch.extend(grp)
        if batch:
            yield batch

    def __len__(self) -> int:
        total = sum(len(g) for g in self.units)
        return max(1, (total + self.batch_size - 1) // self.batch_size)


@torch.no_grad()
def evaluate_utility_metrics(
    model: TwoTowerBattleCritic,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    *,
    catalog: FeatureCatalog | None = None,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    by_ctx: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    total_ce = 0.0
    total_n = 0
    time_abs_errs = []
    time_in_90pi = []
    miyako_abs_errs = []
    quests = catalog.quests if catalog is not None else {}
    try:
        for raw in loader:
            batch = batch_to_device(raw, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(batch)
            logits = out["outcome_logits"].float()
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            tgt = batch["outcome_probs_target"].float().cpu().numpy()
            ce = -(batch["outcome_probs_target"].float() * torch.log_softmax(logits, dim=-1)).sum().item()
            total_ce += ce
            total_n += len(probs)
            t_pred = out["win_rem_time"].float().reshape(-1).cpu().numpy()
            t_tgt = batch["mean_win_rem_time"].float().reshape(-1).cpu().numpy()
            has_t = batch["has_win_target"].bool().reshape(-1).cpu().numpy()
            t_std = out["win_rem_time_std"].float().reshape(-1).cpu().numpy() if "win_rem_time_std" in out else None
            c_pred = out["cluster_win_probs"].float().cpu().numpy() if "cluster_win_probs" in out else None
            c_tgt = batch["cluster_win_target"].float().cpu().numpy() if "cluster_win_target" in batch else None
            has_c = batch["has_cluster_win_target"].bool().reshape(-1).cpu().numpy() if "has_cluster_win_target" in batch else None
            quest_ids = raw.get("quest_id")

            for i in range(len(probs)):
                qid = int(quest_ids[i]) if quest_ids is not None else 0
                q_entry = quests.get(qid)
                limit_sec = float(q_entry.limit_time) if (q_entry is not None and q_entry.limit_time > 0) else 90.0
                if has_t[i] and tgt[i, 0] >= 0.5:
                    err = abs(t_pred[i] - t_tgt[i])
                    time_abs_errs.append(err * limit_sec)
                    if t_std is not None:
                        time_in_90pi.append(1.0 if err <= 1.645 * t_std[i] else 0.0)
                if c_pred is not None and c_tgt is not None and has_c is not None and has_c[i]:
                    miyako_abs_errs.append(abs(float(c_pred[i, 3]) - float(c_tgt[i, 3])))
                cid = raw["context_id"][i]
                b = raw["bucket"][i]
                if cid:
                    by_ctx[(b, cid)].append({
                        "p_pred": float(probs[i, 0]),
                        "t_pred": float(t_pred[i]),
                        "p_tgt": float(tgt[i, 0]),
                        "t_tgt": float(t_tgt[i]) if has_t[i] else 0.0,
                        "has_t": bool(has_t[i]),
                        "limit_time": limit_sec,
                    })
    finally:
        model.train(was_training)

    bucket_metrics: dict[str, dict[str, float]] = {}
    win_regrets_all, coin_regrets_all = [], []
    for bucket in ALL_BUCKETS:
        ctxs = [rows for (b, _), rows in by_ctx.items() if b == bucket and len(rows) >= 2]
        if not ctxs:
            continue
        wr_regs, coin_regs, wp_ok, wp_tot, sp_ok, sp_tot = [], [], 0, 0, 0, 0
        for rows in ctxs:
            pick = max(rows, key=lambda r: math.log(max(r["p_pred"], 1e-6)) + 0.08 * r["p_pred"] * r["t_pred"])
            oracle_wr = max(r["p_tgt"] for r in rows)
            wr_regs.append(max(0.0, oracle_wr - pick["p_tgt"]))
            def true_val(r):
                lim = float(r.get("limit_time", 90.0))
                if bucket == "boss_5f_d5":
                    return 2000.0 * r["p_tgt"] + (100.0 * lim / 90.0) * r["p_tgt"] * r["t_tgt"]
                base = 2300.0 if bucket == "boss_3f_d5" else (300.0 if "ex" in bucket else 0.0)
                return r["p_tgt"] * (base + (10.0 * lim) * r["t_tgt"])
            oracle_val = max(true_val(r) for r in rows)
            coin_regs.append(max(0.0, oracle_val - true_val(pick)))
            for a_i in range(len(rows)):
                for b_i in range(a_i + 1, len(rows)):
                    ra, rb = rows[a_i], rows[b_i]
                    if abs(ra["p_tgt"] - rb["p_tgt"]) >= 0.15:
                        wp_tot += 1
                        if (ra["p_pred"] - rb["p_pred"]) * (ra["p_tgt"] - rb["p_tgt"]) > 0:
                            wp_ok += 1
                    lim_ref = max(1.0, min(float(ra.get("limit_time", 90.0)), float(rb.get("limit_time", 90.0))))
                    if ra["has_t"] and rb["has_t"] and min(ra["p_tgt"], rb["p_tgt"]) >= 0.5 and abs(ra["t_tgt"] - rb["t_tgt"]) >= (5.0 / lim_ref):
                        sp_tot += 1
                        if (ra["t_pred"] - rb["t_pred"]) * (ra["t_tgt"] - rb["t_tgt"]) > 0:
                            sp_ok += 1
        bm = {
            "contexts": len(ctxs),
            "win_regret": float(np.mean(wr_regs)),
            "coin_regret": float(np.mean(coin_regs)),
            "win_pair_acc": float(wp_ok / max(1, wp_tot)),
            "speed_pair_acc_5s": float(sp_ok / max(1, sp_tot)),
        }
        bucket_metrics[bucket] = bm
        win_regrets_all.append(bm["win_regret"])
        coin_regrets_all.append(bm["coin_regret"])

    mean_wr_reg = float(np.mean(win_regrets_all)) if win_regrets_all else 1.0
    mean_coin_reg = float(np.mean(coin_regrets_all)) if coin_regrets_all else 999.0
    composite_regret = mean_coin_reg + 1500.0 * mean_wr_reg
    return {
        "nll": total_ce / max(1, total_n),
        "win_time_mae_sec": float(np.mean(time_abs_errs)) if time_abs_errs else 0.0,
        "time_pi90_coverage": float(np.mean(time_in_90pi)) if time_in_90pi else 0.0,
        "miyako_cluster_mae": float(np.mean(miyako_abs_errs)) if miyako_abs_errs else 0.0,
        "mean_bucket_win_regret": mean_wr_reg,
        "mean_bucket_coin_regret": mean_coin_reg,
        "composite_utility_regret": composite_regret,
        "buckets": bucket_metrics,
    }


def warm_start_model_from_checkpoint(
    model: TwoTowerBattleCritic,
    checkpoint_path: Path,
    old_catalog: FeatureCatalog,
    new_catalog: FeatureCatalog,
) -> dict[str, Any]:
    """Load compatible weights from an earlier checkpoint, remapping entity embeddings strictly by ID.

    Existing entity rows (unit/enemy/quest/relic) are copied from old_map[entity_id] -> new_map[entity_id],
    so insertions that shift downstream indices remain exact. Newly added entity rows are explicitly zeroed
    so their representations start purely from their static feature projections. The post-hoc calibration
    buffer ``log_temperature`` is reset to 0.0 (T=1.0) for the new training run.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError(f"Warm-start checkpoint missing 'model' state_dict: {checkpoint_path}")

    old_cat_sha = old_catalog.catalog_sha256 or old_catalog.compute_sha256()
    new_cat_sha = new_catalog.catalog_sha256 or new_catalog.compute_sha256()
    if ckpt.get("catalog_sha256") and ckpt["catalog_sha256"] != old_cat_sha:
        raise ValueError(
            f"Warm-start --init-from-catalog SHA-256 ({old_cat_sha}) does not match "
            f"checkpoint catalog_sha256 ({ckpt['catalog_sha256']})"
        )
    if old_catalog.schema_version != new_catalog.schema_version:
        raise ValueError(
            f"Warm-start schema_version mismatch: old={old_catalog.schema_version} vs new={new_catalog.schema_version}"
        )
    for attr in ("unit_feat_names", "enemy_feat_names", "relic_feat_names"):
        if getattr(old_catalog, attr) != getattr(new_catalog, attr):
            raise ValueError(f"Warm-start feature layout mismatch on {attr}")

    old_sd: dict[str, torch.Tensor] = ckpt["model"]
    target_sd = model.state_dict()
    missing = set(target_sd) - set(old_sd)
    unexpected = set(old_sd) - set(target_sd)
    if missing or unexpected:
        raise ValueError(
            f"Warm-start checkpoint architecture mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )

    entity_keys = {k for k, _, _ in ENTITY_EMBEDDING_SPECS}
    new_sd: dict[str, torch.Tensor] = {}
    entity_summary: dict[str, dict[str, int]] = {}

    for param_key, map_method, entity_name in ENTITY_EMBEDDING_SPECS:
        old_w = old_sd[param_key]
        new_w = target_sd[param_key]
        old_map: dict[int, int] = getattr(old_catalog, map_method)()
        new_map: dict[int, int] = getattr(new_catalog, map_method)()
        if old_w.ndim != 2 or new_w.ndim != 2 or old_w.shape[1] != new_w.shape[1]:
            raise ValueError(f"Warm-start embedding dim mismatch on {param_key}: {tuple(old_w.shape)} vs {tuple(new_w.shape)}")
        if old_w.shape[0] != len(old_map) + 1 or new_w.shape[0] != len(new_map) + 1:
            raise ValueError(
                f"Warm-start vocab size mismatch on {param_key}: "
                f"old_w={old_w.shape[0]} (catalog={len(old_map)+1}), new_w={new_w.shape[0]} (catalog={len(new_map)+1})"
            )
        remapped = torch.zeros_like(new_w)
        remapped[0].copy_(old_w[0].to(dtype=new_w.dtype, device=new_w.device))
        copied = reindexed = new_zeroed = 0
        for entity_id, new_idx in new_map.items():
            old_idx = old_map.get(entity_id)
            if old_idx is not None:
                remapped[new_idx].copy_(old_w[old_idx].to(dtype=new_w.dtype, device=new_w.device))
                copied += 1
                if old_idx != new_idx:
                    reindexed += 1
            else:
                new_zeroed += 1
        new_sd[param_key] = remapped
        entity_summary[entity_name] = {
            "copied": copied,
            "reindexed": reindexed,
            "new_zeroed": new_zeroed,
            "dropped": len(set(old_map) - set(new_map)),
        }

    non_emb_loaded = 0
    diff_emb_summary: dict[str, Any] | None = None
    for key, target_tensor in target_sd.items():
        if key in entity_keys:
            continue
        if key == "log_temperature":
            new_sd[key] = torch.zeros_like(target_tensor)
            continue
        src = old_sd[key]
        if key == DIFF_EMB_KEY and tuple(src.shape) != tuple(target_tensor.shape):
            if src.ndim != 2 or target_tensor.ndim != 2 or src.shape[1] != target_tensor.shape[1]:
                raise ValueError(
                    f"Warm-start tensor shape mismatch on '{key}': checkpoint={tuple(src.shape)} vs model={tuple(target_tensor.shape)}"
                )
            old_rows, new_rows = int(src.shape[0]), int(target_tensor.shape[0])
            if new_rows < old_rows:
                raise ValueError(
                    f"Warm-start cannot shrink '{key}': checkpoint={tuple(src.shape)} vs model={tuple(target_tensor.shape)}"
                )
            anchor_idx = min(5, old_rows - 1)
            expanded = torch.empty_like(target_tensor)
            expanded[: anchor_idx + 1].copy_(src[: anchor_idx + 1].to(dtype=target_tensor.dtype, device=target_tensor.device))
            n_tail = new_rows - (anchor_idx + 1)
            if n_tail > 0:
                anchor_vec = src[anchor_idx].to(dtype=target_tensor.dtype, device=target_tensor.device)
                gen = torch.Generator(device="cpu").manual_seed(DIFF_EMB_WARM_START_SEED)
                noise = torch.randn((n_tail, int(src.shape[1])), generator=gen, dtype=torch.float32) * DIFF_EMB_WARM_START_NOISE_STD
                expanded[anchor_idx + 1 :].copy_(anchor_vec.unsqueeze(0) + noise.to(dtype=target_tensor.dtype, device=target_tensor.device))
            new_sd[key] = expanded
            diff_emb_summary = {
                "mode": "expanded_from_anchor",
                "old_rows": old_rows,
                "new_rows": new_rows,
                "copied_rows": [0, anchor_idx],
                "anchored_rows": [anchor_idx + 1, new_rows - 1],
                "anchor_row": anchor_idx,
                "noise_std": DIFF_EMB_WARM_START_NOISE_STD,
                "seed": DIFF_EMB_WARM_START_SEED,
            }
            non_emb_loaded += 1
            continue
        if tuple(src.shape) != tuple(target_tensor.shape):
            raise ValueError(
                f"Warm-start tensor shape mismatch on '{key}': checkpoint={tuple(src.shape)} vs model={tuple(target_tensor.shape)}"
            )
        new_sd[key] = src.to(dtype=target_tensor.dtype, device=target_tensor.device).clone()
        if key == DIFF_EMB_KEY:
            diff_emb_summary = {"mode": "copied_exact", "rows": int(src.shape[0])}
        non_emb_loaded += 1

    model.load_state_dict(new_sd, strict=True)
    source_epi_status = ckpt.get("epistemic_head_status") or ckpt.get("epistemic_head_mode")
    return {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "old_catalog_sha256": old_cat_sha,
        "new_catalog_sha256": new_cat_sha,
        "entities": entity_summary,
        "diff_emb": diff_emb_summary,
        "non_embedding_tensors_loaded": non_emb_loaded,
        "log_temperature_reset": True,
        "source_epistemic_head_status": source_epi_status,
    }


def _has_trained_epistemic_head(model: TwoTowerBattleCritic, warm_start_info: dict[str, Any] | None) -> bool:
    if warm_start_info is None:
        return False
    if warm_start_info.get("source_epistemic_head_status") in ("neutralized_frozen", "frozen_untrained"):
        return False
    return bool(model.tower_b.epistemic_log_std.weight.detach().abs().max().item() > 0.0)


def make_identity_bucket_calibration(
    bucket_cal: dict[str, Any] | None = None,
    *,
    bucket_names: tuple[str, ...] = ALL_BUCKETS,
) -> dict[str, Any]:
    """Return an identity (T=1.0, bias=0.0) bucket calibration mapping preserving bucket counts."""
    counts = {}
    shrinkage = 0.05
    if isinstance(bucket_cal, dict):
        shrinkage = float(bucket_cal.get("shrinkage", 0.05))
        for name, entry in (bucket_cal.get("buckets") or {}).items():
            if isinstance(entry, dict) and "count" in entry:
                counts[name] = int(entry["count"])
    names = tuple(dict.fromkeys((*bucket_names, *counts.keys())))
    return {
        "global": {"temperature": 1.0, "bias": 0.0},
        "buckets": {name: {"temperature": 1.0, "bias": 0.0, "count": counts.get(name, 0)} for name in names},
        "shrinkage": shrinkage,
    }


def evaluate_bcal_gate(
    nll_temp_global: float,
    nll_bcal_global: float,
    by_diff_nll_temp: dict[str, float],
    by_diff_nll_bcal: dict[str, float],
) -> dict[str, Any]:
    """Gate non-identity bucket_calibration: must beat temp globally AND on >= 3/4 of active difficulties (>=2)."""
    active_diffs = sorted(set(by_diff_nll_temp) & set(by_diff_nll_bcal), key=lambda k: int(k))
    global_improved = float(nll_bcal_global) < float(nll_temp_global)
    improved_diffs = [d for d in active_diffs if float(by_diff_nll_bcal[d]) < float(by_diff_nll_temp[d])]
    if len(active_diffs) >= 2:
        required_diffs = int(math.ceil(0.75 * len(active_diffs)))
        passed = global_improved and (len(improved_diffs) >= required_diffs)
    else:
        required_diffs = len(active_diffs)
        passed = global_improved
    return {
        "passed": bool(passed),
        "action": "keep_bcal" if passed else "identity_bcal",
        "global_improved": bool(global_improved),
        "global_nll_temp": float(nll_temp_global),
        "global_nll_bcal": float(nll_bcal_global),
        "active_difficulties": active_diffs,
        "improved_difficulties": improved_diffs,
        "required_difficulties": required_diffs,
        "by_difficulty_nll_temp": {d: float(by_diff_nll_temp[d]) for d in active_diffs},
        "by_difficulty_nll_bcal": {d: float(by_diff_nll_bcal[d]) for d in active_diffs},
    }


def make_lr_lambda(total_steps: int, warmup_ratio: float, min_lr_ratio: float):
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    def fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine
    return fn


def run_train(args) -> None:
    if bool(getattr(args, "init_from_checkpoint", None)) != bool(getattr(args, "init_from_catalog", None)):
        raise ValueError("--init-from-checkpoint and --init-from-catalog must be provided together")

    out_dir = Path(args.out_dir)
    last_ckpt = out_dir / "last.pt"
    if args.auto_resume and last_ckpt.is_file() and getattr(args, "init_from_checkpoint", None) is not None:
        raise ValueError(
            f"Cannot combine --init-from-checkpoint with --auto-resume when existing checkpoint {last_ckpt} is present; "
            "omit --init-from-checkpoint to resume from last.pt."
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    catalog = FeatureCatalog.load(args.catalog)
    catalog_sha = catalog.catalog_sha256 or catalog.compute_sha256()
    raw_cfg = dict(PRESETS[args.preset])
    if args.epochs is not None:
        raw_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        raw_cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        raw_cfg["lr"] = args.lr
    if args.distill_targets is not None:
        raw_cfg["distill_kl_weight"] = args.distill_kl_weight
        raw_cfg["distill_time_weight"] = args.distill_time_weight
        raw_cfg["distill_epistemic_weight"] = args.distill_epistemic_weight
        raw_cfg["distill_cluster_weight"] = args.distill_cluster_weight
    config = CriticConfig.from_dict(raw_cfg, catalog)

    print(f"[load] Reading verified data shards from {len(args.samples)} path(s)...")
    records, data_fp = load_round3_records(
        args.samples,
        expected_catalog_sha256=catalog_sha,
        expected_db_version=catalog.db_version or None,
    )
    splits, split_digest = split_by_parent_state(records, seed=args.split_seed)
    print(f"[split] train={len(splits['train']):,} val_select={len(splits['val_select']):,} "
          f"val_calib={len(splits['val_calib']):,} sealed={len(splits['sealed']):,} (quarantined) "
          f"| split_sha={split_digest[:12]}")
    if not splits["val_select"] or not splits["val_calib"]:
        raise ValueError("Training requires nonempty val_select and val_calib splits")

    provenance = {
        "catalog_sha256": catalog_sha,
        "data_fingerprint": data_fp,
        "split_digest": split_digest,
        "preset": args.preset,
        "config": config.to_dict(),
    }

    teacher_map: dict[str, dict[str, Any]] = {}
    if args.distill_targets is not None:
        t_manifest = args.distill_targets.with_suffix(".manifest.json")
        if not t_manifest.is_file():
            raise FileNotFoundError(f"Teacher soft targets require provenance manifest: {t_manifest}")
        tm = json.loads(t_manifest.read_text(encoding="utf-8"))
        if tm.get("catalog_sha256") != catalog_sha or tm.get("split_digest") != split_digest:
            raise ValueError("Teacher soft-target provenance (catalog_sha256 or split_digest) does not match current split!")
        if tm.get("data_fingerprint") != data_fp:
            raise ValueError(f"Teacher soft-target manifest {t_manifest} data_fingerprint does not match current samples")
        if sha256_file(args.distill_targets) != tm.get("sha256"):
            raise ValueError(f"Teacher soft-target SHA-256 mismatch: {args.distill_targets}")
        opener = gzip.open if args.distill_targets.suffix == ".gz" else open
        with opener(args.distill_targets, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    obj = json.loads(line)
                    teacher_map[obj["sample_id"]] = obj
        print(f"[distill] Verified & loaded {len(teacher_map):,} teacher targets (split_sha={split_digest[:12]}).")

    train_ds = Round3Dataset(catalog, splits["train"], config, training=True, seed=args.seed, teacher_map=teacher_map)
    val_sel_ds = Round3Dataset(catalog, splits["val_select"], config, training=False)
    val_cal_ds = Round3Dataset(catalog, splits["val_calib"], config, training=False)

    sampler = ContextGroupedBatchSampler(
        splits["train"], config.batch_size, seed=args.seed,
        r3a_upsample=args.r3a_upsample, r3an_upsample=args.r3an_upsample,
    )
    nw = args.num_workers
    # persistent_workers=False ensures set_epoch() updates worker copies cleanly each epoch
    train_loader = DataLoader(
        train_ds, batch_sampler=sampler, collate_fn=collate_battle_batch,
        num_workers=nw, pin_memory=torch.cuda.is_available(), persistent_workers=False,
    )
    val_sel_loader = DataLoader(
        val_sel_ds, batch_size=config.batch_size, shuffle=False, collate_fn=collate_battle_batch,
        num_workers=nw, pin_memory=torch.cuda.is_available(),
    )
    val_cal_loader = DataLoader(
        val_cal_ds, batch_size=config.batch_size, shuffle=False, collate_fn=collate_battle_batch,
        num_workers=nw, pin_memory=torch.cuda.is_available(),
    )

    device = torch.device(args.device)
    amp_dtype: torch.dtype | None = None
    use_scaler = False
    if device.type == "cuda":
        if args.amp_dtype == "bf16" and torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
        elif args.amp_dtype in ("fp16", "bf16"):
            amp_dtype = torch.float16
            use_scaler = True

    model = TwoTowerBattleCritic(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] preset={args.preset} params={n_params:,} (~{n_params*4/1e6:.1f} MB FP32) "
          f"d_model={config.d_model} d_team={config.effective_team_dim()} v3={config.is_v3()} amp={amp_dtype}")

    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "best.pt"
    start_epoch = 0
    best_score = float("inf")
    best_epoch = -1
    history: list[dict[str, Any]] = []
    warm_start_info: dict[str, Any] | None = None

    if getattr(args, "init_from_checkpoint", None) is not None:
        old_catalog = FeatureCatalog.load(args.init_from_catalog)
        warm_start_info = warm_start_model_from_checkpoint(model, args.init_from_checkpoint, old_catalog, catalog)
        u_info = warm_start_info["entities"]["unit"]
        d_info = warm_start_info.get("diff_emb")
        print(f"[warm-start] Loaded {args.init_from_checkpoint} -> units(copied={u_info['copied']}, "
              f"reindexed={u_info['reindexed']}, new_zeroed={u_info['new_zeroed']}), "
              f"diff_emb={d_info}, non_emb_tensors={warm_start_info['non_embedding_tensors_loaded']} "
              "(fresh optimizer & LR scheduler)")

    epistemic_head_mode = "disabled"
    epistemic_head_status = "disabled"
    if config.use_v3_heads:
        if config.distill_epistemic_weight > 0.0:
            if (model.tower_b.epistemic_log_std.weight.detach().abs().max().item() == 0.0
                    and model.tower_b.epistemic_log_std.bias.detach().min().item() <= -5.99):
                model.tower_b.epistemic_log_std.reset_parameters()
                with torch.no_grad():
                    model.tower_b.epistemic_log_std.bias.fill_(-3.5)
            for p in model.tower_b.epistemic_log_std.parameters():
                p.requires_grad = True
            epistemic_head_mode = "distilled"
            epistemic_head_status = "distilled"
        elif _has_trained_epistemic_head(model, warm_start_info):
            epistemic_head_mode = "frozen_warm_start"
            epistemic_head_status = "frozen_warm_start"
            for p in model.tower_b.epistemic_log_std.parameters():
                p.requires_grad = False
            print(f"[epistemic] distill_epistemic_weight=0.0 -> froze warm-started tower_b.epistemic_log_std ({epistemic_head_status})")
        else:
            with torch.no_grad():
                model.tower_b.epistemic_log_std.weight.zero_()
                model.tower_b.epistemic_log_std.bias.fill_(-6.0)
            for p in model.tower_b.epistemic_log_std.parameters():
                p.requires_grad = False
            epistemic_head_mode = "neutralized_frozen"
            epistemic_head_status = "neutralized_frozen"
            print("[epistemic] un-distilled & no trained warm-start -> neutralized tower_b.epistemic_log_std (w=0, b=-6.0, exp(-6)≈0.00248, frozen)")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=config.lr, weight_decay=config.weight_decay)
    total_steps = config.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(total_steps, config.warmup_ratio, config.min_lr_ratio)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if args.auto_resume and last_ckpt.is_file():
        st = torch.load(last_ckpt, map_location=device, weights_only=False)
        for key in ("catalog_sha256", "data_fingerprint", "split_digest", "preset", "config"):
            if st.get(key) != provenance[key]:
                raise ValueError(f"Resume provenance mismatch on '{key}'; refuse to carry weights across changed split/config.")
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        start_epoch = int(st["epoch"]) + 1
        best_score = float(st["best_score"])
        best_epoch = int(st["best_epoch"])
        history = list(st.get("history", ()))
        warm_start_info = st.get("warm_start")
        saved_epi_status = st.get("epistemic_head_status")
        saved_epi_mode = st.get("epistemic_head_mode")
        if saved_epi_status is not None or saved_epi_mode is not None:
            epistemic_head_status = str(saved_epi_status or saved_epi_mode)
            epistemic_head_mode = str(saved_epi_mode or saved_epi_status)
        elif (config.use_v3_heads and config.distill_epistemic_weight == 0.0
              and _has_trained_epistemic_head(model, warm_start_info)):
            epistemic_head_mode = "frozen_warm_start"
            epistemic_head_status = "frozen_warm_start"
        print(f"[resume] Verified provenance & resumed at epoch {start_epoch}, best_score={best_score:.2f} "
              f"(ep {best_epoch}, epistemic={epistemic_head_status})")

    for epoch in range(start_epoch, config.epochs):
        train_ds.set_epoch(epoch)
        sampler.set_epoch(epoch)
        model.train()
        t_ep = time.perf_counter()
        running: dict[str, float] = defaultdict(float)
        n_steps = 0

        for raw_batch in train_loader:
            batch = batch_to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(batch)
                loss, metrics = compute_critic_loss(out, batch, config)
            if use_scaler:
                scaler.scale(loss).backward()
                if config.grad_clip_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if config.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
                optimizer.step()
            scheduler.step()
            for k, v in metrics.items():
                running[k] += float(v.item())
            n_steps += 1
            if args.max_steps and n_steps >= args.max_steps:
                break

        val_metrics = evaluate_utility_metrics(model, val_sel_loader, device, amp_dtype, catalog=catalog)
        ep_sec = time.perf_counter() - t_ep
        score = val_metrics["nll"] if args.select_by == "nll" else val_metrics["composite_utility_regret"]
        rec_ep = {
            "epoch": epoch,
            "train_loss": running["total_loss"] / max(1, n_steps),
            "train_outcome": running["outcome_loss"] / max(1, n_steps),
            "train_speed_rank": running["speed_ranking_loss"] / max(1, n_steps),
            "val_nll": val_metrics["nll"],
            "val_time_mae_sec": val_metrics["win_time_mae_sec"],
            "val_pi90_cov": val_metrics["time_pi90_coverage"],
            "val_miyako_mae": val_metrics["miyako_cluster_mae"],
            "val_win_regret": val_metrics["mean_bucket_win_regret"],
            "val_coin_regret": val_metrics["mean_bucket_coin_regret"],
            "select_score": score,
            "sec": round(ep_sec, 1),
        }
        history.append(rec_ep)
        improved = score < best_score
        if improved:
            best_score = score
            best_epoch = epoch
            _atomic_torch_save({
                **provenance,
                "model": model.state_dict(),
                "seed": args.seed,
                "epoch": epoch,
                "val_metrics": val_metrics,
                "epistemic_head_mode": epistemic_head_mode,
                "epistemic_head_status": epistemic_head_status,
                **({"warm_start": warm_start_info} if warm_start_info is not None else {}),
            }, best_ckpt)

        _atomic_torch_save({
            **provenance,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "history": history,
            "epistemic_head_mode": epistemic_head_mode,
            "epistemic_head_status": epistemic_head_status,
            **({"warm_start": warm_start_info} if warm_start_info is not None else {}),
        }, last_ckpt)
        star = " *BEST*" if improved else ""
        print(f"[ep {epoch:02d}] {ep_sec:5.1f}s | tr={rec_ep['train_loss']:.4f} | "
              f"val_nll={val_metrics['nll']:.4f} time_mae={val_metrics['win_time_mae_sec']:.2f}s "
              f"pi90={val_metrics['time_pi90_coverage']:.2f} miy_mae={val_metrics['miyako_cluster_mae']:.3f} | "
              f"wr_reg={val_metrics['mean_bucket_win_regret']*100:.2f}pp coin_reg={val_metrics['mean_bucket_coin_regret']:.1f} "
              f"sel={score:.2f}{star}")

        if args.patience > 0 and (epoch - best_epoch) >= args.patience:
            print(f"[early-stop] No improvement for {args.patience} epochs; stopping at epoch {epoch}.")
            break

    best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model"])
    temp_fit = fit_temperature(model, val_cal_loader, device)
    cal_logits, cal_targets, cal_buckets = [], [], []
    model.eval()
    with torch.no_grad():
        t_val = model.log_temperature.clamp(-4.0, 4.0).exp().item()
        for raw_batch in val_cal_loader:
            b = batch_to_device(raw_batch, device)
            out = model(b)
            cal_logits.append((out["outcome_logits"].float() / t_val).cpu())
            cal_targets.append(b["outcome_probs_target"].float().cpu())
            cal_buckets.extend(raw_batch["bucket"])
    bucket_cal = fit_bucket_calibration(
        torch.cat(cal_logits), torch.cat(cal_targets), cal_buckets, bucket_names=ALL_BUCKETS
    )
    bcal_gate_arg = getattr(args, "bcal_gate", None)
    use_bcal_gate = (
        bool(bcal_gate_arg)
        if bcal_gate_arg is not None
        else (args.preset.startswith("tw_") or catalog.db_version.lower().startswith("tw"))
    )
    bcal_gate_report: dict[str, Any] | None = None
    bucket_cal_candidate: dict[str, Any] | None = None
    if use_bcal_gate:
        sel_pred = _collect_sealed_predictions(model, val_sel_loader, device, amp_dtype, bucket_cal)
        bcal_gate_report = evaluate_bcal_gate(
            sel_pred["nll_temp"],
            sel_pred["nll_bcal"],
            sel_pred["by_difficulty_nll_temp"],
            sel_pred["by_difficulty_nll_bcal"],
        )
        if not bcal_gate_report["passed"]:
            bucket_cal_candidate = bucket_cal
            bucket_cal = make_identity_bucket_calibration(bucket_cal, bucket_names=ALL_BUCKETS)
            print(
                f"[bcal-gate] Rejected bucket_calibration on val_select "
                f"(temp={bcal_gate_report['global_nll_temp']:.5f} vs bcal={bcal_gate_report['global_nll_bcal']:.5f}, "
                f"improved_diffs={bcal_gate_report['improved_difficulties']}/{bcal_gate_report['active_difficulties']}) "
                "-> using identity bucket_calibration"
            )
        else:
            print(
                f"[bcal-gate] Kept bucket_calibration on val_select "
                f"(temp={bcal_gate_report['global_nll_temp']:.5f} -> bcal={bcal_gate_report['global_nll_bcal']:.5f})"
            )

    calib_metrics = evaluate_utility_metrics(model, val_cal_loader, device, amp_dtype, catalog=catalog)
    best_state["model"] = model.state_dict()
    best_state["temperature_fit"] = temp_fit
    best_state["bucket_calibration"] = bucket_cal
    best_state["val_calib_metrics"] = calib_metrics
    best_state["history"] = history
    best_state["epistemic_head_mode"] = epistemic_head_mode
    best_state["epistemic_head_status"] = epistemic_head_status
    if bcal_gate_report is not None:
        best_state["bcal_gate"] = bcal_gate_report
    if bucket_cal_candidate is not None:
        best_state["bucket_calibration_candidate"] = bucket_cal_candidate
    _atomic_torch_save(best_state, best_ckpt)
    write_json_atomic(out_dir / "train_summary.json", {
        **{k: provenance[k] for k in ("catalog_sha256", "data_fingerprint", "split_digest", "preset")},
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "epistemic_head_mode": epistemic_head_mode,
        "epistemic_head_status": epistemic_head_status,
        "temperature_fit": temp_fit,
        "bucket_calibration": bucket_cal,
        **({"bcal_gate": bcal_gate_report} if bcal_gate_report is not None else {}),
        **({"bucket_calibration_candidate": bucket_cal_candidate} if bucket_cal_candidate is not None else {}),
        "val_select_metrics": best_state["val_metrics"],
        "val_calib_metrics": calib_metrics,
        "history": history,
        **({"warm_start": warm_start_info} if warm_start_info is not None else {}),
    })
    print(f"[done] Saved calibrated best checkpoint -> {best_ckpt} (T={temp_fit['temperature']:.4f})")


@torch.no_grad()
def run_make_teacher_targets(args) -> None:
    catalog = FeatureCatalog.load(args.catalog)
    catalog_sha = catalog.catalog_sha256 or catalog.compute_sha256()
    records, data_fp = load_round3_records(
        args.samples,
        expected_catalog_sha256=catalog_sha,
        expected_db_version=catalog.db_version or None,
    )
    splits, split_digest = split_by_parent_state(records, seed=args.split_seed)

    device = torch.device(args.device)
    models: list[TwoTowerBattleCritic] = []
    ckpt_shas: list[str] = []
    for cp in args.checkpoints:
        st = torch.load(cp, map_location="cpu", weights_only=False)
        if st.get("catalog_sha256") != catalog_sha or st.get("split_digest") != split_digest:
            raise ValueError(f"Teacher checkpoint {cp} provenance does not match current catalog/split_digest!")
        if "data_fingerprint" in st and st["data_fingerprint"] != data_fp:
            raise ValueError(f"Teacher checkpoint {cp} data_fingerprint does not match current samples")
        cfg = CriticConfig.from_dict(st["config"], catalog)
        m = TwoTowerBattleCritic(cfg)
        m.load_state_dict(st["model"])
        models.append(m.to(device).eval())
        ckpt_shas.append(sha256_file(cp))
    ens = TwoTowerEnsemble(models).to(device).eval()

    target_recs = splits["train"]
    ds = Round3Dataset(catalog, target_recs, models[0].config, training=False)
    loader = DataLoader(ds, batch_size=args.batch_size or 512, shuffle=False,
                        collate_fn=collate_battle_batch, num_workers=args.num_workers)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(f"{out_path.suffix}.tmp.{os.getpid()}")
    written = 0
    if out_path.suffix == ".gz":
        target_file = gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=4)
    else:
        target_file = open(tmp_path, "w", encoding="utf-8")
    with target_file as fh:
        for raw_batch in loader:
            b = batch_to_device(raw_batch, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                pred = ens(b)
            probs = pred["outcome_probs"].float().cpu().numpy()
            rem = pred["win_rem_time"].float().reshape(-1).cpu().numpy()
            p_std = pred["p_win_std"].float().reshape(-1).cpu().numpy()
            cl = pred["cluster_win_probs"].float().cpu().numpy() if "cluster_win_probs" in pred else None
            for i, sid in enumerate(raw_batch["sample_id"]):
                row = {
                    "sample_id": sid,
                    "outcome_probs": [round(float(x), 6) for x in probs[i]],
                    "win_rem_time": round(float(rem[i]), 6),
                    "p_win_std": round(float(p_std[i]), 6),
                    "cluster_win_probs": [round(float(x), 6) for x in cl[i]] if cl is not None else None,
                }
                fh.write(json.dumps(row, separators=(",", ":")) + "\n")
                written += 1
    os.replace(tmp_path, out_path)
    write_json_atomic(out_path.with_suffix(".manifest.json"), {
        "catalog_sha256": catalog_sha,
        "data_fingerprint": data_fp,
        "split_digest": split_digest,
        "teacher_checkpoint_sha256s": ckpt_shas,
        "rows": written,
        "sha256": sha256_file(out_path),
    })
    print(f"[teacher-targets] Wrote {written:,} verified soft targets from {len(models)} teachers -> {out_path}")


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or float(np.ptp(x)) == 0.0 or float(np.ptp(y)) == 0.0:
        return None
    val = float(np.corrcoef(x, y)[0, 1])
    return val if math.isfinite(val) else None


def _midranks(values: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1) / 2.0)[inverse]


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2:
        return None
    return _safe_pearson(_midranks(x), _midranks(y))


def _nll_from_probs(probs: torch.Tensor, targets: torch.Tensor) -> float:
    p = probs.double().clamp_min(1e-12)
    t = targets.double()
    return float((-(t * p.log()).sum(-1)).mean().item())


def _benchmark_onnx_cpu_latency(onnx_dir: Path, *, warmup: int = 10, runs: int = 50) -> dict[str, Any]:
    import onnxruntime as ort

    size_bytes = sum((onnx_dir / name).stat().st_size for name in ("tower_a.onnx", "tower_b.onnx"))
    golden = json.loads((onnx_dir / "golden_io.json").read_text(encoding="utf-8"))
    case = golden["cases"][0]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess_a = ort.InferenceSession(str(onnx_dir / "tower_a.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    sess_b = ort.InferenceSession(str(onnx_dir / "tower_b.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    dtypes = {"tensor(float)": np.float32, "tensor(int64)": np.int64, "tensor(bool)": np.bool_}

    feed_a = {
        node.name: np.asarray(case["tower_a"]["inputs"][node.name], dtype=dtypes[node.type])
        for node in sess_a.get_inputs()
    }
    a_out_names = [node.name for node in sess_a.get_outputs()]
    a_vals = dict(zip(a_out_names, sess_a.run(a_out_names, feed_a), strict=True))

    feed_b64 = {}
    for node in sess_b.get_inputs():
        arr = a_vals[node.name] if node.name in a_vals else np.asarray(case["tower_b"]["inputs"][node.name], dtype=dtypes[node.type])
        feed_b64[node.name] = np.repeat(arr, 64, axis=0)
    b_out_names = [node.name for node in sess_b.get_outputs()]

    for _ in range(warmup):
        sess_a.run(a_out_names, feed_a)
        sess_b.run(b_out_names, feed_b64)

    a_ms, b_ms = [], []
    for _ in range(runs):
        t0 = time.perf_counter_ns()
        sess_a.run(a_out_names, feed_a)
        a_ms.append((time.perf_counter_ns() - t0) / 1e6)
        t1 = time.perf_counter_ns()
        sess_b.run(b_out_names, feed_b64)
        b_ms.append((time.perf_counter_ns() - t1) / 1e6)

    a_p95 = float(np.percentile(a_ms, 95))
    b_p95 = float(np.percentile(b_ms, 95))
    return {
        "size_bytes": int(size_bytes),
        "under_10m_bytes": bool(size_bytes < 10_000_000),
        "tower_a_p50_ms": float(np.percentile(a_ms, 50)),
        "tower_a_p95_ms": a_p95,
        "tower_b64_p50_ms": float(np.percentile(b_ms, 50)),
        "tower_b64_p95_ms": b_p95,
        "est_512_p95_ms": float(a_p95 + 8.0 * b_p95),
    }


@torch.no_grad()
def _collect_sealed_predictions(
    model: TwoTowerBattleCritic,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    bucket_cal: dict[str, Any] | None,
) -> dict[str, Any]:
    t_val = float(model.log_temperature.clamp(-4.0, 4.0).exp().item())
    logits_list, targets_list, dmg_list, time_list, epi_list = [], [], [], [], []
    meta_rows: list[dict[str, Any]] = []
    for raw in loader:
        b = batch_to_device(raw, device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(b)
        logits = out["outcome_logits"].float().cpu()
        logits_list.append(logits)
        targets_list.append(b["outcome_probs_target"].float().cpu())
        dmg_list.append(out["damage_mean"].float().reshape(-1).cpu())
        time_list.append(out["win_rem_time"].float().reshape(-1).cpu())
        if "p_win_epistemic_std" in out:
            epi_list.append(out["p_win_epistemic_std"].float().reshape(-1).cpu())
        n = logits.shape[0]
        diff_idx = raw.get("difficulty_idx")
        for i in range(n):
            meta_rows.append({
                "canonical_wave_sig": raw["canonical_wave_sig"][i],
                "team_sig": raw["team_sig"][i],
                "bucket": raw["bucket"][i],
                "difficulty": int(diff_idx[i]) if diff_idx is not None else 0,
                "gold_known": bool(raw["gold_known"][i]),
                "has_gold_scaling_relic": bool(raw["has_gold_scaling_relic"][i]),
                "context_id": raw["context_id"][i],
                "target_damage_ratio": float(raw["mean_damage_ratio"][i]),
                "target_win_rem_time": float(raw["mean_win_rem_time"][i]),
                "has_win_target": bool(raw["has_win_target"][i]),
            })

    logits_all = torch.cat(logits_list, dim=0)
    targets_all = torch.cat(targets_list, dim=0)
    dmg_all = torch.cat(dmg_list, dim=0)
    time_all = torch.cat(time_list, dim=0)
    epi_all = torch.cat(epi_list, dim=0) if epi_list else None
    buckets = [m["bucket"] for m in meta_rows]
    diff_indices: dict[str, torch.Tensor] = {}
    for d_val in sorted({m["difficulty"] for m in meta_rows if m["difficulty"] > 0}):
        idxs = [i for i, m in enumerate(meta_rows) if m["difficulty"] == d_val]
        if idxs:
            diff_indices[str(d_val)] = torch.tensor(idxs, dtype=torch.long)

    probs_raw = F.softmax(logits_all, dim=-1)
    probs_temp = F.softmax(logits_all / t_val, dim=-1)
    probs_bcal = apply_bucket_calibration(probs_temp, buckets, bucket_cal) if bucket_cal is not None else probs_temp

    def build_eval(probs: torch.Tensor) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
        eval_rows = []
        p_list = probs.tolist()
        t_list = targets_all.tolist()
        d_list = dmg_all.tolist()
        tm_list = time_all.tolist()
        for i, m in enumerate(meta_rows):
            eval_rows.append({
                **m,
                "pred_probs": p_list[i],
                "target_probs": t_list[i],
                "pred_damage_mean": d_list[i],
                "pred_win_rem_time": tm_list[i],
            })
        pred_eval = evaluate_predictions(eval_rows)
        diff_eval = evaluate_by_difficulty(eval_rows, buckets=EVAL_BUCKETS)
        diff_nll = {
            d_key: _nll_from_probs(probs[idx_t], targets_all[idx_t])
            for d_key, idx_t in diff_indices.items()
        }
        for d_key, nll_val in diff_nll.items():
            if d_key in diff_eval["by_difficulty"]:
                diff_eval["by_difficulty"][d_key]["nll"] = nll_val
        return pred_eval, diff_eval, diff_nll

    eval_raw, diff_raw, diff_nll_raw = build_eval(probs_raw)
    eval_temp, diff_temp, diff_nll_temp = build_eval(probs_temp)
    eval_bcal, diff_bcal, diff_nll_bcal = build_eval(probs_bcal)

    return {
        "nll_raw": _nll_from_probs(probs_raw, targets_all),
        "nll_temp": _nll_from_probs(probs_temp, targets_all),
        "nll_bcal": _nll_from_probs(probs_bcal, targets_all),
        "probs_raw": probs_raw,
        "probs_temp": probs_temp,
        "probs_bcal": probs_bcal,
        "targets": targets_all,
        "buckets": buckets,
        "epi": epi_all,
        "eval_raw": eval_raw,
        "eval_temp": eval_temp,
        "eval_bcal": eval_bcal,
        "by_difficulty_raw": diff_raw["by_difficulty"],
        "by_difficulty_temp": diff_temp["by_difficulty"],
        "by_difficulty_bcal": diff_bcal["by_difficulty"],
        "by_difficulty_bucket_raw": diff_raw["by_difficulty_bucket"],
        "by_difficulty_bucket_temp": diff_temp["by_difficulty_bucket"],
        "by_difficulty_bucket_bcal": diff_bcal["by_difficulty_bucket"],
        "by_difficulty_nll_raw": diff_nll_raw,
        "by_difficulty_nll_temp": diff_nll_temp,
        "by_difficulty_nll_bcal": diff_nll_bcal,
    }


@torch.no_grad()
def run_eval(args) -> dict[str, Any]:
    catalog = FeatureCatalog.load(args.catalog)
    catalog_sha = catalog.catalog_sha256 or catalog.compute_sha256()
    records, data_fp = load_round3_records(
        args.samples,
        expected_catalog_sha256=catalog_sha,
        expected_db_version=catalog.db_version or None,
    )
    splits, split_digest = split_by_parent_state(records, seed=args.split_seed)
    sealed_recs = splits["sealed"]
    if not sealed_recs:
        raise ValueError("Evaluation requires a nonempty sealed split (e.g. s4_eval and/or relabel_3an sealed rows)")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if ckpt.get("catalog_sha256") and ckpt["catalog_sha256"] != catalog_sha:
        raise ValueError(
            f"Checkpoint catalog_sha256 ({ckpt['catalog_sha256']}) differs from --catalog ({catalog_sha})"
        )
    if not args.allow_split_mismatch and ckpt.get("split_digest") and ckpt["split_digest"] != split_digest:
        raise ValueError(
            f"Checkpoint split_digest ({ckpt['split_digest']}) differs from current samples ({split_digest}); "
            "pass --allow-split-mismatch to evaluate cross-split/cross-regime checkpoints."
        )

    config = CriticConfig.from_dict(ckpt["config"], catalog)
    device = torch.device(args.device)
    amp_dtype: torch.dtype | None = None
    if device.type == "cuda":
        if args.amp_dtype == "bf16" and torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
        elif args.amp_dtype in ("fp16", "bf16"):
            amp_dtype = torch.float16

    model = TwoTowerBattleCritic(config).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    bucket_cal = ckpt.get("bucket_calibration")
    temperature = float(model.log_temperature.clamp(-4.0, 4.0).exp().item())

    bs = args.batch_size or config.batch_size
    nw = args.num_workers
    sealed_loader = DataLoader(
        Round3Dataset(catalog, sealed_recs, config, training=False),
        batch_size=bs, shuffle=False, collate_fn=collate_battle_batch, num_workers=nw,
    )
    sealed_utility = evaluate_utility_metrics(model, sealed_loader, device, amp_dtype, catalog=catalog)
    full_pred = _collect_sealed_predictions(model, sealed_loader, device, amp_dtype, bucket_cal)

    # Identify S4 / non-unknown_normal sealed rows (prefer explicit r4_set_s4_eval on CN, else all non-unknown_normal)
    s4_explicit = [r for r in sealed_recs if r["sample"].round_id == "r4_set_s4_eval"]
    s4_recs = s4_explicit if s4_explicit else [r for r in sealed_recs if r["sample"].bucket != "unknown_normal"]
    if s4_recs:
        s4_loader = DataLoader(
            Round3Dataset(catalog, s4_recs, config, training=False),
            batch_size=bs, shuffle=False, collate_fn=collate_battle_batch, num_workers=nw,
        )
        s4_pred = _collect_sealed_predictions(model, s4_loader, device, amp_dtype, bucket_cal)
        masked_s4_recs = [{**r, "sample": replace(r["sample"], alpha_rupee=None)} for r in s4_recs]
        s4_masked_loader = DataLoader(
            Round3Dataset(catalog, masked_s4_recs, config, training=False),
            batch_size=bs, shuffle=False, collate_fn=collate_battle_batch, num_workers=nw,
        )
        s4_masked = _collect_sealed_predictions(model, s4_masked_loader, device, amp_dtype, bucket_cal)
    else:
        s4_pred = full_pred
        s4_masked = None

    by_diff_raw = {k: dict(v) for k, v in s4_pred["by_difficulty_raw"].items()}
    by_diff_temp = {k: dict(v) for k, v in s4_pred["by_difficulty_temp"].items()}
    by_diff_bcal = {k: dict(v) for k, v in s4_pred["by_difficulty_bcal"].items()}
    if s4_masked is not None:
        for d_map, m_key in (
            (by_diff_raw, "by_difficulty_nll_raw"),
            (by_diff_temp, "by_difficulty_nll_temp"),
            (by_diff_bcal, "by_difficulty_nll_bcal"),
        ):
            for d_key, m_nll in s4_masked[m_key].items():
                if d_key in d_map and "nll" in d_map[d_key]:
                    d_map[d_key]["gold_masked_nll"] = m_nll
                    d_map[d_key]["gold_masked_delta_nll"] = float(m_nll - d_map[d_key]["nll"])

    bcal_gate = evaluate_bcal_gate(
        s4_pred["nll_temp"],
        s4_pred["nll_bcal"],
        s4_pred["by_difficulty_nll_temp"],
        s4_pred["by_difficulty_nll_bcal"],
    )

    epistemic_summary: dict[str, Any] | None = None
    if full_pred["epi"] is not None:
        epi_np = full_pred["epi"].numpy().astype(np.float64)
        abs_err = np.abs(full_pred["probs_bcal"][:, 0].numpy().astype(np.float64)
                         - full_pred["targets"][:, 0].numpy().astype(np.float64))
        by_b: dict[str, dict[str, Any]] = {}
        buckets_arr = full_pred["buckets"]
        for bname in sorted(set(buckets_arr)):
            idxs = [i for i, b in enumerate(buckets_arr) if b == bname]
            eb = epi_np[idxs]
            ab = abs_err[idxs]
            by_b[bname] = {
                "mean": float(np.mean(eb)),
                "p90": float(np.percentile(eb, 90)),
                "corr_abs_err": _safe_pearson(eb, ab),
            }
        epistemic_summary = {
            "min": float(np.min(epi_np)),
            "p10": float(np.percentile(epi_np, 10)),
            "p50": float(np.percentile(epi_np, 50)),
            "mean": float(np.mean(epi_np)),
            "p90": float(np.percentile(epi_np, 90)),
            "p99": float(np.percentile(epi_np, 99)),
            "max": float(np.max(epi_np)),
            "frac_gt_002": float(np.mean(epi_np > 0.02)),
            "pearson_with_abs_err": _safe_pearson(epi_np, abs_err),
            "spearman_with_abs_err": _safe_spearman(epi_np, abs_err),
            "by_bucket": by_b,
        }

    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "catalog_sha256": catalog_sha,
        "db_version": catalog.db_version,
        "data_fingerprint": data_fp,
        "split_digest": split_digest,
        "sealed_total": len(sealed_recs),
        "s4_sealed_count": len(s4_recs),
        "by_round": dict(Counter(r["sample"].round_id for r in sealed_recs)),
        "by_bucket": dict(Counter(r["sample"].bucket for r in sealed_recs)),
        "by_difficulty_counts": {str(k): v for k, v in sorted(Counter(int(r["sample"].difficulty) for r in sealed_recs).items())},
        "temperature": temperature,
        "nll_raw": full_pred["nll_raw"],
        "nll_temp": full_pred["nll_temp"],
        "nll_bcal": full_pred["nll_bcal"],
        "sealed_utility": sealed_utility,
        "s4_nll_raw": s4_pred["nll_raw"],
        "s4_nll_temp": s4_pred["nll_temp"],
        "s4_nll_bcal": s4_pred["nll_bcal"],
        "s4_eval_raw": s4_pred["eval_raw"],
        "s4_eval_temp": s4_pred["eval_temp"],
        "s4_eval_bcal": s4_pred["eval_bcal"],
        "by_difficulty": {
            "raw": by_diff_raw,
            "temp": by_diff_temp,
            "bcal": by_diff_bcal,
        },
        "by_difficulty_bucket": {
            "raw": s4_pred["by_difficulty_bucket_raw"],
            "temp": s4_pred["by_difficulty_bucket_temp"],
            "bcal": s4_pred["by_difficulty_bucket_bcal"],
        },
        "bcal_gate": bcal_gate,
    }
    if getattr(args, "bcal_gate", False):
        report["recommended_bucket_calibration"] = (
            bucket_cal if (bcal_gate["passed"] and bucket_cal is not None)
            else make_identity_bucket_calibration(bucket_cal, bucket_names=ALL_BUCKETS)
        )
    if s4_masked is not None:
        report.update({
            "s4_gold_masked_nll_raw": s4_masked["nll_raw"],
            "s4_gold_masked_nll_temp": s4_masked["nll_temp"],
            "s4_gold_masked_nll_bcal": s4_masked["nll_bcal"],
            "s4_gold_masked_delta_nll_raw": float(s4_masked["nll_raw"] - s4_pred["nll_raw"]),
            "s4_gold_masked_delta_nll_temp": float(s4_masked["nll_temp"] - s4_pred["nll_temp"]),
            "s4_gold_masked_delta_nll_bcal": float(s4_masked["nll_bcal"] - s4_pred["nll_bcal"]),
            "s4_gold_masked_raw_global": s4_masked["eval_raw"]["global"],
            "s4_gold_masked_temp_global": s4_masked["eval_temp"]["global"],
            "s4_gold_masked_bcal_global": s4_masked["eval_bcal"]["global"],
        })
    if epistemic_summary is not None:
        report["epistemic_std"] = epistemic_summary
    if args.onnx_dir is not None:
        report["onnx_latency"] = _benchmark_onnx_cpu_latency(Path(args.onnx_dir))

    write_json_atomic(Path(args.out), report)
    g_bcal = report["s4_eval_bcal"]["global"]
    print(
        f"[eval] sealed={len(sealed_recs):,} (s4={len(s4_recs):,}) | "
        f"nll raw/temp/bcal={report['nll_raw']:.5f}/{report['nll_temp']:.5f}/{report['nll_bcal']:.5f} | "
        f"bcal_gate={bcal_gate['action']} | "
        f"s4_bcal auroc={g_bcal['auroc']} brier={g_bcal['brier_win']} ece={g_bcal['ece_15']} -> {args.out}"
    )
    return report


def run_export(args) -> None:
    from labyrinth_nn.export.export_onnx import export_onnx

    catalog = FeatureCatalog.load(args.catalog)
    out_dir = Path(args.out_dir)
    bundle_id = getattr(args, "bundle_id", None)
    if bundle_id and catalog.db_version.lower().startswith("tw") and STANDALONE_CN_TOKEN_RE.search(bundle_id):
        raise ValueError(f"TW bundle_id must not contain standalone 'cn' token: {bundle_id!r}")

    ckpt_state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    eval_report_data = (
        json.loads(Path(args.eval_report).read_text(encoding="utf-8"))
        if getattr(args, "eval_report", None) is not None else None
    )
    export_params = inspect.signature(export_onnx).parameters
    export_kwargs: dict[str, Any] = {}
    if bundle_id and "bundle_id" in export_params:
        export_kwargs["bundle_id"] = bundle_id

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir.parent, prefix=f".{out_dir.name}.export.") as staging:
        stage_dir = Path(staging)
        manifest = export_onnx(args.checkpoint, catalog, stage_dir, **export_kwargs)
        total_bytes = sum((stage_dir / n).stat().st_size for n in ("tower_a.onnx", "tower_b.onnx"))
        max_bytes = int(getattr(args, "max_onnx_bytes", 0) or 0)
        if max_bytes > 0 and total_bytes >= max_bytes:
            raise ValueError(f"Exported ONNX towers ({total_bytes:,} B) exceed gate (< {max_bytes:,} B)")
        if float(manifest["validation"]["max_abs_diff"]) >= 1e-4:
            raise ValueError(f"ONNX max_abs_diff ({manifest['validation']['max_abs_diff']}) >= 1e-4")

        manifest_modified = False
        if bundle_id and "bundle_id" not in manifest:
            manifest["bundle_id"] = bundle_id
            manifest_modified = True
        if catalog.db_version and "db_version" not in manifest:
            manifest["db_version"] = catalog.db_version
            manifest_modified = True
        effective_bcal = ckpt_state.get("bucket_calibration")
        if (getattr(args, "bcal_gate", False)
                and eval_report_data is not None
                and isinstance(eval_report_data.get("bcal_gate"), dict)
                and not eval_report_data["bcal_gate"].get("passed", True)):
            effective_bcal = make_identity_bucket_calibration(
                manifest.get("tower_b", {}).get("bucket_calibration") or effective_bcal,
                bucket_names=ALL_BUCKETS,
            )
            manifest.setdefault("tower_b", {})["bucket_calibration"] = effective_bcal
            manifest_modified = True
        if manifest_modified:
            write_json_atomic(stage_dir / "manifest.json", manifest)

        shutil.copy2(args.catalog, stage_dir / "feature_pack.json")
        eval_summary: dict[str, Any] = {
            "format": manifest["format"],
            "preset": ckpt_state.get("preset"),
            "seed": ckpt_state.get("seed"),
            "best_epoch": ckpt_state.get("epoch"),
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "catalog_sha256": catalog.catalog_sha256 or catalog.compute_sha256(),
            "data_fingerprint": ckpt_state.get("data_fingerprint"),
            "split_digest": ckpt_state.get("split_digest"),
            "temperature_fit": ckpt_state.get("temperature_fit"),
            "bucket_calibration": effective_bcal,
            "val_select_metrics": ckpt_state.get("val_metrics"),
            "val_calib_metrics": ckpt_state.get("val_calib_metrics"),
            "onnx_validation": manifest["validation"],
            "onnx_total_bytes": total_bytes,
        }
        if bundle_id:
            eval_summary["bundle_id"] = bundle_id
        if catalog.db_version:
            eval_summary["db_version"] = catalog.db_version
        if ckpt_state.get("epistemic_head_status") is not None:
            eval_summary["epistemic_head_status"] = ckpt_state["epistemic_head_status"]
        if ckpt_state.get("bcal_gate") is not None:
            eval_summary["bcal_gate"] = ckpt_state["bcal_gate"]
        if ckpt_state.get("warm_start") is not None:
            eval_summary["warm_start"] = ckpt_state["warm_start"]
        if eval_report_data is not None:
            eval_summary["sealed_eval_report"] = eval_report_data
        write_json_atomic(stage_dir / "eval_summary.json", eval_summary)

        bundle_files = ("tower_a.onnx", "tower_b.onnx", "manifest.json", "golden_io.json",
                        "feature_pack.json", "eval_summary.json")
        sums_lines = [f"{sha256_file(stage_dir / name)}  {name}" for name in bundle_files]
        sums_stage = stage_dir / "SHA256SUMS.txt"
        sums_stage.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

        out_dir.mkdir(parents=True, exist_ok=True)
        for name in (*bundle_files, "SHA256SUMS.txt"):
            os.replace(stage_dir / name, out_dir / name)

    sums_path = out_dir / "SHA256SUMS.txt"
    total_mb = total_bytes / (1024 * 1024)
    print(f"[export] format={manifest['format']} total={total_bytes:,} B ({total_mb:.2f} MiB) "
          f"max_abs_diff={manifest['validation']['max_abs_diff']:.3e} "
          f"SHA256SUMS={sha256_file(sums_path)[:12]} -> {out_dir}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--preset", choices=sorted(PRESETS), required=True)
    p_tr.add_argument("--catalog", type=Path, required=True)
    p_tr.add_argument("--samples", type=Path, nargs="+", required=True)
    p_tr.add_argument("--out-dir", type=Path, required=True)
    p_tr.add_argument("--distill-targets", type=Path, default=None)
    p_tr.add_argument("--distill-kl-weight", type=float, default=0.35)
    p_tr.add_argument("--distill-time-weight", type=float, default=0.25)
    p_tr.add_argument("--distill-epistemic-weight", type=float, default=0.15)
    p_tr.add_argument("--distill-cluster-weight", type=float, default=0.20)
    p_tr.add_argument("--seed", type=int, default=43)
    p_tr.add_argument("--split-seed", type=int, default=42)
    p_tr.add_argument("--epochs", type=int, default=None)
    p_tr.add_argument("--batch-size", type=int, default=None)
    p_tr.add_argument("--lr", type=float, default=None)
    p_tr.add_argument("--patience", type=int, default=5)
    p_tr.add_argument("--r3a-upsample", type=int, default=2)
    p_tr.add_argument("--r3an-upsample", type=int, default=8)
    p_tr.add_argument("--select-by", choices=("utility", "nll"), default="utility")
    p_tr.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p_tr.add_argument("--amp-dtype", choices=("bf16", "fp16", "none"), default="bf16")
    p_tr.add_argument("--num-workers", type=int, default=4)
    p_tr.add_argument("--max-steps", type=int, default=0)
    p_tr.add_argument("--auto-resume", action="store_true")
    p_tr.add_argument("--init-from-checkpoint", type=Path, default=None,
                      help="Warm-start model weights from an earlier checkpoint using ID-based embedding remapping")
    p_tr.add_argument("--init-from-catalog", type=Path, default=None,
                      help="Feature pack JSON matching --init-from-checkpoint (required with --init-from-checkpoint)")
    p_tr.add_argument("--bcal-gate", action=argparse.BooleanOptionalAction, default=None,
                      help="Gate non-identity bucket_calibration out-of-sample on val_select (default: auto-on for TW, off for CN)")

    p_tt = sub.add_parser("make-teacher-targets")
    p_tt.add_argument("--catalog", type=Path, required=True)
    p_tt.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    p_tt.add_argument("--samples", type=Path, nargs="+", required=True)
    p_tt.add_argument("--out", type=Path, required=True)
    p_tt.add_argument("--split-seed", type=int, default=42)
    p_tt.add_argument("--batch-size", type=int, default=512)
    p_tt.add_argument("--num-workers", type=int, default=4)
    p_tt.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--catalog", type=Path, required=True)
    p_ev.add_argument("--checkpoint", type=Path, required=True)
    p_ev.add_argument("--samples", type=Path, nargs="+", required=True)
    p_ev.add_argument("--out", type=Path, required=True)
    p_ev.add_argument("--onnx-dir", type=Path, default=None,
                      help="Optional exported ONNX v3 directory for single-thread CPU latency & size checks")
    p_ev.add_argument("--split-seed", type=int, default=42)
    p_ev.add_argument("--batch-size", type=int, default=512)
    p_ev.add_argument("--num-workers", type=int, default=2)
    p_ev.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p_ev.add_argument("--amp-dtype", choices=("bf16", "fp16", "none"), default="bf16")
    p_ev.add_argument("--allow-split-mismatch", action="store_true")
    p_ev.add_argument("--bcal-gate", action="store_true",
                      help="Emit recommended_bucket_calibration using the sealed NLL global + >=3/4 difficulty gate")

    p_ex = sub.add_parser("export")
    p_ex.add_argument("--catalog", type=Path, required=True)
    p_ex.add_argument("--checkpoint", type=Path, required=True)
    p_ex.add_argument("--out-dir", type=Path, required=True)
    p_ex.add_argument("--bundle-id", type=str, default=None,
                      help="Optional bundle identifier written into manifest.json & eval_summary.json (TW forbids standalone 'cn')")
    p_ex.add_argument("--max-onnx-bytes", type=int, default=0,
                      help="Optional hard upper bound on tower_a.onnx + tower_b.onnx bytes (e.g. 10000000)")
    p_ex.add_argument("--eval-report", type=Path, default=None,
                      help="Optional sealed eval JSON report to embed in eval_summary.json")
    p_ex.add_argument("--bcal-gate", action="store_true",
                      help="With --eval-report, fall back to identity bucket_calibration in manifest.json when sealed bcal_gate fails")

    args = ap.parse_args(argv)
    if args.mode == "train":
        run_train(args)
    elif args.mode == "make-teacher-targets":
        run_make_teacher_targets(args)
    elif args.mode == "eval":
        run_eval(args)
    elif args.mode == "export":
        run_export(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
