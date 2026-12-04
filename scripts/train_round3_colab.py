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
import json
import math
import os
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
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
    batch_to_device,
    compute_critic_loss,
    fit_bucket_calibration,
    fit_temperature,
)

ALL_BUCKETS = ("normal", "unknown_normal", "other_ex", "robot_ex", "special_dual_ex", "boss_3f_d5", "boss_5f_d5")
SPLIT_RANK = {"train": 0, "val": 1, "val_select": 2, "val_calib": 3, "sealed": 4}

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
}


def compute_parent_state_id(row: dict[str, Any]) -> str:
    """Always recompute canonical wave-free physical parent ID from row content (rejecting forged aliases)."""
    payload = {
        "area": int(row.get("area", 0)),
        "difficulty": int(row.get("difficulty", 5)),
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


def _iter_verified_source_rows(paths: list[Path]) -> tuple[list[dict[str, Any]], str]:
    """Loads all input sources with manifest/lock verification and returns (rows, data_fingerprint)."""
    all_rows: list[dict[str, Any]] = []
    fingerprints: list[tuple[str, str]] = []

    for p in paths:
        if p.is_dir():
            if (p / "s4_input_lock.json").is_file():
                s4_rows, s4_fp = _iter_s4_locked_rows(p)
                all_rows.extend(s4_rows)
                fingerprints.extend(s4_fp)
                continue
            r3_manifests = [p / n for n in ("stage3a.manifest.json", "stage3an.manifest.json", "stage3b.manifest.json")
                            if (p / n).is_file()]
            if r3_manifests:
                for mp in r3_manifests:
                    m = json.loads(mp.read_text(encoding="utf-8"))
                    for sname, smeta in sorted(m.get("shards", {}).items()):
                        fp = p / sname
                        if not fp.is_file():
                            raise FileNotFoundError(f"Manifest-listed Round 3 shard missing: {fp}")
                        sha = sha256_file(fp)
                        if sha != smeta["sha256"]:
                            raise ValueError(f"Round 3 shard SHA-256 mismatch: {fp}")
                        fingerprints.append((sname, sha))
                        cnt = 0
                        with gzip.open(fp, "rt", encoding="utf-8") as fh:
                            for line in fh:
                                if line.strip():
                                    all_rows.append(json.loads(line))
                                    cnt += 1
                        if cnt != int(smeta["rows"]):
                            raise ValueError(f"Round 3 shard row count mismatch: {fp}")
                continue
            files = sorted(list(p.glob("*.jsonl")) + list(p.glob("*.jsonl.gz")))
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


def load_round3_records(paths: list[Path]) -> tuple[list[dict[str, Any]], str]:
    """Loads verified rows, recomputes canonical parent_state_id, and deduplicates with split precedence."""
    raw_rows, data_fp = _iter_verified_source_rows(paths)
    by_sid: dict[str, dict[str, Any]] = {}

    for raw in raw_rows:
        sid = str(raw["sample_id"])
        counts = raw.get("outcome_counts") or [0, 0, 0]
        if sum(counts) <= 0:
            continue
        pid = compute_parent_state_id(raw)
        exp_split = _normalize_explicit_split(raw.get("split"))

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
                round_id=str(raw.get("round_id", "")),
                source=str(raw.get("source", "sim")),
                db_version=str(raw.get("db_version", "")),
                quest_id=int(raw["quest_id"]),
                canonical_wave_sig=str(raw.get("canonical_wave_sig", "")),
                bucket=str(raw["bucket"]),
                area=int(raw["area"]),
                difficulty=int(raw.get("difficulty", 5)),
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
    return list(by_sid.values()), data_fp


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
        if sample.round_id == "r3an":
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
            rep = r3an_upsample if rd == "r3an" else (r3a_upsample if rd in ("r3a", "r3b") else 1)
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
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    by_ctx: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    total_ce = 0.0
    total_n = 0
    time_abs_errs = []
    time_in_90pi = []
    miyako_abs_errs = []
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

            for i in range(len(probs)):
                if has_t[i] and tgt[i, 0] >= 0.5:
                    err = abs(t_pred[i] - t_tgt[i])
                    time_abs_errs.append(err * 90.0)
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
                if bucket == "boss_5f_d5":
                    return 2000.0 * r["p_tgt"] + 100.0 * r["p_tgt"] * r["t_tgt"]
                base = 2300.0 if bucket == "boss_3f_d5" else (300.0 if "ex" in bucket else 0.0)
                return r["p_tgt"] * (base + 900.0 * r["t_tgt"])
            oracle_val = max(true_val(r) for r in rows)
            coin_regs.append(max(0.0, oracle_val - true_val(pick)))
            for a_i in range(len(rows)):
                for b_i in range(a_i + 1, len(rows)):
                    ra, rb = rows[a_i], rows[b_i]
                    if abs(ra["p_tgt"] - rb["p_tgt"]) >= 0.15:
                        wp_tot += 1
                        if (ra["p_pred"] - rb["p_pred"]) * (ra["p_tgt"] - rb["p_tgt"]) > 0:
                            wp_ok += 1
                    if ra["has_t"] and rb["has_t"] and min(ra["p_tgt"], rb["p_tgt"]) >= 0.5 and abs(ra["t_tgt"] - rb["t_tgt"]) >= 0.055:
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
    records, data_fp = load_round3_records(args.samples)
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

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    total_steps = config.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(total_steps, config.warmup_ratio, config.min_lr_ratio)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = out_dir / "last.pt"
    best_ckpt = out_dir / "best.pt"
    start_epoch = 0
    best_score = float("inf")
    best_epoch = -1
    history: list[dict[str, Any]] = []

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
        print(f"[resume] Verified provenance & resumed at epoch {start_epoch}, best_score={best_score:.2f} (ep {best_epoch})")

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

        val_metrics = evaluate_utility_metrics(model, val_sel_loader, device, amp_dtype)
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
    calib_metrics = evaluate_utility_metrics(model, val_cal_loader, device, amp_dtype)
    best_state["model"] = model.state_dict()
    best_state["temperature_fit"] = temp_fit
    best_state["bucket_calibration"] = bucket_cal
    best_state["val_calib_metrics"] = calib_metrics
    best_state["history"] = history
    _atomic_torch_save(best_state, best_ckpt)
    write_json_atomic(out_dir / "train_summary.json", {
        **{k: provenance[k] for k in ("catalog_sha256", "data_fingerprint", "split_digest", "preset")},
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "temperature_fit": temp_fit,
        "bucket_calibration": bucket_cal,
        "val_select_metrics": best_state["val_metrics"],
        "val_calib_metrics": calib_metrics,
        "history": history,
    })
    print(f"[done] Saved calibrated best checkpoint -> {best_ckpt} (T={temp_fit['temperature']:.4f})")


@torch.no_grad()
def run_make_teacher_targets(args) -> None:
    catalog = FeatureCatalog.load(args.catalog)
    catalog_sha = catalog.catalog_sha256 or catalog.compute_sha256()
    records, data_fp = load_round3_records(args.samples)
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


def run_export(args) -> None:
    from labyrinth_nn.export.export_onnx import export_onnx

    catalog = FeatureCatalog.load(args.catalog)
    out_dir = Path(args.out_dir)
    ckpt_state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    manifest = export_onnx(args.checkpoint, catalog, out_dir)
    shutil.copy2(args.catalog, out_dir / "feature_pack.json")
    eval_summary = {
        "format": manifest["format"],
        "preset": ckpt_state.get("preset"),
        "seed": ckpt_state.get("seed"),
        "best_epoch": ckpt_state.get("epoch"),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "catalog_sha256": catalog.catalog_sha256 or catalog.compute_sha256(),
        "data_fingerprint": ckpt_state.get("data_fingerprint"),
        "split_digest": ckpt_state.get("split_digest"),
        "temperature_fit": ckpt_state.get("temperature_fit"),
        "bucket_calibration": ckpt_state.get("bucket_calibration"),
        "val_select_metrics": ckpt_state.get("val_metrics"),
        "val_calib_metrics": ckpt_state.get("val_calib_metrics"),
        "onnx_validation": manifest["validation"],
    }
    write_json_atomic(out_dir / "eval_summary.json", eval_summary)
    total_mb = sum((out_dir / n).stat().st_size for n in ("tower_a.onnx", "tower_b.onnx")) / (1024 * 1024)
    print(f"[export] format={manifest['format']} total={total_mb:.2f} MiB max_abs_diff={manifest['validation']['max_abs_diff']:.3e} -> {out_dir}")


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

    p_tt = sub.add_parser("make-teacher-targets")
    p_tt.add_argument("--catalog", type=Path, required=True)
    p_tt.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    p_tt.add_argument("--samples", type=Path, nargs="+", required=True)
    p_tt.add_argument("--out", type=Path, required=True)
    p_tt.add_argument("--split-seed", type=int, default=42)
    p_tt.add_argument("--batch-size", type=int, default=512)
    p_tt.add_argument("--num-workers", type=int, default=4)
    p_tt.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    p_ex = sub.add_parser("export")
    p_ex.add_argument("--catalog", type=Path, required=True)
    p_ex.add_argument("--checkpoint", type=Path, required=True)
    p_ex.add_argument("--out-dir", type=Path, required=True)

    args = ap.parse_args(argv)
    if args.mode == "train":
        run_train(args)
    elif args.mode == "make-teacher-targets":
        run_make_teacher_targets(args)
    elif args.mode == "export":
        run_export(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
