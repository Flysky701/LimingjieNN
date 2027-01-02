"""Resumable CN 202612111840 pure SET mode simulator collector for Round 4 NN training & sealed eval.

Supports five independent, manifest-verified, resumable sub-modes (all strictly pure SET:
IsAutoMode=False, IsSetMode=True, IsSemanMode=False):
  1. relabel_3a   : Re-simulate all Stage 3A contexts (24k ctx x 16 teams) under pure SET,
                    recomputing anchor/confirm selection, policy_state_value_*, and win_rem_time_std.
  2. relabel_3an  : Re-simulate all Stage 3A-N parent states (1k parents x 8 teams) under pure SET,
                    recomputing Horvitz-Thompson unknown_normal outcomes and 4-cluster win probabilities.
  3. explore_set  : 96,000 sub-run SET-native candidate exploration (2,000 non-sealed stratified contexts
                    x 16 new teams strictly outside the old AUTO pool x 3 fixed seeds).
  4. new_units    : Targeted counterfactual sampling (~2,500 contexts x 8 teams x 6 seeds = 120k sub-runs)
                    for 2 new units (136301, 136401), 5 UE1/UE2 updated units (114401, 114501, 129501,
                    132801, 132901), and 3 newly unlocked units (136001, 136201, 137401).
  5. s4_eval      : Re-simulate locked S4 evaluation folds (default: test -> sealed 22,419 rows) under pure
                    SET while strictly verifying and preserving s4_input_lock.json parent-state isolation.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import math
import os
import random
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from labyrinth_nn.active_mining.identity import (
    build_s2_holdout_registry,
    semantic_context_sha256,
    sha256_file,
    write_json_atomic,
)
from labyrinth_nn.catalog.schema import FeatureCatalog
from labyrinth_nn.data.sample_schema import BattleSample, SingleRunResult, aggregate_runs
from labyrinth_nn.data.sim_client import SimClient, SimulationConfig, SimulationError, SimulationTimeoutError

FOCUS_UNITS_NEW = (136301, 136401)
FOCUS_UNITS_UE_CHANGED = (114401, 114501, 129501, 132801, 132901)
FOCUS_UNITS_NEWLY_UNLOCKED = (136001, 136201, 137401)
NEW_AND_UPDATED_FOCUS_UNITS = FOCUS_UNITS_NEW + FOCUS_UNITS_UE_CHANGED + FOCUS_UNITS_NEWLY_UNLOCKED

MIYAKO_SUFFIX = 12601
PHYS_WALL_SUFFIXES = frozenset({11501, 12201, 13101})
BLUE_GOLEM_SUFFIXES = frozenset({11801, 12001, 12101, 12701, 13401, 13501})

DEFAULT_EXPLORE_QUOTAS: dict[str, int] = {
    "normal": 666,
    "other_ex": 250,
    "robot_ex": 208,
    "special_dual_ex": 292,
    "boss_3f_d5": 292,
    "boss_5f_d5": 292,
}
DEFAULT_NEW_UNIT_BUCKETS: tuple[str, ...] = (
    "normal", "other_ex", "robot_ex", "special_dual_ex", "boss_3f_d5", "boss_5f_d5",
)
DEFAULT_NEW_UNIT_BUCKET_WEIGHTS: dict[str, float] = {
    "normal": 0.32,
    "other_ex": 0.12,
    "robot_ex": 0.10,
    "special_dual_ex": 0.14,
    "boss_3f_d5": 0.16,
    "boss_5f_d5": 0.16,
}

AREA_ROSTER_RANGE = {1: (7, 12), 2: (10, 16), 3: (13, 22), 4: (17, 28), 5: (20, 36)}
AREA_RELIC_RANGE = {1: (0, 4), 2: (2, 7), 3: (5, 11), 4: (8, 15), 5: (11, 20)}
TIGHT_ROSTER_RANGE = (8, 18)
TIGHT_RELIC_RANGE = (1, 8)

S4_FOLD_TO_SPLIT = {
    "train": "train",
    "val_select": "val_select",
    "val_calib": "val_calib",
    "test": "sealed",
}


def team_sig(team: Sequence[int]) -> str:
    return ",".join(str(int(u)) for u in sorted(team))


def derived_rng(base_seed: int, namespace: str, key: str) -> random.Random:
    digest = hashlib.sha256(f"{base_seed}|{namespace}|{key}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def parent_state_id(
    area: int,
    difficulty: int,
    owned_unit_ids: Sequence[int],
    relic_ids: Sequence[int],
    alpha_rupee: int | None,
    revive_available: bool,
) -> str:
    """Canonical wave-free physical parent state ID matching train_round3_colab.compute_parent_state_id."""
    payload = {
        "area": int(area),
        "difficulty": int(difficulty),
        "owned": sorted(int(u) for u in owned_unit_ids),
        "relics": sorted(int(r) for r in relic_ids),
        "gold": None if alpha_rupee is None else int(alpha_rupee),
        "revive": bool(revive_available),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "ps_" + hashlib.sha256(raw).hexdigest()[:24]


def sample_id_r4(round_id: str, db_version: str, quest_id: int, pid: str, team: Sequence[int], *, tag: str = "") -> str:
    parts = [round_id, db_version, str(int(quest_id)), pid, team_sig(team)]
    if tag:
        parts.append(tag)
    raw = "|".join(parts)
    return "r4_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def recipe_digest(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def validate_pure_set_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly require pure SET mode (IsAutoMode=False, IsSetMode=True, IsSemanMode=False)."""
    auto = profile.get("is_auto_mode")
    set_mode = profile.get("is_set_mode")
    seman = profile.get("is_seman_mode")
    if auto is not False or set_mode is not True or seman is not False:
        raise ValueError(
            "Pure SET collection requires exact profile flags "
            f"is_auto_mode=False, is_set_mode=True, is_seman_mode=False; "
            f"got is_auto_mode={auto!r}, is_set_mode={set_mode!r}, is_seman_mode={seman!r}"
        )
    return dict(profile)


def parse_int_list(text: str) -> list[int]:
    vals = [int(tok.strip()) for tok in text.split(",") if tok.strip()]
    if not vals or len(vals) != len(set(vals)):
        raise ValueError(f"Expected non-empty list of unique integer seeds, got: {text!r}")
    return vals


def parse_quotas(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for part in text.split(","):
        if not part.strip():
            continue
        k, sep, v = part.strip().partition("=")
        if not sep or not k.strip():
            raise ValueError(f"Invalid quota entry: {part!r}")
        out[k.strip()] = int(v.strip())
    if not out or any(v < 0 for v in out.values()):
        raise ValueError(f"Invalid quotas: {text!r}")
    return out


def physical_context_sha256(ctx: Mapping[str, Any]) -> str:
    """DB-version-agnostic physical context hash so cross-version AB benchmark exclusions always match."""
    payload = (
        int(ctx["quest_id"]),
        int(ctx.get("difficulty", 5)),
        int(ctx.get("guild_id", 0)),
        sorted(int(u) for u in ctx["owned_unit_ids"]),
        sorted(int(r) for r in ctx.get("relic_ids", ())),
        None if ctx.get("alpha_rupee") is None else int(ctx["alpha_rupee"]),
    )
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def load_excluded_hashes(paths: Sequence[Path]) -> set[str]:
    hashes: set[str] = set()
    for p in paths:
        if not p.is_file():
            continue
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
        records = raw.get("records")
        if isinstance(records, dict):
            for suite_rows in records.values():
                for row in suite_rows:
                    ctx = row.get("context", row)
                    if "owned_unit_ids" in ctx and "quest_id" in ctx:
                        hashes.add(physical_context_sha256(ctx))
                        if "guild_id" in ctx:
                            hashes.add(semantic_context_sha256(ctx))
        elif isinstance(records, list):
            for row in records:
                ctx = row.get("context", row)
                if "owned_unit_ids" in ctx and "quest_id" in ctx:
                    hashes.add(physical_context_sha256(ctx))
                    if "guild_id" in ctx:
                        hashes.add(semantic_context_sha256(ctx))
    return hashes


class DirLock:
    """Exclusive single-writer lockfile for a collector stage directory."""

    def __init__(self, directory: Path):
        self.path = directory / ".collect.lock"
        self.fd: int | None = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(self.fd, f"pid={os.getpid()} time={time.time():.0f}\n".encode("utf-8"))
        except FileExistsError as exc:
            raise RuntimeError(f"Stage directory is locked by another writer (or stale lock): {self.path}") from exc
        return self

    def __exit__(self, *_exc):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            pass


def _write_gzip_shard(path: Path, rows: Sequence[dict[str, Any]]) -> str:
    tmp = path.with_suffix(f".part.{os.getpid()}")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=4) as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, path)
    return sha256_file(path)


def _sync_shard_to_dir(local_stage_dir: Path, sync_stage_dir: Path | None, shard_name: str, manifest_name: str) -> None:
    if sync_stage_dir is None or sync_stage_dir.resolve() == local_stage_dir.resolve():
        return
    sync_stage_dir.mkdir(parents=True, exist_ok=True)
    for fname in (shard_name, manifest_name):
        src = local_stage_dir / fname
        dst = sync_stage_dir / fname
        tmp = sync_stage_dir / f".{fname}.sync.{os.getpid()}"
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)


def verify_existing_manifest(
    out_dir: Path,
    manifest_path: Path,
    expected_recipe_sha: str,
    id_field: str,
) -> tuple[dict[str, dict[str, Any]], set[str], set[str], int]:
    """Verify committed shards, hashes, row counts, recipe digest, and reject uncommitted orphan shards.

    Returns ``(shards_meta, completed_ids, failed_ids, next_shard_idx)``.
    """
    if not manifest_path.is_file():
        orphans = list(out_dir.glob("*.jsonl.gz"))
        if orphans:
            raise RuntimeError(
                f"Found {len(orphans)} orphan shards without manifest in {out_dir}; clean or inspect first."
            )
        return {}, set(), set(), 0
    prev = json.loads(manifest_path.read_text(encoding="utf-8"))
    if prev.get("recipe_sha256") != expected_recipe_sha:
        raise ValueError(
            f"Resume recipe mismatch in {manifest_path}: existing={prev.get('recipe_sha256')} expected={expected_recipe_sha}"
        )
    shards_meta = dict(prev.get("shards", {}))
    verified_ids: set[str] = set()
    max_idx = -1
    for name, meta in sorted(shards_meta.items()):
        fp = out_dir / name
        if not fp.is_file():
            raise FileNotFoundError(f"Manifest shard missing on disk: {fp}")
        actual_sha = sha256_file(fp)
        if actual_sha != meta["sha256"]:
            raise ValueError(f"Shard SHA-256 mismatch for {fp}: expected {meta['sha256']} got {actual_sha}")
        row_cnt = 0
        with gzip.open(fp, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row_cnt += 1
                    obj = json.loads(line)
                    verified_ids.add(str(obj[id_field]))
        if row_cnt != int(meta["rows"]):
            raise ValueError(f"Shard row count mismatch for {fp}: expected {meta['rows']} got {row_cnt}")
        stem = name.replace(".jsonl.gz", "")
        num = stem.rsplit("_", 1)[-1]
        if num.isdigit():
            max_idx = max(max_idx, int(num))
    extra_shards = {p.name for p in out_dir.glob("*.jsonl.gz")} - set(shards_meta)
    if extra_shards:
        raise RuntimeError(f"Found uncommitted orphan shards in {out_dir}: {sorted(extra_shards)}")
    failed_ids = set(str(x) for x in prev.get("failed_ids", ()))
    return shards_meta, verified_ids, failed_ids, max_idx + 1


def load_verified_manifest_rows(stage_dir: Path, manifest_name: str) -> tuple[list[dict[str, Any]], str]:
    """Read and SHA-256/row-count verify every shard listed in a prior stage manifest."""
    mp = stage_dir / manifest_name
    if not mp.is_file():
        raise FileNotFoundError(f"Required source manifest not found: {mp}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for name, meta in sorted(manifest.get("shards", {}).items()):
        fp = stage_dir / name
        if not fp.is_file():
            raise FileNotFoundError(f"Source manifest shard missing: {fp}")
        if sha256_file(fp) != meta["sha256"]:
            raise ValueError(f"Source shard SHA-256 mismatch: {fp}")
        cnt = 0
        with gzip.open(fp, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
                    cnt += 1
        if cnt != int(meta["rows"]):
            raise ValueError(f"Source shard row count mismatch: {fp}")
    return rows, sha256_file(mp)


def load_s4_locked_folds(
    s4_dir: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, set[str]], str]:
    """Verify s4_input_lock.json and recover exact S4 folds without modifying s4_dir.

    Strictly checks shard SHA-256s, row counts, S2 holdout registry split SHA-256, exact fold sizes,
    and canonical parent_state_id disjointness across all four folds (train, val_select, val_calib, sealed).
    """
    lock_path = s4_dir / "s4_input_lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError(f"S4 lock file not found: {lock_path}")
    lock_bytes = lock_path.read_bytes()
    lock_sha = hashlib.sha256(lock_bytes).hexdigest()
    lock = json.loads(lock_bytes.decode("utf-8"))

    s2_samples: list[BattleSample] = []
    s3_samples: list[BattleSample] = []
    raw_by_sid: dict[str, dict[str, Any]] = {}
    for shard in lock["ordered_shards"]:
        fp = s4_dir / shard["archive_name"]
        data = fp.read_bytes()
        if hashlib.sha256(data).hexdigest() != shard["sha256"]:
            raise ValueError(f"S4 frozen shard SHA-256 mismatch: {fp}")
        shard_rows = []
        for line in data.splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            raw.pop("runs", None)
            bs = BattleSample.from_dict(raw)
            shard_rows.append(bs)
            raw_by_sid[bs.sample_id] = raw
        if len(shard_rows) != int(shard["rows"]):
            raise ValueError(f"S4 frozen shard row count mismatch: {fp}")
        (s2_samples if shard["source"] == "s2" else s3_samples).extend(shard_rows)

    _, folds = build_s2_holdout_registry(
        s2_samples,
        catalog_sha256=lock["catalog_sha256"],
        expected_split_sha256=lock["s2_split_sha256"],
    )
    if len(s2_samples) != int(lock["s2_rows"]) or len(s2_samples) + len(s3_samples) != int(lock["total_rows"]):
        raise ValueError("S4 source row totals differ from s4_input_lock.json")
    folds["train"].extend(sorted(s3_samples, key=lambda s: (s.sample_id, s.physical_state_key())))
    counts = {k: len(v) for k, v in folds.items()}
    if counts != lock["folds"]:
        raise ValueError(f"Reconstructed S4 folds {counts} differ from lock {lock['folds']}")

    folds_rows: dict[str, list[dict[str, Any]]] = {}
    fold_pids: dict[str, set[str]] = {}
    for orig_fold, samples in folds.items():
        mapped = S4_FOLD_TO_SPLIT[orig_fold]
        out_list: list[dict[str, Any]] = []
        pids: set[str] = set()
        for s in samples:
            raw = dict(raw_by_sid[s.sample_id])
            pid = parent_state_id(
                raw["area"],
                raw.get("difficulty", 5),
                raw["owned_unit_ids"],
                raw.get("relic_ids", ()),
                raw.get("alpha_rupee"),
                bool(raw.get("revive_available", False)),
            )
            raw["parent_state_id"] = pid
            raw["source_s4_fold"] = orig_fold
            raw["split"] = mapped
            pids.add(pid)
            out_list.append(raw)
        folds_rows[mapped] = out_list
        fold_pids[mapped] = pids

    # Enforce strict sealed parent-state isolation across folds.
    for other in ("train", "val_select", "val_calib"):
        overlap = fold_pids["sealed"] & fold_pids[other]
        if overlap:
            raise RuntimeError(f"S4 parent_state_id leakage between sealed and {other}: {len(overlap)} parents")
    return folds_rows, fold_pids, lock_sha


class FastSimPool:
    """Pipelined concurrent simulator pool with strict seed-echo verification and per-item fault isolation."""

    def __init__(
        self,
        base_url: str,
        catalog: FeatureCatalog,
        profile: Mapping[str, Any],
        *,
        batch_size: int = 32,
        workers: int = 8,
        calc_stats: int = 1,
        need_once: bool = False,
    ):
        self.profile = validate_pure_set_profile(profile)
        self.base_url = base_url.rstrip("/")
        self.client = SimClient(self.base_url, catalog, self.profile)
        self.catalog = catalog
        self.batch_size = max(1, int(batch_size))
        self.workers = max(1, int(workers))
        self.calc_stats = int(calc_stats)
        self.need_once = bool(need_once)
        self.total_sims = 0
        self.total_retries = 0
        self.total_isolated_failures = 0
        self._lock = threading.Lock()

    def check_ready(self, timeout_sec: float = 10.0) -> None:
        url = f"{self.base_url}/simulate"
        req = urllib.request.Request(
            url, method="POST", data=b"[]",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                if resp.status == 200:
                    return
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 422):
                return
            raise RuntimeError(f"Simulator at {url} returned HTTP {exc.code}") from exc
        except Exception as exc:
            raise RuntimeError(f"Simulator at {url} is unreachable: {exc}") from exc

    def warmup_all(self) -> None:
        valid = self.catalog.sorted_unit_ids()
        q_norm = next(q for q in self.catalog.quests.values() if q.bucket == "normal" and q.area == 1)
        teams = [valid[i : i + 5] for i in range(0, len(valid) - 4, 5)]
        if len(valid) % 5:
            teams.append(valid[-5:])
        cfgs: list[SimulationConfig] = [
            SimulationConfig(
                quest=q_norm, team_unit_ids=t, owned_unit_ids=t, relic_ids=[], alpha_rupee=0,
                difficulty=5, runs=1, calc_stats=self.calc_stats, need_once_result=self.need_once,
                use_fixed_random_seed=True, run_seeds=[30001],
            )
            for t in teams
        ]
        seen_sig: set[str] = set()
        t0_team = valid[:5]
        for q in sorted(self.catalog.quests.values(), key=lambda x: x.quest_id):
            if q.canonical_wave_sig not in seen_sig:
                seen_sig.add(q.canonical_wave_sig)
                cfgs.append(SimulationConfig(
                    quest=q, team_unit_ids=t0_team, owned_unit_ids=t0_team, relic_ids=[], alpha_rupee=0,
                    difficulty=5, runs=1, calc_stats=self.calc_stats, need_once_result=self.need_once,
                    use_fixed_random_seed=True, run_seeds=[30001],
                ))
        failed = 0
        for i in range(0, len(cfgs), 16):
            chunk = cfgs[i : i + 16]
            try:
                self.client.simulate_batch_single_runs(chunk)
            except Exception:
                for single in chunk:
                    try:
                        self.client.simulate_batch_single_runs([single])
                    except Exception:
                        failed += 1
        print(f"[warmup] Warmed {len(valid)} units + {len(seen_sig)} unique waves (single-threaded, failed={failed}).")

    @staticmethod
    def _verify_groups(cfgs: Sequence[SimulationConfig], groups: Sequence[Sequence[SingleRunResult]]) -> None:
        if len(groups) != len(cfgs):
            raise SimulationError(f"Group count mismatch: expected {len(cfgs)}, got {len(groups)}")
        for cfg, grp in zip(cfgs, groups, strict=True):
            if len(grp) != cfg.runs:
                raise SimulationError(
                    f"Run count mismatch for quest {cfg.quest.quest_id}: expected {cfg.runs}, got {len(grp)}"
                )
            if cfg.run_seeds is not None:
                got_seeds = [int(r.seed) for r in grp]
                exp_seeds = [int(s) for s in cfg.run_seeds]
                if got_seeds != exp_seeds:
                    raise SimulationError(f"Seed echo mismatch: expected {exp_seeds}, got {got_seeds}")

    def _record_failure(self, failure_log: Path | None, cfg: SimulationConfig, exc: Exception) -> None:
        with self._lock:
            self.total_isolated_failures += 1
            if failure_log is not None:
                failure_log.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "time": round(time.time(), 3),
                    "quest_id": cfg.quest.quest_id,
                    "team_unit_ids": list(cfg.team_unit_ids),
                    "owned_unit_ids": list(cfg.owned_unit_ids or ()),
                    "relic_ids": list(cfg.relic_ids or ()),
                    "alpha_rupee": cfg.alpha_rupee,
                    "difficulty": cfg.difficulty,
                    "seeds": list(cfg.run_seeds or ()),
                    "error": str(exc),
                }
                with failure_log.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")

    def run_all_isolated(
        self,
        cfgs: Sequence[SimulationConfig],
        *,
        strict_fail: bool = False,
        failure_log: Path | None = None,
    ) -> list[list[SingleRunResult] | None]:
        """Execute batches concurrently; isolate failing single teams unless strict_fail=True."""
        if not cfgs:
            return []
        flagged = [
            SimulationConfig(
                quest=c.quest, team_unit_ids=list(c.team_unit_ids), owned_unit_ids=c.owned_unit_ids,
                relic_ids=c.relic_ids, alpha_rupee=c.alpha_rupee, difficulty=c.difficulty,
                runs=c.runs, calc_stats=self.calc_stats, need_once_result=self.need_once,
                use_fixed_random_seed=c.use_fixed_random_seed, run_seeds=c.run_seeds,
            )
            for c in cfgs
        ]
        chunks: list[list[SimulationConfig]] = []
        cur: list[SimulationConfig] = []
        cur_runs = 0
        for c in flagged:
            if cur and cur_runs + c.runs > self.batch_size:
                chunks.append(cur)
                cur = []
                cur_runs = 0
            cur.append(c)
            cur_runs += c.runs
        if cur:
            chunks.append(cur)

        out: list[list[list[SingleRunResult] | None] | None] = [None] * len(chunks)

        def do_chunk(idx: int) -> tuple[int, list[list[SingleRunResult] | None]]:
            chunk = chunks[idx]
            for attempt in range(3):
                try:
                    res = self.client.simulate_batch_single_runs(chunk)
                    self._verify_groups(chunk, res)
                    return idx, [list(g) for g in res]
                except SimulationTimeoutError:
                    raise
                except Exception:
                    with self._lock:
                        self.total_retries += 1
                    time.sleep(0.2 * (attempt + 1))

            fallback: list[list[SingleRunResult] | None] = []
            for single in chunk:
                last_exc: Exception | None = None
                succeeded = False
                for attempt in range(3):
                    try:
                        res = self.client.simulate_batch_single_runs([single])
                        self._verify_groups([single], res)
                        fallback.append(list(res[0]))
                        succeeded = True
                        break
                    except SimulationTimeoutError:
                        raise
                    except Exception as exc:
                        last_exc = exc
                        with self._lock:
                            self.total_retries += 1
                        time.sleep(0.25)
                if not succeeded:
                    assert last_exc is not None
                    self._record_failure(failure_log, single, last_exc)
                    if strict_fail:
                        raise SimulationError(
                            f"{last_exc}; quest={single.quest.quest_id}, team={single.team_unit_ids}, "
                            f"seeds={single.run_seeds}"
                        ) from last_exc
                    fallback.append(None)
            return idx, fallback

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.workers) as ex:
            for idx, res in ex.map(do_chunk, range(len(chunks))):
                out[idx] = res

        flat: list[list[SingleRunResult] | None] = [
            g for chunk_res in out if chunk_res is not None for g in chunk_res
        ]
        self.total_sims += sum(len(g) for g in flat if g is not None)
        return flat


def _build_normal_wave_clusters(catalog: FeatureCatalog):
    by_area: dict[int, list[int]] = defaultdict(list)
    for qid, q in sorted(catalog.quests.items()):
        if q.bucket == "normal" and 1 <= q.area <= 5:
            by_area[q.area].append(qid)
    clusters: dict[int, dict[str, list[int]]] = {}
    cluster_of: dict[int, int] = {}
    for area, qids in by_area.items():
        miyako = [q for q in qids if q % 100000 == MIYAKO_SUFFIX]
        pwall = [q for q in qids if q % 100000 in PHYS_WALL_SUFFIXES]
        golem = [q for q in qids if q % 100000 in BLUE_GOLEM_SUFFIXES]
        reg = [q for q in qids if q not in miyako and q not in pwall and q not in golem]
        for q in reg:
            cluster_of[q] = 0
        for q in pwall:
            cluster_of[q] = 1
        for q in golem:
            cluster_of[q] = 2
        for q in miyako:
            cluster_of[q] = 3
        clusters[area] = {"regular": reg, "phys_wall": pwall, "blue_golem": golem, "miyako": miyako}
    return by_area, clusters, cluster_of


def compute_stage3an_wave_weights(
    sampled_wave_ids: Sequence[int],
    area: int,
    clusters: Mapping[int, Mapping[str, list[int]]],
    cluster_of: Mapping[int, int],
    total_waves: int,
    is_full_36_wave: bool,
) -> list[tuple[int, float, int]]:
    """Compute exact Horvitz-Thompson inclusion weights and cluster IDs (0..3) for Stage 3A-N waves."""
    if is_full_36_wave:
        specs = [(int(qid), 1.0 / total_waves, int(cluster_of[int(qid)])) for qid in sampled_wave_ids]
    else:
        cluster_names = ("regular", "phys_wall", "blue_golem", "miyako")
        sampled_counts = Counter(int(cluster_of[int(qid)]) for qid in sampled_wave_ids)
        specs = []
        for qid in sampled_wave_ids:
            q_int = int(qid)
            cl = int(cluster_of[q_int])
            pop_n = len(clusters[area][cluster_names[cl]])
            samp_n = sampled_counts[cl]
            w_q = (pop_n / samp_n) / total_waves
            specs.append((q_int, w_q, cl))
    w_sum = sum(w for _, w, _ in specs)
    if not math.isclose(w_sum, 1.0, abs_tol=1e-6):
        raise ValueError(f"Stage 3A-N wave weights for area {area} sum to {w_sum:.8f}, expected 1.0")
    return specs


def select_set_confirm_indices(
    anchor_runs: Sequence[Sequence[SingleRunResult]],
    teams: Sequence[Sequence[int]],
    policy_pick_sig: str | None,
    bucket: str,
    tie_rng: random.Random,
    *,
    max_confirm: int = 4,
) -> list[int]:
    """Select up to 4 teams for confirmation seeds strictly from pure SET anchor runs."""
    chosen: set[int] = set()
    metrics: list[tuple[int, float, float, float, float]] = []
    for j, grp in enumerate(anchor_runs):
        wins = [r for r in grp if r.outcome_class == 0]
        wr = len(wins) / len(grp)
        rem = sum(r.rem_time_ratio for r in wins) / len(wins) if wins else 0.0
        dmg = sum(r.damage_ratio for r in grp) / len(grp)
        metrics.append((j, wr, rem, dmg, tie_rng.random()))

    # (a) Best SET anchor team
    by_best = sorted(metrics, key=lambda x: (x[1], x[2], x[3], x[4]), reverse=True)
    chosen.add(by_best[0][0])

    # (b) Second fastest SET anchor winner
    winners = [m for m in metrics if m[1] >= 0.5]
    if len(winners) >= 2:
        for m in sorted(winners, key=lambda x: (x[2], x[1], x[4]), reverse=True):
            if m[0] not in chosen:
                chosen.add(m[0])
                break

    # (c) Policy-pick team for unbiased independent-seed state_value confirmation
    if policy_pick_sig:
        for j, t in enumerate(teams):
            if team_sig(t) == policy_pick_sig:
                chosen.add(j)
                break

    # (d) Borderline (0 < wr < 1) or slowest winner / high-damage near-miss up to max_confirm
    borderline = sorted(
        metrics,
        key=lambda x: (0.0 < x[1] < 1.0, abs(0.5 - x[1]) * -1.0, x[3], x[4]),
        reverse=True,
    )
    for m in borderline:
        if len(chosen) >= max_confirm:
            break
        if m[0] not in chosen:
            if bucket == "normal" and not (0.0 < m[1] < 1.0) and winners:
                slowest = min(winners, key=lambda w: (w[2], w[4]))[0]
                if slowest not in chosen:
                    chosen.add(slowest)
                    continue
            chosen.add(m[0])
    return sorted(chosen)


def _unit_counts(catalog: FeatureCatalog, owned: Sequence[int]) -> tuple[list[int], list[int]]:
    roles = [sum(catalog.units[u].role_id == r for u in owned) for r in range(1, 9)]
    talents = [sum(catalog.units[u].talent_id == t for u in owned) for t in range(1, 6)]
    return roles, talents


def compute_stage3a_set_rows(
    catalog: FeatureCatalog,
    *,
    context_id: str,
    pid: str,
    quest_id: int,
    bucket: str,
    area: int,
    difficulty: int,
    owned_unit_ids: Sequence[int],
    relic_ids: Sequence[int],
    alpha_rupee: int | None,
    revive_available: bool,
    teams: Sequence[Sequence[int]],
    policy_pick_sig: str | None,
    anchor_runs_by_team: Sequence[Sequence[SingleRunResult]],
    confirm_runs_by_team: Sequence[Sequence[SingleRunResult]],
) -> list[dict[str, Any]]:
    """Build full pure-SET Stage 3A rows with recomputed confirm/state-value/variance fields."""
    q = catalog.quests[quest_id]
    owned = sorted(int(u) for u in owned_unit_ids)
    relics = sorted(int(r) for r in relic_ids)
    roles, talents = _unit_counts(catalog, owned)
    marks = catalog.mark_stacks_for_relics(relics)

    pol_wr: float | None = None
    pol_rem: float | None = None
    if policy_pick_sig:
        for j, t in enumerate(teams):
            if team_sig(t) == policy_pick_sig:
                conf = list(confirm_runs_by_team[j]) or list(anchor_runs_by_team[j])
                c_o, _, t_o = aggregate_runs(conf)
                pol_wr = c_o[0] / sum(c_o)
                pol_rem = t_o if c_o[0] > 0 else None
                break

    rows: list[dict[str, Any]] = []
    for j, t in enumerate(teams):
        a_runs = list(anchor_runs_by_team[j])
        e_runs = list(confirm_runs_by_team[j])
        a_counts, a_dmg, a_time = aggregate_runs(a_runs)
        all_runs = a_runs + e_runs
        c_counts, c_dmg, c_time = aggregate_runs(all_runs)
        win_times = [r.rem_time_ratio for r in all_runs if r.outcome_class == 0]
        time_std = float(np.std(win_times)) if len(win_times) >= 2 else None
        sorted_team = sorted(
            (int(u) for u in t),
            key=lambda u: (catalog.units[u].search_area_width, u),
        )
        sample = BattleSample(
            sample_id=sample_id_r4("r4_set_3a", catalog.db_version, quest_id, pid, sorted_team),
            round_id="r4_set_3a",
            source="sim",
            db_version=catalog.db_version,
            quest_id=quest_id,
            canonical_wave_sig=q.canonical_wave_sig,
            bucket=bucket,
            area=area,
            difficulty=difficulty,
            guild_id=0,
            team_unit_ids=sorted_team,
            owned_unit_ids=owned,
            owned_unit_count=len(owned),
            owned_role_counts=roles,
            owned_talent_counts=talents,
            relic_ids=relics,
            mark_stacks=marks,
            alpha_rupee=alpha_rupee,
            revive_available=revive_available,
            runs=all_runs,
            outcome_counts=a_counts,
            mean_damage_ratio=a_dmg,
            mean_win_rem_time=a_time,
            context_id=context_id,
        )
        row = sample.to_dict()
        row["parent_state_id"] = pid
        row["sim_mode"] = "pure_set"
        row["anchor_n_runs"] = len(a_runs)
        row["n_runs"] = len(a_runs)
        row["confirmed_n_runs"] = len(all_runs)
        row["confirmed_outcome_counts"] = c_counts
        row["confirmed_mean_damage_ratio"] = c_dmg
        row["confirmed_mean_win_rem_time"] = c_time
        row["win_rem_time_std"] = time_std
        row["is_policy_pick"] = bool(policy_pick_sig and team_sig(t) == policy_pick_sig)
        row["policy_state_value_win"] = pol_wr
        row["policy_state_value_rem_time"] = pol_rem
        rows.append(row)
    return rows


def compute_stage3an_set_rows(
    catalog: FeatureCatalog,
    *,
    pid: str,
    area: int,
    difficulty: int,
    owned_unit_ids: Sequence[int],
    relic_ids: Sequence[int],
    alpha_rupee: int | None,
    revive_available: bool,
    split: str,
    is_full_36_wave: bool,
    sampled_wave_ids: Sequence[int],
    sampled_seeds: Sequence[int],
    teams: Sequence[Sequence[int]],
    policy_pick_sig: str | None,
    per_team_wave_results: Sequence[Sequence[tuple[int, float, int, Sequence[SingleRunResult]]]],
) -> list[dict[str, Any]]:
    """Build full pure-SET Stage 3A-N unknown_normal rows with recomputed cluster_win_probs."""
    owned = sorted(int(u) for u in owned_unit_ids)
    relics = sorted(int(r) for r in relic_ids)
    roles, talents = _unit_counts(catalog, owned)
    marks = catalog.mark_stacks_for_relics(relics)

    pol_P: float | None = None
    pol_t: float | None = None
    agg_cache = []

    for j, team in enumerate(teams):
        P_win = P_to = P_wipe = M_time = M_dmg = 0.0
        win_time_samples: list[tuple[float, float]] = []
        cl_num = [0.0, 0.0, 0.0, 0.0]
        cl_den = [0.0, 0.0, 0.0, 0.0]
        actual_runs = 0
        for _qid, w_q, cl, runs in per_team_wave_results[j]:
            n_r = len(runs)
            actual_runs += n_r
            w_cnt = sum(1 for r in runs if r.outcome_class == 0)
            to_cnt = sum(1 for r in runs if r.outcome_class == 1)
            wp_cnt = sum(1 for r in runs if r.outcome_class == 2)
            p_w = w_cnt / n_r
            P_win += w_q * p_w
            P_to += w_q * (to_cnt / n_r)
            P_wipe += w_q * (wp_cnt / n_r)
            M_dmg += w_q * (sum(r.damage_ratio for r in runs) / n_r)
            cl_num[cl] += w_q * p_w
            cl_den[cl] += w_q
            for r in runs:
                if r.outcome_class == 0:
                    M_time += (w_q / n_r) * r.rem_time_ratio
                    win_time_samples.append((w_q / n_r, r.rem_time_ratio))
        P_win = max(0.0, min(1.0, P_win))
        P_to = max(0.0, min(1.0, P_to))
        P_wipe = max(0.0, min(1.0, P_wipe))
        p_sum = P_win + P_to + P_wipe
        if p_sum > 0:
            P_win, P_to, P_wipe = P_win / p_sum, P_to / p_sum, P_wipe / p_sum
        M_dmg = max(0.0, min(1.0, M_dmg))
        t_cond = max(0.0, min(1.0, M_time / P_win)) if P_win > 1e-6 else None
        if t_cond is not None and win_time_samples:
            var_t = sum(w * (t - t_cond) ** 2 for w, t in win_time_samples) / max(P_win, 1e-9)
            t_std = math.sqrt(max(0.0, var_t))
        else:
            t_std = 0.0
        cluster_probs = [max(0.0, min(1.0, cl_num[c] / max(cl_den[c], 1e-9))) for c in range(4)]
        if policy_pick_sig and team_sig(team) == policy_pick_sig:
            pol_P = P_win
            pol_t = t_cond
        agg_cache.append((team, P_win, P_to, P_wipe, M_dmg, t_cond, t_std, cluster_probs, actual_runs))

    rows: list[dict[str, Any]] = []
    for team, P_win, P_to, P_wipe, M_dmg, t_cond, t_std, cluster_probs, actual_runs in agg_cache:
        sorted_team = sorted(
            (int(u) for u in team),
            key=lambda u: (catalog.units[u].search_area_width, u),
        )
        c_win = int(round(P_win * 1000))
        c_to = int(round(P_to * 1000))
        c_wipe = max(0, 1000 - c_win - c_to)
        sample = BattleSample(
            sample_id=sample_id_r4("r4_set_3an", catalog.db_version, 0, pid, sorted_team),
            round_id="r4_set_3an",
            source="sim_area_rollout",
            db_version=catalog.db_version,
            quest_id=0,
            canonical_wave_sig="unknown_normal",
            bucket="unknown_normal",
            area=area,
            difficulty=difficulty,
            guild_id=0,
            team_unit_ids=sorted_team,
            owned_unit_ids=owned,
            owned_unit_count=len(owned),
            owned_role_counts=roles,
            owned_talent_counts=talents,
            relic_ids=relics,
            mark_stacks=marks,
            alpha_rupee=alpha_rupee,
            revive_available=revive_available,
            runs=[],
            outcome_counts=[c_win, c_to, c_wipe],
            mean_damage_ratio=M_dmg,
            mean_win_rem_time=t_cond,
            context_id=f"r4an_{pid}",
        )
        row = sample.to_dict()
        row["parent_state_id"] = pid
        row["sim_mode"] = "pure_set"
        row["split"] = split
        row["is_full_36_wave"] = bool(is_full_36_wave)
        row["wave_estimator"] = "exhaustive_36w_3s" if is_full_36_wave else "stratified_12w_2s"
        row["sampled_wave_ids"] = [int(q) for q in sampled_wave_ids]
        row["sampled_seeds"] = [int(s) for s in sampled_seeds]
        row["n_runs"] = actual_runs
        row["outcome_probs_estimated"] = [P_win, P_to, P_wipe]
        if is_full_36_wave:
            row["outcome_probs_exact"] = [P_win, P_to, P_wipe]
        row["win_rem_time_std"] = t_std
        row["cluster_win_probs"] = cluster_probs
        row["is_policy_pick"] = bool(policy_pick_sig and team_sig(team) == policy_pick_sig)
        row["policy_state_value_win"] = pol_P
        row["policy_state_value_rem_time"] = pol_t
        rows.append(row)
    return rows


def _set_unit_score(catalog: FeatureCatalog, uid: int, *, mode: str = "turbo") -> float:
    """Objective DB-driven heuristic score for SET-native team diversity (independent of old AUTO NN)."""
    u = catalog.units[uid]
    mf = u.mech_flags
    if mode == "turbo":
        return (
            2.5 * float(mf.get("tp_battery_ally", False))
            + 2.0 * float(mf.get("action_speed_buff", False))
            + 1.8 * float(mf.get("opening_accel", False))
            + 1.2 * float(mf.get("tp_charge", False))
            + 1.0 * float(mf.get("dmg_taken_up", False))
            + 0.8 * float(mf.get("crit_buff_ally", False))
            + 0.5 * float(u.has_6star)
            + 0.3 * float(u.has_ue1)
            + 0.3 * float(u.has_ue2)
        )
    if mode == "phys":
        return (
            3.0 * float(u.atk_type == 1)
            + 2.2 * float(mf.get("pdef_down", False))
            + 1.5 * float(mf.get("atk_buff_ally", False))
            + 1.2 * float(mf.get("tp_battery_ally", False))
            + 1.0 * float(mf.get("crit_buff_ally", False))
            + 1.0 * float(mf.get("dmg_taken_up", False))
        )
    if mode == "magic":
        return (
            3.0 * float(u.atk_type == 2)
            + 2.2 * float(mf.get("mdef_down", False))
            + 1.5 * float(mf.get("magic_buff_ally", False))
            + 1.2 * float(mf.get("tp_battery_ally", False))
            + 1.0 * float(mf.get("crit_buff_ally", False))
            + 1.0 * float(mf.get("dmg_taken_up", False))
        )
    # sustain / SET loop
    return (
        2.2 * float(mf.get("barrier", False))
        + 2.0 * float(mf.get("heal", False))
        + 1.6 * float(mf.get("tp_battery_ally", False))
        + 1.5 * float(mf.get("taunt", False))
        + 1.2 * float(mf.get("dispel", False))
        + 1.0 * float(mf.get("invuln", False))
    )


def generate_set_explore_teams(
    owned: Sequence[int],
    catalog: FeatureCatalog,
    existing_sigs: set[str],
    rng: random.Random,
    k: int = 16,
) -> list[tuple[int, ...]]:
    """Generate k diverse SET-native candidate teams strictly disjoint from existing_sigs (old AUTO pool)."""
    roster = sorted(set(int(u) for u in owned))
    size = min(5, len(roster))
    if size < 1:
        return []
    max_possible = math.comb(len(roster), size) - sum(
        1 for sig in existing_sigs if len(sig.split(",")) == size and set(map(int, sig.split(","))).issubset(roster)
    )
    target = min(k, max(0, max_possible))
    if target == 0:
        return []

    chosen: list[tuple[int, ...]] = []
    blocked = set(existing_sigs)

    def try_add(ids: Sequence[int]) -> bool:
        clean = tuple(sorted(set(int(u) for u in ids)))
        if len(clean) != size:
            return False
        sig = team_sig(clean)
        if sig in blocked:
            return False
        blocked.add(sig)
        chosen.append(clean)
        return True

    def ranked(mode: str) -> list[int]:
        return sorted(roster, key=lambda u: (-_set_unit_score(catalog, u, mode=mode), rng.random(), u))

    # 1. SET-native structured archetypes (TP/speed turbo, pure-element, phys/magic shred, sustain loop)
    by_turbo = ranked("turbo")
    by_phys = ranked("phys")
    by_magic = ranked("magic")
    by_sustain = ranked("sustain")

    for order in (by_turbo, by_phys, by_magic, by_sustain):
        try_add(order[:size])
        if len(order) >= size + 2:
            # Top-3 core + rotated slots 4..5 to escape AUTO top-1 collisions
            try_add(order[: size - 2] + order[size : size + 2])
            try_add(order[: size - 1] + [order[size]])

    # 2. Pure-element & 4+1 element SET teams
    talent_counts = Counter(catalog.units[u].talent_id for u in roster)
    for t_id, _ in talent_counts.most_common():
        same = [u for u in by_turbo if catalog.units[u].talent_id == t_id]
        others = [u for u in by_turbo if catalog.units[u].talent_id != t_id]
        if len(same) >= size:
            try_add(same[:size])
            if len(same) > size:
                try_add(same[: size - 1] + [same[size]])
        elif len(same) >= size - 1 and others:
            try_add(same[: size - 1] + [others[0]])
            if len(others) > 1:
                try_add(same[: size - 1] + [others[1]])

    # 3. No-healer speedrun & balanced tank+support+DPS SET variants
    no_heal = [u for u in by_turbo if not catalog.units[u].mech_flags.get("heal", False)]
    if len(no_heal) >= size:
        try_add(no_heal[:size])
        if len(no_heal) > size:
            try_add(no_heal[1 : size + 1])

    # 4. Perturbations around newly found SET seeds + uniform random exploration for full support coverage
    attempts = 0
    while len(chosen) < target and attempts < 400:
        attempts += 1
        if chosen and attempts % 3 != 0 and len(roster) > size:
            base = list(chosen[rng.randrange(len(chosen))])
            n_swap = 1 if attempts % 2 == 0 else min(2, len(roster) - size)
            rem = set(rng.sample(base, n_swap))
            avail = [u for u in roster if u not in base]
            if len(avail) >= n_swap:
                try_add([u for u in base if u not in rem] + rng.sample(avail, n_swap))
        else:
            try_add(rng.sample(roster, size))

    return chosen[:target]


def generate_new_unit_teams(
    focus_uid: int,
    owned: Sequence[int],
    catalog: FeatureCatalog,
    rng: random.Random,
    *,
    k: int = 8,
    with_focus: int = 5,
) -> list[tuple[int, ...]]:
    """Generate k unique 5-unit teams pairing with_focus teams including focus_uid and (k - with_focus) excluding it."""
    roster = sorted(set(int(u) for u in owned))
    if focus_uid not in roster:
        raise ValueError(f"Focus unit {focus_uid} missing from owned roster")
    size = min(5, len(roster))
    others = [u for u in roster if u != focus_uid]
    if len(others) < size:
        raise ValueError(f"Owned roster too small ({len(roster)}) to build counterfactual teams excluding {focus_uid}")

    focus_unit = catalog.units[focus_uid]
    chosen: list[tuple[int, ...]] = []
    seen: set[str] = set()

    def try_add(ids: Sequence[int]) -> bool:
        clean = tuple(sorted(set(int(u) for u in ids)))
        if len(clean) != size:
            return False
        sig = team_sig(clean)
        if sig in seen:
            return False
        seen.add(sig)
        chosen.append(clean)
        return True

    # Part A: with_focus teams containing focus_uid (same-talent, same-atk-type, turbo, sustain, random)
    need_others = size - 1
    by_turbo = sorted(others, key=lambda u: (-_set_unit_score(catalog, u, mode="turbo"), rng.random(), u))
    same_talent = [u for u in by_turbo if catalog.units[u].talent_id == focus_unit.talent_id]
    same_atk = [u for u in by_turbo if catalog.units[u].atk_type == focus_unit.atk_type]
    by_sustain = sorted(others, key=lambda u: (-_set_unit_score(catalog, u, mode="sustain"), rng.random(), u))

    seeds_with: list[list[int]] = [
        [focus_uid] + (same_talent + [u for u in by_turbo if u not in same_talent])[:need_others],
        [focus_uid] + (same_atk + [u for u in by_turbo if u not in same_atk])[:need_others],
        [focus_uid] + by_turbo[:need_others],
        [focus_uid] + by_sustain[:need_others],
    ]
    for cand in seeds_with:
        if len(chosen) < with_focus:
            try_add(cand)
    attempts = 0
    while len(chosen) < with_focus and attempts < 200:
        attempts += 1
        try_add([focus_uid] + rng.sample(others, need_others))

    # Part B: (k - with_focus) counterfactual contrast teams strictly EXCLUDING focus_uid
    seeds_without: list[list[int]] = [
        by_turbo[:size],
        (same_talent + [u for u in by_turbo if u not in same_talent])[:size],
        (same_atk + [u for u in by_turbo if u not in same_atk])[:size],
    ]
    for cand in seeds_without:
        if len(chosen) < k:
            try_add(cand)
    attempts = 0
    while len(chosen) < k and attempts < 200:
        attempts += 1
        try_add(rng.sample(others, size))

    return chosen[:k]


def group_stage3a_source_contexts(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Group verified Stage 3A source rows into ordered contexts preserving exact team pools & policy pick."""
    by_cid: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    order: list[str] = []
    for row in rows:
        cid = str(row["context_id"])
        if cid not in by_cid:
            order.append(cid)
        by_cid[cid].append(row)

    contexts: list[dict[str, Any]] = []
    for cid in order:
        grp = by_cid[cid]
        first = grp[0]
        pid = parent_state_id(
            first["area"],
            first.get("difficulty", 5),
            first["owned_unit_ids"],
            first.get("relic_ids", ()),
            first.get("alpha_rupee"),
            bool(first.get("revive_available", False)),
        )
        teams = [tuple(int(u) for u in r["team_unit_ids"]) for r in grp]
        pol_picks = [team_sig(r["team_unit_ids"]) for r in grp if r.get("is_policy_pick")]
        contexts.append({
            "context_id": cid,
            "parent_state_id": pid,
            "db_version": str(first.get("db_version", "")),
            "quest_id": int(first["quest_id"]),
            "bucket": str(first["bucket"]),
            "area": int(first["area"]),
            "difficulty": int(first.get("difficulty", 5)),
            "guild_id": int(first.get("guild_id", 0)),
            "owned_unit_ids": sorted(int(u) for u in first["owned_unit_ids"]),
            "relic_ids": sorted(int(r) for r in first.get("relic_ids", ())),
            "alpha_rupee": None if first.get("alpha_rupee") is None else int(first["alpha_rupee"]),
            "revive_available": bool(first.get("revive_available", False)),
            "teams": teams,
            "old_team_sigs": {team_sig(t) for t in teams},
            "policy_pick_sig": pol_picks[0] if pol_picks else None,
        })
    return contexts


def group_stage3an_source_parents(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Group verified Stage 3A-N source rows into ordered parent states preserving wave/seed/split metadata."""
    by_pid: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    order: list[str] = []
    for row in rows:
        pid = str(row["parent_state_id"])
        if pid not in by_pid:
            order.append(pid)
        by_pid[pid].append(row)

    parents: list[dict[str, Any]] = []
    for pid in order:
        grp = by_pid[pid]
        first = grp[0]
        canonical_pid = parent_state_id(
            first["area"],
            first.get("difficulty", 5),
            first["owned_unit_ids"],
            first.get("relic_ids", ()),
            first.get("alpha_rupee"),
            bool(first.get("revive_available", False)),
        )
        if canonical_pid != pid:
            raise ValueError(f"Stage 3A-N parent_state_id mismatch: {pid} vs {canonical_pid}")
        teams = [tuple(int(u) for u in r["team_unit_ids"]) for r in grp]
        pol_picks = [team_sig(r["team_unit_ids"]) for r in grp if r.get("is_policy_pick")]
        parents.append({
            "parent_state_id": pid,
            "area": int(first["area"]),
            "difficulty": int(first.get("difficulty", 5)),
            "owned_unit_ids": sorted(int(u) for u in first["owned_unit_ids"]),
            "relic_ids": sorted(int(r) for r in first.get("relic_ids", ())),
            "alpha_rupee": None if first.get("alpha_rupee") is None else int(first["alpha_rupee"]),
            "revive_available": bool(first.get("revive_available", False)),
            "split": str(first["split"]),
            "is_full_36_wave": bool(first["is_full_36_wave"]),
            "sampled_wave_ids": [int(q) for q in first["sampled_wave_ids"]],
            "sampled_seeds": [int(s) for s in first["sampled_seeds"]],
            "teams": teams,
            "policy_pick_sig": pol_picks[0] if pol_picks else None,
        })
    return parents


def plan_explore_set_contexts(
    stage3a_contexts: Sequence[dict[str, Any]],
    *,
    quotas: Mapping[str, int],
    blocked_pids: set[str],
    excluded_hashes: set[str],
    seed: int,
    min_owned_units: int = 8,
) -> list[dict[str, Any]]:
    """Select stratified non-sealed contexts for SET-native exploration outside the old AUTO team pool."""
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ctx in stage3a_contexts:
        bucket = ctx["bucket"]
        if bucket not in quotas:
            continue
        if ctx["parent_state_id"] in blocked_pids:
            continue
        if len(ctx["owned_unit_ids"]) < min_owned_units:
            continue
        if physical_context_sha256(ctx) in excluded_hashes or (
            "guild_id" in ctx and semantic_context_sha256(ctx) in excluded_hashes
        ):
            continue
        by_bucket[bucket].append(ctx)

    selected_by_bucket: dict[str, list[dict[str, Any]]] = {}
    for bucket, target_n in quotas.items():
        pool = list(by_bucket.get(bucket, ()))
        rng = derived_rng(seed, "explore_set_bucket", bucket)
        pool.sort(key=lambda c: c["context_id"])
        rng.shuffle(pool)
        if len(pool) < target_n:
            raise ValueError(
                f"Not enough eligible non-sealed contexts for explore_set bucket '{bucket}': "
                f"need {target_n}, found {len(pool)}"
            )
        selected_by_bucket[bucket] = pool[:target_n]

    interleaved: list[dict[str, Any]] = []
    max_len = max((len(v) for v in selected_by_bucket.values()), default=0)
    for i in range(max_len):
        for bucket in quotas:
            if i < len(selected_by_bucket[bucket]):
                interleaved.append(selected_by_bucket[bucket][i])
    return interleaved


def _sample_focus_physical_state(
    rng: random.Random,
    area: int,
    bucket: str,
    focus_uid: int,
    catalog: FeatureCatalog,
    valid_units: Sequence[int],
    all_relics: Sequence[int],
) -> tuple[list[int], list[int], int | None, bool]:
    if bucket in ("boss_3f_d5", "boss_5f_d5", "special_dual_ex", "robot_ex", "other_ex") and rng.random() < 0.25:
        lo_u, hi_u = TIGHT_ROSTER_RANGE
        lo_r, hi_r = TIGHT_RELIC_RANGE
    else:
        lo_u, hi_u = AREA_ROSTER_RANGE.get(area, (14, 26))
        lo_r, hi_r = AREA_RELIC_RANGE.get(area, (4, 14))
    lo_u = max(lo_u, 8)
    n_u = rng.randint(lo_u, min(hi_u, len(valid_units)))
    n_r = rng.randint(lo_r, min(hi_r, len(all_relics)))

    # Guarantee focus_uid is owned and include at least 2-4 same-talent teammates when available for realistic synergy.
    focus_talent = catalog.units[focus_uid].talent_id
    others = [u for u in valid_units if u != focus_uid]
    same_talent = [u for u in others if catalog.units[u].talent_id == focus_talent]
    n_same = min(len(same_talent), rng.randint(2, min(5, n_u - 1)))
    picked_same = rng.sample(same_talent, n_same) if n_same > 0 else []
    remaining_pool = [u for u in others if u not in set(picked_same)]
    picked_rest = rng.sample(remaining_pool, n_u - 1 - len(picked_same))
    owned = sorted([focus_uid, *picked_same, *picked_rest])
    relics = sorted(rng.sample(all_relics, n_r))
    gold = None if rng.random() < 0.10 else rng.randint(0, 10000)
    revive = 50002 in relics
    return owned, relics, gold, revive


def plan_new_units_contexts(
    catalog: FeatureCatalog,
    *,
    focus_units: Sequence[int],
    total_contexts: int,
    blocked_pids: set[str],
    excluded_hashes: set[str],
    seed: int,
) -> list[dict[str, Any]]:
    """Plan stratified non-sealed contexts across all focus units and 6 quest buckets."""
    missing = [u for u in focus_units if u not in catalog.units]
    if missing:
        raise ValueError(f"Focus units absent from catalog: {missing}")
    valid_units = catalog.sorted_unit_ids()
    all_relics = catalog.sorted_relic_ids()
    quests_by_bucket: dict[str, list[int]] = defaultdict(list)
    for qid, q in sorted(catalog.quests.items()):
        if q.bucket in DEFAULT_NEW_UNIT_BUCKET_WEIGHTS:
            quests_by_bucket[q.bucket].append(qid)
    active_buckets = [b for b in DEFAULT_NEW_UNIT_BUCKETS if quests_by_bucket[b]]
    if not active_buckets:
        raise ValueError("Catalog has no quests in target buckets for new_units sampling")
    weights = [DEFAULT_NEW_UNIT_BUCKET_WEIGHTS[b] for b in active_buckets]

    rng = random.Random(seed)
    seen_cids: set[str] = set()
    contexts: list[dict[str, Any]] = []

    n_focus = len(focus_units)
    for idx in range(total_contexts):
        focus_uid = int(focus_units[idx % n_focus])
        bucket = rng.choices(active_buckets, weights=weights, k=1)[0]
        qpool = quests_by_bucket[bucket]
        for _ in range(100):
            qid = qpool[rng.randrange(len(qpool))]
            q = catalog.quests[qid]
            owned, relics, gold, revive = _sample_focus_physical_state(
                rng, q.area, bucket, focus_uid, catalog, valid_units, all_relics
            )
            pid = parent_state_id(q.area, 5, owned, relics, gold, revive)
            if pid in blocked_pids:
                continue
            cid = "r4nu_" + hashlib.sha256(f"{focus_uid}|{bucket}|{qid}|{pid}".encode("utf-8")).hexdigest()[:24]
            if cid in seen_cids:
                continue
            ctx_obj = {
                "context_id": cid,
                "parent_state_id": pid,
                "db_version": catalog.db_version,
                "focus_unit_id": focus_uid,
                "quest_id": qid,
                "bucket": bucket,
                "area": q.area,
                "difficulty": 5,
                "guild_id": 0,
                "owned_unit_ids": owned,
                "relic_ids": relics,
                "alpha_rupee": gold,
                "revive_available": revive,
            }
            if physical_context_sha256(ctx_obj) in excluded_hashes or semantic_context_sha256(ctx_obj) in excluded_hashes:
                continue
            seen_cids.add(cid)
            contexts.append(ctx_obj)
            break
        else:
            raise RuntimeError(f"Failed to sample unique non-sealed context for focus unit {focus_uid}")
    return contexts


def collect_relabel_3a(
    pool: FastSimPool,
    catalog: FeatureCatalog,
    stage3a_dir: Path,
    out_dir: Path,
    *,
    profile_sha: str,
    seed: int = 20261211,
    shard_contexts: int = 1000,
    max_contexts: int = 0,
    strict_fail: bool = False,
    sync_dir: Path | None = None,
) -> None:
    anchor_seeds = [41001, 41002]
    confirm_seeds = [41003, 41004, 41005, 41006]
    src_rows, src_manifest_sha = load_verified_manifest_rows(stage3a_dir, "stage3a.manifest.json")
    contexts = group_stage3a_source_contexts(src_rows)

    recipe_sha = recipe_digest({
        "stage": "relabel_3a_pure_set",
        "sim_mode": "pure_set",
        "profile_sha256": profile_sha,
        "catalog_sha256": catalog.catalog_sha256,
        "source_stage3a_manifest_sha256": src_manifest_sha,
        "seed": seed,
        "anchor_seeds": anchor_seeds,
        "confirm_seeds": confirm_seeds,
    })

    with DirLock(out_dir):
        manifest_path = out_dir / "relabel_3a.manifest.json"
        failure_log = out_dir / "relabel_3a.failed.jsonl"
        shards_meta, done_cids, failed_cids, shard_idx = verify_existing_manifest(
            out_dir, manifest_path, recipe_sha, "context_id"
        )
        pending = [c for c in contexts if c["context_id"] not in done_cids and c["context_id"] not in failed_cids]
        if max_contexts > 0:
            pending = pending[:max_contexts]
        print(f"[relabel_3a] Total={len(contexts)}, done={len(done_cids)}, failed={len(failed_cids)}, pending={len(pending)}")
        if not pending:
            return

        t0 = time.perf_counter()
        sims_start = pool.total_sims
        buffer_rows: list[dict[str, Any]] = []
        buffer_cids: list[str] = []
        chunk_size = 64

        for start in range(0, len(pending), chunk_size):
            chunk = pending[start : start + chunk_size]
            anchor_cfgs: list[SimulationConfig] = []
            for ctx in chunk:
                q = catalog.quests[ctx["quest_id"]]
                for t in ctx["teams"]:
                    anchor_cfgs.append(SimulationConfig(
                        quest=q, team_unit_ids=list(t), owned_unit_ids=ctx["owned_unit_ids"],
                        relic_ids=ctx["relic_ids"], alpha_rupee=ctx["alpha_rupee"], difficulty=ctx["difficulty"],
                        runs=len(anchor_seeds), use_fixed_random_seed=True, run_seeds=anchor_seeds,
                    ))

            anchor_res = pool.run_all_isolated(anchor_cfgs, strict_fail=strict_fail, failure_log=failure_log)
            pos = 0
            valid_items: list[tuple[dict[str, Any], list[list[SingleRunResult]], list[list[SingleRunResult]]]] = []
            confirm_cfgs: list[SimulationConfig] = []
            confirm_targets: list[tuple[int, int]] = []

            for ctx in chunk:
                n_t = len(ctx["teams"])
                grp_res = anchor_res[pos : pos + n_t]
                pos += n_t
                if any(r is None for r in grp_res):
                    failed_cids.add(ctx["context_id"])
                    continue
                a_runs = [r for r in grp_res if r is not None]
                ii = len(valid_items)
                valid_items.append((ctx, a_runs, [[] for _ in range(n_t)]))
                tie_rng = derived_rng(seed, "r4_set_3a_extra", ctx["context_id"])
                confirm_idxs = select_set_confirm_indices(
                    a_runs, ctx["teams"], ctx["policy_pick_sig"], ctx["bucket"], tie_rng
                )
                q = catalog.quests[ctx["quest_id"]]
                for j in confirm_idxs:
                    confirm_targets.append((ii, j))
                    confirm_cfgs.append(SimulationConfig(
                        quest=q, team_unit_ids=list(ctx["teams"][j]), owned_unit_ids=ctx["owned_unit_ids"],
                        relic_ids=ctx["relic_ids"], alpha_rupee=ctx["alpha_rupee"], difficulty=ctx["difficulty"],
                        runs=len(confirm_seeds), use_fixed_random_seed=True, run_seeds=confirm_seeds,
                    ))

            broken_items: set[int] = set()
            if confirm_cfgs:
                confirm_res = pool.run_all_isolated(confirm_cfgs, strict_fail=strict_fail, failure_log=failure_log)
                for (ii, j), res in zip(confirm_targets, confirm_res, strict=True):
                    if res is None:
                        broken_items.add(ii)
                    else:
                        valid_items[ii][2][j] = res

            for ii, (ctx, a_runs, e_runs) in enumerate(valid_items):
                if ii in broken_items:
                    failed_cids.add(ctx["context_id"])
                    continue
                rows = compute_stage3a_set_rows(
                    catalog,
                    context_id=ctx["context_id"],
                    pid=ctx["parent_state_id"],
                    quest_id=ctx["quest_id"],
                    bucket=ctx["bucket"],
                    area=ctx["area"],
                    difficulty=ctx["difficulty"],
                    owned_unit_ids=ctx["owned_unit_ids"],
                    relic_ids=ctx["relic_ids"],
                    alpha_rupee=ctx["alpha_rupee"],
                    revive_available=ctx["revive_available"],
                    teams=ctx["teams"],
                    policy_pick_sig=ctx["policy_pick_sig"],
                    anchor_runs_by_team=a_runs,
                    confirm_runs_by_team=e_runs,
                )
                buffer_rows.extend(rows)
                buffer_cids.append(ctx["context_id"])

            is_last = start + len(chunk) >= len(pending)
            if buffer_cids and (len(buffer_cids) >= shard_contexts or is_last):
                shard_name = f"relabel_3a_shard_{shard_idx:04d}.jsonl.gz"
                sha = _write_gzip_shard(out_dir / shard_name, buffer_rows)
                shards_meta[shard_name] = {"sha256": sha, "rows": len(buffer_rows), "contexts": len(buffer_cids)}
                done_cids.update(buffer_cids)
                write_json_atomic(manifest_path, {
                    "stage": "relabel_3a",
                    "sim_mode": "pure_set",
                    "recipe_sha256": recipe_sha,
                    "db_version": catalog.db_version,
                    "catalog_sha256": catalog.catalog_sha256,
                    "anchor_seeds": anchor_seeds,
                    "confirm_seeds": confirm_seeds,
                    "completed_contexts": len(done_cids),
                    "failed_contexts": len(failed_cids),
                    "failed_ids": sorted(failed_cids),
                    "total_target_contexts": len(contexts),
                    "complete": len(done_cids) + len(failed_cids) == len(contexts),
                    "shards": shards_meta,
                })
                _sync_shard_to_dir(out_dir, sync_dir, shard_name, manifest_path.name)
                elapsed = time.perf_counter() - t0
                delta = pool.total_sims - sims_start
                print(f"[relabel_3a] {len(done_cids)}/{len(contexts)} ctx | shard={shard_name} ({len(buffer_rows)} rows) | "
                      f"sims={delta:,} ({delta / max(1e-6, elapsed):.1f} sims/s) | failed={len(failed_cids)}")
                buffer_rows.clear()
                buffer_cids.clear()
                shard_idx += 1


def collect_relabel_3an(
    pool: FastSimPool,
    catalog: FeatureCatalog,
    stage3an_dir: Path,
    out_dir: Path,
    *,
    profile_sha: str,
    shard_parents: int = 100,
    max_contexts: int = 0,
    strict_fail: bool = False,
    sync_dir: Path | None = None,
) -> None:
    src_rows, src_manifest_sha = load_verified_manifest_rows(stage3an_dir, "stage3an.manifest.json")
    parents = group_stage3an_source_parents(src_rows)
    by_area, clusters, cluster_of = _build_normal_wave_clusters(catalog)

    recipe_sha = recipe_digest({
        "stage": "relabel_3an_pure_set",
        "sim_mode": "pure_set",
        "profile_sha256": profile_sha,
        "catalog_sha256": catalog.catalog_sha256,
        "source_stage3an_manifest_sha256": src_manifest_sha,
    })

    with DirLock(out_dir):
        manifest_path = out_dir / "relabel_3an.manifest.json"
        failure_log = out_dir / "relabel_3an.failed.jsonl"
        shards_meta, done_pids, failed_pids, shard_idx = verify_existing_manifest(
            out_dir, manifest_path, recipe_sha, "parent_state_id"
        )
        pending = [p for p in parents if p["parent_state_id"] not in done_pids and p["parent_state_id"] not in failed_pids]
        if max_contexts > 0:
            pending = pending[:max_contexts]
        print(f"[relabel_3an] Total={len(parents)}, done={len(done_pids)}, failed={len(failed_pids)}, pending={len(pending)}")
        if not pending:
            return

        t0 = time.perf_counter()
        sims_start = pool.total_sims
        buffer_rows: list[dict[str, Any]] = []
        buffer_pids: list[str] = []
        chunk_size = 20

        for start in range(0, len(pending), chunk_size):
            chunk = pending[start : start + chunk_size]
            sim_cfgs: list[SimulationConfig] = []
            sim_index: list[tuple[int, int, int, float, int]] = []
            for ii, st in enumerate(chunk):
                area = st["area"]
                wave_specs = compute_stage3an_wave_weights(
                    st["sampled_wave_ids"], area, clusters, cluster_of, len(by_area[area]), st["is_full_36_wave"]
                )
                seeds = st["sampled_seeds"]
                for j, team in enumerate(st["teams"]):
                    for qid, w_q, cl in wave_specs:
                        sim_index.append((ii, j, qid, w_q, cl))
                        sim_cfgs.append(SimulationConfig(
                            quest=catalog.quests[qid], team_unit_ids=list(team), owned_unit_ids=st["owned_unit_ids"],
                            relic_ids=st["relic_ids"], alpha_rupee=st["alpha_rupee"], difficulty=st["difficulty"],
                            runs=len(seeds), use_fixed_random_seed=True, run_seeds=seeds,
                        ))

            sim_res = pool.run_all_isolated(sim_cfgs, strict_fail=strict_fail, failure_log=failure_log)
            broken_parents: set[int] = set()
            per_st_team: dict[tuple[int, int], list[tuple[int, float, int, list[SingleRunResult]]]] = defaultdict(list)
            for (ii, j, qid, w_q, cl), res in zip(sim_index, sim_res, strict=True):
                if res is None:
                    broken_parents.add(ii)
                else:
                    per_st_team[(ii, j)].append((qid, w_q, cl, res))

            for ii, st in enumerate(chunk):
                pid = st["parent_state_id"]
                if ii in broken_parents:
                    failed_pids.add(pid)
                    continue
                per_team = [per_st_team[(ii, j)] for j in range(len(st["teams"]))]
                rows = compute_stage3an_set_rows(
                    catalog,
                    pid=pid,
                    area=st["area"],
                    difficulty=st["difficulty"],
                    owned_unit_ids=st["owned_unit_ids"],
                    relic_ids=st["relic_ids"],
                    alpha_rupee=st["alpha_rupee"],
                    revive_available=st["revive_available"],
                    split=st["split"],
                    is_full_36_wave=st["is_full_36_wave"],
                    sampled_wave_ids=st["sampled_wave_ids"],
                    sampled_seeds=st["sampled_seeds"],
                    teams=st["teams"],
                    policy_pick_sig=st["policy_pick_sig"],
                    per_team_wave_results=per_team,
                )
                buffer_rows.extend(rows)
                buffer_pids.append(pid)

            is_last = start + len(chunk) >= len(pending)
            if buffer_pids and (len(buffer_pids) >= shard_parents or is_last):
                shard_name = f"relabel_3an_shard_{shard_idx:04d}.jsonl.gz"
                sha = _write_gzip_shard(out_dir / shard_name, buffer_rows)
                shards_meta[shard_name] = {"sha256": sha, "rows": len(buffer_rows), "parent_states": len(buffer_pids)}
                done_pids.update(buffer_pids)
                write_json_atomic(manifest_path, {
                    "stage": "relabel_3an",
                    "sim_mode": "pure_set",
                    "recipe_sha256": recipe_sha,
                    "db_version": catalog.db_version,
                    "catalog_sha256": catalog.catalog_sha256,
                    "completed_parent_states": len(done_pids),
                    "failed_parent_states": len(failed_pids),
                    "failed_ids": sorted(failed_pids),
                    "total_target_parent_states": len(parents),
                    "complete": len(done_pids) + len(failed_pids) == len(parents),
                    "shards": shards_meta,
                })
                _sync_shard_to_dir(out_dir, sync_dir, shard_name, manifest_path.name)
                elapsed = time.perf_counter() - t0
                delta = pool.total_sims - sims_start
                print(f"[relabel_3an] {len(done_pids)}/{len(parents)} parents | shard={shard_name} ({len(buffer_rows)} rows) | "
                      f"sims={delta:,} ({delta / max(1e-6, elapsed):.1f} sims/s) | failed={len(failed_pids)}")
                buffer_rows.clear()
                buffer_pids.clear()
                shard_idx += 1


def collect_explore_set(
    pool: FastSimPool,
    catalog: FeatureCatalog,
    stage3a_dir: Path,
    out_dir: Path,
    *,
    profile_sha: str,
    quotas: Mapping[str, int],
    teams_per_ctx: int = 16,
    seeds: Sequence[int] = (43001, 43002, 43003),
    blocked_pids: set[str],
    excluded_hashes: set[str],
    seed: int = 20261211,
    shard_contexts: int = 500,
    max_contexts: int = 0,
    strict_fail: bool = False,
    sync_dir: Path | None = None,
) -> None:
    """SET-native candidate exploration outside the old AUTO team pool (default: 2k ctx x 16 teams x 3 seeds = 96k)."""
    src_rows, src_manifest_sha = load_verified_manifest_rows(stage3a_dir, "stage3a.manifest.json")
    src_contexts = group_stage3a_source_contexts(src_rows)
    selected = plan_explore_set_contexts(
        src_contexts, quotas=quotas, blocked_pids=blocked_pids, excluded_hashes=excluded_hashes, seed=seed
    )

    recipe_sha = recipe_digest({
        "stage": "explore_set_pure_set",
        "sim_mode": "pure_set",
        "profile_sha256": profile_sha,
        "catalog_sha256": catalog.catalog_sha256,
        "source_stage3a_manifest_sha256": src_manifest_sha,
        "quotas": dict(quotas),
        "teams_per_ctx": teams_per_ctx,
        "seeds": list(seeds),
        "seed": seed,
    })

    with DirLock(out_dir):
        manifest_path = out_dir / "explore_set.manifest.json"
        failure_log = out_dir / "explore_set.failed.jsonl"
        shards_meta, done_cids, failed_cids, shard_idx = verify_existing_manifest(
            out_dir, manifest_path, recipe_sha, "context_id"
        )
        pending = [
            c for c in selected
            if f"r4exp_{c['context_id']}" not in done_cids and f"r4exp_{c['context_id']}" not in failed_cids
        ]
        if max_contexts > 0:
            pending = pending[:max_contexts]
        print(f"[explore_set] Target={len(selected)} ctx x {teams_per_ctx} new teams x {len(seeds)} seeds "
              f"({len(selected) * teams_per_ctx * len(seeds):,} sub-runs) | done={len(done_cids)}, pending={len(pending)}")
        if not pending:
            return

        t0 = time.perf_counter()
        sims_start = pool.total_sims
        buffer_rows: list[dict[str, Any]] = []
        buffer_cids: list[str] = []
        chunk_size = 64

        for start in range(0, len(pending), chunk_size):
            chunk = pending[start : start + chunk_size]
            planned_teams: list[list[tuple[int, ...]]] = []
            cfgs: list[SimulationConfig] = []
            for ctx in chunk:
                trng = derived_rng(seed, "r4_explore_teams", ctx["context_id"])
                teams = generate_set_explore_teams(
                    ctx["owned_unit_ids"], catalog, ctx["old_team_sigs"], trng, k=teams_per_ctx
                )
                if len(teams) != teams_per_ctx or any(team_sig(t) in ctx["old_team_sigs"] for t in teams):
                    raise RuntimeError(f"explore_set failed disjoint team invariant for {ctx['context_id']}")
                planned_teams.append(teams)
                q = catalog.quests[ctx["quest_id"]]
                for t in teams:
                    cfgs.append(SimulationConfig(
                        quest=q, team_unit_ids=list(t), owned_unit_ids=ctx["owned_unit_ids"],
                        relic_ids=ctx["relic_ids"], alpha_rupee=ctx["alpha_rupee"], difficulty=ctx["difficulty"],
                        runs=len(seeds), use_fixed_random_seed=True, run_seeds=list(seeds),
                    ))

            sim_res = pool.run_all_isolated(cfgs, strict_fail=strict_fail, failure_log=failure_log)
            pos = 0
            for ctx, teams in zip(chunk, planned_teams, strict=True):
                exp_cid = f"r4exp_{ctx['context_id']}"
                grp = sim_res[pos : pos + len(teams)]
                pos += len(teams)
                if any(r is None for r in grp):
                    failed_cids.add(exp_cid)
                    continue
                q = catalog.quests[ctx["quest_id"]]
                owned = ctx["owned_unit_ids"]
                relics = ctx["relic_ids"]
                roles, talents = _unit_counts(catalog, owned)
                marks = catalog.mark_stacks_for_relics(relics)
                for t, runs in zip(teams, grp, strict=True):
                    assert runs is not None
                    counts, dmg, rem = aggregate_runs(runs)
                    win_times = [r.rem_time_ratio for r in runs if r.outcome_class == 0]
                    time_std = float(np.std(win_times)) if len(win_times) >= 2 else None
                    sorted_team = sorted(t, key=lambda u: (catalog.units[u].search_area_width, u))
                    sample = BattleSample(
                        sample_id=sample_id_r4("r4_set_explore", catalog.db_version, ctx["quest_id"],
                                               ctx["parent_state_id"], sorted_team),
                        round_id="r4_set_explore", source="sim", db_version=catalog.db_version,
                        quest_id=ctx["quest_id"], canonical_wave_sig=q.canonical_wave_sig,
                        bucket=ctx["bucket"], area=ctx["area"], difficulty=ctx["difficulty"], guild_id=0,
                        team_unit_ids=sorted_team, owned_unit_ids=owned, owned_unit_count=len(owned),
                        owned_role_counts=roles, owned_talent_counts=talents, relic_ids=relics,
                        mark_stacks=marks, alpha_rupee=ctx["alpha_rupee"], revive_available=ctx["revive_available"],
                        runs=runs, outcome_counts=counts, mean_damage_ratio=dmg, mean_win_rem_time=rem,
                        context_id=exp_cid,
                    )
                    row = sample.to_dict()
                    row["parent_state_id"] = ctx["parent_state_id"]
                    row["source_context_id"] = ctx["context_id"]
                    row["sim_mode"] = "pure_set"
                    row["n_runs"] = len(runs)
                    row["win_rem_time_std"] = time_std
                    row["excluded_old_auto_team_count"] = len(ctx["old_team_sigs"])
                    buffer_rows.append(row)
                buffer_cids.append(exp_cid)

            is_last = start + len(chunk) >= len(pending)
            if buffer_cids and (len(buffer_cids) >= shard_contexts or is_last):
                shard_name = f"explore_set_shard_{shard_idx:04d}.jsonl.gz"
                sha = _write_gzip_shard(out_dir / shard_name, buffer_rows)
                shards_meta[shard_name] = {"sha256": sha, "rows": len(buffer_rows), "contexts": len(buffer_cids)}
                done_cids.update(buffer_cids)
                write_json_atomic(manifest_path, {
                    "stage": "explore_set",
                    "sim_mode": "pure_set",
                    "recipe_sha256": recipe_sha,
                    "db_version": catalog.db_version,
                    "catalog_sha256": catalog.catalog_sha256,
                    "quotas": dict(quotas),
                    "teams_per_ctx": teams_per_ctx,
                    "seeds": list(seeds),
                    "completed_contexts": len(done_cids),
                    "failed_contexts": len(failed_cids),
                    "failed_ids": sorted(failed_cids),
                    "total_target_contexts": len(selected),
                    "complete": len(done_cids) + len(failed_cids) == len(selected),
                    "shards": shards_meta,
                })
                _sync_shard_to_dir(out_dir, sync_dir, shard_name, manifest_path.name)
                elapsed = time.perf_counter() - t0
                delta = pool.total_sims - sims_start
                print(f"[explore_set] {len(done_cids)}/{len(selected)} ctx | shard={shard_name} ({len(buffer_rows)} rows) | "
                      f"sims={delta:,} ({delta / max(1e-6, elapsed):.1f} sims/s) | failed={len(failed_cids)}")
                buffer_rows.clear()
                buffer_cids.clear()
                shard_idx += 1


def collect_new_units(
    pool: FastSimPool,
    catalog: FeatureCatalog,
    out_dir: Path,
    *,
    profile_sha: str,
    focus_units: Sequence[int] = NEW_AND_UPDATED_FOCUS_UNITS,
    total_contexts: int = 2500,
    teams_per_ctx: int = 8,
    with_focus_teams: int = 5,
    seeds: Sequence[int] = (44001, 44002, 44003, 44004, 44005, 44006),
    blocked_pids: set[str],
    excluded_hashes: set[str],
    seed: int = 20261212,
    shard_contexts: int = 500,
    max_contexts: int = 0,
    strict_fail: bool = False,
    sync_dir: Path | None = None,
) -> None:
    """Targeted counterfactual sampling for newly added, UE-changed, and newly unlocked units."""
    contexts = plan_new_units_contexts(
        catalog, focus_units=focus_units, total_contexts=total_contexts,
        blocked_pids=blocked_pids, excluded_hashes=excluded_hashes, seed=seed,
    )

    recipe_sha = recipe_digest({
        "stage": "new_units_pure_set",
        "sim_mode": "pure_set",
        "profile_sha256": profile_sha,
        "catalog_sha256": catalog.catalog_sha256,
        "focus_units": [int(u) for u in focus_units],
        "total_contexts": total_contexts,
        "teams_per_ctx": teams_per_ctx,
        "with_focus_teams": with_focus_teams,
        "seeds": list(seeds),
        "seed": seed,
    })

    with DirLock(out_dir):
        manifest_path = out_dir / "new_units.manifest.json"
        failure_log = out_dir / "new_units.failed.jsonl"
        shards_meta, done_cids, failed_cids, shard_idx = verify_existing_manifest(
            out_dir, manifest_path, recipe_sha, "context_id"
        )
        pending = [c for c in contexts if c["context_id"] not in done_cids and c["context_id"] not in failed_cids]
        if max_contexts > 0:
            pending = pending[:max_contexts]
        print(f"[new_units] Target={len(contexts)} ctx x {teams_per_ctx} teams x {len(seeds)} seeds "
              f"({len(contexts) * teams_per_ctx * len(seeds):,} sub-runs) across {len(focus_units)} focus units | "
              f"done={len(done_cids)}, pending={len(pending)}")
        if not pending:
            return

        t0 = time.perf_counter()
        sims_start = pool.total_sims
        buffer_rows: list[dict[str, Any]] = []
        buffer_cids: list[str] = []
        chunk_size = 64

        for start in range(0, len(pending), chunk_size):
            chunk = pending[start : start + chunk_size]
            planned_teams: list[list[tuple[int, ...]]] = []
            cfgs: list[SimulationConfig] = []
            for ctx in chunk:
                trng = derived_rng(seed, "r4_new_unit_teams", ctx["context_id"])
                teams = generate_new_unit_teams(
                    ctx["focus_unit_id"], ctx["owned_unit_ids"], catalog, trng,
                    k=teams_per_ctx, with_focus=with_focus_teams,
                )
                planned_teams.append(teams)
                q = catalog.quests[ctx["quest_id"]]
                for t in teams:
                    cfgs.append(SimulationConfig(
                        quest=q, team_unit_ids=list(t), owned_unit_ids=ctx["owned_unit_ids"],
                        relic_ids=ctx["relic_ids"], alpha_rupee=ctx["alpha_rupee"], difficulty=ctx["difficulty"],
                        runs=len(seeds), use_fixed_random_seed=True, run_seeds=list(seeds),
                    ))

            sim_res = pool.run_all_isolated(cfgs, strict_fail=strict_fail, failure_log=failure_log)
            pos = 0
            for ctx, teams in zip(chunk, planned_teams, strict=True):
                cid = ctx["context_id"]
                grp = sim_res[pos : pos + len(teams)]
                pos += len(teams)
                if any(r is None for r in grp):
                    failed_cids.add(cid)
                    continue
                q = catalog.quests[ctx["quest_id"]]
                owned = ctx["owned_unit_ids"]
                relics = ctx["relic_ids"]
                roles, talents = _unit_counts(catalog, owned)
                marks = catalog.mark_stacks_for_relics(relics)
                focus_uid = ctx["focus_unit_id"]
                for t, runs in zip(teams, grp, strict=True):
                    assert runs is not None
                    counts, dmg, rem = aggregate_runs(runs)
                    win_times = [r.rem_time_ratio for r in runs if r.outcome_class == 0]
                    time_std = float(np.std(win_times)) if len(win_times) >= 2 else None
                    sorted_team = sorted(t, key=lambda u: (catalog.units[u].search_area_width, u))
                    sample = BattleSample(
                        sample_id=sample_id_r4("r4_set_new_units", catalog.db_version, ctx["quest_id"],
                                               ctx["parent_state_id"], sorted_team),
                        round_id="r4_set_new_units", source="sim", db_version=catalog.db_version,
                        quest_id=ctx["quest_id"], canonical_wave_sig=q.canonical_wave_sig,
                        bucket=ctx["bucket"], area=ctx["area"], difficulty=ctx["difficulty"], guild_id=0,
                        team_unit_ids=sorted_team, owned_unit_ids=owned, owned_unit_count=len(owned),
                        owned_role_counts=roles, owned_talent_counts=talents, relic_ids=relics,
                        mark_stacks=marks, alpha_rupee=ctx["alpha_rupee"], revive_available=ctx["revive_available"],
                        runs=runs, outcome_counts=counts, mean_damage_ratio=dmg, mean_win_rem_time=rem,
                        context_id=cid,
                    )
                    row = sample.to_dict()
                    row["parent_state_id"] = ctx["parent_state_id"]
                    row["sim_mode"] = "pure_set"
                    row["n_runs"] = len(runs)
                    row["win_rem_time_std"] = time_std
                    row["focus_unit_id"] = focus_uid
                    row["includes_focus_unit"] = focus_uid in sorted_team
                    buffer_rows.append(row)
                buffer_cids.append(cid)

            is_last = start + len(chunk) >= len(pending)
            if buffer_cids and (len(buffer_cids) >= shard_contexts or is_last):
                shard_name = f"new_units_shard_{shard_idx:04d}.jsonl.gz"
                sha = _write_gzip_shard(out_dir / shard_name, buffer_rows)
                shards_meta[shard_name] = {"sha256": sha, "rows": len(buffer_rows), "contexts": len(buffer_cids)}
                done_cids.update(buffer_cids)
                write_json_atomic(manifest_path, {
                    "stage": "new_units",
                    "sim_mode": "pure_set",
                    "recipe_sha256": recipe_sha,
                    "db_version": catalog.db_version,
                    "catalog_sha256": catalog.catalog_sha256,
                    "focus_units": [int(u) for u in focus_units],
                    "teams_per_ctx": teams_per_ctx,
                    "with_focus_teams": with_focus_teams,
                    "seeds": list(seeds),
                    "completed_contexts": len(done_cids),
                    "failed_contexts": len(failed_cids),
                    "failed_ids": sorted(failed_cids),
                    "total_target_contexts": len(contexts),
                    "complete": len(done_cids) + len(failed_cids) == len(contexts),
                    "shards": shards_meta,
                })
                _sync_shard_to_dir(out_dir, sync_dir, shard_name, manifest_path.name)
                elapsed = time.perf_counter() - t0
                delta = pool.total_sims - sims_start
                print(f"[new_units] {len(done_cids)}/{len(contexts)} ctx | shard={shard_name} ({len(buffer_rows)} rows) | "
                      f"sims={delta:,} ({delta / max(1e-6, elapsed):.1f} sims/s) | failed={len(failed_cids)}")
                buffer_rows.clear()
                buffer_cids.clear()
                shard_idx += 1


def collect_s4_eval(
    pool: FastSimPool,
    catalog: FeatureCatalog,
    s4_dir: Path,
    out_dir: Path,
    *,
    profile_sha: str,
    folds: Sequence[str] = ("test",),
    seeds: Sequence[int] = (45001, 45002, 45003),
    shard_rows: int = 2000,
    max_rows: int = 0,
    strict_fail: bool = False,
    sync_dir: Path | None = None,
) -> None:
    """Re-simulate locked S4 evaluation folds (default: test -> sealed 22,419 rows) under pure SET."""
    allowed = {"test", "val_calib", "val_select"}
    invalid = [f for f in folds if f not in allowed]
    if not folds or invalid:
        raise ValueError(f"--s4-folds must be a subset of {sorted(allowed)}, got {folds}")
    folds_rows, fold_pids, lock_sha = load_s4_locked_folds(s4_dir)

    target_rows: list[dict[str, Any]] = []
    for orig_fold in folds:
        mapped = S4_FOLD_TO_SPLIT[orig_fold]
        for raw in folds_rows[mapped]:
            qid = int(raw["quest_id"])
            if qid not in catalog.quests:
                raise ValueError(f"S4 eval row {raw['sample_id']} references unknown quest_id {qid}")
            if not set(int(u) for u in raw["owned_unit_ids"]).issubset(catalog.units):
                raise ValueError(f"S4 eval row {raw['sample_id']} references unknown owned unit")
            if not set(int(r) for r in raw.get("relic_ids", ())).issubset(catalog.relics):
                raise ValueError(f"S4 eval row {raw['sample_id']} references unknown relic")
            target_rows.append(raw)

    recipe_sha = recipe_digest({
        "stage": "s4_eval_pure_set",
        "sim_mode": "pure_set",
        "profile_sha256": profile_sha,
        "catalog_sha256": catalog.catalog_sha256,
        "s4_lock_sha256": lock_sha,
        "folds": list(folds),
        "seeds": list(seeds),
    })

    with DirLock(out_dir):
        manifest_path = out_dir / "s4_eval.manifest.json"
        failure_log = out_dir / "s4_eval.failed.jsonl"
        shards_meta, done_sids, failed_sids, shard_idx = verify_existing_manifest(
            out_dir, manifest_path, recipe_sha, "source_s4_sample_id"
        )
        pending = [
            r for r in target_rows
            if str(r["sample_id"]) not in done_sids and str(r["sample_id"]) not in failed_sids
        ]
        if max_rows > 0:
            pending = pending[:max_rows]
        print(f"[s4_eval] Folds={list(folds)} total={len(target_rows):,} rows x {len(seeds)} seeds "
              f"| done={len(done_sids):,}, failed={len(failed_sids)}, pending={len(pending):,} "
              f"| sealed_parents={len(fold_pids['sealed']):,} (isolated)")
        if not pending:
            return

        t0 = time.perf_counter()
        sims_start = pool.total_sims
        buffer_rows: list[dict[str, Any]] = []
        buffer_sids: list[str] = []
        chunk_size = 256

        for start in range(0, len(pending), chunk_size):
            chunk = pending[start : start + chunk_size]
            cfgs: list[SimulationConfig] = []
            for raw in chunk:
                q = catalog.quests[int(raw["quest_id"])]
                cfgs.append(SimulationConfig(
                    quest=q,
                    team_unit_ids=[int(u) for u in raw["team_unit_ids"]],
                    owned_unit_ids=[int(u) for u in raw["owned_unit_ids"]],
                    relic_ids=[int(r) for r in raw.get("relic_ids", ())],
                    alpha_rupee=None if raw.get("alpha_rupee") is None else int(raw["alpha_rupee"]),
                    difficulty=int(raw.get("difficulty", 5)),
                    runs=len(seeds),
                    use_fixed_random_seed=True,
                    run_seeds=list(seeds),
                ))

            sim_res = pool.run_all_isolated(cfgs, strict_fail=strict_fail, failure_log=failure_log)
            for raw, runs in zip(chunk, sim_res, strict=True):
                src_sid = str(raw["sample_id"])
                if runs is None:
                    failed_sids.add(src_sid)
                    continue
                qid = int(raw["quest_id"])
                q = catalog.quests[qid]
                owned = sorted(int(u) for u in raw["owned_unit_ids"])
                relics = sorted(int(r) for r in raw.get("relic_ids", ()))
                roles, talents = _unit_counts(catalog, owned)
                marks = catalog.mark_stacks_for_relics(relics)
                sorted_team = sorted(
                    (int(u) for u in raw["team_unit_ids"]),
                    key=lambda u: (catalog.units[u].search_area_width, u),
                )
                counts, dmg, rem = aggregate_runs(runs)
                win_times = [r.rem_time_ratio for r in runs if r.outcome_class == 0]
                time_std = float(np.std(win_times)) if len(win_times) >= 2 else None
                sample = BattleSample(
                    sample_id=sample_id_r4("r4_set_s4_eval", catalog.db_version, qid,
                                           raw["parent_state_id"], sorted_team, tag=src_sid),
                    round_id="r4_set_s4_eval", source="sim", db_version=catalog.db_version,
                    quest_id=qid, canonical_wave_sig=q.canonical_wave_sig,
                    bucket=str(raw["bucket"]), area=int(raw["area"]), difficulty=int(raw.get("difficulty", 5)),
                    guild_id=int(raw.get("guild_id", 0)),
                    team_unit_ids=sorted_team, owned_unit_ids=owned, owned_unit_count=len(owned),
                    owned_role_counts=roles, owned_talent_counts=talents, relic_ids=relics,
                    mark_stacks=marks,
                    alpha_rupee=None if raw.get("alpha_rupee") is None else int(raw["alpha_rupee"]),
                    revive_available=bool(raw.get("revive_available", False)),
                    runs=runs, outcome_counts=counts, mean_damage_ratio=dmg, mean_win_rem_time=rem,
                    context_id=str(raw.get("context_id") or ""),
                )
                row = sample.to_dict()
                row["parent_state_id"] = raw["parent_state_id"]
                row["split"] = raw["split"]
                row["source_s4_sample_id"] = src_sid
                row["source_s4_fold"] = raw["source_s4_fold"]
                row["sim_mode"] = "pure_set"
                row["n_runs"] = len(runs)
                row["win_rem_time_std"] = time_std
                buffer_rows.append(row)
                buffer_sids.append(src_sid)

            is_last = start + len(chunk) >= len(pending)
            if buffer_sids and (len(buffer_sids) >= shard_rows or is_last):
                shard_name = f"s4_eval_shard_{shard_idx:04d}.jsonl.gz"
                sha = _write_gzip_shard(out_dir / shard_name, buffer_rows)
                shards_meta[shard_name] = {"sha256": sha, "rows": len(buffer_rows)}
                done_sids.update(buffer_sids)
                write_json_atomic(manifest_path, {
                    "stage": "s4_eval",
                    "sim_mode": "pure_set",
                    "recipe_sha256": recipe_sha,
                    "s4_lock_sha256": lock_sha,
                    "db_version": catalog.db_version,
                    "catalog_sha256": catalog.catalog_sha256,
                    "folds": list(folds),
                    "seeds": list(seeds),
                    "parent_state_disjoint_verified": True,
                    "completed_rows": len(done_sids),
                    "failed_rows": len(failed_sids),
                    "failed_ids": sorted(failed_sids),
                    "total_target_rows": len(target_rows),
                    "complete": len(done_sids) + len(failed_sids) == len(target_rows),
                    "shards": shards_meta,
                })
                _sync_shard_to_dir(out_dir, sync_dir, shard_name, manifest_path.name)
                elapsed = time.perf_counter() - t0
                delta = pool.total_sims - sims_start
                print(f"[s4_eval] {len(done_sids):,}/{len(target_rows):,} rows | shard={shard_name} ({len(buffer_rows)} rows) | "
                      f"sims={delta:,} ({delta / max(1e-6, elapsed):.1f} sims/s) | failed={len(failed_sids)}")
                buffer_rows.clear()
                buffer_sids.clear()
                shard_idx += 1


def _collect_blocked_holdout_pids(s4_dir: Path | None, stage3an_dir: Path | None) -> set[str]:
    blocked: set[str] = set()
    if s4_dir is not None and (s4_dir / "s4_input_lock.json").is_file():
        _, fold_pids, _ = load_s4_locked_folds(s4_dir)
        blocked.update(fold_pids["sealed"])
        blocked.update(fold_pids["val_calib"])
        blocked.update(fold_pids["val_select"])
    if stage3an_dir is not None and (stage3an_dir / "stage3an.manifest.json").is_file():
        rows, _ = load_verified_manifest_rows(stage3an_dir, "stage3an.manifest.json")
        for r in rows:
            if str(r.get("split", "")).lower() in ("sealed", "val", "val_calib", "val_select"):
                blocked.add(str(r["parent_state_id"]))
    return blocked


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("relabel_3a", "relabel_3an", "explore_set", "new_units", "s4_eval", "all"),
                    default="all")
    ap.add_argument("--catalog", type=Path, default=ROOT / "artifacts/round4_cn_set/catalog_v2_202612111840.json")
    ap.add_argument("--sim-profile", type=Path, default=ROOT / "configs/sim_profile_cn_set.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "artifacts/round4_cn_set/collection")
    ap.add_argument("--sync-dir", type=Path, default=None, help="Optional backup/Drive dir synced after every shard")
    ap.add_argument("--stage3a-dir", type=Path, default=ROOT / "artifacts/round3_drive/collection/stage3a")
    ap.add_argument("--stage3an-dir", type=Path, default=ROOT / "artifacts/round3_drive/collection/stage3an")
    ap.add_argument("--s4-dir", type=Path, default=ROOT / "artifacts/round3_drive/inputs/s4_round1")
    ap.add_argument("--exclude-bench", type=Path, nargs="*",
                    default=[ROOT / "artifacts/round3_drive/ab_benchmark_r3_all4.json"])
    ap.add_argument("--url", type=str, default="http://127.0.0.1:18081")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--shard-contexts", type=int, default=1000)
    ap.add_argument("--stage3an-shard-parents", type=int, default=100)
    ap.add_argument("--explore-quotas", type=str, default=None,
                    help="Override explore_set bucket quotas (default sums to 2,000 contexts)")
    ap.add_argument("--explore-teams", type=int, default=16)
    ap.add_argument("--explore-seeds", type=str, default="43001,43002,43003")
    ap.add_argument("--new-units-contexts", type=int, default=2500)
    ap.add_argument("--new-units-teams", type=int, default=8)
    ap.add_argument("--new-units-with-focus", type=int, default=5)
    ap.add_argument("--new-units-seeds", type=str, default="44001,44002,44003,44004,44005,44006")
    ap.add_argument("--s4-folds", type=str, default="test",
                    help="Comma-separated S4 folds to re-simulate under pure SET (subset of test,val_calib,val_select)")
    ap.add_argument("--s4-seeds", type=str, default="45001,45002,45003")
    ap.add_argument("--s4-shard-rows", type=int, default=2000)
    ap.add_argument("--max-contexts", type=int, default=0,
                    help="Optional cap on new contexts/rows processed in this invocation (0 = full run; resume-safe)")
    ap.add_argument("--skip-warmup", action="store_true")
    ap.add_argument("--strict-fail", action="store_true",
                    help="Abort immediately instead of isolating a simulator-rejected team to *.failed.jsonl")
    args = ap.parse_args(argv)

    profile_raw = json.loads(args.sim_profile.read_text(encoding="utf-8"))
    profile = validate_pure_set_profile(profile_raw)
    profile_sha = sha256_file(args.sim_profile)
    catalog = FeatureCatalog.load(args.catalog)
    excluded_hashes = load_excluded_hashes(list(args.exclude_bench))

    pool = FastSimPool(args.url, catalog, profile, batch_size=args.batch_size, workers=args.workers,
                       calc_stats=1, need_once=False)
    pool.check_ready()
    print(f"[init] pure_set verified | catalog={catalog.db_version} ({catalog.catalog_sha256[:12]}, "
          f"units={len(catalog.units)}) | url={args.url} | excluded_bench={len(excluded_hashes)}")
    if not args.skip_warmup:
        pool.warmup_all()

    modes = (
        ("relabel_3a", "relabel_3an", "explore_set", "new_units", "s4_eval")
        if args.mode == "all" else (args.mode,)
    )
    blocked_pids: set[str] | None = None
    if any(m in modes for m in ("explore_set", "new_units")):
        blocked_pids = _collect_blocked_holdout_pids(args.s4_dir, args.stage3an_dir)
        print(f"[quarantine] Blocking {len(blocked_pids):,} S4/3A-N holdout & sealed parent_state_ids from new sampling.")

    for mode in modes:
        stage_out = args.out_dir / mode
        stage_sync = (args.sync_dir / mode) if args.sync_dir is not None else None
        if mode == "relabel_3a":
            collect_relabel_3a(
                pool, catalog, args.stage3a_dir, stage_out, profile_sha=profile_sha, seed=args.seed,
                shard_contexts=args.shard_contexts, max_contexts=args.max_contexts,
                strict_fail=args.strict_fail, sync_dir=stage_sync,
            )
        elif mode == "relabel_3an":
            collect_relabel_3an(
                pool, catalog, args.stage3an_dir, stage_out, profile_sha=profile_sha,
                shard_parents=args.stage3an_shard_parents, max_contexts=args.max_contexts,
                strict_fail=args.strict_fail, sync_dir=stage_sync,
            )
        elif mode == "explore_set":
            assert blocked_pids is not None
            quotas = parse_quotas(args.explore_quotas) if args.explore_quotas else dict(DEFAULT_EXPLORE_QUOTAS)
            collect_explore_set(
                pool, catalog, args.stage3a_dir, stage_out, profile_sha=profile_sha, quotas=quotas,
                teams_per_ctx=args.explore_teams, seeds=parse_int_list(args.explore_seeds),
                blocked_pids=blocked_pids, excluded_hashes=excluded_hashes, seed=args.seed,
                shard_contexts=min(args.shard_contexts, 500), max_contexts=args.max_contexts,
                strict_fail=args.strict_fail, sync_dir=stage_sync,
            )
        elif mode == "new_units":
            assert blocked_pids is not None
            collect_new_units(
                pool, catalog, stage_out, profile_sha=profile_sha, focus_units=NEW_AND_UPDATED_FOCUS_UNITS,
                total_contexts=args.new_units_contexts, teams_per_ctx=args.new_units_teams,
                with_focus_teams=args.new_units_with_focus, seeds=parse_int_list(args.new_units_seeds),
                blocked_pids=blocked_pids, excluded_hashes=excluded_hashes, seed=args.seed + 1,
                shard_contexts=min(args.shard_contexts, 500), max_contexts=args.max_contexts,
                strict_fail=args.strict_fail, sync_dir=stage_sync,
            )
        elif mode == "s4_eval":
            folds = [f.strip() for f in args.s4_folds.split(",") if f.strip()]
            collect_s4_eval(
                pool, catalog, args.s4_dir, stage_out, profile_sha=profile_sha, folds=folds,
                seeds=parse_int_list(args.s4_seeds), shard_rows=args.s4_shard_rows,
                max_rows=args.max_contexts, strict_fail=args.strict_fail, sync_dir=stage_sync,
            )

    print(f"[summary] total_sims={pool.total_sims:,} retries={pool.total_retries} "
          f"isolated_failures={pool.total_isolated_failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
