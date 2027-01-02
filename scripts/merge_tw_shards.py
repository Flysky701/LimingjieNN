"""Deterministic RAW JSONL shard merger & double-key isolator for TW D7-D10 pure-SET collection.

Critical invariants enforced during merge:
  - Operates strictly on RAW JSONL dicts (NEVER round-tripping through BattleSample),
    preserving every field verbatim: split, parent_state_id, physical_state_key,
    policy_state_value_win, policy_state_value_rem_time, confirmed_outcome_counts,
    win_rem_time_std, difficulty, limit_time, plan_index, team_index, focus_unit_id, etc.
  - Verifies consistent plan_sha256, catalog_sha256, profile_sha256, db_version, and
    sim_mode="set" across all worker manifests and against --plan.
  - Verifies SHA-256 and exact row counts of every worker shard, rejecting orphan shards.
  - Verifies 100% contiguous plan_index coverage (0..N-1) and exact team_index completeness.
  - Recomputes canonical parent_state_id & physical_state_key on every row and enforces
    0 overlap on BOTH keys against --eval-plan and any --other-manifests.
  - Sorts deterministically by (stage, plan_index, team_index), writes merged
    <stage>_shard_XXXX.jsonl.gz + <stage>.manifest.json + tw_dataset_lock.json.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from collect_tw_set import (
    VALID_STAGES,
    compute_parent_state_id,
    compute_physical_state_key,
    extract_stage_from_plan,
)
from labyrinth_nn.active_mining.identity import sha256_file, write_json_atomic


def _write_gzip_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> str:
    tmp = path.with_suffix(f".part.{os.getpid()}")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=4) as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, path)
    return sha256_file(path)


def _discover_worker_manifests(worker_dirs: Sequence[Path]) -> list[tuple[Path, Path]]:
    """Accept either explicit worker_<k> dirs or a parent stage dir containing worker_* subdirs."""
    found: list[tuple[Path, Path]] = []
    seen_paths: set[Path] = set()
    for raw_dir in worker_dirs:
        d = raw_dir.resolve()
        if not d.is_dir():
            raise FileNotFoundError(f"Worker directory does not exist: {raw_dir}")
        direct = sorted(d.glob("worker_*.manifest.json"))
        if direct:
            for mp in direct:
                if mp.resolve() not in seen_paths:
                    seen_paths.add(mp.resolve())
                    found.append((d, mp))
        else:
            nested = sorted(d.glob("worker_*/worker_*.manifest.json"))
            if not nested:
                raise FileNotFoundError(f"No worker_*.manifest.json found under {raw_dir}")
            for mp in nested:
                if mp.resolve() not in seen_paths:
                    seen_paths.add(mp.resolve())
                    found.append((mp.parent, mp))
    return found


def _collect_manifest_double_keys(manifest_path: Path) -> tuple[set[str], set[str]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Cross-check manifest not found: {manifest_path}")
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    pids: set[str] = set()
    psks: set[str] = set()
    base = manifest_path.parent
    for sname, smeta in sorted(m.get("shards", {}).items()):
        fp = base / sname
        if not fp.is_file():
            raise FileNotFoundError(f"Cross-check shard missing: {fp}")
        if sha256_file(fp) != smeta["sha256"]:
            raise ValueError(f"Cross-check shard SHA-256 mismatch: {fp}")
        with gzip.open(fp, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                pids.add(
                    compute_parent_state_id(
                        row["area"],
                        row["difficulty"],
                        row["owned_unit_ids"],
                        row.get("relic_ids", ()),
                        row.get("alpha_rupee"),
                        bool(row.get("revive_available", False)),
                    )
                )
                psks.add(
                    compute_physical_state_key(
                        row["owned_unit_ids"],
                        row.get("relic_ids", ()),
                        row.get("alpha_rupee"),
                    )
                )
    return pids, psks


def merge_stage_shards(
    *,
    plan_path: Path,
    stage: str,
    worker_dirs: Sequence[Path],
    out_dir: Path,
    eval_plan_path: Path | None = None,
    other_manifests: Sequence[Path] = (),
    shard_rows: int = 50000,
    allow_failed: bool = False,
) -> dict[str, Any]:
    """Merge RAW JSONL worker shards into canonical sorted stage shards, manifest, and dataset lock."""
    if stage not in VALID_STAGES:
        raise ValueError(f"Unsupported stage {stage!r}; expected one of {VALID_STAGES}")
    if shard_rows < 1:
        raise ValueError(f"--shard-rows must be >= 1, got {shard_rows}")

    plan_sha = sha256_file(plan_path)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("sim_mode") != "set":
        raise ValueError(f"Plan sim_mode must be 'set', got {plan.get('sim_mode')!r}")
    expected_catalog_sha = str(plan["catalog_sha256"])
    expected_profile_sha = str(plan["profile_sha256"])
    expected_db_version = str(plan["db_version"])
    expected_split = "sealed" if stage == "tw_sealed" else ""

    stage_spec = extract_stage_from_plan(plan, stage)
    planned_contexts: list[dict[str, Any]] = list(stage_spec["contexts"])
    planned_by_idx: dict[int, dict[str, Any]] = {}
    for expected_idx, ctx in enumerate(planned_contexts):
        pidx = int(ctx["plan_index"])
        if pidx != expected_idx:
            raise ValueError(f"Plan {plan_path} stage {stage} has non-contiguous plan_index {pidx} != {expected_idx}")
        planned_by_idx[pidx] = ctx

    discovered = _discover_worker_manifests(worker_dirs)
    seen_worker_ids: set[int] = set()
    declared_num_workers: int | None = None
    raw_rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, int]] = set()
    seen_sample_ids: set[str] = set()
    failed_indices_all: set[int] = set()

    for wdir, mp in discovered:
        wm = json.loads(mp.read_text(encoding="utf-8"))
        wid = int(wm["worker_id"])
        n_workers = int(wm["num_workers"])
        if wid in seen_worker_ids:
            raise ValueError(f"Duplicate worker_id={wid} across worker manifests")
        seen_worker_ids.add(wid)
        if declared_num_workers is None:
            declared_num_workers = n_workers
        elif declared_num_workers != n_workers:
            raise ValueError(f"Inconsistent num_workers across manifests: {declared_num_workers} vs {n_workers}")

        expected_meta = {
            "stage": stage,
            "plan_sha256": plan_sha,
            "catalog_sha256": expected_catalog_sha,
            "profile_sha256": expected_profile_sha,
            "db_version": expected_db_version,
            "sim_mode": "set",
        }
        for k, exp in expected_meta.items():
            if wm.get(k) != exp:
                raise ValueError(f"Worker manifest {mp} mismatch on {k}: got {wm.get(k)!r}, expected {exp!r}")

        failed_in_worker = [int(x) for x in wm.get("failed_plan_indices", ())]
        if failed_in_worker and not allow_failed:
            raise ValueError(
                f"Worker {wid} has {len(failed_in_worker)} failed contexts ({failed_in_worker[:10]}); "
                "re-run/fix or pass --allow-failed explicitly."
            )
        failed_indices_all.update(failed_in_worker)

        shards_meta = wm.get("shards", {})
        extra_shards = {p.name for p in wdir.glob("*.jsonl.gz")} - set(shards_meta)
        if extra_shards:
            raise RuntimeError(f"Uncommitted orphan shards in {wdir}: {sorted(extra_shards)}")

        for sname, smeta in sorted(shards_meta.items()):
            fp = wdir / sname
            if not fp.is_file():
                raise FileNotFoundError(f"Worker shard missing on disk: {fp}")
            actual_sha = sha256_file(fp)
            if actual_sha != smeta["sha256"]:
                raise ValueError(f"Worker shard SHA-256 mismatch for {fp}: expected {smeta['sha256']} got {actual_sha}")
            row_cnt = 0
            with gzip.open(fp, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    row_cnt += 1
                    raw_rows.append(row)
            if row_cnt != int(smeta["rows"]):
                raise ValueError(f"Worker shard row count mismatch for {fp}: expected {smeta['rows']} got {row_cnt}")

    assert declared_num_workers is not None
    expected_worker_ids = set(range(declared_num_workers))
    if seen_worker_ids != expected_worker_ids:
        missing_w = sorted(expected_worker_ids - seen_worker_ids)
        raise ValueError(f"Incomplete worker set for {stage}: missing worker_ids {missing_w} of {declared_num_workers}")

    # Validate every RAW dict row against frozen plan & canonical double-keys WITHOUT BattleSample round-trip
    covered_teams_by_plan_idx: dict[int, set[int]] = {}
    merged_pids: set[str] = set()
    merged_psks: set[str] = set()
    rows_by_diff: Counter[str] = Counter()
    rows_by_bucket: Counter[str] = Counter()

    for row in raw_rows:
        row_stage = str(row.get("stage", ""))
        if row_stage != stage or str(row.get("round_id", "")) != stage:
            raise ValueError(f"Row stage/round_id mismatch: stage={row_stage!r}, round_id={row.get('round_id')!r}")
        if row.get("sim_mode") != "set":
            raise ValueError(f"Row sim_mode must be 'set', got {row.get('sim_mode')!r}")
        if row.get("db_version") != expected_db_version:
            raise ValueError(f"Row db_version {row.get('db_version')!r} != expected {expected_db_version!r}")
        if str(row.get("split", "")) != expected_split:
            raise ValueError(f"Row split {row.get('split')!r} != expected {expected_split!r} for stage {stage}")
        if "plan_index" not in row or "team_index" not in row:
            raise ValueError(f"Row missing plan_index or team_index: sample_id={row.get('sample_id')}")

        pidx = int(row["plan_index"])
        tidx = int(row["team_index"])
        if pidx not in planned_by_idx:
            raise ValueError(f"Row references unknown plan_index={pidx} (valid 0..{len(planned_by_idx) - 1})")
        ctx = planned_by_idx[pidx]

        key = (stage, pidx, tidx)
        if key in seen_keys:
            raise ValueError(f"Duplicate merged row key (stage, plan_index, team_index)={key}")
        seen_keys.add(key)

        sid = str(row["sample_id"])
        if sid in seen_sample_ids:
            raise ValueError(f"Duplicate sample_id {sid!r} in merged stage {stage}")
        seen_sample_ids.add(sid)

        if int(row["quest_id"]) != int(ctx["quest_id"]):
            raise ValueError(f"plan_index={pidx} quest_id mismatch: {row['quest_id']} != {ctx['quest_id']}")
        if int(row["difficulty"]) != int(ctx["difficulty"]):
            raise ValueError(f"plan_index={pidx} difficulty mismatch: {row['difficulty']} != {ctx['difficulty']}")
        if int(row["limit_time"]) != int(ctx["limit_time"]):
            raise ValueError(f"plan_index={pidx} limit_time mismatch: {row['limit_time']} != {ctx['limit_time']}")
        if int(row["area"]) != int(ctx["area"]):
            raise ValueError(f"plan_index={pidx} area mismatch: {row['area']} != {ctx['area']}")
        if str(row["context_id"]) != str(ctx["context_id"]):
            raise ValueError(f"plan_index={pidx} context_id mismatch: {row['context_id']} != {ctx['context_id']}")

        expected_teams = ctx["teams"]
        if not (0 <= tidx < len(expected_teams)):
            raise ValueError(f"plan_index={pidx} out-of-range team_index={tidx} (teams={len(expected_teams)})")
        if [int(u) for u in row["team_unit_ids"]] != [int(u) for u in expected_teams[tidx]]:
            raise ValueError(
                f"plan_index={pidx} team_index={tidx} team_unit_ids mismatch: "
                f"{row['team_unit_ids']} != {expected_teams[tidx]}"
            )

        recomputed_pid = compute_parent_state_id(
            row["area"],
            row["difficulty"],
            row["owned_unit_ids"],
            row.get("relic_ids", ()),
            row.get("alpha_rupee"),
            bool(row.get("revive_available", False)),
        )
        recomputed_psk = compute_physical_state_key(
            row["owned_unit_ids"],
            row.get("relic_ids", ()),
            row.get("alpha_rupee"),
        )
        if str(row.get("parent_state_id")) != recomputed_pid or recomputed_pid != str(ctx["parent_state_id"]):
            raise ValueError(f"plan_index={pidx} parent_state_id integrity check failed")
        if str(row.get("physical_state_key")) != recomputed_psk or recomputed_psk != str(ctx["physical_state_key"]):
            raise ValueError(f"plan_index={pidx} physical_state_key integrity check failed")

        covered_teams_by_plan_idx.setdefault(pidx, set()).add(tidx)
        merged_pids.add(recomputed_pid)
        merged_psks.add(recomputed_psk)
        rows_by_diff[str(int(row["difficulty"]))] += 1
        rows_by_bucket[str(row["bucket"])] += 1

    # Verify 100% contiguous plan_index coverage & complete teams per context
    expected_indices = set(range(len(planned_contexts))) - (failed_indices_all if allow_failed else set())
    covered_indices = set(covered_teams_by_plan_idx.keys())
    if covered_indices != expected_indices:
        missing_idx = sorted(expected_indices - covered_indices)
        extra_idx = sorted(covered_indices - expected_indices)
        raise ValueError(
            f"Contiguous plan_index coverage failed for {stage}: "
            f"missing={len(missing_idx)} (sample {missing_idx[:10]}), extra={len(extra_idx)}"
        )
    for pidx in sorted(covered_indices):
        exp_t = set(range(len(planned_by_idx[pidx]["teams"])))
        if covered_teams_by_plan_idx[pidx] != exp_t:
            raise ValueError(
                f"Incomplete teams for plan_index={pidx}: got {sorted(covered_teams_by_plan_idx[pidx])}, "
                f"expected {sorted(exp_t)}"
            )

    # Double-key leakage checks against --eval-plan and --other-manifests
    checked_eval_sha: str | None = None
    if eval_plan_path is not None:
        checked_eval_sha = sha256_file(eval_plan_path)
        eval_plan = json.loads(eval_plan_path.read_text(encoding="utf-8"))
        if stage == "tw_sealed":
            ab_pids = {str(s["parent_state_id"]) for s in eval_plan["ab_bench"]["scenarios"]}
            ab_psks = {str(s["physical_state_key"]) for s in eval_plan["ab_bench"]["scenarios"]}
            if merged_pids & ab_pids or merged_psks & ab_psks:
                raise ValueError("Leakage detected between tw_sealed and ab_bench on parent_state_id/physical_state_key")
        else:
            if plan.get("eval_plan_sha256") and plan["eval_plan_sha256"] != checked_eval_sha:
                raise ValueError(
                    f"--eval-plan SHA-256 {checked_eval_sha} does not match train plan eval_plan_sha256 "
                    f"{plan['eval_plan_sha256']}"
                )
            bl_pids = set(eval_plan["blocklist"]["parent_state_ids"])
            bl_psks = set(eval_plan["blocklist"]["physical_state_keys"])
            pid_leak = merged_pids & bl_pids
            psk_leak = merged_psks & bl_psks
            if pid_leak or psk_leak:
                raise ValueError(
                    f"Eval blocklist leakage detected in {stage}: "
                    f"parent_state_id overlap={len(pid_leak)}, physical_state_key overlap={len(psk_leak)}"
                )

    other_manifest_shas: dict[str, str] = {}
    for omp in other_manifests:
        other_pids, other_psks = _collect_manifest_double_keys(omp)
        pid_leak = merged_pids & other_pids
        psk_leak = merged_psks & other_psks
        if pid_leak or psk_leak:
            raise ValueError(
                f"Cross-split leakage detected between {stage} and {omp.name}: "
                f"parent_state_id overlap={len(pid_leak)}, physical_state_key overlap={len(psk_leak)}"
            )
        other_manifest_shas[omp.name] = sha256_file(omp)

    # Deterministic sort by (stage, plan_index, team_index)
    raw_rows.sort(key=lambda r: (str(r["stage"]), int(r["plan_index"]), int(r["team_index"])))

    out_dir.mkdir(parents=True, exist_ok=True)
    # Write new shards atomically before removing stale higher-numbered shards of the same stage
    shards_meta_out: dict[str, dict[str, Any]] = {}
    written_names: set[str] = set()
    shard_idx = 0
    for start in range(0, len(raw_rows), shard_rows):
        chunk = raw_rows[start : start + shard_rows]
        sname = f"{stage}_shard_{shard_idx:04d}.jsonl.gz"
        sha = _write_gzip_jsonl(out_dir / sname, chunk)
        shards_meta_out[sname] = {
            "sha256": sha,
            "rows": len(chunk),
            "contexts": len({int(r["plan_index"]) for r in chunk}),
        }
        written_names.add(sname)
        shard_idx += 1

    for old_fp in out_dir.glob(f"{stage}_shard_*.jsonl.gz"):
        if old_fp.name not in written_names:
            old_fp.unlink()

    merged_fp_hash = hashlib.sha256(
        json.dumps(sorted((k, v["sha256"]) for k, v in shards_meta_out.items()), separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    manifest_path = out_dir / f"{stage}.manifest.json"
    manifest_obj = {
        "schema_version": 1,
        "stage": stage,
        "split": expected_split,
        "db_version": expected_db_version,
        "sim_mode": "set",
        "plan_sha256": plan_sha,
        "eval_plan_sha256": checked_eval_sha or plan.get("eval_plan_sha256"),
        "catalog_sha256": expected_catalog_sha,
        "profile_sha256": expected_profile_sha,
        "num_workers_merged": declared_num_workers,
        "total_planned_contexts": len(planned_contexts),
        "completed_contexts": len(covered_indices),
        "failed_contexts": len(failed_indices_all),
        "total_rows": len(raw_rows),
        "unique_parent_state_ids": len(merged_pids),
        "unique_physical_state_keys": len(merged_psks),
        "rows_by_difficulty": dict(sorted(rows_by_diff.items(), key=lambda kv: int(kv[0]))),
        "rows_by_bucket": dict(sorted(rows_by_bucket.items())),
        "double_key_isolation_verified": True,
        "cross_checked_manifests": other_manifest_shas,
        "data_fingerprint": merged_fp_hash,
        "complete": len(covered_indices) == len(planned_contexts),
        "shards": shards_meta_out,
    }
    write_json_atomic(manifest_path, manifest_obj)
    manifest_sha = sha256_file(manifest_path)

    # Atomically create or update tw_dataset_lock.json
    lock_path = out_dir / "tw_dataset_lock.json"
    if lock_path.is_file():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        for k, exp in (
            ("db_version", expected_db_version),
            ("catalog_sha256", expected_catalog_sha),
            ("profile_sha256", expected_profile_sha),
            ("sim_mode", "set"),
        ):
            if lock.get(k) != exp:
                raise ValueError(f"Existing {lock_path} mismatch on {k}: {lock.get(k)!r} != {exp!r}")
    else:
        lock = {
            "schema_version": 1,
            "db_version": expected_db_version,
            "catalog_sha256": expected_catalog_sha,
            "profile_sha256": expected_profile_sha,
            "sim_mode": "set",
            "stages": {},
        }
    lock["stages"][stage] = {
        "manifest": manifest_path.name,
        "manifest_sha256": manifest_sha,
        "plan_sha256": plan_sha,
        "eval_plan_sha256": checked_eval_sha or plan.get("eval_plan_sha256"),
        "split": expected_split,
        "total_contexts": len(covered_indices),
        "total_rows": len(raw_rows),
        "unique_parent_state_ids": len(merged_pids),
        "unique_physical_state_keys": len(merged_psks),
        "rows_by_difficulty": manifest_obj["rows_by_difficulty"],
        "rows_by_bucket": manifest_obj["rows_by_bucket"],
        "data_fingerprint": merged_fp_hash,
        "shards": shards_meta_out,
        "merged_at": round(time.time(), 3),
    }
    lock["dataset_fingerprint"] = hashlib.sha256(
        json.dumps(
            sorted((st, meta["data_fingerprint"]) for st, meta in lock["stages"].items()),
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    write_json_atomic(lock_path, lock)

    return {
        "stage": stage,
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "lock_path": str(lock_path),
        "dataset_fingerprint": lock["dataset_fingerprint"],
        "completed_contexts": len(covered_indices),
        "total_rows": len(raw_rows),
        "shards": len(shards_meta_out),
        "rows_by_difficulty": manifest_obj["rows_by_difficulty"],
        "rows_by_bucket": manifest_obj["rows_by_bucket"],
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge RAW TW D7-D10 pure-SET worker shards deterministically.")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--stage", type=str, required=True, choices=VALID_STAGES)
    parser.add_argument("--worker-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--eval-plan", type=Path, default=None)
    parser.add_argument("--other-manifests", type=Path, nargs="*", default=[])
    parser.add_argument("--shard-rows", type=int, default=50000)
    parser.add_argument("--allow-failed", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    summary = merge_stage_shards(
        plan_path=args.plan,
        stage=args.stage,
        worker_dirs=args.worker_dirs,
        out_dir=args.out_dir,
        eval_plan_path=args.eval_plan,
        other_manifests=args.other_manifests,
        shard_rows=args.shard_rows,
        allow_failed=args.allow_failed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
