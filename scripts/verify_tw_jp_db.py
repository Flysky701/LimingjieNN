"""Verify JP character SQLite DB compatibility against a locked TW master DB.

Hard pass criteria (exit code 0 only if all pass):
  1. All TW labyrinth_npc_unit_data units (333 on tw_620030) exist in JP unit_data.
  2. JP max promotion_level >= max(42, TW max promotion_level).
  3. JP max connect_rank >= max(15, TW max connect_rank).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _has_table(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    return row is not None


def _max_int(conn: sqlite3.Connection, table: str, col: str) -> int:
    if not _has_table(conn, table):
        return 0
    row = conn.execute(f'SELECT MAX("{col}") FROM "{table}"').fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def _table_count(conn: sqlite3.Connection, table: str) -> int:
    if not _has_table(conn, table):
        return 0
    row = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def verify_tw_jp_dbs(
    jp_db_path: Path,
    tw_db_path: Path,
    *,
    min_rank: int = 42,
    min_connect_rank: int = 15,
) -> dict[str, Any]:
    if not jp_db_path.is_file():
        raise FileNotFoundError(f"JP database does not exist: {jp_db_path}")
    if not tw_db_path.is_file():
        raise FileNotFoundError(f"TW database does not exist: {tw_db_path}")

    jp_uri = f"{jp_db_path.resolve().as_uri()}?mode=ro"
    tw_uri = f"{tw_db_path.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(jp_uri, uri=True)) as jp, closing(sqlite3.connect(tw_uri, uri=True)) as tw:
        tw_npcs = sorted(
            int(r[0]) for r in tw.execute("SELECT unit_id FROM labyrinth_npc_unit_data")
        )
        jp_units = {int(r[0]) for r in jp.execute("SELECT unit_id FROM unit_data")}
        missing_npcs = [uid for uid in tw_npcs if uid not in jp_units]

        tw_max_rank = _max_int(tw, "unit_promotion", "promotion_level")
        jp_max_rank = _max_int(jp, "unit_promotion", "promotion_level")
        required_rank = max(int(min_rank), tw_max_rank)

        tw_max_cr = _max_int(tw, "connect_rank_chart", "rank")
        jp_max_cr = _max_int(jp, "connect_rank_chart", "rank")
        required_cr = max(int(min_connect_rank), tw_max_cr)

        tw_max_lv = _max_int(tw, "experience_team", "team_level")
        jp_max_lv = _max_int(jp, "experience_team", "team_level")
        tw_enhance_nodes = _table_count(tw, "labyrinth_enhance_node")
        jp_enhance_nodes = _table_count(jp, "labyrinth_enhance_node")

        tw_npc_set = set(tw_npcs)
        tw_6star = (
            {int(r[0]) for r in tw.execute("SELECT unit_id FROM unit_rarity WHERE rarity=6") if int(r[0]) in tw_npc_set}
            if _has_table(tw, "unit_rarity") else set()
        )
        jp_6star = (
            {int(r[0]) for r in jp.execute("SELECT unit_id FROM unit_rarity WHERE rarity=6") if int(r[0]) in tw_npc_set}
            if _has_table(jp, "unit_rarity") else set()
        )

        missing_ue1: list[int] = []
        missing_ue2: list[int] = []
        if _has_table(tw, "unit_unique_equipment") and _has_table(jp, "unit_unique_equipment"):
            tw_ue1 = {int(r[0]) for r in tw.execute("SELECT unit_id FROM unit_unique_equipment WHERE equip_slot=1") if int(r[0]) in tw_npc_set}
            jp_ue1 = {int(r[0]) for r in jp.execute("SELECT unit_id FROM unit_unique_equipment WHERE equip_slot=1")}
            missing_ue1 = sorted(tw_ue1 - jp_ue1)
            tw_ue2 = {int(r[0]) for r in tw.execute("SELECT unit_id FROM unit_unique_equipment WHERE equip_slot=2") if int(r[0]) in tw_npc_set}
            jp_ue2 = {int(r[0]) for r in jp.execute("SELECT unit_id FROM unit_unique_equipment WHERE equip_slot=2")}
            missing_ue2 = sorted(tw_ue2 - jp_ue2)

        shared_action_diff_count = 0
        shared_action_diff_units: list[int] = []
        if _has_table(tw, "skill_action") and _has_table(jp, "skill_action"):
            cols = (
                "action_id, action_type, action_detail_1, action_detail_2, action_detail_3, "
                "action_value_1, action_value_2, action_value_3, action_value_4, action_value_5, "
                "action_value_6, action_value_7, target_assignment, target_area, target_range, "
                "target_type, target_number, target_count"
            )
            tw_sa = {int(r[0]): r[1:] for r in tw.execute(f"SELECT {cols} FROM skill_action WHERE action_id < 200000000")}
            jp_sa = {int(r[0]): r[1:] for r in jp.execute(f"SELECT {cols} FROM skill_action WHERE action_id < 200000000")}
            diffs = [aid for aid in (set(tw_sa) & set(jp_sa)) if tw_sa[aid] != jp_sa[aid]]
            shared_action_diff_count = len(diffs)
            shared_action_diff_units = sorted({(aid // 100000) * 100 + 1 for aid in diffs})

    checks = {
        "all_tw_npcs_present": len(missing_npcs) == 0 and len(tw_npcs) > 0,
        "jp_max_rank_sufficient": jp_max_rank >= required_rank,
        "jp_connect_rank_sufficient": jp_max_cr >= required_cr,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "jp_db": {"path": str(jp_db_path), "sha256": _sha256_file(jp_db_path)},
        "tw_db": {"path": str(tw_db_path), "sha256": _sha256_file(tw_db_path)},
        "tw_npc_count": len(tw_npcs),
        "present_tw_npc_count": len(tw_npcs) - len(missing_npcs),
        "missing_tw_npc_units": missing_npcs,
        "rank": {"tw_max": tw_max_rank, "jp_max": jp_max_rank, "required_min": required_rank},
        "connect_rank": {"tw_max": tw_max_cr, "jp_max": jp_max_cr, "required_min": required_cr},
        "team_level": {"tw_max": tw_max_lv, "jp_max": jp_max_lv},
        "enhance_nodes": {"tw_count": tw_enhance_nodes, "jp_count": jp_enhance_nodes},
        "advisories": {
            "missing_tw_6star_in_jp": sorted(tw_6star - jp_6star),
            "extra_jp_6star_not_in_tw": sorted(jp_6star - tw_6star),
            "missing_tw_ue1_in_jp": missing_ue1,
            "missing_tw_ue2_in_jp": missing_ue2,
            "shared_player_skill_action_diffs": shared_action_diff_count,
            "shared_player_skill_action_diff_unit_count": len(shared_action_diff_units),
            "shared_player_skill_action_diff_units_sample": shared_action_diff_units[:25],
        },
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jp-db", type=Path, required=True, help="Unhashed JP character database (e.g. jp10070600.db)")
    ap.add_argument("--tw-db", type=Path, required=True, help="Unhashed TW master database (e.g. master_tw_unhash_620030_2026-12-28.db)")
    ap.add_argument("--min-rank", type=int, default=42)
    ap.add_argument("--min-connect-rank", type=int, default=15)
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    args = ap.parse_args(argv)

    try:
        report = verify_tw_jp_dbs(
            args.jp_db, args.tw_db, min_rank=args.min_rank, min_connect_rank=args.min_connect_rank
        )
    except (OSError, sqlite3.Error, ValueError) as exc:
        err = {"passed": False, "error": str(exc)}
        print(json.dumps(err, ensure_ascii=False, indent=2))
        return 2

    if args.out is not None:
        _write_json_atomic(args.out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
