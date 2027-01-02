"""Plan-First resumable TW (tw_620030) D7-D10 pure-SET simulator collector.

Two-phase Plan-First workflow designed for deterministic single-PC execution
(7800X3D + RTX 4070 Ti Super) with optional multi-worker modulo sharding:

  1. ``plan``: Freezes deterministic eval & training plans with double-key
     isolation (canonical ``parent_state_id`` AND difficulty-agnostic
     ``physical_state_key`` over ``(owned, relics, gold)``):
       - ``tw_eval_plan.json``:
           * ``sealed`` (``tw_sealed``): 2,000 ctx (500/diff x 8 teams x 3 seeds 55001..55003)
           * ``ab_bench``: 256 ctx (64/diff x 21 confirm seeds 60001..60021, 50% normal/50% tight, 6 buckets)
           * ``blocklist``: union of ``parent_state_ids`` and ``physical_state_keys``
       - ``tw_train_plan.json``:
           * Tier 1: ``tw_base_t1`` (12,000 ctx = 3,000/diff x 12 teams, 2 anchor + top-3 x 4 confirm)
             and ``tw_new_units_t1`` (1,150 ctx = 50/unit x 23 new TW units x 8 teams [5 with + 3 without] x 4 seeds)
           * Tier 2 (``--tier 2``): strictly additive ``tw_base_t2`` (+16,000 ctx -> 28,000 total with
             D7:5.5k/D8:6.5k/D9:7.5k/D10:8.5k x 16 teams) and ``tw_new_units_t2`` (+1,150 ctx).

  2. ``run``: Executes one stage (``tw_sealed``, ``tw_base_t1``, ``tw_base_t2``,
     ``tw_new_units_t1``, ``tw_new_units_t2``) under strictly pure SET mode
     (``is_auto_mode=False, is_set_mode=True, is_seman_mode=False``), writing
     raw R4-compatible ``.jsonl.gz`` shards into ``<out-dir>/worker_<k>/``,
     ``worker_<k>.manifest.json``, and atomic ``receipt.json``.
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

from labyrinth_nn.active_mining.identity import sha256_file, write_json_atomic
from labyrinth_nn.catalog.schema import FeatureCatalog, QuestEntry
from labyrinth_nn.data.sample_schema import BattleSample, SingleRunResult, aggregate_runs
from labyrinth_nn.data.sim_client import SimClient, SimulationConfig, SimulationError, SimulationTimeoutError

TW_DIFFICULTIES: tuple[int, ...] = (7, 8, 9, 10)
TW_NEW_UNIT_IDS: tuple[int, ...] = (
    136501, 136901, 137601, 137901, 138001, 138101, 138201, 138301,
    138701, 138801, 138901, 139001, 139101, 139501, 139601, 139701,
    139801, 139901, 140001, 140101, 140201, 140301, 140501,
)
CANONICAL_BUCKETS: tuple[str, ...] = (
    "normal",
    "other_ex",
    "robot_ex",
    "special_dual_ex",
    "boss_3f_d5",
    "boss_5f_d5",
)
VALID_STAGES: tuple[str, ...] = (
    "tw_sealed",
    "tw_base_t1",
    "tw_base_t2",
    "tw_new_units_t1",
    "tw_new_units_t2",
)

SEALED_SEEDS: tuple[int, ...] = (55001, 55002, 55003)
AB_CONFIRM_SEEDS: tuple[int, ...] = tuple(range(60001, 60022))
BASE_T1_ANCHOR_SEEDS: tuple[int, ...] = (51001, 51002)
BASE_T1_CONFIRM_SEEDS: tuple[int, ...] = (51003, 51004, 51005, 51006)
BASE_T2_ANCHOR_SEEDS: tuple[int, ...] = (52001, 52002)
BASE_T2_CONFIRM_SEEDS: tuple[int, ...] = (52003, 52004, 52005, 52006)
NEW_UNITS_T1_SEEDS: tuple[int, ...] = (54001, 54002, 54003, 54004)
NEW_UNITS_T2_SEEDS: tuple[int, ...] = (54101, 54102, 54103, 54104)

# Per-difficulty bucket weights / exact canonical distributions
AB_BUCKET_SHARES: dict[str, int] = {
    "normal": 8,
    "other_ex": 8,
    "robot_ex": 12,
    "special_dual_ex": 12,
    "boss_3f_d5": 12,
    "boss_5f_d5": 12,
}
DEFAULT_BUCKET_WEIGHTS: dict[str, float] = {
    "normal": 0.30,
    "other_ex": 0.12,
    "robot_ex": 0.12,
    "special_dual_ex": 0.14,
    "boss_3f_d5": 0.16,
    "boss_5f_d5": 0.16,
}
BASE_T2_DEFAULT_EXTRA_BY_DIFF: dict[int, int] = {
    7: 2500,
    8: 3500,
    9: 4500,
    10: 5500,
}

AREA_ROSTER_RANGE: dict[int, tuple[int, int]] = {
    1: (7, 12),
    2: (10, 16),
    3: (13, 22),
    4: (17, 28),
    5: (20, 36),
}
AREA_RELIC_RANGE: dict[int, tuple[int, int]] = {
    1: (0, 4),
    2: (2, 7),
    3: (5, 11),
    4: (8, 15),
    5: (11, 20),
}
TIGHT_ROSTER_RANGE: tuple[int, int] = (8, 18)
TIGHT_RELIC_RANGE: tuple[int, int] = (1, 8)
REVIVE_RELIC_ID = 50002


def infer_quest_difficulty(quest: QuestEntry) -> int:
    """Resolve quest difficulty: explicit quest.difficulty first, else exact pure-DB TW quest_id rule."""
    explicit = int(getattr(quest, "difficulty", 0) or 0)
    if explicit > 0:
        return explicit
    qid = int(quest.quest_id)
    qtype = int(getattr(quest, "quest_type", 0) or 0)
    mid = (qid // 100) % 1000
    suf = qid % 100
    if qtype == 1 or (qtype == 0 and 100 <= mid <= 199):
        if 137 <= mid <= 172 and 1 <= suf <= 5:
            return 5 + suf
        if 101 <= mid <= 136 and 1 <= suf <= 5:
            return suf
    if qtype == 2 or (qtype == 0 and 200 <= mid <= 299):
        if 213 <= mid <= 228 and 1 <= suf <= 5:
            return 5 + suf
        if 201 <= mid <= 212 and 1 <= suf <= 5:
            return suf
    if qtype == 3 or (qtype == 0 and 300 <= mid <= 399):
        if 321 <= mid <= 345:
            return 6 + (mid - 321) // 5
        if 316 <= mid <= 320:
            return 5
        if 311 <= mid <= 315:
            return 4
        if 306 <= mid <= 310:
            return 3
        if 301 <= mid <= 305:
            return 2 if suf == 2 else 1
    return 5


def team_sig(team: Sequence[int]) -> str:
    return ",".join(str(int(u)) for u in sorted(team))


def derived_rng(base_seed: int, namespace: str, key: str) -> random.Random:
    digest = hashlib.sha256(f"{base_seed}|{namespace}|{key}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def compute_parent_state_id(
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


def compute_physical_state_key(
    owned_unit_ids: Sequence[int],
    relic_ids: Sequence[int],
    alpha_rupee: int | None,
) -> str:
    """Difficulty- and area-agnostic physical state key over (owned, relics, gold)."""
    payload = {
        "owned": sorted(int(u) for u in owned_unit_ids),
        "relics": sorted(int(r) for r in relic_ids),
        "gold": None if alpha_rupee is None else int(alpha_rupee),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "psk_" + hashlib.sha256(raw).hexdigest()[:24]


def sample_id_tw(
    stage: str,
    db_version: str,
    quest_id: int,
    pid: str,
    team: Sequence[int],
    *,
    plan_index: int,
) -> str:
    raw = "|".join((stage, db_version, str(int(plan_index)), str(int(quest_id)), pid, team_sig(team)))
    return "tw_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def validate_pure_set_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly require pure SET mode (IsAutoMode=False, IsSetMode=True, IsSemanMode=False)."""
    auto = profile.get("is_auto_mode")
    set_mode = profile.get("is_set_mode")
    seman = profile.get("is_seman_mode")
    if auto is not False or set_mode is not True or seman is not False:
        raise ValueError(
            "TW pure-SET collection requires exact profile flags "
            "is_auto_mode=False, is_set_mode=True, is_seman_mode=False; "
            f"got is_auto_mode={auto!r}, is_set_mode={set_mode!r}, is_seman_mode={seman!r}"
        )
    return dict(profile)


def parse_int_csv(text: str) -> list[int]:
    vals = [int(tok.strip()) for tok in text.split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty comma-separated integer list, got: {text!r}")
    return vals


def allocate_bucket_counts(
    total: int,
    active_buckets: Sequence[str],
    weights: Mapping[str, float],
) -> dict[str, int]:
    """Deterministically allocate integer counts across active_buckets summing strictly to total."""
    if total < 0:
        raise ValueError(f"Allocation total must be >= 0, got {total}")
    if not active_buckets:
        raise ValueError("No active buckets available for allocation")
    if total == 0:
        return {b: 0 for b in active_buckets}
    w_sum = sum(float(weights.get(b, 1.0)) for b in active_buckets)
    exact = [(b, total * float(weights.get(b, 1.0)) / w_sum) for b in active_buckets]
    counts = {b: int(math.floor(val)) for b, val in exact}
    rem = total - sum(counts.values())
    order = sorted(exact, key=lambda item: (-(item[1] - math.floor(item[1])), active_buckets.index(item[0])))
    for b, _ in order[:rem]:
        counts[b] += 1
    assert sum(counts.values()) == total
    return counts


def _unit_counts(catalog: FeatureCatalog, owned: Sequence[int]) -> tuple[list[int], list[int]]:
    roles = [sum(catalog.units[u].role_id == r for u in owned) for r in range(1, 9)]
    talents = [sum(catalog.units[u].talent_id == t for u in owned) for t in range(1, 6)]
    return roles, talents


def _set_unit_score(catalog: FeatureCatalog, uid: int, *, mode: str = "turbo") -> float:
    """Objective DB-driven heuristic score using real schema.py mech_flags for SET team diversity."""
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
    return (
        2.2 * float(mf.get("barrier_shield", False))
        + 2.0 * float(mf.get("heal_or_regen", False))
        + 1.6 * float(mf.get("tp_battery_ally", False))
        + 1.5 * float(mf.get("taunt_decoy", False))
        + 1.2 * float(mf.get("dispel", False))
        + 0.8 * float(mf.get("cc_abnormal", False))
    )


def _sort_team(catalog: FeatureCatalog, ids: Sequence[int]) -> list[int]:
    return sorted((int(u) for u in ids), key=lambda u: (catalog.units[u].search_area_width, u))


def generate_tw_diverse_teams(
    owned: Sequence[int],
    catalog: FeatureCatalog,
    rng: random.Random,
    *,
    k: int = 12,
) -> list[list[int]]:
    """Generate k unique diverse SET-native teams ordered by (search_area_width, unit_id)."""
    roster = sorted(set(int(u) for u in owned))
    size = min(5, len(roster))
    if size < 1:
        return []
    target = min(k, math.comb(len(roster), size))
    chosen: list[list[int]] = []
    seen: set[str] = set()

    def try_add(ids: Sequence[int]) -> bool:
        uniq = sorted(set(int(u) for u in ids))
        if len(uniq) != size:
            return False
        sig = team_sig(uniq)
        if sig in seen:
            return False
        seen.add(sig)
        chosen.append(_sort_team(catalog, uniq))
        return True

    def ranked(mode: str) -> list[int]:
        return sorted(roster, key=lambda u: (-_set_unit_score(catalog, u, mode=mode), rng.random(), u))

    by_turbo = ranked("turbo")
    by_phys = ranked("phys")
    by_magic = ranked("magic")
    by_sustain = ranked("sustain")

    # 1. Core SET archetypes (turbo, phys, magic, sustain) + slight slot rotations
    for order in (by_turbo, by_phys, by_magic, by_sustain):
        if len(chosen) >= target:
            break
        try_add(order[:size])
        if len(chosen) < target and len(order) >= size + 1:
            try_add(order[: size - 1] + [order[size]])
        if len(chosen) < target and len(order) >= size + 2:
            try_add(order[: size - 2] + order[size : size + 2])

    # 2. Pure-talent & 4+1 talent SET teams
    talent_counts = Counter(catalog.units[u].talent_id for u in roster)
    for t_id, _ in talent_counts.most_common():
        if len(chosen) >= target:
            break
        same = [u for u in by_turbo if catalog.units[u].talent_id == t_id]
        others = [u for u in by_turbo if catalog.units[u].talent_id != t_id]
        if len(same) >= size:
            try_add(same[:size])
            if len(chosen) < target and len(same) > size:
                try_add(same[: size - 1] + [same[size]])
        elif len(same) >= size - 1 and others:
            try_add(same[: size - 1] + [others[0]])

    # 3. No-healer speedrun SET variant
    if len(chosen) < target:
        no_heal = [u for u in by_turbo if not catalog.units[u].mech_flags.get("heal_or_regen", False)]
        if len(no_heal) >= size:
            try_add(no_heal[:size])

    # 4. Local swaps + uniform random exploration
    attempts = 0
    while len(chosen) < target and attempts < 600:
        attempts += 1
        if chosen and attempts % 3 != 0 and len(roster) > size:
            base = list(chosen[rng.randrange(len(chosen))])
            n_swap = 1 if attempts % 2 == 0 else min(2, len(roster) - size)
            drop = set(rng.sample(base, n_swap))
            avail = [u for u in roster if u not in base]
            if len(avail) >= n_swap:
                try_add([u for u in base if u not in drop] + rng.sample(avail, n_swap))
        else:
            try_add(rng.sample(roster, size))

    return chosen[:target]


def generate_tw_new_unit_teams(
    focus_uid: int,
    owned: Sequence[int],
    catalog: FeatureCatalog,
    rng: random.Random,
    *,
    k: int = 8,
    with_focus: int = 5,
) -> list[list[int]]:
    """Generate k unique 5-unit teams: first with_focus include focus_uid, rest exclude focus_uid."""
    roster = sorted(set(int(u) for u in owned))
    if focus_uid not in roster:
        raise ValueError(f"Focus unit {focus_uid} missing from owned roster")
    size = min(5, len(roster))
    others = [u for u in roster if u != focus_uid]
    if len(others) < size:
        raise ValueError(f"Owned roster too small ({len(roster)}) to build counterfactual teams excluding {focus_uid}")

    focus_unit = catalog.units[focus_uid]
    chosen: list[list[int]] = []
    seen: set[str] = set()

    def try_add(ids: Sequence[int]) -> bool:
        uniq = sorted(set(int(u) for u in ids))
        if len(uniq) != size:
            return False
        sig = team_sig(uniq)
        if sig in seen:
            return False
        seen.add(sig)
        chosen.append(_sort_team(catalog, uniq))
        return True

    need_others = size - 1
    by_turbo = sorted(others, key=lambda u: (-_set_unit_score(catalog, u, mode="turbo"), rng.random(), u))
    same_talent = [u for u in by_turbo if catalog.units[u].talent_id == focus_unit.talent_id]
    same_atk = [u for u in by_turbo if catalog.units[u].atk_type == focus_unit.atk_type]
    by_sustain = sorted(others, key=lambda u: (-_set_unit_score(catalog, u, mode="sustain"), rng.random(), u))

    seeds_with = [
        [focus_uid] + (same_talent + [u for u in by_turbo if u not in same_talent])[:need_others],
        [focus_uid] + (same_atk + [u for u in by_turbo if u not in same_atk])[:need_others],
        [focus_uid] + by_turbo[:need_others],
        [focus_uid] + by_sustain[:need_others],
    ]
    for cand in seeds_with:
        if len(chosen) < with_focus:
            try_add(cand)
    attempts = 0
    while len(chosen) < with_focus and attempts < 300:
        attempts += 1
        try_add([focus_uid] + rng.sample(others, need_others))

    seeds_without = [
        by_turbo[:size],
        (same_talent + [u for u in by_turbo if u not in same_talent])[:size],
        (same_atk + [u for u in by_turbo if u not in same_atk])[:size],
    ]
    for cand in seeds_without:
        if len(chosen) < k:
            try_add(cand)
    attempts = 0
    while len(chosen) < k and attempts < 300:
        attempts += 1
        try_add(rng.sample(others, size))

    if len(chosen) != k:
        raise RuntimeError(f"Could not generate {k} unique counterfactual teams for focus unit {focus_uid}")
    n_with = sum(1 for t in chosen if focus_uid in t)
    if n_with != with_focus:
        raise RuntimeError(f"Expected {with_focus} teams with focus unit {focus_uid}, got {n_with}")
    return chosen


def _sample_physical_state(
    rng: random.Random,
    area: int,
    bucket: str,
    valid_units: Sequence[int],
    all_relics: Sequence[int],
    *,
    pool_regime: str = "auto",
    focus_uid: int | None = None,
    catalog: FeatureCatalog | None = None,
) -> tuple[list[int], list[int], int | None, bool, str]:
    if pool_regime == "tight":
        effective_regime = "tight"
    elif pool_regime == "normal":
        effective_regime = "normal"
    else:
        tight_prob = 0.28 if bucket != "normal" else 0.15
        effective_regime = "tight" if rng.random() < tight_prob else "normal"

    if effective_regime == "tight":
        lo_u, hi_u = TIGHT_ROSTER_RANGE
        lo_r, hi_r = TIGHT_RELIC_RANGE
    else:
        lo_u, hi_u = AREA_ROSTER_RANGE.get(area, (14, 26))
        lo_r, hi_r = AREA_RELIC_RANGE.get(area, (4, 14))

    min_needed = 8 if focus_uid is not None else 7
    lo_u = min(len(valid_units), max(lo_u, min_needed))
    hi_u = min(len(valid_units), max(lo_u, hi_u))
    n_u = rng.randint(lo_u, hi_u)
    lo_r_eff = min(len(all_relics), lo_r)
    hi_r_eff = min(len(all_relics), max(lo_r_eff, hi_r))
    n_r = rng.randint(lo_r_eff, hi_r_eff) if all_relics else 0

    if focus_uid is not None and catalog is not None:
        focus_talent = catalog.units[focus_uid].talent_id
        others = [u for u in valid_units if u != focus_uid]
        same_talent = [u for u in others if catalog.units[u].talent_id == focus_talent]
        n_same = min(len(same_talent), rng.randint(2, min(5, max(2, n_u - 1)))) if same_talent else 0
        picked_same = rng.sample(same_talent, n_same) if n_same > 0 else []
        picked_same_set = set(picked_same)
        remaining = [u for u in others if u not in picked_same_set]
        picked_rest = rng.sample(remaining, n_u - 1 - len(picked_same))
        owned = sorted([focus_uid, *picked_same, *picked_rest])
    else:
        owned = sorted(rng.sample(valid_units, n_u))

    relics = sorted(rng.sample(all_relics, n_r)) if n_r > 0 else []
    gold = None if rng.random() < 0.10 else rng.randint(0, 10000)
    revive = REVIVE_RELIC_ID in relics
    return owned, relics, gold, revive, effective_regime


def _index_quests_by_diff_bucket(
    catalog: FeatureCatalog,
    difficulties: Sequence[int],
) -> dict[int, dict[str, list[QuestEntry]]]:
    diff_set = set(int(d) for d in difficulties)
    out: dict[int, dict[str, list[QuestEntry]]] = {d: defaultdict(list) for d in difficulties}
    for qid in sorted(catalog.quests):
        q = catalog.quests[qid]
        if q.bucket not in CANONICAL_BUCKETS:
            continue
        diff = infer_quest_difficulty(q)
        if diff in diff_set:
            out[diff][q.bucket].append(q)
    for d in difficulties:
        total_q = sum(len(v) for v in out[d].values())
        if total_q == 0:
            raise ValueError(
                f"Catalog {catalog.db_version!r} contains 0 canonical quests for difficulty D{d}; "
                "ensure catalog was built with --difficulty-range covering target difficulties."
            )
    return out


def validate_planned_context(ctx: Mapping[str, Any], catalog: FeatureCatalog) -> None:
    """Strictly validate quest/wave/difficulty/area/limit_time and canonical double-key hashes."""
    qid = int(ctx["quest_id"])
    if qid not in catalog.quests:
        raise ValueError(f"Planned context {ctx.get('context_id')} references unknown quest_id {qid}")
    q = catalog.quests[qid]
    expected_diff = infer_quest_difficulty(q)
    if int(ctx["wave_group_id"]) != int(q.wave_group_id) or int(q.wave_group_id) <= 0:
        raise ValueError(
            f"Context {ctx.get('context_id')} wave_group_id={ctx['wave_group_id']} != catalog {q.wave_group_id}"
        )
    if int(ctx["difficulty"]) != expected_diff:
        raise ValueError(
            f"Context {ctx.get('context_id')} difficulty={ctx['difficulty']} != quest D{expected_diff} (quest_id={qid})"
        )
    if int(ctx["area"]) != int(q.area) or not (1 <= int(q.area) <= max(5, catalog.max_area)):
        raise ValueError(f"Context {ctx.get('context_id')} area={ctx['area']} != catalog {q.area}")
    if int(ctx["limit_time"]) != int(q.limit_time) or int(q.limit_time) <= 0:
        raise ValueError(
            f"Context {ctx.get('context_id')} limit_time={ctx['limit_time']} != catalog {q.limit_time}"
        )
    if int(ctx["difficulty"]) == 10 and int(q.limit_time) != 85:
        raise ValueError(f"D10 quest {qid} has limit_time={q.limit_time}, expected 85s")
    if int(ctx["difficulty"]) in (7, 8, 9) and int(q.limit_time) != 90:
        raise ValueError(f"D{ctx['difficulty']} quest {qid} has limit_time={q.limit_time}, expected 90s")
    expected_pid = compute_parent_state_id(
        ctx["area"],
        ctx["difficulty"],
        ctx["owned_unit_ids"],
        ctx["relic_ids"],
        ctx["alpha_rupee"],
        bool(ctx["revive_available"]),
    )
    expected_psk = compute_physical_state_key(
        ctx["owned_unit_ids"],
        ctx["relic_ids"],
        ctx["alpha_rupee"],
    )
    if str(ctx["parent_state_id"]) != expected_pid:
        raise ValueError(f"Context {ctx.get('context_id')} parent_state_id mismatch")
    if str(ctx["physical_state_key"]) != expected_psk:
        raise ValueError(f"Context {ctx.get('context_id')} physical_state_key mismatch")


def _build_eval_plan(
    catalog: FeatureCatalog,
    profile: Mapping[str, Any],
    *,
    profile_sha: str,
    difficulties: Sequence[int],
    seed: int,
    sealed_per_diff: int,
    sealed_teams: int,
    ab_per_diff: int,
) -> dict[str, Any]:
    quests_by_db = _index_quests_by_diff_bucket(catalog, difficulties)
    valid_units = catalog.sorted_unit_ids()
    all_relics = catalog.sorted_relic_ids()

    used_pids: set[str] = set()
    used_psks: set[str] = set()

    # 1. Freeze ab_bench (default 64/diff x 4 = 256, 50% normal / 50% tight, 6 buckets, 21 confirm seeds)
    ab_scenarios: list[dict[str, Any]] = []
    for diff in difficulties:
        rng = derived_rng(seed, "tw_ab_bench", f"d{diff}")
        active_buckets = [b for b in CANONICAL_BUCKETS if quests_by_db[diff][b]]
        bucket_counts = allocate_bucket_counts(ab_per_diff, active_buckets, AB_BUCKET_SHARES)
        odd_prefer_normal = True
        for bucket in active_buckets:
            qpool = quests_by_db[diff][bucket]
            n_bucket = bucket_counts[bucket]
            if n_bucket % 2 == 1:
                n_normal = (n_bucket // 2) + (1 if odd_prefer_normal else 0)
                odd_prefer_normal = not odd_prefer_normal
            else:
                n_normal = n_bucket // 2
            n_tight = n_bucket - n_normal
            regimes = ["normal"] * n_normal + ["tight"] * n_tight
            rng.shuffle(regimes)
            for idx_in_bucket, regime in enumerate(regimes):
                for _attempt in range(256):
                    q = qpool[rng.randrange(len(qpool))]
                    owned, relics, gold, revive, eff_regime = _sample_physical_state(
                        rng, q.area, bucket, valid_units, all_relics, pool_regime=regime
                    )
                    pid = compute_parent_state_id(q.area, diff, owned, relics, gold, revive)
                    psk = compute_physical_state_key(owned, relics, gold)
                    if pid in used_pids or psk in used_psks:
                        continue
                    used_pids.add(pid)
                    used_psks.add(psk)
                    cid = "twab_" + hashlib.sha256(
                        f"ab|d{diff}|{bucket}|{idx_in_bucket}|{q.quest_id}|{pid}".encode("utf-8")
                    ).hexdigest()[:20]
                    scenario = {
                        "scenario_index": len(ab_scenarios),
                        "context_id": cid,
                        "parent_state_id": pid,
                        "physical_state_key": psk,
                        "quest_id": int(q.quest_id),
                        "wave_group_id": int(q.wave_group_id),
                        "canonical_wave_sig": q.canonical_wave_sig,
                        "difficulty": int(diff),
                        "limit_time": int(q.limit_time),
                        "area": int(q.area),
                        "bucket": bucket,
                        "guild_id": 0,
                        "pool_regime": eff_regime,
                        "owned_unit_ids": owned,
                        "relic_ids": relics,
                        "alpha_rupee": gold,
                        "revive_available": revive,
                        "confirm_seeds": list(AB_CONFIRM_SEEDS),
                    }
                    validate_planned_context(scenario, catalog)
                    ab_scenarios.append(scenario)
                    break
                else:
                    raise RuntimeError(f"Failed to sample unique ab_bench scenario for D{diff}/{bucket}")

    # 2. Freeze sealed (tw_sealed: default 500/diff x 4 = 2,000 ctx x 8 teams x 3 seeds 55001..55003)
    sealed_contexts: list[dict[str, Any]] = []
    for diff in difficulties:
        rng = derived_rng(seed, "tw_sealed", f"d{diff}")
        active_buckets = [b for b in CANONICAL_BUCKETS if quests_by_db[diff][b]]
        bucket_counts = allocate_bucket_counts(sealed_per_diff, active_buckets, DEFAULT_BUCKET_WEIGHTS)
        for bucket in active_buckets:
            qpool = quests_by_db[diff][bucket]
            for idx_in_bucket in range(bucket_counts[bucket]):
                for _attempt in range(256):
                    q = qpool[rng.randrange(len(qpool))]
                    owned, relics, gold, revive, eff_regime = _sample_physical_state(
                        rng, q.area, bucket, valid_units, all_relics, pool_regime="auto"
                    )
                    pid = compute_parent_state_id(q.area, diff, owned, relics, gold, revive)
                    psk = compute_physical_state_key(owned, relics, gold)
                    if pid in used_pids or psk in used_psks:
                        continue
                    team_rng = derived_rng(seed, "tw_sealed_teams", f"d{diff}|{pid}|{q.quest_id}")
                    teams = generate_tw_diverse_teams(owned, catalog, team_rng, k=sealed_teams)
                    if len(teams) != sealed_teams:
                        continue
                    used_pids.add(pid)
                    used_psks.add(psk)
                    cid = "twse_" + hashlib.sha256(
                        f"sealed|d{diff}|{bucket}|{idx_in_bucket}|{q.quest_id}|{pid}".encode("utf-8")
                    ).hexdigest()[:20]
                    ctx = {
                        "plan_index": len(sealed_contexts),
                        "context_id": cid,
                        "parent_state_id": pid,
                        "physical_state_key": psk,
                        "quest_id": int(q.quest_id),
                        "wave_group_id": int(q.wave_group_id),
                        "canonical_wave_sig": q.canonical_wave_sig,
                        "difficulty": int(diff),
                        "limit_time": int(q.limit_time),
                        "area": int(q.area),
                        "bucket": bucket,
                        "guild_id": 0,
                        "pool_regime": eff_regime,
                        "owned_unit_ids": owned,
                        "relic_ids": relics,
                        "alpha_rupee": gold,
                        "revive_available": revive,
                        "teams": teams,
                    }
                    validate_planned_context(ctx, catalog)
                    sealed_contexts.append(ctx)
                    break
                else:
                    raise RuntimeError(f"Failed to sample unique sealed context for D{diff}/{bucket}")

    # Double-check disjointness between sealed and ab_bench
    ab_pids = {s["parent_state_id"] for s in ab_scenarios}
    ab_psks = {s["physical_state_key"] for s in ab_scenarios}
    se_pids = {c["parent_state_id"] for c in sealed_contexts}
    se_psks = {c["physical_state_key"] for c in sealed_contexts}
    assert ab_pids.isdisjoint(se_pids), "sealed and ab_bench overlap on parent_state_id"
    assert ab_psks.isdisjoint(se_psks), "sealed and ab_bench overlap on physical_state_key"

    return {
        "schema_version": 1,
        "plan_type": "tw_eval_plan",
        "seed": int(seed),
        "db_version": catalog.db_version,
        "sim_db_version": int(profile.get("sim_db_version", 620030)),
        "sim_mode": "set",
        "catalog_sha256": catalog.catalog_sha256,
        "profile_sha256": profile_sha,
        "difficulties": [int(d) for d in difficulties],
        "sealed_seeds": list(SEALED_SEEDS),
        "ab_confirm_seeds": list(AB_CONFIRM_SEEDS),
        "sealed": {
            "stage": "tw_sealed",
            "stage_kind": "fixed_seeds",
            "split": "sealed",
            "seeds": list(SEALED_SEEDS),
            "teams_per_ctx": int(sealed_teams),
            "total_contexts": len(sealed_contexts),
            "contexts": sealed_contexts,
        },
        "ab_bench": {
            "confirm_seeds": list(AB_CONFIRM_SEEDS),
            "total_scenarios": len(ab_scenarios),
            "scenarios": ab_scenarios,
        },
        "blocklist": {
            "parent_state_ids": sorted(used_pids),
            "physical_state_keys": sorted(used_psks),
        },
    }


def _plan_base_stage(
    catalog: FeatureCatalog,
    quests_by_db: Mapping[int, Mapping[str, list[QuestEntry]]],
    *,
    stage: str,
    seed: int,
    per_diff_counts: Mapping[int, int],
    teams_per_ctx: int,
    anchor_seeds: Sequence[int],
    confirm_seeds: Sequence[int],
    confirm_top_k: int,
    eval_blocked_pids: set[str],
    eval_blocked_psks: set[str],
    used_train_quest_pids: set[tuple[int, str]],
    used_train_cids: set[str],
) -> dict[str, Any]:
    valid_units = catalog.sorted_unit_ids()
    all_relics = catalog.sorted_relic_ids()
    contexts: list[dict[str, Any]] = []

    for diff, target_n in per_diff_counts.items():
        if target_n <= 0:
            continue
        rng = derived_rng(seed, stage, f"d{diff}")
        active_buckets = [b for b in CANONICAL_BUCKETS if quests_by_db[diff][b]]
        bucket_counts = allocate_bucket_counts(target_n, active_buckets, DEFAULT_BUCKET_WEIGHTS)
        for bucket in active_buckets:
            qpool = quests_by_db[diff][bucket]
            for idx_in_bucket in range(bucket_counts[bucket]):
                for _attempt in range(256):
                    q = qpool[rng.randrange(len(qpool))]
                    owned, relics, gold, revive, eff_regime = _sample_physical_state(
                        rng, q.area, bucket, valid_units, all_relics, pool_regime="auto"
                    )
                    pid = compute_parent_state_id(q.area, diff, owned, relics, gold, revive)
                    psk = compute_physical_state_key(owned, relics, gold)
                    if pid in eval_blocked_pids or psk in eval_blocked_psks:
                        continue
                    if (int(q.quest_id), pid) in used_train_quest_pids:
                        continue
                    team_rng = derived_rng(seed, f"{stage}_teams", f"d{diff}|{pid}|{q.quest_id}")
                    teams = generate_tw_diverse_teams(owned, catalog, team_rng, k=teams_per_ctx)
                    if len(teams) != teams_per_ctx:
                        continue
                    cid = f"{stage}_" + hashlib.sha256(
                        f"{stage}|d{diff}|{bucket}|{idx_in_bucket}|{q.quest_id}|{pid}".encode("utf-8")
                    ).hexdigest()[:20]
                    if cid in used_train_cids:
                        continue
                    ctx = {
                        "plan_index": len(contexts),
                        "context_id": cid,
                        "parent_state_id": pid,
                        "physical_state_key": psk,
                        "quest_id": int(q.quest_id),
                        "wave_group_id": int(q.wave_group_id),
                        "canonical_wave_sig": q.canonical_wave_sig,
                        "difficulty": int(diff),
                        "limit_time": int(q.limit_time),
                        "area": int(q.area),
                        "bucket": bucket,
                        "guild_id": 0,
                        "pool_regime": eff_regime,
                        "owned_unit_ids": owned,
                        "relic_ids": relics,
                        "alpha_rupee": gold,
                        "revive_available": revive,
                        "teams": teams,
                    }
                    validate_planned_context(ctx, catalog)
                    used_train_quest_pids.add((int(q.quest_id), pid))
                    used_train_cids.add(cid)
                    contexts.append(ctx)
                    break
                else:
                    raise RuntimeError(f"Failed to sample unique {stage} context for D{diff}/{bucket}")

    return {
        "stage": stage,
        "stage_kind": "anchor_confirm",
        "split": "",
        "anchor_seeds": [int(s) for s in anchor_seeds],
        "confirm_seeds": [int(s) for s in confirm_seeds],
        "confirm_top_k": int(confirm_top_k),
        "teams_per_ctx": int(teams_per_ctx),
        "total_contexts": len(contexts),
        "contexts": contexts,
    }


def _plan_new_units_stage(
    catalog: FeatureCatalog,
    quests_by_db: Mapping[int, Mapping[str, list[QuestEntry]]],
    *,
    stage: str,
    seed: int,
    difficulties: Sequence[int],
    focus_units: Sequence[int],
    per_unit_contexts: int,
    teams_per_ctx: int,
    with_focus_teams: int,
    seeds: Sequence[int],
    eval_blocked_pids: set[str],
    eval_blocked_psks: set[str],
    used_train_quest_pids: set[tuple[int, str]],
    used_train_cids: set[str],
) -> dict[str, Any]:
    missing = [u for u in focus_units if u not in catalog.units]
    if missing:
        raise ValueError(f"Focus units absent from catalog {catalog.db_version!r}: {missing}")
    valid_units = catalog.sorted_unit_ids()
    all_relics = catalog.sorted_relic_ids()
    n_diffs = len(difficulties)
    contexts: list[dict[str, Any]] = []

    for u_idx, focus_uid in enumerate(focus_units):
        # Balanced per-unit allocation across difficulties (rotated by u_idx so overall diff counts stay even)
        base_q, rem_q = divmod(per_unit_contexts, n_diffs)
        per_diff_for_unit: dict[int, int] = {}
        for pos, diff in enumerate(difficulties):
            extra = 1 if ((pos - u_idx) % n_diffs) < rem_q else 0
            per_diff_for_unit[diff] = base_q + extra

        for diff in difficulties:
            n_target = per_diff_for_unit[diff]
            if n_target <= 0:
                continue
            rng = derived_rng(seed, stage, f"u{focus_uid}|d{diff}")
            active_buckets = [b for b in CANONICAL_BUCKETS if quests_by_db[diff][b]]
            bucket_counts = allocate_bucket_counts(n_target, active_buckets, DEFAULT_BUCKET_WEIGHTS)
            for bucket in active_buckets:
                qpool = quests_by_db[diff][bucket]
                for idx_in_bucket in range(bucket_counts[bucket]):
                    for _attempt in range(256):
                        q = qpool[rng.randrange(len(qpool))]
                        owned, relics, gold, revive, eff_regime = _sample_physical_state(
                            rng,
                            q.area,
                            bucket,
                            valid_units,
                            all_relics,
                            pool_regime="auto",
                            focus_uid=focus_uid,
                            catalog=catalog,
                        )
                        pid = compute_parent_state_id(q.area, diff, owned, relics, gold, revive)
                        psk = compute_physical_state_key(owned, relics, gold)
                        if pid in eval_blocked_pids or psk in eval_blocked_psks:
                            continue
                        if (int(q.quest_id), pid) in used_train_quest_pids:
                            continue
                        team_rng = derived_rng(seed, f"{stage}_teams", f"u{focus_uid}|d{diff}|{pid}|{q.quest_id}")
                        teams = generate_tw_new_unit_teams(
                            focus_uid,
                            owned,
                            catalog,
                            team_rng,
                            k=teams_per_ctx,
                            with_focus=with_focus_teams,
                        )
                        cid = f"{stage}_" + hashlib.sha256(
                            f"{stage}|u{focus_uid}|d{diff}|{bucket}|{idx_in_bucket}|{q.quest_id}|{pid}".encode("utf-8")
                        ).hexdigest()[:20]
                        if cid in used_train_cids:
                            continue
                        ctx = {
                            "plan_index": len(contexts),
                            "context_id": cid,
                            "parent_state_id": pid,
                            "physical_state_key": psk,
                            "focus_unit_id": int(focus_uid),
                            "quest_id": int(q.quest_id),
                            "wave_group_id": int(q.wave_group_id),
                            "canonical_wave_sig": q.canonical_wave_sig,
                            "difficulty": int(diff),
                            "limit_time": int(q.limit_time),
                            "area": int(q.area),
                            "bucket": bucket,
                            "guild_id": 0,
                            "pool_regime": eff_regime,
                            "owned_unit_ids": owned,
                            "relic_ids": relics,
                            "alpha_rupee": gold,
                            "revive_available": revive,
                            "teams": teams,
                        }
                        validate_planned_context(ctx, catalog)
                        used_train_quest_pids.add((int(q.quest_id), pid))
                        used_train_cids.add(cid)
                        contexts.append(ctx)
                        break
                    else:
                        raise RuntimeError(
                            f"Failed to sample unique {stage} context for focus unit {focus_uid} D{diff}/{bucket}"
                        )

    return {
        "stage": stage,
        "stage_kind": "fixed_seeds",
        "split": "",
        "focus_units": [int(u) for u in focus_units],
        "seeds": [int(s) for s in seeds],
        "teams_per_ctx": int(teams_per_ctx),
        "with_focus_teams": int(with_focus_teams),
        "total_contexts": len(contexts),
        "contexts": contexts,
    }


def build_plans(
    catalog: FeatureCatalog,
    profile: Mapping[str, Any],
    *,
    profile_sha: str,
    out_dir: Path,
    tier: int = 1,
    seed: int = 20270102,
    difficulties: Sequence[int] = TW_DIFFICULTIES,
    sealed_per_diff: int = 500,
    sealed_teams: int = 8,
    ab_per_diff: int = 64,
    base_t1_per_diff: int = 3000,
    base_t1_teams: int = 12,
    base_t2_extra_by_diff: Mapping[int, int] | None = None,
    base_t2_teams: int = 16,
    new_units_per_unit: int = 50,
    new_units_teams: int = 8,
    new_units_with_focus: int = 5,
    focus_units: Sequence[int] | None = None,
    existing_eval_plan_path: Path | None = None,
) -> dict[str, Any]:
    """Generate and atomically freeze tw_eval_plan.json and tw_train_plan.json with double-key isolation."""
    if tier not in (1, 2):
        raise ValueError(f"--tier must be 1 or 2, got {tier}")
    validate_pure_set_profile(profile)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_path = out_dir / "tw_eval_plan.json"
    train_path = out_dir / "tw_train_plan.json"

    if existing_eval_plan_path is not None:
        eval_plan = json.loads(existing_eval_plan_path.read_text(encoding="utf-8"))
        if eval_plan.get("catalog_sha256") != catalog.catalog_sha256:
            raise ValueError("Existing --eval-plan catalog_sha256 does not match --catalog")
        if eval_plan.get("profile_sha256") != profile_sha:
            raise ValueError("Existing --eval-plan profile_sha256 does not match --profile")
        if existing_eval_plan_path.resolve() != eval_path.resolve():
            write_json_atomic(eval_path, eval_plan)
    else:
        eval_plan = _build_eval_plan(
            catalog,
            profile,
            profile_sha=profile_sha,
            difficulties=difficulties,
            seed=seed,
            sealed_per_diff=sealed_per_diff,
            sealed_teams=sealed_teams,
            ab_per_diff=ab_per_diff,
        )
        write_json_atomic(eval_path, eval_plan)

    eval_plan_sha = sha256_file(eval_path)
    eval_blocked_pids = set(eval_plan["blocklist"]["parent_state_ids"])
    eval_blocked_psks = set(eval_plan["blocklist"]["physical_state_keys"])

    resolved_focus = (
        [int(u) for u in focus_units]
        if focus_units is not None
        else [int(u) for u in profile.get("offline_cache", {}).get("new_tw_unit_ids", TW_NEW_UNIT_IDS)]
    )
    quests_by_db = _index_quests_by_diff_bucket(catalog, difficulties)
    used_train_quest_pids: set[tuple[int, str]] = set()
    used_train_cids: set[str] = set()

    stages: dict[str, dict[str, Any]] = {}
    stages["tw_base_t1"] = _plan_base_stage(
        catalog,
        quests_by_db,
        stage="tw_base_t1",
        seed=seed,
        per_diff_counts={int(d): int(base_t1_per_diff) for d in difficulties},
        teams_per_ctx=base_t1_teams,
        anchor_seeds=BASE_T1_ANCHOR_SEEDS,
        confirm_seeds=BASE_T1_CONFIRM_SEEDS,
        confirm_top_k=3,
        eval_blocked_pids=eval_blocked_pids,
        eval_blocked_psks=eval_blocked_psks,
        used_train_quest_pids=used_train_quest_pids,
        used_train_cids=used_train_cids,
    )
    stages["tw_new_units_t1"] = _plan_new_units_stage(
        catalog,
        quests_by_db,
        stage="tw_new_units_t1",
        seed=seed,
        difficulties=difficulties,
        focus_units=resolved_focus,
        per_unit_contexts=new_units_per_unit,
        teams_per_ctx=new_units_teams,
        with_focus_teams=new_units_with_focus,
        seeds=NEW_UNITS_T1_SEEDS,
        eval_blocked_pids=eval_blocked_pids,
        eval_blocked_psks=eval_blocked_psks,
        used_train_quest_pids=used_train_quest_pids,
        used_train_cids=used_train_cids,
    )

    if tier == 2:
        t2_map = (
            {int(d): int(base_t2_extra_by_diff[d]) for d in difficulties}
            if base_t2_extra_by_diff is not None
            else {int(d): int(BASE_T2_DEFAULT_EXTRA_BY_DIFF.get(int(d), base_t1_per_diff)) for d in difficulties}
        )
        stages["tw_base_t2"] = _plan_base_stage(
            catalog,
            quests_by_db,
            stage="tw_base_t2",
            seed=seed,
            per_diff_counts=t2_map,
            teams_per_ctx=base_t2_teams,
            anchor_seeds=BASE_T2_ANCHOR_SEEDS,
            confirm_seeds=BASE_T2_CONFIRM_SEEDS,
            confirm_top_k=3,
            eval_blocked_pids=eval_blocked_pids,
            eval_blocked_psks=eval_blocked_psks,
            used_train_quest_pids=used_train_quest_pids,
            used_train_cids=used_train_cids,
        )
        stages["tw_new_units_t2"] = _plan_new_units_stage(
            catalog,
            quests_by_db,
            stage="tw_new_units_t2",
            seed=seed,
            difficulties=difficulties,
            focus_units=resolved_focus,
            per_unit_contexts=new_units_per_unit,
            teams_per_ctx=new_units_teams,
            with_focus_teams=new_units_with_focus,
            seeds=NEW_UNITS_T2_SEEDS,
            eval_blocked_pids=eval_blocked_pids,
            eval_blocked_psks=eval_blocked_psks,
            used_train_quest_pids=used_train_quest_pids,
            used_train_cids=used_train_cids,
        )

    # Final hard double-key zero-leakage and contiguous plan_index audit before freezing
    train_pids: set[str] = set()
    train_psks: set[str] = set()
    for st_name, st_obj in stages.items():
        ctxs = st_obj["contexts"]
        for expected_idx, c in enumerate(ctxs):
            if int(c["plan_index"]) != expected_idx:
                raise AssertionError(f"Non-contiguous plan_index in {st_name}: {c['plan_index']} != {expected_idx}")
            train_pids.add(c["parent_state_id"])
            train_psks.add(c["physical_state_key"])
    pid_overlap = train_pids & eval_blocked_pids
    psk_overlap = train_psks & eval_blocked_psks
    if pid_overlap or psk_overlap:
        raise RuntimeError(
            f"Double-key isolation violated! pid_overlap={len(pid_overlap)}, psk_overlap={len(psk_overlap)}"
        )

    train_plan = {
        "schema_version": 1,
        "plan_type": "tw_train_plan",
        "tier": int(tier),
        "seed": int(seed),
        "db_version": catalog.db_version,
        "sim_db_version": int(profile.get("sim_db_version", 620030)),
        "sim_mode": "set",
        "catalog_sha256": catalog.catalog_sha256,
        "profile_sha256": profile_sha,
        "eval_plan_sha256": eval_plan_sha,
        "difficulties": [int(d) for d in difficulties],
        "focus_units": resolved_focus,
        "eval_blocklist_counts": {
            "parent_state_ids": len(eval_blocked_pids),
            "physical_state_keys": len(eval_blocked_psks),
        },
        "stages": stages,
    }
    write_json_atomic(train_path, train_plan)
    train_plan_sha = sha256_file(train_path)

    return {
        "eval_plan_path": str(eval_path),
        "eval_plan_sha256": eval_plan_sha,
        "train_plan_path": str(train_path),
        "train_plan_sha256": train_plan_sha,
        "tier": int(tier),
        "sealed_contexts": eval_plan["sealed"]["total_contexts"],
        "ab_bench_scenarios": eval_plan["ab_bench"]["total_scenarios"],
        "blocklist_parent_state_ids": len(eval_blocked_pids),
        "blocklist_physical_state_keys": len(eval_blocked_psks),
        "train_stages": {k: v["total_contexts"] for k, v in stages.items()},
    }


class DirLock:
    """Exclusive single-writer lockfile for a worker stage directory."""

    def __init__(self, directory: Path):
        self.path = directory / ".collect.lock"
        self.fd: int | None = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(self.fd, f"pid={os.getpid()} time={time.time():.0f}\n".encode("utf-8"))
        except FileExistsError as exc:
            raise RuntimeError(f"Worker directory is locked by another writer (or stale lock): {self.path}") from exc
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


def extract_stage_from_plan(plan: Mapping[str, Any], stage: str) -> dict[str, Any]:
    if stage == "tw_sealed":
        if isinstance(plan.get("sealed"), Mapping):
            return dict(plan["sealed"])
        if isinstance(plan.get("stages"), Mapping) and stage in plan["stages"]:
            return dict(plan["stages"][stage])
        raise ValueError(f"Stage {stage!r} not found in plan (pass tw_eval_plan.json for tw_sealed)")
    stages = plan.get("stages")
    if isinstance(stages, Mapping) and stage in stages:
        return dict(stages[stage])
    raise ValueError(f"Stage {stage!r} not found in plan; available: {sorted(stages.keys()) if isinstance(stages, Mapping) else []}")


def verify_worker_manifest(
    worker_dir: Path,
    manifest_path: Path,
    *,
    stage: str,
    worker_id: int,
    num_workers: int,
    plan_sha: str,
    catalog_sha: str,
    profile_sha: str,
    db_version: str,
    resume: bool,
) -> tuple[dict[str, dict[str, Any]], set[int], set[int], int]:
    """Verify existing worker manifest + shards on --resume; reject unresumed non-empty dirs or orphan shards."""
    existing_shards = list(worker_dir.glob("*.jsonl.gz"))
    if not manifest_path.is_file():
        if existing_shards:
            raise RuntimeError(
                f"Found {len(existing_shards)} orphan shards without manifest in {worker_dir}; clean or inspect first."
            )
        return {}, set(), set(), 0
    if not resume:
        raise RuntimeError(
            f"Worker manifest already exists at {manifest_path}. Pass --resume to continue or use a clean --out-dir."
        )
    prev = json.loads(manifest_path.read_text(encoding="utf-8"))
    checks = {
        "stage": stage,
        "worker_id": int(worker_id),
        "num_workers": int(num_workers),
        "plan_sha256": plan_sha,
        "catalog_sha256": catalog_sha,
        "profile_sha256": profile_sha,
        "db_version": db_version,
        "sim_mode": "set",
    }
    for key, expected in checks.items():
        if prev.get(key) != expected:
            raise ValueError(
                f"Resume mismatch on {key} in {manifest_path}: existing={prev.get(key)!r} expected={expected!r}"
            )
    shards_meta = dict(prev.get("shards", {}))
    done_indices: set[int] = set()
    max_idx = -1
    for name, meta in sorted(shards_meta.items()):
        fp = worker_dir / name
        if not fp.is_file():
            raise FileNotFoundError(f"Manifest-listed worker shard missing on disk: {fp}")
        actual_sha = sha256_file(fp)
        if actual_sha != meta["sha256"]:
            raise ValueError(f"Worker shard SHA-256 mismatch for {fp}: expected {meta['sha256']} got {actual_sha}")
        row_cnt = 0
        with gzip.open(fp, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row_cnt += 1
                    obj = json.loads(line)
                    done_indices.add(int(obj["plan_index"]))
        if row_cnt != int(meta["rows"]):
            raise ValueError(f"Worker shard row count mismatch for {fp}: expected {meta['rows']} got {row_cnt}")
        stem = name.replace(".jsonl.gz", "")
        num = stem.rsplit("_", 1)[-1]
        if num.isdigit():
            max_idx = max(max_idx, int(num))
    extra = {p.name for p in existing_shards} - set(shards_meta)
    if extra:
        raise RuntimeError(f"Found uncommitted orphan shards in {worker_dir}: {sorted(extra)}")
    failed_indices = {int(x) for x in prev.get("failed_plan_indices", ())}
    return shards_meta, done_indices, failed_indices, max_idx + 1


class TwFastSimPool:
    """Pipelined concurrent simulator pool with strict seed-echo verification and per-team isolation."""

    def __init__(
        self,
        base_url: str,
        catalog: FeatureCatalog,
        profile: Mapping[str, Any],
        *,
        batch_size: int = 32,
        workers: int = 12,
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
            url,
            method="POST",
            data=b"[]",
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
        q_norm = next(
            (q for q in sorted(self.catalog.quests.values(), key=lambda x: x.quest_id) if q.bucket == "normal"),
            next(iter(self.catalog.quests.values())),
        )
        q_norm_diff = infer_quest_difficulty(q_norm)
        teams = [valid[i : i + 5] for i in range(0, max(0, len(valid) - 4), 5)]
        if len(valid) >= 5 and len(valid) % 5:
            teams.append(valid[-5:])
        cfgs: list[SimulationConfig] = [
            SimulationConfig(
                quest=q_norm,
                team_unit_ids=t,
                owned_unit_ids=t,
                relic_ids=[],
                alpha_rupee=0,
                difficulty=q_norm_diff,
                runs=1,
                calc_stats=self.calc_stats,
                need_once_result=self.need_once,
                use_fixed_random_seed=True,
                run_seeds=[30001],
            )
            for t in teams
        ]
        seen_sig: set[tuple[int, str]] = set()
        t0_team = valid[: min(5, len(valid))]
        for q in sorted(self.catalog.quests.values(), key=lambda x: x.quest_id):
            diff = infer_quest_difficulty(q)
            key = (diff, q.canonical_wave_sig)
            if key not in seen_sig:
                seen_sig.add(key)
                cfgs.append(
                    SimulationConfig(
                        quest=q,
                        team_unit_ids=t0_team,
                        owned_unit_ids=t0_team,
                        relic_ids=[],
                        alpha_rupee=0,
                        difficulty=diff,
                        runs=1,
                        calc_stats=self.calc_stats,
                        need_once_result=self.need_once,
                        use_fixed_random_seed=True,
                        run_seeds=[30001],
                    )
                )
        failed = 0
        for i in range(0, len(cfgs), 16):
            chunk = cfgs[i : i + 16]
            try:
                self.client.simulate_batch_single_runs(chunk)
            except SimulationTimeoutError:
                raise
            except Exception:
                for single in chunk:
                    try:
                        self.client.simulate_batch_single_runs([single])
                    except SimulationTimeoutError:
                        raise
                    except Exception:
                        failed += 1
        print(f"[warmup] Warmed {len(valid)} units + {len(seen_sig)} unique (diff,wave) pairs (failed={failed}).")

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
        if not cfgs:
            return []
        flagged = [
            SimulationConfig(
                quest=c.quest,
                team_unit_ids=list(c.team_unit_ids),
                owned_unit_ids=c.owned_unit_ids,
                relic_ids=c.relic_ids,
                alpha_rupee=c.alpha_rupee,
                difficulty=c.difficulty,
                runs=c.runs,
                calc_stats=self.calc_stats,
                need_once_result=self.need_once,
                use_fixed_random_seed=c.use_fixed_random_seed,
                run_seeds=c.run_seeds,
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
                    time.sleep(0.15 * (attempt + 1))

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
                        time.sleep(0.2)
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


def select_tw_confirm_indices(
    anchor_runs: Sequence[Sequence[SingleRunResult]],
    tie_rng: random.Random,
    *,
    top_k: int = 3,
) -> list[int]:
    """Select ordered top-K team indices strictly from anchor runs (index 0 is anchor best)."""
    metrics: list[tuple[int, float, float, float, float]] = []
    for j, grp in enumerate(anchor_runs):
        wins = [r for r in grp if r.outcome_class == 0]
        wr = len(wins) / len(grp)
        rem = sum(r.rem_time_ratio for r in wins) / len(wins) if wins else 0.0
        dmg = sum(r.damage_ratio for r in grp) / len(grp)
        metrics.append((j, wr, rem, dmg, tie_rng.random()))
    ranked = sorted(metrics, key=lambda x: (x[1], x[2], x[3], x[4]), reverse=True)
    return [m[0] for m in ranked[: max(1, min(top_k, len(ranked)))]]


def build_tw_context_rows(
    catalog: FeatureCatalog,
    *,
    stage: str,
    split: str,
    ctx: Mapping[str, Any],
    anchor_runs_by_team: Sequence[Sequence[SingleRunResult]],
    confirm_runs_by_team: Sequence[Sequence[SingleRunResult]] | None = None,
    policy_pick_idx: int | None = None,
) -> list[dict[str, Any]]:
    """Build R4-compatible raw JSONL dicts for one planned TW context preserving all TW Plan-First fields."""
    qid = int(ctx["quest_id"])
    q = catalog.quests[qid]
    owned = sorted(int(u) for u in ctx["owned_unit_ids"])
    relics = sorted(int(r) for r in ctx["relic_ids"])
    roles, talents = _unit_counts(catalog, owned)
    marks = catalog.mark_stacks_for_relics(relics)
    pid = str(ctx["parent_state_id"])
    psk = str(ctx["physical_state_key"])
    plan_index = int(ctx["plan_index"])
    diff = int(ctx["difficulty"])
    limit_time = int(ctx["limit_time"])
    teams: Sequence[Sequence[int]] = ctx["teams"]

    pol_wr: float | None = None
    pol_rem: float | None = None
    if policy_pick_idx is not None and confirm_runs_by_team is not None:
        # Strictly unbiased independent confirm seeds of anchor-selected best team (zero winner's curse).
        conf_only = list(confirm_runs_by_team[policy_pick_idx])
        eval_runs = conf_only if conf_only else list(anchor_runs_by_team[policy_pick_idx])
        c_o, _, t_o = aggregate_runs(eval_runs)
        pol_wr = c_o[0] / sum(c_o)
        pol_rem = t_o if c_o[0] > 0 else None

    focus_uid = ctx.get("focus_unit_id")
    rows: list[dict[str, Any]] = []
    for team_idx, team in enumerate(teams):
        a_runs = list(anchor_runs_by_team[team_idx])
        e_runs = list(confirm_runs_by_team[team_idx]) if confirm_runs_by_team is not None else []
        a_counts, a_dmg, a_time = aggregate_runs(a_runs)
        all_runs = a_runs + e_runs
        c_counts, c_dmg, c_time = aggregate_runs(all_runs)
        win_times = [r.rem_time_ratio for r in all_runs if r.outcome_class == 0]
        time_std = float(np.std(win_times)) if len(win_times) >= 2 else None
        sorted_team = _sort_team(catalog, team)
        sample = BattleSample(
            sample_id=sample_id_tw(stage, catalog.db_version, qid, pid, sorted_team, plan_index=plan_index),
            round_id=stage,
            source="sim",
            db_version=catalog.db_version,
            quest_id=qid,
            canonical_wave_sig=q.canonical_wave_sig,
            bucket=str(ctx["bucket"]),
            area=int(ctx["area"]),
            difficulty=diff,
            guild_id=int(ctx.get("guild_id", 0)),
            team_unit_ids=sorted_team,
            owned_unit_ids=owned,
            owned_unit_count=len(owned),
            owned_role_counts=roles,
            owned_talent_counts=talents,
            relic_ids=relics,
            mark_stacks=marks,
            alpha_rupee=None if ctx.get("alpha_rupee") is None else int(ctx["alpha_rupee"]),
            revive_available=bool(ctx.get("revive_available", False)),
            runs=all_runs,
            outcome_counts=a_counts,
            mean_damage_ratio=a_dmg,
            mean_win_rem_time=a_time,
            context_id=str(ctx["context_id"]),
        )
        row = sample.to_dict()
        row["stage"] = stage
        row["split"] = split
        row["sim_mode"] = "set"
        row["limit_time"] = limit_time
        row["parent_state_id"] = pid
        row["physical_state_key"] = psk
        row["plan_index"] = plan_index
        row["team_index"] = team_idx
        row["n_runs"] = len(a_runs)
        row["win_rem_time_std"] = time_std
        if confirm_runs_by_team is not None:
            row["anchor_n_runs"] = len(a_runs)
            row["confirmed_n_runs"] = len(all_runs)
            row["confirmed_outcome_counts"] = c_counts
            row["confirmed_mean_damage_ratio"] = c_dmg
            row["confirmed_mean_win_rem_time"] = c_time
            row["is_policy_pick"] = bool(policy_pick_idx is not None and team_idx == policy_pick_idx)
            row["policy_state_value_win"] = pol_wr
            row["policy_state_value_rem_time"] = pol_rem
        if focus_uid is not None:
            row["focus_unit_id"] = int(focus_uid)
            row["includes_focus_unit"] = int(focus_uid) in sorted_team
        rows.append(row)
    return rows


def run_stage(
    *,
    plan_path: Path,
    stage: str,
    catalog: FeatureCatalog,
    profile: Mapping[str, Any],
    profile_sha: str,
    sim_url: str,
    out_dir: Path,
    workers: int = 12,
    batch_size: int = 32,
    worker_id: int = 0,
    num_workers: int = 1,
    shard_contexts: int = 500,
    chunk_contexts: int = 32,
    max_seconds: int = 0,
    max_contexts: int = 0,
    resume: bool = False,
    retry_failed: bool = False,
    skip_warmup: bool = False,
    strict_fail: bool = False,
    calc_stats: int = 1,
) -> dict[str, Any]:
    """Execute one planned TW pure-SET stage for a single worker shard with resumable atomic manifests & receipts."""
    if stage not in VALID_STAGES:
        raise ValueError(f"Unsupported TW stage {stage!r}; expected one of {VALID_STAGES}")
    if num_workers < 1 or not (0 <= worker_id < num_workers):
        raise ValueError(f"Invalid worker_id={worker_id} for num_workers={num_workers}")

    validate_pure_set_profile(profile)
    plan_sha = sha256_file(plan_path)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("catalog_sha256") != catalog.catalog_sha256:
        raise ValueError(f"Plan catalog_sha256 {plan.get('catalog_sha256')} != catalog {catalog.catalog_sha256}")
    if plan.get("profile_sha256") != profile_sha:
        raise ValueError(f"Plan profile_sha256 {plan.get('profile_sha256')} != profile {profile_sha}")
    if plan.get("db_version") != catalog.db_version:
        raise ValueError(f"Plan db_version {plan.get('db_version')!r} != catalog {catalog.db_version!r}")
    if plan.get("sim_mode") != "set":
        raise ValueError(f"Plan sim_mode must be 'set', got {plan.get('sim_mode')!r}")

    stage_spec = extract_stage_from_plan(plan, stage)
    stage_kind = str(stage_spec["stage_kind"])
    split = "sealed" if stage == "tw_sealed" else ""
    all_contexts: list[dict[str, Any]] = list(stage_spec["contexts"])
    assigned = [c for c in all_contexts if int(c["plan_index"]) % num_workers == worker_id]
    for ctx in assigned:
        validate_planned_context(ctx, catalog)

    worker_dir = out_dir / f"worker_{worker_id}"
    manifest_path = worker_dir / f"worker_{worker_id}.manifest.json"
    receipt_path = worker_dir / "receipt.json"
    failure_log = worker_dir / f"{stage}_w{worker_id}.failed.jsonl"

    pool = TwFastSimPool(
        sim_url,
        catalog,
        profile,
        batch_size=batch_size,
        workers=workers,
        calc_stats=calc_stats,
    )

    with DirLock(worker_dir):
        shards_meta, done_indices, failed_indices, shard_idx = verify_worker_manifest(
            worker_dir,
            manifest_path,
            stage=stage,
            worker_id=worker_id,
            num_workers=num_workers,
            plan_sha=plan_sha,
            catalog_sha=catalog.catalog_sha256,
            profile_sha=profile_sha,
            db_version=catalog.db_version,
            resume=resume,
        )
        if retry_failed and failed_indices:
            print(
                f"[{stage}:w{worker_id}/{num_workers}] --retry-failed enabled: "
                f"re-queueing {len(failed_indices)} previously failed plan_indices"
            )
            failed_indices.clear()
        pending = [
            c for c in assigned
            if int(c["plan_index"]) not in done_indices and int(c["plan_index"]) not in failed_indices
        ]
        truncated_by_max_ctx = False
        if max_contexts > 0 and len(pending) > max_contexts:
            pending = pending[:max_contexts]
            truncated_by_max_ctx = True

        t0 = time.perf_counter()
        deadline = (t0 + float(max_seconds)) if max_seconds > 0 else None
        stopped_by_time = False

        def flush_manifest_and_receipt(status: str) -> dict[str, Any]:
            elapsed = max(1e-6, time.perf_counter() - t0)
            total_rows = sum(int(m["rows"]) for m in shards_meta.values())
            remaining = len(assigned) - len(done_indices) - len(failed_indices)
            # Never mark complete=True when any failed context exists (merge_tw_shards requires 100% coverage).
            complete = (remaining == 0 and len(failed_indices) == 0)
            manifest_obj = {
                "schema_version": 1,
                "stage": stage,
                "stage_kind": stage_kind,
                "split": split,
                "worker_id": int(worker_id),
                "num_workers": int(num_workers),
                "plan_sha256": plan_sha,
                "catalog_sha256": catalog.catalog_sha256,
                "profile_sha256": profile_sha,
                "db_version": catalog.db_version,
                "sim_mode": "set",
                "assigned_contexts": len(assigned),
                "completed_contexts": len(done_indices),
                "failed_contexts": len(failed_indices),
                "failed_plan_indices": sorted(failed_indices),
                "total_rows": total_rows,
                "complete": complete,
                "shards": shards_meta,
            }
            write_json_atomic(manifest_path, manifest_obj)
            receipt_obj = {
                "schema_version": 1,
                "stage": stage,
                "worker_id": int(worker_id),
                "num_workers": int(num_workers),
                "status": status,
                "complete": complete,
                "db_version": catalog.db_version,
                "sim_mode": "set",
                "plan_sha256": plan_sha,
                "catalog_sha256": catalog.catalog_sha256,
                "profile_sha256": profile_sha,
                "assigned_contexts": len(assigned),
                "completed_contexts": len(done_indices),
                "failed_contexts": len(failed_indices),
                "remaining_contexts": remaining,
                "total_rows": total_rows,
                "total_sims_this_run": pool.total_sims,
                "sims_per_sec": round(pool.total_sims / elapsed, 2),
                "elapsed_sec": round(elapsed, 2),
                "shards_count": len(shards_meta),
                "manifest_path": str(manifest_path),
                "updated_at": round(time.time(), 3),
            }
            write_json_atomic(receipt_path, receipt_obj)
            return receipt_obj

        print(
            f"[{stage}:w{worker_id}/{num_workers}] assigned={len(assigned)}, "
            f"done={len(done_indices)}, failed={len(failed_indices)}, pending={len(pending)}"
        )
        if not pending:
            status = "completed" if not failed_indices else "failed_contexts_remaining"
            return flush_manifest_and_receipt(status)

        pool.check_ready()
        if not skip_warmup:
            pool.warmup_all()

        plan_seed = int(plan.get("seed", 20270102))
        buffer_rows: list[dict[str, Any]] = []
        buffer_plan_indices: list[int] = []
        effective_chunk = max(1, int(chunk_contexts))

        for start in range(0, len(pending), effective_chunk):
            if deadline is not None and start > 0 and time.perf_counter() >= deadline:
                stopped_by_time = True
                break
            chunk = pending[start : start + effective_chunk]

            if stage_kind == "anchor_confirm":
                anchor_seeds = [int(s) for s in stage_spec["anchor_seeds"]]
                confirm_seeds = [int(s) for s in stage_spec["confirm_seeds"]]
                confirm_top_k = int(stage_spec.get("confirm_top_k", 3))
                anchor_cfgs: list[SimulationConfig] = []
                for ctx in chunk:
                    q = catalog.quests[int(ctx["quest_id"])]
                    for t in ctx["teams"]:
                        anchor_cfgs.append(
                            SimulationConfig(
                                quest=q,
                                team_unit_ids=list(t),
                                owned_unit_ids=ctx["owned_unit_ids"],
                                relic_ids=ctx["relic_ids"],
                                alpha_rupee=ctx["alpha_rupee"],
                                difficulty=int(ctx["difficulty"]),
                                runs=len(anchor_seeds),
                                use_fixed_random_seed=True,
                                run_seeds=anchor_seeds,
                            )
                        )
                anchor_res = pool.run_all_isolated(anchor_cfgs, strict_fail=strict_fail, failure_log=failure_log)
                pos = 0
                valid_items: list[
                    tuple[dict[str, Any], list[list[SingleRunResult]], list[list[SingleRunResult]], int]
                ] = []
                confirm_cfgs: list[SimulationConfig] = []
                confirm_targets: list[tuple[int, int]] = []

                for ctx in chunk:
                    n_t = len(ctx["teams"])
                    grp_res = anchor_res[pos : pos + n_t]
                    pos += n_t
                    if any(r is None for r in grp_res):
                        failed_indices.add(int(ctx["plan_index"]))
                        continue
                    a_runs = [r for r in grp_res if r is not None]
                    tie_rng = derived_rng(plan_seed, f"{stage}_confirm", str(ctx["context_id"]))
                    top_ordered = select_tw_confirm_indices(a_runs, tie_rng, top_k=confirm_top_k)
                    best_j = top_ordered[0]
                    ii = len(valid_items)
                    valid_items.append((ctx, a_runs, [[] for _ in range(n_t)], best_j))
                    q = catalog.quests[int(ctx["quest_id"])]
                    for j in top_ordered:
                        confirm_targets.append((ii, j))
                        confirm_cfgs.append(
                            SimulationConfig(
                                quest=q,
                                team_unit_ids=list(ctx["teams"][j]),
                                owned_unit_ids=ctx["owned_unit_ids"],
                                relic_ids=ctx["relic_ids"],
                                alpha_rupee=ctx["alpha_rupee"],
                                difficulty=int(ctx["difficulty"]),
                                runs=len(confirm_seeds),
                                use_fixed_random_seed=True,
                                run_seeds=confirm_seeds,
                            )
                        )

                broken_items: set[int] = set()
                if confirm_cfgs:
                    confirm_res = pool.run_all_isolated(confirm_cfgs, strict_fail=strict_fail, failure_log=failure_log)
                    for (ii, j), res in zip(confirm_targets, confirm_res, strict=True):
                        if res is None:
                            broken_items.add(ii)
                        else:
                            valid_items[ii][2][j] = res

                for ii, (ctx, a_runs, e_runs, best_j) in enumerate(valid_items):
                    if ii in broken_items:
                        failed_indices.add(int(ctx["plan_index"]))
                        continue
                    rows = build_tw_context_rows(
                        catalog,
                        stage=stage,
                        split=split,
                        ctx=ctx,
                        anchor_runs_by_team=a_runs,
                        confirm_runs_by_team=e_runs,
                        policy_pick_idx=best_j,
                    )
                    buffer_rows.extend(rows)
                    buffer_plan_indices.append(int(ctx["plan_index"]))
            else:
                seeds = [int(s) for s in stage_spec["seeds"]]
                cfgs: list[SimulationConfig] = []
                for ctx in chunk:
                    q = catalog.quests[int(ctx["quest_id"])]
                    for t in ctx["teams"]:
                        cfgs.append(
                            SimulationConfig(
                                quest=q,
                                team_unit_ids=list(t),
                                owned_unit_ids=ctx["owned_unit_ids"],
                                relic_ids=ctx["relic_ids"],
                                alpha_rupee=ctx["alpha_rupee"],
                                difficulty=int(ctx["difficulty"]),
                                runs=len(seeds),
                                use_fixed_random_seed=True,
                                run_seeds=seeds,
                            )
                        )
                sim_res = pool.run_all_isolated(cfgs, strict_fail=strict_fail, failure_log=failure_log)
                pos = 0
                for ctx in chunk:
                    n_t = len(ctx["teams"])
                    grp = sim_res[pos : pos + n_t]
                    pos += n_t
                    if any(r is None for r in grp):
                        failed_indices.add(int(ctx["plan_index"]))
                        continue
                    runs_list = [r for r in grp if r is not None]
                    rows = build_tw_context_rows(
                        catalog,
                        stage=stage,
                        split=split,
                        ctx=ctx,
                        anchor_runs_by_team=runs_list,
                    )
                    buffer_rows.extend(rows)
                    buffer_plan_indices.append(int(ctx["plan_index"]))

            next_over_budget = deadline is not None and time.perf_counter() >= deadline and (start + len(chunk) < len(pending))
            is_last = (start + len(chunk) >= len(pending)) or next_over_budget
            if buffer_plan_indices and (len(buffer_plan_indices) >= shard_contexts or is_last):
                shard_name = f"{stage}_w{worker_id}_shard_{shard_idx:04d}.jsonl.gz"
                sha = _write_gzip_shard(worker_dir / shard_name, buffer_rows)
                shards_meta[shard_name] = {
                    "sha256": sha,
                    "rows": len(buffer_rows),
                    "contexts": len(buffer_plan_indices),
                }
                done_indices.update(buffer_plan_indices)
                shard_idx += 1
                status_now = "paused_time_budget" if next_over_budget else "in_progress"
                rec = flush_manifest_and_receipt(status_now)
                print(
                    f"[{stage}:w{worker_id}] {rec['completed_contexts']}/{rec['assigned_contexts']} ctx | "
                    f"shard={shard_name} ({len(buffer_rows)} rows) | "
                    f"sims={rec['total_sims_this_run']:,} ({rec['sims_per_sec']:.1f} sims/s) | "
                    f"failed={rec['failed_contexts']}"
                )
                buffer_rows.clear()
                buffer_plan_indices.clear()
            if next_over_budget:
                stopped_by_time = True
                break

        if buffer_plan_indices:
            shard_name = f"{stage}_w{worker_id}_shard_{shard_idx:04d}.jsonl.gz"
            sha = _write_gzip_shard(worker_dir / shard_name, buffer_rows)
            shards_meta[shard_name] = {
                "sha256": sha,
                "rows": len(buffer_rows),
                "contexts": len(buffer_plan_indices),
            }
            done_indices.update(buffer_plan_indices)
            buffer_rows.clear()
            buffer_plan_indices.clear()

        remaining_after = len(assigned) - len(done_indices) - len(failed_indices)
        if remaining_after == 0 and not failed_indices:
            final_status = "completed"
        elif remaining_after == 0 and failed_indices:
            final_status = "failed_contexts_remaining"
        elif stopped_by_time:
            final_status = "paused_time_budget"
        elif truncated_by_max_ctx:
            final_status = "partial_max_contexts"
        else:
            final_status = "partial"
        return flush_manifest_and_receipt(final_status)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TW D7-D10 pure-SET Plan-First collector (plan | run).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Freeze deterministic tw_eval_plan.json & tw_train_plan.json.")
    p_plan.add_argument("--catalog", type=Path, required=True)
    p_plan.add_argument("--profile", type=Path, default=ROOT / "configs" / "sim_profile_tw_set.json")
    p_plan.add_argument("--out-dir", type=Path, required=True)
    p_plan.add_argument("--tier", type=int, choices=(1, 2), default=1)
    p_plan.add_argument("--seed", type=int, default=20270102)
    p_plan.add_argument("--difficulties", type=str, default="")
    p_plan.add_argument("--sealed-per-diff", type=int, default=500)
    p_plan.add_argument("--sealed-teams", type=int, default=8)
    p_plan.add_argument("--ab-per-diff", type=int, default=64)
    p_plan.add_argument("--base-t1-per-diff", type=int, default=3000)
    p_plan.add_argument("--base-t1-teams", type=int, default=12)
    p_plan.add_argument("--base-t2-per-diff", type=str, default="")
    p_plan.add_argument("--base-t2-teams", type=int, default=16)
    p_plan.add_argument("--new-units-per-unit", type=int, default=50)
    p_plan.add_argument("--new-units-teams", type=int, default=8)
    p_plan.add_argument("--new-units-with-focus", type=int, default=5)
    p_plan.add_argument("--focus-units", type=str, default="")
    p_plan.add_argument("--eval-plan", type=Path, default=None, help="Reuse existing frozen tw_eval_plan.json.")

    p_run = sub.add_parser("run", help="Execute one planned TW pure-SET stage with resumable worker shards.")
    p_run.add_argument("--plan", type=Path, required=True)
    p_run.add_argument("--stage", type=str, required=True, choices=VALID_STAGES)
    p_run.add_argument("--catalog", type=Path, required=True)
    p_run.add_argument("--profile", type=Path, default=ROOT / "configs" / "sim_profile_tw_set.json")
    p_run.add_argument("--sim-url", type=str, default="http://127.0.0.1:18080")
    p_run.add_argument("--out-dir", type=Path, required=True)
    p_run.add_argument("--workers", type=int, default=12)
    p_run.add_argument("--batch-size", type=int, default=32)
    p_run.add_argument("--worker-id", type=int, default=0)
    p_run.add_argument("--num-workers", type=int, default=1)
    p_run.add_argument("--shard-contexts", type=int, default=500)
    p_run.add_argument("--chunk-contexts", type=int, default=32)
    p_run.add_argument("--max-seconds", type=int, default=0)
    p_run.add_argument("--max-contexts", type=int, default=0)
    p_run.add_argument("--resume", action="store_true")
    p_run.add_argument(
        "--retry-failed",
        action="store_true",
        help="With --resume, re-queue previously failed plan_indices instead of skipping them.",
    )
    p_run.add_argument(
        "--allow-failed",
        action="store_true",
        help="Return exit code 0 even if failed_contexts > 0 (complete still remains False).",
    )
    p_run.add_argument("--skip-warmup", action="store_true")
    p_run.add_argument("--strict-fail", action="store_true")
    p_run.add_argument("--calc-stats", type=int, default=1)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    catalog = FeatureCatalog.load(args.catalog)
    profile = validate_pure_set_profile(json.loads(args.profile.read_text(encoding="utf-8-sig")))
    profile_sha = sha256_file(args.profile)

    if args.command == "plan":
        diffs = (
            parse_int_csv(args.difficulties)
            if args.difficulties
            else [int(d) for d in profile.get("difficulties", TW_DIFFICULTIES)]
        )
        t2_extra: dict[int, int] | None = None
        if args.base_t2_per_diff:
            vals = parse_int_csv(args.base_t2_per_diff)
            if len(vals) != len(diffs):
                raise ValueError(f"--base-t2-per-diff count ({len(vals)}) must match --difficulties ({len(diffs)})")
            t2_extra = dict(zip(diffs, vals, strict=True))
        focus = parse_int_csv(args.focus_units) if args.focus_units else None
        summary = build_plans(
            catalog,
            profile,
            profile_sha=profile_sha,
            out_dir=args.out_dir,
            tier=args.tier,
            seed=args.seed,
            difficulties=diffs,
            sealed_per_diff=args.sealed_per_diff,
            sealed_teams=args.sealed_teams,
            ab_per_diff=args.ab_per_diff,
            base_t1_per_diff=args.base_t1_per_diff,
            base_t1_teams=args.base_t1_teams,
            base_t2_extra_by_diff=t2_extra,
            base_t2_teams=args.base_t2_teams,
            new_units_per_unit=args.new_units_per_unit,
            new_units_teams=args.new_units_teams,
            new_units_with_focus=args.new_units_with_focus,
            focus_units=focus,
            existing_eval_plan_path=args.eval_plan,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    receipt = run_stage(
        plan_path=args.plan,
        stage=args.stage,
        catalog=catalog,
        profile=profile,
        profile_sha=profile_sha,
        sim_url=args.sim_url,
        out_dir=args.out_dir,
        workers=args.workers,
        batch_size=args.batch_size,
        worker_id=args.worker_id,
        num_workers=args.num_workers,
        shard_contexts=args.shard_contexts,
        chunk_contexts=args.chunk_contexts,
        max_seconds=args.max_seconds,
        max_contexts=args.max_contexts,
        resume=args.resume,
        retry_failed=args.retry_failed,
        skip_warmup=args.skip_warmup,
        strict_fail=args.strict_fail,
        calc_stats=args.calc_stats,
    )
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    if receipt["failed_contexts"] > 0 and not args.allow_failed:
        print(
            f"[error] Stage {args.stage} worker {args.worker_id} has {receipt['failed_contexts']} failed contexts "
            f"(status={receipt['status']}, complete={receipt['complete']}). "
            "Re-run with --resume --retry-failed after resolving the failure cause.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
