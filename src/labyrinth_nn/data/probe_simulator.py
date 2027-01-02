"""Check a PCRCalculatorServer against a catalog and measure batch throughput."""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

from labyrinth_nn.catalog.schema import FeatureCatalog, QuestEntry
from labyrinth_nn.data.sample_schema import FRAMES_PER_SECOND, SingleRunResult, outcome_class_from_sim
from labyrinth_nn.data.sampler import GOLD_BOUNDARY, OWNED_BOUNDARY, QUEST_BUCKETS, quest_stratum
from labyrinth_nn.data.sim_client import (
    DIFFICULTY_5_ENVIRONMENT_ENEMY_ID,
    PcrCalculatorClient,
    SimClient,
    SimulationConfig,
    SimulationError,
    build_simulate_payload,
)

TW_D7_D10_DIFFICULTIES: tuple[int, ...] = (7, 8, 9, 10)
TW_D7_D10_ENV_ENEMY_IDS: dict[int, int] = {
    7: 770900701,
    8: 770900801,
    9: 770900901,
    10: 770901001,
}
TW_HIGH_RISK_UNITS: tuple[int, ...] = (138901, 139801, 140501)
TW_PERIODIC_RELIC_ID = 40014
TW_CRIT_MARK_ID = 3
TW_CRIT_MARK_THRESHOLD = 15


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def infer_quest_difficulty(quest: QuestEntry) -> int:
    """Resolve quest difficulty from explicit QuestEntry.difficulty or pure-DB TW quest_id rules."""
    explicit = int(getattr(quest, "difficulty", 0) or 0)
    if explicit > 0:
        return explicit
    qid = int(quest.quest_id)
    qt = int(quest.quest_type)
    mid = (qid // 100) % 1000
    suf = qid % 100
    if qt == 1:
        if 137 <= mid <= 172 and 1 <= suf <= 5:
            return 5 + suf
        return 0
    if qt == 2:
        if 213 <= mid <= 228 and 1 <= suf <= 5:
            return 5 + suf
        return 0
    if qt == 3:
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
        return 0
    return 0


def _pick_crit15_relics(catalog: FeatureCatalog) -> list[int]:
    """Select distinct relics with relic_mark_id==3 whose mark stacks sum to >= 15."""
    mark3 = sorted(
        (r for r in catalog.relics.values() if r.relic_mark_id == TW_CRIT_MARK_ID and r.relic_mark_count > 0),
        key=lambda r: (-r.relic_mark_count, r.relic_id),
    )
    chosen: list[int] = []
    total = 0
    for rel in mark3:
        chosen.append(rel.relic_id)
        total += rel.relic_mark_count
        if total >= TW_CRIT_MARK_THRESHOLD:
            break
    return chosen


def run_probe(
    client: PcrCalculatorClient,
    bench_count: int = 64,
    *,
    tw_d7_d10: bool = False,
) -> dict[str, Any]:
    if bench_count < 0:
        raise ValueError("bench_count must be nonnegative")
    catalog = client.catalog
    if catalog is None:
        raise ValueError("the simulator probe requires a catalog")
    checks: list[dict[str, Any]] = []
    cases: dict[str, SimulationConfig] = {}
    candidates = [
        q for q in catalog.quests.values() if q.wave_total_hp > 0 and q.limit_time > 0
        and any(eid and eid not in client.environment for eid in q.enemy_ids)
    ]
    team = catalog.sorted_unit_ids()[:5]
    default_diff = int(client.profile.get("difficulty", 10 if tw_d7_d10 else 5))

    def _quest_diff(quest: QuestEntry) -> int:
        inferred = infer_quest_difficulty(quest)
        if inferred > 0:
            return inferred
        return default_diff

    by_diff: dict[int, list[QuestEntry]] = {d: [] for d in TW_D7_D10_DIFFICULTIES}
    for q in candidates:
        d = infer_quest_difficulty(q)
        if d in by_diff:
            by_diff[d].append(q)

    for bucket in QUEST_BUCKETS:
        matches = [q for q in candidates if quest_stratum(q) == bucket]
        if tw_d7_d10:
            d7_d10_matches = [q for q in matches if infer_quest_difficulty(q) in TW_D7_D10_DIFFICULTIES]
            if d7_d10_matches:
                matches = d7_d10_matches
        if matches and team:
            quest = min(matches, key=lambda q: q.quest_id)
            diff = _quest_diff(quest) if tw_d7_d10 else (infer_quest_difficulty(quest) or default_diff)
            cases[bucket] = SimulationConfig(quest, team, difficulty=diff)

    def check(name: str, run: Callable[[], dict[str, Any]]) -> bool:
        try:
            details = run()
        except (OSError, ValueError, SimulationError) as exc:
            checks.append({"name": name, "passed": False, "error": str(exc)})
            return False
        checks.append({"name": name, "passed": True, "details": details})
        return True

    def strata() -> dict[str, Any]:
        missing = [bucket for bucket in QUEST_BUCKETS if bucket not in cases]
        if tw_d7_d10:
            missing_diffs = [d for d in TW_D7_D10_DIFFICULTIES if not by_diff[d]]
            _require(not missing, f"missing TW D7-D10 strata: {', '.join(missing)}")
            _require(not missing_diffs, f"missing TW difficulties in catalog: {missing_diffs}")
            return {
                "quest_ids": {bucket: config.quest.quest_id for bucket, config in cases.items()},
                "difficulties": {str(d): len(by_diff[d]) for d in TW_D7_D10_DIFFICULTIES},
            }
        _require(not missing, f"missing difficulty-{default_diff} strata: {', '.join(missing)}")
        return {"quest_ids": {bucket: config.quest.quest_id for bucket, config in cases.items()}}

    check("tw_d7_d10_quest_strata" if tw_d7_d10 else "difficulty5_quest_strata", strata)
    baselines: list[list[SingleRunResult]] = []
    fixtures = [
        replace(case, runs=2 if i == 0 else 1,
                run_seeds=(12301, 12302) if i == 0 else (12302 + i,))
        for i, case in enumerate(cases.values())
    ]

    def ordered_batch() -> dict[str, Any]:
        _require(bool(fixtures), "no battle fixtures available")
        results = client.simulate_batch_single_runs(fixtures)
        seeds = [[r.seed for r in runs] for runs in results]
        _require(seeds == [list(c.run_seeds) for c in fixtures], "batch response order or run count differs")
        baselines.extend(results)
        return {"run_counts": [len(runs) for runs in results], "seeds": seeds}

    connected = check("batch_order_and_results", ordered_batch)
    baseline = next(iter(cases.values()), None)
    fixed = replace(baseline, use_fixed_random_seed=True, random_seed=12301) if baseline else None

    def summary(run: SingleRunResult) -> dict[str, Any]:
        return {"seed": run.seed, "result": run.result, "outcome_class": run.outcome_class,
                "battle_frames": run.battle_frames, "total_damage": run.total_damage,
                "damage_ratio": run.damage_ratio}

    def single_runs(*payloads: dict[str, Any]) -> list[SingleRunResult]:
        groups = client.simulate_batch_single_runs((payload, 1) for payload in payloads)
        _require(all(len(group) == 1 for group in groups), "expected one result per request")
        runs = [group[0] for group in groups]
        _require([run.seed for run in runs] == [p["Settings"]["RandomSeed"] for p in payloads],
                 "fixed seeds did not match the requests")
        return runs

    def damage_accounting(payload: dict[str, Any], run: SingleRunResult) -> dict[str, Any]:
        enemy_ids = payload["GuildEnemyList"]
        _require(client.environment.isdisjoint(enemy_ids), "environment enemy present in GuildEnemyList")
        _require(all(eid in catalog.enemies for eid in enemy_ids), "catalog lacks enemy HP for comparison")
        initial_hps = [catalog.enemies[eid].hp for eid in enemy_ids]
        initial_hp = sum(initial_hps)
        _require(initial_hp > 0, "non-environment enemies must have positive total HP")
        finals = run.enemy_final_hps
        if finals:
            _require(len(finals) == len(enemy_ids), "final HP count differs from visible enemies")
            lost_hp = sum(max(0, hp - final) for hp, final in zip(initial_hps, finals, strict=True))
        else:
            lost_hp = initial_hp if run.result == 0 else run.total_damage
        expected = max(0.0, min(1.0, lost_hp / initial_hp))
        _require(0.0 <= run.damage_ratio <= 1.0 and abs(run.damage_ratio - expected) <= 1e-9,
                 "damage ratio differs from non-environment enemy HP accounting")
        return {"enemy_ids": enemy_ids, "non_environment_initial_hp": initial_hp,
                "enemy_final_hps": finals, "used_aggregate_damage": not finals and run.result != 0,
                "damage_ratio": run.damage_ratio}

    def fixed_replay() -> dict[str, Any]:
        replay = client.simulate_batch_single_runs([fixed, fixed])
        _require(replay[0][0] == replay[1][0] == baselines[0][0], "fixed-seed replay differs")
        return {"seed": replay[0][0].seed, "result": replay[0][0].result}

    def independent_runs() -> dict[str, Any]:
        config = replace(baseline, runs=4, use_fixed_random_seed=False)
        runs, = client.simulate_batch_single_runs([config])
        seeds = [run.seed for run in runs]
        _require(len(seeds) == len(set(seeds)) == config.runs, "independent runs returned duplicate seeds")
        return {"seeds": seeds}

    def environment_hp() -> dict[str, Any]:
        injected = replace(fixed.quest, enemy_ids=[*fixed.quest.enemy_ids, *sorted(client.environment)])
        config = replace(fixed, quest=injected)
        request = client.build_request(config)
        _require(request == client.build_request(fixed), "an environment enemy changed the request")
        replay, = client.simulate_batch_single_runs([config])
        _require(replay[0] == baselines[0][0], "environment enemies changed the parsed battle")
        reported_hp = 0
        aggregate_only = 0
        for fixture, runs in zip(fixtures, baselines, strict=True):
            size = len(client.build_request(fixture)["GuildEnemyList"])
            for run in runs:
                _require(len(run.enemy_final_hps) in {0, size}, "final HP count differs from visible enemies")
                if run.enemy_final_hps:
                    reported_hp += int(run.result != 0)
                elif run.result != 0:
                    aggregate_only += 1
        return {"excluded_enemy_ids": sorted(client.environment),
                "non_win_runs_with_final_hp": reported_hp, "non_win_runs_with_aggregate_only": aggregate_only}

    def outcome_and_damage() -> dict[str, Any]:
        outcomes = []
        for runs in baselines:
            for r in runs:
                _require(
                    r.outcome_class == outcome_class_from_sim(r.result, r.battle_frames, r.limit_time)
                    and r.elapsed_sec == r.battle_frames / FRAMES_PER_SECOND
                    and 0 <= r.rem_time_ratio <= 1 and 0 <= r.damage_ratio <= 1 and r.total_damage >= 0,
                    "outcome, frames or damage is out of bounds",
                )
                outcomes.append({"result": r.result, "frames": r.battle_frames,
                                 "total_damage": r.total_damage, "damage_ratio": r.damage_ratio})
        return {"outcomes": outcomes}

    def account_training() -> dict[str, Any]:
        payload = client.build_request(fixed)
        lean_profile = client.profile | {
            "use_all_enhance_nodes": False, "fill_max_account_training_from_db": False,
            "talent_skill_levels_override": {}, "talent_skill_node_levels_override": {}, "role_mastery_override": {},
        }
        lean_client = SimClient(client.url.removesuffix("/simulate"), catalog, lean_profile)
        lean_payload = lean_client.build_request(fixed)
        expected_nodes = catalog.enhance_node_ids if client.profile.get("use_all_enhance_nodes", True) else []
        _require(payload["LabyrinthEnhancedNodeIds"] == expected_nodes
                 and lean_payload["LabyrinthEnhancedNodeIds"] == [], "enhancement node payload differs")
        for field, key in (("TalentSkillLevels", "talent_skill_levels"),
                           ("TalentSkillNodeLevels", "talent_skill_node_levels"), ("RoleMastery", "role_mastery")):
            expected = (catalog.max_account_training.get(key, {})
                        if client.profile.get("fill_max_account_training_from_db", True) else {})
            expected = {str(int(k)) for k in expected} | {
                str(int(k)) for k in client.profile.get(f"{key}_override", {})
            }
            _require(set(payload[field]) == expected and not lean_payload[field], f"{field} keys differ")
        forbidden = {"MasterSkillNodeLevels", "EnemyMasterSkillNodeLevels"}
        _require(forbidden.isdisjoint(payload) and forbidden.isdisjoint(lean_payload),
                 "unexpected master skill field in request")
        runs, = lean_client.simulate_batch_single_runs([fixed])
        return {"nodes": len(expected_nodes), "talents": len(payload["TalentSkillLevels"]),
                "talent_nodes": len(payload["TalentSkillNodeLevels"]), "role_masteries": len(payload["RoleMastery"]),
                "cleared_training_result": runs[0].result}

    def inventory_boundaries() -> dict[str, Any]:
        gold_relic = next((r.relic_id for r in catalog.relics.values() if r.gold_scaling), None)
        owned_relic = next((r.relic_id for r in catalog.relics.values() if r.owned_unit_scaling), None)
        _require(gold_relic is not None and owned_relic is not None, "catalog lacks gold or roster scaling relics")
        roster = catalog.sorted_unit_ids()
        _require(len(roster) >= max(OWNED_BOUNDARY), "catalog lacks enough units for 24/25/26 probes")
        configs = [fixed]
        configs.extend(replace(fixed, relic_ids=(gold_relic,), alpha_rupee=gold) for gold in GOLD_BOUNDARY)
        configs.extend(replace(fixed, relic_ids=(owned_relic,), owned_unit_ids=roster[:count])
                       for count in OWNED_BOUNDARY)
        requests = [client.build_request(config) for config in configs]
        _require(requests[0]["LabyrinthRelicIds"] == [] and requests[0]["LabyrinthAlphaRupee"] == 0,
                 "empty inventory did not serialize as zero relics and zero gold")
        _require([r["LabyrinthAlphaRupee"] for r in requests[1:4]] == list(GOLD_BOUNDARY),
                 "gold boundary values changed in transit")
        _require([len(r["LabyrinthOwnedUnitIds"]) for r in requests[4:]] == list(OWNED_BOUNDARY),
                 "owned-unit boundary counts changed in transit")
        _require(all(set(team) <= set(r["LabyrinthOwnedUnitIds"]) and r["LabyrinthRelicIds"] == list(c.relic_ids)
                     for r, c in zip(requests, configs, strict=True)), "team ownership or relic payload differs")
        runs = client.simulate_batch_single_runs(configs)
        return {"gold_values": list(GOLD_BOUNDARY), "owned_counts": list(OWNED_BOUNDARY),
                "gold_relic_id": gold_relic, "owned_relic_id": owned_relic,
                "damage_by_case": [group[0].total_damage for group in runs]}

    def npc_rarities() -> dict[str, Any]:
        payloads = []
        units = [catalog.units[uid] for uid in catalog.sorted_unit_ids()]
        for rarity, enhance_id in ((3, 1001), (6, 1002)):
            unit = next((u for u in units if u.npc_enhance_id == enhance_id), None)
            if unit is None:
                unit = next((u for u in units if u.npc_enhance_id not in (1001, 1002)
                             and u.has_6star == (rarity == 6)), None)
            _require(unit is not None, f"catalog lacks a {rarity}-star NPC")
            payload = client.build_request(replace(fixed, team_unit_ids=(unit.unit_id,)))
            # ToMaxUnitAttr would overwrite the requested rarity with the unit's maximum rarity.
            payload["ToMaxUnitAttr"] = False
            payload["PlayerList"][0].update(rarity=rarity, level=1, skillLevel=[1, 1, 1, 1])
            payloads.append(payload)
        runs = single_runs(*payloads)
        return {f"npc_{p['PlayerList'][0]['rarity']}star": {"unit_id": p["PlayerList"][0]["unitId"], **summary(run)}
                for p, run in zip(payloads, runs, strict=True)}

    def skill_replacement() -> dict[str, Any]:
        unit_id = next((uid for uid in catalog.sorted_unit_ids() if catalog.units[uid].has_labyrinth_replace), None)
        _require(unit_id is not None, "catalog lacks a unit with Labyrinth skill-action replacements")
        replacement_team = [unit_id, *(uid for uid in catalog.sorted_unit_ids() if uid != unit_id)][:5]
        run, = single_runs(client.build_request(replace(fixed, team_unit_ids=replacement_team)))
        return {"unit_id": unit_id, "team_unit_ids": replacement_team, **summary(run)}

    def auto_vs_set() -> dict[str, Any]:
        diff = fixed.difficulty if fixed.difficulty is not None else default_diff
        payloads = [
            build_simulate_payload(
                catalog, client.profile | {"is_auto_mode": auto, "is_set_mode": not auto, "is_seman_mode": False},
                fixed.quest, fixed.team_unit_ids, difficulty=diff, use_fixed_random_seed=True, seed=fixed.random_seed,
            )
            for auto in (True, False)
        ]
        auto_run, set_run = single_runs(*payloads)
        return {"auto": summary(auto_run), "set": summary(set_run)}

    def difficulty5_environment() -> dict[str, Any]:
        enemy_id = DIFFICULTY_5_ENVIRONMENT_ENEMY_ID
        quest = replace(fixed.quest, enemy_ids=[*fixed.quest.enemy_ids, enemy_id])
        payload = client.build_request(replace(fixed, quest=quest))
        _require(payload["LabyrinthDifficulty"] == 5 and enemy_id not in payload["GuildEnemyList"],
                 "difficulty-5 environment enemy present in request")
        _require(payload == client.build_request(fixed), "difficulty-5 environment enemy changed the request")
        run, = single_runs(payload)
        _require(run == baselines[0][0], "difficulty-5 environment enemy changed the battle result")
        return {"excluded_enemy_id": enemy_id, **damage_accounting(payload, run)}

    def gold_relic() -> dict[str, Any]:
        relic = catalog.relics.get(50003)
        _require(relic is not None and relic.gold_scaling, "catalog lacks gold-scaling relic 50003")
        gold_values = (0, 10000)
        payloads = [client.build_request(replace(fixed, relic_ids=(50003,), alpha_rupee=gold)) for gold in gold_values]
        _require(all(p["LabyrinthRelicIds"] == [50003] and p["LabyrinthAlphaRupee"] == gold
                     for p, gold in zip(payloads, gold_values, strict=True)), "gold relic comparison changed in transit")
        return {"relic_id": 50003, "cases": [{"alpha_rupee": gold, **summary(run)}
                                             for gold, run in zip(gold_values, single_runs(*payloads), strict=True)]}

    def owned_relic() -> dict[str, Any]:
        relic = catalog.relics.get(50001)
        _require(relic is not None and relic.owned_unit_scaling, "catalog lacks roster-scaling relic 50001")
        roster = catalog.sorted_unit_ids()
        _require(len(roster) >= 25, "catalog lacks enough units for the 5/25 owned-unit comparison")
        owned_counts = (5, 25)
        payloads = [client.build_request(replace(fixed, relic_ids=(50001,), owned_unit_ids=roster[:count]))
                    for count in owned_counts]
        _require(all(p["LabyrinthRelicIds"] == [50001] and p["LabyrinthOwnedUnitIds"] == roster[:count]
                     for p, count in zip(payloads, owned_counts, strict=True)), "owned relic comparison changed in transit")
        return {"relic_id": 50001, "cases": [{"owned_unit_count": count, **summary(run)}
                                             for count, run in zip(owned_counts, single_runs(*payloads), strict=True)]}

    def boss_damage_ratio() -> dict[str, Any]:
        boss = max((q for q in candidates if q.bucket == "boss_5f_d5" and q.is_difficulty5_boss),
                   key=lambda q: (q.wave_total_hp, -q.quest_id), default=None)
        _require(boss is not None, "catalog lacks a boss_5f_d5 quest")
        boss_diff = _quest_diff(boss) if tw_d7_d10 else (infer_quest_difficulty(boss) or default_diff)
        payload = client.build_request(replace(fixed, quest=boss, difficulty=boss_diff))
        run, = single_runs(payload)
        return {"quest_id": boss.quest_id, "difficulty": boss_diff, "result": run.result,
                **damage_accounting(payload, run)}

    def order_swap() -> dict[str, Any]:
        seeds = (12401, 12402)
        payloads = [client.build_request(replace(fixed, random_seed=seed)) for seed in seeds]
        forward = single_runs(*payloads)
        reverse = single_runs(*reversed(payloads))

        def signature(run: SingleRunResult) -> tuple[int, int, int, int]:
            return run.seed, run.result, run.battle_frames, run.total_damage

        signatures = [signature(run) for run in forward]
        reversed_signatures = [signature(run) for run in reverse]
        _require(signatures == reversed_signatures[::-1],
                 f"battle results changed when request order was swapped: {signatures} vs {reversed_signatures[::-1]}")
        return {"forward": signatures, "reverse": reversed_signatures}

    def tw_d7_d10_env_gradient() -> dict[str, Any]:
        # Prefer a high-HP shared wave across D7..D10; otherwise hold a single high-HP quest constant
        # across LabyrinthDifficulty=7..10 so difficulty env enemies (770900701..770901001) are isolated.
        by_wave: dict[int, dict[int, QuestEntry]] = {}
        for d in TW_D7_D10_DIFFICULTIES:
            for q in by_diff[d]:
                by_wave.setdefault(q.wave_group_id, {})[d] = q
        shared_candidates = [
            mapping for _, mapping in sorted(by_wave.items()) if len(mapping) == len(TW_D7_D10_DIFFICULTIES)
        ]
        shared = (
            max(
                shared_candidates,
                key=lambda m: (m[10].bucket == "boss_5f_d5", m[10].wave_total_hp, -m[10].quest_id),
            )
            if shared_candidates else None
        )
        anchor_q: QuestEntry | None = None
        if shared is None:
            for d in TW_D7_D10_DIFFICULTIES:
                _require(bool(by_diff[d]), f"catalog lacks any difficulty-{d} quest")
            d7_pool = [q for q in by_diff[7] if q.bucket == "boss_5f_d5"] or by_diff[7]
            anchor_q = max(d7_pool, key=lambda q: (q.wave_total_hp, -q.quest_id))
        payloads: list[dict[str, Any]] = []
        for d in TW_D7_D10_DIFFICULTIES:
            env_id = TW_D7_D10_ENV_ENEMY_IDS[d]
            base_q = shared[d] if shared is not None else anchor_q
            assert base_q is not None
            q_injected = replace(base_q, enemy_ids=[*base_q.enemy_ids, env_id])
            payload = build_simulate_payload(
                catalog, client.profile, q_injected, team, difficulty=d,
                use_fixed_random_seed=True, seed=12501,
            )
            _require(payload["LabyrinthDifficulty"] == d, f"expected LabyrinthDifficulty={d}")
            _require(env_id not in payload["GuildEnemyList"], f"env enemy {env_id} leaked into GuildEnemyList")
            payloads.append(payload)
        runs = single_runs(*payloads)
        per_diff = []
        signatures = []
        for d, payload, run in zip(TW_D7_D10_DIFFICULTIES, payloads, runs, strict=True):
            signatures.append((run.result, run.outcome_class, run.battle_frames, run.total_damage, tuple(run.enemy_final_hps)))
            per_diff.append({
                "difficulty": d,
                "env_enemy_id": TW_D7_D10_ENV_ENEMY_IDS[d],
                "quest_id": payload["LabyrinthQuestId"],
                "battle_time": payload["BattleTime"],
                **summary(run),
                **damage_accounting(payload, run),
            })
        _require(
            len(set(signatures)) >= 2,
            "D7..D10 battles produced identical results across all 4 difficulties "
            "(difficulty env enemies 770900701..770901001 did not take effect)",
        )
        return {
            "shared_wave": shared is not None,
            "isolated_anchor_quest_id": anchor_q.quest_id if anchor_q is not None else None,
            "distinct_outcomes": len(set(signatures)),
            "by_difficulty": per_diff,
        }

    def tw_d10_limit_time_85s() -> dict[str, Any]:
        d10_85 = [q for q in by_diff[10] if q.limit_time == 85]
        _require(bool(d10_85), "catalog lacks a D10 quest with limit_time=85")
        target_q = max(
            d10_85,
            key=lambda q: (q.bucket == "boss_5f_d5", q.wave_total_hp, -q.quest_id),
        )
        max_frames = 85 * int(FRAMES_PER_SECOND)
        all_units = [catalog.units[uid] for uid in catalog.sorted_unit_ids()]
        sustain_low_dps = [
            u.unit_id for u in sorted(
                all_units,
                key=lambda u: (
                    -(
                        int(u.mech_flags.get("heal_or_regen", False))
                        + int(u.mech_flags.get("barrier_shield", False))
                        + int(u.mech_flags.get("taunt_decoy", False))
                    ),
                    -(u.panel_hp + u.panel_def + u.panel_magic_def),
                    (u.panel_atk + u.panel_magic_str),
                    u.unit_id,
                ),
            )[:5]
        ]
        tank_low_dps = [
            u.unit_id for u in sorted(
                all_units,
                key=lambda u: (
                    -(u.panel_hp + u.panel_def + u.panel_magic_def),
                    (u.panel_atk + u.panel_magic_str),
                    u.unit_id,
                ),
            )[:5]
        ]
        candidate_teams: list[list[int]] = []
        for cand in (sustain_low_dps, tank_low_dps, list(team), sustain_low_dps[:1]):
            if cand and cand not in candidate_teams:
                candidate_teams.append(cand)

        attempts: list[dict[str, Any]] = []
        timed_out_pair: tuple[dict[str, Any], SingleRunResult, list[int]] | None = None
        for idx, cand_team in enumerate(candidate_teams):
            payload = build_simulate_payload(
                catalog, client.profile, target_q, cand_team, difficulty=10,
                use_fixed_random_seed=True, seed=12502 + idx,
            )
            _require(payload["BattleTime"] == 85, f"expected BattleTime=85 for D10 quest {target_q.quest_id}")
            _require(payload["LabyrinthDifficulty"] == 10, "expected LabyrinthDifficulty=10")
            run, = single_runs(payload)
            _require(run.limit_time == 85, f"expected parsed limit_time=85, got {run.limit_time}")
            _require(0 <= run.battle_frames <= max_frames,
                     f"D10 85s battle exceeded {max_frames} frames: {run.battle_frames}")
            _require(0.0 <= run.rem_time_ratio <= 1.0, "rem_time_ratio out of bounds")
            attempts.append({"team_unit_ids": cand_team, **summary(run)})
            if run.outcome_class == 1:
                timed_out_pair = (payload, run, cand_team)
                break

        _require(
            timed_out_pair is not None,
            f"D10 85s probe never reached genuine timeout (outcome_class=1); cannot verify 85s cutoff: {attempts}",
        )
        payload, run, chosen_team = timed_out_pair
        _require(run.outcome_class == 1 and 0 < run.battle_frames <= max_frames,
                 f"D10 timeout verification failed: outcome_class={run.outcome_class}, frames={run.battle_frames}")
        return {
            "quest_id": target_q.quest_id,
            "limit_time": run.limit_time,
            "max_frames": max_frames,
            "team_unit_ids": chosen_team,
            "attempts": attempts,
            **summary(run),
            **damage_accounting(payload, run),
        }

    def tw_enhance_nodes_41_vs_81() -> dict[str, Any]:
        all_nodes = sorted(set(int(n) for n in catalog.enhance_node_ids))
        first_41 = [n for n in all_nodes if n <= 41]
        _require(len(all_nodes) >= 81, f"TW catalog expected >= 81 enhance nodes, got {len(all_nodes)}")
        _require(len(first_41) == 41, f"TW catalog expected 41 nodes <= 41, got {len(first_41)}")
        boss_pool = [q for q in by_diff[10] if q.bucket == "boss_5f_d5"] or by_diff[10] or candidates
        target_q = max(boss_pool, key=lambda q: (q.wave_total_hp, -q.quest_id))
        target_diff = _quest_diff(target_q)
        p41 = build_simulate_payload(
            catalog, client.profile, target_q, team, enhance_node_ids=first_41,
            difficulty=target_diff, use_fixed_random_seed=True, seed=12503,
        )
        p81 = build_simulate_payload(
            catalog, client.profile, target_q, team, enhance_node_ids=all_nodes,
            difficulty=target_diff, use_fixed_random_seed=True, seed=12503,
        )
        _require(len(p41["LabyrinthEnhancedNodeIds"]) == 41 and len(p81["LabyrinthEnhancedNodeIds"]) == len(all_nodes),
                 "enhance node lists did not serialize cleanly")
        r41, r81 = single_runs(p41, p81)
        _require(
            (r81.total_damage != r41.total_damage)
            or (r81.battle_frames != r41.battle_frames)
            or (r81.result != r41.result),
            "enhance nodes 42..81 produced zero battle delta (MainManager.cs LabyrinthEnhanceNodeDic merge missing?)",
        )
        return {
            "quest_id": target_q.quest_id,
            "difficulty": target_diff,
            "nodes_41_count": len(first_41),
            "nodes_full_count": len(all_nodes),
            "run_41": summary(r41),
            "run_81": summary(r81),
            "delta_damage": r81.total_damage - r41.total_damage,
            "delta_frames": r81.battle_frames - r41.battle_frames,
        }

    def tw_high_risk_units_and_relics() -> dict[str, Any]:
        missing_units = [u for u in TW_HIGH_RISK_UNITS if u not in catalog.units]
        _require(not missing_units, f"TW high-risk units missing from catalog: {missing_units}")
        _require(TW_PERIODIC_RELIC_ID in catalog.relics, f"TW periodic relic {TW_PERIODIC_RELIC_ID} missing from catalog")
        crit_relics = _pick_crit15_relics(catalog)
        crit_stacks = catalog.mark_stacks_for_relics(crit_relics)[TW_CRIT_MARK_ID - 1]
        _require(crit_stacks >= TW_CRIT_MARK_THRESHOLD,
                 f"cannot assemble >= {TW_CRIT_MARK_THRESHOLD} crit-mark stacks from catalog (got {crit_stacks})")

        filler = [u for u in catalog.sorted_unit_ids() if u not in TW_HIGH_RISK_UNITS]
        hr_team = [*TW_HIGH_RISK_UNITS, *filler][:5]
        target_q = fixed.quest
        target_diff = fixed.difficulty if fixed.difficulty is not None else default_diff

        p_units = build_simulate_payload(
            catalog, client.profile, target_q, hr_team, difficulty=target_diff,
            use_fixed_random_seed=True, seed=12504,
        )
        p_crit15 = build_simulate_payload(
            catalog, client.profile, target_q, hr_team, relic_ids=crit_relics, difficulty=target_diff,
            use_fixed_random_seed=True, seed=12505,
        )
        p_periodic = build_simulate_payload(
            catalog, client.profile, target_q, hr_team, relic_ids=(TW_PERIODIC_RELIC_ID,), difficulty=target_diff,
            use_fixed_random_seed=True, seed=12506,
        )
        r_units, r_crit15, r_periodic = single_runs(p_units, p_crit15, p_periodic)
        return {
            "high_risk_units": list(TW_HIGH_RISK_UNITS),
            "team_unit_ids": hr_team,
            "units_run": summary(r_units),
            "crit15_relic_ids": crit_relics,
            "crit15_stacks": crit_stacks,
            "crit15_run": summary(r_crit15),
            "periodic_relic_id": TW_PERIODIC_RELIC_ID,
            "periodic_relic_run": summary(r_periodic),
        }

    if tw_d7_d10:
        check_suite: tuple[tuple[str, Callable[[], dict[str, Any]]], ...] = (
            ("fixed_seed_replay", fixed_replay),
            ("independent_single_runs", independent_runs),
            ("non_environment_hp", environment_hp),
            ("outcome_damage_frames", outcome_and_damage),
            ("enhancement_and_account_training", account_training),
            ("relic_owned_gold_boundaries", inventory_boundaries),
            ("npc_3star_vs_6star", npc_rarities),
            ("labyrinth_skill_action_replace", skill_replacement),
            ("auto_vs_set", auto_vs_set),
            ("gold_relic_50003", gold_relic),
            ("owned_relic_50001", owned_relic),
            ("boss_5f_d5_damage_ratio", boss_damage_ratio),
            ("order_swap_invariance", order_swap),
            ("tw_d7_d10_env_gradient", tw_d7_d10_env_gradient),
            ("tw_d10_limit_time_85s", tw_d10_limit_time_85s),
            ("tw_enhance_nodes_41_vs_81", tw_enhance_nodes_41_vs_81),
            ("tw_high_risk_units_and_relics", tw_high_risk_units_and_relics),
        )
    else:
        check_suite = (
            ("fixed_seed_replay", fixed_replay),
            ("independent_single_runs", independent_runs),
            ("non_environment_hp", environment_hp),
            ("outcome_damage_frames", outcome_and_damage),
            ("enhancement_and_account_training", account_training),
            ("relic_owned_gold_boundaries", inventory_boundaries),
            ("npc_3star_vs_6star", npc_rarities),
            ("labyrinth_skill_action_replace", skill_replacement),
            ("auto_vs_set", auto_vs_set),
            ("env_enemy_770900501", difficulty5_environment),
            ("gold_relic_50003", gold_relic),
            ("owned_relic_50001", owned_relic),
            ("boss_5f_d5_damage_ratio", boss_damage_ratio),
            ("order_swap_invariance", order_swap),
        )

    for name, callback in check_suite:
        if connected:
            check(name, callback)
        else:
            checks.append({"name": name, "passed": False, "skipped": True,
                           "error": "batch order check did not return verified battle results"})

    benchmark: dict[str, Any] = {"requested_runs": bench_count}
    if not bench_count or not connected:
        benchmark["status"] = "skipped"
        benchmark["reason"] = "bench-count is zero" if not bench_count else "no verified baseline batch"
    else:
        options = list(cases.values())
        start = perf_counter()
        try:
            runs = client.simulate_batch_single_runs([
                options[i % len(options)] for i in range(bench_count)
            ])
        except SimulationError as exc:
            benchmark.update(status="failed", error=str(exc))
        else:
            elapsed = perf_counter() - start
            count = sum(map(len, runs))
            benchmark.update(status="passed", completed_runs=count, elapsed_sec=elapsed, sims_per_sec=count / elapsed)
    return {
        "url": client.url, "db_version": catalog.db_version, "tw_d7_d10": tw_d7_d10,
        "checks": checks, "benchmark": benchmark,
        "passed": all(c["passed"] for c in checks) and benchmark["status"] != "failed",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=Path("configs/sim_profile_highscore_cn.json"))
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--bench-count", type=int, default=64)
    parser.add_argument("--tw-d7-d10", action="store_true",
                        help="Run TW D7-D10 gate suite (env gradient, D10 85s timer, 41 vs 81 enhance nodes, high-risk units/relics)")
    args = parser.parse_args(argv)
    try:
        catalog = FeatureCatalog.load(args.catalog)
        profile = json.loads(args.profile.read_text(encoding="utf-8"))
        report = run_probe(SimClient(args.url, catalog, profile), args.bench_count, tw_d7_d10=args.tw_d7_d10)
    except (OSError, ValueError) as exc:
        print(json.dumps({"passed": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
