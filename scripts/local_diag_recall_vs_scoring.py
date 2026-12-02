"""Local 128-context Recall vs. Scoring Diagnostic using s4_m2b_r1_seed43 ONNX and PCRCalculatorServer."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from labyrinth_nn.catalog.schema import GLOBAL_FEAT_NAMES, MARK_THRESHOLDS, FeatureCatalog, QuestEntry
from labyrinth_nn.data.dataset import build_vocab_maps, featurize_sample, team_features
from labyrinth_nn.data.sample_schema import BattleSample, SingleRunResult
from labyrinth_nn.data.sampler import QUEST_BUCKETS, quest_stratum
from labyrinth_nn.data.sim_client import SimClient, SimulationConfig, SimulationError

TARGET_BUCKETS = ("robot_ex", "special_dual_ex", "boss_3f_d5", "boss_5f_d5")


@dataclass(frozen=True)
class RoleProfile:
    unit_id: int
    user_score: float
    role_class: str
    damage_type: str
    attribute: str
    position: int
    is_vanguard: bool
    is_healer: bool


def load_role_profiles(role_decision_path: Path, catalog: FeatureCatalog) -> dict[int, RoleProfile]:
    raw = json.loads(role_decision_path.read_text(encoding="utf-8"))
    profiles: dict[int, RoleProfile] = {}
    attr_map = {"FIRE": 1, "WATER": 2, "WIND": 3, "LIGHT": 4, "DARK": 5}
    for row in raw.get("characters", ()):
        cid = int(row["characterId"])
        uid = cid * 100 + 1
        if uid not in catalog.units:
            continue
        unit = catalog.units[uid]
        funcs = row.get("functions") or {}
        role_cls = str(row.get("roleClass") or "")
        is_vanguard = bool(funcs.get("reliableVanguard")) or bool(funcs.get("pureTank")) or role_cls == "掩护者"
        is_healer = (
            bool(funcs.get("pureHealer"))
            or float(funcs.get("healing") or 0.0) > 0.0
            or bool(funcs.get("regeneration"))
            or role_cls == "治疗者"
            or bool(unit.mech_flags.get("heal_or_regen"))
        )
        pos = row.get("position")
        score = row.get("userScore")
        profiles[uid] = RoleProfile(
            unit_id=uid,
            user_score=float(score) if score is not None else 35.0,
            role_class=role_cls,
            damage_type=str(row.get("damageType") or ("PHYSICAL" if unit.atk_type == 1 else "MAGIC")),
            attribute=str(row.get("attribute") or ""),
            position=int(pos) if pos is not None else int(unit.search_area_width),
            is_vanguard=is_vanguard,
            is_healer=is_healer,
        )
    for uid, unit in catalog.units.items():
        if uid not in profiles:
            profiles[uid] = RoleProfile(
                unit_id=uid,
                user_score=35.0,
                role_class="",
                damage_type="PHYSICAL" if unit.atk_type == 1 else "MAGIC",
                attribute="",
                position=int(unit.search_area_width),
                is_vanguard=False,
                is_healer=bool(unit.mech_flags.get("heal_or_regen")),
            )
    _ = attr_map
    return profiles


class OnnxCriticScorer:
    def __init__(self, bundle_dir: Path, catalog: FeatureCatalog):
        self.catalog = catalog
        self.maps = build_vocab_maps(catalog)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.enable_mem_pattern = False
        self.sess_a = ort.InferenceSession(str(bundle_dir / "tower_a.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
        self.sess_b = ort.InferenceSession(str(bundle_dir / "tower_b.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
        self.a_outputs = [o.name for o in self.sess_a.get_outputs()]
        self.b_outputs = [o.name for o in self.sess_b.get_outputs()]

    def encode_context(self, sample: BattleSample) -> dict[str, Any]:
        fixture = featurize_sample(self.catalog, sample, **self.maps, roster_max_len=64, relic_max_len=32, training=False)
        feed_a = {
            "quest_idx": np.asarray([fixture["quest_idx"]], dtype=np.int64),
            "area_idx": np.asarray([fixture["area_idx"]], dtype=np.int64),
            "difficulty_idx": np.asarray([fixture["difficulty_idx"]], dtype=np.int64),
            "enemy_ids": np.asarray([fixture["enemy_ids"]], dtype=np.int64),
            "enemy_mask": np.asarray([fixture["enemy_mask"]], dtype=bool),
            "roster_unit_ids": np.asarray([fixture["roster_unit_ids"]], dtype=np.int64),
            "roster_mask": np.asarray([fixture["roster_mask"]], dtype=bool),
            "relic_ids": np.asarray([fixture["relic_ids"]], dtype=np.int64),
            "relic_mask": np.asarray([fixture["relic_mask"]], dtype=bool),
            "enemy_feats": np.asarray([fixture["enemy_feats"]], dtype=np.float32),
            "roster_unit_feats": np.asarray([fixture["roster_unit_feats"]], dtype=np.float32),
            "global_feats": np.asarray([fixture["global_feats"]], dtype=np.float32),
        }
        roster_ctx, unit_affinity, context_summary = self.sess_a.run(self.a_outputs, feed_a)
        index = {uid: i for i, uid in enumerate(fixture["roster_raw_ids"]) if uid}
        gold_norm = fixture["global_feats"][GLOBAL_FEAT_NAMES.index("alpha_rupee_norm")]
        owned_norm = fixture["global_feats"][GLOBAL_FEAT_NAMES.index("owned_unit_count_25_norm")]
        return {
            "sample": sample,
            "fixture": fixture,
            "roster_ctx": roster_ctx,
            "unit_affinity": unit_affinity[0],
            "context_summary": context_summary,
            "roster_index": index,
            "gold_norm": gold_norm,
            "owned_norm": owned_norm,
        }

    def score_teams(self, ctx_cache: dict[str, Any], teams: list[tuple[int, ...]], batch_size: int = 64) -> list[dict[str, Any]]:
        if not teams:
            return []
        sample: BattleSample = ctx_cache["sample"]
        index: dict[int, int] = ctx_cache["roster_index"]
        gold_norm: float = ctx_cache["gold_norm"]
        owned_norm: float = ctx_cache["owned_norm"]
        roster_ctx: np.ndarray = ctx_cache["roster_ctx"]
        context_summary: np.ndarray = ctx_cache["context_summary"]
        results: list[dict[str, Any]] = []
        for start in range(0, len(teams), batch_size):
            chunk = teams[start : start + batch_size]
            rows = []
            for ids in chunk:
                row = team_features(self.catalog, ids, sample.relic_ids, gold_norm, owned_norm)
                row["team_roster_pos"] = [index.get(uid, 0) for uid in row["team_unit_ids_sorted"]]
                rows.append(row)
            n = len(rows)
            feed_b = {
                "roster_ctx": np.broadcast_to(roster_ctx, (n, roster_ctx.shape[1], roster_ctx.shape[2])).copy(),
                "context_summary": np.broadcast_to(context_summary, (n, context_summary.shape[1])).copy(),
                "team_roster_pos": np.asarray([r["team_roster_pos"] for r in rows], dtype=np.int64),
                "team_slot_mask": np.asarray([r["team_slot_mask"] for r in rows], dtype=bool),
                "team_pos_matrix": np.asarray([r["team_pos_matrix"] for r in rows], dtype=np.float32),
                "team_synergy": np.asarray([r["team_synergy"] for r in rows], dtype=np.float32),
            }
            outcome_probs, damage_mean, damage_std, win_rem_time = self.sess_b.run(self.b_outputs, feed_b)
            for j, r in enumerate(rows):
                sorted_ids = tuple(u for u in r["team_unit_ids_sorted"] if u)
                sig = ",".join(map(str, sorted(sorted_ids)))
                p_win = float(outcome_probs[j, 0])
                p_timeout = float(outcome_probs[j, 1])
                p_wipe = float(outcome_probs[j, 2])
                results.append(
                    {
                        "team_unit_ids": list(sorted_ids),
                        "team_sig": sig,
                        "p_win": p_win,
                        "p_timeout": p_timeout,
                        "p_wipe": p_wipe,
                        "damage_mean": float(damage_mean[j, 0]),
                        "damage_std": float(damage_std[j, 0]),
                        "win_rem_time": float(win_rem_time[j, 0]),
                    }
                )
        return results


def _team_sig(ids: list[int] | tuple[int, ...]) -> str:
    return ",".join(map(str, sorted(ids)))


def _seeds_from_affinity(order: list[int], catalog: FeatureCatalog) -> list[tuple[int, ...]]:
    seeds: list[tuple[int, ...]] = []
    size = min(5, len(order))
    seeds.append(tuple(sorted(order[:size])))
    for offset in range(size, len(order) - size + 1, size):
        seeds.append(tuple(sorted(order[offset : offset + size])))
    units = catalog.units
    for talent in range(1, 6):
        same = [u for u in order if u in units and units[u].talent_id == talent]
        if same:
            seeds.append(tuple(sorted((same + [u for u in order if u not in same])[:size])))
    by_width = sorted(order, key=lambda u: (units[u].search_area_width if u in units else 10**9, u))
    front = set(by_width[: max(1, len(by_width) // 3)])
    vanguard = [u for u in order if u in front]
    rear = [u for u in order if u not in front]
    for count in (1, 2):
        seeds.append(tuple(sorted((vanguard[:count] + rear + vanguard[count:])[:size])))
    return seeds


def _swaps(seed: list[int], order: list[int], count: int):
    members = set(seed)
    available = [uid for uid in order if uid not in members]
    for incoming in combinations(available, count):
        for outgoing in combinations(seed, count):
            yield tuple(sorted(members.difference(outgoing).union(incoming)))


def run_onnx_search(
    scorer: OnnxCriticScorer,
    ctx_cache: dict[str, Any],
    *,
    max_candidates: int,
    beam_size: int,
    search_rounds: int,
) -> dict[str, Any]:
    index: dict[int, int] = ctx_cache["roster_index"]
    affinity = ctx_cache["unit_affinity"]
    order = sorted(index, key=lambda uid: (-float(affinity[index[uid]]), uid))
    pool: dict[str, dict[str, Any]] = {}

    def evaluate(candidates, budget: int) -> None:
        pending: dict[str, tuple[int, ...]] = {}
        for ids in candidates:
            sig = _team_sig(ids)
            if sig not in pool and sig not in pending:
                pending[sig] = tuple(sorted(ids))
            if len(pending) >= budget:
                break
        if not pending:
            return
        for row in scorer.score_teams(ctx_cache, list(pending.values()), batch_size=64):
            pool[row["team_sig"]] = row

    evaluate(_seeds_from_affinity(order, scorer.catalog), max_candidates)
    for step in range(search_rounds):
        remaining = max_candidates - len(pool)
        if not pool or remaining <= 0:
            break
        beam = sorted(pool.values(), key=lambda t: (t["p_win"], t["win_rem_time"]), reverse=True)[:beam_size]
        streams = deque(_swaps(t["team_unit_ids"], order, n) for t in beam for n in (1, 2))

        def neighbors():
            while streams:
                stream = streams.popleft()
                cand = next(stream, None)
                if cand is not None:
                    yield cand
                    streams.append(stream)

        before = len(pool)
        evaluate(neighbors(), max(1, remaining // (search_rounds - step)))
        if len(pool) == before:
            break

    ranked = sorted(pool.values(), key=lambda t: (t["p_win"], t["win_rem_time"]), reverse=True)
    return {
        "ranked": ranked,
        "top1": ranked[0],
        "top32_sigs": {r["team_sig"] for r in ranked[:32]},
        "all_sigs": set(pool.keys()),
        "evaluated_count": len(pool),
    }


def build_realistic_contexts(
    catalog: FeatureCatalog,
    profiles: dict[int, RoleProfile],
    supported_units: list[int],
    per_bucket: int,
    seed: int,
) -> list[BattleSample]:
    rng = random.Random(seed)
    supported_set = set(supported_units)
    quests_by_bucket: dict[str, list[QuestEntry]] = defaultdict(list)
    for qid in catalog.sorted_quest_ids():
        q = catalog.quests[qid]
        b = quest_stratum(q)
        if b in TARGET_BUCKETS and q.wave_total_hp > 0 and q.limit_time > 0 and q.enemy_ids:
            quests_by_bucket[b].append(q)

    guilds = sorted(catalog.guilds.values(), key=lambda g: g.guild_id)
    guild_relics = {g.guild_id: g.add_relic_id for g in guilds if g.add_relic_id in catalog.relics}
    guild_only = {g.add_relic_id for g in guilds}
    relic_pool = [
        rid for rid in catalog.sorted_relic_ids()
        if rid not in guild_only and not (40000 < rid < 41000 or 50000 < rid < 51000)
    ]
    mark_relics = {
        m: [rid for rid in relic_pool if catalog.relics[rid].relic_mark_id == m and catalog.relics[rid].relic_mark_count > 0]
        for m in range(1, 6)
    }

    # Meta-weighted unit pool (skewed toward high userScore units)
    meta_weights = [max(1.0, (profiles[uid].user_score - 30.0) ** 2) for uid in supported_units]

    def sample_weighted_unique(k: int) -> list[int]:
        chosen: list[int] = []
        chosen_set: set[int] = set()
        meta_target = int(round(k * 0.75))
        while len(chosen) < meta_target and len(chosen) < len(supported_units):
            pick = rng.choices(supported_units, weights=meta_weights, k=1)[0]
            if pick not in chosen_set:
                chosen_set.add(pick)
                chosen.append(pick)
        remaining = [u for u in supported_units if u not in chosen_set]
        if len(chosen) < k and remaining:
            extra = rng.sample(remaining, min(len(remaining), k - len(chosen)))
            chosen.extend(extra)
        return sorted(chosen)

    contexts: list[BattleSample] = []
    for bucket in TARGET_BUCKETS:
        qlist = quests_by_bucket[bucket]
        for idx in range(per_bucket):
            quest = qlist[idx % len(qlist)]
            if idx % len(qlist) == 0 and idx > 0:
                rng.shuffle(qlist)
            guild = rng.choice(guilds)
            if quest.area <= 2:
                owned_n = rng.randint(14, 24)
                relic_n = rng.randint(6, 10)
            elif quest.area == 3:
                owned_n = rng.randint(20, 34)
                relic_n = rng.randint(11, 18)
            else:
                owned_n = rng.randint(28, 46)
                relic_n = rng.randint(15, 26)

            owned = sample_weighted_unique(owned_n)
            if guild.guild_master_id in supported_set and guild.guild_master_id not in owned:
                owned = sorted(owned[:-1] + [guild.guild_master_id])

            # Coherent mark-clustered relics matching top 1-2 roster talents
            talent_counts = Counter(catalog.units[u].talent_id for u in owned if 1 <= catalog.units[u].talent_id <= 5)
            top_talents = [t for t, _ in talent_counts.most_common(2)] or [1, 2]
            relics: list[int] = []
            if guild.guild_id in guild_relics:
                relics.append(guild_relics[guild.guild_id])
            opt_relic = 40000 + guild.guild_id
            if opt_relic in catalog.relics and rng.random() < 0.5:
                relics.append(opt_relic)
            cluster_budget = max(0, int((relic_n - len(relics)) * 0.65))
            cluster_candidates = [rid for t in top_talents for rid in mark_relics.get(t, ()) if rid not in relics]
            if cluster_candidates and cluster_budget > 0:
                relics.extend(rng.sample(cluster_candidates, min(len(cluster_candidates), cluster_budget)))
            rest_pool = [rid for rid in relic_pool if rid not in relics]
            if len(relics) < relic_n and rest_pool:
                relics.extend(rng.sample(rest_pool, min(len(rest_pool), relic_n - len(relics))))
            relics = sorted(relics)

            gold = rng.randint(1500, 11000)
            roles = Counter(catalog.units[u].role_id for u in owned)
            talents = Counter(catalog.units[u].talent_id for u in owned)
            team_init = sorted(owned[:5], key=lambda u: (catalog.units[u].search_area_width, u))
            contexts.append(
                BattleSample(
                    sample_id=f"diag_{bucket}_{idx:03d}",
                    round_id="diag_recall_vs_scoring",
                    source="sim",
                    db_version=catalog.db_version,
                    quest_id=quest.quest_id,
                    canonical_wave_sig=quest.canonical_wave_sig,
                    bucket=bucket,
                    area=quest.area,
                    difficulty=5,
                    guild_id=guild.guild_id,
                    team_unit_ids=team_init,
                    owned_unit_ids=owned,
                    owned_unit_count=len(owned),
                    owned_role_counts=[roles[i] for i in range(1, 9)],
                    owned_talent_counts=[talents[i] for i in range(1, 6)],
                    relic_ids=relics,
                    mark_stacks=catalog.mark_stacks_for_relics(relics),
                    alpha_rupee=gold,
                    revive_available=any(catalog.relics[r].is_revive for r in relics),
                    context_id=f"ctx_{bucket}_{idx:03d}",
                )
            )
    return contexts


def build_teacher_portfolio(
    sample: BattleSample,
    catalog: FeatureCatalog,
    profiles: dict[int, RoleProfile],
    old_ranked: list[dict[str, Any]],
    part_b_top1: tuple[int, ...],
    rng: random.Random,
    max_portfolio: int = 56,
) -> list[tuple[int, ...]]:
    owned = list(sample.owned_unit_ids)
    candidates: dict[str, tuple[int, ...]] = {}

    def add(team: list[int] | tuple[int, ...]) -> None:
        clean = tuple(sorted(set(team)))
        if len(clean) == 5:
            candidates.setdefault(_team_sig(clean), clean)

    # 1. Old NN top candidates + Part B top1
    for r in old_ranked[:12]:
        add(r["team_unit_ids"])
    add(part_b_top1)

    # 2. Best mono-element 5-unit teams sorted by userScore (and tank+healer balance)
    for talent in range(1, 6):
        pool = [u for u in owned if catalog.units[u].talent_id == talent]
        if len(pool) >= 5:
            by_score = sorted(pool, key=lambda u: profiles[u].user_score, reverse=True)
            add(by_score[:5])
            vanguards = [u for u in by_score if profiles[u].is_vanguard]
            healers = [u for u in by_score if profiles[u].is_healer]
            if vanguards:
                comp = [vanguards[0]]
                if healers and healers[0] not in comp:
                    comp.append(healers[0])
                for u in by_score:
                    if u not in comp:
                        comp.append(u)
                    if len(comp) == 5:
                        break
                add(comp)

    # 3. Top mixed physical / magic teams (1 vanguard + 1 sustain + 3 top DPS)
    all_by_score = sorted(owned, key=lambda u: profiles[u].user_score, reverse=True)
    vanguards_all = [u for u in all_by_score if profiles[u].is_vanguard]
    healers_all = [u for u in all_by_score if profiles[u].is_healer]
    for dmg_type in ("PHYSICAL", "MAGIC"):
        comp = []
        if vanguards_all:
            comp.append(vanguards_all[0])
        if healers_all and healers_all[0] not in comp:
            comp.append(healers_all[0])
        typed = [u for u in all_by_score if profiles[u].damage_type == dmg_type and u not in comp]
        for u in typed + [u for u in all_by_score if u not in comp]:
            if u not in comp:
                comp.append(u)
            if len(comp) == 5:
                break
        add(comp)
    add(all_by_score[:5])

    # 4. Diverse 2-swap and 3-swap core mutations from old_top1 weighted by userScore
    old_top1 = set(old_ranked[0]["team_unit_ids"])
    others = [u for u in all_by_score if u not in old_top1]
    old_list = list(old_top1)
    tries = 0
    while len(candidates) < max_portfolio and tries < 200 and len(others) >= 2:
        tries += 1
        swaps = 2 if tries % 3 != 0 or len(others) < 3 else 3
        out_pick = rng.sample(old_list, swaps)
        top_pool = others[: max(swaps + 4, len(others) // 2)]
        in_pick = rng.sample(top_pool, swaps)
        add((old_top1 - set(out_pick)) | set(in_pick))

    return list(candidates.values())[:max_portfolio]


def simulate_with_retry(
    client: SimClient,
    catalog: FeatureCatalog,
    configs: list[SimulationConfig],
    *,
    batch_size: int = 32,
) -> tuple[list[list[SingleRunResult]], int]:
    results: list[list[SingleRunResult]] = [[] for _ in configs]
    retries = 0
    for start in range(0, len(configs), batch_size):
        chunk = configs[start : start + batch_size]
        try:
            batch_res = client.simulate_batch_single_runs(chunk, catalog=catalog)
            for offset, group in enumerate(batch_res):
                results[start + offset] = group
        except SimulationError:
            # Retry item by item so a cold asset bundle download on one config retries cleanly.
            for offset, cfg in enumerate(chunk):
                for attempt in range(6):
                    try:
                        one, = client.simulate_batch_single_runs([cfg], catalog=catalog)
                        results[start + offset] = one
                        break
                    except SimulationError:
                        retries += 1
                        if attempt == 5:
                            raise
                        time.sleep(0.3)
    return results, retries


def check_unsupported_units(client: SimClient, catalog: FeatureCatalog) -> tuple[list[int], dict[int, str]]:
    probe_quest = next(q for q in catalog.quests.values() if quest_stratum(q) == "normal" and q.wave_total_hp > 0)
    base_four = [uid for uid in catalog.sorted_unit_ids() if uid not in (136001, 136201, 137401)][:4]
    status: dict[int, str] = {}
    excluded: list[int] = []
    for uid in (136001, 136201, 137401):
        if uid not in catalog.units:
            continue
        cfg = SimulationConfig(quest=probe_quest, team_unit_ids=sorted([*base_four, uid]), difficulty=5, runs=1, use_fixed_random_seed=True, random_seed=777)
        ok = False
        err = ""
        for _ in range(4):
            try:
                client.simulate_batch_single_runs([cfg], catalog=catalog)
                ok = True
                break
            except SimulationError as exc:
                err = str(exc)
        status[uid] = "ok" if ok else f"fail: {err}"
        if not ok:
            excluded.append(uid)
    return excluded, status


def warmup_assets(
    client: SimClient,
    catalog: FeatureCatalog,
    contexts: list[BattleSample],
    supported_units: list[int],
) -> dict[str, int]:
    # Touch each distinct quest and each distinct unit appearing across contexts once.
    seen_quests = sorted({c.quest_id for c in contexts})
    seen_units = sorted({u for c in contexts for u in c.owned_unit_ids})
    default_quest = catalog.quests[seen_quests[0]]
    configs: list[SimulationConfig] = []
    for qid in seen_quests:
        configs.append(
            SimulationConfig(quest=catalog.quests[qid], team_unit_ids=supported_units[:5], difficulty=5, runs=1, use_fixed_random_seed=True, random_seed=101)
        )
    for i in range(0, len(seen_units), 5):
        team = seen_units[i : i + 5]
        while len(team) < 5:
            team.append(supported_units[len(team)])
        configs.append(
            SimulationConfig(quest=default_quest, team_unit_ids=sorted(set(team))[:5], difficulty=5, runs=1, use_fixed_random_seed=True, random_seed=102)
        )
    _, retries = simulate_with_retry(client, catalog, configs, batch_size=4)
    return {"warmup_requests": len(configs), "warmup_retries": retries, "unique_quests": len(seen_quests), "unique_units": len(seen_units)}


def summarize_runs(runs: list[SingleRunResult]) -> dict[str, float]:
    n = len(runs)
    wins = sum(1 for r in runs if r.outcome_class == 0)
    timeouts = sum(1 for r in runs if r.outcome_class == 1)
    wipes = sum(1 for r in runs if r.outcome_class == 2)
    dmg = sum(r.damage_ratio for r in runs) / n
    win_times = [r.rem_time_ratio for r in runs if r.outcome_class == 0]
    return {
        "runs": n,
        "win_rate": wins / n,
        "timeout_rate": timeouts / n,
        "wipe_rate": wipes / n,
        "mean_damage_ratio": dmg,
        "mean_win_rem_time": (sum(win_times) / len(win_times)) if win_times else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("models/s4_m2b_r1_seed43"))
    parser.add_argument(
        "--role-decision",
        type=Path,
        default=Path(r"E:\Projects\LimingjieDesktop\desktop\core\src\main\resources\assets\resource-packs\cn-bilibili\labyrinth-role-decision.json"),
    )
    parser.add_argument("--profile", type=Path, default=Path("configs/sim_profile_round1_cn.json"))
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--per-bucket", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--out", type=Path, default=Path(r"D:\Project\LimingjieNN-local\diag\recall_vs_scoring_128.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    catalog = FeatureCatalog.load(args.bundle / "feature_pack.json")
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    client = SimClient(args.url, catalog, profile)
    profiles = load_role_profiles(args.role_decision, catalog)
    scorer = OnnxCriticScorer(args.bundle, catalog)

    excluded_units, unsupported_status = check_unsupported_units(client, catalog)
    supported_units = [u for u in catalog.sorted_unit_ids() if u not in set(excluded_units)]
    print(f"[diag] unsupported_units_check={unsupported_status}, supported={len(supported_units)}")

    contexts = build_realistic_contexts(catalog, profiles, supported_units, args.per_bucket, args.seed)
    warmup_stats = warmup_assets(client, catalog, contexts, supported_units)
    print(f"[diag] warmup={warmup_stats}")

    rng = random.Random(args.seed + 1)
    stage1_seeds = (10001, 10002)
    stage2_seeds = (20001, 20002, 20003, 20004, 20005, 20006)
    stage3_seeds = tuple(30001 + i for i in range(21))

    records: list[dict[str, Any]] = []
    total_sim_runs = 0
    total_retries = 0

    for idx, sample in enumerate(contexts):
        ctx_cache = scorer.encode_context(sample)
        old_384 = run_onnx_search(scorer, ctx_cache, max_candidates=384, beam_size=8, search_rounds=2)
        part_b_48 = run_onnx_search(scorer, ctx_cache, max_candidates=48, beam_size=4, search_rounds=0)

        old_top1 = old_384["top1"]
        part_b_top1 = part_b_48["top1"]
        portfolio = build_teacher_portfolio(
            sample, catalog, profiles, old_384["ranked"], tuple(part_b_top1["team_unit_ids"]), rng, max_portfolio=56
        )

        def sim_cfg(team: tuple[int, ...], seeds: tuple[int, ...]) -> SimulationConfig:
            return SimulationConfig(
                quest=catalog.quests[sample.quest_id],
                team_unit_ids=list(team),
                owned_unit_ids=sample.owned_unit_ids,
                relic_ids=sample.relic_ids,
                alpha_rupee=sample.alpha_rupee,
                difficulty=5,
                runs=len(seeds),
                use_fixed_random_seed=True,
                run_seeds=seeds,
            )

        # Stage 1: 2-seed screen over portfolio
        s1_cfgs = [sim_cfg(t, stage1_seeds) for t in portfolio]
        s1_runs, r1 = simulate_with_retry(client, catalog, s1_cfgs, batch_size=64)
        total_sim_runs += sum(len(g) for g in s1_runs)
        total_retries += r1
        s1_summary = {
            _team_sig(t): {"team": t, **summarize_runs(g)} for t, g in zip(portfolio, s1_runs, strict=True)
        }

        # Stage 2: 6-seed refine top 8 + old_top1
        ranked_s1 = sorted(
            s1_summary.values(),
            key=lambda x: (x["win_rate"], x["mean_damage_ratio"], x["mean_win_rem_time"]),
            reverse=True,
        )
        refine_teams: list[tuple[int, ...]] = [tuple(old_top1["team_unit_ids"])]
        seen_ref = {_team_sig(old_top1["team_unit_ids"])}
        for item in ranked_s1:
            sig = _team_sig(item["team"])
            if sig not in seen_ref:
                seen_ref.add(sig)
                refine_teams.append(item["team"])
            if len(refine_teams) >= 8:
                break
        s2_cfgs = [sim_cfg(t, stage2_seeds) for t in refine_teams]
        s2_runs, r2 = simulate_with_retry(client, catalog, s2_cfgs, batch_size=48)
        total_sim_runs += sum(len(g) for g in s2_runs)
        total_retries += r2
        s2_summary = {
            _team_sig(t): {"team": t, **summarize_runs(g)} for t, g in zip(refine_teams, s2_runs, strict=True)
        }
        ranked_s2 = sorted(
            s2_summary.values(),
            key=lambda x: (x["win_rate"], x["mean_damage_ratio"], x["mean_win_rem_time"]),
            reverse=True,
        )
        teacher_top1_team = ranked_s2[0]["team"]
        best_in_top32_item = next((x for x in ranked_s2 if _team_sig(x["team"]) in old_384["top32_sigs"]), None)
        best_in_384_item = next((x for x in ranked_s2 if _team_sig(x["team"]) in old_384["all_sigs"]), None)

        # Stage 3: 21-seed confirmation on locked finalists
        finalists: list[tuple[int, ...]] = []
        final_sigs: set[str] = set()
        for t in (
            tuple(old_top1["team_unit_ids"]),
            tuple(part_b_top1["team_unit_ids"]),
            teacher_top1_team,
            best_in_top32_item["team"] if best_in_top32_item else teacher_top1_team,
            best_in_384_item["team"] if best_in_384_item else teacher_top1_team,
        ):
            sig = _team_sig(t)
            if sig not in final_sigs:
                final_sigs.add(sig)
                finalists.append(t)

        s3_cfgs = [sim_cfg(t, stage3_seeds) for t in finalists]
        s3_runs, r3 = simulate_with_retry(client, catalog, s3_cfgs, batch_size=42)
        total_sim_runs += sum(len(g) for g in s3_runs)
        total_retries += r3
        s3_summary = {
            _team_sig(t): summarize_runs(g) for t, g in zip(finalists, s3_runs, strict=True)
        }
        teacher_pred = scorer.score_teams(ctx_cache, [teacher_top1_team], batch_size=1)[0]

        old_sig = old_top1["team_sig"]
        pb_sig = part_b_top1["team_sig"]
        teacher_sig = _team_sig(teacher_top1_team)
        top32_sig = _team_sig(best_in_top32_item["team"]) if best_in_top32_item else None
        in384_sig = _team_sig(best_in_384_item["team"]) if best_in_384_item else None

        old_actual = s3_summary[old_sig]["win_rate"]
        teacher_actual = s3_summary[teacher_sig]["win_rate"]
        pb_actual = s3_summary[pb_sig]["win_rate"]
        best_top32_actual = s3_summary[top32_sig]["win_rate"] if top32_sig else 0.0
        best_384_actual = s3_summary[in384_sig]["win_rate"] if in384_sig else 0.0

        solvable = teacher_actual >= 0.70
        if not solvable:
            failure_class = "unsolved_by_teacher"
        elif old_actual >= 0.70 and old_top1["p_win"] >= 0.50:
            failure_class = "solved_and_trusted"
        elif old_actual >= 0.70 and old_top1["p_win"] < 0.50:
            failure_class = "pure_underestimation"
        elif best_384_actual >= 0.70:
            failure_class = "ranking_miss_in_384"
        else:
            failure_class = "recall_miss_not_in_384"

        records.append(
            {
                "context_id": sample.context_id,
                "bucket": sample.bucket,
                "quest_id": sample.quest_id,
                "area": sample.area,
                "owned_count": sample.owned_unit_count,
                "relic_count": len(sample.relic_ids),
                "old_top1": {"sig": old_sig, "pred_p_win": old_top1["p_win"], "actual_21": old_actual, "stats": s3_summary[old_sig]},
                "part_b_48": {"sig": pb_sig, "pred_p_win": part_b_top1["p_win"], "actual_21": pb_actual},
                "teacher_top1": {"sig": teacher_sig, "old_onnx_pred_p_win": teacher_pred["p_win"], "actual_21": teacher_actual, "stats": s3_summary[teacher_sig]},
                "best_in_old_top32_actual": best_top32_actual,
                "best_in_old_384_actual": best_384_actual,
                "teacher_in_old_top32": teacher_sig in old_384["top32_sigs"],
                "teacher_in_old_384": teacher_sig in old_384["all_sigs"],
                "failure_class": failure_class,
                "portfolio_size": len(portfolio),
            }
        )
        if (idx + 1) % 16 == 0 or idx + 1 == len(contexts):
            print(f"[diag] progress {idx + 1}/{len(contexts)} | sims={total_sim_runs} retries={total_retries} elapsed={time.perf_counter() - t0:.1f}s")

    # Aggregate summary
    summary: dict[str, Any] = {}
    for key in (*TARGET_BUCKETS, "overall"):
        rows = records if key == "overall" else [r for r in records if r["bucket"] == key]
        n = len(rows)
        solvable_rows = [r for r in rows if r["teacher_top1"]["actual_21"] >= 0.70]
        ns = len(solvable_rows)
        classes = Counter(r["failure_class"] for r in solvable_rows)
        old_pred = sum(r["old_top1"]["pred_p_win"] for r in rows) / n
        old_act = sum(r["old_top1"]["actual_21"] for r in rows) / n
        tea_pred = sum(r["teacher_top1"]["old_onnx_pred_p_win"] for r in rows) / n
        tea_act = sum(r["teacher_top1"]["actual_21"] for r in rows) / n
        pb_pred = sum(r["part_b_48"]["pred_p_win"] for r in rows) / n
        summary[key] = {
            "contexts": n,
            "old_top1_mean_pred_pwin": old_pred,
            "old_top1_mean_actual_win": old_act,
            "old_top1_signed_bias": old_pred - old_act,
            "old_top1_clear_ge50": sum(1 for r in rows if r["old_top1"]["actual_21"] >= 0.50) / n,
            "old_top1_clear_ge70": sum(1 for r in rows if r["old_top1"]["actual_21"] >= 0.70) / n,
            "teacher_top1_mean_old_pred": tea_pred,
            "teacher_top1_mean_actual_win": tea_act,
            "teacher_signed_bias": tea_pred - tea_act,
            "teacher_clear_ge50": sum(1 for r in rows if r["teacher_top1"]["actual_21"] >= 0.50) / n,
            "teacher_clear_ge70": ns / n,
            "solvable_count": ns,
            "solved_and_trusted": classes["solved_and_trusted"],
            "pure_underestimation": classes["pure_underestimation"],
            "ranking_miss_in_384": classes["ranking_miss_in_384"],
            "recall_miss_not_in_384": classes["recall_miss_not_in_384"],
            "teacher_in_old_top32_rate": (sum(1 for r in solvable_rows if r["teacher_in_old_top32"]) / ns) if ns else 0.0,
            "part_b_48_mean_pred": pb_pred,
            "part_b_48_vs_old_384_gap": pb_pred - old_pred,
            "part_b_48_floor_lt05_rate": sum(1 for r in rows if r["part_b_48"]["pred_p_win"] < 0.05) / n,
        }

    report = {
        "seed": args.seed,
        "per_bucket": args.per_bucket,
        "elapsed_sec": time.perf_counter() - t0,
        "total_sim_runs": total_sim_runs,
        "total_retries": total_retries,
        "unsupported_units_check": unsupported_status,
        "warmup": warmup_stats,
        "summary": summary,
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== DIAGNOSTIC SUMMARY ===")
    print("| Bucket | N | old_pred | old_act | bias | old>=0.7 | tea>=0.7 | Trusted | Underest | RankMiss | RecallMiss | partB_gap | partB<5% |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in (*TARGET_BUCKETS, "overall"):
        s = summary[key]
        print(
            f"| {key} | {s['contexts']} | {s['old_top1_mean_pred_pwin']:.3f} | {s['old_top1_mean_actual_win']:.3f} | "
            f"{s['old_top1_signed_bias']:+.3f} | {s['old_top1_clear_ge70']:.1%} | {s['teacher_clear_ge70']:.1%} | "
            f"{s['solved_and_trusted']} | {s['pure_underestimation']} | {s['ranking_miss_in_384']} | "
            f"{s['recall_miss_not_in_384']} | {s['part_b_48_vs_old_384_gap']:+.3f} | {s['part_b_48_floor_lt05_rate']:.1%} |"
        )
    print(f"Saved: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
