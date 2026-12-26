"""这是基于真实地图回放、官方计分对账与策略敏感性评测的离线沙盒，绝不用于 MBRL 训练。

Load a recorded enter/resume map_list with MapReplayEpisode.from_json. Recorded
observations, calibrated node priors and empirical shelves are separate inputs.
Every input attempt produces exactly one outcome, including rejected opening maps.
"""
from __future__ import annotations

import json
import sqlite3
from bisect import bisect_left
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field, fields, replace
from functools import cache, lru_cache
from math import fsum, gcd, inf
from pathlib import Path
from random import Random
from typing import Protocol

from labyrinth_nn.catalog.schema import FeatureCatalog, ScoreSettings
from labyrinth_nn.data.sample_schema import BattleSample, OUTCOME_WIN
from labyrinth_nn.env.desktop import DesktopAttempt, linked_attempts, opening_balance
from labyrinth_nn.planning.economy import (
    DEFAULT_MACRO_ECONOMY,
    MacroEconomyProfile,
    build_regional_shelf_model,
    macro_total_collections,
)
from labyrinth_nn.planning.marginal_eval import (
    BattleExam, BattlePassEstimator, EVENT_BATTLE_IDS, EvaluatedCandidate, EventBranch,
    EventOption, HeuristicBattlePassEstimator, PlanningState, award_collections, battle_value,
    convolve_official_score_pmf, default_event_tree, estimate_score_ceiling,
    evaluate_event_options, evaluate_relic_choices, evaluate_role_choices, macro_event_tree,
    pass_profile,
)
from labyrinth_nn.planning.route_dp import (
    BlockType, MapNode, NodeOutcomeSpec, RouteGraph, WalletOutcome, _OfficialOutcome,
    battle_flags, build_route_graph, default_node_outcome_specs, evaluate_early_stop,
    node_score_counts, solve_route_dp,
)
from labyrinth_nn.planning.scoring import DEFAULT_SETTINGS, ScoreCounts, base_score, compute_final_score
from labyrinth_nn.planning.shop_dp import (
    DEFAULT_SHELVES, ShopDiscountModel, ShopItem, ShopPlanResult, ShopShelfModel,
    clearance_ladder, gold_to_pts_curve, plan_shop_visit, precompute_shop_curve_table,
    shop_score_distribution, shop_visit_distribution, shop_visit_distribution_with_ids,
)


@dataclass(frozen=True)
class BattleObservation:
    outcome_class: int
    elapsed_sec: float | None = None

    def __post_init__(self):
        if self.outcome_class not in (0, 1, 2) or (self.elapsed_sec is not None and self.elapsed_sec < 0):
            raise ValueError("invalid recorded battle observation")


@dataclass(frozen=True)
class NodeReplayData:
    role_choices: tuple[int, ...] = ()
    relic_choices: tuple[int, ...] = ()
    shop_shelves: tuple[tuple[ShopItem, ...], ...] = ()  # visible shelf, then successive realized refreshes
    refresh_available: bool = True
    event_id: int | None = None
    event_rolls: tuple[float, ...] = ()  # successive observed branch quantiles, in [0, 1)
    battle_results: tuple[BattleObservation, ...] = ()  # first try, then retry
    gold_delta: int | None = None
    exam: BattleExam | None = None
    extra_units: int | None = None
    extra_relics: int | None = None


def _dataclass_kwargs(cls, raw):
    init_fields = {f.name for f in fields(cls) if f.init}
    return {key: value for key, value in raw.items() if key in init_fields}


# LimingjieDesktop canonicalLabyrinthRoleId + labyrinthCharacterIdToUnitId.
_COMBINED_ROLES = {
    1183: 1807, 1184: 1807, 1204: 1808, 1205: 1808, 1206: 1808,
    1217: 1809, 1218: 1809, 1243: 1810, 1244: 1810, 1281: 1811, 1282: 1811,
}


def _desktop_unit_id(value):
    if not isinstance(value, str) or not value.isascii() or not value.isdecimal():
        raise ValueError("invalid initial_character_ids entry")
    role = int(value)
    if role <= 0:
        raise ValueError("invalid initial_character_ids entry")
    return _COMBINED_ROLES.get(role, role) * 100 + 1


def _opening_state(raw):
    initial = _dataclass_kwargs(PlanningState, raw)
    for alias, key in (("initial_character_ids", "owned_unit_ids"), ("initial_relic_ids", "relic_ids")):
        if alias not in raw:
            continue
        ids = raw[alias]
        if not isinstance(ids, list):
            raise ValueError(f"{alias} must be a list")
        if alias == "initial_character_ids":
            ids = frozenset(map(_desktop_unit_id, ids))
        elif any(type(i) is not int for i in ids):
            raise ValueError("invalid initial_relic_ids entry")
        normalize = frozenset if key == "owned_unit_ids" else sorted
        if key in initial and normalize(initial[key]) != normalize(ids):
            raise ValueError(f"conflicting initial_state fields: {key} and {alias}")
        initial.setdefault(key, ids)

    # A null Desktop balance means uncertain or unavailable, not an observed zero.
    gold = raw.get("initial_gold")
    if gold is not None:
        if type(gold) is not int or gold < 0:
            raise ValueError("invalid initial_gold")
        if "gold" in initial and initial["gold"] != gold:
            raise ValueError("conflicting initial_state fields: gold and initial_gold")
        initial["gold"] = gold
    initial["remaining_battles"] = tuple(BattleExam(**_dataclass_kwargs(BattleExam, e))
                                         for e in initial.get("remaining_battles", ()))
    return PlanningState(**initial)


def _item(raw):
    return ShopItem(raw) if isinstance(raw, str) else ShopItem(**_dataclass_kwargs(ShopItem, raw))


def _node_data(raw):
    data = _dataclass_kwargs(NodeReplayData, raw)
    for name in ("role_choices", "relic_choices", "event_rolls"):
        if name in data:
            data[name] = tuple(data[name])
    if "shop_shelves" in data:
        data["shop_shelves"] = tuple(tuple(_item(item) for item in shelf) for shelf in data["shop_shelves"])
    if "battle_results" in data:
        data["battle_results"] = tuple(BattleObservation(r["outcome_class"], r.get("elapsed_sec"))
                                       for r in data["battle_results"])
    if data.get("exam") is not None:
        data["exam"] = BattleExam(**_dataclass_kwargs(BattleExam, data["exam"]))
    return NodeReplayData(**data)


@dataclass(frozen=True)
class MapReplayEpisode:
    """One opening attempt. Initial official counts are authoritative, defaulting to inventory counts."""
    nodes: tuple[MapNode, ...]
    episode_id: str = ""
    difficulty: int = 5
    initial_state: PlanningState = field(default_factory=PlanningState)
    initial_counts: ScoreCounts | None = None
    node_data: Mapping[int, NodeReplayData] = field(default_factory=dict)
    outcome_specs: Mapping[int, NodeOutcomeSpec] = field(default_factory=dict)  # forecasts, not extra score
    battle_samples: tuple[BattleSample, ...] = ()
    shelf_model: ShopShelfModel = DEFAULT_SHELVES
    event_tree: Mapping[int, Sequence[EventOption]] = field(default_factory=dict)
    restart_time_sec: float = 1.0
    max_refreshes: int | None = None
    economy_profile: MacroEconomyProfile | None = None
    guild_bonuses_applied: bool = False
    # Keep missing replay balances distinguishable from explicit zero in the numeric planner.
    initial_gold_known: bool = False
    desktop_attempts: tuple[DesktopAttempt, ...] | None = None
    final_unit_count: int | None = None
    final_relic_count: int | None = None

    def __post_init__(self):
        if not isinstance(self.guild_bonuses_applied, bool):
            raise ValueError("guild_bonuses_applied must be a boolean")

    def recorded_sample(self, block_id, sample_id, round_id, teams, *, event=False) -> BattleSample | None:
        """Resolve a recorded action only, including retry identity and ordered submissions."""
        attempt = DesktopAttempt(block_id, event, sample_id, round_id, tuple(map(tuple, teams)))
        if attempt in (self.desktop_attempts or ()):
            return next(s for s in self.battle_samples if s.sample_id == sample_id)
        return None

    @classmethod
    def from_dict(cls, payload: dict, **overrides) -> MapReplayEpisode:
        data = {**payload, **payload.get("data", {})}
        # Saved Desktop routes contain both a selected path (nodes) and the complete map (allNodes).
        rows = next((data[key] for key in ("map_list", "allNodes", "nodes") if key in data), None)
        if rows is None:
            raise ValueError("recording has no map_list, allNodes or nodes")
        nodes = []
        for r in rows:
            ident = r.get("block_id", r.get("blockId"))
            kind = r.get("block_type", r.get("blockType"))
            quest = int(r.get("quest_id", r.get("questId")) or 0)
            edges = r.get("next_block_id_list", r.get("nextBlockIds", r.get("next_block_ids", ())))
            last = r.get("IsAreaLastPoint", r.get("isAreaLastPoint", r.get("is_area_last_point", False)))
            nodes.append(MapNode(int(ident), int(r["area"]), int(r["column"]), int(r["row"]), int(kind),
                                 quest if quest > 0 else None, tuple(map(int, edges)), last in (True, "true", "1")))
        initial = data.get("initial_state", {})
        attempts = None
        if "allNodes" in data and "ledger_entries" in data and "episode_id" in data:
            attempts = tuple(linked_attempts(data))
            balance = opening_balance(data)
            if balance is not None:
                if initial.get("initial_gold") not in (None, balance):
                    raise ValueError("conflicting Desktop opening and HUD balances")
                initial = {**initial, "initial_gold": balance}
        counts = data.get("initial_counts")
        if counts is not None:
            counts = _dataclass_kwargs(ScoreCounts, counts)
        if counts and isinstance(counts.get("blocks_cleared"), dict):
            counts["blocks_cleared"] = {int(k): v for k, v in counts["blocks_cleared"].items()}
        specs = {}
        for key, value in data.get("outcome_specs", {}).items():
            spec = _dataclass_kwargs(NodeOutcomeSpec, value)
            if isinstance(spec.get("direct_pts_buckets"), dict):
                spec["direct_pts_buckets"] = {int(k): p for k, p in spec["direct_pts_buckets"].items()}
            specs[int(key)] = NodeOutcomeSpec(**spec)
        events = {int(k): tuple(EventOption(o["choice_id"],
                                            tuple(EventBranch(**_dataclass_kwargs(EventBranch, b)) for b in o["branches"]),
                                            o.get("condition_value", 0), o.get("time_sec", 0.0)) for o in opts)
                  for k, opts in data.get("event_tree", {}).items()}
        raw_guild_applied = data.get("guild_bonuses_applied", False)
        if not isinstance(raw_guild_applied, bool):
            raise ValueError("guild_bonuses_applied must be a boolean")
        kwargs = dict(nodes=tuple(nodes), episode_id=str(data.get("episode_id", data.get("enter_id", data.get("enterId", "")))),
                      difficulty=int(data.get("difficulty", initial.get("difficulty", 5))),
                      initial_state=_opening_state(initial), initial_counts=ScoreCounts(**counts) if counts is not None else None,
                      initial_gold_known=initial.get("gold") is not None or initial.get("initial_gold") is not None,
                      desktop_attempts=attempts,
                      final_unit_count=data.get("final_unit_count"),
                      final_relic_count=data.get("final_relic_count"),
                      node_data={int(k): _node_data(v) for k, v in data.get("node_data", {}).items()},
                      outcome_specs=specs, event_tree=events, restart_time_sec=float(data.get("restart_time_sec", 1)),
                      max_refreshes=data.get("max_refreshes"),
                      battle_samples=tuple(BattleSample.from_dict(s) for s in data.get("battle_samples", ())),
                      guild_bonuses_applied=raw_guild_applied)
        if "shelf_model" in data:
            kwargs["shelf_model"] = ShopShelfModel(tuple((p, tuple(_item(it) for it in shelf))
                                                         for p, shelf in data["shelf_model"]))
        return cls(**{**kwargs, **overrides})

    @classmethod
    def from_json(cls, path: str | Path, **overrides) -> MapReplayEpisode:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8-sig")), **overrides)


def load_replays(path: str | Path, **overrides) -> list[MapReplayEpisode]:
    """Read enter/resume JSON, JSONL, or a Desktop database snapshot with its WAL, if any."""
    path = Path(path)
    if path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
        path = path.resolve()
        uri = path.as_uri() + "?mode=ro"
        try:
            wal_size = path.with_name(path.name + "-wal").stat().st_size
        except FileNotFoundError:
            wal_size = 0
        # Immutable reads ignore committed rows that are still in the WAL.
        if wal_size == 0:
            uri += "&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            return [MapReplayEpisode.from_dict(json.loads(row[0]), **overrides)
                    for row in conn.execute("SELECT route_json FROM labyrinth_routes ORDER BY rowid")]
    with path.open(encoding="utf-8-sig") as f:
        if path.suffix.lower() == ".jsonl":
            return [MapReplayEpisode.from_dict(json.loads(line), **overrides) for line in f if line.strip()]
        data = json.load(f)
        return [MapReplayEpisode.from_dict(row, **overrides) for row in (data if isinstance(data, list) else [data])]


@dataclass(frozen=True)
class RouteChoice:
    route: tuple[MapNode, ...]
    retire: bool = False
    reason: str = ""


@lru_cache(maxsize=128)
def _cached_regional_shelf_model(
    profile: MacroEconomyProfile,
    area: int,
    include_choice_imprint: bool,
    include_fixed_relics: bool,
) -> ShopShelfModel:
    spec = profile.shop_spec_for_area(area)
    return build_regional_shelf_model(
        spec,
        include_choice_imprint=include_choice_imprint,
        include_fixed_relics=include_fixed_relics,
    )


@lru_cache(maxsize=128)
def _model_named_ids(model: ShopShelfModel) -> tuple[frozenset[int], frozenset[int]]:
    u_ids: set[int] = set()
    r_ids: set[int] = set()
    for _, shelf in model.shelves:
        for it in shelf:
            if it.is_relic:
                if it.relic_id is not None:
                    r_ids.add(it.relic_id)
            elif it.unit_id is not None:
                u_ids.add(it.unit_id)
    return frozenset(u_ids), frozenset(r_ids)


def _model_has_named_ids(model: ShopShelfModel) -> bool:
    u_ids, r_ids = _model_named_ids(model)
    return bool(u_ids or r_ids)


def _settings_shop_key(settings: ScoreSettings, difficulty: int) -> tuple[int, int, int, tuple[int, ...]]:
    return (
        settings.unit_pts,
        settings.relic_pts,
        settings.score_rates[difficulty],
        tuple(settings.shop_refresh_costs),
    )


def _normalize_pmf_dict(pmf: Mapping[int, float]) -> dict[int, float]:
    total = fsum(pmf.values())
    if total <= 0.0:
        return dict(pmf)
    return {k: min(1.0, max(0.0, p / total)) for k, p in pmf.items()}


def _normalize_visit_rows(rows: Sequence[tuple[int, int, int, float]]) -> tuple[tuple[int, int, int, float], ...]:
    total = fsum(p for _, _, _, p in rows)
    if total <= 0.0:
        return tuple(rows)
    return tuple((u, r, coins, min(1.0, max(0.0, p / total))) for u, r, coins, p in rows)


@lru_cache(maxsize=65536)
def _cached_anonymous_shop_visit_dist(
    wallet: int,
    remaining_shops: int,
    unit_pts: int,
    relic_pts: int,
    score_rate: int,
    refresh_costs: tuple[int, ...],
    difficulty: int,
    discount_model: ShopDiscountModel,
    shelf_model: ShopShelfModel,
    refresh_available: bool,
    max_refreshes: int | None,
    score_remainder: int,
    future_refresh_available: tuple[bool, ...],
    future_max_refreshes: tuple[int, ...],
    future_shelf_models: tuple[ShopShelfModel, ...],
    future_gold_inflows: tuple[int, ...],
    gold_step: int,
) -> tuple[tuple[int, int, int, float], ...]:
    settings = ScoreSettings(
        unit_pts=unit_pts,
        relic_pts=relic_pts,
        score_rates={difficulty: score_rate},
        shop_refresh_costs=list(refresh_costs),
    )
    pmf = shop_visit_distribution(
        wallet,
        remaining_shops,
        settings,
        difficulty,
        discount_model=discount_model,
        shelf_model=shelf_model,
        refresh_available=refresh_available,
        max_refreshes=max_refreshes,
        score_remainder=score_remainder,
        future_refresh_available=future_refresh_available,
        future_max_refreshes=future_max_refreshes,
        future_shelf_models=future_shelf_models,
        future_gold_inflows=future_gold_inflows,
        gold_step=gold_step,
    )
    return _normalize_visit_rows([(u, r, coins, prob) for (u, r, coins), prob in pmf.items()])


@lru_cache(maxsize=65536)
def _cached_anonymous_shop_score_dist(
    eff_gold: int,
    remaining_shops: int,
    unit_pts: int,
    relic_pts: int,
    score_rate: int,
    refresh_costs: tuple[int, ...],
    difficulty: int,
    discount_model: ShopDiscountModel,
    shelf_model: ShopShelfModel,
    max_refreshes: int,
    score_remainder: int,
    future_refresh_available: tuple[bool, ...],
    future_max_refreshes: tuple[int, ...],
    future_shelf_models: tuple[ShopShelfModel, ...],
    tail_gold_inflows: tuple[int, ...],
    gold_step: int,
) -> dict[int, float]:
    settings = ScoreSettings(
        unit_pts=unit_pts,
        relic_pts=relic_pts,
        score_rates={difficulty: score_rate},
        shop_refresh_costs=list(refresh_costs),
    )
    raw = shop_score_distribution(
        eff_gold,
        remaining_shops,
        settings,
        difficulty,
        discount_model=discount_model,
        shelf_model=shelf_model,
        max_refreshes=max_refreshes,
        score_remainder=score_remainder,
        future_refresh_available=future_refresh_available,
        future_max_refreshes=future_max_refreshes,
        future_shelf_models=future_shelf_models,
        future_gold_inflows=tail_gold_inflows,
        gold_step=gold_step,
    )
    return _normalize_pmf_dict(raw)


@lru_cache(maxsize=128)
def _cached_anonymous_shop_curve_table(
    max_gold: int,
    remaining_shops: int,
    unit_pts: int,
    relic_pts: int,
    score_rate: int,
    refresh_costs: tuple[int, ...],
    difficulty: int,
    discount_model: ShopDiscountModel,
    shelf_model: ShopShelfModel,
    max_refreshes: int,
    score_remainder: int,
    future_refresh_available: tuple[bool, ...],
    future_max_refreshes: tuple[int, ...],
    future_shelf_models: tuple[ShopShelfModel, ...],
    future_gold_inflows: tuple[int, ...],
    gold_step: int,
):
    settings = ScoreSettings(
        unit_pts=unit_pts,
        relic_pts=relic_pts,
        score_rates={difficulty: score_rate},
        shop_refresh_costs=list(refresh_costs),
    )
    return precompute_shop_curve_table(
        max_gold,
        remaining_shops,
        settings,
        difficulty,
        gold_step=gold_step,
        discount_model=discount_model,
        shelf_model=shelf_model,
        max_refreshes=max_refreshes,
        score_remainder=score_remainder,
        future_refresh_available=future_refresh_available,
        future_max_refreshes=future_max_refreshes,
        future_shelf_models=future_shelf_models,
        future_gold_inflows=future_gold_inflows,
    )


def _reachable_nodes(graph: RouteGraph, starts: tuple[int, ...]) -> tuple[MapNode, ...]:
    seen = set(starts)
    queue = deque(starts)
    while queue:
        cur = queue.popleft()
        for child in graph.children[cur]:
            if child not in seen:
                seen.add(child)
                queue.append(child)
    return tuple(graph.nodes[i] for i in graph.order if i in seen)


def _node_collection_totals(
    node: MapNode,
    data: NodeReplayData,
    profile: MacroEconomyProfile | None,
) -> tuple[int, int]:
    """Authoritative total (units, relics) granted upon clearing ``node``."""
    structural_u = int(node.block_type == BlockType.LINK)
    structural_r = int(node.block_type == BlockType.RELIC)
    if profile is not None:
        macro_u, macro_r = macro_total_collections(node, profile)
    else:
        macro_u, macro_r = structural_u, structural_r

    if data.extra_units is not None:
        total_u = structural_u + data.extra_units
    else:
        total_u = max(macro_u, int(bool(data.role_choices)))

    if data.extra_relics is not None:
        total_r = structural_r + data.extra_relics
    else:
        total_r = max(macro_r, int(bool(data.relic_choices)))

    if total_u < 0 or total_r < 0:
        raise ValueError(f"negative node collection total on block {node.block_id}")
    return total_u, total_r


def _build_episode_defaults(
    graph: RouteGraph,
    episode: MapReplayEpisode,
    settings: ScoreSettings,
    profile: MacroEconomyProfile | None,
) -> dict[int, NodeOutcomeSpec]:
    bonus_units: dict[int, int] = {}
    bonus_relics: dict[int, int] = {}
    for i, node in graph.nodes.items():
        data = episode.node_data.get(i, NodeReplayData())
        total_u, total_r = _node_collection_totals(node, data, profile)
        if profile is not None:
            base_u, base_r = macro_total_collections(node, profile)
        else:
            base_u = int(node.block_type == BlockType.LINK)
            base_r = int(node.block_type == BlockType.RELIC)
        if total_u != base_u:
            bonus_units[i] = total_u - base_u
        if total_r != base_r:
            bonus_relics[i] = total_r - base_r
    return default_node_outcome_specs(
        graph,
        settings,
        episode.difficulty,
        reward_units=bonus_units or None,
        reward_relics=bonus_relics or None,
        economy_profile=profile,
    )


def _node_shop_refresh_caps(
    ctx: ReplayContext,
    node: MapNode,
    profile: MacroEconomyProfile | None,
) -> tuple[bool, int | None]:
    """Resolve consistent (refresh_available, max_refreshes) from NodeReplayData + RegionalShopSpec."""
    data = ctx.data(node)
    ep_max = ctx.episode.max_refreshes
    if profile is not None:
        spec = profile.shop_spec_for_area(node.area)
        max_ref = spec.max_refreshes if ep_max is None else min(ep_max, spec.max_refreshes)
        allow = bool(data.refresh_available and spec.refresh_available and max_ref > 0)
        return allow, max_ref
    allow = bool(data.refresh_available and (ep_max is None or ep_max > 0))
    return allow, ep_max


def _node_shop_refresh_cap_int(
    ctx: ReplayContext,
    node: MapNode,
    profile: MacroEconomyProfile | None,
) -> int:
    """Resolve exact per-visit integer refresh cap R_i = 0 if disabled else min(R_ep, R_region, |fees|)."""
    allow, cap = _node_shop_refresh_caps(ctx, node, profile)
    if not allow:
        return 0
    fee_cap = len(ctx.settings.shop_refresh_costs)
    return fee_cap if cap is None else min(cap, fee_cap)


def _suffix_forced_named_slots(
    ctx: ReplayContext,
    suffix: Sequence[MapNode],
    profile: MacroEconomyProfile | None,
) -> tuple[tuple[bool, frozenset[int]], ...]:
    """Chronological (is_relic, choice_id_set) for suffix nodes whose named reward slot can duplicate."""
    slots: list[tuple[bool, frozenset[int]]] = []
    for n in suffix:
        if n.block_id in ctx.episode.outcome_specs:
            continue
        data = ctx.data(n)
        if not data.role_choices and not data.relic_choices:
            continue
        total_u, total_r = _node_collection_totals(n, data, profile)
        if total_u > 0 and data.role_choices:
            slots.append((False, frozenset(data.role_choices)))
        if total_r > 0 and data.relic_choices:
            slots.append((True, frozenset(data.relic_choices)))
    return tuple(slots)


def _event_tree_named_ids(
    events: Mapping[int, Sequence[EventOption]],
    root_event_id: int,
) -> tuple[frozenset[int], frozenset[int]]:
    u_ids: set[int] = set()
    r_ids: set[int] = set()
    visited: set[int] = set()
    stack = [root_event_id]
    while stack:
        eid = stack.pop()
        if eid in visited or eid not in events:
            continue
        visited.add(eid)
        for opt in events[eid]:
            for br in opt.branches:
                u_ids.update(br.unit_ids)
                r_ids.update(br.relic_ids)
                if br.next_event_id is not None:
                    stack.append(br.next_event_id)
    return frozenset(u_ids), frozenset(r_ids)


def _max_bipartite_matching(choice_sets: Sequence[frozenset[int]], owned: set[int]) -> int:
    """Maximum distinct unowned IDs selectable across a sequence of reward choice sets."""
    available: list[list[int]] = []
    freq: dict[int, int] = defaultdict(int)
    for cset in choice_sets:
        avail = [x for x in cset if x not in owned]
        if avail:
            available.append(avail)
            for x in avail:
                freq[x] += 1
    if not available:
        return 0
    # Fast-path peel: any slot with a unique unowned ID (freq == 1) is trivially matched.
    matched = 0
    hard: list[list[int]] = []
    for avail in available:
        if any(freq[x] == 1 for x in avail):
            matched += 1
        else:
            hard.append(avail)
    if not hard:
        return matched
    # Kuhn's augmenting-path maximum matching on the remaining overlapping choice slots.
    match_right: dict[int, int] = {}

    def augment(u_idx: int, seen: set[int]) -> bool:
        for v in hard[u_idx]:
            if v in seen:
                continue
            seen.add(v)
            prev = match_right.get(v)
            if prev is None or augment(prev, seen):
                match_right[v] = u_idx
                return True
        return False

    for idx in range(len(hard)):
        if augment(idx, set()):
            matched += 1
    return matched


def _forced_dup_deduction_ticks(
    slots: tuple[tuple[bool, frozenset[int]], ...],
    owned_u: Iterable[int],
    owned_r: Iterable[int],
    unit_ticks: int,
    relic_ticks: int,
) -> int:
    unit_sets = [cset for is_relic, cset in slots if not is_relic]
    relic_sets = [cset for is_relic, cset in slots if is_relic]
    deduct = 0
    if unit_sets:
        u_matched = _max_bipartite_matching(unit_sets, set(owned_u))
        deduct += (len(unit_sets) - u_matched) * unit_ticks
    if relic_sets:
        r_matched = _max_bipartite_matching(relic_sets, set(owned_r))
        deduct += (len(relic_sets) - r_matched) * relic_ticks
    return deduct


@dataclass
class _CachedRoutePlan:
    policy_key: tuple
    plan_signature: tuple
    area: int
    result: object
    ticks: int
    offset: int
    has_wallet: bool
    has_inventory_key: bool
    gold_bucket_size: int
    best_suffix_by_node: dict[int, tuple[MapNode, ...]]
    shop_gold_step: int = 1
    rel_units: frozenset[int] = frozenset()
    rel_relics: frozenset[int] = frozenset()


@dataclass
class ReplayContext:
    episode: MapReplayEpisode
    graph: RouteGraph
    settings: ScoreSettings
    catalog: FeatureCatalog | None
    truth_estimator: BattlePassEstimator
    defaults: dict[int, NodeOutcomeSpec]
    events: dict[int, Sequence[EventOption]]
    economy_profile: MacroEconomyProfile | None = None
    current_shop_node: MapNode | None = None
    current_fixed_bought_mask: int = 0
    current_suffix: tuple[MapNode, ...] = ()
    last_visited_block: int | None = None
    active_shop_gold_step: int | None = None
    _legacy_defaults: dict[int, NodeOutcomeSpec] | None = field(default=None, repr=False, compare=False)
    _route_cache: _CachedRoutePlan | None = field(default=None, repr=False, compare=False)

    def data(self, node):
        return self.episode.node_data.get(node.block_id, NodeReplayData())

    def legacy_defaults(self) -> dict[int, NodeOutcomeSpec]:
        if self._legacy_defaults is None:
            self._legacy_defaults = default_node_outcome_specs(
                self.graph, self.settings, self.episode.difficulty,
            )
        return self._legacy_defaults

    def exam(self, node, state):
        data = self.data(node)
        if data.exam:
            return data.exam
        for exam in self.episode.initial_state.remaining_battles:
            if node.quest_id is not None and node.quest_id == exam.quest_id:
                return exam
        kind = node.block_type
        pts = self.defaults[node.block_id].direct_pts_buckets
        requirement = {BlockType.NORMAL_BATTLE: 1.0, BlockType.EX_BATTLE: 2.5, BlockType.BOSS: 3.5}
        return BattleExam(node.quest_id or node.block_id, pts, requirement.get(kind, 2.5),
                          kind == BlockType.BOSS, self.defaults[node.block_id].expected_time_sec)

    def matching_runs(self, node, state):
        # Desktop attempts describe a particular submitted team. Route-only decisions
        # do not supply a team or retry identity and cannot consume those outcomes.
        if self.episode.desktop_attempts is not None:
            return []
        # A counterfactual inventory must not inherit another roster's observed wins.
        return [run for s in self.episode.battle_samples
                if (s.quest_id == node.quest_id and s.area == node.area and s.difficulty == state.difficulty
                    and frozenset(s.owned_unit_ids) == state.owned_unit_ids and s.owned_unit_count == state.unit_count
                    and sorted(s.relic_ids) == sorted(state.relic_ids) and tuple(s.mark_stacks) == state.mark_stacks
                    and (s.alpha_rupee is None or s.alpha_rupee == state.gold)
                    and s.revive_available == bool(state.revive.remaining_charges))
                for run in s.runs]

    def battle_spec(self, node, state, estimator, *, default_specs: Mapping[int, NodeOutcomeSpec] | None = None,
                    honor_recorded_gold: bool = True):
        i = node.block_id
        if i in self.episode.outcome_specs:
            spec = self.episode.outcome_specs[i]
            if honor_recorded_gold:
                data = self.data(node)
                if data.gold_delta is not None and spec.gold_delta != data.gold_delta:
                    spec = replace(spec, gold_delta=data.gold_delta)
            return spec
        spec = (self.defaults if default_specs is None else default_specs)[i]
        if honor_recorded_gold:
            data = self.data(node)
            if data.gold_delta is not None and spec.gold_delta != data.gold_delta:
                spec = replace(spec, gold_delta=data.gold_delta)
        boss, battle = battle_flags(node, spec)
        if not (battle or boss):
            return spec
        runs = self.matching_runs(node, state)
        if runs:
            # Desktop wall-clock samples still carry outcomes, but no game-time observation.
            wins = [r.elapsed_sec for r in runs if r.outcome_class == OUTCOME_WIN and r.elapsed_sec is not None]
            losses = [r.elapsed_sec for r in runs if r.outcome_class != OUTCOME_WIN and r.elapsed_sec is not None]
            return replace(spec, win_prob=sum(r.outcome_class == OUTCOME_WIN for r in runs) / len(runs),
                           expected_time_sec=fsum(wins) / len(wins) if wins else spec.expected_time_sec,
                           fail_time_sec=fsum(losses) / len(losses) if losses else spec.expected_time_sec)
        return replace(spec, win_prob=estimator.estimate(state, self.exam(node, state)).mean_prob)

    def future_nonshop_points(self, suffix, *, default_specs: Mapping[int, NodeOutcomeSpec] | None = None):
        """Conditional score PMF on the selected suffix; reserve all future shop payouts for f_shop."""
        defaults = self.defaults if default_specs is None else default_specs
        pmf = {0: 1.0}
        for node in suffix:
            spec = self.episode.outcome_specs.get(node.block_id, defaults[node.block_id])
            if node.block_type in (BlockType.SHOP, BlockType.EVENT):
                spec = defaults[node.block_id]
            raw = spec.direct_pts_buckets
            rewards = {raw: 1.0} if isinstance(raw, int) else raw
            combined = defaultdict(float)
            for a, p in pmf.items():
                for b, q in rewards.items():
                    combined[a + b] += p * q
            pmf = combined
        return pmf

    def future_nonshop_ticks(self, suffix, *, default_specs: Mapping[int, NodeOutcomeSpec] | None = None):
        """Exact hundredths score PMF on the selected suffix, preserving _OfficialOutcome.remainder."""
        defaults = self.defaults if default_specs is None else default_specs
        specs = []
        for node in suffix:
            spec = self.episode.outcome_specs.get(node.block_id, defaults[node.block_id])
            if node.block_type in (BlockType.SHOP, BlockType.EVENT):
                spec = defaults[node.block_id]
            specs.append(spec)
        return convolve_official_score_pmf(specs)

    def inventory_horizon(self, state, suffix):
        exams = tuple(self.exam(n, state) for n in suffix if any(battle_flags(
            n, self.episode.outcome_specs.get(n.block_id, self.defaults[n.block_id]))))
        caps = tuple(
            _node_shop_refresh_cap_int(self, n, self.economy_profile)
            for n in suffix
            if n.block_type == BlockType.SHOP
        )
        flags = tuple(c > 0 for c in caps)
        return replace(
            state,
            remaining_battles=exams,
            remaining_shops=len(flags),
            future_refresh_available=flags,
            future_max_refreshes=caps,
        )


class ReplayPolicy(Protocol):
    def choose_route(self, ctx: ReplayContext, state: PlanningState, starts: tuple[int, ...]) -> RouteChoice: ...
    def choose_reward(self, ctx: ReplayContext, state: PlanningState, choices: Sequence[int], relic: bool) -> int: ...
    def choose_shop(self, ctx: ReplayContext, state: PlanningState, shelf: tuple[ShopItem, ...],
                    refresh_count: int, allow: bool) -> ShopPlanResult: ...
    def choose_event(self, ctx: ReplayContext, state: PlanningState, event: int,
                     suffix: Sequence[MapNode]) -> EvaluatedCandidate | None: ...


@dataclass
class PathBReplayPolicy:
    target_score: int = 0
    lambda_rate: float = 0.0
    estimator: BattlePassEstimator = field(default_factory=HeuristicBattlePassEstimator)
    deduct_condition_principal: bool = True
    economy_profile: MacroEconomyProfile | None = None
    gold_bucket_size: int = 1
    shop_gold_step: int = 1
    use_regional_shops: bool = False
    use_score_ceiling_gate: bool = False

    def __post_init__(self):
        if isinstance(self.gold_bucket_size, bool) or not isinstance(self.gold_bucket_size, int) or self.gold_bucket_size < 1:
            raise ValueError("gold_bucket_size must be an integer >= 1")
        if isinstance(self.shop_gold_step, bool) or not isinstance(self.shop_gold_step, int) or self.shop_gold_step < 1:
            raise ValueError("shop_gold_step must be an integer >= 1")

    def _is_legacy_on_macro(self, ctx: ReplayContext) -> bool:
        return (
            self.economy_profile is None
            and not self.use_regional_shops
            and ctx.economy_profile is not None
        )

    def _planning_defaults(self, ctx: ReplayContext, state: PlanningState) -> Mapping[int, NodeOutcomeSpec]:
        if self._is_legacy_on_macro(ctx):
            return ctx.legacy_defaults()
        if self.economy_profile is not None and self.economy_profile != ctx.economy_profile:
            return default_node_outcome_specs(
                ctx.graph, ctx.settings, state.difficulty, economy_profile=self.economy_profile,
            )
        return ctx.defaults

    def _planning_specs(self, ctx: ReplayContext, state: PlanningState) -> dict[int, NodeOutcomeSpec]:
        legacy_mode = self._is_legacy_on_macro(ctx)
        defaults = self._planning_defaults(ctx, state)
        honor_gold = not legacy_mode
        return {
            i: ctx.battle_spec(n, state, self.estimator, default_specs=defaults, honor_recorded_gold=honor_gold)
            for i, n in ctx.graph.nodes.items()
        }

    def _regional_model(self, ctx: ReplayContext, area: int, *, include_fixed_relics: bool) -> ShopShelfModel:
        if self.use_regional_shops and self.economy_profile is not None:
            return _cached_regional_shelf_model(self.economy_profile, area, True, include_fixed_relics)
        return ctx.episode.shelf_model

    def _shop_refresh_profile(self, ctx: ReplayContext) -> MacroEconomyProfile | None:
        if self.use_regional_shops and self.economy_profile is not None:
            return self.economy_profile
        return ctx.economy_profile

    def _shop_max_refreshes(self, ctx: ReplayContext, area: int) -> int | None:
        ep_max = ctx.episode.max_refreshes
        prof = self._shop_refresh_profile(ctx)
        if prof is not None:
            spec_max = prof.shop_spec_for_area(area).max_refreshes
            return spec_max if ep_max is None else min(ep_max, spec_max)
        return ep_max

    def _valuation_max_refreshes(
        self,
        ctx: ReplayContext,
        state: PlanningState,
        suffix: Sequence[MapNode] | None = None,
    ) -> int:
        if suffix is not None:
            prof = self._shop_refresh_profile(ctx)
            active_caps: list[int | None] = []
            for n in suffix:
                if n.block_type == BlockType.SHOP:
                    allow_n, cap_n = _node_shop_refresh_caps(ctx, n, prof)
                    if allow_n:
                        active_caps.append(cap_n)
            if not active_caps:
                return 0
            if any(c is None for c in active_caps):
                return len(ctx.settings.shop_refresh_costs)
            return max(c for c in active_caps if c is not None)
        if state.remaining_shops <= 0 or (state.future_refresh_available and not any(state.future_refresh_available)):
            return 0
        if ctx.episode.max_refreshes is not None:
            return min(ctx.episode.max_refreshes, state.shop_max_refreshes) if state.shop_max_refreshes else ctx.episode.max_refreshes
        return state.shop_max_refreshes

    def _future_shop_plan(
        self,
        ctx: ReplayContext,
        suffix: Sequence[MapNode],
        specs: Mapping[int, NodeOutcomeSpec] | None = None,
    ) -> tuple[tuple[ShopShelfModel, ...], tuple[int, ...]]:
        if not (self.use_regional_shops and self.economy_profile is not None):
            return (), ()
        models: list[ShopShelfModel] = []
        inflows: list[int] = []
        pending_gold = 0
        for n in suffix:
            if n.block_type == BlockType.SHOP:
                area_spec = self.economy_profile.shop_spec_for_area(n.area)
                models.append(
                    self._regional_model(ctx, n.area, include_fixed_relics=(area_spec.fixed_relic_slots > 0))
                )
                inflows.append(pending_gold)
                pending_gold = 0
            else:
                if specs is not None and n.block_id in specs:
                    g = specs[n.block_id].gold_delta
                else:
                    data = ctx.data(n)
                    base_spec = ctx.episode.outcome_specs.get(n.block_id, ctx.defaults[n.block_id])
                    g = data.gold_delta if data.gold_delta is not None else base_spec.gold_delta
                if g > 0:
                    pending_gold += g
        return tuple(models), tuple(inflows)

    def _enrich_horizon_state(
        self,
        ctx: ReplayContext,
        state: PlanningState,
        suffix: Sequence[MapNode],
        specs: Mapping[int, NodeOutcomeSpec] | None = None,
        *,
        shop_gold_step_override: int | None = None,
    ) -> PlanningState:
        step = self.shop_gold_step if shop_gold_step_override is None else shop_gold_step_override
        prof = self._shop_refresh_profile(ctx)
        f_caps = tuple(
            _node_shop_refresh_cap_int(ctx, n, prof)
            for n in suffix
            if n.block_type == BlockType.SHOP
        )
        flags = tuple(c > 0 for c in f_caps)
        max_ref = max(f_caps, default=0)
        if not (self.use_regional_shops and self.economy_profile is not None):
            if (
                state.shop_max_refreshes == max_ref
                and state.shop_gold_step == step
                and state.future_refresh_available == flags
                and state.future_max_refreshes == f_caps
            ):
                return state
            return replace(
                state,
                future_refresh_available=flags,
                future_max_refreshes=f_caps,
                shop_max_refreshes=max_ref,
                shop_gold_step=step,
            )
        f_models, f_inflows = self._future_shop_plan(ctx, suffix, specs)
        return replace(
            state,
            future_refresh_available=flags,
            future_max_refreshes=f_caps,
            future_shop_models=f_models,
            future_gold_inflows=f_inflows,
            shop_gold_step=step,
            shop_max_refreshes=max_ref,
        )

    def _fast_shop_curve(self, ctx: ReplayContext, state: PlanningState, shelf_model: ShopShelfModel):
        step = state.shop_gold_step
        if (
            step <= 1
            or state.remaining_shops <= 0
            or _model_has_named_ids(shelf_model)
            or any(_model_has_named_ids(m) for m in state.future_shop_models)
        ):
            return None
        u_pts, r_pts, rate, fees = _settings_shop_key(ctx.settings, state.difficulty)
        # Factor out inflow_0: curve(gold; I_0, I_1, ...) == curve(gold + I_0; 0, I_1, ...).
        inflow_0 = state.future_gold_inflows[0] if state.future_gold_inflows else 0
        tail_inflows = (0, *state.future_gold_inflows[1:]) if state.future_gold_inflows else ()
        max_gold = ((max(30000, state.gold + inflow_0 + 10000) + 19999) // 20000) * 20000
        max_gold = ((max_gold + step - 1) // step) * step
        max_ref = self._valuation_max_refreshes(ctx, state)
        table = _cached_anonymous_shop_curve_table(
            max_gold,
            state.remaining_shops,
            u_pts,
            r_pts,
            rate,
            fees,
            state.difficulty,
            state.discount,
            shelf_model,
            max_ref,
            state.score_remainder,
            state.future_refresh_available,
            state.future_max_refreshes,
            state.future_shop_models,
            tail_inflows,
            step,
        )

        def curve(s: PlanningState) -> float:
            eff_gold = s.gold + inflow_0
            if s.discount == state.discount and s.score_remainder == state.score_remainder and eff_gold <= max_gold:
                return table.lookup(eff_gold)
            u2, r2, rate2, fees2 = _settings_shop_key(ctx.settings, s.difficulty)
            mg = ((max(max_gold, eff_gold) + 19999) // 20000) * 20000
            mg = ((mg + step - 1) // step) * step
            return _cached_anonymous_shop_curve_table(
                mg,
                s.remaining_shops,
                u2,
                r2,
                rate2,
                fees2,
                s.difficulty,
                s.discount,
                shelf_model,
                max_ref,
                s.score_remainder,
                s.future_refresh_available,
                s.future_max_refreshes,
                s.future_shop_models,
                tail_inflows,
                step,
            ).lookup(eff_gold)

        return curve

    def _fast_shop_distribution_fn(self, ctx: ReplayContext, state: PlanningState, shelf_model: ShopShelfModel):
        step = state.shop_gold_step
        if (
            step <= 1
            or _model_has_named_ids(shelf_model)
            or any(_model_has_named_ids(m) for m in state.future_shop_models)
        ):
            return None
        inflow_0 = state.future_gold_inflows[0] if state.future_gold_inflows else 0
        tail_inflows = (0, *state.future_gold_inflows[1:]) if state.future_gold_inflows else ()
        max_ref = self._valuation_max_refreshes(ctx, state)

        def dist_fn(s: PlanningState) -> dict[int, float]:
            if s.remaining_shops <= 0:
                return {0: 1.0}
            u_pts, r_pts, rate, fees = _settings_shop_key(ctx.settings, s.difficulty)
            eff_gold = ((s.gold + inflow_0) // step) * step
            return _cached_anonymous_shop_score_dist(
                eff_gold,
                s.remaining_shops,
                u_pts,
                r_pts,
                rate,
                fees,
                s.difficulty,
                s.discount,
                shelf_model,
                max_ref,
                s.score_remainder,
                s.future_refresh_available,
                s.future_max_refreshes,
                s.future_shop_models,
                tail_inflows,
                step,
            )

        return dist_fn

    def retention_value(self, state):
        if state.remaining_battles and any(r in (50003, 50009) for r in state.relic_ids):
            v0 = battle_value(replace(state, gold=0), self.estimator)
            v_cap = battle_value(replace(state, gold=10000), self.estimator)
            if v_cap - v0 <= 1e-6:
                return None
            est = self.estimator
            # Coins above 10000 saturate gold-scaling relics (50003/50009); memoize clamped coins.
            @lru_cache(maxsize=512)
            def _eval(clamped_coins: int) -> float:
                return battle_value(replace(state, gold=clamped_coins), est)

            def _retention(coins: int) -> float:
                return _eval(10000 if coins >= 10000 else coins)

            return _retention
        return None

    def _scan_relevant_identities(
        self,
        ctx: ReplayContext,
        use_macro_shops: bool,
        state: PlanningState | None = None,
    ) -> tuple[frozenset[int], frozenset[int], frozenset[int]]:
        """Collect unowned cross-node IDs (`rel_units`, `rel_relics`) and single-node 50002 blockers.

        - `rel_units`: unowned unit_ids appearing on >= 2 nodes (need cross-node dedup in `inv_key`).
        - `rel_relics`: unowned relic_ids appearing on >= 2 nodes, OR `40003` on a node that can reach
          a downstream SHOP (or is a refreshable SHOP).
        - `single_revive_nodes`: nodes offering unowned `50002` when `not state.revive.has_relic`
          and `50002` only appears on 1 node — `route_dp`'s `charge` bit already tracks the revive
          via `WalletOutcome.revive_granted=True` without doubling `inv_key`.
        """
        owned_u = state.owned_unit_ids if state is not None else frozenset()
        owned_r = set(state.relic_ids) if state is not None else set()
        has_revive = state.revive.has_relic if state is not None else False
        eff_profile = self.economy_profile if not self._is_legacy_on_macro(ctx) else None
        eff_shop_prof = self._shop_refresh_profile(ctx)

        # Compute whether each node has a strictly downstream reachable SHOP.
        has_shop_below: dict[int, bool] = {}
        for i in reversed(ctx.graph.order):
            has_shop_below[i] = any(
                ctx.graph.nodes[c].block_type == BlockType.SHOP or has_shop_below[c]
                for c in ctx.graph.children[i]
            )

        unit_sources: dict[int, set[tuple[int, str]]] = defaultdict(set)
        relic_sources: dict[int, set[tuple[int, str]]] = defaultdict(set)

        for n in ctx.graph.nodes.values():
            i = n.block_id
            if i in ctx.episode.outcome_specs:
                continue
            data = ctx.data(n)
            total_u, total_r = _node_collection_totals(n, data, eff_profile)
            if total_u > 0 and data.role_choices:
                for u in data.role_choices:
                    unit_sources[u].add((i, "reward"))
            if total_r > 0 and data.relic_choices:
                for r in data.relic_choices:
                    relic_sources[r].add((i, "reward"))
            if n.block_type == BlockType.SHOP:
                if use_macro_shops and self.economy_profile is not None:
                    area_spec = self.economy_profile.shop_spec_for_area(n.area)
                    model = self._regional_model(ctx, n.area, include_fixed_relics=(area_spec.fixed_relic_slots > 0))
                else:
                    model = ctx.episode.shelf_model
                u_ids, r_ids = _model_named_ids(model)
                for u in u_ids:
                    unit_sources[u].add((i, "shop"))
                for r in r_ids:
                    relic_sources[r].add((i, "shop"))
            elif n.block_type == BlockType.EVENT:
                root_eid = data.event_id or n.quest_id
                if root_eid in ctx.events:
                    ev_u, ev_r = _event_tree_named_ids(ctx.events, root_eid)
                    for u in ev_u:
                        unit_sources[u].add((i, "event"))
                    for r in ev_r:
                        relic_sources[r].add((i, "event"))

        def _40003_affects_shop(sources_40003: set[tuple[int, str]]) -> bool:
            for nid, src in sources_40003:
                if has_shop_below.get(nid, False):
                    return True
                node = ctx.graph.nodes[nid]
                if node.block_type == BlockType.SHOP:
                    if src == "reward" or _node_shop_refresh_caps(ctx, node, eff_shop_prof)[0]:
                        return True
            return False

        rel_u = frozenset(u for u, srcs in unit_sources.items() if u not in owned_u and len(srcs) >= 2)
        rel_r_set = {
            r
            for r, srcs in relic_sources.items()
            if r not in owned_r and (len(srcs) >= 2 or (r == 40003 and _40003_affects_shop(srcs)))
        }
        single_revive_nodes = (
            frozenset(nid for nid, _ in relic_sources[50002])
            if (not has_revive and 50002 not in owned_r and 50002 in relic_sources and 50002 not in rel_r_set)
            else frozenset()
        )
        return rel_u, frozenset(rel_r_set), single_revive_nodes

    def _relevant_named_ids(
        self,
        ctx: ReplayContext,
        use_macro_shops: bool,
        state: PlanningState | None = None,
    ) -> tuple[frozenset[int], frozenset[int]]:
        rel_u, rel_r, _ = self._scan_relevant_identities(ctx, use_macro_shops, state)
        return rel_u, rel_r

    def _build_wallet_model_full(self, ctx, state, specs, *, shop_gold_step_override: int | None = None):
        # Use one feasible suffix to supply exposure weights and future shop schedules
        # to local purchase/event policies. Bellman still compares every actual successor.
        suffixes, forecast = {}, {}
        for i in reversed(ctx.graph.order):
            children = ctx.graph.children[i]
            child = max(children, key=forecast.__getitem__) if children else None
            suffix = (ctx.graph.nodes[child], *suffixes[child]) if child is not None else ()
            suffixes[i] = suffix
            spec = specs[i]
            raw = spec.direct_pts_buckets
            gain = raw if isinstance(raw, int) else fsum(k * p for k, p in raw.items())
            forecast[i] = spec.win_prob * (gain + (forecast[child] if child is not None else 0))

        u_pts, r_pts, rate, fees = _settings_shop_key(ctx.settings, state.difficulty)
        use_macro_shops = self.use_regional_shops and self.economy_profile is not None
        step = self.shop_gold_step if shop_gold_step_override is None else shop_gold_step_override
        rel_units, rel_relics, single_revive_nodes = self._scan_relevant_identities(ctx, use_macro_shops, state)
        track_inv = bool(rel_units or rel_relics)
        initial_inv_key = (
            (frozenset(state.owned_unit_ids & rel_units), frozenset(set(state.relic_ids) & rel_relics))
            if track_inv
            else None
        )
        base_other_units = state.owned_unit_ids - rel_units
        base_other_relics = tuple(r for r in state.relic_ids if r not in rel_relics)

        # Defer named choice slots that affect cross-node/same-node inventory, single-node 50002
        # revive, or forced duplicates out of dp_specs so WalletOutcome resolves them BEFORE
        # SHOP checkout or EVENT expansion (mirroring run_episode execution order).
        eff_coll_profile = self.economy_profile if not self._is_legacy_on_macro(ctx) else None
        deferred_choices: dict[int, tuple[bool, bool]] = {}
        dp_specs: dict[int, NodeOutcomeSpec] = dict(specs)
        for i, n in ctx.graph.nodes.items():
            if i in ctx.episode.outcome_specs:
                continue
            data = ctx.data(n)
            if not data.role_choices and not data.relic_choices:
                continue
            total_u, total_r = _node_collection_totals(n, data, eff_coll_profile)
            defer_u = bool(
                total_u > 0
                and data.role_choices
                and (
                    any(u in rel_units for u in data.role_choices)
                    or all(u in state.owned_unit_ids for u in data.role_choices)
                )
            )
            defer_r = bool(
                total_r > 0
                and data.relic_choices
                and (
                    i in single_revive_nodes
                    or any(r in rel_relics for r in data.relic_choices)
                    or all(r in state.relic_ids for r in data.relic_choices)
                )
            )
            if defer_u or defer_r:
                spec_i = dp_specs[i]
                defer_base = int(defer_u) * ctx.settings.unit_pts + int(defer_r) * ctx.settings.relic_pts
                if isinstance(spec_i, _OfficialOutcome) and isinstance(spec_i.direct_pts_buckets, int):
                    orig_ticks = spec_i.direct_pts_buckets * 100 + spec_i.remainder
                    new_ticks = orig_ticks - defer_base * rate
                    if new_ticks >= 0:
                        new_pts, new_rem = divmod(new_ticks, 100)
                        dp_specs[i] = replace(spec_i, direct_pts_buckets=new_pts, remainder=new_rem)
                        deferred_choices[i] = (defer_u, defer_r)

        @cache
        def horizon(i):
            h = ctx.inventory_horizon(state, suffixes[i])
            return self._enrich_horizon_state(ctx, h, suffixes[i], dp_specs, shop_gold_step_override=step)

        def _state_with_inv(s: PlanningState, inv_key):
            if inv_key is None:
                return s
            inv_u, inv_r = inv_key
            return replace(
                s,
                owned_unit_ids=base_other_units | inv_u,
                relic_ids=base_other_relics + tuple(sorted(inv_r)),
            )

        def _state_for_charge(s_inv: PlanningState, charge: bool) -> PlanningState:
            if charge and not s_inv.revive.has_relic:
                # Single-occurrence 50002 activated revive earlier without an inv_key bit;
                # reflect active revive for battle survival forecasts while preserving relic_count.
                return replace(
                    s_inv,
                    relic_ids=(*s_inv.relic_ids, 50002),
                    unidentified_relics=max(0, s_inv.unidentified_relics - 1),
                    revive_used_count=0,
                )
            return replace(
                s_inv,
                revive_used_count=int(s_inv.revive.has_relic and not charge) or state.revive_used_count,
            )

        @cache
        def shop_retention(i, inv_key=None):
            s = _state_with_inv(horizon(i), inv_key)
            if use_macro_shops:
                if s.remaining_shops > 0:
                    return None
                node_area = ctx.graph.nodes[i].area
                cur_area = ctx.graph.nodes[ctx.last_visited_block].area if ctx.last_visited_block is not None else 1
                if node_area > cur_area:
                    projected_extra = (node_area - cur_area) * 8
                    s = replace(s, unidentified_units=s.unidentified_units + projected_extra)
            return self.retention_value(s)

        @cache
        def checkout(i, wallet, remainder, inv_key=None):
            s = _state_with_inv(horizon(i), inv_key)
            node = ctx.graph.nodes[i]
            eff_shop_prof = self._shop_refresh_profile(ctx)
            node_cap = _node_shop_refresh_cap_int(ctx, node, eff_shop_prof)
            allow = node_cap > 0
            max_ref = node_cap
            if use_macro_shops:
                area_spec = self.economy_profile.shop_spec_for_area(node.area)
                shelf_model = self._regional_model(
                    ctx, node.area, include_fixed_relics=(area_spec.fixed_relic_slots > 0)
                )
            else:
                shelf_model = ctx.episode.shelf_model
            ret = shop_retention(i, inv_key)
            models_anonymous = (
                not _model_has_named_ids(shelf_model)
                and not any(_model_has_named_ids(m) for m in s.future_shop_models)
            )
            # future_gold_inflows is passed ONLY as internal continuation lookahead for shop_dp;
            # shop_visit_distribution returns ONLY current-visit exit coins (zero double-counting).
            if ret is None and models_anonymous:
                rows = _cached_anonymous_shop_visit_dist(
                    wallet,
                    1 + s.remaining_shops,
                    u_pts,
                    r_pts,
                    rate,
                    fees,
                    s.difficulty,
                    s.discount,
                    shelf_model,
                    allow,
                    max_ref,
                    remainder,
                    s.future_refresh_available,
                    s.future_max_refreshes,
                    s.future_shop_models,
                    s.future_gold_inflows,
                    step,
                )
                return tuple(
                    WalletOutcome(
                        u * ctx.settings.unit_pts + r * ctx.settings.relic_pts,
                        coins,
                        p,
                        inventory_key=inv_key,
                    )
                    for u, r, coins, p in rows
                )
            if track_inv or i in single_revive_nodes:
                inv_u, inv_r = inv_key if inv_key is not None else (frozenset(), frozenset())
                pmf_ids = shop_visit_distribution_with_ids(
                    wallet,
                    1 + s.remaining_shops,
                    ctx.settings,
                    s.difficulty,
                    discount_model=s.discount,
                    shelf_model=shelf_model,
                    max_refreshes=max_ref,
                    refresh_available=allow,
                    owned_unit_ids=s.owned_unit_ids,
                    owned_relic_ids=s.relic_ids,
                    score_remainder=remainder,
                    coin_retention_value_fn=ret,
                    future_refresh_available=s.future_refresh_available,
                    future_max_refreshes=s.future_max_refreshes,
                    future_shelf_models=s.future_shop_models,
                    future_gold_inflows=s.future_gold_inflows,
                    gold_step=step,
                )
                tot = fsum(pmf_ids.values()) or 1.0
                return tuple(
                    WalletOutcome(
                        u * ctx.settings.unit_pts + r * ctx.settings.relic_pts,
                        coins,
                        min(1.0, max(0.0, p / tot)),
                        inventory_key=(inv_u | (acq_u & rel_units), inv_r | (acq_r & rel_relics)) if track_inv else None,
                        revive_granted=bool(50002 in acq_r and 50002 not in inv_r and not state.revive.has_relic),
                    )
                    for (u, r, coins, acq_u, acq_r), p in pmf_ids.items()
                )
            pmf = shop_visit_distribution(
                wallet,
                1 + s.remaining_shops,
                ctx.settings,
                s.difficulty,
                discount_model=s.discount,
                shelf_model=shelf_model,
                max_refreshes=max_ref,
                refresh_available=allow,
                owned_unit_ids=s.owned_unit_ids,
                owned_relic_ids=s.relic_ids,
                score_remainder=remainder,
                coin_retention_value_fn=ret,
                future_refresh_available=s.future_refresh_available,
                future_max_refreshes=s.future_max_refreshes,
                future_shelf_models=s.future_shop_models,
                future_gold_inflows=s.future_gold_inflows,
                gold_step=step,
            )
            tot = fsum(pmf.values()) or 1.0
            return tuple(
                WalletOutcome(u * ctx.settings.unit_pts + r * ctx.settings.relic_pts, coins, min(1.0, max(0.0, p / tot)))
                for (u, r, coins), p in pmf.items()
            )

        @cache
        def _reward_resolution_cached(i, eff_wallet, eff_rem, charge, inv_key=None):
            defer_u, defer_r = deferred_choices[i]
            node = ctx.graph.nodes[i]
            data = ctx.data(node)
            s_inv = _state_for_charge(_state_with_inv(horizon(i), inv_key), charge)
            s_cur = replace(s_inv, gold=eff_wallet, score_remainder=eff_rem)
            inv_u, inv_r = inv_key if inv_key is not None else (frozenset(), frozenset())
            extra_base = 0
            revive_g = False
            if defer_u:
                chosen_u = (
                    data.role_choices[0]
                    if len(data.role_choices) == 1
                    else self._choose_reward_with_suffix(ctx, s_cur, data.role_choices, False, suffixes[i], shop_gold_step_override=step)
                )
                if chosen_u not in s_cur.owned_unit_ids:
                    extra_base += ctx.settings.unit_pts
                    if track_inv and chosen_u in rel_units:
                        inv_u = inv_u | {chosen_u}
                    s_cur = award_collections(s_cur, ctx.settings, unit_ids=(chosen_u,))
            if defer_r:
                chosen_r = (
                    data.relic_choices[0]
                    if len(data.relic_choices) == 1
                    else self._choose_reward_with_suffix(ctx, s_cur, data.relic_choices, True, suffixes[i], shop_gold_step_override=step)
                )
                if chosen_r not in s_cur.relic_ids:
                    extra_base += ctx.settings.relic_pts
                    if chosen_r == 50002 and not s_cur.revive.has_relic:
                        revive_g = True
                    if track_inv and chosen_r in rel_relics:
                        inv_r = inv_r | {chosen_r}
            next_inv = (inv_u, inv_r) if track_inv else None
            return extra_base, next_inv, revive_g

        def reward_resolution(i, wallet, remainder, charge, inv_key=None):
            data = ctx.data(ctx.graph.nodes[i])
            has_gold_sensitive = any(r in (40003, 50003, 50009) for r in data.relic_choices) or any(
                r in (50003, 50009) for r in state.relic_ids
            )
            if not has_gold_sensitive and (rate * ctx.settings.unit_pts) % 100 == 0 and (rate * ctx.settings.relic_pts) % 100 == 0:
                return _reward_resolution_cached(i, 0, 0, charge, inv_key)
            return _reward_resolution_cached(i, wallet, remainder, charge, inv_key)

        @cache
        def suffix_nonshop_ticks(i):
            return ctx.future_nonshop_ticks(suffixes[i], default_specs=specs)

        @cache
        def event_outcomes_targetless(i, wallet, remainder, charge, inv_key=None):
            node = ctx.graph.nodes[i]
            event = ctx.data(node).event_id or node.quest_id
            s_inv = _state_for_charge(_state_with_inv(horizon(i), inv_key), charge)
            s = replace(s_inv, gold=wallet, score_remainder=remainder)
            choice = self._choose_event_with_forecast(
                ctx, s, event, suffixes[i], nonshop_ticks=suffix_nonshop_ticks(i), shop_gold_step_override=step,
            )
            if not choice:
                return (WalletOutcome(0, wallet, 1, inventory_key=inv_key),)
            return tuple(
                WalletOutcome(
                    (o.state.unit_count - s.unit_count) * ctx.settings.unit_pts
                    + (o.state.relic_count - s.relic_count) * ctx.settings.relic_pts,
                    o.state.gold,
                    o.probability,
                    o.elapsed_sec,
                    inventory_key=(
                        (o.state.owned_unit_ids & rel_units, frozenset(o.state.relic_ids) & rel_relics)
                        if track_inv
                        else None
                    ),
                    revive_granted=bool(
                        50002 in o.state.relic_ids and 50002 not in s.relic_ids and not s.revive.has_relic
                    ),
                )
                for o in choice.outcomes
            )

        @cache
        def _prepared_event_tree(i, wallet, remainder, charge, inv_key=None):
            """Pre-expand event options once per (node, wallet, remainder, charge, inv_key).

            In targeted mode (target_score > 0), confirmed_pts enters evaluate_event_options
            ONLY as an additive threshold shift (gain >= target_score - confirmed_pts).
            Pre-expanding leaves and suffix tail probabilities once eliminates redundant
            pass_profile/shop_score_distribution/default_event_tree calls across all
            points buckets while preserving 100% exact threshold & continuation parity.
            """
            node = ctx.graph.nodes[i]
            event_id = ctx.data(node).event_id or node.quest_id
            s_inv = _state_for_charge(_state_with_inv(horizon(i), inv_key), charge)
            s0 = replace(s_inv, gold=wallet, confirmed_pts=0, score_remainder=remainder)
            shelf_model = s0.future_shop_models[0] if s0.future_shop_models else ctx.episode.shelf_model
            max_ref = self._valuation_max_refreshes(ctx, s0, suffixes[i])
            shop_dist_fn = self._fast_shop_distribution_fn(ctx, s0, shelf_model) if s0.shop_gold_step > 1 else None
            raw_suffix_ticks = suffix_nonshop_ticks(i)
            forced_slots = _suffix_forced_named_slots(ctx, suffixes[i], eff_coll_profile)
            ev_u_ids, ev_r_ids = _event_tree_named_ids(ctx.events, event_id)
            unit_ticks_i = ctx.settings.unit_pts * rate
            relic_ticks_i = ctx.settings.relic_pts * rate
            max_forced_deduct = (
                _forced_dup_deduction_ticks(
                    forced_slots,
                    s0.owned_unit_ids | ev_u_ids,
                    set(s0.relic_ids) | ev_r_ids,
                    unit_ticks_i,
                    relic_ticks_i,
                )
                if forced_slots
                else 0
            )
            future_by_rem_cache: dict[int, dict[int, list[tuple[int, float]]]] = {}

            def get_future_by_rem(deduct_ticks: int) -> dict[int, list[tuple[int, float]]]:
                cached_rem = future_by_rem_cache.get(deduct_ticks)
                if cached_rem is not None:
                    return cached_rem
                by_rem: dict[int, list[tuple[int, float]]] = defaultdict(list)
                for extra_ticks, q in raw_suffix_ticks.items():
                    if q:
                        adj_ticks = max(0, extra_ticks - deduct_ticks)
                        extra_pts, extra_rem = divmod(adj_ticks, 100)
                        by_rem[extra_rem].append((extra_pts, q))
                future_by_rem_cache[deduct_ticks] = by_rem
                return by_rem

            def choices_at(eid, s):
                rules = ctx.events[eid]
                if eid in EVENT_BATTLE_IDS and eid not in ctx.episode.event_tree:
                    calibrated = []
                    for rule, power in zip(rules, (1.0, 2.5)):
                        p = self.estimator.estimate(s, BattleExam(rule.choice_id, 0, power)).lcb_prob
                        win, loss = rule.branches
                        calibrated.append(
                            replace(rule, branches=(replace(win, probability=p), replace(loss, probability=1.0 - p)))
                        )
                    return tuple(calibrated)
                return rules

            def build_leaf(after: PlanningState, elapsed_sec: float):
                _, survival, fight_time = pass_profile(after, self.estimator)
                total_time = elapsed_sec + fight_time
                delta_confirmed = after.confirmed_pts
                leaf_deduct = (
                    _forced_dup_deduction_ticks(
                        forced_slots, after.owned_unit_ids, after.relic_ids, unit_ticks_i, relic_ticks_i
                    )
                    if max_forced_deduct > 0
                    else 0
                )
                future_by_rem = get_future_by_rem(leaf_deduct)
                gain_probs: dict[int, list[float]] = defaultdict(list)
                for extra_rem, extra_items in future_by_rem.items():
                    carry_pts, combined_rem = divmod(after.score_remainder + extra_rem, 100)
                    s_rem = after if combined_rem == after.score_remainder else replace(after, score_remainder=combined_rem)
                    if shop_dist_fn is not None:
                        payouts = shop_dist_fn(s_rem)
                    else:
                        payouts = shop_score_distribution(
                            s_rem.gold,
                            s_rem.remaining_shops,
                            ctx.settings,
                            s_rem.difficulty,
                            discount_model=s_rem.discount,
                            shelf_model=shelf_model,
                            max_refreshes=max_ref,
                            owned_unit_ids=s_rem.owned_unit_ids,
                            owned_relic_ids=s_rem.relic_ids,
                            score_remainder=combined_rem,
                            future_refresh_available=s_rem.future_refresh_available,
                            future_max_refreshes=s_rem.future_max_refreshes,
                            future_shelf_models=s_rem.future_shop_models,
                            future_gold_inflows=s_rem.future_gold_inflows,
                            gold_step=s_rem.shop_gold_step,
                        )
                    base_gain = delta_confirmed + carry_pts
                    for pts, p in payouts.items():
                        if p:
                            for extra_pts, q in extra_items:
                                gain_probs[base_gain + pts + extra_pts].append(p * q)
                gains = tuple(sorted(gain_probs))
                point_probs = [fsum(gain_probs[g]) for g in gains]
                tail = [0.0] * len(gains)
                running: list[float] = []
                for idx in range(len(gains) - 1, -1, -1):
                    running.append(point_probs[idx])
                    tail[idx] = survival * fsum(running)
                raw_direct = (
                    (after.unit_count - s0.unit_count) * ctx.settings.unit_pts
                    + (after.relic_count - s0.relic_count) * ctx.settings.relic_pts
                )
                leaf_inv = (
                    (after.owned_unit_ids & rel_units, frozenset(after.relic_ids) & rel_relics)
                    if track_inv
                    else None
                )
                leaf_rev = bool(
                    50002 in after.relic_ids and 50002 not in s0.relic_ids and not s0.revive.has_relic
                )
                return (gains, tuple(tail), total_time, raw_direct, after.gold, elapsed_sec, leaf_inv, leaf_rev)

            def pre_expand(s: PlanningState, eid: int, elapsed: float, visiting: frozenset[int]):
                opts = []
                for option in choices_at(eid, s):
                    if s.gold < option.condition_value:
                        continue
                    branches = []
                    for branch in option.branches:
                        if not branch.probability:
                            continue
                        gold = s.gold - (option.condition_value if self.deduct_condition_principal else 0) + branch.gold_delta
                        after = award_collections(
                            replace(s, gold=gold),
                            ctx.settings,
                            unit_ids=branch.unit_ids,
                            relic_ids=branch.relic_ids,
                            new_units=branch.new_units,
                            new_relics=branch.new_relics,
                            catalog=ctx.catalog,
                        )
                        elapsed_next = elapsed + option.time_sec + branch.elapsed_sec
                        child = branch.next_event_id
                        if child is None:
                            branches.append((branch.probability, True, build_leaf(after, elapsed_next)))
                            continue
                        if child in visiting:
                            raise ValueError(f"cycle in event chain at {child}")
                        child_opts = pre_expand(after, child, elapsed_next, visiting | {child})
                        if child_opts:
                            branches.append((branch.probability, False, child_opts))
                        else:
                            branches.append((branch.probability, True, build_leaf(after, elapsed_next)))
                    opts.append((option.choice_id, tuple(branches)))
                return tuple(opts)

            def has_decision_branch(opts) -> bool:
                if len(opts) > 1:
                    return True
                for _, branches in opts:
                    for _, is_leaf, payload in branches:
                        if not is_leaf and has_decision_branch(payload):
                            return True
                return False

            def flatten_single(opts) -> tuple[WalletOutcome, ...]:
                if not opts:
                    return (WalletOutcome(0, wallet, 1, inventory_key=inv_key),)
                out = []
                def walk(cur_opts, mult: float):
                    _, branches = cur_opts[0]
                    for b_prob, is_leaf, payload in branches:
                        if is_leaf:
                            _, _, _, raw_direct, out_gold, out_elapsed, out_inv, out_rev = payload
                            out.append(
                                WalletOutcome(
                                    raw_direct,
                                    out_gold,
                                    mult * b_prob,
                                    out_elapsed,
                                    inventory_key=out_inv,
                                    revive_granted=out_rev,
                                )
                            )
                        else:
                            walk(payload, mult * b_prob)
                walk(opts, 1.0)
                return tuple(out)

            prepared = pre_expand(s0, event_id, 0.0, frozenset((event_id,)))
            if not prepared or not has_decision_branch(prepared):
                return (True, flatten_single(prepared))
            return (False, prepared)

        def _eval_prepared(opts, req: int):
            best_key = None
            best_res = None
            for choice_id, branches in opts:
                hit_terms = []
                time_terms = []
                raw_leaves = []
                for b_prob, is_leaf, payload in branches:
                    if is_leaf:
                        gains, tail_probs, total_time, raw_direct, out_gold, out_elapsed, out_inv, out_rev = payload
                        idx = bisect_left(gains, req)
                        h = tail_probs[idx] if idx < len(tail_probs) else 0.0
                        hit_terms.append(b_prob * h)
                        time_terms.append(b_prob * total_time)
                        raw_leaves.append((raw_direct, out_gold, b_prob, out_elapsed, out_inv, out_rev))
                    else:
                        ch_hit, ch_time, ch_leaves = _eval_prepared(payload, req)
                        hit_terms.append(b_prob * ch_hit)
                        time_terms.append(b_prob * ch_time)
                        for rd, og, lp, oe, oi, orev in ch_leaves:
                            raw_leaves.append((rd, og, lp * b_prob, oe, oi, orev))
                hit = fsum(hit_terms)
                exp_time = fsum(time_terms)
                val = hit - self.lambda_rate * exp_time
                key = (-val, exp_time, choice_id)
                if best_key is None or key < best_key:
                    best_key = key
                    best_res = (hit, exp_time, raw_leaves)
            return best_res

        @cache
        def event_outcomes_targeted(i, points, wallet, remainder, charge, inv_key=None):
            is_fixed, payload = _prepared_event_tree(i, wallet, remainder, charge, inv_key)
            if is_fixed:
                return payload
            _, _, raw_leaves = _eval_prepared(payload, self.target_score - points)
            return tuple(
                WalletOutcome(rd, og, lp, oe, inventory_key=oi, revive_granted=orev)
                for rd, og, lp, oe, oi, orev in raw_leaves
            )

        def _resolve_node(node, points, remainder, charge, wallet, inv_key=None):
            i = node.block_id
            if i in ctx.episode.outcome_specs:
                return (WalletOutcome(0, wallet, 1, inventory_key=inv_key),)
            extra_rew = 0
            cur_inv = inv_key
            rev_rew = False
            cur_pts = points
            cur_rem = remainder
            cur_charge = charge
            # Mirror run_episode order: resolve node-level named rewards BEFORE SHOP checkout or EVENT!
            if i in deferred_choices:
                extra_rew, cur_inv, rev_rew = reward_resolution(i, wallet, remainder, charge, inv_key)
                if extra_rew:
                    cur_pts, cur_rem = divmod(points * 100 + remainder + extra_rew * rate, 100)
                if rev_rew:
                    cur_charge = True
            if node.block_type == BlockType.SHOP:
                shop_out = checkout(i, wallet, cur_rem, cur_inv)
                if extra_rew or rev_rew:
                    return tuple(
                        WalletOutcome(
                            extra_rew + o.extra_base_pts,
                            o.gold_after,
                            o.probability,
                            o.elapsed_sec,
                            inventory_key=o.inventory_key,
                            revive_granted=(rev_rew or o.revive_granted),
                        )
                        for o in shop_out
                    )
                return shop_out
            event = ctx.data(node).event_id or node.quest_id
            if node.block_type == BlockType.EVENT and event in ctx.events:
                ev_out = (
                    event_outcomes_targeted(i, cur_pts, wallet, cur_rem, cur_charge, cur_inv)
                    if self.target_score > 0
                    else event_outcomes_targetless(i, wallet, cur_rem, cur_charge, cur_inv)
                )
                if extra_rew or rev_rew:
                    return tuple(
                        WalletOutcome(
                            extra_rew + o.extra_base_pts,
                            o.gold_after,
                            o.probability,
                            o.elapsed_sec,
                            inventory_key=o.inventory_key,
                            revive_granted=(rev_rew or o.revive_granted),
                        )
                        for o in ev_out
                    )
                return ev_out
            if i in deferred_choices:
                return (WalletOutcome(extra_rew, wallet, 1.0, inventory_key=cur_inv, revive_granted=rev_rew),)
            return (WalletOutcome(0, wallet, 1, inventory_key=inv_key),)

        if track_inv:
            def outcomes_with_inv(node, points, remainder, charge, wallet, inv_key=initial_inv_key):
                return _resolve_node(node, points, remainder, charge, wallet, inv_key)

            return outcomes_with_inv, initial_inv_key, dp_specs, rel_units, rel_relics

        def outcomes(node, points, remainder, charge, wallet):
            return _resolve_node(node, points, remainder, charge, wallet, None)

        return outcomes, None, dp_specs, rel_units, rel_relics

    def _build_wallet_model(self, ctx, state, specs, *, shop_gold_step_override: int | None = None):
        wm, inv_key, _, _, _ = self._build_wallet_model_full(
            ctx, state, specs, shop_gold_step_override=shop_gold_step_override
        )
        return wm, inv_key

    def _wallet_model(self, ctx, state, specs, *, shop_gold_step_override: int | None = None):
        wm, _ = self._build_wallet_model(ctx, state, specs, shop_gold_step_override=shop_gold_step_override)
        return wm

    def _tactical_signature(self, state: PlanningState) -> tuple:
        tactical = tuple(sorted(r for r in state.relic_ids if r in (30001, 40003, 50001, 50002, 50003, 50009)))
        return (state.discount, state.revive.has_relic, tactical)

    def _try_reuse_cached_route(
        self,
        ctx: ReplayContext,
        state: PlanningState,
        starts: tuple[int, ...],
        policy_key: tuple,
        plan_sig: tuple,
    ) -> RouteChoice | None:
        cached = ctx._route_cache
        if (
            cached is None
            or cached.policy_key != policy_key
            or cached.plan_signature != plan_sig
        ):
            return None
        prev_id = ctx.last_visited_block
        if prev_id is None:
            return None
        prev_node = ctx.graph.nodes[prev_id]
        if self.target_score > 0 and self.lambda_rate > 0:
            # In time-price targeted mode, re-solve right after shops, events, or revive loss so
            # the lambda_rate time-price gate sees exact post-shop/post-event/post-revive hit prob.
            if prev_node.block_type in (BlockType.SHOP, BlockType.EVENT) or state.revive_used_count > 0:
                return None

        # Single-option step (e.g., confluence shop/boss): follow cached suffix directly.
        if len(starts) == 1 and starts[0] in cached.best_suffix_by_node and self.target_score == 0:
            return RouteChoice(cached.best_suffix_by_node[starts[0]], False, "reuse_single")

        # Exact Bellman policy lookup for multi-branch steps across the solved DAG.
        q_gold = (
            (state.gold // cached.gold_bucket_size) * cached.gold_bucket_size
            if cached.has_wallet and cached.gold_bucket_size > 1
            else (state.gold if cached.has_wallet else 0)
        )
        cur_ticks = state.confirmed_pts * 100 + state.score_remainder
        if (cur_ticks - cached.offset) % cached.ticks != 0:
            return None
        cur_bucket = (cur_ticks - cached.offset) // cached.ticks
        charge = bool(state.revive.remaining_charges)
        if cached.has_inventory_key:
            cur_inv = (
                frozenset(state.owned_unit_ids & cached.rel_units),
                frozenset(set(state.relic_ids) & cached.rel_relics),
            )
            lookup = (prev_id, cur_bucket, charge, q_gold, cur_inv)
        else:
            lookup = (prev_id, cur_bucket, charge, q_gold) if cached.has_wallet else (prev_id, cur_bucket, charge)
        chosen = cached.result.policy.get(lookup)
        if chosen is None or chosen not in starts:
            return None
        if chosen in cached.best_suffix_by_node:
            return RouteChoice(cached.best_suffix_by_node[chosen], False, "reuse_bellman")
        route = [ctx.graph.nodes[chosen]]
        cur = chosen
        while ctx.graph.children[cur]:
            rejoined = False
            for cand in ctx.graph.children[cur]:
                if cand in cached.best_suffix_by_node:
                    route.extend(cached.best_suffix_by_node[cand])
                    rejoined = True
                    break
            if rejoined:
                break
            nxt = ctx.graph.children[cur][0]
            route.append(ctx.graph.nodes[nxt])
            cur = nxt
        return RouteChoice(tuple(route), False, "reuse_bellman")

    def _sound_ceiling(
        self,
        ctx: ReplayContext,
        state: PlanningState,
        rem_nodes: tuple[MapNode, ...],
        starts: tuple[int, ...],
    ):
        """Compute sound ceiling with authoritative NodeReplayData, starts, shelf_model & outcome_specs.

        Returns ``(ceiling, can_hard_prune)``. ``can_hard_prune`` is False if an unrecorded shop
        relies on a custom empirical ``shelf_model`` outside regional shop planning.
        """
        eff_profile = ctx.economy_profile if ctx.economy_profile is not None else self.economy_profile
        override_colls = {
            n.block_id: _node_collection_totals(n, ctx.data(n), eff_profile)
            for n in rem_nodes
        }
        effective_events = {
            n.block_id: (ctx.data(n).event_id or n.quest_id)
            for n in rem_nodes
            if n.block_type == BlockType.EVENT
        }
        eff_shelf_model = (
            None
            if (self.use_regional_shops and eff_profile is not None and ctx.episode.shelf_model == DEFAULT_SHELVES)
            else ctx.episode.shelf_model
        )
        can_hard_prune = True
        if not self.use_regional_shops and ctx.episode.shelf_model != DEFAULT_SHELVES:
            # Disable hard pruning for custom unrecorded empirical shelves regardless of economy_profile.
            if any(
                n.block_type == BlockType.SHOP and not ctx.data(n).shop_shelves
                for n in rem_nodes
            ):
                can_hard_prune = False
        ceiling = estimate_score_ceiling(
            state,
            rem_nodes,
            ctx.settings,
            economy_profile=eff_profile,
            event_tree=ctx.episode.event_tree or None,
            deduct_condition_principal=self.deduct_condition_principal,
            node_data=ctx.episode.node_data or None,
            override_collections=override_colls,
            effective_event_ids=effective_events or None,
            outcome_specs=ctx.episode.outcome_specs or None,
            start_node_ids=starts,
            shelf_model=eff_shelf_model,
        )
        return ceiling, can_hard_prune

    def choose_route(self, ctx, state, starts):
        quantized = self.gold_bucket_size > 1 or self.shop_gold_step > 1
        need_ceiling = self.target_score > 0 and (self.use_score_ceiling_gate or quantized)
        rem_nodes = _reachable_nodes(ctx.graph, starts) if need_ceiling else ()
        ceiling = None
        can_hard_prune = False
        if need_ceiling:
            ceiling, can_hard_prune = self._sound_ceiling(ctx, state, rem_nodes, starts)
            if self.use_score_ceiling_gate and can_hard_prune and ceiling.optimistic_upper_bound < self.target_score:
                return RouteChoice(
                    (),
                    True,
                    f"乐观分数上界 {ceiling.optimistic_upper_bound} 低于目标 {self.target_score}",
                )

        allow_reuse = (
            self.gold_bucket_size > 1
            or self.use_regional_shops
            or self._is_legacy_on_macro(ctx)
        )
        policy_key = (
            id(self),
            self.target_score,
            self.lambda_rate,
            self.gold_bucket_size,
            self.shop_gold_step,
            self.use_regional_shops,
            self.economy_profile,
        )
        plan_sig = self._tactical_signature(state)
        if allow_reuse:
            reused = self._try_reuse_cached_route(ctx, state, starts, policy_key, plan_sig)
            if reused is not None:
                if ctx._route_cache is not None:
                    ctx.active_shop_gold_step = ctx._route_cache.shop_gold_step
                return reused

        specs = self._planning_specs(ctx, state)
        use_macro_shops = self.use_regional_shops and self.economy_profile is not None
        rel_u_probe, rel_r_probe, single_rev_probe = self._scan_relevant_identities(ctx, use_macro_shops, state)
        has_forced_owned_dup = any(
            i not in ctx.episode.outcome_specs
            and (
                (ctx.data(n).role_choices and all(u in state.owned_unit_ids for u in ctx.data(n).role_choices))
                or (ctx.data(n).relic_choices and all(r in state.relic_ids for r in ctx.data(n).relic_choices))
            )
            for i, n in ctx.graph.nodes.items()
        )
        needs_wallet = bool(rel_u_probe or rel_r_probe or single_rev_probe or has_forced_owned_dup) or any(
            i not in ctx.episode.outcome_specs and n.block_type in (BlockType.EVENT, BlockType.SHOP)
            for i, n in ctx.graph.nodes.items()
        )
        if needs_wallet:
            wallet_model, initial_inv_key, dp_specs, rel_u, rel_r = self._build_wallet_model_full(ctx, state, specs)
        else:
            wallet_model, initial_inv_key, dp_specs, rel_u, rel_r = None, None, specs, frozenset(), frozenset()
        result = solve_route_dp(
            ctx.graph,
            ctx.settings,
            state.difficulty,
            dp_specs,
            self.target_score,
            self.lambda_rate,
            bool(state.revive.remaining_charges),
            confirmed_pts=state.confirmed_pts,
            score_remainder=state.score_remainder,
            start_node_ids=starts,
            wallet_model=wallet_model,
            initial_gold=state.gold,
            gold_bucket_size=self.gold_bucket_size,
            economy_profile=self.economy_profile,
            initial_inventory_key=initial_inv_key,
        )
        upper_bound = result.hard_upper_bound
        if ceiling is not None:
            # Never let a floor-quantized DP upper bound falsely certify target impossibility.
            upper_bound = max(upper_bound, ceiling.optimistic_upper_bound)
            if not can_hard_prune:
                upper_bound = max(upper_bound, self.target_score)

        gate = evaluate_early_stop(
            state.confirmed_pts,
            upper_bound - state.confirmed_pts,
            self.target_score,
            result.prob_reach_target,
            result.expected_time_sec,
            self.lambda_rate,
        )

        # Guard against quantization-induced false time-price (lambda_rate > 0) retirements.
        # Do NOT gate refinement on result.clear_prob > 0 (a coarse DP can pick a 0.1s wipe branch
        # when floor-quantization hides an affordable shop!).
        solved_bucket_size = self.gold_bucket_size
        solved_shop_gold_step = self.shop_gold_step
        skip_cache = False
        if (
            gate.should_retire
            and quantized
            and self.target_score > 0
            and self.lambda_rate > 0
            and upper_bound >= self.target_score
        ):
            if not rem_nodes:
                rem_nodes = _reachable_nodes(ctx.graph, starts)
            is_deterministic_clear = all(specs[n.block_id].win_prob >= 1.0 for n in rem_nodes)
            shop_nodes = [n for n in rem_nodes if n.block_type == BlockType.SHOP]
            rem_shop_count = len(shop_nodes)
            eff_shop_prof = self._shop_refresh_profile(ctx)
            shop_variants = []
            shop_ref_caps = []
            for sn in shop_nodes:
                if use_macro_shops and self.economy_profile is not None:
                    a_spec = self.economy_profile.shop_spec_for_area(sn.area)
                    s_mod = self._regional_model(ctx, sn.area, include_fixed_relics=(a_spec.fixed_relic_slots > 0))
                else:
                    s_mod = ctx.episode.shelf_model
                shop_variants.append(len(s_mod.shelves))
                shop_ref_caps.append(_node_shop_refresh_cap_int(ctx, sn, eff_shop_prof))
            max_variants = max(shop_variants, default=0)
            max_shop_ref = max(shop_ref_caps, default=0)
            all_shops_no_refresh = max_shop_ref == 0
            gold_sources = sum(
                1 for n in rem_nodes if specs[n.block_id].gold_delta != 0 or n.block_type == BlockType.EVENT
            )
            # Determine exact (1, 1) tractability from actual shop-branching complexity rather than
            # arbitrary node-count cutoffs (so 24 START + SHOP/LINK, 90% battle + 3 deterministic
            # shops, and small maps with few gold sources verify exactly in <20ms, while 31-step
            # 6-slot multinomial maps stay fast).
            exact_tractable = (
                rem_shop_count == 0
                or (max_variants <= 4 and rem_shop_count <= 4 and (gold_sources <= 12 or rem_shop_count <= 2))
                or (rem_shop_count <= 3 and max_variants <= 8 and max_shop_ref <= 1 and gold_sources <= 12)
                or (rem_shop_count <= 2 and all_shops_no_refresh and gold_sources <= 10)
                or (rem_shop_count <= 2 and gold_sources <= 4 and len(rem_nodes) <= 25)
                or (len(rem_nodes) <= 10 and gold_sources <= 4 and rem_shop_count <= 4)
                or (rem_shop_count <= 1 and len(rem_nodes) <= 15)
            )
            if exact_tractable:
                if needs_wallet:
                    exact_wm, exact_inv, exact_dp_specs, rel_u, rel_r = self._build_wallet_model_full(
                        ctx, state, specs, shop_gold_step_override=1
                    )
                else:
                    exact_wm, exact_inv, exact_dp_specs = None, None, specs
                exact_res = solve_route_dp(
                    ctx.graph,
                    ctx.settings,
                    state.difficulty,
                    exact_dp_specs,
                    self.target_score,
                    self.lambda_rate,
                    bool(state.revive.remaining_charges),
                    confirmed_pts=state.confirmed_pts,
                    score_remainder=state.score_remainder,
                    start_node_ids=starts,
                    wallet_model=exact_wm,
                    initial_gold=state.gold,
                    gold_bucket_size=1,
                    economy_profile=self.economy_profile,
                    initial_inventory_key=exact_inv,
                )
                result = exact_res
                solved_bucket_size = 1
                solved_shop_gold_step = 1
                initial_inv_key = exact_inv
                exact_upper = max(exact_res.hard_upper_bound, ceiling.optimistic_upper_bound if ceiling else 0)
                if ceiling is not None and not can_hard_prune:
                    exact_upper = max(exact_upper, self.target_score)
                gate = evaluate_early_stop(
                    state.confirmed_pts,
                    exact_upper - state.confirmed_pts,
                    self.target_score,
                    exact_res.prob_reach_target,
                    exact_res.expected_time_sec,
                    self.lambda_rate,
                )
            else:
                rem_id_set = {n.block_id for n in rem_nodes}
                shop_ref_by_id = {sn.block_id: cap for sn, cap in zip(shop_nodes, shop_ref_caps)}

                def _quantization_cushion(bucket_sz: int, shop_step_sz: int) -> int:
                    p_loss: dict[int, int] = {}
                    for nid in reversed(ctx.graph.order):
                        if nid not in rem_id_set:
                            continue
                        ch_l = max((p_loss[c] for c in ctx.graph.children[nid] if c in p_loss), default=0)
                        node_n = ctx.graph.nodes[nid]
                        is_sh = node_n.block_type == BlockType.SHOP
                        if is_sh:
                            loss_here = max(0, bucket_sz - 1) + (1 + shop_ref_by_id.get(nid, 0)) * max(0, shop_step_sz - 1)
                        elif node_n.block_type == BlockType.EVENT:
                            loss_here = max(0, bucket_sz - 1)
                        elif bucket_sz > 1 and specs[nid].gold_delta > 0:
                            loss_here = specs[nid].gold_delta % bucket_sz
                        elif bucket_sz > 1 and specs[nid].gold_delta < 0:
                            loss_here = bucket_sz - 1
                        else:
                            loss_here = 0
                        p_loss[nid] = ch_l + loss_here
                    max_path_loss = max((p_loss[sid] for sid in starts if sid in p_loss), default=0)
                    init_pad = max(0, bucket_sz - 1) if bucket_sz > 1 else 0
                    return init_pad + max_path_loss

                def _build_admissible_probe_wm(cur_wm, cur_dp_specs, cur_inv, shop_step_sz: int):
                    # Ensure padded cushion gold can NEVER unlock a mandatory costly EVENT option
                    # that was unaffordable at real gold and hurts score: add a zero-cost no-op
                    # fallback to any reachable event lacking a condition_value == 0 option.
                    if cur_wm is None:
                        return cur_wm, cur_dp_specs, cur_inv
                    has_paid_only_event = False
                    for n in rem_nodes:
                        if n.block_type == BlockType.EVENT:
                            eid = ctx.data(n).event_id or n.quest_id
                            if eid in ctx.events:
                                stack = [eid]
                                seen_e: set[int] = set()
                                while stack:
                                    cur_e = stack.pop()
                                    if cur_e in seen_e or cur_e not in ctx.events:
                                        continue
                                    seen_e.add(cur_e)
                                    opts_e = ctx.events[cur_e]
                                    if opts_e and not any(o.condition_value == 0 for o in opts_e):
                                        has_paid_only_event = True
                                        break
                                    for o in opts_e:
                                        for br in o.branches:
                                            if br.next_event_id is not None:
                                                stack.append(br.next_event_id)
                            if has_paid_only_event:
                                break
                    if not has_paid_only_event:
                        return cur_wm, cur_dp_specs, cur_inv
                    noop_opt = EventOption(999_999_999, (EventBranch(1.0),), condition_value=0)
                    probe_events = {
                        eid: (opts if (not opts or any(o.condition_value == 0 for o in opts)) else (*opts, noop_opt))
                        for eid, opts in ctx.events.items()
                    }
                    probe_ep_tree = {
                        eid: (opts if (not opts or any(o.condition_value == 0 for o in opts)) else (*opts, noop_opt))
                        for eid, opts in ctx.episode.event_tree.items()
                    }
                    probe_ctx = replace(
                        ctx,
                        episode=replace(ctx.episode, event_tree=probe_ep_tree),
                        events=probe_events,
                    )
                    p_wm, p_inv, p_specs, _, _ = self._build_wallet_model_full(
                        probe_ctx, state, specs, shop_gold_step_override=shop_step_sz
                    )
                    return p_wm, p_specs, p_inv

                def _probe_optimistic(cur_wm, cur_dp_specs, cur_inv, bucket_sz: int, shop_step_sz: int):
                    cushion = _quantization_cushion(bucket_sz, shop_step_sz)
                    if cushion <= 0:
                        return gate
                    p_wm, p_specs, p_inv = _build_admissible_probe_wm(cur_wm, cur_dp_specs, cur_inv, shop_step_sz)
                    probe_res = solve_route_dp(
                        ctx.graph,
                        ctx.settings,
                        state.difficulty,
                        p_specs,
                        self.target_score,
                        self.lambda_rate,
                        bool(state.revive.remaining_charges),
                        confirmed_pts=state.confirmed_pts,
                        score_remainder=state.score_remainder,
                        start_node_ids=starts,
                        wallet_model=p_wm,
                        initial_gold=state.gold + cushion,
                        gold_bucket_size=bucket_sz,
                        economy_profile=self.economy_profile,
                        initial_inventory_key=p_inv,
                    )
                    return evaluate_early_stop(
                        state.confirmed_pts,
                        max(upper_bound, probe_res.hard_upper_bound) - state.confirmed_pts,
                        self.target_score,
                        probe_res.prob_reach_target,
                        probe_res.expected_time_sec,
                        self.lambda_rate,
                    )

                finer_wm = wallet_model
                finer_dp_specs = dp_specs
                # Stage 1: For BOTH stochastic and deterministic quantized maps, first check if
                # retirement is already certified with the longest-path quantization cushion
                # (skip coarse probe only when the coarse cushion is huge and finer refinement
                # will be strictly tighter).
                coarse_cushion = _quantization_cushion(solved_bucket_size, solved_shop_gold_step)
                is_large_multinomial = len(rem_nodes) > 15 and rem_shop_count >= 2
                finer_bucket = min(self.gold_bucket_size, 200 if is_large_multinomial else 100)
                finer_shop_step = min(self.shop_gold_step, 50 if is_large_multinomial else 10)
                can_refine = finer_bucket < solved_bucket_size or finer_shop_step < solved_shop_gold_step
                if can_refine and coarse_cushion > 3000:
                    need_refine = True
                else:
                    coarse_probe_gate = _probe_optimistic(
                        wallet_model, dp_specs, initial_inv_key, solved_bucket_size, solved_shop_gold_step
                    )
                    need_refine = not coarse_probe_gate.should_retire
                if need_refine:
                    # Quantization at (solved_bucket_size, solved_shop_gold_step) may be hiding a
                    # viable plan; refine at REAL state.gold before deciding.
                    if can_refine:
                        if needs_wallet:
                            finer_wm, finer_inv, finer_dp_specs, rel_u, rel_r = self._build_wallet_model_full(
                                ctx, state, specs, shop_gold_step_override=finer_shop_step
                            )
                        else:
                            finer_wm, finer_inv, finer_dp_specs = None, None, specs
                        finer_res = solve_route_dp(
                            ctx.graph,
                            ctx.settings,
                            state.difficulty,
                            finer_dp_specs,
                            self.target_score,
                            self.lambda_rate,
                            bool(state.revive.remaining_charges),
                            confirmed_pts=state.confirmed_pts,
                            score_remainder=state.score_remainder,
                            start_node_ids=starts,
                            wallet_model=finer_wm,
                            initial_gold=state.gold,
                            gold_bucket_size=finer_bucket,
                            economy_profile=self.economy_profile,
                            initial_inventory_key=finer_inv,
                        )
                        result = finer_res
                        solved_bucket_size = finer_bucket
                        solved_shop_gold_step = finer_shop_step
                        initial_inv_key = finer_inv
                        gate = evaluate_early_stop(
                            state.confirmed_pts,
                            max(upper_bound, finer_res.hard_upper_bound) - state.confirmed_pts,
                            self.target_score,
                            finer_res.prob_reach_target,
                            finer_res.expected_time_sec,
                            self.lambda_rate,
                        )
                    # Stage 2: If finer real-gold solve still retires, verify with the tighter
                    # quantization cushion. NEVER promote or cache probe_res — only suppress the
                    # uncertain retirement and execute real-gold `result`!
                    if gate.should_retire:
                        finer_probe_gate = _probe_optimistic(
                            finer_wm, finer_dp_specs, initial_inv_key, solved_bucket_size, solved_shop_gold_step
                        )
                        if not finer_probe_gate.should_retire:
                            skip_cache = not is_large_multinomial
                            gate = replace(
                                gate,
                                decision="ACCEPT",
                                reason="量化保守门禁下保留实金路线继续推进",
                            )
                            # When competing first actions exist (len(starts) > 1) on tractable maps,
                            # refine at REAL state.gold with a step dividing the competing start gold
                            # states so we never execute the wrong coarse branch (e.g. 0g vs +20g at 1150g).
                            if len(starts) > 1 and not is_large_multinomial:
                                start_golds = [state.gold + specs[sid].gold_delta for sid in starts]
                                step_g = 0
                                for g_val in start_golds:
                                    step_g = gcd(step_g, abs(g_val))
                                for n in rem_nodes:
                                    if specs[n.block_id].gold_delta:
                                        step_g = gcd(step_g, abs(specs[n.block_id].gold_delta))
                                action_bucket = max(1, min(solved_bucket_size, step_g if step_g > 0 else 1, 10))
                                action_shop_step = min(solved_shop_gold_step, action_bucket)
                                if action_bucket < solved_bucket_size or action_shop_step < solved_shop_gold_step:
                                    if needs_wallet:
                                        act_wm, act_inv, act_specs, rel_u, rel_r = self._build_wallet_model_full(
                                            ctx, state, specs, shop_gold_step_override=action_shop_step
                                        )
                                    else:
                                        act_wm, act_inv, act_specs = None, None, specs
                                    result = solve_route_dp(
                                        ctx.graph,
                                        ctx.settings,
                                        state.difficulty,
                                        act_specs,
                                        self.target_score,
                                        self.lambda_rate,
                                        bool(state.revive.remaining_charges),
                                        confirmed_pts=state.confirmed_pts,
                                        score_remainder=state.score_remainder,
                                        start_node_ids=starts,
                                        wallet_model=act_wm,
                                        initial_gold=state.gold,
                                        gold_bucket_size=action_bucket,
                                        economy_profile=self.economy_profile,
                                        initial_inventory_key=act_inv,
                                    )
                                    finer_wm, finer_dp_specs, initial_inv_key = act_wm, act_specs, act_inv
                                    solved_bucket_size = action_bucket
                                    solved_shop_gold_step = action_shop_step
                            if result.clear_prob == 0.0 or not result.best_route:
                                result = solve_route_dp(
                                    ctx.graph,
                                    ctx.settings,
                                    state.difficulty,
                                    finer_dp_specs,
                                    0,
                                    0.0,
                                    bool(state.revive.remaining_charges),
                                    confirmed_pts=state.confirmed_pts,
                                    score_remainder=state.score_remainder,
                                    start_node_ids=starts,
                                    wallet_model=finer_wm,
                                    initial_gold=state.gold,
                                    gold_bucket_size=solved_bucket_size,
                                    economy_profile=self.economy_profile,
                                    initial_inventory_key=initial_inv_key,
                                )

        ctx.active_shop_gold_step = solved_shop_gold_step
        if allow_reuse and not skip_cache and result.best_route and not gate.should_retire:
            ticks = max(1, int(round(result.bucket_size * 100)))
            _, offset = divmod(state.confirmed_pts * 100 + state.score_remainder, ticks)
            suffix_map = {
                result.best_route[idx].block_id: tuple(result.best_route[idx:])
                for idx in range(len(result.best_route))
            }
            ctx._route_cache = _CachedRoutePlan(
                policy_key=policy_key,
                plan_signature=plan_sig,
                area=ctx.graph.nodes[starts[0]].area,
                result=result,
                ticks=ticks,
                offset=offset,
                has_wallet=(wallet_model is not None),
                has_inventory_key=(initial_inv_key is not None),
                gold_bucket_size=solved_bucket_size,
                best_suffix_by_node=suffix_map,
                shop_gold_step=solved_shop_gold_step,
                rel_units=rel_u,
                rel_relics=rel_r,
            )
        return RouteChoice(tuple(result.best_route), gate.should_retire, gate.reason)

    def _choose_reward_with_suffix(self, ctx, state, choices, relic, suffix, *, shop_gold_step_override: int | None = None):
        eff_step = (
            shop_gold_step_override
            if shop_gold_step_override is not None
            else (ctx.active_shop_gold_step if ctx.active_shop_gold_step is not None else self.shop_gold_step)
        )
        s = self._enrich_horizon_state(ctx, state, suffix, shop_gold_step_override=eff_step)
        shelf_model = s.future_shop_models[0] if s.future_shop_models else ctx.episode.shelf_model
        anonymous = (
            not _model_has_named_ids(shelf_model)
            and not any(_model_has_named_ids(m) for m in s.future_shop_models)
        )
        # When future shop models are anonymous and no candidate changes discount (40003) or
        # score_remainder (rate % 100 == 0), shop value delta is identically 0 across all choices.
        rate_exact = (ctx.settings.score_rates[s.difficulty] * (ctx.settings.relic_pts if relic else ctx.settings.unit_pts)) % 100 == 0
        has_discount_candidate = relic and any(
            (c.relic_id if hasattr(c, "relic_id") else int(c)) == 40003 for c in choices
        )
        max_ref = self._valuation_max_refreshes(ctx, s, suffix)
        if anonymous and rate_exact and not has_discount_candidate:
            shop_curve = lambda _st: 0.0
        else:
            shop_curve = self._fast_shop_curve(ctx, s, shelf_model) if self.use_regional_shops else None
        kwargs = dict(settings=ctx.settings, shelf_model=shelf_model, shop_curve=shop_curve, max_refreshes=max_ref)
        evaluated = (
            evaluate_relic_choices(s, choices, self.estimator, ctx.catalog, **kwargs)
            if relic
            else evaluate_role_choices(s, choices, self.estimator, **kwargs)
        )
        # Align choose_reward with suffix bipartite matching when downstream suffix nodes have
        # overlapping named choice slots (e.g. LINK(88, 99) -> LINK(77, 88) after acquiring 77).
        eff_coll_profile = self.economy_profile if not self._is_legacy_on_macro(ctx) else None
        forced_slots = _suffix_forced_named_slots(ctx, suffix, eff_coll_profile)
        suffix_sets = [cset for is_r, cset in forced_slots if is_r == relic]
        if suffix_sets:
            cand_ids = {c.candidate_id for c in evaluated}
            if any(cset & cand_ids for cset in suffix_sets):
                item_ticks = (ctx.settings.relic_pts if relic else ctx.settings.unit_pts) * ctx.settings.score_rates[s.difficulty]

                def _reward_rank_key(cand: EvaluatedCandidate):
                    ns = cand.next_state
                    if ns is None:
                        suffix_pts = 0
                    else:
                        owned_after = set(ns.relic_ids) if relic else set(ns.owned_unit_ids)
                        rem_matched = _max_bipartite_matching(suffix_sets, owned_after)
                        suffix_pts = (ns.score_remainder + rem_matched * item_ticks) // 100
                    return (-(cand.value + suffix_pts), cand.expected_time_sec, cand.candidate_id)

                evaluated = sorted(evaluated, key=_reward_rank_key)
        return evaluated[0].candidate_id

    def choose_reward(self, ctx, state, choices, relic):
        return self._choose_reward_with_suffix(ctx, state, choices, relic, ctx.current_suffix)

    def choose_shop(self, ctx, state, shelf, refresh_count, allow):
        eff_shop_step = ctx.active_shop_gold_step if ctx.active_shop_gold_step is not None else self.shop_gold_step
        s = self._enrich_horizon_state(ctx, state, ctx.current_suffix, shop_gold_step_override=eff_shop_step)
        eff_shop_prof = self._shop_refresh_profile(ctx)
        if ctx.current_shop_node is not None:
            node_cap = _node_shop_refresh_cap_int(ctx, ctx.current_shop_node, eff_shop_prof)
            eff_cap = node_cap if allow else 0
            allow = eff_cap > 0
            max_ref = eff_cap
        else:
            raw_cap = self._shop_max_refreshes(
                ctx, self.economy_profile.final_area if self.economy_profile is not None else 5
            )
            fee_cap = len(ctx.settings.shop_refresh_costs)
            eff_cap = 0 if not allow else (fee_cap if raw_cap is None else min(raw_cap, fee_cap))
            allow = eff_cap > 0
            max_ref = eff_cap
        if self.use_regional_shops and self.economy_profile is not None:
            shop_area = ctx.current_shop_node.area if ctx.current_shop_node is not None else self.economy_profile.final_area
            area_spec = self.economy_profile.shop_spec_for_area(shop_area)
            shelf_model = self._regional_model(ctx, shop_area, include_fixed_relics=(area_spec.fixed_relic_slots > 0))
            fixed_mask = ctx.current_fixed_bought_mask
        else:
            shelf_model = ctx.episode.shelf_model
            fixed_mask = 0
        ret = (
            self.retention_value(s)
            if (not self.use_regional_shops or s.remaining_shops == 0)
            else None
        )
        return plan_shop_visit(
            shelf,
            s.gold,
            ctx.settings,
            s.difficulty,
            discount_model=s.discount,
            shelf_model=shelf_model,
            refresh_count=refresh_count,
            max_refreshes=max_ref,
            refresh_available=allow,
            remaining_shops=1 + s.remaining_shops,
            coin_retention_value_fn=ret,
            owned_unit_ids=s.owned_unit_ids,
            owned_relic_ids=s.relic_ids,
            score_remainder=s.score_remainder,
            future_refresh_available=s.future_refresh_available,
            future_max_refreshes=s.future_max_refreshes,
            future_shelf_models=s.future_shop_models,
            future_gold_inflows=s.future_gold_inflows,
            fixed_bought_mask=fixed_mask,
            gold_step=eff_shop_step,
        )

    def _choose_event_with_forecast(
        self,
        ctx,
        state,
        event,
        suffix,
        *,
        nonshop_ticks=None,
        shop_gold_step_override: int | None = None,
    ):
        if shop_gold_step_override is not None:
            eff_shop_step = shop_gold_step_override
        elif ctx.active_shop_gold_step is not None:
            eff_shop_step = ctx.active_shop_gold_step
        else:
            eff_shop_step = state.shop_gold_step or self.shop_gold_step
        s = self._enrich_horizon_state(ctx, state, suffix, shop_gold_step_override=eff_shop_step)
        shelf_model = s.future_shop_models[0] if s.future_shop_models else ctx.episode.shelf_model
        max_ref = self._valuation_max_refreshes(ctx, s, suffix)
        shop_curve = (
            self._fast_shop_curve(ctx, s, shelf_model)
            if (self.use_regional_shops and self.target_score == 0)
            else None
        )
        shop_dist_fn = (
            self._fast_shop_distribution_fn(ctx, s, shelf_model)
            if (self.target_score > 0 and s.shop_gold_step > 1)
            else None
        )
        ticks = (
            nonshop_ticks
            if nonshop_ticks is not None
            else ctx.future_nonshop_ticks(suffix, default_specs=self._planning_defaults(ctx, s))
        )
        # Condition future forced named-choice credits (e.g. LINK(77)) on each candidate leaf's
        # owned_unit_ids / relic_ids so events do not prefer duplicate unit 77 over fresh unit 88.
        eff_coll_profile = self.economy_profile if not self._is_legacy_on_macro(ctx) else None
        forced_slots = _suffix_forced_named_slots(ctx, suffix, eff_coll_profile)
        if forced_slots and isinstance(event, int) and event in ctx.events:
            rate = ctx.settings.score_rates[s.difficulty]
            u_ticks = ctx.settings.unit_pts * rate
            r_ticks = ctx.settings.relic_pts * rate
            ev_u_ids, ev_r_ids = _event_tree_named_ids(ctx.events, event)
            max_deduct = _forced_dup_deduction_ticks(
                forced_slots,
                s.owned_unit_ids | ev_u_ids,
                set(s.relic_ids) | ev_r_ids,
                u_ticks,
                r_ticks,
            )
            if max_deduct > 0:
                shifted: dict[int, list[float]] = defaultdict(list)
                for t_val, prob in ticks.items():
                    if prob:
                        shifted[max(0, t_val - max_deduct)].append(prob)
                ticks = _normalize_pmf_dict({k: fsum(ps) for k, ps in shifted.items()})

                def _saved_ticks(st: PlanningState) -> int:
                    return max_deduct - _forced_dup_deduction_ticks(
                        forced_slots, st.owned_unit_ids, st.relic_ids, u_ticks, r_ticks
                    )

                if self.target_score == 0:
                    base_curve = shop_curve

                    def _wrapped_curve(st: PlanningState) -> float:
                        sv = _saved_ticks(st)
                        sv_pts, sv_rem = divmod(sv, 100)
                        carry, rem2 = divmod(st.score_remainder + sv_rem, 100)
                        st2 = st if rem2 == st.score_remainder else replace(st, score_remainder=rem2)
                        if base_curve is not None:
                            base_v = base_curve(st2)
                        elif st2.remaining_shops <= 0:
                            base_v = 0.0
                        else:
                            base_v = gold_to_pts_curve(
                                st2.gold,
                                st2.remaining_shops,
                                ctx.settings,
                                st2.difficulty,
                                discount_model=st2.discount,
                                shelf_model=shelf_model,
                                max_refreshes=max_ref,
                                owned_unit_ids=st2.owned_unit_ids,
                                owned_relic_ids=st2.relic_ids,
                                score_remainder=st2.score_remainder,
                                future_refresh_available=st2.future_refresh_available,
                                future_max_refreshes=st2.future_max_refreshes,
                                future_shelf_models=st2.future_shop_models,
                                future_gold_inflows=st2.future_gold_inflows,
                                gold_step=st2.shop_gold_step,
                            )
                        return base_v + sv_pts + carry

                    shop_curve = _wrapped_curve
                else:
                    base_dist = shop_dist_fn

                    def _wrapped_dist(st: PlanningState) -> dict[int, float]:
                        sv = _saved_ticks(st)
                        sv_pts, sv_rem = divmod(sv, 100)
                        carry, rem2 = divmod(st.score_remainder + sv_rem, 100)
                        st2 = st if rem2 == st.score_remainder else replace(st, score_remainder=rem2)
                        if base_dist is not None:
                            pmf = base_dist(st2)
                        elif st2.remaining_shops <= 0:
                            pmf = {0: 1.0}
                        else:
                            pmf = shop_score_distribution(
                                st2.gold,
                                st2.remaining_shops,
                                ctx.settings,
                                st2.difficulty,
                                discount_model=st2.discount,
                                shelf_model=shelf_model,
                                max_refreshes=max_ref,
                                owned_unit_ids=st2.owned_unit_ids,
                                owned_relic_ids=st2.relic_ids,
                                score_remainder=st2.score_remainder,
                                future_refresh_available=st2.future_refresh_available,
                                future_max_refreshes=st2.future_max_refreshes,
                                future_shelf_models=st2.future_shop_models,
                                future_gold_inflows=st2.future_gold_inflows,
                                gold_step=st2.shop_gold_step,
                            )
                        shift = sv_pts + carry
                        return pmf if shift == 0 else {pts + shift: p for pts, p in pmf.items()}

                    shop_dist_fn = _wrapped_dist

        choices = evaluate_event_options(
            s,
            event,
            self.estimator,
            self.deduct_condition_principal,
            event_tree=ctx.events,
            settings=ctx.settings,
            catalog=ctx.catalog,
            shelf_model=shelf_model,
            shop_curve=shop_curve,
            shop_distribution_fn=shop_dist_fn,
            target_score=self.target_score,
            lambda_rate=self.lambda_rate,
            future_score_ticks_distribution=ticks,
            max_refreshes=max_ref,
        )
        return choices[0] if choices else None

    def choose_event(self, ctx, state, event, suffix):
        return self._choose_event_with_forecast(ctx, state, event, suffix)


def make_macro_optimized_policy(
    profile: MacroEconomyProfile = DEFAULT_MACRO_ECONOMY,
    *,
    target_score: int = 0,
    lambda_rate: float = 0.0,
    gold_bucket_size: int = 50,
    shop_gold_step: int = 50,
    estimator: BattlePassEstimator | None = None,
    deduct_condition_principal: bool = True,
    use_regional_shops: bool = True,
    use_score_ceiling_gate: bool = True,
) -> PathBReplayPolicy:
    """Build the upgraded macro-economy Path B DP policy for 5-area Labyrinth planning."""
    return PathBReplayPolicy(
        target_score=target_score,
        lambda_rate=lambda_rate,
        estimator=estimator or HeuristicBattlePassEstimator(),
        deduct_condition_principal=deduct_condition_principal,
        economy_profile=profile,
        gold_bucket_size=gold_bucket_size,
        shop_gold_step=shop_gold_step,
        use_regional_shops=use_regional_shops,
        use_score_ceiling_gate=use_score_ceiling_gate,
    )


@dataclass
class BaselineHeuristicPolicy:
    """Always enters, favors easy fights, takes the first offered reward and never refreshes."""
    deduct_condition_principal: bool = True

    def choose_route(self, ctx, state, starts):
        priorities = (BlockType.LINK, BlockType.RELIC, BlockType.NORMAL_BATTLE, BlockType.SHOP, BlockType.EVENT)
        rank = {kind: i for i, kind in enumerate(priorities)}
        route = []
        while starts:
            i = min(starts, key=lambda n: (rank.get(ctx.graph.nodes[n].block_type, len(rank)), n))
            route.append(ctx.graph.nodes[i])
            starts = ctx.graph.children[i]
        return RouteChoice(tuple(route))

    def choose_reward(self, ctx, state, choices, relic):
        return choices[0]

    def choose_shop(self, ctx, state, shelf, refresh_count, allow):
        purchases = clearance_ladder(shelf, state.gold, ctx.settings, state.difficulty, discount_model=state.discount)
        remaining = state.gold - sum(state.discount.price(it.base_price) for it in purchases)
        indices = list(range(len(shelf)))
        used = []
        for item in purchases:
            i = next(i for i in indices if shelf[i] == item)
            used.append(i)
            indices.remove(i)
        points = sum((ctx.settings.relic_pts if it.is_relic else ctx.settings.unit_pts) * it.collection_count
                     for it in purchases) * ctx.settings.score_rates[state.difficulty] // 100
        return ShopPlanResult(purchases, tuple(used), remaining, False, 0, points, points)

    def choose_event(self, ctx, state, event, suffix):
        choices = evaluate_event_options(state, event, ctx.truth_estimator, self.deduct_condition_principal,
                                         event_tree=ctx.events, settings=ctx.settings, catalog=ctx.catalog,
                                         shelf_model=ctx.episode.shelf_model, first_continuation=True)
        feasible = {choice.candidate_id: choice for choice in choices}
        return next((feasible[o.choice_id] for o in ctx.events[event] if o.choice_id in feasible), None)


@dataclass(frozen=True)
class EpisodeOutcome:
    episode_id: str
    status: str
    final_score: int  # settled score, zero for any non-clear
    ledger_score: int  # audit value of the counters even on unsuccessful attempts
    elapsed_sec: float
    counts: ScoreCounts
    state: PlanningState
    visited_blocks: tuple[int, ...]
    event_choices: tuple[int, ...]
    shop_refreshes: int
    reason: str


def _draw(weighted, roll):
    if not 0 <= roll < 1:
        raise ValueError("recorded random quantile outside [0, 1)")
    pos = roll * fsum(p for p, _ in weighted)
    for weight, value in weighted:
        pos -= weight
        if pos < 0:
            return value
    return weighted[-1][1]


def _event_leaf(candidate, rolls, rng):
    leaves = candidate.outcomes
    depth = 0
    while len(leaves) > 1:
        groups = defaultdict(list)
        for leaf in leaves:
            groups[leaf.branch_indices[depth]].append(leaf)
        weighted = [(fsum(o.probability for o in group), group) for group in groups.values()]
        leaves = _draw(weighted, rolls[depth] if depth < len(rolls) else rng.random())
        depth += 1
    return leaves[0]


def _wallet_shelf(shelf, state, *, dedup_relics: bool = True):
    out = []
    for it in shelf:
        if not it.is_relic and it.unit_id is not None and it.unit_id in state.owned_unit_ids:
            if it.collection_count <= 1:
                out.append(replace(it, collection_count=0))
            else:
                # Deduct only the 1 already-owned named duplicate; clear unit_id so shop_dp/_shop
                # do not deduct the same duplicate a second time.
                out.append(replace(it, unit_id=None, collection_count=it.collection_count - 1))
        elif dedup_relics and it.is_relic and it.relic_id is not None and it.relic_id in state.relic_ids:
            if it.collection_count <= 1:
                out.append(replace(it, collection_count=0))
            else:
                out.append(replace(it, relic_id=None, collection_count=it.collection_count - 1))
        else:
            out.append(it)
    return tuple(out)


def _shop(ctx, policy, node, state, rng):
    data = ctx.data(node)
    profile = ctx.economy_profile
    area_spec = profile.shop_spec_for_area(node.area) if profile is not None else None
    allow, max_ref = _node_shop_refresh_caps(ctx, node, profile)
    count = 0
    fixed_bought_mask = 0
    ctx.current_shop_node = node
    ctx.current_fixed_bought_mask = 0
    try:
        while True:
            if count < len(data.shop_shelves):
                raw_shelf = data.shop_shelves[count]
            elif area_spec is not None:
                model = _cached_regional_shelf_model(
                    profile, node.area, True, area_spec.fixed_relic_slots > 0,
                )
                raw_shelf = _draw(model.shelves, rng.random())
            else:
                raw_shelf = _draw(ctx.episode.shelf_model.shelves, rng.random())
            if fixed_bought_mask:
                raw_shelf = tuple(
                    it for it in raw_shelf
                    if it.fixed_slot_id is None or not (fixed_bought_mask & (1 << it.fixed_slot_id))
                )
            shelf = _wallet_shelf(raw_shelf, state, dedup_relics=True)
            ctx.current_fixed_bought_mask = fixed_bought_mask
            plan = policy.choose_shop(ctx, state, shelf, count, allow)
            state = replace(state, gold=plan.gold_remaining)
            for it in plan.purchases:
                if it.fixed_slot_id is not None:
                    fixed_bought_mask |= 1 << it.fixed_slot_id
                if it.is_relic:
                    if it.relic_id is not None and it.collection_count > 0:
                        is_new = it.relic_id not in state.relic_ids
                        ids = (it.relic_id,) if is_new else ()
                        anon = max(0, it.collection_count - 1)
                    else:
                        ids = ()
                        anon = it.collection_count
                    state = award_collections(state, ctx.settings, relic_ids=ids,
                                              new_relics=anon, catalog=ctx.catalog)
                else:
                    if it.unit_id is not None and it.collection_count > 0:
                        is_new = it.unit_id not in state.owned_unit_ids
                        ids = (it.unit_id,) if is_new else ()
                        anon = max(0, it.collection_count - 1)
                    else:
                        ids = ()
                        anon = it.collection_count
                    state = award_collections(state, ctx.settings, unit_ids=ids, new_units=anon)
            if not plan.should_refresh:
                return state, count
            if (
                not allow
                or count >= len(ctx.settings.shop_refresh_costs)
                or (max_ref is not None and count >= max_ref)
            ):
                raise ValueError("policy chose an unavailable shop refresh")
            fee = ctx.settings.shop_refresh_costs[count]
            state = replace(state, gold=state.gold - fee)
            count += 1
    finally:
        ctx.current_shop_node = None
        ctx.current_fixed_bought_mask = 0


def _initial_ledger(episode, settings, profile: MacroEconomyProfile | None = None):
    state = replace(episode.initial_state, difficulty=episode.difficulty)
    counts = episode.initial_counts or ScoreCounts(units=state.unit_count, relics=state.relic_count)
    if counts.units < state.unit_count or counts.relics < state.relic_count:
        raise ValueError("initial ledger omits owned inventory")
    if profile is not None and not episode.guild_bonuses_applied:
        guild = profile.guild
        open_u, open_r, open_g, open_u_ids, open_r_ids = profile.opening_resources()
        new_owned = state.owned_unit_ids | frozenset(open_u_ids)
        new_relics = state.relic_ids + tuple(r for r in open_r_ids if r not in state.relic_ids)
        add_u = max(len(new_owned) - len(state.owned_unit_ids), open_u)
        add_r = max(len(new_relics) - len(state.relic_ids), open_r)
        state = replace(
            state,
            gold=state.gold + open_g,
            owned_unit_ids=new_owned,
            relic_ids=new_relics,
            has_enhance_node_21=profile.has_enhance_node_21,
            has_enhance_node_41=profile.has_enhance_node_41,
            extra_discount_pct=max(state.extra_discount_pct, guild.extra_shop_discount_pct),
            gold_income_multiplier=guild.gold_income_multiplier,
        )
        counts = replace(
            counts,
            units=counts.units + add_u,
            relics=counts.relics + add_r,
        )
    base = base_score(settings, counts)
    pts, rem = divmod(base * settings.score_rates[state.difficulty], 100)
    state = replace(state, unidentified_units=counts.units - len(state.owned_unit_ids),
                    unidentified_relics=counts.relics - len(state.relic_ids), confirmed_pts=pts, score_remainder=rem)
    blocks = counts.blocks_cleared
    if isinstance(blocks, int):
        # Integer counts were accepted by base_score only for a uniform per-block price.
        blocks = {min(settings.block_pts): blocks} if blocks else {}
    elif not isinstance(blocks, dict):
        blocks = dict(Counter(blocks))
    return state, replace(counts, areas_cleared=counts.area_ids(settings), blocks_cleared=dict(blocks))


def run_episode(episode: MapReplayEpisode, policy: ReplayPolicy, settings: ScoreSettings = DEFAULT_SETTINGS,
                *, seed: int = 0, catalog: FeatureCatalog | None = None,
                truth_estimator: BattlePassEstimator | None = None,
                economy_profile: MacroEconomyProfile | None = None) -> EpisodeOutcome:
    if episode.desktop_attempts is not None and not episode.initial_gold_known:
        raise ValueError("Desktop replay has no confirmed opening balance")
    graph = build_route_graph(episode.nodes)
    if episode.restart_time_sec < 0:
        raise ValueError("negative restart duration")
    profile = economy_profile if economy_profile is not None else episode.economy_profile
    defaults = _build_episode_defaults(graph, episode, settings, profile)
    base_events = macro_event_tree(profile) if profile is not None else default_event_tree()
    ctx = ReplayContext(episode, graph, settings, catalog, truth_estimator or HeuristicBattlePassEstimator(catalog),
                        defaults, {**base_events, **episode.event_tree}, economy_profile=profile)
    state, counts = _initial_ledger(episode, settings, profile)
    if catalog and state.relic_ids and not any(state.mark_stacks):
        state = replace(state, mark_stacks=tuple(catalog.mark_stacks_for_relics(list(state.relic_ids))))
    visited, events = [], []
    refreshes = 0
    elapsed = 0.0
    starts = graph.starts

    def finish(status, reason=""):
        ledger = compute_final_score(settings, episode.difficulty, counts)
        if profile is not None and status == "clear":
            if counts.units != state.unit_count or counts.relics != state.relic_count:
                raise RuntimeError("macro ledger collection count mismatch")
            expected_ticks = base_score(settings, counts) * settings.score_rates[state.difficulty]
            actual_ticks = 100 * state.confirmed_pts + state.score_remainder
            if actual_ticks != expected_ticks or ledger != state.confirmed_pts:
                raise RuntimeError(
                    f"macro ledger score mismatch: state={actual_ticks} vs official={expected_ticks}"
                )
        return EpisodeOutcome(episode.episode_id, status, ledger if status == "clear" else 0, ledger,
                              elapsed, counts, state, tuple(visited), tuple(events), refreshes, reason)

    while starts:
        decision = policy.choose_route(ctx, state, starts)
        if decision.retire:
            elapsed += episode.restart_time_sec
            return finish("midrun_retire" if visited else "opening_reroll", decision.reason)
        node, *suffix = decision.route
        i = node.block_id
        if i not in starts:
            raise ValueError(f"policy selected unreachable block {i}")
        visited.append(i)
        data = ctx.data(node)
        ctx.current_suffix = tuple(suffix)
        state = ctx.inventory_horizon(state, suffix)
        spec = ctx.battle_spec(node, state, ctx.truth_estimator)
        boss, nonboss = battle_flags(node, spec)
        # Node-local streams keep shared observations paired when two policies take different paths.
        stream = f"{seed}/{episode.episode_id}/{i}/"
        rng = Random(stream + "battle")
        attempt = 0
        while True:
            run = None
            if attempt < len(data.battle_results):
                run = data.battle_results[attempt]
            elif boss or nonboss:
                observed = ctx.matching_runs(node, state)
                if observed:
                    run = rng.choice(observed)
            won = run.outcome_class == OUTCOME_WIN if run else rng.random() < spec.win_prob
            seconds = spec.expected_time_sec if won or spec.fail_time_sec is None else spec.fail_time_sec
            elapsed += run.elapsed_sec if run and run.elapsed_sec is not None else seconds
            if won:
                break
            if not nonboss or not state.revive.can_prevent_defeat(boss):
                return finish("wipe", f"节点 {i} 未通过")
            state = replace(state, revive_used_count=state.revive.apply_battle_loss(boss).used_count)
            attempt += 1

        include_start = True if profile is None else profile.count_start_block
        delta = node_score_counts(node, i in graph.area_ends, include_start_block=include_start)
        blocks = dict(counts.blocks_cleared)
        if node.block_type not in (BlockType.CLEAR, BlockType.UNKNOWN) and (
            include_start or node.block_type != BlockType.START
        ):
            blocks[node.area] = blocks.get(node.area, 0) + 1
        counts = replace(counts, areas_cleared=counts.areas_cleared | delta.area_ids(settings), blocks_cleared=blocks,
                         normal_wins=counts.normal_wins + delta.normal_wins, ex_wins=counts.ex_wins + delta.ex_wins,
                         boss_wins=counts.boss_wins + delta.boss_wins)
        pts, rem = divmod(base_score(settings, counts) * settings.score_rates[state.difficulty], 100)
        gold = spec.gold_delta if data.gold_delta is None else data.gold_delta
        state = replace(state, confirmed_pts=pts, score_remainder=rem, gold=state.gold + gold)
        total_units, total_relics = _node_collection_totals(node, data, profile)
        for choices, relic, total_count in ((data.role_choices, False, total_units),
                                            (data.relic_choices, True, total_relics)):
            remaining = total_count
            if choices and remaining > 0:
                chosen = policy.choose_reward(ctx, state, choices, relic)
                if chosen not in choices:
                    raise ValueError("policy selected an unavailable reward")
                state = award_collections(state, settings, relic_ids=(chosen,) if relic else (),
                                          unit_ids=() if relic else (chosen,), catalog=catalog)
                remaining -= 1
            if remaining > 0:
                state = award_collections(state, settings,
                                          new_relics=remaining if relic else 0,
                                          new_units=0 if relic else remaining)
        if node.block_type == BlockType.SHOP:
            state, n = _shop(ctx, policy, node, state, Random(stream + "shop"))
            refreshes += n
        event = data.event_id or node.quest_id
        if node.block_type == BlockType.EVENT and event in ctx.events:
            candidate = policy.choose_event(ctx, state, event, suffix)
            if candidate is not None:
                leaf = _event_leaf(candidate, data.event_rolls, Random(stream + "event"))
                events.extend(leaf.choices)
                state, elapsed = leaf.state, elapsed + leaf.elapsed_sec
        counts = replace(counts, units=state.unit_count, relics=state.relic_count)
        ctx.last_visited_block = i
        if i in graph.clear_ends:
            return finish("clear")
        starts = graph.children[i]
    return finish("wipe", "地图在通关出口前中断")


@dataclass(frozen=True)
class BenchmarkReport:
    total_attempts: int
    clears: int
    wipes: int
    opening_rerolls: int
    midrun_retires: int
    expected_score: float
    p_ge_50k: float
    p_ge_53k: float
    clear_rate: float
    abandon_rate: float
    mean_time_per_target_hit_sec: float
    mean_time_per_attempt_sec: float
    target_score: int
    target_hits: int

    @classmethod
    def from_outcomes(cls, outcomes: Iterable[EpisodeOutcome], target_score: int = 53000) -> BenchmarkReport:
        rows = tuple(outcomes)
        n = len(rows)
        counts = Counter(o.status for o in rows)
        if counts.keys() - {"clear", "wipe", "opening_reroll", "midrun_retire"}:
            raise ValueError("unknown attempt status")
        total_time = fsum(o.elapsed_sec for o in rows)
        settled = [o.final_score for o in rows if o.status == "clear"]
        hits = sum(s >= target_score for s in settled)
        denominator = n or 1
        abandons = counts["opening_reroll"] + counts["midrun_retire"]
        return cls(n, counts["clear"], counts["wipe"], counts["opening_reroll"], counts["midrun_retire"],
                   sum(settled) / denominator, sum(s >= 50000 for s in settled) / denominator,
                   sum(s >= 53000 for s in settled) / denominator, counts["clear"] / denominator,
                   abandons / denominator, total_time / hits if hits else inf, total_time / denominator,
                   target_score, hits)


def run_benchmark(episodes: Iterable[MapReplayEpisode], policy: ReplayPolicy, settings: ScoreSettings = DEFAULT_SETTINGS,
                  *, repeats: int = 1, seed: int = 0, target_score: int | None = None,
                  catalog: FeatureCatalog | None = None,
                  economy_profile: MacroEconomyProfile | None = None) -> BenchmarkReport:
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if target_score is None:
        target_score = getattr(policy, "target_score", 0) or 53000
    maps = tuple(episodes)
    outcomes = (
        run_episode(
            ep,
            policy,
            settings,
            seed=seed + r * len(maps) + i,
            catalog=catalog,
            economy_profile=economy_profile,
        )
        for r in range(repeats)
        for i, ep in enumerate(maps)
    )
    return BenchmarkReport.from_outcomes(outcomes, target_score)


def compare_policies(episodes: Iterable[MapReplayEpisode], path_b: PathBReplayPolicy | None = None,
                     settings: ScoreSettings = DEFAULT_SETTINGS, *,
                     economy_profile: MacroEconomyProfile | None = None,
                     **kwargs) -> dict[str, BenchmarkReport]:
    maps = tuple(episodes)
    path_b = path_b or PathBReplayPolicy(economy_profile=economy_profile)
    kwargs.setdefault("target_score", path_b.target_score or 53000)
    return {
        name: run_benchmark(maps, policy, settings, economy_profile=economy_profile, **kwargs)
        for name, policy in (
            ("path_b", path_b),
            ("baseline", BaselineHeuristicPolicy(path_b.deduct_condition_principal)),
        )
    }
