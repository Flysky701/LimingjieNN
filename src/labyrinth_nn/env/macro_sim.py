"""Clean-room offline PCR Labyrinth (CN Difficulty 5) 5-area macro overworld simulator.

Pure Python standard library implementation calibrated to ``master_cn.db``:
- Exact per-area column structure ``(6, 7, 7, 8, 8)`` = 36 columns (5 ``START`` + 31 playable tiles).
- Per-column fixed map template aligned with ``labyrinth_map_bg_data`` and canonical floor
  requirements, enforcing strictly ``0 / 1 / 1 / 2 / 2`` EX battle columns (at most 6 EX per run).
- Per-area root event pools across Areas 1–5 covering all 16 ``master_cn.db`` root events
  (``1101~1105``, ``1107~1113``, ``1117``, ``1314~1316``) plus 6 continuation stages.
- Guild opening resources per ``labyrinth_enter_guild`` + ``labyrinth_enter_reward`` + enhance
  nodes ``#11/#21/#31/#41`` (universal baseline 3 units + 2 relics + 2,000 gold; Saren Orphanage
  receives its -10% shop discount directly from starting with relic ``40003`` without stacking
  ``extra_discount_pct``).
- Per-region 6-slot shop shelves (including Area 4 persistent fixed 4-star relics), paired battle
  observations, battle gold payouts, and event rolls for A/B strategy benchmarking.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import fsum, isfinite, log
from random import Random

from labyrinth_nn.env.run_env import BattleObservation, MapReplayEpisode, NodeReplayData
from labyrinth_nn.planning.economy import (
    AREA_EVENT_POOLS,
    MacroEconomyProfile,
    RegionalShopSpec,
    battle_gold_reward,
    event_pool_for_area,
    guild_economy_for,
)
from labyrinth_nn.planning.marginal_eval import BattleExam, PlanningState, macro_event_tree
from labyrinth_nn.planning.route_dp import BlockType, MapNode
from labyrinth_nn.planning.scoring import ScoreCounts
from labyrinth_nn.planning.shop_dp import DEFAULT_SHELVES, ShopItem, ShopItemKind

# Exact column counts from master_cn.db (labyrinth_map_bg_data): 5 START + 31 playable tiles = 36.
REAL_AREA_COLUMN_COUNTS: tuple[int, ...] = (6, 7, 7, 8, 8)

# Strict maximum EX battle columns per floor (total max 6 EX across Areas 1..5).
AREA_EX_LIMITS: dict[int, int] = {1: 0, 2: 1, 3: 1, 4: 2, 5: 2}


@dataclass(frozen=True)
class ColumnTemplate:
    """Fixed per-column block composition rule for one column of a Labyrinth floor."""

    required_types: tuple[int, ...]
    side_pool: tuple[tuple[int, float], ...] = ()
    fixed_rows: int | None = None
    is_ex_column: bool = False

    def __post_init__(self) -> None:
        req = tuple(int(k) for k in self.required_types)
        if not req:
            raise ValueError("ColumnTemplate.required_types must not be empty")
        object.__setattr__(self, "required_types", req)
        pool = tuple((int(k), float(w)) for k, w in self.side_pool)
        if pool and (any(not isfinite(w) or w < 0.0 for _, w in pool) or fsum(w for _, w in pool) <= 0.0):
            raise ValueError("ColumnTemplate.side_pool weights must be finite, nonnegative, and sum > 0")
        if any(k == int(BlockType.EX_BATTLE) for k, _ in pool):
            raise ValueError("EX_BATTLE must only appear via required_types on designated EX columns")
        object.__setattr__(self, "side_pool", pool)
        if self.fixed_rows is not None and self.fixed_rows < len(req):
            raise ValueError("fixed_rows cannot be smaller than len(required_types)")


_START = int(BlockType.START)
_NORMAL = int(BlockType.NORMAL_BATTLE)
_EX = int(BlockType.EX_BATTLE)
_LINK = int(BlockType.LINK)
_EVENT = int(BlockType.EVENT)
_RELIC = int(BlockType.RELIC)
_SHOP = int(BlockType.SHOP)
_BOSS = int(BlockType.BOSS)

# Canonical 5-area (6/7/7/8/8) per-column fixed templates aligned with master_cn.db & RouteSearch.kt.
# EX columns: Area 1 = none (0), Area 2 = col 5 (1), Area 3 = col 5 (1),
#             Area 4 = cols 3 & 5 (2), Area 5 = cols 4 & 6 (2). Total = 6 EX max.
DEFAULT_AREA_COLUMN_TEMPLATES: dict[int, tuple[ColumnTemplate, ...]] = {
    1: (
        ColumnTemplate((_START,), fixed_rows=1),
        ColumnTemplate((_NORMAL,), ((_NORMAL, 0.55), (_EVENT, 0.25), (_RELIC, 0.20))),
        ColumnTemplate((_LINK,), ((_EVENT, 0.35), (_NORMAL, 0.35), (_RELIC, 0.30))),
        ColumnTemplate((_NORMAL,), ((_EVENT, 0.35), (_RELIC, 0.35), (_LINK, 0.30))),
        ColumnTemplate((_LINK,), ((_RELIC, 0.40), (_EVENT, 0.30), (_NORMAL, 0.30))),
        ColumnTemplate((_RELIC,), fixed_rows=1),
    ),
    2: (
        ColumnTemplate((_START,), fixed_rows=1),
        ColumnTemplate((_LINK,), ((_NORMAL, 0.40), (_EVENT, 0.30), (_RELIC, 0.30))),
        ColumnTemplate((_NORMAL,), ((_EVENT, 0.40), (_RELIC, 0.30), (_LINK, 0.30))),
        ColumnTemplate((_RELIC, _SHOP), ((_EVENT, 0.55), (_NORMAL, 0.45))),
        ColumnTemplate((_EX,), ((_NORMAL, 0.45), (_EVENT, 0.30), (_RELIC, 0.25)), is_ex_column=True),
        ColumnTemplate((_LINK,), ((_NORMAL, 0.40), (_RELIC, 0.35), (_EVENT, 0.25))),
        ColumnTemplate((_RELIC,), fixed_rows=1),
    ),
    3: (
        ColumnTemplate((_START,), fixed_rows=1),
        ColumnTemplate((_NORMAL,), ((_EVENT, 0.35), (_LINK, 0.35), (_RELIC, 0.30))),
        ColumnTemplate((_RELIC, _EVENT), ((_NORMAL, 0.50), (_LINK, 0.50))),
        ColumnTemplate((_LINK,), ((_NORMAL, 0.40), (_RELIC, 0.35), (_EVENT, 0.25))),
        ColumnTemplate((_EX,), ((_NORMAL, 0.45), (_EVENT, 0.30), (_RELIC, 0.25)), is_ex_column=True),
        ColumnTemplate((_SHOP,), fixed_rows=1),
        ColumnTemplate((_BOSS,), fixed_rows=1),
    ),
    4: (
        ColumnTemplate((_START,), fixed_rows=1),
        ColumnTemplate((_LINK,), ((_NORMAL, 0.40), (_RELIC, 0.35), (_EVENT, 0.25))),
        ColumnTemplate((_EX,), ((_NORMAL, 0.40), (_LINK, 0.35), (_RELIC, 0.25)), is_ex_column=True),
        ColumnTemplate((_EVENT,), ((_RELIC, 0.40), (_NORMAL, 0.35), (_LINK, 0.25))),
        ColumnTemplate((_EX,), ((_NORMAL, 0.40), (_RELIC, 0.35), (_EVENT, 0.25)), is_ex_column=True),
        ColumnTemplate((_NORMAL,), ((_EVENT, 0.35), (_RELIC, 0.35), (_LINK, 0.30))),
        ColumnTemplate((_LINK,), ((_RELIC, 0.40), (_EVENT, 0.30), (_NORMAL, 0.30))),
        ColumnTemplate((_SHOP,), fixed_rows=1),
    ),
    5: (
        ColumnTemplate((_START,), fixed_rows=1),
        ColumnTemplate((_NORMAL,), ((_LINK, 0.40), (_EVENT, 0.35), (_RELIC, 0.25))),
        ColumnTemplate((_RELIC, _EVENT), ((_NORMAL, 0.50), (_LINK, 0.50))),
        ColumnTemplate((_EX,), ((_NORMAL, 0.40), (_LINK, 0.35), (_EVENT, 0.25)), is_ex_column=True),
        ColumnTemplate((_RELIC,), ((_EVENT, 0.40), (_LINK, 0.35), (_NORMAL, 0.25))),
        ColumnTemplate((_EX,), ((_NORMAL, 0.40), (_EVENT, 0.35), (_RELIC, 0.25)), is_ex_column=True),
        ColumnTemplate((_SHOP,), fixed_rows=1),
        ColumnTemplate((_BOSS,), fixed_rows=1),
    ),
}

# Fallback non-EX weights for custom non-standard area_column_counts overrides.
DEFAULT_AREA_NODE_WEIGHTS: tuple[tuple[int, tuple[tuple[int, float], ...]], ...] = (
    (1, ((_NORMAL, 0.38), (_LINK, 0.30), (_RELIC, 0.18), (_EVENT, 0.14))),
    (2, ((_NORMAL, 0.34), (_LINK, 0.28), (_RELIC, 0.22), (_EVENT, 0.16))),
    (3, ((_NORMAL, 0.32), (_LINK, 0.28), (_RELIC, 0.22), (_EVENT, 0.18))),
    (4, ((_NORMAL, 0.30), (_LINK, 0.30), (_RELIC, 0.22), (_EVENT, 0.18))),
    (5, ((_NORMAL, 0.30), (_LINK, 0.28), (_RELIC, 0.24), (_EVENT, 0.18))),
)

# Non-guild tactical relic pool for random RELIC / EX / Mid-Boss offers.
# Guild-exclusive relics (40001..40010, 50001..50010) NEVER drop on random map nodes.
_TACTICAL_RELIC_POOL: tuple[tuple[int, float], ...] = (
    (30001, 1.0),  # 元素涌动宝珠 (element bonus amplifier, non-guild 3-star relic)
)

_AREA4_FIXED_RELIC_BASE_ID = 49001


@dataclass(frozen=True)
class MacroSimConfig:
    """Configuration for real-device calibrated 5-area (6/7/7/8/8) PCR Labyrinth simulation."""

    difficulty: int = 5
    guild: str = "saren"
    target_score: int = 53000
    area_column_counts: tuple[int, ...] = REAL_AREA_COLUMN_COUNTS
    min_rows_per_col: int = 2
    max_rows_per_col: int = 3
    has_enhance_node_11: bool = True
    has_enhance_node_21: bool = True
    has_enhance_node_31: bool = True
    has_enhance_node_41: bool = True
    base_starting_units: int = 3
    base_starting_relics: int = 2
    base_starting_gold: int = 2000
    base_battle_power: float = 3.2
    area2_optional_shop_fork: bool = True
    area4_dual_ex_opportunity: bool = True
    area_node_weights: tuple[tuple[int, tuple[tuple[int, float], ...]], ...] = DEFAULT_AREA_NODE_WEIGHTS
    area_event_pools: tuple[tuple[int, tuple[int, ...]], ...] = tuple(sorted(AREA_EVENT_POOLS.items()))
    normal_win_prob: float = 0.998
    ex_win_prob: float = 0.982
    mid_boss_win_prob: float = 0.99
    final_boss_win_prob: float = 0.985
    normal_rem_sec_range: tuple[float, float] = (52.0, 74.0)
    ex_rem_sec_range: tuple[float, float] = (36.0, 62.0)
    mid_boss_rem_sec_range: tuple[float, float] = (28.0, 56.0)
    final_boss_rem_sec_range: tuple[float, float] = (14.0, 42.0)
    shop_max_refreshes: int = 2
    restart_time_sec: float = 15.0
    tactical_relic_offer_prob: float = 0.18
    duplicate_role_offer_prob: float = 0.20

    def __post_init__(self) -> None:
        if self.difficulty < 1:
            raise ValueError("difficulty must be >= 1")
        cols = tuple(int(c) for c in self.area_column_counts)
        if not cols or any(c < 2 for c in cols):
            raise ValueError("area_column_counts must be non-empty with each area having >= 2 columns")
        object.__setattr__(self, "area_column_counts", cols)

        if self.min_rows_per_col < 1 or self.max_rows_per_col < self.min_rows_per_col:
            raise ValueError("invalid min_rows_per_col / max_rows_per_col bounds")
        if min(
            self.target_score,
            self.base_starting_units,
            self.base_starting_relics,
            self.base_starting_gold,
            self.shop_max_refreshes,
        ) < 0:
            raise ValueError("negative integer simulation parameter")
        if not isfinite(self.base_battle_power) or not isfinite(self.restart_time_sec) or self.restart_time_sec < 0:
            raise ValueError("invalid base_battle_power or restart_time_sec")

        for prob_name in (
            "normal_win_prob",
            "ex_win_prob",
            "mid_boss_win_prob",
            "final_boss_win_prob",
            "tactical_relic_offer_prob",
            "duplicate_role_offer_prob",
        ):
            val = float(getattr(self, prob_name))
            if not isfinite(val) or not 0.0 <= val <= 1.0:
                raise ValueError(f"{prob_name} must be in [0, 1]")

        for rng_name in (
            "normal_rem_sec_range",
            "ex_rem_sec_range",
            "mid_boss_rem_sec_range",
            "final_boss_rem_sec_range",
        ):
            lo, hi = getattr(self, rng_name)
            if not (isfinite(lo) and isfinite(hi) and 0.0 <= lo <= hi):
                raise ValueError(f"invalid remaining time range for {rng_name}")
            object.__setattr__(self, rng_name, (float(lo), float(hi)))

        raw_weights = (
            self.area_node_weights.items()
            if isinstance(self.area_node_weights, Mapping)
            else self.area_node_weights
        )
        normalized: dict[int, tuple[tuple[int, float], ...]] = {}
        for area, pairs in raw_weights:
            area_int = int(area)
            items = tuple((int(k), float(w)) for k, w in (pairs.items() if isinstance(pairs, Mapping) else pairs))
            if not items or any(not isfinite(w) or w < 0.0 for _, w in items) or fsum(w for _, w in items) <= 0.0:
                raise ValueError(f"invalid node weights for area {area_int}")
            normalized[area_int] = items
        if not normalized:
            raise ValueError("area_node_weights must not be empty")
        object.__setattr__(self, "area_node_weights", tuple(sorted(normalized.items())))

        raw_pools = (
            self.area_event_pools.items()
            if isinstance(self.area_event_pools, Mapping)
            else self.area_event_pools
        )
        norm_pools: dict[int, tuple[int, ...]] = {}
        for area, eids in raw_pools:
            area_int = int(area)
            ev_tuple = tuple(int(e) for e in eids)
            if not ev_tuple:
                raise ValueError(f"event pool for area {area_int} must not be empty")
            norm_pools[area_int] = ev_tuple
        if not norm_pools:
            raise ValueError("area_event_pools must not be empty")
        object.__setattr__(self, "area_event_pools", tuple(sorted(norm_pools.items())))

    @property
    def total_steps(self) -> int:
        """Total visited map columns across all floors (36 = 5 START + 31 playable tiles)."""
        return sum(self.area_column_counts)

    @property
    def playable_steps(self) -> int:
        """Total scored non-START playable tiles across all floors (31 on canonical 6/7/7/8/8)."""
        return sum(c - 1 for c in self.area_column_counts)

    def build_economy_profile(self) -> MacroEconomyProfile:
        return MacroEconomyProfile(
            difficulty=self.difficulty,
            final_area=len(self.area_column_counts),
            guild=guild_economy_for(self.guild),
            has_enhance_node_11=self.has_enhance_node_11,
            has_enhance_node_21=self.has_enhance_node_21,
            has_enhance_node_31=self.has_enhance_node_31,
            has_enhance_node_41=self.has_enhance_node_41,
            count_start_block=False,
        )

    def node_weights_for_area(self, area: int) -> tuple[tuple[int, float], ...]:
        by_area = dict(self.area_node_weights)
        area_int = int(area)
        if area_int in by_area:
            return by_area[area_int]
        areas = [a for a, _ in self.area_node_weights]
        earlier = [a for a in areas if a <= area_int]
        chosen = earlier[-1] if earlier else areas[0]
        return by_area[chosen]

    def event_pool_for_area(self, area: int) -> tuple[int, ...]:
        by_area = dict(self.area_event_pools)
        area_int = int(area)
        if area_int in by_area:
            return by_area[area_int]
        return event_pool_for_area(area_int)


def _weighted_choice(rng: Random, weighted: Sequence[tuple[int, float]]) -> int:
    total = fsum(w for _, w in weighted)
    pos = rng.random() * total
    for item, weight in weighted:
        pos -= weight
        if pos < 0.0:
            return item
    return weighted[-1][0]


def _make_shop_item(kind: ShopItemKind | str, *, relic_id: int | None = None,
                    fixed_slot_id: int | None = None) -> ShopItem:
    return ShopItem(kind, relic_id=relic_id, fixed_slot_id=fixed_slot_id)


def sample_regional_shelf(
    spec: RegionalShopSpec,
    rng: Random,
    *,
    area: int,
    refresh_index: int = 0,
    fixed_relic_ids: Sequence[int] = (),
) -> tuple[ShopItem, ...]:
    """Sample one realized shop shelf according to ``spec`` (6-slot normal or Area 4 fixed+renewable)."""
    items: list[ShopItem] = []
    star_weights = (
        (1, spec.relic_star_probs[0]),
        (2, spec.relic_star_probs[1]),
        (3, spec.relic_star_probs[2]),
    )
    star_kinds = {
        1: ShopItemKind.RELIC_1STAR,
        2: ShopItemKind.RELIC_2STAR,
        3: ShopItemKind.RELIC_3STAR,
    }
    relic_base = 20000 + area * 1000 + refresh_index * 100
    for slot in range(spec.relic_slots):
        stars = _weighted_choice(rng, star_weights)
        items.append(_make_shop_item(star_kinds[stars], relic_id=relic_base + slot))

    for _ in range(spec.random_imprint_slots):
        items.append(_make_shop_item(ShopItemKind.RANDOM_IMPRINT))
    for _ in range(spec.choice_imprint_slots):
        items.append(_make_shop_item(ShopItemKind.CHOICE_IMPRINT))

    for slot_id in range(spec.fixed_relic_slots):
        fixed_rid = (
            fixed_relic_ids[slot_id]
            if slot_id < len(fixed_relic_ids)
            else _AREA4_FIXED_RELIC_BASE_ID + slot_id
        )
        items.append(
            _make_shop_item(
                spec.fixed_relic_kind,
                relic_id=fixed_rid,
                fixed_slot_id=slot_id,
            )
        )
    return tuple(items)


def _wire_column_edges(
    rng: Random,
    src_ids: Sequence[int],
    dst_ids: Sequence[int],
    *,
    forced_pair: tuple[int, int] | None = None,
) -> dict[int, tuple[int, ...]]:
    """Build planar-style non-crossing DAG edges with no dead-ends and no unreachable targets."""
    r1, r2 = len(src_ids), len(dst_ids)
    if r1 == 1:
        return {src_ids[0]: tuple(dst_ids)}
    if r2 == 1:
        return {sid: (dst_ids[0],) for sid in src_ids}

    edges: dict[int, list[int]] = {sid: [] for sid in src_ids}
    incoming: dict[int, int] = {did: 0 for did in dst_ids}

    def add(i: int, j: int) -> None:
        sid, did = src_ids[i], dst_ids[j]
        if did not in edges[sid]:
            edges[sid].append(did)
            incoming[did] += 1

    # Primary monotonic correspondence keeps rows aligned without full-bipartite collapse.
    for i in range(r1):
        j = round(i * (r2 - 1) / (r1 - 1))
        add(i, j)

    if forced_pair is not None:
        fi, fj = forced_pair
        add(fi, fj)

    # Guarantee every destination row has at least one parent.
    for j in range(r2):
        if incoming[dst_ids[j]] == 0:
            nearest = round(j * (r1 - 1) / (r2 - 1))
            candidates = sorted({nearest, max(0, nearest - 1), min(r1 - 1, nearest + 1)})
            add(rng.choice(candidates), j)

    # Add modest cross-branch connectivity (average out-degree ~1.5) while keeping forks meaningful.
    for i in range(r1):
        primary = round(i * (r2 - 1) / (r1 - 1))
        neighbors = [j for j in (primary - 1, primary + 1) if 0 <= j < r2 and dst_ids[j] not in edges[src_ids[i]]]
        if neighbors and rng.random() < 0.35:
            add(i, rng.choice(neighbors))

    return {sid: tuple(sorted(targets)) for sid, targets in edges.items()}


def _block_id(area: int, col: int, row: int) -> int:
    return area * 1000 + col * 10 + row


def _calibrated_required_power(win_prob: float, area: int, config: MacroSimConfig) -> float:
    clamped = min(0.994, max(0.05, win_prob))
    baseline_power = config.base_battle_power + 1.5 + min(60, config.base_starting_units) * 0.10
    return round(baseline_power - log(clamped / (1.0 - clamped)), 3)


def _sample_role_choices(
    rng: Random,
    next_unit_id: list[int],
    starting_unit_ids: tuple[int, ...],
    config: MacroSimConfig,
) -> tuple[int, ...]:
    fresh = [next_unit_id[0] + k for k in range(3)]
    next_unit_id[0] += 3
    if starting_unit_ids and rng.random() < config.duplicate_role_offer_prob:
        fresh[0] = rng.choice(starting_unit_ids)
    return tuple(fresh)


def _sample_relic_choices(
    rng: Random,
    next_relic_id: list[int],
    used_tactical: set[int],
    config: MacroSimConfig,
) -> tuple[int, ...]:
    choices = [next_relic_id[0] + k for k in range(3)]
    next_relic_id[0] += 3
    available_tactical = [(rid, w) for rid, w in _TACTICAL_RELIC_POOL if rid not in used_tactical]
    if available_tactical and rng.random() < config.tactical_relic_offer_prob:
        tactical_id = _weighted_choice(rng, available_tactical)
        used_tactical.add(tactical_id)
        slot = rng.randrange(len(choices))
        choices[slot] = tactical_id
    return tuple(choices)


def _sample_column_rows(
    rng: Random,
    template: ColumnTemplate,
    cfg: MacroSimConfig,
) -> list[int]:
    if template.fixed_rows is not None:
        rows = list(template.required_types)
        while len(rows) < template.fixed_rows:
            rows.append(_weighted_choice(rng, template.side_pool))
        return rows
    lo = max(cfg.min_rows_per_col, len(template.required_types))
    hi = max(lo, cfg.max_rows_per_col)
    n_rows = rng.randint(lo, hi)
    rows = list(template.required_types)
    while len(rows) < n_rows:
        rows.append(_weighted_choice(rng, template.side_pool))
    rng.shuffle(rows)
    return rows


def _build_floor_grid(
    rng: Random,
    area_idx: int,
    col_count: int,
    final_area: int,
    cfg: MacroSimConfig,
) -> tuple[dict[int, list[int]], dict[int, tuple[int, int]]]:
    """Generate per-column block types and forced dual-EX connector pairs for one floor."""
    col_types: dict[int, list[int]] = {}
    forced_pairs: dict[int, tuple[int, int]] = {}

    canonical = DEFAULT_AREA_COLUMN_TEMPLATES.get(area_idx)
    if canonical is not None and len(canonical) == col_count and final_area == 5:
        for col_idx, tmpl in enumerate(canonical, start=1):
            # Honor cfg.area2_optional_shop_fork=False by replacing Area 2 Col 4's SHOP fork with RELIC.
            if area_idx == 2 and col_idx == 4 and not cfg.area2_optional_shop_fork:
                tmpl = ColumnTemplate((_RELIC,), ((_EVENT, 0.40), (_NORMAL, 0.35), (_LINK, 0.25)))
            col_types[col_idx] = _sample_column_rows(rng, tmpl, cfg)

        # Guarantee dual-EX path reachability through the intervening column in Area 4 (3->4->5)
        # and Area 5 (4->5->6) when enabled.
        if cfg.area4_dual_ex_opportunity:
            if area_idx == 4:
                ex1_row = col_types[3].index(_EX)
                ex2_row = col_types[5].index(_EX)
                mid_row = col_types[4].index(_EVENT) if _EVENT in col_types[4] else 0
                forced_pairs[3] = (ex1_row, mid_row)
                forced_pairs[4] = (mid_row, ex2_row)
            elif area_idx == 5:
                ex1_row = col_types[4].index(_EX)
                ex2_row = col_types[6].index(_EX)
                mid_row = col_types[5].index(_RELIC) if _RELIC in col_types[5] else 0
                forced_pairs[4] = (ex1_row, mid_row)
                forced_pairs[5] = (mid_row, ex2_row)
        return col_types, forced_pairs

    # Fallback path for custom non-standard area_column_counts overrides while strictly honoring AREA_EX_LIMITS.
    weights = cfg.node_weights_for_area(area_idx)
    non_ex_weights = tuple((k, w) for k, w in weights if k != _EX) or weights
    max_ex_cols = AREA_EX_LIMITS.get(area_idx, 1)
    playable_cols = list(range(2, col_count + 1))
    fixed_cols: set[int] = {1}
    if area_idx == 3 and col_count >= 3:
        fixed_cols.update({col_count - 1, col_count})
    elif area_idx == final_area and col_count >= 3:
        fixed_cols.update({col_count - 1, col_count})
    elif area_idx == 4 and col_count >= 2:
        fixed_cols.add(col_count)
    elif area_idx in (1, 2) and col_count >= 2:
        fixed_cols.add(col_count)

    candidate_ex_cols = [c for c in playable_cols if c not in fixed_cols]
    chosen_ex_cols = set(candidate_ex_cols[-max_ex_cols:]) if max_ex_cols > 0 else set()

    for col in range(1, col_count + 1):
        if col == 1:
            col_types[col] = [_START]
        elif (area_idx == 3 or area_idx == final_area) and col == col_count - 1:
            col_types[col] = [_SHOP]
        elif (area_idx == 3 or area_idx == final_area) and col == col_count:
            col_types[col] = [_BOSS]
        elif area_idx == 4 and col == col_count:
            col_types[col] = [_SHOP]
        elif area_idx in (1, 2) and col == col_count:
            col_types[col] = [_RELIC]
        elif col in chosen_ex_cols:
            n_rows = rng.randint(cfg.min_rows_per_col, cfg.max_rows_per_col)
            rows = [_EX] + [_weighted_choice(rng, non_ex_weights) for _ in range(max(0, n_rows - 1))]
            rng.shuffle(rows)
            col_types[col] = rows
        else:
            n_rows = rng.randint(cfg.min_rows_per_col, cfg.max_rows_per_col)
            col_types[col] = [_weighted_choice(rng, non_ex_weights) for _ in range(n_rows)]
    return col_types, forced_pairs


def generate_macro_episode(
    seed: int,
    *,
    profile: MacroEconomyProfile | None = None,
    config: MacroSimConfig | None = None,
) -> MapReplayEpisode:
    """Deterministically generate one real-device calibrated 5-area (6/7/7/8/8) PCR Labyrinth episode."""
    cfg = config or MacroSimConfig()
    econ = profile or cfg.build_economy_profile()
    rng = Random(seed)

    final_area = len(cfg.area_column_counts)
    guild = econ.guild

    # Compute opening inventory from labyrinth_enter_guild baseline (3u + 2r + 2000g) + guild specifics,
    # while allowing explicit cfg.base_starting_* test overrides to shift the baseline cleanly.
    open_u, open_r, open_g, guild_unit_ids, guild_relic_ids = econ.opening_resources()
    delta_base_u = cfg.base_starting_units - guild.base_starting_units
    delta_base_r = cfg.base_starting_relics - guild.base_starting_relics
    delta_base_g = cfg.base_starting_gold - guild.base_starting_gold
    total_start_units = max(len(guild_unit_ids), open_u + delta_base_u)
    total_start_relics = max(len(guild_relic_ids), open_r + delta_base_r)
    start_gold = max(0, open_g + delta_base_g)

    start_unit_list: list[int] = list(guild_unit_ids)
    uid_cursor = 1001
    while len(start_unit_list) < total_start_units:
        if uid_cursor not in start_unit_list:
            start_unit_list.append(uid_cursor)
        uid_cursor += 1
    start_unit_ids = tuple(start_unit_list)

    start_relic_list: list[int] = list(guild_relic_ids)
    rid_cursor = 11001
    while len(start_relic_list) < total_start_relics:
        if rid_cursor not in start_relic_list:
            start_relic_list.append(rid_cursor)
        rid_cursor += 1
    start_relic_ids = tuple(start_relic_list)

    initial_state = PlanningState(
        difficulty=econ.difficulty,
        gold=start_gold,
        owned_unit_ids=frozenset(start_unit_ids),
        relic_ids=start_relic_ids,
        has_enhance_node_21=econ.has_enhance_node_21,
        has_enhance_node_41=econ.has_enhance_node_41,
        extra_discount_pct=guild.extra_shop_discount_pct,
        gold_income_multiplier=guild.gold_income_multiplier,
        battle_power=cfg.base_battle_power,
    )
    initial_counts = ScoreCounts(units=initial_state.unit_count, relics=initial_state.relic_count)

    # 1. Generate per-area column grids using the fixed real-device template (0/1/1/2/2 EX).
    grid_types: dict[tuple[int, int], list[int]] = {}
    forced_edges_by_area_col: dict[tuple[int, int], tuple[int, int]] = {}
    for area_idx, col_count in enumerate(cfg.area_column_counts, start=1):
        floor_cols, floor_forced = _build_floor_grid(rng, area_idx, col_count, final_area, cfg)
        for col, rows in floor_cols.items():
            grid_types[area_idx, col] = rows
        for col, pair in floor_forced.items():
            forced_edges_by_area_col[area_idx, col] = pair

    # 2. Wire intra-area DAG edges and create MapNodes + paired NodeReplayData.
    nodes: list[MapNode] = []
    node_data: dict[int, NodeReplayData] = {}
    next_unit_id = [1100]
    next_relic_id = [12001]
    used_tactical_relics: set[int] = set(start_relic_ids)

    for area_idx, col_count in enumerate(cfg.area_column_counts, start=1):
        area_events = cfg.event_pool_for_area(area_idx)
        col_block_ids = {
            col: [_block_id(area_idx, col, row) for row in range(len(grid_types[area_idx, col]))]
            for col in range(1, col_count + 1)
        }
        col_edges: dict[int, tuple[int, ...]] = {}
        for col in range(1, col_count):
            forced = forced_edges_by_area_col.get((area_idx, col))
            col_edges.update(_wire_column_edges(rng, col_block_ids[col], col_block_ids[col + 1], forced_pair=forced))

        for col in range(1, col_count + 1):
            is_last = col == col_count
            for row, kind in enumerate(grid_types[area_idx, col]):
                bid = col_block_ids[col][row]
                edges = () if is_last else col_edges[bid]
                quest_id: int | None = None
                data_kwargs: dict[str, object] = {}

                if kind in (_NORMAL, _EX, _BOSS):
                    quest_id = 90000 + bid
                    is_final_boss = kind == _BOSS and area_idx >= final_area
                    if kind == _NORMAL:
                        base_p = cfg.normal_win_prob
                        rem_lo, rem_hi = cfg.normal_rem_sec_range
                        jitter = rng.uniform(-0.01, 0.005)
                        weight_pts = 400.0
                    elif kind == _EX:
                        base_p = cfg.ex_win_prob
                        rem_lo, rem_hi = cfg.ex_rem_sec_range
                        jitter = rng.uniform(-0.03, 0.025)
                        weight_pts = 2600.0
                    elif is_final_boss:
                        base_p = cfg.final_boss_win_prob
                        rem_lo, rem_hi = cfg.final_boss_rem_sec_range
                        jitter = rng.uniform(-0.02, 0.02)
                        weight_pts = 4000.0
                    else:
                        base_p = cfg.mid_boss_win_prob
                        rem_lo, rem_hi = cfg.mid_boss_rem_sec_range
                        jitter = rng.uniform(-0.02, 0.02)
                        weight_pts = 4800.0

                    if base_p >= 1.0:
                        win_prob = 1.0
                    elif base_p <= 0.0:
                        win_prob = 0.0
                    else:
                        win_prob = min(0.999, max(0.50, base_p + jitter))
                    rem_sec = round(rng.uniform(rem_lo, rem_hi), 2)
                    elapsed_sec = round(max(1.0, econ.limit_time_sec - rem_sec), 2)
                    fail_sec = float(econ.fail_elapsed_sec)

                    # Pre-sample first attempt + revive retry so paired A/B policies see identical RNG.
                    attempts = []
                    for _ in range(2):
                        won = rng.random() < win_prob
                        attempts.append(BattleObservation(0 if won else 2, elapsed_sec if won else fail_sec))

                    boss_teams = 1 if (kind != _BOSS or is_final_boss or rng.random() < 0.85) else 2
                    gold_delta = battle_gold_reward(
                        kind,
                        area=area_idx,
                        final_area=econ.final_area,
                        rem_sec=rem_sec,
                        has_enhance_node_41=econ.has_enhance_node_41,
                        guild=guild,
                        boss_teams_used=boss_teams,
                        boss_team_gold_bonus=econ.boss_team_gold_bonus,
                    )
                    req_power = _calibrated_required_power(win_prob, area_idx, cfg)
                    data_kwargs["battle_results"] = tuple(attempts)
                    data_kwargs["gold_delta"] = gold_delta
                    data_kwargs["exam"] = BattleExam(
                        quest_id=quest_id,
                        weight_pts=weight_pts,
                        required_power=req_power,
                        is_boss=(kind == _BOSS),
                        expected_time_sec=elapsed_sec,
                    )

                    if kind in (_NORMAL, _EX) or (kind == _BOSS and not is_final_boss):
                        data_kwargs["role_choices"] = _sample_role_choices(rng, next_unit_id, start_unit_ids, cfg)
                    if kind == _EX or (kind == _BOSS and not is_final_boss):
                        data_kwargs["relic_choices"] = _sample_relic_choices(rng, next_relic_id, used_tactical_relics, cfg)

                elif kind == _LINK:
                    data_kwargs["role_choices"] = _sample_role_choices(rng, next_unit_id, start_unit_ids, cfg)

                elif kind == _RELIC:
                    data_kwargs["relic_choices"] = _sample_relic_choices(rng, next_relic_id, used_tactical_relics, cfg)

                elif kind == _SHOP:
                    shop_spec = econ.shop_spec_for_area(area_idx)
                    n_refreshes = min(cfg.shop_max_refreshes, shop_spec.max_refreshes)
                    fixed_ids = tuple(
                        _AREA4_FIXED_RELIC_BASE_ID + k for k in range(shop_spec.fixed_relic_slots)
                    )
                    shelves = tuple(
                        sample_regional_shelf(
                            shop_spec,
                            rng,
                            area=area_idx,
                            refresh_index=ref_idx,
                            fixed_relic_ids=fixed_ids,
                        )
                        for ref_idx in range(1 + n_refreshes)
                    )
                    data_kwargs["shop_shelves"] = shelves
                    data_kwargs["refresh_available"] = shop_spec.refresh_available

                elif kind == _EVENT:
                    event_id = rng.choice(area_events)
                    quest_id = event_id
                    data_kwargs["event_id"] = event_id
                    data_kwargs["event_rolls"] = (rng.random(), rng.random(), rng.random())

                nodes.append(
                    MapNode(
                        block_id=bid,
                        area=area_idx,
                        column=col,
                        row=row,
                        block_type=kind,
                        quest_id=quest_id,
                        next_block_ids=edges,
                        is_area_last_point=is_last,
                    )
                )
                if data_kwargs:
                    node_data[bid] = NodeReplayData(**data_kwargs)

    episode_event_tree = macro_event_tree(econ) if guild.gold_income_multiplier != 1.0 else {}

    return MapReplayEpisode(
        nodes=tuple(nodes),
        episode_id=f"macro_{guild.key}_d{econ.difficulty}_s{seed}",
        difficulty=econ.difficulty,
        initial_state=initial_state,
        initial_counts=initial_counts,
        node_data=node_data,
        shelf_model=DEFAULT_SHELVES,
        event_tree=episode_event_tree,
        restart_time_sec=cfg.restart_time_sec,
        max_refreshes=cfg.shop_max_refreshes,
        economy_profile=econ,
        guild_bonuses_applied=True,
    )


def generate_macro_dataset(
    count: int,
    *,
    base_seed: int = 2026,
    profile: MacroEconomyProfile | None = None,
    config: MacroSimConfig | None = None,
) -> list[MapReplayEpisode]:
    """Deterministically generate ``count`` real-device calibrated 5-area macro simulation episodes."""
    if count < 0:
        raise ValueError("count must be nonnegative")
    return [
        generate_macro_episode(base_seed + offset, profile=profile, config=config)
        for offset in range(count)
    ]


__all__ = [
    "AREA_EX_LIMITS",
    "ColumnTemplate",
    "DEFAULT_AREA_COLUMN_TEMPLATES",
    "DEFAULT_AREA_NODE_WEIGHTS",
    "MacroSimConfig",
    "REAL_AREA_COLUMN_COUNTS",
    "generate_macro_dataset",
    "generate_macro_episode",
    "sample_regional_shelf",
]
