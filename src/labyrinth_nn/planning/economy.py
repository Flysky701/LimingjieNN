"""Clean-room macro game economy model for PCR Labyrinth (CN Difficulty 5)."""
from __future__ import annotations

import inspect
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from math import factorial, fsum, isclose, isfinite
from typing import TYPE_CHECKING, Any

from labyrinth_nn.catalog.schema import ScoreSettings
from . import shop_dp as _shop_dp
from .scoring import DEFAULT_SETTINGS, base_score, scale_pts
from .shop_dp import ShopDiscountModel, ShopItemKind, ShopShelfModel

if TYPE_CHECKING:
    from .route_dp import MapNode, NodeOutcomeSpec, RouteGraph


@dataclass(frozen=True)
class GuildEconomy:
    """Guild-level starting resources, guild relics, shop discount, and gold multiplier.

    Per ``master_cn.db`` (``labyrinth_enter_guild`` + ``labyrinth_enter_reward`` + enhance
    nodes ``#11`` and ``#31``), all CN guilds share a universal baseline of 3 starting units,
    2 starting relics (guild base relic 4000x + extra relic 5000x), and 2,000 starting gold
    (1,000 enter reward + 1,000 from enhance node #11), plus guild-specific bonuses.
    Saren Orphanage (id=3) receives its -10% shop discount directly from starting with relic
    ``40003`` (never stacked via ``extra_shop_discount_pct``).
    """

    guild_id: int
    key: str
    name: str
    extra_shop_discount_pct: int = 0
    starting_units: int = 0
    starting_relics: int = 0
    starting_gold: int = 0
    gold_income_multiplier: float = 1.0
    base_starting_units: int = 3
    base_starting_relics: int = 2
    base_starting_gold: int = 2000
    starting_relic_ids: tuple[int, ...] = ()
    starting_unit_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.guild_id < 0:
            raise ValueError("guild_id must be nonnegative")
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("guild key must be a non-empty string")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("guild name must be a non-empty string")
        if min(
            self.extra_shop_discount_pct,
            self.starting_units,
            self.starting_relics,
            self.starting_gold,
            self.base_starting_units,
            self.base_starting_relics,
            self.base_starting_gold,
        ) < 0:
            raise ValueError("guild economic bonuses must be nonnegative")
        if not isfinite(self.gold_income_multiplier) or self.gold_income_multiplier < 0.0:
            raise ValueError("gold_income_multiplier must be finite and nonnegative")
        relic_ids = tuple(dict.fromkeys(int(r) for r in self.starting_relic_ids))
        unit_ids = tuple(dict.fromkeys(int(u) for u in self.starting_unit_ids))
        object.__setattr__(self, "starting_relic_ids", relic_ids)
        object.__setattr__(self, "starting_unit_ids", unit_ids)
        if len(relic_ids) > self.base_starting_relics + self.starting_relics:
            raise ValueError("starting_relic_ids exceeds total starting relic count")
        if len(unit_ids) > self.base_starting_units + self.starting_units:
            raise ValueError("starting_unit_ids exceeds total starting unit count")

    @property
    def total_starting_units(self) -> int:
        return self.base_starting_units + self.starting_units

    @property
    def total_starting_relics(self) -> int:
        return self.base_starting_relics + self.starting_relics

    @property
    def total_starting_gold(self) -> int:
        return self.base_starting_gold + self.starting_gold


STANDARD_GUILD = GuildEconomy(
    guild_id=0,
    key="standard",
    name="标准公会",
)
GOURMET_GUILD = GuildEconomy(
    guild_id=1,
    key="gourmet",
    name="美食殿堂",
    starting_relic_ids=(40001, 50001),
)
TWINKLE_GUILD = GuildEconomy(
    guild_id=2,
    key="twinkle",
    name="破晓之星",
    starting_relic_ids=(40002, 50002),
)
SAREN_GUILD = GuildEconomy(
    guild_id=3,
    key="saren",
    name="咲恋救济院",
    extra_shop_discount_pct=0,
    starting_relic_ids=(40003, 50003),
)
NIGHTMARE_GUILD = GuildEconomy(
    guild_id=4,
    key="nightmare",
    name="王宫骑士团",
    starting_relic_ids=(40004, 50004),
)
LABYRINTH_GUILD = GuildEconomy(
    guild_id=5,
    key="labyrinth",
    name="拉比林斯",
    starting_units=1,
    starting_relics=1,
    starting_relic_ids=(40005, 50005),
    starting_unit_ids=(106801,),
)
CARMINA_GUILD = GuildEconomy(
    guild_id=6,
    key="carmina",
    name="慈乐之音",
    starting_relic_ids=(40006, 50006),
)
DIABOLOS_GUILD = GuildEconomy(
    guild_id=7,
    key="diabolos",
    name="恶魔伪王国军",
    starting_relic_ids=(40007, 50007),
)
ELIZABETH_GUILD = GuildEconomy(
    guild_id=8,
    key="elizabeth",
    name="伊丽莎白牧场",
    starting_relic_ids=(40008, 50008),
)
MERCURIUS_GUILD = GuildEconomy(
    guild_id=9,
    key="mercurius",
    name="墨丘利财团",
    starting_gold=3000,
    gold_income_multiplier=0.70,
    starting_relic_ids=(40009, 50009),
)
TWILIGHT_GUILD = GuildEconomy(
    guild_id=10,
    key="twilight",
    name="暮光流星群",
    starting_relic_ids=(40010, 50010),
)

GUILD_ECONOMIES: dict[str, GuildEconomy] = {
    g.key: g
    for g in (
        STANDARD_GUILD,
        GOURMET_GUILD,
        TWINKLE_GUILD,
        SAREN_GUILD,
        NIGHTMARE_GUILD,
        LABYRINTH_GUILD,
        CARMINA_GUILD,
        DIABOLOS_GUILD,
        ELIZABETH_GUILD,
        MERCURIUS_GUILD,
        TWILIGHT_GUILD,
    )
}

_GUILD_BY_ID: dict[int, GuildEconomy] = {g.guild_id: g for g in GUILD_ECONOMIES.values()}
_GUILD_BY_NAME: dict[str, GuildEconomy] = {g.name: g for g in GUILD_ECONOMIES.values()}

# Root event cards eligible on each floor (1..5), aligned with master_cn.db & UnknownEventPool.kt.
AREA_EVENT_POOLS: dict[int, tuple[int, ...]] = {
    1: (1101, 1102, 1103, 1104, 1105),
    2: (1101, 1102, 1103, 1104, 1107, 1108, 1109),
    3: (1107, 1108, 1110, 1111, 1112, 1113),
    4: (1110, 1111, 1112, 1314, 1315, 1316, 1117),
    5: (1314, 1315, 1316, 1117),
}


def event_pool_for_area(area: int) -> tuple[int, ...]:
    """Return the legal root event_id tuple for Labyrinth floor ``area`` (clamped to 1..5)."""
    area_int = int(area)
    if area_int <= 1:
        return AREA_EVENT_POOLS[1]
    if area_int >= 5:
        return AREA_EVENT_POOLS[5]
    return AREA_EVENT_POOLS[area_int]


def guild_economy_for(guild: int | str | GuildEconomy | None) -> GuildEconomy:
    """Resolve a guild economy by object, guild_id, key, or Chinese display name."""
    if guild is None:
        return STANDARD_GUILD
    if isinstance(guild, GuildEconomy):
        return guild
    if isinstance(guild, int) and not isinstance(guild, bool):
        return _GUILD_BY_ID.get(guild, STANDARD_GUILD)
    if isinstance(guild, str):
        raw = guild.strip()
        if not raw:
            return STANDARD_GUILD
        lowered = raw.lower()
        if lowered in GUILD_ECONOMIES:
            return GUILD_ECONOMIES[lowered]
        if raw in _GUILD_BY_NAME:
            return _GUILD_BY_NAME[raw]
        if raw.isdigit():
            return _GUILD_BY_ID.get(int(raw), STANDARD_GUILD)
        return STANDARD_GUILD
    raise TypeError(f"unsupported guild specifier: {type(guild).__name__}")


@dataclass(frozen=True)
class RegionalShopSpec:
    """Slot composition and relic rarity probabilities for one Labyrinth area shop."""

    area: int
    relic_slots: int
    random_imprint_slots: int
    choice_imprint_slots: int
    relic_star_probs: tuple[float, float, float]
    fixed_relic_slots: int = 0
    fixed_relic_kind: str = "RELIC_4STAR"
    refresh_available: bool = True
    max_refreshes: int = 2

    def __post_init__(self) -> None:
        if self.area < 1:
            raise ValueError("shop area must be >= 1")
        if min(
            self.relic_slots,
            self.random_imprint_slots,
            self.choice_imprint_slots,
            self.fixed_relic_slots,
            self.max_refreshes,
        ) < 0:
            raise ValueError("shop slot counts and max_refreshes must be nonnegative")
        probs = tuple(float(p) for p in self.relic_star_probs)
        if len(probs) != 3 or any(not isfinite(p) or not 0.0 <= p <= 1.0 for p in probs):
            raise ValueError("relic_star_probs must contain three probabilities in [0, 1]")
        if self.relic_slots > 0 and not isclose(fsum(probs), 1.0, abs_tol=1e-9):
            raise ValueError("relic_star_probs must sum to 1.0 when relic_slots > 0")
        object.__setattr__(self, "relic_star_probs", probs)
        object.__setattr__(self, "fixed_relic_kind", ShopItemKind(self.fixed_relic_kind).value)


DEFAULT_REGIONAL_SHOP_SPECS: dict[int, RegionalShopSpec] = {
    2: RegionalShopSpec(
        area=2,
        relic_slots=3,
        random_imprint_slots=3,
        choice_imprint_slots=0,
        relic_star_probs=(0.58, 0.36, 0.06),
    ),
    3: RegionalShopSpec(
        area=3,
        relic_slots=3,
        random_imprint_slots=3,
        choice_imprint_slots=0,
        relic_star_probs=(0.58, 0.36, 0.06),
    ),
    4: RegionalShopSpec(
        area=4,
        relic_slots=1,
        random_imprint_slots=2,
        choice_imprint_slots=1,
        relic_star_probs=(0.0, 0.0, 1.0),
        fixed_relic_slots=5,
        fixed_relic_kind="RELIC_4STAR",
    ),
    5: RegionalShopSpec(
        area=5,
        relic_slots=3,
        random_imprint_slots=2,
        choice_imprint_slots=1,
        relic_star_probs=(0.49, 0.44, 0.07),
    ),
}


def _make_fixed_relic_items(spec: RegionalShopSpec) -> tuple[Any, ...]:
    if spec.fixed_relic_slots <= 0:
        return ()
    item_cls = _shop_dp.ShopItem
    supports_fixed_slot = "fixed_slot_id" in inspect.signature(item_cls).parameters
    if supports_fixed_slot:
        return tuple(
            item_cls(spec.fixed_relic_kind, fixed_slot_id=slot_id)
            for slot_id in range(spec.fixed_relic_slots)
        )
    return tuple(item_cls(spec.fixed_relic_kind) for _ in range(spec.fixed_relic_slots))


def build_regional_shelf_model(
    spec: RegionalShopSpec,
    *,
    include_choice_imprint: bool = True,
    include_fixed_relics: bool = False,
) -> ShopShelfModel:
    """Build an exact multinomial ShopShelfModel for a RegionalShopSpec."""
    item_cls = _shop_dp.ShopItem
    imprints = (item_cls(ShopItemKind.RANDOM_IMPRINT),) * spec.random_imprint_slots
    if include_choice_imprint and spec.choice_imprint_slots > 0:
        imprints += (item_cls(ShopItemKind.CHOICE_IMPRINT),) * spec.choice_imprint_slots
    fixed_items = _make_fixed_relic_items(spec) if include_fixed_relics else ()
    tail_items = imprints + fixed_items

    n = spec.relic_slots
    if n == 0:
        return ShopShelfModel(((1.0, tail_items),))

    p1, p2, p3 = spec.relic_star_probs
    n_fact = factorial(n)
    relic_1 = item_cls(ShopItemKind.RELIC_1STAR)
    relic_2 = item_cls(ShopItemKind.RELIC_2STAR)
    relic_3 = item_cls(ShopItemKind.RELIC_3STAR)

    raw_shelves: list[tuple[float, tuple[Any, ...]]] = []
    for n1 in range(n + 1):
        if n1 > 0 and p1 == 0.0:
            continue
        for n2 in range(n - n1 + 1):
            if n2 > 0 and p2 == 0.0:
                continue
            n3 = n - n1 - n2
            if n3 > 0 and p3 == 0.0:
                continue
            coeff = n_fact // (factorial(n1) * factorial(n2) * factorial(n3))
            prob = coeff * (p1 ** n1) * (p2 ** n2) * (p3 ** n3)
            if prob <= 0.0:
                continue
            shelf = (relic_1,) * n1 + (relic_2,) * n2 + (relic_3,) * n3 + tail_items
            raw_shelves.append((prob, shelf))

    total = fsum(p for p, _ in raw_shelves)
    if total <= 0.0:
        raise ValueError("regional shop specification produced zero total probability")
    normalized = tuple((p / total, shelf) for p, shelf in raw_shelves)
    return ShopShelfModel(normalized)


# Reference nominal per-area gold inflows at CN Difficulty 5 with node #41 (1.5x) and standard guild (1.0x).
DEFAULT_AREA_GOLD_INFLOW_PRIOR: tuple[tuple[int, int], ...] = (
    (1, 2200),
    (2, 3200),
    (3, 5600),
    (4, 4400),
    (5, 4600),
)


@dataclass(frozen=True)
class MacroEconomyProfile:
    """Immutable, hashable macro economy configuration for Path B DP and simulation.

    ``area_gold_inflow_prior`` stores reference per-area gold inflows calibrated at
    ``has_enhance_node_41=True`` (1.5x) and ``STANDARD_GUILD`` (1.0x). Calling
    ``expected_area_gold_inflow(area)`` scales those priors proportionally to
    ``self.gold_income_multiplier / 1.5``.
    """

    difficulty: int = 5
    final_area: int = 5
    guild: GuildEconomy = STANDARD_GUILD
    has_enhance_node_11: bool = True
    has_enhance_node_21: bool = True
    has_enhance_node_31: bool = True
    has_enhance_node_41: bool = True
    count_start_block: bool = False
    link_units: int = 3
    normal_battle_units: int = 1
    normal_battle_relics: int = 0
    ex_battle_units: int = 1
    ex_battle_relics: int = 1
    mid_boss_units: int = 2
    mid_boss_relics: int = 1
    final_boss_units: int = 0
    final_boss_relics: int = 0
    limit_time_sec: float = 90.0
    normal_elapsed_sec: float = 28.0
    ex_elapsed_sec: float = 40.0
    mid_boss_elapsed_sec: float = 48.0
    final_boss_elapsed_sec: float = 65.0
    fail_elapsed_sec: float = 90.0
    boss_team_gold_bonus: tuple[int, int, int] = (2300, 1400, 0)
    regional_shop_specs: tuple[tuple[int, RegionalShopSpec], ...] = tuple(
        sorted(DEFAULT_REGIONAL_SHOP_SPECS.items())
    )
    area_gold_inflow_prior: tuple[tuple[int, int], ...] = DEFAULT_AREA_GOLD_INFLOW_PRIOR

    def __post_init__(self) -> None:
        resolved_guild = guild_economy_for(self.guild)
        object.__setattr__(self, "guild", resolved_guild)

        if self.difficulty < 1 or self.final_area < 1:
            raise ValueError("difficulty and final_area must be >= 1")
        if min(
            self.link_units,
            self.normal_battle_units,
            self.normal_battle_relics,
            self.ex_battle_units,
            self.ex_battle_relics,
            self.mid_boss_units,
            self.mid_boss_relics,
            self.final_boss_units,
            self.final_boss_relics,
        ) < 0:
            raise ValueError("node collection counts must be nonnegative")

        times = (
            self.limit_time_sec,
            self.normal_elapsed_sec,
            self.ex_elapsed_sec,
            self.mid_boss_elapsed_sec,
            self.final_boss_elapsed_sec,
            self.fail_elapsed_sec,
        )
        if any(not isfinite(t) or t < 0.0 for t in times) or self.limit_time_sec <= 0.0:
            raise ValueError("battle durations must be finite and nonnegative, with limit_time_sec > 0")

        bonuses = tuple(int(b) for b in self.boss_team_gold_bonus)
        if len(bonuses) != 3 or any(b < 0 for b in bonuses):
            raise ValueError("boss_team_gold_bonus must have 3 nonnegative integers")
        object.__setattr__(self, "boss_team_gold_bonus", bonuses)

        raw_specs = (
            self.regional_shop_specs.items()
            if isinstance(self.regional_shop_specs, Mapping)
            else self.regional_shop_specs
        )
        normalized_specs: dict[int, RegionalShopSpec] = {}
        for area, spec in raw_specs:
            area_int = int(area)
            if not isinstance(spec, RegionalShopSpec):
                raise TypeError("regional_shop_specs values must be RegionalShopSpec")
            normalized_specs[area_int] = spec
        object.__setattr__(self, "regional_shop_specs", tuple(sorted(normalized_specs.items())))

        raw_inflows = (
            self.area_gold_inflow_prior.items()
            if isinstance(self.area_gold_inflow_prior, Mapping)
            else self.area_gold_inflow_prior
        )
        normalized_inflows: dict[int, int] = {}
        for area, gold in raw_inflows:
            area_int = int(area)
            gold_int = int(gold)
            if area_int < 1 or gold_int < 0:
                raise ValueError("area_gold_inflow_prior requires area >= 1 and nonnegative gold")
            normalized_inflows[area_int] = gold_int
        object.__setattr__(self, "area_gold_inflow_prior", tuple(sorted(normalized_inflows.items())))

    @property
    def gold_income_multiplier(self) -> float:
        return (1.5 if self.has_enhance_node_41 else 1.0) * self.guild.gold_income_multiplier

    def opening_resources(self) -> tuple[int, int, int, tuple[int, ...], tuple[int, ...]]:
        """Return ``(units, relics, gold, unit_ids, relic_ids)`` for a fresh opening run."""
        g = self.guild
        base_gold = g.base_starting_gold if self.has_enhance_node_11 else max(0, g.base_starting_gold - 1000)
        total_gold = base_gold + g.starting_gold
        total_units = g.base_starting_units + g.starting_units
        if self.has_enhance_node_31:
            base_relics = g.base_starting_relics
            bonus_relics = g.starting_relics
            relic_ids = g.starting_relic_ids
        else:
            base_relics = max(0, g.base_starting_relics - 1)
            # Guild 5 extra relic 50005 (unlocked by node #31) grants the bonus random 1* relic.
            bonus_relics = 0 if 50005 in g.starting_relic_ids else g.starting_relics
            relic_ids = tuple(r for r in g.starting_relic_ids if not (50001 <= r <= 50099))
        total_relics = max(len(relic_ids), base_relics + bonus_relics)
        total_units = max(len(g.starting_unit_ids), total_units)
        return total_units, total_relics, total_gold, g.starting_unit_ids, relic_ids

    def shop_discount_model(self, *, has_relic_40003: bool = False) -> ShopDiscountModel:
        effective_40003 = has_relic_40003 or (40003 in self.guild.starting_relic_ids)
        return ShopDiscountModel(
            has_enhance_node_21=self.has_enhance_node_21,
            has_relic_40003=effective_40003,
            extra_discount_pct=self.guild.extra_shop_discount_pct,
        )

    def shop_spec_for_area(self, area: int) -> RegionalShopSpec:
        """Return the RegionalShopSpec for ``area``, clamping to the nearest configured area."""
        if not self.regional_shop_specs:
            raise KeyError(area)
        area_int = int(area)
        by_area = dict(self.regional_shop_specs)
        if area_int in by_area:
            return by_area[area_int]
        areas = [a for a, _ in self.regional_shop_specs]
        earlier = [a for a in areas if a <= area_int]
        chosen = earlier[-1] if earlier else areas[0]
        return replace(by_area[chosen], area=area_int)

    def expected_area_gold_inflow(self, area: int) -> int:
        """Expected gold earned across ``area``, scaled by node #41 and guild income multiplier."""
        by_area = dict(self.area_gold_inflow_prior)
        reference = by_area.get(int(area), 0)
        if reference <= 0:
            return 0
        node_41_ratio = Fraction(1, 1) if self.has_enhance_node_41 else Fraction(2, 3)
        guild_mult = Fraction(str(self.guild.gold_income_multiplier))
        return int(round(Fraction(reference) * node_41_ratio * guild_mult))

    def expected_elapsed_sec(self, block_type: int, *, area: int) -> float:
        from .route_dp import BlockType

        kind = int(block_type)
        if kind == BlockType.NORMAL_BATTLE:
            return self.normal_elapsed_sec
        if kind == BlockType.EX_BATTLE:
            return self.ex_elapsed_sec
        if kind == BlockType.BOSS:
            return self.final_boss_elapsed_sec if area >= self.final_area else self.mid_boss_elapsed_sec
        if kind == BlockType.CLEAR:
            return 0.0
        return 1.0

    def expected_rem_sec(self, block_type: int, *, area: int) -> float:
        from .route_dp import BlockType

        if int(block_type) not in (BlockType.NORMAL_BATTLE, BlockType.EX_BATTLE, BlockType.BOSS):
            return 0.0
        return max(0.0, self.limit_time_sec - self.expected_elapsed_sec(block_type, area=area))


DEFAULT_MACRO_ECONOMY = MacroEconomyProfile()


def battle_gold_reward(
    block_type: int,
    *,
    area: int,
    final_area: int = 5,
    rem_sec: float,
    has_enhance_node_41: bool = True,
    guild: GuildEconomy = STANDARD_GUILD,
    boss_teams_used: int = 1,
    boss_team_gold_bonus: tuple[int, int, int] = (2300, 1400, 0),
) -> int:
    """Compute battle alpha-rupee gold payout using exact rational arithmetic."""
    from .route_dp import BlockType

    if isinstance(rem_sec, Fraction):
        rem = max(Fraction(0), rem_sec)
    else:
        if not isfinite(rem_sec):
            raise ValueError("rem_sec must be finite")
        rem = max(Fraction(0), Fraction(str(float(rem_sec))))
    resolved_guild = guild_economy_for(guild)
    node_41_mult = Fraction(3, 2) if has_enhance_node_41 else Fraction(1, 1)
    guild_mult = Fraction(str(resolved_guild.gold_income_multiplier))
    mult = node_41_mult * guild_mult
    kind = int(block_type)

    if kind == BlockType.NORMAL_BATTLE:
        return int(round((rem * 10) * mult))
    if kind == BlockType.EX_BATTLE:
        return int(round((rem * 10 + 300) * mult))
    if kind == BlockType.BOSS:
        if area >= final_area:
            return 0
        if len(boss_team_gold_bonus) != 3:
            raise ValueError("boss_team_gold_bonus must have length 3")
        bonus = boss_team_gold_bonus[min(max(int(boss_teams_used), 1), 3) - 1]
        return int(round((rem * 10 + bonus) * mult))
    return 0


def macro_total_collections(
    node: MapNode,
    profile: MacroEconomyProfile = DEFAULT_MACRO_ECONOMY,
) -> tuple[int, int]:
    """Total ``(units, relics)`` granted upon clearing ``node`` under ``profile``."""
    from .route_dp import BlockType

    kind = int(node.block_type)
    if kind == BlockType.LINK:
        return (profile.link_units, 0)
    if kind == BlockType.RELIC:
        return (0, 1)
    if kind == BlockType.NORMAL_BATTLE:
        return (profile.normal_battle_units, profile.normal_battle_relics)
    if kind == BlockType.EX_BATTLE:
        return (profile.ex_battle_units, profile.ex_battle_relics)
    if kind == BlockType.BOSS:
        if node.area < profile.final_area:
            return (profile.mid_boss_units, profile.mid_boss_relics)
        return (profile.final_boss_units, profile.final_boss_relics)
    return (0, 0)


def macro_extra_collections(
    node: MapNode,
    profile: MacroEconomyProfile = DEFAULT_MACRO_ECONOMY,
) -> tuple[int, int]:
    """Incremental ``(units, relics)`` beyond structural ``node_score_counts(node, ...)``."""
    from .route_dp import BlockType

    total_u, total_r = macro_total_collections(node, profile)
    kind = int(node.block_type)
    structural_u = int(kind == BlockType.LINK)
    structural_r = int(kind == BlockType.RELIC)
    return (total_u - structural_u, total_r - structural_r)


def build_macro_outcome_specs(
    nodes: Iterable[MapNode] | RouteGraph,
    settings: ScoreSettings = DEFAULT_SETTINGS,
    difficulty: int | None = None,
    profile: MacroEconomyProfile = DEFAULT_MACRO_ECONOMY,
    *,
    win_probs: Mapping[int, float] | None = None,
    elapsed_secs: Mapping[int, float] | None = None,
    fail_secs: Mapping[int, float] | None = None,
    rem_secs: Mapping[int, float] | None = None,
    boss_teams: Mapping[int, int] | None = None,
    reward_units: Mapping[int, int] | None = None,
    reward_relics: Mapping[int, int] | None = None,
    only_ids: Iterable[int] | None = None,
) -> dict[int, NodeOutcomeSpec]:
    """Build exact official ``NodeOutcomeSpec`` entries incorporating macro drops, gold, and timings.

    ``reward_units`` and ``reward_relics``, when supplied, add additional bonus collections
    beyond ``macro_total_collections(node, profile)``.
    """
    from .route_dp import BlockType, RouteGraph, _OfficialOutcome, build_route_graph, node_score_counts

    graph = nodes if isinstance(nodes, RouteGraph) else build_route_graph(nodes)
    diff = profile.difficulty if difficulty is None else int(difficulty)
    rate = settings.score_rates[diff]
    target_ids = graph.nodes.keys() if only_ids is None else only_ids

    specs: dict[int, NodeOutcomeSpec] = {}
    for block_id in target_ids:
        node = graph.nodes[block_id]
        structural = node_score_counts(
            node,
            block_id in graph.area_ends,
            include_start_block=profile.count_start_block,
        )
        extra_u, extra_r = macro_extra_collections(node, profile)
        bonus_u = (reward_units or {}).get(block_id, 0)
        bonus_r = (reward_relics or {}).get(block_id, 0)
        units = structural.units + extra_u + bonus_u
        relics = structural.relics + extra_r + bonus_r
        if units < 0 or relics < 0:
            raise ValueError(f"negative collection count on block {block_id}")
        counts = replace(structural, units=units, relics=relics)
        base = base_score(settings, counts)
        direct_pts = scale_pts(settings, diff, base)
        remainder = (base * rate) % 100

        kind = int(node.block_type)
        is_battle = kind in (BlockType.NORMAL_BATTLE, BlockType.EX_BATTLE, BlockType.BOSS)

        if elapsed_secs is not None and block_id in elapsed_secs:
            expected_t = float(elapsed_secs[block_id])
        elif is_battle and rem_secs is not None and block_id in rem_secs:
            expected_t = max(0.0, profile.limit_time_sec - float(rem_secs[block_id]))
        else:
            expected_t = profile.expected_elapsed_sec(kind, area=node.area)
        if not isfinite(expected_t) or expected_t < 0.0:
            raise ValueError(f"invalid expected_time_sec on block {block_id}")

        if fail_secs is not None and block_id in fail_secs:
            fail_t: float | None = float(fail_secs[block_id])
        elif is_battle:
            fail_t = profile.fail_elapsed_sec
        else:
            fail_t = None
        if fail_t is not None and (not isfinite(fail_t) or fail_t < 0.0):
            raise ValueError(f"invalid fail_time_sec on block {block_id}")

        if is_battle:
            if rem_secs is not None and block_id in rem_secs:
                rem = float(rem_secs[block_id])
            else:
                rem = max(0.0, profile.limit_time_sec - expected_t)
            teams = (boss_teams or {}).get(block_id, 1)
            gold_delta = battle_gold_reward(
                kind,
                area=node.area,
                final_area=profile.final_area,
                rem_sec=rem,
                has_enhance_node_41=profile.has_enhance_node_41,
                guild=profile.guild,
                boss_teams_used=teams,
                boss_team_gold_bonus=profile.boss_team_gold_bonus,
            )
        else:
            gold_delta = 0

        win_prob = float((win_probs or {}).get(block_id, 1.0))
        if not isfinite(win_prob) or not 0.0 <= win_prob <= 1.0:
            raise ValueError(f"invalid win_prob on block {block_id}")

        specs[block_id] = _OfficialOutcome(
            win_prob=win_prob,
            gold_delta=gold_delta,
            direct_pts_buckets=direct_pts,
            expected_time_sec=expected_t,
            fail_time_sec=fail_t,
            remainder=remainder,
        )
    return specs


def regional_shelf_models_for_areas(
    areas: Sequence[int],
    profile: MacroEconomyProfile = DEFAULT_MACRO_ECONOMY,
    *,
    include_choice_imprint: bool = True,
    include_fixed_relics: bool = False,
) -> tuple[ShopShelfModel, ...]:
    """Build chronological ``ShopShelfModel`` tuples for the requested shop areas."""
    return tuple(
        build_regional_shelf_model(
            profile.shop_spec_for_area(int(area)),
            include_choice_imprint=include_choice_imprint,
            include_fixed_relics=include_fixed_relics,
        )
        for area in areas
    )


def _bucket_to_block_type(bucket: str) -> int | None:
    from .route_dp import BlockType

    text = bucket.strip().upper()
    if "BOSS" in text:
        return int(BlockType.BOSS)
    if "EX" in text:
        return int(BlockType.EX_BATTLE)
    if "NORMAL" in text:
        return int(BlockType.NORMAL_BATTLE)
    return None


def calibrate_economy_from_replays(
    episodes: Iterable[Any],
    base_profile: MacroEconomyProfile = DEFAULT_MACRO_ECONOMY,
    *,
    prior_weight: float = 0.0,
) -> MacroEconomyProfile:
    """Calibrate empirical battle durations and shop star probabilities from replay episodes.

    Unobserved fields cleanly fall back to ``base_profile``. When ``prior_weight > 0``,
    empirical means and frequencies are shrunk toward ``base_profile`` with that pseudo-count.
    """
    from .route_dp import BlockType

    if not isfinite(prior_weight) or prior_weight < 0.0:
        raise ValueError("prior_weight must be finite and nonnegative")

    normal_wins: list[float] = []
    ex_wins: list[float] = []
    mid_boss_wins: list[float] = []
    final_boss_wins: list[float] = []
    fail_times: list[float] = []
    star_counts: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0])

    def record_battle(kind: int, area: int, outcome_class: int, elapsed: float | None) -> None:
        if elapsed is None:
            return
        sec = float(elapsed)
        if not isfinite(sec) or sec < 0.0:
            return
        if outcome_class != 0:
            fail_times.append(sec)
            return
        if kind == BlockType.NORMAL_BATTLE:
            normal_wins.append(sec)
        elif kind == BlockType.EX_BATTLE:
            ex_wins.append(sec)
        elif kind == BlockType.BOSS:
            if area < base_profile.final_area:
                mid_boss_wins.append(sec)
            else:
                final_boss_wins.append(sec)

    for episode in episodes:
        nodes = getattr(episode, "nodes", ()) or ()
        nodes_by_id = {n.block_id: n for n in nodes}
        nodes_by_quest_area = {
            (n.quest_id, n.area): n for n in nodes if getattr(n, "quest_id", None) is not None
        }

        node_data = getattr(episode, "node_data", None) or {}
        for block_id, data in node_data.items():
            node = nodes_by_id.get(block_id)
            if node is None:
                continue
            for obs in getattr(data, "battle_results", ()) or ():
                record_battle(
                    int(node.block_type),
                    int(node.area),
                    int(obs.outcome_class),
                    obs.elapsed_sec,
                )
            for shelf in getattr(data, "shop_shelves", ()) or ():
                for item in shelf:
                    if getattr(item, "fixed_slot_id", None) is not None:
                        continue
                    kind = ShopItemKind(item.kind)
                    if kind == ShopItemKind.RELIC_1STAR:
                        star_counts[int(node.area)][0] += 1
                    elif kind == ShopItemKind.RELIC_2STAR:
                        star_counts[int(node.area)][1] += 1
                    elif kind == ShopItemKind.RELIC_3STAR:
                        star_counts[int(node.area)][2] += 1

        for sample in getattr(episode, "battle_samples", ()) or ():
            area = int(getattr(sample, "area", 1))
            kind = _bucket_to_block_type(str(getattr(sample, "bucket", "")))
            if kind is None:
                matched = nodes_by_quest_area.get((getattr(sample, "quest_id", None), area))
                if matched is not None:
                    kind = int(matched.block_type)
            if kind is None:
                continue
            for run in getattr(sample, "runs", ()) or ():
                record_battle(kind, area, int(run.outcome_class), run.elapsed_sec)

    def blend_time(samples: list[float], prior: float) -> float:
        if not samples:
            return prior
        return (prior_weight * prior + fsum(samples)) / (prior_weight + len(samples))

    specs_map = dict(base_profile.regional_shop_specs)
    for area, counts in star_counts.items():
        total = sum(counts)
        if total <= 0:
            continue
        base_spec = base_profile.shop_spec_for_area(area)
        if prior_weight > 0.0:
            denom = prior_weight + total
            raw = tuple(
                (prior_weight * p + c) / denom
                for p, c in zip(base_spec.relic_star_probs, counts, strict=True)
            )
        else:
            raw = (counts[0] / total, counts[1] / total, counts[2] / total)
        norm = fsum(raw)
        probs = (raw[0] / norm, raw[1] / norm, raw[2] / norm)
        specs_map[area] = replace(base_spec, area=area, relic_star_probs=probs)

    return replace(
        base_profile,
        normal_elapsed_sec=blend_time(normal_wins, base_profile.normal_elapsed_sec),
        ex_elapsed_sec=blend_time(ex_wins, base_profile.ex_elapsed_sec),
        mid_boss_elapsed_sec=blend_time(mid_boss_wins, base_profile.mid_boss_elapsed_sec),
        final_boss_elapsed_sec=blend_time(final_boss_wins, base_profile.final_boss_elapsed_sec),
        fail_elapsed_sec=blend_time(fail_times, base_profile.fail_elapsed_sec),
        regional_shop_specs=tuple(sorted(specs_map.items())),
    )


__all__ = [
    "AREA_EVENT_POOLS",
    "CARMINA_GUILD",
    "DEFAULT_AREA_GOLD_INFLOW_PRIOR",
    "DEFAULT_MACRO_ECONOMY",
    "DEFAULT_REGIONAL_SHOP_SPECS",
    "DIABOLOS_GUILD",
    "ELIZABETH_GUILD",
    "GOURMET_GUILD",
    "GUILD_ECONOMIES",
    "GuildEconomy",
    "LABYRINTH_GUILD",
    "MERCURIUS_GUILD",
    "MacroEconomyProfile",
    "NIGHTMARE_GUILD",
    "RegionalShopSpec",
    "SAREN_GUILD",
    "STANDARD_GUILD",
    "TWILIGHT_GUILD",
    "TWINKLE_GUILD",
    "battle_gold_reward",
    "build_macro_outcome_specs",
    "build_regional_shelf_model",
    "calibrate_economy_from_replays",
    "event_pool_for_area",
    "guild_economy_for",
    "macro_extra_collections",
    "macro_total_collections",
    "regional_shelf_models_for_areas",
]
