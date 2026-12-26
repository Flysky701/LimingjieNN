"""Inventory and event choices in official settlement points, or threshold hits per attempt."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from graphlib import CycleError, TopologicalSorter
from math import exp, fsum, gcd, isclose, isfinite, sqrt
from typing import TYPE_CHECKING, Protocol

from labyrinth_nn.catalog.schema import EventChoiceEntry, FeatureCatalog, MARK_THRESHOLDS, RelicEntry, ScoreSettings, UnitEntry
from .route_dp import BlockType, MapNode, NodeOutcomeSpec, _OfficialOutcome
from .scoring import DEFAULT_SETTINGS, ReviveState
from .shop_dp import (
    BASE_PRICES, DEFAULT_SHELVES, ShopDiscountModel, ShopItemKind, ShopShelfModel,
    gold_to_pts_curve, shop_score_distribution,
)

if TYPE_CHECKING:
    from .economy import MacroEconomyProfile, RegionalShopSpec

OPTIMISTIC_BATTLE_REM_SEC: float = 90.0
# Event/arena battles (1105/1109/1113/1117) occur on BlockType.EVENT nodes and award only
# event gold; they NEVER increment official ScoreCounts.normal_wins or ScoreCounts.ex_wins.
EVENT_BATTLE_IDS: frozenset[int] = frozenset((1105, 1109, 1113, 1117))


@dataclass(frozen=True)
class BattleExam:
    quest_id: int
    weight_pts: float
    required_power: float = 3.0
    is_boss: bool = False
    expected_time_sec: float = 0.0


@dataclass(frozen=True)
class PlanningState:
    difficulty: int = 5
    gold: int = 0
    owned_unit_ids: frozenset[int] = frozenset()
    relic_ids: tuple[int, ...] = ()
    mark_stacks: tuple[int, ...] = (0, 0, 0, 0, 0)
    remaining_battles: tuple[BattleExam, ...] = ()
    remaining_shops: int = 0
    confirmed_pts: int = 0
    score_remainder: int = 0  # hundredths, carried until final settlement
    revive_used_count: int = 0
    has_enhance_node_21: bool = True
    battle_power: float = 0.0
    element_bonus: float = 0.75  # five matching elements; configurable for a recorded team
    unidentified_units: int = 0
    unidentified_relics: int = 0
    future_refresh_available: tuple[bool, ...] = ()
    extra_discount_pct: int = 0
    has_enhance_node_41: bool = True
    gold_income_multiplier: float = 1.0
    future_shop_models: tuple[ShopShelfModel, ...] = ()
    future_gold_inflows: tuple[int, ...] = ()
    shop_gold_step: int = 1
    shop_max_refreshes: int = 0
    future_max_refreshes: tuple[int, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "owned_unit_ids", frozenset(self.owned_unit_ids))
        for name in ("relic_ids", "mark_stacks", "remaining_battles", "future_refresh_available",
                     "future_shop_models", "future_gold_inflows", "future_max_refreshes"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if (len(self.mark_stacks) != 5 or min(self.gold, self.remaining_shops, self.unidentified_units,
                self.unidentified_relics, self.revive_used_count, self.extra_discount_pct) < 0
                or not 0 <= self.score_remainder < 100
                or not isfinite(self.gold_income_multiplier) or self.gold_income_multiplier < 0
                or any(g < 0 for g in self.future_gold_inflows)
                or isinstance(self.shop_gold_step, bool) or not isinstance(self.shop_gold_step, int)
                or self.shop_gold_step < 1
                or isinstance(self.shop_max_refreshes, bool) or not isinstance(self.shop_max_refreshes, int)
                or self.shop_max_refreshes < 0
                or any(isinstance(r, bool) or not isinstance(r, int) or r < 0 for r in self.future_max_refreshes)):
            raise ValueError("invalid mark stacks, wallet or shop count")

    @property
    def unit_count(self):
        return len(self.owned_unit_ids) + self.unidentified_units

    @property
    def relic_count(self):
        return len(self.relic_ids) + self.unidentified_relics

    @property
    def revive(self):
        return ReviveState.from_relics(self.relic_ids, self.revive_used_count)

    @property
    def discount(self):
        return ShopDiscountModel(self.has_enhance_node_21, 40003 in self.relic_ids, self.extra_discount_pct)


@dataclass(frozen=True)
class PassEstimate:
    mean_prob: float
    std_prob: float
    lcb_prob: float


class BattlePassEstimator(Protocol):
    """Estimate one battle attempt. The planner accounts for the shared revive charge separately."""
    def estimate(self, state: PlanningState, exam: BattleExam) -> PassEstimate: ...


@dataclass(frozen=True)
class HeuristicBattlePassEstimator:
    """Saturating rule prior for sensitivity tests. Its uncertainty is a configurable heuristic."""
    catalog: FeatureCatalog | None = None
    lcb_z: float = 1.0

    def estimate(self, state: PlanningState, exam: BattleExam) -> PassEstimate:
        power = state.battle_power + min(state.unit_count, 60) * 0.10
        power += sum(sum(bonus for threshold, bonus in zip(MARK_THRESHOLDS, (0.65, 1.0, 1.35))
                         if n >= threshold) for n in state.mark_stacks)
        amp = 0.0
        for rid in state.relic_ids:
            rel = self.catalog.relics.get(rid) if self.catalog else None
            amp += max(float(rid == 30001), rel.element_bonus_amp if rel else 0.0)
            if rid in (50003, 50009) or (rel and rel.gold_scaling):
                power += 2.0 * min(state.gold, 10000) / 10000
            if rid == 50001 or (rel and rel.owned_unit_scaling):
                power += 1.5 * min(state.unit_count, 25) / 25
        power += 2.0 * state.element_bonus * (1.0 + amp)
        mean = 1 / (1 + exp(max(-60, min(60, exam.required_power - power))))
        if mean >= 0.995:
            return PassEstimate(1.0, 0.0, 1.0)
        std = 0.08 * sqrt(mean * (1 - mean))
        return PassEstimate(mean, std, max(0.0, mean - self.lcb_z * std))


def pass_profile(state: PlanningState, estimator: BattlePassEstimator) -> tuple[tuple[float, ...], float, float]:
    """Conditional pass LCBs, joint survival and expected fight time with one shared retry."""
    with_charge = float(state.revive.remaining_charges > 0)
    without = 1.0 - with_charge
    conditional = []
    elapsed = 0.0
    for exam in state.remaining_battles:
        p = estimator.estimate(state, exam).lcb_prob
        if not 0 <= p <= 1:
            raise ValueError("LCB probability outside [0, 1]")
        alive = with_charge + without
        retry_mass = 0.0 if exam.is_boss else with_charge * (1 - p)
        elapsed += (alive + retry_mass) * exam.expected_time_sec
        with_charge, without = with_charge * p, (without + retry_mass) * p
        conditional.append((with_charge + without) / alive if alive else 0.0)
    return tuple(conditional), with_charge + without, elapsed


def battle_value(state: PlanningState, estimator: BattlePassEstimator) -> float:
    probabilities, _, _ = pass_profile(state, estimator)
    return fsum(e.weight_pts * p for e, p in zip(state.remaining_battles, probabilities))


def award_collections(state: PlanningState, settings: ScoreSettings, *, unit_ids: Iterable[int] = (),
                      relic_ids: Iterable[int] = (), new_units: int = 0, new_relics: int = 0,
                      catalog: FeatureCatalog | None = None, entry: RelicEntry | None = None) -> PlanningState:
    owned = state.owned_unit_ids.union(unit_ids)
    relics = tuple(rid for rid in dict.fromkeys(relic_ids) if rid not in state.relic_ids)
    marks = list(state.mark_stacks)
    for rid in relics:
        rel = entry if entry and entry.relic_id == rid else (catalog.relics.get(rid) if catalog else None)
        if rel and 1 <= rel.relic_mark_id <= 5:
            marks[rel.relic_mark_id - 1] += rel.relic_mark_count
    base = ((len(owned) - len(state.owned_unit_ids) + new_units) * settings.unit_pts
            + (len(relics) + new_relics) * settings.relic_pts)
    delta, remainder = divmod(state.score_remainder + base * settings.score_rates[state.difficulty], 100)
    return replace(state, owned_unit_ids=owned, relic_ids=state.relic_ids + relics,
                   unidentified_units=state.unidentified_units + new_units,
                   unidentified_relics=state.unidentified_relics + new_relics, mark_stacks=tuple(marks),
                   confirmed_pts=state.confirmed_pts + delta, score_remainder=remainder)


@dataclass(frozen=True)
class EventBranch:
    probability: float = 1.0
    gold_delta: int = 0
    next_event_id: int | None = None
    unit_ids: tuple[int, ...] = ()
    relic_ids: tuple[int, ...] = ()
    new_units: int = 0
    new_relics: int = 0
    elapsed_sec: float = 0.0


@dataclass(frozen=True)
class EventOption:
    choice_id: int
    branches: tuple[EventBranch, ...] = (EventBranch(),)
    condition_value: int = 0
    time_sec: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "branches", tuple(self.branches))
        if (not isclose(fsum(b.probability for b in self.branches), 1.0, abs_tol=1e-12)
                or self.condition_value < 0 or not isfinite(self.time_sec) or self.time_sec < 0 or
                any(not 0 <= b.probability <= 1 or not isfinite(b.elapsed_sec) or min(b.elapsed_sec, b.new_units, b.new_relics) < 0
                    for b in self.branches)):
            raise ValueError(f"invalid event choice {self.choice_id}")


def default_event_tree(normal_win_prob: float = 1.0, ex_win_prob: float = 1.0) -> dict[int, tuple[EventOption, ...]]:
    """Protocol choice ids from master_cn.db. Anonymous collections can be replaced with recorded identities.

    Includes all 16 root events and 6 continuation stages (1101~1105, 1107~1113, 1117,
    1314~1316, 2314~2316, 3314~3316).
    Note: Event/arena battles (1105, 1109, 1113, 1117) occur on BlockType.EVENT nodes and
    award only event gold; they do NOT increment official normal_wins or ex_wins battle counts.
    """
    tree: dict[int, tuple[EventOption, ...]] = {}
    for event in (1101, 1102, 1103, 1104):
        tree[event] = (
            EventOption(event * 10 + 1, (EventBranch(1.0, gold_delta=200, new_units=2),)),
            EventOption(event * 10 + 2, (EventBranch(1.0, gold_delta=200, new_units=2),)),
        )
    for family in (14, 15, 16):
        for stage in (1, 2, 3):
            event = stage * 1000 + 300 + family
            next_id = event + 1000 if stage < 3 else None
            success = (0.5, 0.25, 0.10)[stage - 1] if family == 14 else 0.5
            prize = (2000, 4000, 8000)[stage - 1] if family == 16 else 0
            cost = (0, 2000, 4000)[stage - 1] if family == 16 else 0
            win = EventBranch(success, prize, next_id, new_relics=int(family == 14),
                              new_units=2 if family == 15 and stage == 3 else 0)
            play = EventOption(event * 10 + 1, (win, EventBranch(1 - success, 500)), cost, 1.0)
            options = [play]
            if family in (15, 16) and stage > 1:
                options.append(EventOption(event * 10 + 2, (EventBranch(new_units=2 if family == 15 else 0),)))
            tree[event] = tuple(options)
    tree[1107] = (EventOption(11071, (EventBranch(new_relics=1),), condition_value=2000),
                  EventOption(11072, (EventBranch(new_units=1),), condition_value=2000),
                  EventOption(11073, (EventBranch(.5, 1500), EventBranch(.5, 2000))))
    tree[1108] = (
        EventOption(11081, (EventBranch(0.5, new_relics=1), EventBranch(0.5, new_units=2))),
        EventOption(11082, (EventBranch(1.0, gold_delta=1000),)),
    )
    tree[1110] = tuple(
        EventOption(
            choice,
            (EventBranch(1.0 / 3.0, gold_delta=3000), EventBranch(2.0 / 3.0, gold_delta=1000)),
        )
        for choice in (11101, 11102, 11103)
    )
    tree[1111] = (
        EventOption(11111, (EventBranch(1.0, gold_delta=2000),)),
        EventOption(11112, (EventBranch(1.0, new_relics=1),)),
    )
    tree[1112] = (
        EventOption(11121, (EventBranch(1.0, gold_delta=2000),)),
        EventOption(
            11122,
            (
                EventBranch(1.0 / 3.0, unit_ids=(104701,), new_units=2),
                EventBranch(1.0 / 3.0, unit_ids=(104701,), new_units=3),
                EventBranch(1.0 / 3.0, unit_ids=(104701,), new_units=4),
            ),
        ),
    )
    for event, normal, ex in ((1105, 200, 300), (1109, 300, 450), (1113, 400, 600), (1117, 500, 750)):
        tree[event] = tuple(EventOption(event * 10 + i,
                            (EventBranch(p, coins), EventBranch(1 - p, 500)), time_sec=1.0)
                            for i, (p, coins) in enumerate(((normal_win_prob, normal), (ex_win_prob, ex)), 1))
    return tree


def macro_event_tree(
    profile: MacroEconomyProfile,
    *,
    normal_win_prob: float = 1.0,
    ex_win_prob: float = 1.0,
) -> dict[int, tuple[EventOption, ...]]:
    """Build the macro event tree adjusted for guild gold income multiplier (e.g. Mercurius 40009 0.70x)."""
    from fractions import Fraction

    base = default_event_tree(normal_win_prob, ex_win_prob)
    mult = Fraction(str(profile.guild.gold_income_multiplier))
    if mult == 1:
        return base
    scaled: dict[int, tuple[EventOption, ...]] = {}
    for eid, options in base.items():
        scaled_opts = []
        for opt in options:
            scaled_branches = tuple(
                replace(br, gold_delta=int(round(Fraction(br.gold_delta) * mult)))
                if br.gold_delta > 0
                else br
                for br in opt.branches
            )
            scaled_opts.append(replace(opt, branches=scaled_branches))
        scaled[eid] = tuple(scaled_opts)
    return scaled


@dataclass(frozen=True)
class EventLeaf:
    probability: float
    state: PlanningState
    elapsed_sec: float
    choices: tuple[int, ...]
    branch_indices: tuple[int, ...]


@dataclass(frozen=True)
class EvaluatedCandidate:
    candidate_id: int
    value: float
    direct_pts: float
    shop_pts: float
    battle_pts: float
    next_state: PlanningState | None
    prob_reach_target: float = 0.0
    expected_time_sec: float = 0.0
    outcomes: tuple[EventLeaf, ...] = ()


ShopCurve = Callable[[PlanningState], float]
PointDistribution = Mapping[int, float]


def _wallet_value(state, settings, shelf_model, shop_curve, max_refreshes=None):
    if shop_curve is not None:
        return shop_curve(state)
    eff_max_refreshes = state.shop_max_refreshes if max_refreshes is None else max_refreshes
    return gold_to_pts_curve(
        state.gold, state.remaining_shops, settings, state.difficulty,
        discount_model=state.discount, shelf_model=shelf_model,
        max_refreshes=eff_max_refreshes,
        owned_unit_ids=state.owned_unit_ids, owned_relic_ids=state.relic_ids,
        score_remainder=state.score_remainder,
        future_refresh_available=state.future_refresh_available,
        future_max_refreshes=state.future_max_refreshes,
        future_shelf_models=state.future_shop_models,
        future_gold_inflows=state.future_gold_inflows,
        gold_step=state.shop_gold_step,
    )


def convolve_official_score_pmf(specs: Iterable[NodeOutcomeSpec]) -> dict[int, float]:
    """Convolve direct rewards in exact integer hundredths, preserving _OfficialOutcome.remainder."""
    pmf: dict[int, float] = {0: 1.0}
    for spec in specs:
        raw = spec.direct_pts_buckets
        rewards = {raw: 1.0} if isinstance(raw, int) else raw
        fraction = spec.remainder if isinstance(spec, _OfficialOutcome) else 0
        combined: dict[int, list[float]] = defaultdict(list)
        for a, p in pmf.items():
            for b, q in rewards.items():
                if p and q:
                    combined[a + b * 100 + fraction].append(p * q)
        pmf = {k: fsum(probs) for k, probs in combined.items()}
    return pmf


def _rank(candidates):
    return sorted(candidates, key=lambda c: (-c.value, c.expected_time_sec, c.candidate_id))


def _collection_choices(state, candidates, estimator, settings, shelf_model, shop_curve, catalog, relic,
                        max_refreshes=None):
    if catalog and isinstance(estimator, HeuristicBattlePassEstimator) and estimator.catalog is None:
        estimator = replace(estimator, catalog=catalog)
    before_battle = battle_value(state, estimator)
    before_shop = _wallet_value(state, settings, shelf_model, shop_curve, max_refreshes)
    result = []
    for item in candidates:
        if relic:
            entry = item if isinstance(item, RelicEntry) else None
            ident = entry.relic_id if entry else int(item)
            after = award_collections(state, settings, relic_ids=(ident,), catalog=catalog, entry=entry)
        else:
            ident = item.unit_id if isinstance(item, UnitEntry) else int(item)
            after = award_collections(state, settings, unit_ids=(ident,))
        direct = after.confirmed_pts - state.confirmed_pts
        shop = _wallet_value(after, settings, shelf_model, shop_curve, max_refreshes) - before_shop
        battle = battle_value(after, estimator) - before_battle
        result.append(EvaluatedCandidate(ident, direct + shop + battle, direct, shop, battle, after))
    return _rank(result)


def evaluate_role_choices(state: PlanningState, candidates: Iterable[int | UnitEntry],
                          estimator: BattlePassEstimator, *, settings: ScoreSettings = DEFAULT_SETTINGS,
                          shelf_model: ShopShelfModel = DEFAULT_SHELVES, shop_curve: ShopCurve | None = None,
                          max_refreshes: int | None = None):
    return _collection_choices(state, candidates, estimator, settings, shelf_model, shop_curve, None, False,
                               max_refreshes)


def evaluate_relic_choices(state: PlanningState, candidates: Iterable[int | RelicEntry],
                           estimator: BattlePassEstimator, catalog: FeatureCatalog | None = None, *,
                           settings: ScoreSettings = DEFAULT_SETTINGS, shelf_model: ShopShelfModel = DEFAULT_SHELVES,
                           shop_curve: ShopCurve | None = None, max_refreshes: int | None = None):
    return _collection_choices(state, candidates, estimator, settings, shelf_model, shop_curve, catalog, True,
                               max_refreshes)


def evaluate_event_options(state: PlanningState, options: int | Sequence[EventOption | EventChoiceEntry],
                           estimator: BattlePassEstimator, deduct_condition_principal: bool | None = None, *,
                           event_tree: Mapping[int, Sequence[EventOption]] | None = None,
                           settings: ScoreSettings = DEFAULT_SETTINGS, catalog: FeatureCatalog | None = None,
                           shelf_model: ShopShelfModel = DEFAULT_SHELVES, shop_curve: ShopCurve | None = None,
                           shop_distribution_fn: Callable[[PlanningState], PointDistribution] | None = None,
                           future_score_distribution: PointDistribution | None = None,
                           future_score_remainder: int = 0,
                           future_score_ticks_distribution: PointDistribution | None = None,
                           target_score: int = 0, lambda_rate: float = 0.0,
                           first_continuation: bool = False,
                           max_refreshes: int | None = None) -> list[EvaluatedCandidate]:
    """Expand observations before choosing each continuation; rank feasible root choices.

    future_score_distribution is the remaining non-shop, non-event score *conditional on clear*
    (with optional future_score_remainder in [0, 99] hundredths). Alternatively, pass
    future_score_ticks_distribution in exact integer hundredths (e.g. from
    convolve_official_score_pmf) so _OfficialOutcome.remainder is carried until settlement.
    By default shop payouts use their full PMF. A custom scalar curve alone specifies a
    deterministic payout scenario. Supply shop_distribution_fn for uncertain custom payouts.
    """
    tree = default_event_tree()
    if event_tree:
        tree.update(event_tree)
    deduct = True if deduct_condition_principal is None else deduct_condition_principal
    if lambda_rate < 0 or not 0 <= future_score_remainder < 100:
        raise ValueError("negative time price or invalid future_score_remainder")

    def choices_at(event_id, s):
        rules = tree[event_id]
        if event_id in EVENT_BATTLE_IDS and event_id not in (event_tree or {}):
            calibrated = []
            for rule, power in zip(rules, (1.0, 2.5)):
                p = estimator.estimate(s, BattleExam(rule.choice_id, 0, power)).lcb_prob
                win, loss = rule.branches
                calibrated.append(replace(rule, branches=(replace(win, probability=p), replace(loss, probability=1-p))))
            rules = calibrated
        return rules

    def catalog_rule(entry):
        # The catalog contains result ids, not joint outcome probabilities. Resolve these
        # through the protocol rules or a supplied empirical tree before pricing a choice.
        for rule in choices_at(entry.event_id, state):
            if rule.choice_id == entry.choice_id:
                return replace(rule, condition_value=entry.condition_value if entry.condition_type == 1 else 0)
        raise ValueError(f"missing outcome rule for catalog event choice {entry.choice_id}")

    def checked(pmf):
        if not isclose(fsum(pmf.values()), 1.0, abs_tol=1e-12) or any(not 0 <= p <= 1 for p in pmf.values()):
            raise ValueError("event forecast PMF must sum to one")
        return pmf

    if future_score_ticks_distribution is not None:
        future_ticks = checked(future_score_ticks_distribution)
    else:
        future = {0: 1.0} if future_score_distribution is None else checked(future_score_distribution)
        future_ticks = {extra * 100 + future_score_remainder: q for extra, q in future.items()}

    future_by_rem: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for extra_ticks, q in future_ticks.items():
        if q:
            extra_pts, extra_rem = divmod(extra_ticks, 100)
            future_by_rem[extra_rem].append((extra_pts, q))
    has_fractional_future = any(extra_rem != 0 for extra_rem in future_by_rem)

    def wallet(s):
        if shop_distribution_fn:
            return fsum(v * p for v, p in checked(shop_distribution_fn(s)).items())
        return _wallet_value(s, settings, shelf_model, shop_curve, max_refreshes)

    def settled_wallet(s):
        if not has_fractional_future:
            return wallet(s)
        total = 0.0
        for extra_rem, extra_items in future_by_rem.items():
            q_rem = fsum(q for _, q in extra_items)
            carry_pts, combined_rem = divmod(s.score_remainder + extra_rem, 100)
            s_rem = s if combined_rem == s.score_remainder else replace(s, score_remainder=combined_rem)
            total += q_rem * (carry_pts + wallet(s_rem))
        return total

    initial_shop = settled_wallet(state)
    initial_battle = battle_value(state, estimator)

    def evaluate_leaves(ident, leaves):
        direct = shop = battle = hit = time = 0.0
        for leaf in leaves:
            s, w = leaf.state, leaf.probability
            direct += w * (s.confirmed_pts - state.confirmed_pts)
            balance = settled_wallet(s)
            shop += w * (balance - initial_shop)
            passes, survival, fight_time = pass_profile(s, estimator)
            battle += w * (fsum(e.weight_pts * p for e, p in zip(s.remaining_battles, passes)) - initial_battle)
            time += w * (leaf.elapsed_sec + fight_time)
            if target_score > 0:
                leaf_hit = 0.0
                for extra_rem, extra_items in future_by_rem.items():
                    carry_pts, combined_rem = divmod(s.score_remainder + extra_rem, 100)
                    s_rem = s if combined_rem == s.score_remainder else replace(s, score_remainder=combined_rem)
                    if shop_distribution_fn:
                        payouts = checked(shop_distribution_fn(s_rem))
                    elif shop_curve:
                        payouts = {balance if (not has_fractional_future and s_rem is s) else shop_curve(s_rem): 1.0}
                    else:
                        eff_max_refreshes = s_rem.shop_max_refreshes if max_refreshes is None else max_refreshes
                        payouts = shop_score_distribution(
                            s_rem.gold, s_rem.remaining_shops, settings, s_rem.difficulty,
                            discount_model=s_rem.discount, shelf_model=shelf_model,
                            max_refreshes=eff_max_refreshes,
                            owned_unit_ids=s_rem.owned_unit_ids, owned_relic_ids=s_rem.relic_ids,
                            score_remainder=combined_rem,
                            future_refresh_available=s_rem.future_refresh_available,
                            future_max_refreshes=s_rem.future_max_refreshes,
                            future_shelf_models=s_rem.future_shop_models,
                            future_gold_inflows=s_rem.future_gold_inflows,
                            gold_step=s_rem.shop_gold_step,
                        )
                    base_confirmed = s.confirmed_pts + carry_pts
                    leaf_hit += fsum(
                        p * q
                        for pts, p in payouts.items()
                        for extra_pts, q in extra_items
                        if base_confirmed + pts + extra_pts >= target_score
                    )
                hit += w * survival * leaf_hit
        value = hit - lambda_rate * time if target_score > 0 else direct + shop + battle
        return EvaluatedCandidate(ident, value, direct, shop, battle,
                                  leaves[0].state if len(leaves) == 1 else None, hit, time, tuple(leaves))

    def expand(s, choices, elapsed, history, branch_path, visiting):
        ranked = []
        for option in choices:
            if s.gold < option.condition_value:
                continue
            leaves = []
            for index, branch in enumerate(option.branches):
                if not branch.probability:
                    continue
                gold = s.gold - (option.condition_value if deduct else 0) + branch.gold_delta
                after = award_collections(replace(s, gold=gold), settings, unit_ids=branch.unit_ids,
                                          relic_ids=branch.relic_ids, new_units=branch.new_units,
                                          new_relics=branch.new_relics, catalog=catalog)
                time = elapsed + option.time_sec + branch.elapsed_sec
                path = (*history, option.choice_id)
                indices = (*branch_path, index)
                child = branch.next_event_id
                if child is None:
                    leaves.append(EventLeaf(branch.probability, after, time, path, indices))
                    continue
                if child in visiting:
                    raise ValueError(f"cycle in event chain at {child}")
                continuations = expand(after, choices_at(child, after), time, path, indices, visiting | {child})
                if continuations:
                    chosen = continuations[0] if first_continuation else _rank(continuations)[0]
                    leaves.extend(replace(o, probability=o.probability * branch.probability) for o in chosen.outcomes)
                else:
                    leaves.append(EventLeaf(branch.probability, after, time, path, indices))
            ranked.append(evaluate_leaves(option.choice_id, leaves))
        return ranked

    roots = choices_at(options, state) if isinstance(options, int) else [
        catalog_rule(option) if isinstance(option, EventChoiceEntry) else option for option in options]
    return _rank(expand(state, roots, 0.0, (), (), {options} if isinstance(options, int) else set()))


@dataclass(frozen=True)
class ScoreCeilingEstimate:
    """Sound optimistic upper bound on final clear score from the current state and remaining map.

    - ``guaranteed_pts``: minimum final clear score across all valid clear paths (counting
      confirmed points plus unavoidable structural block/area/battle-win points, with zero
      random drops or shop purchases).
    - ``optimistic_upper_bound``: sound upper bound on final clear score computed in exact
      official integer-hundredths arithmetic over all feasible actions; hard-retirement is
      safe ONLY when ``optimistic_upper_bound < target_score``.
    - ``max_remaining_gold``: current wallet plus maximum gold earnable along any remaining
      clear path (using optimistic battle rem_sec=limit_time_sec (90s) with node #41 & guild
      multiplier, recorded gold overrides, plus best-case event gold branches).
    - ``max_shop_pts``: maximum official score points convertible at remaining shops under the
      best attainable discount (additive #21 + relic 40003 + guild extra discount, capped at 90%)
      and cheapest valid shop item prices with refresh fees.
    """

    guaranteed_pts: int
    optimistic_upper_bound: int
    max_remaining_gold: int
    max_shop_pts: int


def _prune_pareto_ticks_gold(pairs: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted(pairs, key=lambda pair: (-pair[0], -pair[1]))
    frontier: list[tuple[int, int]] = []
    best_gold = -1
    for ticks, gold in ordered:
        if gold > best_gold:
            frontier.append((ticks, gold))
            best_gold = gold
    return frontier


def _prune_event_leaves(leaves: Iterable[tuple[int, int, int]]) -> tuple[tuple[int, int, int], ...]:
    """Prune (extra_ticks, net_gold_delta, min_entry_gold) leaves dominated in all 3 coordinates."""
    ordered = sorted(leaves, key=lambda leaf: (leaf[2], -leaf[0], -leaf[1]))
    kept: list[tuple[int, int, int]] = []
    for cand in ordered:
        t, g, req = cand
        if any(kt >= t and kg >= g and kreq <= req for kt, kg, kreq in kept):
            continue
        kept.append(cand)
    return tuple(kept)


def _enumerate_event_leaves(
    event_id: int,
    tree: Mapping[int, Sequence[EventOption]],
    unit_ticks: int,
    relic_ticks: int,
    deduct: bool,
    visiting: frozenset[int] = frozenset(),
    *,
    owned_unit_ids: frozenset[int] = frozenset(),
    owned_relic_ids: frozenset[int] = frozenset(),
) -> list[tuple[int, int, int]]:
    """Enumerate all feasible (extra_ticks, net_gold_delta, min_entry_gold) leaves of an event.

    Event/arena battles (1105/1109/1113/1117) contribute only their event gold deltas and
    never add normal_wins or ex_wins battle points.
    """
    if event_id in visiting:
        raise ValueError(f"cycle in event chain at {event_id}")
    visiting = visiting | {event_id}
    leaves: list[tuple[int, int, int]] = []
    for option in tree[event_id]:
        cost = option.condition_value
        deducted = cost if deduct else 0
        for branch in option.branches:
            if branch.probability <= 0:
                continue
            new_named_u = set(branch.unit_ids) - owned_unit_ids
            new_named_r = set(branch.relic_ids) - owned_relic_ids
            units = len(new_named_u) + branch.new_units
            relics = len(new_named_r) + branch.new_relics
            ticks = units * unit_ticks + relics * relic_ticks
            gold_delta = branch.gold_delta - deducted
            step_req = cost
            # Execution settles the earned prefix if no continuation option is affordable,
            # so record (ticks, gold_delta, step_req) as a valid terminal outcome before expanding.
            leaves.append((ticks, gold_delta, step_req))
            if branch.next_event_id is not None and branch.next_event_id in tree:
                next_u = owned_unit_ids | new_named_u
                next_r = owned_relic_ids | new_named_r
                for sub_ticks, sub_gold, sub_req in _enumerate_event_leaves(
                    branch.next_event_id,
                    tree,
                    unit_ticks,
                    relic_ticks,
                    deduct,
                    visiting,
                    owned_unit_ids=next_u,
                    owned_relic_ids=next_r,
                ):
                    total_req = max(step_req, sub_req - gold_delta)
                    leaves.append((ticks + sub_ticks, gold_delta + sub_gold, total_req))
    return leaves


def _tier_prefix_costs(tiers: Sequence[tuple[int, int]], budget_cap: int) -> list[int]:
    costs = [0]
    total = 0
    for price, cap in sorted(tiers):
        for _ in range(cap):
            total += price
            if total > budget_cap:
                return costs
            costs.append(total)
    return costs


def _prune_min_gold_table(table: Mapping[int, int]) -> tuple[tuple[int, int], ...]:
    kept: list[tuple[int, int]] = []
    min_cost: int | None = None
    for base_pts in sorted(table, reverse=True):
        cost = table[base_pts]
        if min_cost is None or cost < min_cost:
            kept.append((cost, base_pts))
            min_cost = cost
    kept.reverse()
    return tuple(kept)


def _single_shop_min_gold_table(
    spec_key: tuple[int, int, int, tuple[float, float, float], int, str, bool, int, int, int],
    discount: ShopDiscountModel,
    settings: ScoreSettings,
    budget_cap: int,
) -> tuple[tuple[int, int], ...]:
    """Exact minimum gold needed per achievable base_pts at one RegionalShopSpec visit.

    Fixed slots (e.g. Area 4 fixed 4* relics) are counted at most ONCE per visit; renewable
    slots are available at most once per shelf across initial + up to max_refreshes shelves,
    paying cumulative settings.shop_refresh_costs[:r].
    """
    (
        relic_slots,
        random_slots,
        choice_slots,
        star_probs,
        fixed_slots,
        fixed_kind,
        refresh_available,
        max_refreshes,
        max_relic_mult,
        max_unit_mult,
    ) = spec_key
    fees = tuple(settings.shop_refresh_costs)
    max_r = min(max_refreshes, len(fees)) if refresh_available else 0
    star_kinds = (ShopItemKind.RELIC_1STAR, ShopItemKind.RELIC_2STAR, ShopItemKind.RELIC_3STAR)
    nonfixed_prices = [
        discount.price(BASE_PRICES[kind])
        for kind, prob in zip(star_kinds, star_probs, strict=True)
        if prob > 0.0
    ]
    p_nonfixed = min(nonfixed_prices) if (relic_slots > 0 and nonfixed_prices) else None
    p_fixed = discount.price(BASE_PRICES[ShopItemKind(fixed_kind)]) if fixed_slots > 0 else None
    p_random = discount.price(BASE_PRICES[ShopItemKind.RANDOM_IMPRINT])
    p_choice = discount.price(BASE_PRICES[ShopItemKind.CHOICE_IMPRINT])

    best_cost: dict[int, int] = {0: 0}
    for r in range(max_r + 1):
        fee = sum(fees[:r])
        if fee > budget_cap:
            break
        shelves = 1 + r
        spend_cap = budget_cap - fee
        relic_tiers: list[tuple[int, int]] = []
        if p_nonfixed is not None and relic_slots > 0:
            relic_tiers.append((p_nonfixed, shelves * relic_slots))
        if p_fixed is not None and fixed_slots > 0:
            relic_tiers.append((p_fixed, fixed_slots))
        unit_tiers: list[tuple[int, int]] = []
        if random_slots > 0:
            unit_tiers.append((p_random, shelves * random_slots))
        if choice_slots > 0:
            unit_tiers.append((p_choice, shelves * choice_slots))
        relic_costs = _tier_prefix_costs(relic_tiers, spend_cap)
        unit_costs = _tier_prefix_costs(unit_tiers, spend_cap)
        r_pts = settings.relic_pts * max_relic_mult
        u_pts = settings.unit_pts * max_unit_mult
        for k_r, c_r in enumerate(relic_costs):
            rem = spend_cap - c_r
            r_base = k_r * r_pts
            for k_u, c_u in enumerate(unit_costs):
                if c_u > rem:
                    break
                b = r_base + k_u * u_pts
                cost = fee + c_r + c_u
                prev = best_cost.get(b)
                if prev is None or cost < prev:
                    best_cost[b] = cost
    return _prune_min_gold_table(best_cost)


def _unbounded_shop_base_pts(
    budget: int,
    discount: ShopDiscountModel,
    settings: ScoreSettings,
    *,
    max_relic_mult: int = 1,
    max_unit_mult: int = 1,
) -> int:
    """Exact unbounded conversion ceiling using cheapest 1* relic and random imprint prices."""
    if budget <= 0:
        return 0
    p_r = discount.price(BASE_PRICES[ShopItemKind.RELIC_1STAR])
    p_u = discount.price(BASE_PRICES[ShopItemKind.RANDOM_IMPRINT])
    r_pts = settings.relic_pts * max_relic_mult
    u_pts = settings.unit_pts * max_unit_mult
    if r_pts <= 0 and u_pts <= 0:
        return 0
    if r_pts <= 0:
        return (budget // p_u) * u_pts
    if u_pts <= 0:
        return (budget // p_r) * r_pts
    g = gcd(p_r, p_u)
    a = p_u // g
    b = p_r // g
    best = 0
    if a * r_pts >= b * u_pts:
        limit = min(budget // p_u, b - 1)
        for k_u in range(limit + 1):
            k_r = (budget - k_u * p_u) // p_r
            val = k_r * r_pts + k_u * u_pts
            if val > best:
                best = val
    else:
        limit = min(budget // p_r, a - 1)
        for k_r in range(limit + 1):
            k_u = (budget - k_r * p_r) // p_u
            val = k_r * r_pts + k_u * u_pts
            if val > best:
                best = val
    return best


def _build_ceiling_dag(
    remaining_nodes: Sequence[MapNode],
    *,
    start_node_ids: Iterable[int] | None = None,
) -> tuple[dict[int, MapNode], dict[int, tuple[int, ...]], dict[int, list[int]],
           tuple[int, ...], tuple[int, ...], set[int], set[int], set[int], set[int]]:
    by_id: dict[int, MapNode] = {}
    areas: dict[int, list[MapNode]] = defaultdict(list)
    for node in remaining_nodes:
        if node.block_id in by_id:
            raise ValueError(f"duplicate block_id {node.block_id}")
        by_id[node.block_id] = node
        areas[node.area].append(node)
    floors = sorted(areas)
    area_starts: dict[int, tuple[int, ...]] = {}
    area_ends: set[int] = set()
    col_fallback_edges: dict[int, list[int]] = {}
    for area in floors:
        group = areas[area]
        first_col = min(n.column for n in group)
        non_clear = [n for n in group if n.block_type not in (BlockType.CLEAR, BlockType.UNKNOWN)]
        last_col = max((n.column for n in non_clear), default=first_col)
        area_starts[area] = tuple(n.block_id for n in group if n.column == first_col)
        area_ends.update(
            n.block_id for n in non_clear if n.is_area_last_point or n.column == last_col
        )
        has_intra = any(
            c in by_id and by_id[c].area == area for n in group for c in n.next_block_ids
        )
        if not has_intra:
            by_col: dict[int, list[int]] = defaultdict(list)
            for n in group:
                by_col[n.column].append(n.block_id)
            cols = sorted(by_col)
            for col_idx in range(len(cols) - 1):
                nxt_ids = by_col[cols[col_idx + 1]]
                for bid in by_col[cols[col_idx]]:
                    col_fallback_edges[bid] = list(nxt_ids)

    children: dict[int, tuple[int, ...]] = {}
    parents: dict[int, list[int]] = {i: [] for i in by_id}
    clear_ends: set[int] = set()
    for idx, area in enumerate(floors):
        for n in areas[area]:
            edges = [c for c in n.next_block_ids if c in by_id]
            if not edges and n.block_id in col_fallback_edges:
                edges = list(col_fallback_edges[n.block_id])
            crosses_area = any(by_id[c].area != area for c in edges)
            if crosses_area:
                area_ends.add(n.block_id)
            if idx + 1 < len(floors) and n.block_id in area_ends and not crosses_area:
                edges.extend(area_starts[floors[idx + 1]])
            children[n.block_id] = tuple(dict.fromkeys(edges))
            for child in children[n.block_id]:
                parents[child].append(n.block_id)
            if not children[n.block_id] and area == floors[-1] and (
                n.block_id in area_ends or n.block_type == BlockType.CLEAR
            ):
                clear_ends.add(n.block_id)

    if start_node_ids is not None:
        starts = tuple(dict.fromkeys(int(i) for i in start_node_ids))
        if not starts or any(i not in by_id for i in starts):
            raise ValueError("supply at least one valid entry block")
    else:
        starts = tuple(n.block_id for n in areas[floors[0]] if not parents[n.block_id])
        if not starts:
            starts = area_starts[floors[0]]
    try:
        order = tuple(TopologicalSorter(parents).static_order())
    except CycleError as exc:
        raise ValueError("cyclic labyrinth map") from exc

    reachable: set[int] = set(starts)
    for i in order:
        if i in reachable:
            reachable.update(children[i])

    node_areas = {
        by_id[i].area for i in reachable if by_id[i].block_type not in (BlockType.CLEAR, BlockType.UNKNOWN)
    }
    return by_id, children, parents, starts, order, area_ends, clear_ends, node_areas, reachable


def estimate_score_ceiling(
    state: PlanningState,
    remaining_nodes: Sequence[MapNode],
    settings: ScoreSettings = DEFAULT_SETTINGS,
    *,
    economy_profile: MacroEconomyProfile | None = None,
    remaining_areas: Iterable[int] = (),
    event_tree: Mapping[int, Sequence[EventOption]] | None = None,
    deduct_condition_principal: bool = True,
    node_data: Mapping[int, object] | None = None,
    override_collections: Mapping[int, tuple[int, int]] | None = None,
    override_gold_deltas: Mapping[int, int] | None = None,
    effective_event_ids: Mapping[int, int | None] | None = None,
    outcome_specs: Mapping[int, NodeOutcomeSpec] | None = None,
    start_node_ids: Iterable[int] | None = None,
    shelf_model: ShopShelfModel | None = None,
) -> ScoreCeilingEstimate:
    """Compute a sound optimistic upper bound on final clear score from ``state`` + ``remaining_nodes``.

    Evaluates the optimistic DAG recurrence in exact official integer hundredths over ALL
    feasible branches (never expected-value-selected branches), including:
    - Explicit entry blocks via ``start_node_ids`` (when provided) instead of inferring from
      ``min(area)``.
    - Optimistic battle gold at ``rem_sec=profile.limit_time_sec`` (90s default) with
      ``max(profile.boss_team_gold_bonus)``, node #41 (1.5x), guild multiplier, and any larger
      recorded ``gold_delta`` / ``override_gold_deltas`` / ``outcome_specs`` gold deltas.
    - Best-case event outcomes from ``default_event_tree()`` (plus optional ``event_tree``),
      preserving unconditional node rewards when no root option is affordable, retaining
      prefix rewards whenever a continuation branch is unaffordable, and honoring recorded
      ``node_data[i].event_id`` / ``effective_event_ids``. Event/arena battles
      (``1105/1109/1113/1117``) occur on ``BlockType.EVENT`` nodes and award ONLY event gold;
      they NEVER add ``normal_wins`` or ``ex_wins`` battle win counts.
    - Authoritative replay reward overrides via ``node_data`` (``role_choices``, ``relic_choices``,
      ``extra_units``, ``extra_relics``, ``shop_shelves``, ``refresh_available``),
      ``override_collections``, ``outcome_specs``, and empirical ``shelf_model`` item support
      including ``collection_count`` multiplicities regardless of ``economy_profile``.
    - Best-case shop conversion under the maximum attainable discount (additive node #21 25% +
      relic 40003 10% + guild extra discount, capped at 90%), counting Area 4 fixed relic slots
      at most once per visit and renewable slots at most once per shelf with refresh fees.
    """
    from .economy import GuildEconomy, battle_gold_reward, event_pool_for_area, macro_total_collections

    rate = settings.score_rates[state.difficulty]
    start_ticks = state.confirmed_pts * 100 + state.score_remainder
    extra_areas_input = set(remaining_areas)

    if not remaining_nodes:
        extra_base = sum(settings.area_clear_pts[a] for a in sorted(extra_areas_input) if a in settings.area_clear_pts)
        pts = (start_ticks + extra_base * rate) // 100
        return ScoreCeilingEstimate(pts, pts, state.gold, 0)

    (
        by_id, children, parents, starts, order, area_ends, clear_ends, node_areas, reachable,
    ) = _build_ceiling_dag(remaining_nodes, start_node_ids=start_node_ids)
    extra_areas = {a for a in extra_areas_input if a not in node_areas and a in settings.area_clear_pts}
    extra_area_ticks = sum(settings.area_clear_pts[a] for a in extra_areas) * rate

    final_area = economy_profile.final_area if economy_profile is not None else max(settings.area_clear_pts, default=5)
    has_21 = state.has_enhance_node_21 or (economy_profile.has_enhance_node_21 if economy_profile is not None else False)
    has_41 = state.has_enhance_node_41 or (economy_profile.has_enhance_node_41 if economy_profile is not None else False)
    extra_disc = max(
        state.extra_discount_pct,
        economy_profile.guild.extra_shop_discount_pct if economy_profile is not None else 0,
    )
    gold_mult = max(
        state.gold_income_multiplier,
        economy_profile.guild.gold_income_multiplier if economy_profile is not None else 0.0,
    )
    if economy_profile is not None:
        max_boss_bonus = max(economy_profile.boss_team_gold_bonus) if economy_profile.boss_team_gold_bonus else 0
        boss_bonus = (max_boss_bonus, 0, 0)
        optimistic_rem = economy_profile.limit_time_sec
        use_regional_specs = bool(economy_profile.regional_shop_specs)
    else:
        boss_bonus = (2300, 1400, 0)
        optimistic_rem = OPTIMISTIC_BATTLE_REM_SEC
        use_regional_specs = False
    guild_for_gold = GuildEconomy(
        0, "ceiling", "ceiling", extra_shop_discount_pct=extra_disc, gold_income_multiplier=gold_mult,
    )

    can_clear: dict[int, bool] = {}
    has_shop_at_or_after: dict[int, bool] = {}
    for i in reversed(order):
        if i not in reachable:
            can_clear[i] = False
            has_shop_at_or_after[i] = False
            continue
        can_clear[i] = (i in clear_ends) or any(can_clear[c] for c in children[i])
        has_shop_at_or_after[i] = (
            by_id[i].block_type == BlockType.SHOP
            or any(has_shop_at_or_after[c] for c in children[i] if can_clear[c])
        )

    def _collections_for(i: int, node: MapNode) -> tuple[int, int]:
        kind = node.block_type
        if override_collections is not None and i in override_collections:
            u, r = override_collections[i]
            if u < 0 or r < 0:
                raise ValueError(f"negative collection override on block {i}")
            return int(u), int(r)
        structural_u = int(kind == BlockType.LINK)
        structural_r = int(kind == BlockType.RELIC)
        if economy_profile is not None:
            base_u, base_r = macro_total_collections(node, economy_profile)
        else:
            base_u, base_r = structural_u, structural_r
        data = node_data.get(i) if node_data is not None else None
        if data is None:
            return base_u, base_r
        ex_u = getattr(data, "extra_units", None)
        ex_r = getattr(data, "extra_relics", None)
        has_role = bool(getattr(data, "role_choices", ()))
        has_relic = bool(getattr(data, "relic_choices", ()))
        u = structural_u + int(ex_u) if ex_u is not None else max(base_u, int(has_role))
        r = structural_r + int(ex_r) if ex_r is not None else max(base_r, int(has_relic))
        if u < 0 or r < 0:
            raise ValueError(f"negative node collection total on block {i}")
        return u, r

    node_collections: dict[int, tuple[int, int]] = {i: _collections_for(i, n) for i, n in by_id.items()}

    active_shop_nodes = [n for i, n in by_id.items() if can_clear[i] and n.block_type == BlockType.SHOP]
    prior_relic_source = any(
        can_clear[i] and has_shop_at_or_after[i] and (
            n.block_type in (BlockType.RELIC, BlockType.EVENT)
            or node_collections[i][1] > 0
            or (
                economy_profile is None
                and n.block_type in (BlockType.NORMAL_BATTLE, BlockType.EX_BATTLE, BlockType.BOSS)
            )
        )
        for i, n in by_id.items()
    )

    def _shop_node_can_refresh(shop_node: MapNode) -> bool:
        data = node_data.get(shop_node.block_id) if node_data is not None else None
        if data is not None:
            shelves = getattr(data, "shop_shelves", ()) or ()
            if len(shelves) > 1 or bool(getattr(data, "refresh_available", False)):
                return True
        if use_regional_specs and economy_profile is not None:
            return economy_profile.shop_spec_for_area(shop_node.area).refresh_available
        return not state.future_refresh_available or any(state.future_refresh_available)

    shop_can_unlock_40003 = len(active_shop_nodes) > 1 or (
        len(active_shop_nodes) == 1 and _shop_node_can_refresh(active_shop_nodes[0])
    )
    can_have_40003 = (
        (40003 in state.relic_ids)
        or (economy_profile is not None and 40003 in economy_profile.guild.starting_relic_ids)
        or (bool(active_shop_nodes) and (prior_relic_source or shop_can_unlock_40003))
    )
    optimistic_discount = ShopDiscountModel(has_21, can_have_40003, extra_disc)

    # Use interior win probabilities so both win and loss branches of event battles
    # (1105/1109/1113/1117, whose loss branch pays 500 gold) remain feasible in the ceiling.
    tree = default_event_tree(0.5, 0.5)
    custom_event_ids: tuple[int, ...] = ()
    if event_tree:
        custom_event_ids = tuple(k for k in event_tree if k not in tree)
        tree.update(event_tree)
    unit_ticks = settings.unit_pts * rate
    relic_ticks = settings.relic_pts * rate
    owned_u = state.owned_unit_ids
    owned_r = frozenset(state.relic_ids)
    event_cache: dict[tuple[int | None, int | None], tuple[tuple[int, int, int], ...]] = {}

    def event_leaves_for(event_id: int | None, area: int) -> tuple[tuple[int, int, int], ...]:
        key_id = event_id if (event_id is not None and event_id in tree) else None
        pool_area = None if (key_id is not None or economy_profile is None) else int(area)
        cache_key = (key_id, pool_area)
        if cache_key not in event_cache:
            if key_id is not None:
                raw = _enumerate_event_leaves(
                    key_id,
                    tree,
                    unit_ticks,
                    relic_ticks,
                    deduct_condition_principal,
                    owned_unit_ids=owned_u,
                    owned_relic_ids=owned_r,
                )
            else:
                raw = []
                if pool_area is not None:
                    pool_ids = tuple(dict.fromkeys((*event_pool_for_area(pool_area), *custom_event_ids)))
                else:
                    pool_ids = tuple(tree.keys())
                for eid in pool_ids:
                    if eid in tree:
                        raw.extend(
                            _enumerate_event_leaves(
                                eid,
                                tree,
                                unit_ticks,
                                relic_ticks,
                                deduct_condition_principal,
                                owned_unit_ids=owned_u,
                                owned_relic_ids=owned_r,
                            )
                        )
            event_cache[cache_key] = _prune_event_leaves(raw) if raw else ((0, 0, 0),)
        return event_cache[cache_key]

    skip_start = economy_profile is not None and not economy_profile.count_start_block
    guar_ticks: dict[int, int] = {}
    node_outcomes: dict[int, tuple[tuple[int, int, int], ...]] = {}
    for i, node in by_id.items():
        kind = node.block_type
        if kind in (BlockType.CLEAR, BlockType.UNKNOWN) or (skip_start and kind == BlockType.START):
            guar_base = 0
        else:
            guar_base = (
                settings.block_pts.get(node.area, 0)
                + (settings.area_clear_pts.get(node.area, 0) if i in area_ends else 0)
                + (settings.normal_pts if kind == BlockType.NORMAL_BATTLE else 0)
                + (settings.ex_pts if kind == BlockType.EX_BATTLE else 0)
                + (settings.boss_pts if kind == BlockType.BOSS else 0)
            )
        g_ticks = guar_base * rate
        guar_ticks[i] = g_ticks

        u, r = node_collections[i]
        coll_ticks = u * unit_ticks + r * relic_ticks
        gold_gain = battle_gold_reward(
            kind,
            area=node.area,
            final_area=final_area,
            rem_sec=optimistic_rem,
            has_enhance_node_41=has_41,
            guild=guild_for_gold,
            boss_teams_used=1,
            boss_team_gold_bonus=boss_bonus,
        )
        data = node_data.get(i) if node_data is not None else None
        if data is not None:
            data_gold = getattr(data, "gold_delta", None)
            if data_gold is not None:
                gold_gain = max(gold_gain, int(data_gold))
        if override_gold_deltas is not None and i in override_gold_deltas:
            gold_gain = max(gold_gain, int(override_gold_deltas[i]))

        spec_max_ticks: int | None = None
        if outcome_specs is not None and i in outcome_specs:
            spec = outcome_specs[i]
            gold_gain = max(gold_gain, int(spec.gold_delta))
            raw_pts = spec.direct_pts_buckets
            max_pts = raw_pts if isinstance(raw_pts, int) else max((s for s, p in raw_pts.items() if p > 0), default=0)
            spec_rem = spec.remainder if isinstance(spec, _OfficialOutcome) else 0
            spec_max_ticks = max_pts * 100 + spec_rem

        if kind == BlockType.EVENT:
            # Event nodes (including event/arena battles 1105/1109/1113/1117) NEVER increment
            # normal_wins or ex_wins; only event leaves, block/area clear points, and any
            # explicit node-level collection/gold overrides apply.
            if effective_event_ids is not None and i in effective_event_ids:
                eff_eid = effective_event_ids[i]
            elif data is not None and getattr(data, "event_id", None) is not None:
                eff_eid = getattr(data, "event_id")
            else:
                eff_eid = node.quest_id
            base_ticks = g_ticks + coll_ticks
            if spec_max_ticks is not None:
                base_ticks = max(base_ticks, spec_max_ticks)
            # Always include the unconditional no-option-taken fallback (base_ticks, gold_gain, 0)
            # so unaffordable root event choices never erase node-level rewards or gold overrides.
            raw_event_outcomes = [(base_ticks, gold_gain, 0)]
            raw_event_outcomes.extend(
                (base_ticks + extra_t, gold_gain + g_delta, max(0, req_g - gold_gain))
                for extra_t, g_delta, req_g in event_leaves_for(eff_eid, node.area)
            )
            node_outcomes[i] = _prune_event_leaves(raw_event_outcomes)
        else:
            direct_t = g_ticks + coll_ticks
            if spec_max_ticks is not None:
                direct_t = max(direct_t, spec_max_ticks)
            node_outcomes[i] = ((direct_t, gold_gain, 0),)

    start_set = set(starts)
    min_guar_out: dict[int, int] = {}
    max_gold_in: dict[int, int] = {}
    max_gold_out: dict[int, int] = {}
    for i in order:
        if not can_clear[i]:
            continue
        in_guar: int | None = 0 if i in start_set else None
        in_gold: int | None = state.gold if i in start_set else None
        for p in parents[i]:
            if p in min_guar_out:
                in_guar = min_guar_out[p] if in_guar is None else min(in_guar, min_guar_out[p])
                in_gold = max_gold_out[p] if in_gold is None else max(in_gold, max_gold_out[p])
        if in_guar is None or in_gold is None:
            continue
        min_guar_out[i] = in_guar + guar_ticks[i]
        max_gold_in[i] = in_gold
        feasible_gold = [max(0, in_gold + g) for _, g, req in node_outcomes[i] if in_gold >= req]
        max_gold_out[i] = max(feasible_gold) if feasible_gold else in_gold

    clear_targets = [i for i in clear_ends if i in min_guar_out]
    if not clear_targets:
        pts = (start_ticks + extra_area_ticks) // 100
        return ScoreCeilingEstimate(pts, pts, state.gold, 0)

    min_guaranteed_ticks = min(min_guar_out[i] for i in clear_targets) + extra_area_ticks
    guaranteed_pts = (start_ticks + min_guaranteed_ticks) // 100
    max_remaining_gold = max(state.gold, max(max_gold_out[i] for i in clear_targets))

    empirical_shelves = tuple(sh for _, sh in shelf_model.shelves) if shelf_model is not None else ()

    unbounded_r_mult = 1
    unbounded_u_mult = 1
    if not use_regional_specs:
        for sh in empirical_shelves:
            for it in sh:
                cnt = int(getattr(it, "collection_count", 1))
                if it.is_relic:
                    unbounded_r_mult = max(unbounded_r_mult, cnt)
                else:
                    unbounded_u_mult = max(unbounded_u_mult, cnt)
        if node_data is not None:
            for shop_node in active_shop_nodes:
                data = node_data.get(shop_node.block_id)
                for sh in getattr(data, "shop_shelves", ()) or ():
                    for it in sh:
                        cnt = int(getattr(it, "collection_count", 1))
                        if it.is_relic:
                            unbounded_r_mult = max(unbounded_r_mult, cnt)
                        else:
                            unbounded_u_mult = max(unbounded_u_mult, cnt)

    def spec_signature(shop_node: MapNode):
        assert economy_profile is not None
        spec = economy_profile.shop_spec_for_area(shop_node.area)
        relic_slots = spec.relic_slots
        random_slots = spec.random_imprint_slots
        choice_slots = spec.choice_imprint_slots
        p1, p2, p3 = spec.relic_star_probs
        fixed_slots = spec.fixed_relic_slots
        fixed_kind = spec.fixed_relic_kind
        refresh_avail = spec.refresh_available
        max_ref = spec.max_refreshes
        max_r_mult = 1
        max_u_mult = 1
        data = node_data.get(shop_node.block_id) if node_data is not None else None
        recorded_shelves = getattr(data, "shop_shelves", ()) or () if data is not None else ()
        if data is not None:
            if getattr(data, "refresh_available", False) or len(recorded_shelves) > 1:
                refresh_avail = True
            if len(recorded_shelves) > 1:
                max_ref = max(max_ref, len(recorded_shelves) - 1)
        all_shelves = (*recorded_shelves, *empirical_shelves)
        distinct_fixed_ids: set[int] = set()
        for sh in all_shelves:
            sh_nf = 0
            sh_fx = 0
            sh_rand = 0
            sh_ch = 0
            for it in sh:
                cnt = int(getattr(it, "collection_count", 1))
                if it.is_relic:
                    max_r_mult = max(max_r_mult, cnt)
                    fid = getattr(it, "fixed_slot_id", None)
                    if fid is not None:
                        sh_fx += 1
                        distinct_fixed_ids.add(int(fid))
                        if BASE_PRICES[it.kind] < BASE_PRICES[ShopItemKind(fixed_kind)]:
                            fixed_kind = it.kind.value
                    else:
                        sh_nf += 1
                        if it.kind == ShopItemKind.RELIC_1STAR:
                            p1 = max(p1, 1.0)
                        elif it.kind == ShopItemKind.RELIC_2STAR:
                            p2 = max(p2, 1.0)
                        elif it.kind in (ShopItemKind.RELIC_3STAR, ShopItemKind.RELIC_4STAR):
                            p3 = max(p3, 1.0)
                else:
                    max_u_mult = max(max_u_mult, cnt)
                    if it.kind == ShopItemKind.RANDOM_IMPRINT:
                        sh_rand += 1
                    else:
                        sh_ch += 1
            relic_slots = max(relic_slots, sh_nf)
            fixed_slots = max(fixed_slots, sh_fx, len(distinct_fixed_ids))
            random_slots = max(random_slots, sh_rand)
            choice_slots = max(choice_slots, sh_ch)
        return (
            relic_slots,
            random_slots,
            choice_slots,
            (p1, p2, p3),
            fixed_slots,
            fixed_kind,
            refresh_avail,
            max_ref,
            max_r_mult,
            max_u_mult,
        )

    empty_shop_key = () if use_regional_specs else False

    def add_shop(shop_key, shop_node: MapNode):
        if not use_regional_specs:
            return True
        sig = spec_signature(shop_node)
        counts = dict(shop_key)
        counts[sig] = counts.get(sig, 0) + 1
        return tuple(sorted(counts.items()))

    out_frontiers: dict[int, dict[object, list[tuple[int, int]]]] = {}
    for i in order:
        if i not in min_guar_out:
            continue
        in_by_sk: dict[object, list[tuple[int, int]]] = defaultdict(list)
        if i in start_set:
            in_by_sk[empty_shop_key].append((0, state.gold))
        for p in parents[i]:
            if p in out_frontiers:
                for sk, frontier in out_frontiers[p].items():
                    in_by_sk[sk].extend(frontier)
        is_shop = by_id[i].block_type == BlockType.SHOP
        shop_ahead = has_shop_at_or_after[i]
        out_by_sk: dict[object, list[tuple[int, int]]] = defaultdict(list)
        if shop_ahead:
            outcomes = node_outcomes[i]
            g_fallback = guar_ticks[i]
            for sk, raw_in in in_by_sk.items():
                pruned_in = _prune_pareto_ticks_gold(raw_in)
                next_sk = add_shop(sk, by_id[i]) if is_shop else sk
                dest = out_by_sk[next_sk]
                for t_in, g_in in pruned_in:
                    matched = False
                    for dt, dg, req in outcomes:
                        if g_in >= req:
                            dest.append((t_in + dt, max(0, g_in + dg)))
                            matched = True
                    if not matched:
                        dest.append((t_in + g_fallback, g_in))
        else:
            best_dt = max(
                (dt for dt, _, req in node_outcomes[i] if max_gold_in[i] >= req),
                default=guar_ticks[i],
            )
            for sk, raw_in in in_by_sk.items():
                pruned_in = _prune_pareto_ticks_gold(raw_in)
                next_sk = add_shop(sk, by_id[i]) if is_shop else sk
                dest = out_by_sk[next_sk]
                for t_in, g_in in pruned_in:
                    dest.append((t_in + best_dt, g_in))
        out_frontiers[i] = {sk: _prune_pareto_ticks_gold(pairs) for sk, pairs in out_by_sk.items()}

    max_spendable_gold = max(
        (g for i in clear_targets for frontier in out_frontiers[i].values() for _, g in frontier),
        default=0,
    )
    single_table_cache: dict[tuple, tuple[tuple[int, int], ...]] = {}
    multi_table_cache: dict[object, tuple[list[int], list[int]]] = {}

    def max_shop_base_for(shop_key, budget: int) -> int:
        if budget <= 0:
            return 0
        if not use_regional_specs:
            if not shop_key:
                return 0
            return _unbounded_shop_base_pts(
                budget, optimistic_discount, settings,
                max_relic_mult=unbounded_r_mult, max_unit_mult=unbounded_u_mult,
            )
        if not shop_key:
            return 0
        if shop_key not in multi_table_cache:
            combined: dict[int, int] = {0: 0}
            for sig, count in shop_key:
                if sig not in single_table_cache:
                    single_table_cache[sig] = _single_shop_min_gold_table(
                        sig, optimistic_discount, settings, max_spendable_gold,
                    )
                single = single_table_cache[sig]
                for _ in range(count):
                    nxt: dict[int, int] = {}
                    for b1, c1 in combined.items():
                        for c2, b2 in single:
                            c = c1 + c2
                            if c > max_spendable_gold:
                                break
                            b = b1 + b2
                            prev = nxt.get(b)
                            if prev is None or c < prev:
                                nxt[b] = c
                    combined = {b: c for c, b in _prune_min_gold_table(nxt)}
            pruned = _prune_min_gold_table(combined)
            multi_table_cache[shop_key] = ([c for c, _ in pruned], [b for _, b in pruned])
        costs, bases = multi_table_cache[shop_key]
        idx = bisect_right(costs, budget) - 1
        return bases[idx] if idx >= 0 else 0

    best_total_ticks = -1
    best_max_shop_ticks = 0
    for i in clear_targets:
        for sk, frontier in out_frontiers[i].items():
            for direct_t, spendable_g in frontier:
                shop_t = max_shop_base_for(sk, spendable_g) * rate
                if shop_t > best_max_shop_ticks:
                    best_max_shop_ticks = shop_t
                total_t = direct_t + shop_t + extra_area_ticks
                if total_t > best_total_ticks:
                    best_total_ticks = total_t

    optimistic_upper_bound = (start_ticks + max(0, best_total_ticks)) // 100
    max_shop_pts = best_max_shop_ticks // 100
    return ScoreCeilingEstimate(guaranteed_pts, optimistic_upper_bound, max_remaining_gold, max_shop_pts)
