"""Observed-shelf purchase decisions and the distribution of later shop settlements."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import lru_cache
from math import fsum, inf, isclose, isfinite

from labyrinth_nn.catalog.schema import ScoreSettings
from .scoring import DEFAULT_SETTINGS, relic_delta_pts, unit_delta_pts

_VALUE_TIE_TOL = 1e-9
_DISCOUNT_RELIC_ID = 40003


def _validate_nonneg_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _validate_pos_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class ShopDiscountModel:
    has_enhance_node_21: bool = True
    has_relic_40003: bool = False
    extra_discount_pct: int = 0

    @property
    def discount_pct(self) -> int:
        return 25 * self.has_enhance_node_21 + 10 * self.has_relic_40003 + self.extra_discount_pct

    def price(self, base_price: int) -> int:
        return base_price * (100 - min(90, self.discount_pct)) // 100


class ShopItemKind(StrEnum):
    RANDOM_IMPRINT = "RANDOM_IMPRINT"
    CHOICE_IMPRINT = "CHOICE_IMPRINT"
    RELIC_1STAR = "RELIC_1STAR"
    RELIC_2STAR = "RELIC_2STAR"
    RELIC_3STAR = "RELIC_3STAR"
    RELIC_4STAR = "RELIC_4STAR"


BASE_PRICES = dict(zip(ShopItemKind, (1200, 2800, 1800, 2800, 3800, 9999), strict=True))


@dataclass(frozen=True)
class ShopItem:
    kind: ShopItemKind | str
    relic_id: int | None = None
    extra_battle_pts: float = 0.0
    unit_id: int | None = None
    # For a recorded imprint offering an already-owned unit.
    collection_count: int = 1
    fixed_slot_id: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "kind", ShopItemKind(self.kind))
        if self.collection_count < 0 or not isfinite(self.extra_battle_pts):
            raise ValueError("invalid shop reward")
        if self.fixed_slot_id is not None:
            _validate_nonneg_int(self.fixed_slot_id, "fixed_slot_id")

    @property
    def base_price(self) -> int:
        return BASE_PRICES[self.kind]

    @property
    def is_relic(self) -> bool:
        return self.kind not in (ShopItemKind.RANDOM_IMPRINT, ShopItemKind.CHOICE_IMPRINT)


Shelf = tuple[ShopItem, ...]
RetentionValue = Callable[[int], float]


@dataclass(frozen=True)
class ShopShelfModel:
    """Empirical distribution over WHOLE shelves; lineup correlations are preserved.

    Supply counted replay observations for calibration. The two default shelves are
    example priors. labyrinth_coin_shop_lineup describes a different shop.
    """
    shelves: tuple[tuple[float, Shelf], ...] = (
        (0.5, (ShopItem("RANDOM_IMPRINT"), ShopItem("RELIC_1STAR"))),
        (0.5, (ShopItem("CHOICE_IMPRINT"), ShopItem("RELIC_2STAR"))),
    )

    def __post_init__(self):
        shelves = tuple((float(p), tuple(items)) for p, items in self.shelves)
        if not isclose(fsum(p for p, _ in shelves), 1.0, abs_tol=1e-12) or any(
                not 0 <= p <= 1 for p, _ in shelves):
            raise ValueError("shelf probabilities must sum to one")
        object.__setattr__(self, "shelves", tuple((p, s) for p, s in shelves if p))

    @classmethod
    def from_observations(cls, observations: Iterable[Iterable[ShopItem]]) -> ShopShelfModel:
        frequencies = Counter(tuple(s) for s in observations)
        total = frequencies.total()
        if not total:
            raise ValueError("no shelf observations")
        return cls(tuple((n / total, shelf) for shelf, n in frequencies.items()))


DEFAULT_DISCOUNT = ShopDiscountModel()
DEFAULT_SHELVES = ShopShelfModel()


@dataclass(frozen=True)
class ShopPlanResult:
    purchases: Shelf
    purchased_indices: tuple[int, ...]
    gold_remaining: int  # after visible purchases, before paying the chosen refresh fee
    should_refresh: bool
    refresh_cost: int
    expected_pts: float  # expected official collection points across all planned visits
    expected_value: float  # additionally includes tactical premiums and terminal retention


@dataclass(frozen=True)
class ShopCurveTable:
    """Precomputed gold-to-expected-points lookup table at step `gold_step`.

    Lookups conservatively snap `gold` down via `(gold // gold_step) * gold_step`
    and clamp at `max_gold`. At every multiple of `gold_step` within `[0, max_gold]`
    (and at all `gold` when the first inter-shop inflow is a multiple of `gold_step`),
    `lookup(gold)` equals `gold_to_pts_curve(gold, ..., gold_step=gold_step)`.
    """
    max_gold: int
    gold_step: int
    remaining_shops: int
    values: tuple[float, ...]

    def lookup(self, gold: int) -> float:
        _validate_nonneg_int(gold, "gold")
        if not self.remaining_shops or not self.values:
            return 0.0
        idx = min(gold // self.gold_step, len(self.values) - 1)
        return self.values[idx]

    def __call__(self, gold: int) -> float:
        return self.lookup(gold)

    def __getitem__(self, gold: int) -> float:
        return self.lookup(gold)

    def marginal(self, gold_before: int, delta_gold: int) -> float:
        return self.lookup(gold_before + delta_gold) - self.lookup(gold_before)

    def as_dict(self) -> dict[int, float]:
        return {i * self.gold_step: val for i, val in enumerate(self.values)}

    def __len__(self) -> int:
        return len(self.values)


def _efficiency(item, unit_pts, relic_pts, discount):
    effective = item.collection_count * (relic_pts if item.is_relic else unit_pts) + item.extra_battle_pts
    return discount.price(item.base_price) / effective if effective > 0 else float("inf")


def clearance_ladder(items: Iterable[ShopItem], gold: int, settings: ScoreSettings = DEFAULT_SETTINGS,
                     difficulty: int = 5, *, discount_model: ShopDiscountModel = DEFAULT_DISCOUNT,
                     coin_retention_value_fn: RetentionValue | None = None) -> Shelf:
    """Greedy clearance in ascending coins per effective point, with terminal coin protection."""
    u, r = unit_delta_pts(settings, difficulty), relic_delta_pts(settings, difficulty)
    bought = []
    for item in sorted(items, key=lambda it: _efficiency(it, u, r, discount_model)):
        price = discount_model.price(item.base_price)
        gain = item.collection_count * (r if item.is_relic else u) + item.extra_battle_pts
        if price <= gold:
            opportunity = coin_retention_value_fn(gold) - coin_retention_value_fn(gold - price) if coin_retention_value_fn else 0
            if gain > opportunity:
                bought.append(item)
                gold -= price
    return tuple(bought)


class _ModelMeta:
    """Precomputed symmetry groups for fixed slots and named-ID sets for one ShopShelfModel."""
    __slots__ = (
        "relevant_fixed_mask",
        "sym_groups",
        "solo_mask",
        "fid_to_group",
        "unit_ids",
        "relic_ids",
        "has_extra_pts",
        "max_shelf_cost",
    )

    def __init__(self, model: ShopShelfModel, discount: ShopDiscountModel):
        occurrences: dict[int, list[tuple]] = defaultdict(list)
        unit_ids: set[int] = set()
        relic_ids: set[int] = set()
        has_extra = False
        max_cost = 0
        for shelf_idx, (_, shelf) in enumerate(model.shelves):
            shelf_cost = 0
            for it in shelf:
                shelf_cost += discount.price(it.base_price)
                if it.extra_battle_pts != 0.0:
                    has_extra = True
                if it.fixed_slot_id is not None:
                    occurrences[it.fixed_slot_id].append(
                        (shelf_idx, it.kind, it.extra_battle_pts, it.unit_id, it.relic_id, it.collection_count)
                    )
                if it.collection_count > 0:
                    if it.is_relic:
                        if it.relic_id is not None:
                            relic_ids.add(it.relic_id)
                    elif it.unit_id is not None:
                        unit_ids.add(it.unit_id)
            if shelf_cost > max_cost:
                max_cost = shelf_cost
        by_profile: dict[tuple, list[int]] = defaultdict(list)
        relevant = 0
        for fid, occ in occurrences.items():
            relevant |= 1 << fid
            by_profile[tuple(sorted(occ))].append(fid)
        sym_groups = []
        solo_mask = 0
        fid_to_group: dict[int, int] = {}
        for group_idx, fids in enumerate(sorted(tuple(sorted(v)) for v in by_profile.values())):
            for fid in fids:
                fid_to_group[fid] = group_idx
            if len(fids) == 1:
                solo_mask |= 1 << fids[0]
            else:
                g_mask = 0
                prefixes = [0]
                for fid in fids:
                    g_mask |= 1 << fid
                    prefixes.append(g_mask)
                sym_groups.append((g_mask, tuple(prefixes)))
        self.relevant_fixed_mask = relevant
        self.sym_groups = tuple(sym_groups)
        self.solo_mask = solo_mask
        self.fid_to_group = fid_to_group
        self.unit_ids = frozenset(unit_ids)
        self.relic_ids = frozenset(relic_ids)
        self.has_extra_pts = has_extra
        self.max_shelf_cost = max_cost

    def canonicalize_fixed(self, fixed_mask: int) -> int:
        if not self.relevant_fixed_mask:
            return 0
        m = fixed_mask & self.relevant_fixed_mask
        if not self.sym_groups:
            return m
        out = m & self.solo_mask
        for g_mask, prefixes in self.sym_groups:
            bits = m & g_mask
            if bits:
                out |= prefixes[bits.bit_count()]
        return out


_EMPTY_SET: frozenset[int] = frozenset()
# (cost, base_ticks, gain_zero, extra_pts, units, relics, added_units, added_relics, fixed_added, indices)
_EMPTY_OPT = (0, 0, 0, 0.0, 0, 0, _EMPTY_SET, _EMPTY_SET, 0, ())


def _mix_pmfs(components):
    mass = defaultdict(float)
    for weight, pmf in components:
        for key, prob in pmf:
            mass[key] += weight * prob
    return tuple(mass.items())


class _ShopDP:
    """One immutable economic configuration. Caches are scoped to its lifetime."""

    def __init__(
        self,
        unit_ticks: int,
        relic_ticks: int,
        fees: tuple[int, ...],
        discount: ShopDiscountModel,
        schedule: tuple[tuple[ShopShelfModel, int, int], ...],
        homogeneous: bool,
        retention: RetentionValue | None,
        gold_step: int,
    ):
        self.unit_ticks = unit_ticks
        self.relic_ticks = relic_ticks
        self.no_frac = (unit_ticks % 100 == 0) and (relic_ticks % 100 == 0)
        self.fees = fees
        self.discount = discount
        self.schedule = schedule
        self.homogeneous = homogeneous
        self.retention = retention
        self.gold_step = gold_step
        self.unit_pts = unit_ticks / 100
        self.relic_pts = relic_ticks / 100
        self._post_40003_dp: _ShopDP | None = None

        unique_metas: dict[ShopShelfModel, _ModelMeta] = {}
        metas = []
        for model, _, _ in schedule:
            meta = unique_metas.get(model)
            if meta is None:
                meta = _ModelMeta(model, discount)
                unique_metas[model] = meta
            metas.append(meta)
        self._metas = tuple(metas)

        # Union of named unit/relic IDs and extra_battle_pts flags from shop index idx through the end.
        if homogeneous:
            self._suffix_units = (metas[0].unit_ids,)
            self._suffix_relics = (metas[0].relic_ids,)
            self._suffix_has_extra = (metas[0].has_extra_pts,)
        else:
            n_shops = len(schedule)
            suf_u: list[frozenset[int]] = [_EMPTY_SET] * n_shops
            suf_r: list[frozenset[int]] = [_EMPTY_SET] * n_shops
            suf_ex: list[bool] = [False] * n_shops
            acc_u = _EMPTY_SET
            acc_r = _EMPTY_SET
            acc_ex = False
            for idx in range(n_shops - 1, -1, -1):
                acc_u = acc_u | metas[idx].unit_ids
                acc_r = acc_r | metas[idx].relic_ids
                acc_ex = acc_ex or metas[idx].has_extra_pts
                suf_u[idx] = acc_u
                suf_r[idx] = acc_r
                suf_ex[idx] = acc_ex
            self._suffix_units = tuple(suf_u)
            self._suffix_relics = tuple(suf_r)
            self._suffix_has_extra = tuple(suf_ex)

        # Exact upper bound on useful entry gold at (shops_left, refresh) when retention is None.
        self._gold_cap_cache: dict[tuple[int, int], int] = {}

        self._shelf_cache: dict[tuple, tuple[tuple, tuple]] = {}
        self._model_compiled_cache: dict[tuple, tuple] = {}
        self._future_cache: dict[tuple, tuple[float, float, float]] = {}
        self._refresh_cache: dict[tuple, tuple[float, float, float]] = {}
        # Fast flat int-keyed caches for the common anonymous, zero-extra, zero-remainder, no-retention case.
        self._fast_future_caches: dict[int, dict[int, tuple[float, float]]] = {}
        self._fast_refresh_caches: dict[tuple[int, int, int], dict[int, tuple[float, float]]] = {}
        self._future_pmf_cache: dict[tuple, tuple[tuple[int, float], ...]] = {}
        self._checkout_cache: dict[tuple, tuple] = {}

    def _slot_idx(self, shops_left: int) -> int:
        return 0 if self.homogeneous else len(self.schedule) - shops_left

    def _snap(self, gold: int) -> int:
        step = self.gold_step
        return gold if step == 1 else (gold // step) * step

    def _discounted_dp(self) -> _ShopDP:
        if self.discount.has_relic_40003:
            return self
        if self._post_40003_dp is None:
            disc_after = replace(self.discount, has_relic_40003=True)
            factory = _cached_solver if self.retention is None else _ShopDP
            self._post_40003_dp = factory(
                self.unit_ticks,
                self.relic_ticks,
                self.fees,
                disc_after,
                self.schedule,
                self.homogeneous,
                self.retention,
                self.gold_step,
            )
        return self._post_40003_dp

    def _gold_cap(self, shops_left: int, refresh: int) -> int:
        key = (shops_left, refresh)
        cached = self._gold_cap_cache.get(key)
        if cached is not None:
            return cached
        idx = self._slot_idx(shops_left)
        shop_cap = self.schedule[idx][2]
        shelf_max = self._metas[idx].max_shelf_cost
        rem_refs = max(0, shop_cap - refresh)
        shop_need = (rem_refs + 1) * shelf_max + sum(self.fees[refresh: refresh + rem_refs])
        snaps = rem_refs
        if shops_left > 1:
            next_inflow = self.schedule[self._slot_idx(shops_left - 1)][1]
            later_need = self._gold_cap(shops_left - 1, 0)
            # Include one snap buffer for exiting into the next shop.
            shop_need += max(0, later_need - next_inflow + (self.gold_step - 1))
        safe = shop_need + snaps * (self.gold_step - 1)
        if self.gold_step > 1:
            safe = ((safe + self.gold_step - 1) // self.gold_step) * self.gold_step
        self._gold_cap_cache[key] = safe
        return safe

    def _is_fast_scalar(self, idx: int, remainder: int) -> bool:
        return (
            self.no_frac
            and remainder == 0
            and self.retention is None
            and not self._suffix_has_extra[idx]
            and not self._suffix_units[idx]
            and not self._suffix_relics[idx]
        )

    def _fast_future(self, q_gold: int, shops_left: int) -> tuple[float, float]:
        if shops_left == 0:
            return 0.0, 0.0
        cap = self._gold_cap(shops_left, 0)
        if q_gold > cap:
            q_gold = cap
        cache = self._fast_future_caches.get(shops_left)
        if cache is None:
            cache = {}
            self._fast_future_caches[shops_left] = cache
        hit = cache.get(q_gold)
        if hit is not None:
            return hit
        idx = self._slot_idx(shops_left)
        allow = self.schedule[idx][2] > 0
        res = self._eval_fast_model(q_gold, shops_left, 0, 0, allow)
        cache[q_gold] = res
        return res

    def _fast_refresh(self, q_gold: int, shops_left: int, refresh: int, canon_fixed: int) -> tuple[float, float]:
        cap = self._gold_cap(shops_left, refresh)
        if q_gold > cap:
            q_gold = cap
        rkey = (shops_left, refresh, canon_fixed)
        cache = self._fast_refresh_caches.get(rkey)
        if cache is None:
            cache = {}
            self._fast_refresh_caches[rkey] = cache
        hit = cache.get(q_gold)
        if hit is not None:
            return hit
        res = self._eval_fast_model(q_gold, shops_left, refresh, canon_fixed, True)
        cache[q_gold] = res
        return res

    def _eval_fast_model(
        self,
        q_gold: int,
        shops_left: int,
        refresh: int,
        canon_fixed: int,
        allow: bool,
    ) -> tuple[float, float]:
        idx = self._slot_idx(shops_left)
        shop_cap = self.schedule[idx][2]
        can_refresh = allow and refresh < shop_cap and self.fees[refresh] <= q_gold
        compiled = self._compiled_model_shelves(idx, canon_fixed, _EMPTY_SET, _EMPTY_SET, can_refresh, True)
        step = self.gold_step
        last_shop = shops_left == 1
        tol = _VALUE_TIE_TOL
        vals = []
        spends = []

        if last_shop and not can_refresh:
            for p, exit_opts, _ in compiled:
                best_val = -1.0
                best_spend = inf
                for cost, gain in exit_opts:
                    if cost > q_gold:
                        break
                    if gain > best_val:
                        best_val = gain
                        best_spend = cost
                    elif gain == best_val and cost < best_spend:
                        best_spend = cost
                vals.append(p * best_val)
                spends.append(p * best_spend)
            return fsum(vals), fsum(spends)

        next_shops = shops_left - 1
        if not last_shop:
            next_inflow = self.schedule[self._slot_idx(next_shops)][1]
            next_cap = self._gold_cap(next_shops, 0)
            next_cache = self._fast_future_caches.get(next_shops)
            if next_cache is None:
                next_cache = {}
                self._fast_future_caches[next_shops] = next_cache
            fast_future = self._fast_future
        else:
            next_inflow = 0
            next_cap = 0
            next_cache = None
            fast_future = None

        if can_refresh:
            fee = self.fees[refresh]
            budget = q_gold - fee
            next_ref = refresh + 1
            ref_cap = self._gold_cap(shops_left, next_ref)
            no_fixed = not self._metas[idx].relevant_fixed_mask
            if no_fixed:
                rkey0 = (shops_left, next_ref, 0)
                ref_cache0 = self._fast_refresh_caches.get(rkey0)
                if ref_cache0 is None:
                    ref_cache0 = {}
                    self._fast_refresh_caches[rkey0] = ref_cache0
            else:
                ref_cache0 = None
            fast_refresh = self._fast_refresh
            ref_caches = self._fast_refresh_caches
        else:
            fee = 0
            budget = 0
            next_ref = 0
            ref_cap = 0
            no_fixed = True
            ref_cache0 = None
            fast_refresh = None
            ref_caches = None

        for p, exit_opts, ref_opts in compiled:
            best_val = -1.0
            best_spend = inf
            if last_shop:
                for cost, gain in exit_opts:
                    if cost > q_gold:
                        break
                    if gain > best_val:
                        best_val = float(gain)
                        best_spend = float(cost)
                    elif gain == best_val and cost < best_spend:
                        best_spend = float(cost)
            else:
                for cost, gain in exit_opts:
                    if cost > q_gold:
                        break
                    qn = q_gold - cost + next_inflow
                    if step != 1:
                        qn -= qn % step
                    if qn > next_cap:
                        qn = next_cap
                    hit = next_cache.get(qn)
                    if hit is None:
                        hit = fast_future(qn, next_shops)
                    val = gain + hit[0]
                    tot_spend = cost + hit[1]
                    diff = val - best_val
                    if diff > tol:
                        best_val = val
                        best_spend = tot_spend
                    elif diff >= -tol and tot_spend < best_spend - tol:
                        if val > best_val:
                            best_val = val
                        best_spend = tot_spend
            if can_refresh:
                if no_fixed:
                    for cost, gain, _ in ref_opts:
                        if cost > budget:
                            break
                        qn = budget - cost
                        if step != 1:
                            qn -= qn % step
                        if qn > ref_cap:
                            qn = ref_cap
                        hit = ref_cache0.get(qn)
                        if hit is None:
                            hit = fast_refresh(qn, shops_left, next_ref, 0)
                        val = gain + hit[0]
                        tot_spend = cost + fee + hit[1]
                        diff = val - best_val
                        if diff > tol:
                            best_val = val
                            best_spend = tot_spend
                        elif diff >= -tol and tot_spend < best_spend - tol:
                            if val > best_val:
                                best_val = val
                            best_spend = tot_spend
                else:
                    for cost, gain, next_fixed in ref_opts:
                        if cost > budget:
                            break
                        qn = budget - cost
                        if step != 1:
                            qn -= qn % step
                        if qn > ref_cap:
                            qn = ref_cap
                        rcache = ref_caches.get((shops_left, next_ref, next_fixed))
                        hit = rcache.get(qn) if rcache is not None else None
                        if hit is None:
                            hit = fast_refresh(qn, shops_left, next_ref, next_fixed)
                        val = gain + hit[0]
                        tot_spend = cost + fee + hit[1]
                        diff = val - best_val
                        if diff > tol:
                            best_val = val
                            best_spend = tot_spend
                        elif diff >= -tol and tot_spend < best_spend - tol:
                            if val > best_val:
                                best_val = val
                            best_spend = tot_spend
            vals.append(p * best_val)
            spends.append(p * best_spend)
        return fsum(vals), fsum(spends)

    def _compiled_model_shelves(
        self,
        idx: int,
        canon_fixed: int,
        rel_u: frozenset[int],
        rel_r: frozenset[int],
        need_refresh: bool,
        fast_scalar: bool,
    ) -> tuple:
        key = (idx, canon_fixed, rel_u, rel_r, need_refresh, fast_scalar)
        cached = self._model_compiled_cache.get(key)
        if cached is not None:
            return cached
        model = self.schedule[idx][0]
        meta = self._metas[idx]
        canon = meta.canonicalize_fixed
        rows = []
        for p, shelf in model.shelves:
            exit_opts, ref_opts = self._compile_shelf(
                shelf, 0, canon_fixed, rel_u, rel_r, meta, need_refresh,
            )
            if fast_scalar:
                # Compact tuples for the zero-remainder, zero-extra, anonymous-ID hot loop:
                # exit: (cost, gain_zero); refresh: (cost, gain_zero, next_canon_fixed).
                f_exit = tuple((o[0], o[2]) for o in exit_opts)
                f_ref = tuple((o[0], o[2], canon(canon_fixed | o[8])) for o in ref_opts) if need_refresh else ()
                rows.append((p, f_exit, f_ref))
            else:
                rows.append((p, exit_opts, ref_opts))
        res = tuple(rows)
        self._model_compiled_cache[key] = res
        return res

    def _prune(self, opts: list[tuple], *, key_fn: Callable[[tuple], tuple]) -> tuple[tuple, ...]:
        buckets: dict[tuple, list[tuple]] = defaultdict(list)
        for opt in opts:
            buckets[key_fn(opt)].append(opt)
        kept: list[tuple] = []
        monotonic = self.retention is None
        for bucket in buckets.values():
            bucket.sort(key=lambda o: (o[0], -o[3], o[9]))
            if monotonic:
                best_extra = -inf
                for opt in bucket:
                    if opt[3] > best_extra:
                        kept.append(opt)
                        best_extra = opt[3]
            else:
                last_cost = -1
                for opt in bucket:
                    if opt[0] != last_cost:
                        kept.append(opt)
                        last_cost = opt[0]
        kept.sort(key=lambda o: (o[0], o[9]))
        return tuple(kept)

    def _compile_shelf(
        self,
        shelf: Shelf,
        bought_mask: int,
        fixed_mask: int,
        owned_units: frozenset[int],
        owned_relics: frozenset[int],
        meta: _ModelMeta,
        need_refresh: bool,
    ) -> tuple[tuple[tuple, ...], tuple[tuple, ...]]:
        # Restrict cache keys to only the fixed bits and owned IDs that actually appear on this shelf.
        shelf_fixed_bits = 0
        shelf_u: set[int] = set()
        shelf_r: set[int] = set()
        for i, it in enumerate(shelf):
            if bought_mask & (1 << i):
                continue
            if it.fixed_slot_id is not None:
                shelf_fixed_bits |= 1 << it.fixed_slot_id
            if it.collection_count > 0:
                if it.is_relic:
                    if it.relic_id is not None:
                        shelf_r.add(it.relic_id)
                elif it.unit_id is not None:
                    shelf_u.add(it.unit_id)
        rel_fixed = fixed_mask & shelf_fixed_bits
        rel_u = owned_units & shelf_u if shelf_u else _EMPTY_SET
        rel_r = owned_relics & shelf_r if shelf_r else _EMPTY_SET
        refresh_fixed_key = meta.canonicalize_fixed(fixed_mask) if need_refresh else 0
        cache_key = (shelf, bought_mask, rel_fixed, rel_u, rel_r, id(meta), need_refresh, refresh_fixed_key)
        cached = self._shelf_cache.get(cache_key)
        if cached is not None:
            return cached

        avail: list[int] = []
        fixed_counts: Counter[int] = Counter()
        for i, it in enumerate(shelf):
            if bought_mask & (1 << i):
                continue
            if it.fixed_slot_id is not None:
                if fixed_mask & (1 << it.fixed_slot_id):
                    continue
                fixed_counts[it.fixed_slot_id] += 1
            avail.append(i)

        if not avail:
            result = ((_EMPTY_OPT,), (_EMPTY_OPT,))
            self._shelf_cache[cache_key] = result
            return result

        discount = self.discount
        u_ticks = self.unit_ticks
        r_ticks = self.relic_ticks
        monotonic = self.retention is None

        # Partition available items into:
        # 1) plain non-fixed items (static effect, grouped by identical properties)
        # 2) plain unique-fixed items (static effect, grouped by properties + model symmetry group)
        # 3) interacting items (unowned named unit/relic IDs or duplicate fixed_slot_id on shelf)
        plain_groups: dict[tuple, list[int]] = defaultdict(list)
        fixed_groups: dict[tuple, list[int]] = defaultdict(list)
        interacting: list[int] = []

        for i in avail:
            it = shelf[i]
            fid = it.fixed_slot_id
            dup_fid = fid is not None and fixed_counts[fid] > 1
            has_unowned_named = (
                it.collection_count > 0
                and (
                    (it.is_relic and it.relic_id is not None and it.relic_id not in rel_r)
                    or (not it.is_relic and it.unit_id is not None and it.unit_id not in rel_u)
                )
            )
            if dup_fid or has_unowned_named:
                interacting.append(i)
                continue
            price = discount.price(it.base_price)
            eff = it.collection_count
            if eff > 0:
                if it.is_relic and it.relic_id is not None and it.relic_id in rel_r:
                    eff -= 1
                elif not it.is_relic and it.unit_id is not None and it.unit_id in rel_u:
                    eff -= 1
            if monotonic and eff == 0 and it.extra_battle_pts <= 0.0 and price >= 0:
                continue
            if fid is None:
                plain_groups[(price, it.is_relic, eff, it.extra_battle_pts)].append(i)
            else:
                sym_tag = meta.fid_to_group.get(fid, -1) if need_refresh else -1
                fixed_groups[(price, it.is_relic, eff, it.extra_battle_pts, sym_tag)].append(i)

        # Build choice lists for each independent group; process non-fixed groups first
        # so intermediate pruning keeps state counts tiny before multiplying by fixed groups.
        choice_groups: list[tuple[list[tuple], bool]] = []

        for (price, is_relic, eff, extra), idxs in plain_groups.items():
            choices = [_EMPTY_OPT]
            u_each, r_each = (0, eff) if is_relic else (eff, 0)
            ticks_each = u_each * u_ticks + r_each * r_ticks
            for k in range(1, len(idxs) + 1):
                bt = k * ticks_each
                choices.append((
                    k * price, bt, bt // 100, k * extra, k * u_each, k * r_each,
                    _EMPTY_SET, _EMPTY_SET, 0, tuple(idxs[:k]),
                ))
            choice_groups.append((choices, False))

        # Connected components among interacting items (shared unowned unit_id, relic_id, or fixed_slot_id).
        if interacting:
            n_int = len(interacting)
            adj: list[list[int]] = [[] for _ in range(n_int)]
            by_tag: dict[tuple[str, int], list[int]] = defaultdict(list)
            for pos, i in enumerate(interacting):
                it = shelf[i]
                if it.fixed_slot_id is not None:
                    by_tag[("f", it.fixed_slot_id)].append(pos)
                if it.collection_count > 0:
                    if it.is_relic and it.relic_id is not None and it.relic_id not in rel_r:
                        by_tag[("r", it.relic_id)].append(pos)
                    elif not it.is_relic and it.unit_id is not None and it.unit_id not in rel_u:
                        by_tag[("u", it.unit_id)].append(pos)
            for positions in by_tag.values():
                if len(positions) > 1:
                    first = positions[0]
                    for other in positions[1:]:
                        adj[first].append(other)
                        adj[other].append(first)
            seen = [False] * n_int
            for start in range(n_int):
                if seen[start]:
                    continue
                comp_pos = []
                stack = [start]
                seen[start] = True
                while stack:
                    cur = stack.pop()
                    comp_pos.append(cur)
                    for nxt in adj[cur]:
                        if not seen[nxt]:
                            seen[nxt] = True
                            stack.append(nxt)
                comp_idxs = sorted(interacting[p] for p in comp_pos)
                comp_choices: list[tuple] = []
                has_fixed = False
                for sub_mask in range(1 << len(comp_idxs)):
                    cost = 0
                    units = 0
                    relics = 0
                    extra_list: list[float] = []
                    add_u: set[int] = set()
                    add_r: set[int] = set()
                    f_add = 0
                    chosen: list[int] = []
                    valid = True
                    for bit, i in enumerate(comp_idxs):
                        if not (sub_mask & (1 << bit)):
                            continue
                        it = shelf[i]
                        if it.fixed_slot_id is not None:
                            f_bit = 1 << it.fixed_slot_id
                            if f_add & f_bit:
                                valid = False
                                break
                            f_add |= f_bit
                            has_fixed = True
                        cost += discount.price(it.base_price)
                        if it.extra_battle_pts:
                            extra_list.append(it.extra_battle_pts)
                        cnt = it.collection_count
                        if cnt > 0:
                            if it.is_relic:
                                if it.relic_id is not None:
                                    if it.relic_id in rel_r or it.relic_id in add_r:
                                        cnt -= 1
                                    else:
                                        add_r.add(it.relic_id)
                                relics += cnt
                            else:
                                if it.unit_id is not None:
                                    if it.unit_id in rel_u or it.unit_id in add_u:
                                        cnt -= 1
                                    else:
                                        add_u.add(it.unit_id)
                                units += cnt
                        chosen.append(i)
                    if not valid:
                        continue
                    bt = units * u_ticks + relics * r_ticks
                    comp_choices.append((
                        cost, bt, bt // 100, fsum(extra_list) if extra_list else 0.0,
                        units, relics,
                        frozenset(add_u) if add_u else _EMPTY_SET,
                        frozenset(add_r) if add_r else _EMPTY_SET,
                        f_add, tuple(chosen),
                    ))
                choice_groups.append((comp_choices, has_fixed))

        for (price, is_relic, eff, extra, _sym_tag), idxs in fixed_groups.items():
            choices = [_EMPTY_OPT]
            u_each, r_each = (0, eff) if is_relic else (eff, 0)
            ticks_each = u_each * u_ticks + r_each * r_ticks
            f_acc = 0
            for k in range(1, len(idxs) + 1):
                f_acc |= 1 << shelf[idxs[k - 1]].fixed_slot_id
                bt = k * ticks_each
                choices.append((
                    k * price, bt, bt // 100, k * extra, k * u_each, k * r_each,
                    _EMPTY_SET, _EMPTY_SET, f_acc, tuple(idxs[:k]),
                ))
            choice_groups.append((choices, True))

        # Process non-fixed groups first, then fixed groups.
        choice_groups.sort(key=lambda pair: pair[1])
        states: list[tuple] = [_EMPTY_OPT]
        for choices, _ in choice_groups:
            if len(choices) <= 1:
                continue
            expanded: list[tuple] = []
            for s in states:
                sc, sbt, _, sex, su, sr, sau, sar, sf, sidx = s
                for ch in choices:
                    if not ch[9]:
                        expanded.append(s)
                        continue
                    cc, cbt, _, cex, cu, cr, cau, car, cf, cidx = ch
                    if sf & cf:
                        continue
                    nbt = sbt + cbt
                    expanded.append((
                        sc + cc,
                        nbt,
                        nbt // 100,
                        sex + cex,
                        su + cu,
                        sr + cr,
                        (sau | cau) if (sau and cau) else (sau or cau),
                        (sar | car) if (sar and car) else (sar or car),
                        sf | cf,
                        tuple(sorted(sidx + cidx)) if sidx else cidx,
                    ))
            # Intermediate pruning preserves exact raw fixed_added so later disjoint groups never collide.
            states = list(self._prune(expanded, key_fn=lambda o: (o[1], o[6], o[7], o[8])))

        exit_opts = self._prune(states, key_fn=lambda o: (o[1], o[6], o[7]))
        if need_refresh:
            canon = meta.canonicalize_fixed
            refresh_opts = self._prune(
                states,
                key_fn=lambda o: (o[1], o[6], o[7], canon(fixed_mask | o[8])),
            )
        else:
            refresh_opts = ()
        result = (exit_opts, refresh_opts)
        self._shelf_cache[cache_key] = result
        return result

    def eval_shelf(
        self,
        shelf: Shelf,
        gold: int,
        shops_left: int,
        refresh: int,
        bought_mask: int,
        fixed_mask: int,
        allow: bool,
        owned_units: frozenset[int],
        owned_relics: frozenset[int],
        remainder: int,
        *,
        activate_40003: bool = False,
    ) -> tuple[float, float, float, tuple, bool]:
        """Choose optimal (subset_opt, should_refresh) on one visible/realized shelf.

        Returns (expected_value, expected_total_spend, expected_official_pts, opt, should_refresh).
        """
        idx = self._slot_idx(shops_left)
        meta = self._metas[idx]
        shop_cap = self.schedule[idx][2]
        can_refresh = allow and refresh < shop_cap and self.fees[refresh] <= gold
        exit_opts, refresh_opts = self._compile_shelf(
            shelf, bought_mask, fixed_mask, owned_units, owned_relics, meta, can_refresh,
        )
        no_frac_zero = self.no_frac and remainder == 0
        retention = self.retention
        step = self.gold_step
        last_shop = shops_left == 1
        next_inflow = 0 if last_shop else self.schedule[self._slot_idx(shops_left - 1)][1]
        can_activate_40003 = not self.discount.has_relic_40003

        # Candidate tuple: (val, tot_spend, imm_spend, is_ref, indices, pts, opt)
        cands: list[tuple[float, float, int, bool, tuple[int, ...], float, tuple]] = []
        future_state = self.future_state

        for opt in exit_opts:
            cost = opt[0]
            if cost > gold:
                break
            rem_gold = gold - cost
            if no_frac_zero:
                gain = opt[2]
                rem_after = 0
            else:
                gain, rem_after = divmod(remainder + opt[1], 100)
            if last_shop:
                c_val = retention(rem_gold) if retention is not None else 0.0
                c_spend = 0.0
                c_pts = 0.0
            else:
                next_gold = rem_gold + next_inflow
                q_next = next_gold if step == 1 else (next_gold // step) * step
                next_u = (owned_units | opt[6]) if opt[6] else owned_units
                next_r = (owned_relics | opt[7]) if opt[7] else owned_relics
                if can_activate_40003 and (activate_40003 or _DISCOUNT_RELIC_ID in opt[7]):
                    c_val, c_spend, c_pts = self._discounted_dp().future_state(
                        q_next, shops_left - 1, next_u, next_r, rem_after,
                    )
                else:
                    c_val, c_spend, c_pts = future_state(q_next, shops_left - 1, next_u, next_r, rem_after)
            cands.append((gain + opt[3] + c_val, cost + c_spend, cost, False, opt[9], gain + c_pts, opt))

        if can_refresh:
            fee = self.fees[refresh]
            budget = gold - fee
            canon = meta.canonicalize_fixed
            refresh_state = self.refresh_state
            for opt in refresh_opts:
                cost = opt[0]
                if cost > budget:
                    break
                rem_gold = budget - cost
                q_next = rem_gold if step == 1 else (rem_gold // step) * step
                if no_frac_zero:
                    gain = opt[2]
                    rem_after = 0
                else:
                    gain, rem_after = divmod(remainder + opt[1], 100)
                next_u = (owned_units | opt[6]) if opt[6] else owned_units
                next_r = (owned_relics | opt[7]) if opt[7] else owned_relics
                next_fixed = canon(fixed_mask | opt[8])
                if can_activate_40003 and (activate_40003 or _DISCOUNT_RELIC_ID in opt[7]):
                    c_val, c_spend, c_pts = self._discounted_dp().refresh_state(
                        q_next, shops_left, refresh + 1, next_fixed, next_u, next_r, rem_after,
                    )
                else:
                    c_val, c_spend, c_pts = refresh_state(
                        q_next, shops_left, refresh + 1, next_fixed, next_u, next_r, rem_after,
                    )
                imm = cost + fee
                cands.append((gain + opt[3] + c_val, imm + c_spend, imm, True, opt[9], gain + c_pts, opt))

        max_val = max(c[0] for c in cands)
        near = [c for c in cands if c[0] >= max_val - _VALUE_TIE_TOL]
        if len(near) == 1:
            winner = near[0]
        else:
            min_spend = min(c[1] for c in near)
            winner = min(
                (c for c in near if c[1] <= min_spend + _VALUE_TIE_TOL),
                key=lambda c: (c[2], c[3], c[4]),
            )
        return winner[0], winner[1], winner[5], winner[6], winner[3]

    def _eval_model_expected(
        self,
        q_gold: int,
        shops_left: int,
        refresh: int,
        canon_fixed: int,
        allow: bool,
        rel_u: frozenset[int],
        rel_r: frozenset[int],
        remainder: int,
    ) -> tuple[float, float, float]:
        idx = self._slot_idx(shops_left)
        if self._is_fast_scalar(idx, remainder):
            ev, sp = self._eval_fast_model(q_gold, shops_left, refresh, canon_fixed, allow)
            return ev, sp, ev
        shop_cap = self.schedule[idx][2]
        can_refresh = allow and refresh < shop_cap and self.fees[refresh] <= q_gold
        compiled = self._compiled_model_shelves(idx, canon_fixed, rel_u, rel_r, can_refresh, False)
        step = self.gold_step
        last_shop = shops_left == 1
        next_inflow = 0 if last_shop else self.schedule[self._slot_idx(shops_left - 1)][1]
        tol = _VALUE_TIE_TOL
        vals = []
        spends = []
        # General path (supports retention, extra_battle_pts, fractional ticks, named IDs, and 40003 discount).
        meta = self._metas[idx]
        canon = meta.canonicalize_fixed
        no_frac_zero = self.no_frac and remainder == 0
        retention = self.retention
        future_state = self.future_state
        refresh_state = self.refresh_state
        can_activate_40003 = not self.discount.has_relic_40003 and (_DISCOUNT_RELIC_ID in meta.relic_ids)
        fee = self.fees[refresh] if can_refresh else 0
        budget = q_gold - fee
        ptss = []
        for p, exit_opts, ref_opts in compiled:
            cands = []
            for opt in exit_opts:
                cost = opt[0]
                if cost > q_gold:
                    break
                rem_gold = q_gold - cost
                if no_frac_zero:
                    gain = opt[2]
                    rem_after = 0
                else:
                    gain, rem_after = divmod(remainder + opt[1], 100)
                if last_shop:
                    c_val = retention(rem_gold) if retention is not None else 0.0
                    c_spend = 0.0
                    c_pts = 0.0
                else:
                    ng = rem_gold + next_inflow
                    qn = ng if step == 1 else (ng // step) * step
                    next_u = (rel_u | opt[6]) if opt[6] else rel_u
                    next_r = (rel_r | opt[7]) if opt[7] else rel_r
                    if can_activate_40003 and _DISCOUNT_RELIC_ID in opt[7]:
                        c_val, c_spend, c_pts = self._discounted_dp().future_state(
                            qn, shops_left - 1, next_u, next_r, rem_after,
                        )
                    else:
                        c_val, c_spend, c_pts = future_state(qn, shops_left - 1, next_u, next_r, rem_after)
                cands.append((gain + opt[3] + c_val, cost + c_spend, cost, False, opt[9], gain + c_pts))
            if can_refresh:
                for opt in ref_opts:
                    cost = opt[0]
                    if cost > budget:
                        break
                    rem_gold = budget - cost
                    qn = rem_gold if step == 1 else (rem_gold // step) * step
                    if no_frac_zero:
                        gain = opt[2]
                        rem_after = 0
                    else:
                        gain, rem_after = divmod(remainder + opt[1], 100)
                    next_u = (rel_u | opt[6]) if opt[6] else rel_u
                    next_r = (rel_r | opt[7]) if opt[7] else rel_r
                    next_fixed = canon(canon_fixed | opt[8])
                    if can_activate_40003 and _DISCOUNT_RELIC_ID in opt[7]:
                        c_val, c_spend, c_pts = self._discounted_dp().refresh_state(
                            qn, shops_left, refresh + 1, next_fixed, next_u, next_r, rem_after,
                        )
                    else:
                        c_val, c_spend, c_pts = refresh_state(
                            qn, shops_left, refresh + 1, next_fixed, next_u, next_r, rem_after,
                        )
                    imm = cost + fee
                    cands.append((gain + opt[3] + c_val, imm + c_spend, imm, True, opt[9], gain + c_pts))
            max_val = max(c[0] for c in cands)
            near = [c for c in cands if c[0] >= max_val - tol]
            if len(near) == 1:
                winner = near[0]
            else:
                min_spend = min(c[1] for c in near)
                winner = min(
                    (c for c in near if c[1] <= min_spend + tol),
                    key=lambda c: (c[2], c[3], c[4]),
                )
            vals.append(p * winner[0])
            spends.append(p * winner[1])
            ptss.append(p * winner[5])
        return fsum(vals), fsum(spends), fsum(ptss)

    def future_state(
        self,
        q_gold: int,
        shops_left: int,
        owned_units: frozenset[int],
        owned_relics: frozenset[int],
        remainder: int,
    ) -> tuple[float, float, float]:
        if shops_left == 0:
            return (self.retention(q_gold) if self.retention is not None else 0.0, 0.0, 0.0)
        idx = self._slot_idx(shops_left)
        if self._is_fast_scalar(idx, remainder):
            ev, sp = self._fast_future(q_gold, shops_left)
            return ev, sp, ev
        if self.retention is None:
            cap = self._gold_cap(shops_left, 0)
            if q_gold > cap:
                q_gold = cap
        rel_u = owned_units & self._suffix_units[idx] if owned_units else _EMPTY_SET
        rel_r = owned_relics & self._suffix_relics[idx] if owned_relics else _EMPTY_SET
        key = (q_gold, shops_left, rel_u, rel_r, remainder)
        cached = self._future_cache.get(key)
        if cached is not None:
            return cached
        allow = self.schedule[idx][2] > 0
        res = self._eval_model_expected(q_gold, shops_left, 0, 0, allow, rel_u, rel_r, remainder)
        self._future_cache[key] = res
        return res

    def refresh_state(
        self,
        q_gold: int,
        shops_left: int,
        refresh: int,
        canon_fixed: int,
        owned_units: frozenset[int],
        owned_relics: frozenset[int],
        remainder: int,
    ) -> tuple[float, float, float]:
        idx = self._slot_idx(shops_left)
        if self._is_fast_scalar(idx, remainder):
            ev, sp = self._fast_refresh(q_gold, shops_left, refresh, canon_fixed)
            return ev, sp, ev
        if self.retention is None:
            cap = self._gold_cap(shops_left, refresh)
            if q_gold > cap:
                q_gold = cap
        rel_u = owned_units & self._suffix_units[idx] if owned_units else _EMPTY_SET
        rel_r = owned_relics & self._suffix_relics[idx] if owned_relics else _EMPTY_SET
        key = (q_gold, shops_left, refresh, canon_fixed, rel_u, rel_r, remainder)
        cached = self._refresh_cache.get(key)
        if cached is not None:
            return cached
        res = self._eval_model_expected(q_gold, shops_left, refresh, canon_fixed, True, rel_u, rel_r, remainder)
        self._refresh_cache[key] = res
        return res

    def enter_shop_state(
        self,
        gold: int,
        shops_left: int,
        fixed_mask: int,
        owned_units: frozenset[int],
        owned_relics: frozenset[int],
        remainder: int,
    ) -> tuple[float, float, float]:
        if shops_left == 0:
            return (self.retention(gold) if self.retention is not None else 0.0, 0.0, 0.0)
        idx = self._slot_idx(shops_left)
        _, inflow, shop_cap = self.schedule[idx]
        allow = shop_cap > 0
        q_gold = self._snap(gold + inflow)
        canon_fixed = self._metas[idx].canonicalize_fixed(fixed_mask)
        if canon_fixed == 0:
            return self.future_state(q_gold, shops_left, owned_units, owned_relics, remainder)
        if self.retention is None:
            cap = self._gold_cap(shops_left, 0)
            if q_gold > cap:
                q_gold = cap
        if self._is_fast_scalar(idx, remainder):
            ev, sp = self._eval_fast_model(q_gold, shops_left, 0, canon_fixed, allow)
            return ev, sp, ev
        rel_u = owned_units & self._suffix_units[idx] if owned_units else _EMPTY_SET
        rel_r = owned_relics & self._suffix_relics[idx] if owned_relics else _EMPTY_SET
        return self._eval_model_expected(q_gold, shops_left, 0, canon_fixed, allow, rel_u, rel_r, remainder)

    def checkout(
        self,
        shelf: Shelf,
        gold: int,
        shops_left: int,
        refresh: int,
        bought_mask: int,
        fixed_mask: int,
        allow: bool,
        owned_units: frozenset[int],
        owned_relics: frozenset[int],
        remainder: int,
        *,
        quantize_refresh: bool = False,
    ) -> tuple[tuple[tuple[int, int, int, frozenset[int], frozenset[int], frozenset[int], frozenset[int], int], float], ...]:
        """Joint (units, relics, wallet_on_exit, owned_u, owned_r, acq_u, acq_r, rem) for this visit."""
        idx = self._slot_idx(shops_left)
        meta = self._metas[idx]
        canon_fixed = meta.canonicalize_fixed(fixed_mask) if bought_mask == 0 else fixed_mask
        use_cache = bought_mask == 0
        if use_cache:
            rel_u = owned_units & self._suffix_units[idx] if owned_units else _EMPTY_SET
            rel_r = owned_relics & self._suffix_relics[idx] if owned_relics else _EMPTY_SET
            ckey = (shelf, gold, shops_left, refresh, canon_fixed, allow, rel_u, rel_r, remainder, quantize_refresh)
            cached = self._checkout_cache.get(ckey)
            if cached is not None:
                return cached
        else:
            rel_u = owned_units
            rel_r = owned_relics

        _, _, _, opt, should_refresh = self.eval_shelf(
            shelf, gold, shops_left, refresh, bought_mask, canon_fixed, allow, rel_u, rel_r, remainder,
        )
        cost, base_ticks, _, _, units, relics, add_u, add_r, f_add, _ = opt
        wallet_after_buy = gold - cost
        _, rem_after = divmod(remainder + base_ticks, 100)
        next_u = (rel_u | add_u) if add_u else rel_u
        next_r = (rel_r | add_r) if add_r else rel_r

        if not should_refresh:
            res = (((units, relics, wallet_after_buy, next_u, next_r, add_u, add_r, rem_after), 1.0),)
        else:
            next_wallet = wallet_after_buy - self.fees[refresh]
            if quantize_refresh:
                next_wallet = self._snap(next_wallet)
            next_fixed = meta.canonicalize_fixed(canon_fixed | f_add)
            model = self.schedule[idx][0]
            cont_dp = (
                self._discounted_dp()
                if (not self.discount.has_relic_40003 and _DISCOUNT_RELIC_ID in add_r)
                else self
            )
            sub = _mix_pmfs(
                (p, cont_dp.checkout(
                    s, next_wallet, shops_left, refresh + 1, 0, next_fixed, True,
                    next_u, next_r, rem_after, quantize_refresh=quantize_refresh,
                ))
                for p, s in model.shelves
            )
            res = tuple(
                (
                    (
                        u + units,
                        r + relics,
                        coins,
                        u_ids,
                        r_ids,
                        (add_u | sub_au) if (add_u and sub_au) else (add_u or sub_au),
                        (add_r | sub_ar) if (add_r and sub_ar) else (add_r or sub_ar),
                        frac,
                    ),
                    prob,
                )
                for (u, r, coins, u_ids, r_ids, sub_au, sub_ar, frac), prob in sub
            )
        if use_cache:
            self._checkout_cache[ckey] = res
        return res

    def future_pmf(
        self,
        q_gold: int,
        shops_left: int,
        fixed_mask: int,
        owned_units: frozenset[int],
        owned_relics: frozenset[int],
        remainder: int,
    ) -> tuple[tuple[int, float], ...]:
        if shops_left == 0:
            return ((0, 1.0),)
        if self.retention is None:
            cap = self._gold_cap(shops_left, 0)
            if q_gold > cap:
                q_gold = cap
        idx = self._slot_idx(shops_left)
        rel_u = owned_units & self._suffix_units[idx] if owned_units else _EMPTY_SET
        rel_r = owned_relics & self._suffix_relics[idx] if owned_relics else _EMPTY_SET
        canon_fixed = self._metas[idx].canonicalize_fixed(fixed_mask)
        key = (q_gold, shops_left, canon_fixed, rel_u, rel_r, remainder)
        cached = self._future_pmf_cache.get(key)
        if cached is not None:
            return cached
        model, _, shop_cap = self.schedule[idx]
        allow = shop_cap > 0
        mass: dict[int, float] = defaultdict(float)
        u_ticks = self.unit_ticks
        r_ticks = self.relic_ticks
        last_shop = shops_left == 1
        next_inflow = 0 if last_shop else self.schedule[self._slot_idx(shops_left - 1)][1]
        can_activate_40003 = not self.discount.has_relic_40003
        for p, shelf in model.shelves:
            pmf = self.checkout(
                shelf, q_gold, shops_left, 0, 0, canon_fixed, allow, rel_u, rel_r, remainder,
                quantize_refresh=True,
            )
            for (u, r, wallet, u_ids, r_ids, _, acq_r, rem_after), prob in pmf:
                gained = (remainder + u * u_ticks + r * r_ticks) // 100
                weight = p * prob
                if last_shop:
                    mass[gained] += weight
                else:
                    q_next = self._snap(wallet + next_inflow)
                    cont_dp = (
                        self._discounted_dp()
                        if (can_activate_40003 and _DISCOUNT_RELIC_ID in acq_r)
                        else self
                    )
                    for later, q in cont_dp.future_pmf(q_next, shops_left - 1, 0, u_ids, r_ids, rem_after):
                        mass[gained + later] += weight * q
        res = tuple(mass.items())
        self._future_pmf_cache[key] = res
        return res


_cached_solver = lru_cache(maxsize=32)(_ShopDP)


def _normalize_future_inputs(
    future_shelf_models: Iterable[ShopShelfModel],
    future_gold_inflows: Iterable[int],
    future_refresh_available: Iterable[bool],
    future_max_refreshes: Iterable[int] = (),
) -> tuple[tuple[ShopShelfModel, ...], tuple[int, ...], tuple[bool, ...], tuple[int, ...]]:
    models = tuple(future_shelf_models)
    for m in models:
        if not isinstance(m, ShopShelfModel):
            raise TypeError("future_shelf_models entries must be ShopShelfModel instances")
    inflows = tuple(_validate_nonneg_int(x, "future_gold_inflows entry") for x in future_gold_inflows)
    flags = tuple(bool(f) for f in future_refresh_available)
    caps = tuple(_validate_nonneg_int(c, "future_max_refreshes entry") for c in future_max_refreshes)
    return models, inflows, flags, caps


def _build_schedule(
    remaining_shops: int,
    shelf_model: ShopShelfModel,
    future_shelf_models: tuple[ShopShelfModel, ...],
    future_gold_inflows: tuple[int, ...],
    future_refresh_available: tuple[bool, ...],
    future_max_refreshes: tuple[int, ...],
    limit: int,
    max_fees: int,
    *,
    includes_current: bool,
) -> tuple[tuple[tuple[ShopShelfModel, int, int], ...], bool]:
    if limit < 0:
        raise ValueError("negative refresh limit or cost")
    default_cap = min(limit, max_fees)
    if remaining_shops == 0:
        return ((shelf_model, 0, default_cap),), True
    entries: list[tuple[ShopShelfModel, int, int]] = []
    if includes_current:
        # Index 0 is the current shop (inflow 0, allow passed explicitly to eval_shelf).
        entries.append((shelf_model, 0, default_cap))
        for k in range(remaining_shops - 1):
            shops_left = remaining_shops - 1 - k
            model = future_shelf_models[k] if k < len(future_shelf_models) else shelf_model
            inflow = future_gold_inflows[k] if k < len(future_gold_inflows) else 0
            # Suffix-aligned for backward compatibility when len(flags) < remaining_shops - 1;
            # identical to chronological flags[k] whenever len(flags) == remaining_shops - 1.
            allow = future_refresh_available[-shops_left] if shops_left <= len(future_refresh_available) else True
            raw_cap = future_max_refreshes[k] if k < len(future_max_refreshes) else limit
            cap = 0 if not allow else min(raw_cap, max_fees)
            entries.append((model, inflow, cap))
    else:
        for k in range(remaining_shops):
            model = future_shelf_models[k] if k < len(future_shelf_models) else shelf_model
            inflow = future_gold_inflows[k] if k < len(future_gold_inflows) else 0
            allow = future_refresh_available[k] if k < len(future_refresh_available) else True
            raw_cap = future_max_refreshes[k] if k < len(future_max_refreshes) else limit
            cap = 0 if not allow else min(raw_cap, max_fees)
            entries.append((model, inflow, cap))
    if all(m == shelf_model and inc == 0 and cap == default_cap for m, inc, cap in entries):
        return ((shelf_model, 0, default_cap),), True
    return tuple(entries), False


def _solver(
    settings: ScoreSettings,
    difficulty: int,
    discount: ShopDiscountModel,
    schedule: tuple[tuple[ShopShelfModel, int, int], ...],
    homogeneous: bool,
    retention: RetentionValue | None = None,
    gold_step: int = 1,
) -> _ShopDP:
    # Snapshot the mutable ScoreSettings by value so configuration edits invalidate the cache.
    fees = tuple(settings.shop_refresh_costs)
    if any(f < 0 for f in fees):
        raise ValueError("negative refresh limit or cost")
    _validate_pos_int(gold_step, "gold_step")
    factory = _cached_solver if retention is None else _ShopDP
    rate = settings.score_rates[difficulty]
    return factory(
        settings.unit_pts * rate,
        settings.relic_pts * rate,
        fees,
        discount,
        schedule,
        homogeneous,
        retention,
        gold_step,
    )


def plan_shop_visit(
    items: Iterable[ShopItem],
    gold: int,
    settings: ScoreSettings = DEFAULT_SETTINGS,
    difficulty: int = 5,
    *,
    discount_model: ShopDiscountModel = DEFAULT_DISCOUNT,
    shelf_model: ShopShelfModel = DEFAULT_SHELVES,
    refresh_count: int = 0,
    max_refreshes: int | None = None,
    refresh_available: bool = True,
    is_final_area: bool = False,
    remaining_shops: int = 1,
    bought_mask: int = 0,
    coin_retention_value_fn: RetentionValue | None = None,
    owned_unit_ids: Iterable[int] = (),
    owned_relic_ids: Iterable[int] = (),
    score_remainder: int = 0,
    future_refresh_available: tuple[bool, ...] = (),
    future_max_refreshes: tuple[int, ...] = (),
    future_shelf_models: tuple[ShopShelfModel, ...] = (),
    future_gold_inflows: tuple[int, ...] = (),
    fixed_bought_mask: int = 0,
    gold_step: int = 1,
) -> ShopPlanResult:
    """Plan this visit and any later shops. Accept is_final_area for caller compatibility."""
    shelf = tuple(items)
    _validate_nonneg_int(fixed_bought_mask, "fixed_bought_mask")
    _validate_pos_int(gold_step, "gold_step")
    if min(gold, refresh_count, bought_mask) < 0 or remaining_shops < 1 or bought_mask >= 1 << len(shelf):
        raise ValueError("invalid visible shop state")
    f_models, f_inflows, f_flags, f_caps = _normalize_future_inputs(
        future_shelf_models, future_gold_inflows, future_refresh_available, future_max_refreshes,
    )
    fees_len = len(settings.shop_refresh_costs)
    limit = fees_len if max_refreshes is None else max_refreshes
    schedule, homogeneous = _build_schedule(
        remaining_shops, shelf_model, f_models, f_inflows, f_flags, f_caps, limit, fees_len,
        includes_current=True,
    )
    dp = _solver(
        settings, difficulty, discount_model, schedule, homogeneous,
        coin_retention_value_fn, gold_step,
    )
    owned_u = frozenset(owned_unit_ids) | {
        it.unit_id for i, it in enumerate(shelf)
        if (bought_mask & (1 << i)) and it.unit_id is not None and not it.is_relic
    }
    bought_r = {
        it.relic_id for i, it in enumerate(shelf)
        if (bought_mask & (1 << i)) and it.relic_id is not None and it.is_relic
    }
    prior_owned_r = frozenset(owned_relic_ids)
    owned_r = prior_owned_r | bought_r
    bought_40003 = (
        not discount_model.has_relic_40003
        and _DISCOUNT_RELIC_ID not in prior_owned_r
        and any(
            (bought_mask & (1 << i))
            and it.is_relic
            and it.relic_id == _DISCOUNT_RELIC_ID
            and it.collection_count > 0
            for i, it in enumerate(shelf)
        )
    )
    eff_fixed = fixed_bought_mask
    for i, it in enumerate(shelf):
        if (bought_mask & (1 << i)) and it.fixed_slot_id is not None:
            eff_fixed |= 1 << it.fixed_slot_id

    value, _, expected, opt, should_refresh = dp.eval_shelf(
        shelf, gold, remaining_shops, refresh_count, bought_mask, eff_fixed,
        refresh_available, owned_u, owned_r, score_remainder,
        activate_40003=bought_40003,
    )
    indices = sorted(opt[9], key=lambda i: _efficiency(shelf[i], dp.unit_pts, dp.relic_pts, discount_model))
    gold_remaining = gold - opt[0]
    return ShopPlanResult(
        tuple(shelf[i] for i in indices),
        tuple(indices),
        gold_remaining,
        should_refresh,
        dp.fees[refresh_count] if should_refresh else 0,
        expected,
        value,
    )


def gold_to_pts_curve(
    gold: int,
    remaining_shops: int,
    settings: ScoreSettings = DEFAULT_SETTINGS,
    difficulty: int = 5,
    *,
    discount_model: ShopDiscountModel = DEFAULT_DISCOUNT,
    shelf_model: ShopShelfModel = DEFAULT_SHELVES,
    max_refreshes: int = 0,
    owned_unit_ids: Iterable[int] = (),
    owned_relic_ids: Iterable[int] = (),
    score_remainder: int = 0,
    future_refresh_available: tuple[bool, ...] = (),
    future_max_refreshes: tuple[int, ...] = (),
    future_shelf_models: tuple[ShopShelfModel, ...] = (),
    future_gold_inflows: tuple[int, ...] = (),
    fixed_bought_mask: int = 0,
    gold_step: int = 1,
) -> float:
    _validate_nonneg_int(fixed_bought_mask, "fixed_bought_mask")
    _validate_pos_int(gold_step, "gold_step")
    if min(gold, remaining_shops) < 0:
        raise ValueError("negative gold or remaining shop count")
    f_models, f_inflows, f_flags, f_caps = _normalize_future_inputs(
        future_shelf_models, future_gold_inflows, future_refresh_available, future_max_refreshes,
    )
    if not remaining_shops:
        return 0.0
    schedule, homogeneous = _build_schedule(
        remaining_shops, shelf_model, f_models, f_inflows, f_flags, f_caps,
        max_refreshes, len(settings.shop_refresh_costs), includes_current=False,
    )
    dp = _solver(settings, difficulty, discount_model, schedule, homogeneous, None, gold_step)
    _, _, pts = dp.enter_shop_state(
        gold, remaining_shops, fixed_bought_mask,
        frozenset(owned_unit_ids), frozenset(owned_relic_ids), score_remainder,
    )
    return pts


def shop_score_distribution(
    gold: int,
    remaining_shops: int,
    settings: ScoreSettings = DEFAULT_SETTINGS,
    difficulty: int = 5,
    *,
    discount_model: ShopDiscountModel = DEFAULT_DISCOUNT,
    shelf_model: ShopShelfModel = DEFAULT_SHELVES,
    max_refreshes: int = 0,
    owned_unit_ids: Iterable[int] = (),
    owned_relic_ids: Iterable[int] = (),
    score_remainder: int = 0,
    future_refresh_available: tuple[bool, ...] = (),
    future_max_refreshes: tuple[int, ...] = (),
    future_shelf_models: tuple[ShopShelfModel, ...] = (),
    future_gold_inflows: tuple[int, ...] = (),
    fixed_bought_mask: int = 0,
    gold_step: int = 1,
) -> dict[int, float]:
    """Settlement PMF under the same purchase policy used by f_shop, for threshold decisions."""
    _validate_nonneg_int(fixed_bought_mask, "fixed_bought_mask")
    _validate_pos_int(gold_step, "gold_step")
    if min(gold, remaining_shops) < 0:
        raise ValueError("negative gold or remaining shop count")
    f_models, f_inflows, f_flags, f_caps = _normalize_future_inputs(
        future_shelf_models, future_gold_inflows, future_refresh_available, future_max_refreshes,
    )
    if not remaining_shops:
        return {0: 1.0}
    schedule, homogeneous = _build_schedule(
        remaining_shops, shelf_model, f_models, f_inflows, f_flags, f_caps,
        max_refreshes, len(settings.shop_refresh_costs), includes_current=False,
    )
    dp = _solver(settings, difficulty, discount_model, schedule, homogeneous, None, gold_step)
    inflow_0 = schedule[0][1]
    q_gold = dp._snap(gold + inflow_0)
    return dict(dp.future_pmf(
        q_gold, remaining_shops, fixed_bought_mask,
        frozenset(owned_unit_ids), frozenset(owned_relic_ids), score_remainder,
    ))


def shop_visit_distribution(
    gold: int,
    remaining_shops: int,
    settings: ScoreSettings = DEFAULT_SETTINGS,
    difficulty: int = 5,
    *,
    discount_model: ShopDiscountModel = DEFAULT_DISCOUNT,
    shelf_model: ShopShelfModel = DEFAULT_SHELVES,
    refresh_available: bool = True,
    max_refreshes: int | None = None,
    owned_unit_ids: Iterable[int] = (),
    owned_relic_ids: Iterable[int] = (),
    score_remainder: int = 0,
    coin_retention_value_fn: RetentionValue | None = None,
    future_refresh_available: tuple[bool, ...] = (),
    future_max_refreshes: tuple[int, ...] = (),
    future_shelf_models: tuple[ShopShelfModel, ...] = (),
    future_gold_inflows: tuple[int, ...] = (),
    fixed_bought_mask: int = 0,
    gold_step: int = 1,
    include_acquired_ids: bool = False,
) -> dict[tuple[int, int, int], float] | dict[tuple[int, int, int, frozenset[int], frozenset[int]], float]:
    """Joint (new units, acquired relics, wallet on exit) for exactly the current unknown shelf.

    When `include_acquired_ids=True`, returns 5-tuple keys
    `(new_units, acquired_relics, wallet_on_exit, acquired_unit_ids, acquired_relic_ids)`
    where `acquired_*_ids` are frozensets of named IDs newly acquired during this shop visit.
    `future_gold_inflows` influences only internal continuation valuation for later shops
    and is NEVER added to the returned current-visit exit wallet.
    """
    _validate_nonneg_int(fixed_bought_mask, "fixed_bought_mask")
    _validate_pos_int(gold_step, "gold_step")
    if gold < 0 or remaining_shops < 1:
        raise ValueError("invalid shop visit state")
    f_models, f_inflows, f_flags, f_caps = _normalize_future_inputs(
        future_shelf_models, future_gold_inflows, future_refresh_available, future_max_refreshes,
    )
    fees_len = len(settings.shop_refresh_costs)
    limit = fees_len if max_refreshes is None else max_refreshes
    schedule, homogeneous = _build_schedule(
        remaining_shops, shelf_model, f_models, f_inflows, f_flags, f_caps, limit, fees_len,
        includes_current=True,
    )
    dp = _solver(
        settings, difficulty, discount_model, schedule, homogeneous,
        coin_retention_value_fn, gold_step,
    )
    owned_u = frozenset(owned_unit_ids)
    owned_r = frozenset(owned_relic_ids)
    if include_acquired_ids:
        result_ids: dict[tuple[int, int, int, frozenset[int], frozenset[int]], float] = defaultdict(float)
        for prob, shelf in shelf_model.shelves:
            pmf = dp.checkout(
                shelf, gold, remaining_shops, 0, 0, fixed_bought_mask, refresh_available,
                owned_u, owned_r, score_remainder, quantize_refresh=False,
            )
            for (units, relics, wallet, _, _, acq_u, acq_r, _), chance in pmf:
                result_ids[units, relics, wallet, acq_u, acq_r] += prob * chance
        return dict(result_ids)
    result: dict[tuple[int, int, int], float] = defaultdict(float)
    for prob, shelf in shelf_model.shelves:
        pmf = dp.checkout(
            shelf, gold, remaining_shops, 0, 0, fixed_bought_mask, refresh_available,
            owned_u, owned_r, score_remainder, quantize_refresh=False,
        )
        for (units, relics, wallet, _, _, _, _, _), chance in pmf:
            result[units, relics, wallet] += prob * chance
    return dict(result)


def shop_visit_distribution_with_ids(
    gold: int,
    remaining_shops: int,
    settings: ScoreSettings = DEFAULT_SETTINGS,
    difficulty: int = 5,
    *,
    discount_model: ShopDiscountModel = DEFAULT_DISCOUNT,
    shelf_model: ShopShelfModel = DEFAULT_SHELVES,
    refresh_available: bool = True,
    max_refreshes: int | None = None,
    owned_unit_ids: Iterable[int] = (),
    owned_relic_ids: Iterable[int] = (),
    score_remainder: int = 0,
    coin_retention_value_fn: RetentionValue | None = None,
    future_refresh_available: tuple[bool, ...] = (),
    future_max_refreshes: tuple[int, ...] = (),
    future_shelf_models: tuple[ShopShelfModel, ...] = (),
    future_gold_inflows: tuple[int, ...] = (),
    fixed_bought_mask: int = 0,
    gold_step: int = 1,
) -> dict[tuple[int, int, int, frozenset[int], frozenset[int]], float]:
    """Typed helper for `shop_visit_distribution(..., include_acquired_ids=True)`."""
    return shop_visit_distribution(  # type: ignore[return-value]
        gold,
        remaining_shops,
        settings,
        difficulty,
        discount_model=discount_model,
        shelf_model=shelf_model,
        refresh_available=refresh_available,
        max_refreshes=max_refreshes,
        owned_unit_ids=owned_unit_ids,
        owned_relic_ids=owned_relic_ids,
        score_remainder=score_remainder,
        coin_retention_value_fn=coin_retention_value_fn,
        future_refresh_available=future_refresh_available,
        future_max_refreshes=future_max_refreshes,
        future_shelf_models=future_shelf_models,
        future_gold_inflows=future_gold_inflows,
        fixed_bought_mask=fixed_bought_mask,
        gold_step=gold_step,
        include_acquired_ids=True,
    )


def marginal_gold_pts(
    gold_before: int,
    delta_gold: int,
    remaining_shops: int,
    settings: ScoreSettings = DEFAULT_SETTINGS,
    difficulty: int = 5,
    *,
    future_max_refreshes: tuple[int, ...] = (),
    future_shelf_models: tuple[ShopShelfModel, ...] = (),
    future_gold_inflows: tuple[int, ...] = (),
    fixed_bought_mask: int = 0,
    gold_step: int = 1,
    **kwargs,
) -> float:
    return (
        gold_to_pts_curve(
            gold_before + delta_gold,
            remaining_shops,
            settings,
            difficulty,
            future_max_refreshes=future_max_refreshes,
            future_shelf_models=future_shelf_models,
            future_gold_inflows=future_gold_inflows,
            fixed_bought_mask=fixed_bought_mask,
            gold_step=gold_step,
            **kwargs,
        )
        - gold_to_pts_curve(
            gold_before,
            remaining_shops,
            settings,
            difficulty,
            future_max_refreshes=future_max_refreshes,
            future_shelf_models=future_shelf_models,
            future_gold_inflows=future_gold_inflows,
            fixed_bought_mask=fixed_bought_mask,
            gold_step=gold_step,
            **kwargs,
        )
    )


def precompute_shop_curve_table(
    max_gold: int,
    remaining_shops: int,
    settings: ScoreSettings = DEFAULT_SETTINGS,
    difficulty: int = 5,
    *,
    gold_step: int = 50,
    discount_model: ShopDiscountModel = DEFAULT_DISCOUNT,
    shelf_model: ShopShelfModel = DEFAULT_SHELVES,
    max_refreshes: int = 0,
    owned_unit_ids: Iterable[int] = (),
    owned_relic_ids: Iterable[int] = (),
    score_remainder: int = 0,
    future_refresh_available: tuple[bool, ...] = (),
    future_max_refreshes: tuple[int, ...] = (),
    future_shelf_models: tuple[ShopShelfModel, ...] = (),
    future_gold_inflows: tuple[int, ...] = (),
    fixed_bought_mask: int = 0,
) -> ShopCurveTable:
    """Precompute a fast O(1) lookup table for `gold_to_pts_curve` up to `max_gold`."""
    _validate_nonneg_int(max_gold, "max_gold")
    _validate_nonneg_int(remaining_shops, "remaining_shops")
    _validate_nonneg_int(fixed_bought_mask, "fixed_bought_mask")
    _validate_pos_int(gold_step, "gold_step")
    f_models, f_inflows, f_flags, f_caps = _normalize_future_inputs(
        future_shelf_models, future_gold_inflows, future_refresh_available, future_max_refreshes,
    )
    if remaining_shops == 0:
        return ShopCurveTable(max_gold, gold_step, 0, (0.0,) * (max_gold // gold_step + 1))
    schedule, homogeneous = _build_schedule(
        remaining_shops, shelf_model, f_models, f_inflows, f_flags, f_caps,
        max_refreshes, len(settings.shop_refresh_costs), includes_current=False,
    )
    dp = _solver(settings, difficulty, discount_model, schedule, homogeneous, None, gold_step)
    owned_u = frozenset(owned_unit_ids)
    owned_r = frozenset(owned_relic_ids)
    values = tuple(
        dp.enter_shop_state(g, remaining_shops, fixed_bought_mask, owned_u, owned_r, score_remainder)[2]
        for g in range(0, max_gold + 1, gold_step)
    )
    return ShopCurveTable(max_gold, gold_step, remaining_shops, values)
