"""Unit tests for multi-region shop DP, fixed-relic bitmask, tie-breaking, and performance."""
from __future__ import annotations

import math
import time
import unittest
from collections import defaultdict
from dataclasses import replace
from math import comb, fsum

from labyrinth_nn.planning.economy import (
    DEFAULT_MACRO_ECONOMY,
    SAREN_GUILD,
    MacroEconomyProfile,
    regional_shelf_models_for_areas,
)
from labyrinth_nn.planning.scoring import DEFAULT_SETTINGS as SS
from labyrinth_nn.planning.shop_dp import (
    ShopCurveTable,
    ShopDiscountModel,
    ShopItem,
    ShopShelfModel,
    gold_to_pts_curve,
    marginal_gold_pts,
    plan_shop_visit,
    precompute_shop_curve_table,
    shop_score_distribution,
    shop_visit_distribution,
    shop_visit_distribution_with_ids,
)


def _build_multinomial_shelf(
    relic_slots: int,
    probs: tuple[float, float, float],
    rand_imprints: int,
    choice_imprints: int,
    fixed_4star: int = 0,
) -> ShopShelfModel:
    p1, p2, p3 = probs
    shelves = []
    for n1 in range(relic_slots + 1):
        for n2 in range(relic_slots - n1 + 1):
            n3 = relic_slots - n1 - n2
            p = comb(relic_slots, n1) * comb(relic_slots - n1, n2) * (p1 ** n1) * (p2 ** n2) * (p3 ** n3)
            if p <= 0:
                continue
            items = (
                (ShopItem("RELIC_1STAR"),) * n1
                + (ShopItem("RELIC_2STAR"),) * n2
                + (ShopItem("RELIC_3STAR"),) * n3
                + (ShopItem("RANDOM_IMPRINT"),) * rand_imprints
                + (ShopItem("CHOICE_IMPRINT"),) * choice_imprints
                + tuple(ShopItem("RELIC_4STAR", fixed_slot_id=k) for k in range(fixed_4star))
            )
            shelves.append((p, items))
    return ShopShelfModel(tuple(shelves))


def _brute_force_oracle(
    *,
    models: tuple[ShopShelfModel, ...],
    inflows: tuple[int, ...],
    refresh_flags: tuple[bool, ...],
    gold: int,
    settings=SS,
    difficulty: int = 5,
    discount: ShopDiscountModel = ShopDiscountModel(),
    max_refreshes: int = 1,
    per_shop_max_refreshes: tuple[int, ...] = (),
    owned_units: frozenset[int] = frozenset(),
    owned_relics: frozenset[int] = frozenset(),
    fixed_mask_0: int = 0,
    score_remainder: int = 0,
    retention=None,
    gold_step: int = 1,
) -> tuple[float, float, float]:
    """Independent brute-force subset enumeration over 2^m (zero pruning, zero symmetry)."""
    rate = settings.score_rates[difficulty]
    u_ticks = settings.unit_pts * rate
    r_ticks = settings.relic_pts * rate
    fees = tuple(settings.shop_refresh_costs)
    default_ref_cap = min(max_refreshes, len(fees))
    tol = 1e-9

    def shop_cap(shop_idx: int) -> int:
        raw = per_shop_max_refreshes[shop_idx] if shop_idx < len(per_shop_max_refreshes) else max_refreshes
        return 0 if not refresh_flags[shop_idx] else min(raw, len(fees))

    def snap(g: int) -> int:
        return g if gold_step == 1 else (g // gold_step) * gold_step

    memo_future: dict[tuple, tuple[float, float, float]] = {}
    memo_ref: dict[tuple, tuple[float, float, float]] = {}

    def eval_one_shelf(
        shelf: tuple[ShopItem, ...],
        g: int,
        shop_idx: int,
        ref: int,
        fmask: int,
        allow: bool,
        ou: frozenset[int],
        or_: frozenset[int],
        rem: int,
        has_40003: bool,
    ) -> tuple[float, float, float]:
        disc_cur = replace(discount, has_relic_40003=has_40003)
        avail = [
            i for i, it in enumerate(shelf)
            if it.fixed_slot_id is None or not (fmask & (1 << it.fixed_slot_id))
        ]
        cands = []
        can_ref = allow and ref < shop_cap(shop_idx) and fees[ref] <= g
        for sm in range(1 << len(avail)):
            cost = 0
            u_cnt = 0
            r_cnt = 0
            extra = 0.0
            nu = set(ou)
            nr = set(or_)
            nf = fmask
            next_40003 = has_40003
            valid = True
            for b, idx in enumerate(avail):
                if not (sm & (1 << b)):
                    continue
                it = shelf[idx]
                if it.fixed_slot_id is not None:
                    bit = 1 << it.fixed_slot_id
                    if nf & bit:
                        valid = False
                        break
                    nf |= bit
                cost += disc_cur.price(it.base_price)
                extra += it.extra_battle_pts
                cnt = it.collection_count
                if cnt > 0:
                    if it.is_relic:
                        if it.relic_id is not None:
                            if it.relic_id in nr:
                                cnt -= 1
                            else:
                                nr.add(it.relic_id)
                                if it.relic_id == 40003:
                                    next_40003 = True
                        r_cnt += cnt
                    else:
                        if it.unit_id is not None:
                            if it.unit_id in nu:
                                cnt -= 1
                            else:
                                nu.add(it.unit_id)
                        u_cnt += cnt
            if not valid or cost > g:
                continue
            gain, rem_after = divmod(rem + u_cnt * u_ticks + r_cnt * r_ticks, 100)
            fnu, fnr = frozenset(nu), frozenset(nr)
            rem_g = g - cost
            # Option 1: exit
            if shop_idx + 1 >= len(models):
                cv = retention(rem_g) if retention is not None else 0.0
                cs, cp = 0.0, 0.0
            else:
                q_next = snap(rem_g + inflows[shop_idx + 1])
                cv, cs, cp = future_fn(q_next, shop_idx + 1, 0, fnu, fnr, rem_after, next_40003)
            cands.append((gain + extra + cv, cost + cs, cost, False, gain + cp))
            # Option 2: refresh
            if can_ref and cost + fees[ref] <= g:
                q_next = snap(rem_g - fees[ref])
                cv, cs, cp = ref_fn(q_next, shop_idx, ref + 1, nf, fnu, fnr, rem_after, next_40003)
                cands.append((gain + extra + cv, cost + fees[ref] + cs, cost + fees[ref], True, gain + cp))

        max_v = max(c[0] for c in cands)
        near = [c for c in cands if c[0] >= max_v - tol]
        min_s = min(c[1] for c in near)
        win = min((c for c in near if c[1] <= min_s + tol), key=lambda c: (c[2], c[3]))
        return win[0], win[1], win[4]

    def future_fn(q: int, shop_idx: int, fmask: int, ou: frozenset[int], or_: frozenset[int], rem: int, has_40003: bool):
        key = (q, shop_idx, fmask, ou, or_, rem, has_40003)
        if key in memo_future:
            return memo_future[key]
        vs, sps, pts = [], [], []
        for p, sh in models[shop_idx].shelves:
            v, sp, pt = eval_one_shelf(sh, q, shop_idx, 0, fmask, refresh_flags[shop_idx], ou, or_, rem, has_40003)
            vs.append(p * v)
            sps.append(p * sp)
            pts.append(p * pt)
        res = (fsum(vs), fsum(sps), fsum(pts))
        memo_future[key] = res
        return res

    def ref_fn(q: int, shop_idx: int, ref: int, fmask: int, ou: frozenset[int], or_: frozenset[int], rem: int, has_40003: bool):
        key = (q, shop_idx, ref, fmask, ou, or_, rem, has_40003)
        if key in memo_ref:
            return memo_ref[key]
        vs, sps, pts = [], [], []
        for p, sh in models[shop_idx].shelves:
            v, sp, pt = eval_one_shelf(sh, q, shop_idx, ref, fmask, True, ou, or_, rem, has_40003)
            vs.append(p * v)
            sps.append(p * sp)
            pts.append(p * pt)
        res = (fsum(vs), fsum(sps), fsum(pts))
        memo_ref[key] = res
        return res

    if not models:
        return (retention(gold) if retention is not None else 0.0, 0.0, 0.0)
    return future_fn(snap(gold + inflows[0]), 0, fixed_mask_0, owned_units, owned_relics, score_remainder, discount.has_relic_40003)


class RegionalShopDPTests(unittest.TestCase):
    discount35 = ShopDiscountModel(True, True)  # 35% off: 1*=1170, 2*=1820, 3*=2470, 4*=6499, rand=780, choice=1820

    def test_validation_for_new_fields_and_arguments(self):
        self.assertIsNone(ShopItem("RELIC_4STAR").fixed_slot_id)
        self.assertEqual(ShopItem("RELIC_4STAR", fixed_slot_id=0).fixed_slot_id, 0)
        self.assertEqual(ShopItem("RELIC_4STAR", fixed_slot_id=4).fixed_slot_id, 4)
        for bad_id in (-1, True, False, 1.5, "0"):
            with self.assertRaises(ValueError):
                ShopItem("RELIC_4STAR", fixed_slot_id=bad_id)  # type: ignore[arg-type]

        for bad_step in (0, -10, True):
            with self.assertRaises(ValueError):
                gold_to_pts_curve(1000, 1, gold_step=bad_step)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                plan_shop_visit([], 1000, gold_step=bad_step)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                precompute_shop_curve_table(1000, 1, gold_step=bad_step)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            gold_to_pts_curve(1000, 1, future_gold_inflows=(-50,))
        with self.assertRaises(ValueError):
            gold_to_pts_curve(1000, 0, future_gold_inflows=(-1,))
        with self.assertRaises(ValueError):
            plan_shop_visit([], 1000, fixed_bought_mask=-1)
        for bad_cap in ((-1,), (True,)):
            with self.assertRaises(ValueError):
                gold_to_pts_curve(1000, 1, future_max_refreshes=bad_cap)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                gold_to_pts_curve(1000, 0, future_max_refreshes=bad_cap)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                plan_shop_visit([], 1000, future_max_refreshes=bad_cap)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            gold_to_pts_curve(1000, 1, future_shelf_models=("not_a_model",))  # type: ignore[arg-type]

    def test_area4_fixed_relic_bitmask_across_refreshes_and_shop_reset(self):
        f0 = ShopItem("RELIC_4STAR", fixed_slot_id=0)
        f1 = ShopItem("RELIC_4STAR", fixed_slot_id=1)
        cheap = ShopItem("RELIC_1STAR")
        model = ShopShelfModel(((1.0, (f0, f1, cheap)),))
        opts = dict(discount_model=self.discount35, shelf_model=model, max_refreshes=1)

        # With 25,000 gold and 1 refresh: even though 25,000 can easily afford a 3rd 4* relic
        # after refresh, f0 and f1 are persistent fixed slots and can each be bought at most ONCE
        # across the entire shop visit -> max total = 2x fixed 4* + 2x cheap 1* = 1600 pts!
        plan = plan_shop_visit((f0, f1, cheap), 25000, **opts)
        self.assertTrue(plan.should_refresh)
        self.assertEqual(plan.refresh_cost, 300)
        self.assertAlmostEqual(plan.expected_pts, 1600.0, places=9)
        # Deferral tie-break: since f0 & f1 persist across refresh, deferring them until after refresh
        # achieves the exact same 1600 pts & total spend with lower immediate spend!
        self.assertEqual(plan.purchases, (cheap,))

        # Contrast with non-fixed 4* relics: at 25,000 gold, refreshing allows buying a 3rd 4* -> 2000 pts!
        nf = ShopItem("RELIC_4STAR")
        nf_model = ShopShelfModel(((1.0, (nf, nf, cheap)),))
        plan_non_fixed = plan_shop_visit(
            (nf, nf, cheap), 25000, discount_model=self.discount35, shelf_model=nf_model, max_refreshes=1,
        )
        self.assertAlmostEqual(plan_non_fixed.expected_pts, 2000.0, places=9)

        # Explicitly passing fixed_bought_mask=1<<0 on the refreshed shelf prevents rebuying f0
        # while keeping unbought f1 and cheap purchasable.
        after_refresh = plan_shop_visit((f0, f1, cheap), 8000, refresh_count=1, fixed_bought_mask=1 << 0, **opts)
        self.assertFalse(after_refresh.should_refresh)
        self.assertEqual(after_refresh.purchases, (cheap, f1))
        self.assertEqual(after_refresh.purchased_indices, (2, 1))
        self.assertEqual(after_refresh.gold_remaining, 8000 - 1170 - 6499)
        self.assertAlmostEqual(after_refresh.expected_pts, 800.0, places=9)

        # bought_mask on a visible fixed item propagates its bit into fixed_bought_mask across refresh.
        plan_bm = plan_shop_visit((f0, cheap), 15000, bought_mask=1 << 0, **opts)
        # f0 already bought via bought_mask -> can buy cheap (1170), refresh (300),
        # then on refreshed (f0, f1, cheap), f0 is blocked, f1 (6499) + cheap (1170) are bought = 1200 pts!
        self.assertAlmostEqual(plan_bm.expected_pts, 1200.0, places=9)
        self.assertEqual(plan_bm.purchases, (cheap,))
        self.assertTrue(plan_bm.should_refresh)

        # Deferral property of Area 4: unbought fixed 4* persists across refresh, so the DP
        # waits to see if cheap 1* relics appear on refresh before spending 6499 on f0!
        defer_model = ShopShelfModel((
            (0.5, (f0, cheap, cheap, cheap)),
            (0.5, (f0,)),
        ))
        defer_plan = plan_shop_visit(
            (f0, cheap), 9100, discount_model=self.discount35, shelf_model=defer_model, max_refreshes=1,
        )
        # Buy ONLY cheap (1170) and refresh (300) -> 7630 left with f0 still unbought!
        # Half the time buys 3*cheap (1200 pts), half the time falls back to f0 (400 pts) -> 400 + 800 = 1200 pts!
        # (Buying f0 before refresh would only yield 800 pts.)
        self.assertEqual(defer_plan.purchases, (cheap,))
        self.assertTrue(defer_plan.should_refresh)
        self.assertAlmostEqual(defer_plan.expected_pts, 1200.0, places=9)

        # Moving to the NEXT shop resets fixed_bought_mask to 0!
        two_shop_model = ShopShelfModel(((1.0, (f0,)),))
        pts_two_shops = gold_to_pts_curve(
            13000, 2, discount_model=self.discount35, shelf_model=two_shop_model, max_refreshes=1,
        )
        # Shop 1 can buy f0 once (400 pts, blocked on refresh), Shop 2 resets mask and buys f0 once (400 pts) -> 800.
        self.assertAlmostEqual(pts_two_shops, 800.0, places=9)
        pts_one_shop = gold_to_pts_curve(
            13000, 1, discount_model=self.discount35, shelf_model=two_shop_model, max_refreshes=1,
        )
        self.assertAlmostEqual(pts_one_shop, 400.0, places=9)

    def test_heterogeneous_fixed_slots_not_merged_by_symmetry(self):
        f_cheap = ShopItem("RELIC_3STAR", extra_battle_pts=300.0, fixed_slot_id=0)
        f_exp = ShopItem("RELIC_4STAR", extra_battle_pts=0.0, fixed_slot_id=1)
        model = ShopShelfModel(((1.0, (f_cheap, f_exp)),))
        # Masking slot 0 removes the high-value 3* slot; masking slot 1 removes only the expensive 4* slot.
        p_mask0 = plan_shop_visit((), 3000, discount_model=self.discount35, shelf_model=model,
                                  max_refreshes=1, fixed_bought_mask=1 << 0)
        p_mask1 = plan_shop_visit((), 3000, discount_model=self.discount35, shelf_model=model,
                                  max_refreshes=1, fixed_bought_mask=1 << 1)
        self.assertEqual(p_mask0.expected_value, 0.0)
        self.assertFalse(p_mask0.should_refresh)
        self.assertAlmostEqual(p_mask1.expected_value, 700.0, places=9)
        self.assertAlmostEqual(p_mask1.expected_pts, 400.0, places=9)
        self.assertTrue(p_mask1.should_refresh)

    def test_multi_region_shelf_models_and_gold_inflows_and_zero_double_counting(self):
        r1 = ShopItem("RELIC_1STAR")  # 1170 at 35% off (+400 pts)
        r3 = ShopItem("RELIC_3STAR")  # 2470 at 35% off (+400 pts)
        m_area2 = ShopShelfModel(((1.0, (r3,)),))
        m_area5 = ShopShelfModel(((1.0, (r1,)),))

        # At Area 2 with 2470 gold and Area 5 ahead:
        # - With 0 inflow before Area 5: skip expensive r3 (2470) and buy cheap r1 (1170) at Area 5 (400 pts, 1170 spend).
        plan_no_inflow = plan_shop_visit(
            (r3,), 2470, discount_model=self.discount35, shelf_model=m_area2,
            max_refreshes=0, remaining_shops=2,
            future_shelf_models=(m_area5,), future_gold_inflows=(0,),
        )
        self.assertEqual(plan_no_inflow.purchases, ())
        self.assertEqual(plan_no_inflow.gold_remaining, 2470)
        self.assertAlmostEqual(plan_no_inflow.expected_pts, 400.0, places=9)

        # - With 1170 inflow before Area 5: buy r3 now (2470 -> 0 left) AND buy r1 at Area 5 using inflow -> 800 pts!
        plan_with_inflow = plan_shop_visit(
            (r3,), 2470, discount_model=self.discount35, shelf_model=m_area2,
            max_refreshes=0, remaining_shops=2,
            future_shelf_models=(m_area5,), future_gold_inflows=(1170,),
        )
        self.assertEqual(plan_with_inflow.purchases, (r3,))
        # Critical zero-double-counting check: gold_remaining NEVER includes future_gold_inflows!
        self.assertEqual(plan_with_inflow.gold_remaining, 0)
        self.assertAlmostEqual(plan_with_inflow.expected_pts, 800.0, places=9)

        # shop_visit_distribution zero-double-counting check:
        # returns ONLY current-shop collections and exit wallet (NEVER adds future_gold_inflows!).
        dist_no_inflow = shop_visit_distribution(
            2470, 2, SS, 5, discount_model=self.discount35, shelf_model=m_area2,
            refresh_available=False, max_refreshes=0,
            future_shelf_models=(m_area5,), future_gold_inflows=(0,),
        )
        self.assertEqual(dist_no_inflow, {(0, 0, 2470): 1.0})

        dist_with_inflow = shop_visit_distribution(
            2470, 2, SS, 5, discount_model=self.discount35, shelf_model=m_area2,
            refresh_available=False, max_refreshes=0,
            future_shelf_models=(m_area5,), future_gold_inflows=(1170,),
        )
        self.assertEqual(dist_with_inflow, {(0, 1, 0): 1.0})

        # Intra-shop refresh must NOT receive future_gold_inflows!
        # At Area 2 with 2470 gold, refresh costs 300, r3 costs 2470; even with 5000 inflow before Area 5,
        # you cannot afford r3 + refresh inside Area 2 (2470 + 300 = 2770 > 2470).
        plan_ref_check = plan_shop_visit(
            (r3,), 2470, discount_model=self.discount35, shelf_model=m_area2,
            max_refreshes=1, remaining_shops=2,
            future_shelf_models=(m_area5,), future_gold_inflows=(5000,),
        )
        self.assertEqual(plan_ref_check.purchases, (r3,))
        self.assertFalse(plan_ref_check.should_refresh)
        self.assertEqual(plan_ref_check.gold_remaining, 0)

        # Chronological indexing for gold_to_pts_curve / shop_score_distribution / marginal_gold_pts:
        # future_shelf_models[0] & future_gold_inflows[0] correspond to the FIRST of remaining_shops!
        curve_pts = gold_to_pts_curve(
            1300, 2, discount_model=self.discount35, max_refreshes=0,
            future_shelf_models=(m_area2, m_area5), future_gold_inflows=(1170, 1170),
        )
        # Before shop 0: 1300 + 1170 = 2470 -> buys r3 (+400, 0 left).
        # Before shop 1: 0 + 1170 = 1170 -> buys r1 (+400, 0 left). Total = 800.
        self.assertAlmostEqual(curve_pts, 800.0, places=9)
        self.assertEqual(
            shop_score_distribution(
                1300, 2, discount_model=self.discount35, max_refreshes=0,
                future_shelf_models=(m_area2, m_area5), future_gold_inflows=(1170, 1170),
            ),
            {800: 1.0},
        )
        self.assertAlmostEqual(
            marginal_gold_pts(
                1299, 1, 2, discount_model=self.discount35, max_refreshes=0,
                future_shelf_models=(m_area2, m_area5), future_gold_inflows=(1170, 1170),
            ),
            400.0,
            places=9,
        )

        # Fallback to shelf_model and inflow 0 when future tuples are shorter than remaining_shops.
        fallback_pts = gold_to_pts_curve(
            2340, 2, discount_model=self.discount35, shelf_model=m_area5, max_refreshes=0,
            future_shelf_models=(m_area5,), future_gold_inflows=(),
        )
        self.assertAlmostEqual(fallback_pts, 800.0, places=9)

    def test_minimum_spend_tie_breaking(self):
        r1 = ShopItem("RELIC_1STAR")      # 1170 (+400)
        r2 = ShopItem("RELIC_2STAR")      # 1820 (+400)
        r3 = ShopItem("RELIC_3STAR")      # 2470 (+400)
        rand = ShopItem("RANDOM_IMPRINT")  # 780 (+200)

        # Single-shelf tie: RELIC_3STAR appears FIRST, budget 2500 allows only one relic -> must pick RELIC_1STAR!
        plan = plan_shop_visit(
            (r3, r2, r1), 2500, discount_model=self.discount35, refresh_available=False, remaining_shops=1,
        )
        self.assertEqual(plan.purchases, (r1,))
        self.assertEqual(plan.gold_remaining, 2500 - 1170)
        self.assertAlmostEqual(plan.expected_pts, 400.0, places=9)

        # Subset tie: {r2, rand} (2600) vs {r1, rand} (1950), both 600 pts at budget 2700 -> must pick {r1, rand}!
        plan2 = plan_shop_visit(
            (r2, rand, r1), 2700, discount_model=self.discount35, refresh_available=False, remaining_shops=1,
        )
        self.assertEqual(plan2.purchases, (r1, rand))
        self.assertEqual(plan2.gold_remaining, 2700 - 1950)

        # Zero-point item & useless refresh: never waste gold or refresh fee for 0 extra expected value.
        empty_model = ShopShelfModel(((1.0, ()),))
        zero_item = ShopItem("RANDOM_IMPRINT", collection_count=0)
        plan3 = plan_shop_visit(
            (zero_item,), 5000, discount_model=self.discount35, shelf_model=empty_model, max_refreshes=2,
        )
        self.assertEqual((plan3.purchases, plan3.should_refresh, plan3.gold_remaining), ((), False, 5000))

    def test_subset_quantization_exact_sum_and_named_dedup(self):
        r1 = ShopItem("RELIC_1STAR")      # 1170
        rand = ShopItem("RANDOM_IMPRINT")  # 780
        # 780 + 1170 = 1950 exactly! Even at gold_step=50, subset expenditure is summed BEFORE quantization,
        # so both items MUST be bought at gold=1950!
        shelf = (rand, r1)
        model = ShopShelfModel(((1.0, shelf),))
        plan = plan_shop_visit(
            shelf, 1950, discount_model=self.discount35, shelf_model=model,
            refresh_available=False, gold_step=50,
        )
        self.assertEqual(plan.purchases, (r1, rand))
        self.assertEqual(plan.gold_remaining, 0)
        self.assertAlmostEqual(plan.expected_pts, 600.0, places=9)

        # Exact unquantized gold_remaining preserved when gold is not a multiple of gold_step.
        plan_exact_rem = plan_shop_visit(
            shelf, 1963, discount_model=self.discount35, shelf_model=model,
            refresh_available=False, gold_step=50,
        )
        self.assertEqual(plan_exact_rem.gold_remaining, 13)

        # Inside future DP at gold_step=50, 1950 is a multiple of 50 and buys BOTH items (600 pts).
        self.assertAlmostEqual(
            gold_to_pts_curve(1950, 1, discount_model=self.discount35, shelf_model=model, gold_step=50),
            600.0,
            places=9,
        )

        # Named relic_id deduplication: within one shelf, across refresh, and across shops!
        named_relic = ShopItem("RELIC_1STAR", relic_id=44)
        dup_shelf = (named_relic, named_relic)
        dup_model = ShopShelfModel(((1.0, dup_shelf),))
        # Single shop with 2 refreshes: must buy relic_id=44 exactly ONCE (not twice on the shelf, no refresh).
        plan_dup_1 = plan_shop_visit(
            dup_shelf, 10000, discount_model=self.discount35, shelf_model=dup_model,
            max_refreshes=2, remaining_shops=1,
        )
        self.assertEqual(plan_dup_1.purchases, (named_relic,))
        self.assertFalse(plan_dup_1.should_refresh)
        self.assertAlmostEqual(plan_dup_1.expected_pts, 400.0, places=9)

        # Across 2 shops + 2 refreshes, relic_id=44 still yields score ONLY ONCE (400 pts total).
        plan_dup_2 = plan_shop_visit(
            dup_shelf, 10000, discount_model=self.discount35, shelf_model=dup_model,
            max_refreshes=2, remaining_shops=2,
            future_shelf_models=(ShopShelfModel(((1.0, ()),)),),
        )
        self.assertEqual(plan_dup_2.purchases, (named_relic,))
        self.assertFalse(plan_dup_2.should_refresh)
        self.assertAlmostEqual(plan_dup_2.expected_pts, 400.0, places=9)
        self.assertAlmostEqual(
            gold_to_pts_curve(10000, 2, discount_model=self.discount35, shelf_model=dup_model, max_refreshes=2),
            400.0,
            places=9,
        )
        self.assertAlmostEqual(
            gold_to_pts_curve(
                10000, 2, discount_model=self.discount35, shelf_model=dup_model,
                max_refreshes=2, owned_relic_ids={44},
            ),
            0.0,
            places=9,
        )

        # Named unit_id deduplication within a single shelf & across refresh!
        u_a = ShopItem("RANDOM_IMPRINT", unit_id=77)
        u_b = ShopItem("CHOICE_IMPRINT", unit_id=77)
        plan_u = plan_shop_visit((u_b, u_a), 5000, discount_model=self.discount35, refresh_available=False)
        # Both give +200 for unit 77; must buy only the cheaper RANDOM_IMPRINT!
        self.assertEqual(plan_u.purchases, (u_a,))
        self.assertAlmostEqual(plan_u.expected_pts, 200.0, places=9)

    def test_exact_agreement_with_bruteforce_oracle_and_pmf_parity(self):
        f0 = ShopItem("RELIC_4STAR", fixed_slot_id=0)
        f1 = ShopItem("RELIC_4STAR", fixed_slot_id=1)
        r1 = ShopItem("RELIC_1STAR")
        r2 = ShopItem("RELIC_2STAR", extra_battle_pts=50.0)
        u77 = ShopItem("RANDOM_IMPRINT", unit_id=77)
        rel44 = ShopItem("RELIC_1STAR", relic_id=44)

        m0 = ShopShelfModel(((0.4, (f0, f1, r1)), (0.6, (f0, f1, u77, rel44))))
        m1 = ShopShelfModel(((0.5, (r2, rel44)), (0.5, (u77, r1))))
        frac_settings = replace(SS, unit_pts=1, relic_pts=2, score_rates={5: 125}, shop_refresh_costs=[300, 600])

        cases = [
            # Standard integer ticks, symmetric fixed slots, inflows, gold_step=1 and 50
            dict(settings=SS, models=(m0, m1), inflows=(200, 1500), flags=(True, False),
                 gold=7500, max_refreshes=1, fmask=0, rem=0, step=1, owned_u=(), owned_r=()),
            dict(settings=SS, models=(m0, m1), inflows=(200, 1500), flags=(True, True),
                 gold=7500, max_refreshes=1, fmask=1 << 1, rem=0, step=50, owned_u=(77,), owned_r=()),
            # Fractional ticks with score_remainder carry across refreshes and shops
            dict(settings=frac_settings, models=(m0, m1), inflows=(0, 800), flags=(True, True),
                 gold=4200, max_refreshes=1, fmask=0, rem=50, step=1, owned_u=(), owned_r=(44,)),
            dict(settings=frac_settings, models=(m0, m1), inflows=(100, 900), flags=(True, True),
                 gold=9000, max_refreshes=2, fmask=0, rem=75, step=50, owned_u=(), owned_r=()),
        ]
        for case in cases:
            oracle_v, _, oracle_pts = _brute_force_oracle(
                models=case["models"],
                inflows=case["inflows"],
                refresh_flags=case["flags"],
                gold=case["gold"],
                settings=case["settings"],
                discount=self.discount35,
                max_refreshes=case["max_refreshes"],
                owned_units=frozenset(case["owned_u"]),
                owned_relics=frozenset(case["owned_r"]),
                fixed_mask_0=case["fmask"],
                score_remainder=case["rem"],
                gold_step=case["step"],
            )
            got_pts = gold_to_pts_curve(
                case["gold"],
                len(case["models"]),
                case["settings"],
                5,
                discount_model=self.discount35,
                max_refreshes=case["max_refreshes"],
                owned_unit_ids=case["owned_u"],
                owned_relic_ids=case["owned_r"],
                score_remainder=case["rem"],
                future_refresh_available=case["flags"],
                future_shelf_models=case["models"],
                future_gold_inflows=case["inflows"],
                fixed_bought_mask=case["fmask"],
                gold_step=case["step"],
            )
            self.assertAlmostEqual(got_pts, oracle_pts, places=9)

            pmf = shop_score_distribution(
                case["gold"],
                len(case["models"]),
                case["settings"],
                5,
                discount_model=self.discount35,
                max_refreshes=case["max_refreshes"],
                owned_unit_ids=case["owned_u"],
                owned_relic_ids=case["owned_r"],
                score_remainder=case["rem"],
                future_refresh_available=case["flags"],
                future_shelf_models=case["models"],
                future_gold_inflows=case["inflows"],
                fixed_bought_mask=case["fmask"],
                gold_step=case["step"],
            )
            self.assertAlmostEqual(fsum(pmf.values()), 1.0, places=12)
            self.assertAlmostEqual(fsum(s * p for s, p in pmf.items()), got_pts, places=9)

        # Conservative check: quantized gold_step=50 must never overestimate exact gold_step=1!
        m_anon = _build_multinomial_shelf(3, (0.58, 0.36, 0.06), 3, 0)
        for g in range(0, 6001, 250):
            exact = gold_to_pts_curve(g, 2, discount_model=self.discount35, shelf_model=m_anon,
                                      max_refreshes=1, gold_step=1)
            quant = gold_to_pts_curve(g, 2, discount_model=self.discount35, shelf_model=m_anon,
                                      max_refreshes=1, gold_step=50)
            self.assertLessEqual(quant, exact + 1e-9)

    def test_four_shop_multinomial_benchmark_latency_monotonicity_and_table(self):
        # Use economy.py's regional shelf models (Areas 2, 3, 4 with 5 fixed 4* relics, Area 5)
        profile = replace(DEFAULT_MACRO_ECONOMY, guild=SAREN_GUILD)
        models = regional_shelf_models_for_areas((2, 3, 4, 5), profile, include_fixed_relics=True)
        inflows = (
            0,
            profile.expected_area_gold_inflow(3),
            profile.expected_area_gold_inflow(4),
            profile.expected_area_gold_inflow(5),
        )
        discount = profile.shop_discount_model(has_relic_40003=False)

        # 1) Latency check at gold_step=50: full 0..25,000 table for 4 shops, 2 refreshes, Area 4 fixed 4*
        t0 = time.perf_counter()
        table = precompute_shop_curve_table(
            25000,
            4,
            SS,
            5,
            gold_step=50,
            discount_model=discount,
            max_refreshes=2,
            future_shelf_models=models,
            future_gold_inflows=inflows,
        )
        elapsed_50 = time.perf_counter() - t0
        self.assertIsInstance(table, ShopCurveTable)
        self.assertEqual(len(table), 25000 // 50 + 1)
        self.assertLess(elapsed_50, 1.0, f"4-shop 6-slot DP table (step=50) took {elapsed_50:.3f}s >= 1.0s")

        # 2) Latency check at gold_step=10: single 25,000 query well under 1.0s
        t1 = time.perf_counter()
        pts_step10 = gold_to_pts_curve(
            25000,
            4,
            SS,
            5,
            discount_model=discount,
            max_refreshes=2,
            future_shelf_models=models,
            future_gold_inflows=inflows,
            gold_step=10,
        )
        elapsed_10 = time.perf_counter() - t1
        self.assertLess(elapsed_10, 1.0, f"4-shop 6-slot DP query (step=10) took {elapsed_10:.3f}s >= 1.0s")
        self.assertGreater(pts_step10, 0.0)

        # 3) Monotonicity across entire 0..25,000 table
        for a, b in zip(table.values, table.values[1:]):
            self.assertLessEqual(a, b + 1e-12)

        # 4) ShopCurveTable API checks: lookup, __call__, __getitem__, marginal, clamping, as_dict, 0 shops
        for g in (0, 50, 1250, 10000, 25000):
            direct = gold_to_pts_curve(
                g, 4, SS, 5, discount_model=discount, max_refreshes=2,
                future_shelf_models=models, future_gold_inflows=inflows, gold_step=50,
            )
            self.assertAlmostEqual(table.lookup(g), direct, places=9)
            self.assertEqual(table(g), table.lookup(g))
            self.assertEqual(table[g], table.lookup(g))
        # Conservative snap & clamp
        self.assertEqual(table.lookup(1287), table.lookup(1250))
        self.assertEqual(table.lookup(40000), table.lookup(25000))
        self.assertAlmostEqual(table.marginal(5000, 2000), table.lookup(7000) - table.lookup(5000), places=9)
        as_dict = table.as_dict()
        self.assertEqual(len(as_dict), len(table))
        self.assertEqual(as_dict[10000], table[10000])
        zero_table = precompute_shop_curve_table(1000, 0, gold_step=50)
        self.assertEqual(zero_table.lookup(500), 0.0)

        # 5) plan_shop_visit & shop_visit_distribution on Area 2 with 3 future shops (Areas 3, 4, 5)
        area2_shelf = models[0].shelves[0][1]
        plan = plan_shop_visit(
            area2_shelf,
            10000,
            SS,
            5,
            discount_model=discount,
            shelf_model=models[0],
            max_refreshes=2,
            remaining_shops=4,
            future_shelf_models=models[1:],
            future_gold_inflows=inflows[1:],
            gold_step=50,
        )
        self.assertGreaterEqual(plan.gold_remaining, 0)
        self.assertLessEqual(plan.gold_remaining, 10000)
        self.assertGreater(plan.expected_pts, 0.0)

        visit_pmf = shop_visit_distribution(
            10000,
            4,
            SS,
            5,
            discount_model=discount,
            shelf_model=models[0],
            refresh_available=True,
            max_refreshes=2,
            future_shelf_models=models[1:],
            future_gold_inflows=inflows[1:],
            gold_step=50,
        )
        self.assertAlmostEqual(fsum(visit_pmf.values()), 1.0, places=12)
        for (u, r, wallet), prob in visit_pmf.items():
            self.assertGreaterEqual(u, 0)
            self.assertGreaterEqual(r, 0)
            self.assertGreaterEqual(wallet, 0)
            self.assertLessEqual(wallet, 10000)
            self.assertGreaterEqual(prob, 0.0)

    def test_relic_40003_discount_activation_across_shops_and_refreshes(self):
        # Codex #26 P1 #10 repro: 8,669g with 25% discount (node #21 only, no 40003 yet):
        # Area 4 offers relic 40003 (4* @ 7,499); Area 5 offers 1* relic (1,350 pre-40003, 1,170 post-40003).
        # Buying 40003 leaves 8,669 - 7,499 = 1,170g, which affords Area 5's 1* relic ONLY after +10% discount!
        disc25 = ShopDiscountModel(has_enhance_node_21=True, has_relic_40003=False)
        disc_relic = ShopItem("RELIC_4STAR", relic_id=40003)
        plain_4star = ShopItem("RELIC_4STAR", relic_id=50001)
        r1 = ShopItem("RELIC_1STAR")
        m_a4 = ShopShelfModel(((1.0, (disc_relic,)),))
        m_a5 = ShopShelfModel(((1.0, (r1,)),))

        plan = plan_shop_visit(
            (disc_relic,), 8669, SS, 5,
            discount_model=disc25, shelf_model=m_a4,
            refresh_available=False, max_refreshes=0,
            remaining_shops=2, future_shelf_models=(m_a5,),
        )
        self.assertEqual(plan.purchases, (disc_relic,))
        self.assertEqual(plan.gold_remaining, 1170)
        self.assertAlmostEqual(plan.expected_pts, 800.0, places=9)

        # Contrast with an ordinary 4* relic (not 40003): 1,170g cannot afford Area 5's 1,350g 1* relic,
        # so DP skips the 7,499g 4* relic and buys only Area 5's 1* relic (400 pts, 1,350 spend).
        plan_plain = plan_shop_visit(
            (plain_4star,), 8669, SS, 5,
            discount_model=disc25, shelf_model=ShopShelfModel(((1.0, (plain_4star,)),)),
            refresh_available=False, max_refreshes=0,
            remaining_shops=2, future_shelf_models=(m_a5,),
        )
        self.assertEqual(plan_plain.purchases, ())
        self.assertEqual(plan_plain.gold_remaining, 8669)
        self.assertAlmostEqual(plan_plain.expected_pts, 400.0, places=9)

        # gold_to_pts_curve, shop_score_distribution, and precompute_shop_curve_table all agree on 800 pts!
        self.assertAlmostEqual(
            gold_to_pts_curve(8669, 2, SS, 5, discount_model=disc25, future_shelf_models=(m_a4, m_a5)),
            800.0,
            places=9,
        )
        self.assertEqual(
            shop_score_distribution(8669, 2, SS, 5, discount_model=disc25, future_shelf_models=(m_a4, m_a5)),
            {800: 1.0},
        )
        table_exact = precompute_shop_curve_table(
            8700, 2, SS, 5, gold_step=1, discount_model=disc25, future_shelf_models=(m_a4, m_a5),
        )
        self.assertAlmostEqual(table_exact.lookup(8669), 800.0, places=9)
        self.assertAlmostEqual(table_exact.lookup(8668), 400.0, places=9)

        # Intra-shop refresh activation: 8,969g = 7,499 (40003) + 300 (refresh) + 1,170 (post-40003 1* relic).
        plan_ref = plan_shop_visit(
            (disc_relic,), 8969, SS, 5,
            discount_model=disc25, shelf_model=m_a5,
            refresh_available=True, max_refreshes=1, remaining_shops=1,
        )
        self.assertEqual(plan_ref.purchases, (disc_relic,))
        self.assertTrue(plan_ref.should_refresh)
        self.assertEqual(plan_ref.refresh_cost, 300)
        self.assertEqual(plan_ref.gold_remaining, 1470)
        self.assertAlmostEqual(plan_ref.expected_pts, 800.0, places=9)

        # bought_mask containing 40003 already bought on current visible shelf activates +10% for Area 5!
        plan_bm = plan_shop_visit(
            (disc_relic, r1), 1170, SS, 5,
            discount_model=disc25, shelf_model=m_a4,
            bought_mask=1 << 0, refresh_available=False, max_refreshes=0,
            remaining_shops=2, future_shelf_models=(m_a5,),
        )
        # Current shelf r1 still costs 1,350 (> 1,170), so skip now and buy Area 5 r1 at 1,170 post-40003!
        self.assertEqual(plan_bm.purchases, ())
        self.assertAlmostEqual(plan_bm.expected_pts, 400.0, places=9)

        # Stochastic 2-shop + refresh + fixed_slot_id + 40003 verified against brute-force oracle & PMF parity!
        f40003 = ShopItem("RELIC_4STAR", relic_id=40003, fixed_slot_id=0)
        f_other = ShopItem("RELIC_4STAR", fixed_slot_id=1)
        rel44 = ShopItem("RELIC_1STAR", relic_id=44)
        m_mix0 = ShopShelfModel(((0.5, (f40003, f_other)), (0.5, (f40003, rel44))))
        m_mix1 = ShopShelfModel(((0.5, (r1, rel44)), (0.5, (r1, r1))))
        for step in (1, 50):
            _, _, oracle_pts = _brute_force_oracle(
                models=(m_mix0, m_mix1),
                inflows=(0, 300),
                refresh_flags=(True, True),
                gold=9200,
                settings=SS,
                discount=disc25,
                max_refreshes=1,
                gold_step=step,
            )
            got_pts = gold_to_pts_curve(
                9200, 2, SS, 5,
                discount_model=disc25, max_refreshes=1,
                future_shelf_models=(m_mix0, m_mix1), future_gold_inflows=(0, 300),
                future_refresh_available=(True, True), gold_step=step,
            )
            pmf = shop_score_distribution(
                9200, 2, SS, 5,
                discount_model=disc25, max_refreshes=1,
                future_shelf_models=(m_mix0, m_mix1), future_gold_inflows=(0, 300),
                future_refresh_available=(True, True), gold_step=step,
            )
            self.assertAlmostEqual(got_pts, oracle_pts, places=9)
            self.assertAlmostEqual(fsum(pmf.values()), 1.0, places=12)
            self.assertAlmostEqual(fsum(s * p for s, p in pmf.items()), got_pts, places=9)

    def test_shop_visit_distribution_with_ids_and_backward_compat(self):
        disc25 = ShopDiscountModel(has_enhance_node_21=True, has_relic_40003=False)
        disc_relic = ShopItem("RELIC_4STAR", relic_id=40003)
        rel44 = ShopItem("RELIC_1STAR", relic_id=44)
        unit77 = ShopItem("RANDOM_IMPRINT", unit_id=77)
        m_a4 = ShopShelfModel(((0.5, (disc_relic,)), (0.5, (rel44, unit77))))
        m_a5 = ShopShelfModel(((1.0, (ShopItem("RELIC_1STAR"),)),))

        # 1) Backward-compatible default (include_acquired_ids=False) returns 3-tuple keys.
        dist3 = shop_visit_distribution(
            8969, 1, SS, 5,
            discount_model=disc25, shelf_model=m_a4,
            refresh_available=True, max_refreshes=1,
        )
        self.assertAlmostEqual(fsum(dist3.values()), 1.0, places=12)
        for key in dist3:
            self.assertEqual(len(key), 3)

        # 2) include_acquired_ids=True and shop_visit_distribution_with_ids return identical 5-tuple keys
        #    accumulating acquired_unit_ids and acquired_relic_ids across intra-shop refreshes (incl. 40003!).
        dist5 = shop_visit_distribution(
            8969, 1, SS, 5,
            discount_model=disc25, shelf_model=m_a4,
            refresh_available=True, max_refreshes=1,
            include_acquired_ids=True,
        )
        dist5_helper = shop_visit_distribution_with_ids(
            8969, 1, SS, 5,
            discount_model=disc25, shelf_model=m_a4,
            refresh_available=True, max_refreshes=1,
        )
        self.assertEqual(dist5, dist5_helper)
        self.assertAlmostEqual(fsum(dist5.values()), 1.0, places=12)

        # Verify marginalizing out acquired IDs matches dist3 exactly!
        marg: dict[tuple[int, int, int], float] = defaultdict(float)
        for (u, r, wallet, acq_u, acq_r), p in dist5.items():
            self.assertIsInstance(acq_u, frozenset)
            self.assertIsInstance(acq_r, frozenset)
            marg[u, r, wallet] += p
        self.assertEqual(set(marg.keys()), set(dist3.keys()))
        for k, p in dist3.items():
            self.assertAlmostEqual(marg[k], p, places=12)

        # On 8,969g with initial (40003,) (p=0.5), buys 40003 (7499), refreshes (300 -> 1170g, 35% off):
        # refreshed shelf (rel44, unit77) (p=0.5) affords rel44 @ 1170 -> total (0u, 2r, 0g, {}, {40003, 44})!
        self.assertIn((0, 2, 0, frozenset(), frozenset({40003, 44})), dist5)
        self.assertAlmostEqual(dist5[0, 2, 0, frozenset(), frozenset({40003, 44})], 0.25, places=12)

        # 3) Zero double-counting of future_gold_inflows and already-owned ID exclusion:
        dist_inflow = shop_visit_distribution_with_ids(
            8669, 2, SS, 5,
            discount_model=disc25, shelf_model=ShopShelfModel(((1.0, (disc_relic,)),)),
            refresh_available=False, max_refreshes=0,
            future_shelf_models=(m_a5,), future_gold_inflows=(5000,),
        )
        # Exit wallet is 1,170 (NOT 1,170 + 5,000!), acquired_relic_ids is {40003}.
        self.assertEqual(dist_inflow, {(0, 1, 1170, frozenset(), frozenset({40003})): 1.0})

        dist_owned = shop_visit_distribution_with_ids(
            5000, 1, SS, 5,
            discount_model=self.discount35, shelf_model=ShopShelfModel(((1.0, (rel44, unit77)),)),
            refresh_available=False, max_refreshes=0,
            owned_unit_ids=(77,), owned_relic_ids=(44,),
        )
        self.assertEqual(dist_owned, {(0, 0, 5000, frozenset(), frozenset()): 1.0})

    def test_multi_collection_named_dedup_consistency(self):
        # Codex #26 P1 #12: a named item with collection_count=2 whose ID is already owned
        # loses only 1 duplicate (leaving 2 - 1 = 1 anonymous collection), matching run_env.py.
        u2 = ShopItem("RANDOM_IMPRINT", unit_id=77, collection_count=2)  # 780g
        r2 = ShopItem("RELIC_1STAR", relic_id=44, collection_count=2)    # 1170g

        # Already owned unit 77 -> still grants 1 remaining collection (+200 pts).
        plan_u_owned = plan_shop_visit(
            (u2,), 1000, SS, 5, discount_model=self.discount35,
            refresh_available=False, owned_unit_ids=(77,),
        )
        self.assertEqual(plan_u_owned.purchases, (u2,))
        self.assertEqual(plan_u_owned.gold_remaining, 220)
        self.assertAlmostEqual(plan_u_owned.expected_pts, 200.0, places=9)

        # Already owned relic 44 -> still grants 1 remaining collection (+400 pts).
        plan_r_owned = plan_shop_visit(
            (r2,), 2000, SS, 5, discount_model=self.discount35,
            refresh_available=False, owned_relic_ids=(44,),
        )
        self.assertEqual(plan_r_owned.purchases, (r2,))
        self.assertEqual(plan_r_owned.gold_remaining, 830)
        self.assertAlmostEqual(plan_r_owned.expected_pts, 400.0, places=9)

        # Two copies on the SAME shelf when unit 77 is NOT owned: 1st gives 2, 2nd gives 1 -> 3 units (600 pts).
        plan_u_pair = plan_shop_visit(
            (u2, u2), 2000, SS, 5, discount_model=self.discount35, refresh_available=False,
        )
        self.assertEqual(len(plan_u_pair.purchases), 2)
        self.assertAlmostEqual(plan_u_pair.expected_pts, 600.0, places=9)

        # Across refresh when relic 44 is NOT owned: 1st gives 2 relics (800 pts), refreshed gives 1 relic (400 pts) -> 1200 pts.
        m_r2 = ShopShelfModel(((1.0, (r2,)),))
        pts_r2 = gold_to_pts_curve(
            3000, 1, SS, 5, discount_model=self.discount35, shelf_model=m_r2, max_refreshes=1,
        )
        self.assertAlmostEqual(pts_r2, 1200.0, places=9)
        _, _, oracle_r2 = _brute_force_oracle(
            models=(m_r2,), inflows=(0,), refresh_flags=(True,), gold=3000,
            settings=SS, discount=self.discount35, max_refreshes=1,
        )
        self.assertAlmostEqual(pts_r2, oracle_r2, places=9)
        self.assertEqual(
            shop_visit_distribution_with_ids(
                3000, 1, SS, 5, discount_model=self.discount35, shelf_model=m_r2,
                refresh_available=True, max_refreshes=1,
            ),
            {(0, 3, 3000 - 1170 - 300 - 1170, frozenset(), frozenset({44})): 1.0},
        )
        # When relic 44 IS already owned: each copy gives 1 relic -> 2 relics (800 pts), no newly acquired ID.
        self.assertEqual(
            shop_visit_distribution_with_ids(
                3000, 1, SS, 5, discount_model=self.discount35, shelf_model=m_r2,
                refresh_available=True, max_refreshes=1, owned_relic_ids=(44,),
            ),
            {(0, 2, 3000 - 1170 - 300 - 1170, frozenset(), frozenset()): 1.0},
        )

    def test_per_visit_future_max_refreshes_caps(self):
        # Codex #47 P1-B: per-visit integer refresh caps (e.g. (1, 2) on Areas 2 & 3)
        # must NOT collapse to (2, 2) or (1, 1) and must keep distinct cache keys.
        cheap = ShopItem("RELIC_1STAR")  # 1170g (+400 pts), refresh fees (300, 600)
        m1 = ShopShelfModel(((1.0, (cheap,)),))
        opts = dict(discount_model=self.discount35, shelf_model=m1)

        # 2 shops with 10,000g:
        # cap=0 -> 1 relic (400), cap=1 -> 2 relics (800, 2640g), cap=2 -> 3 relics (1200, 4410g).
        # Call (2, 2) first, then (1, 2), (2, 1), (1, 1), (0, 2) to verify zero cache collision!
        expected_by_caps = {
            (2, 2): 2400.0,
            (1, 2): 2000.0,
            (2, 1): 2000.0,
            (1, 1): 1600.0,
            (0, 2): 1600.0,
            (0, 0): 800.0,
        }
        for caps, exp_pts in expected_by_caps.items():
            # Works even when scalar max_refreshes defaults to 0!
            got = gold_to_pts_curve(10000, 2, SS, 5, **opts, future_max_refreshes=caps)
            self.assertAlmostEqual(got, exp_pts, places=9)
            # Also works when scalar max_refreshes=2 (must NOT overwrite (1, 2) with (2, 2)!).
            got_m2 = gold_to_pts_curve(10000, 2, SS, 5, max_refreshes=2, **opts, future_max_refreshes=caps)
            self.assertAlmostEqual(got_m2, exp_pts, places=9)
            pmf = shop_score_distribution(10000, 2, SS, 5, max_refreshes=2, **opts, future_max_refreshes=caps)
            self.assertEqual(pmf, {int(exp_pts): 1.0})
            tbl = precompute_shop_curve_table(
                10000, 2, SS, 5, gold_step=50, max_refreshes=2, **opts, future_max_refreshes=caps,
            )
            self.assertAlmostEqual(tbl.lookup(10000), exp_pts, places=9)

        # Verify marginal_gold_pts respects (1, 2) vs (2, 2):
        # Under (1, 2), max total cost for 5 relics is 2640 + 4410 = 7050g; extra gold up to 8820g adds 0 pts.
        # Under (2, 2), 7050g -> 8820g adds +400 pts (6th relic on the 2nd refresh of shop 1).
        self.assertAlmostEqual(
            marginal_gold_pts(7050, 1770, 2, SS, 5, max_refreshes=2, **opts, future_max_refreshes=(1, 2)),
            0.0,
            places=9,
        )
        self.assertAlmostEqual(
            marginal_gold_pts(7050, 1770, 2, SS, 5, max_refreshes=2, **opts, future_max_refreshes=(2, 2)),
            400.0,
            places=9,
        )

        # plan_shop_visit: current shop max_refreshes=1, future_max_refreshes=(1, 2) across 3 shops:
        # 2 + 2 + 3 = 7 relics = 2800 pts (neither 2400 from (1,1,1) nor 3600 from (2,2,2)).
        plan_3 = plan_shop_visit(
            (cheap,), 15000, SS, 5, **opts, max_refreshes=1,
            remaining_shops=3, future_max_refreshes=(1, 2),
        )
        self.assertAlmostEqual(plan_3.expected_pts, 2800.0, places=9)
        self.assertTrue(plan_3.should_refresh)

        # Current shop refresh_count=1 with max_refreshes=1 cannot refresh again,
        # while future shop still gets its own cap=2 (1 + 3 = 4 relics = 1600 pts).
        plan_ref1 = plan_shop_visit(
            (cheap,), 10000, SS, 5, **opts, refresh_count=1, max_refreshes=1,
            remaining_shops=2, future_max_refreshes=(2,),
        )
        self.assertFalse(plan_ref1.should_refresh)
        self.assertAlmostEqual(plan_ref1.expected_pts, 1600.0, places=9)

        # shop_visit_distribution & shop_visit_distribution_with_ids:
        # Current shop offers RELIC_3STAR (2470g, +400) with no refresh; next shop offers RELIC_1STAR (1170g, +400).
        # With 5000g:
        # - future_max_refreshes=(0,): next shop can only buy 1 relic (1170g) -> current shop BUYS RELIC_3STAR (2470g)!
        # - future_max_refreshes=(2,): next shop can buy 3 relics for 4410g (1200 pts > 800 pts) -> current shop SKIPS!
        r3 = ShopItem("RELIC_3STAR")
        m3 = ShopShelfModel(((1.0, (r3,)),))
        dist_cap0 = shop_visit_distribution(
            5000, 2, SS, 5, discount_model=self.discount35, shelf_model=m3,
            refresh_available=False, max_refreshes=2,
            future_shelf_models=(m1,), future_max_refreshes=(0,),
        )
        dist_cap2 = shop_visit_distribution(
            5000, 2, SS, 5, discount_model=self.discount35, shelf_model=m3,
            refresh_available=False, max_refreshes=2,
            future_shelf_models=(m1,), future_max_refreshes=(2,),
        )
        self.assertEqual(dist_cap0, {(0, 1, 5000 - 2470): 1.0})
        self.assertEqual(dist_cap2, {(0, 0, 5000): 1.0})
        dist_cap2_ids = shop_visit_distribution_with_ids(
            5000, 2, SS, 5, discount_model=self.discount35, shelf_model=m3,
            refresh_available=False, max_refreshes=2,
            future_shelf_models=(m1,), future_max_refreshes=(2,),
        )
        self.assertEqual(dist_cap2_ids, {(0, 0, 5000, frozenset(), frozenset()): 1.0})

        # Interaction with future_refresh_available=False, fee-list cap, fallback, and 40003 activation:
        two_fee_ss = replace(SS, shop_refresh_costs=[300, 600])
        self.assertAlmostEqual(
            gold_to_pts_curve(
                10000, 2, two_fee_ss, 5, **opts,
                future_refresh_available=(False, True), future_max_refreshes=(2, 5),
            ),
            1600.0,  # shop 0 disabled -> 1 relic (400), shop 1 capped at len(fees)=2 -> 3 relics (1200)
            places=9,
        )
        # With full 6-fee SS [300, 600, 1200, 2400, 4800, 9999], shop 1 with cap=5 affords 3 refreshes (4 relics):
        self.assertAlmostEqual(
            gold_to_pts_curve(
                10000, 2, SS, 5, **opts,
                future_refresh_available=(False, True), future_max_refreshes=(2, 5),
            ),
            2000.0,
            places=9,
        )
        # Shorter future_max_refreshes=(0,) falls back to max_refreshes=2 for shop 1: 1 + 3 = 4 relics (1600).
        self.assertAlmostEqual(
            gold_to_pts_curve(10000, 2, SS, 5, max_refreshes=2, **opts, future_max_refreshes=(0,)),
            1600.0,
            places=9,
        )

        # Stochastic oracle parity with asymmetric (1, 2) caps + 40003 + inflows + gold_step=50:
        disc25 = ShopDiscountModel(True, False)
        f40003 = ShopItem("RELIC_4STAR", relic_id=40003, fixed_slot_id=0)
        m_a = ShopShelfModel(((0.5, (f40003, cheap)), (0.5, (cheap, ShopItem("RANDOM_IMPRINT")))))
        m_b = ShopShelfModel(((0.4, (cheap,)), (0.6, (ShopItem("RELIC_2STAR"), cheap))))
        for step in (1, 50):
            _, _, oracle_pts = _brute_force_oracle(
                models=(m_a, m_b), inflows=(0, 500), refresh_flags=(True, True),
                gold=10000, settings=SS, discount=disc25, max_refreshes=2,
                per_shop_max_refreshes=(1, 2), gold_step=step,
            )
            got_pts = gold_to_pts_curve(
                10000, 2, SS, 5, discount_model=disc25, max_refreshes=2,
                future_shelf_models=(m_a, m_b), future_gold_inflows=(0, 500),
                future_max_refreshes=(1, 2), gold_step=step,
            )
            pmf = shop_score_distribution(
                10000, 2, SS, 5, discount_model=disc25, max_refreshes=2,
                future_shelf_models=(m_a, m_b), future_gold_inflows=(0, 500),
                future_max_refreshes=(1, 2), gold_step=step,
            )
            self.assertAlmostEqual(got_pts, oracle_pts, places=9)
            self.assertAlmostEqual(fsum(pmf.values()), 1.0, places=12)
            self.assertAlmostEqual(fsum(s * p for s, p in pmf.items()), got_pts, places=9)


if __name__ == "__main__":
    unittest.main()
