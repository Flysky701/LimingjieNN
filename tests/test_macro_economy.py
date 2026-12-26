"""Unit tests for the clean-room PCR Labyrinth macro economy module (stdlib unittest only)."""
from __future__ import annotations

import math
import unittest
from dataclasses import dataclass, replace
from unittest import mock

from labyrinth_nn.catalog.schema import ScoreSettings
from labyrinth_nn.data.sample_schema import BattleSample, SingleRunResult
from labyrinth_nn.env.run_env import BattleObservation, MapReplayEpisode, NodeReplayData
from labyrinth_nn.planning import shop_dp
from labyrinth_nn.planning.economy import (
    AREA_EVENT_POOLS,
    DEFAULT_AREA_GOLD_INFLOW_PRIOR,
    DEFAULT_MACRO_ECONOMY,
    DEFAULT_REGIONAL_SHOP_SPECS,
    GOURMET_GUILD,
    GUILD_ECONOMIES,
    LABYRINTH_GUILD,
    MERCURIUS_GUILD,
    SAREN_GUILD,
    STANDARD_GUILD,
    TWINKLE_GUILD,
    GuildEconomy,
    MacroEconomyProfile,
    RegionalShopSpec,
    battle_gold_reward,
    build_macro_outcome_specs,
    build_regional_shelf_model,
    calibrate_economy_from_replays,
    event_pool_for_area,
    guild_economy_for,
    macro_extra_collections,
    macro_total_collections,
    regional_shelf_models_for_areas,
)
from labyrinth_nn.planning.route_dp import (
    BlockType as B,
    MapNode,
    NodeOutcomeSpec,
    _OfficialOutcome,
    build_route_graph,
    node_score_counts,
    solve_route_dp,
)
from labyrinth_nn.planning.scoring import DEFAULT_SETTINGS as SS, ScoreCounts, compute_final_score
from labyrinth_nn.planning.shop_dp import ShopDiscountModel, ShopItem, ShopItemKind, gold_to_pts_curve


def make_node(
    block_id: int,
    kind: int = B.START,
    edges: tuple[int, ...] = (),
    *,
    area: int = 1,
    col: int | None = None,
    last: bool = False,
    quest: int | None = None,
) -> MapNode:
    return MapNode(block_id, area, block_id if col is None else col, 0, kind, quest, edges, last)


class GuildEconomyTests(unittest.TestCase):
    def test_builtin_guilds_and_lookup(self):
        self.assertEqual(
            set(GUILD_ECONOMIES),
            {
                "standard", "gourmet", "twinkle", "saren", "nightmare", "labyrinth",
                "carmina", "diabolos", "elizabeth", "mercurius", "twilight",
            },
        )
        self.assertEqual(STANDARD_GUILD, GuildEconomy(0, "standard", "标准公会"))
        self.assertEqual((STANDARD_GUILD.total_starting_units, STANDARD_GUILD.total_starting_relics, STANDARD_GUILD.total_starting_gold), (3, 2, 2000))
        # Saren Orphanage gets -10% directly from starting with relic 40003, NOT via extra_shop_discount_pct!
        self.assertEqual(SAREN_GUILD.guild_id, 3)
        self.assertEqual(SAREN_GUILD.extra_shop_discount_pct, 0)
        self.assertEqual(SAREN_GUILD.starting_relic_ids, (40003, 50003))
        self.assertEqual((SAREN_GUILD.total_starting_units, SAREN_GUILD.total_starting_relics, SAREN_GUILD.total_starting_gold), (3, 2, 2000))
        # Labyrinth starts with 3+1=4 units (including Labirista 106801) and 2+1=3 relics (40005, 50005 + random 1*).
        self.assertEqual((LABYRINTH_GUILD.guild_id, LABYRINTH_GUILD.starting_units, LABYRINTH_GUILD.starting_relics), (5, 1, 1))
        self.assertEqual(LABYRINTH_GUILD.starting_unit_ids, (106801,))
        self.assertEqual(LABYRINTH_GUILD.starting_relic_ids, (40005, 50005))
        self.assertEqual((LABYRINTH_GUILD.total_starting_units, LABYRINTH_GUILD.total_starting_relics, LABYRINTH_GUILD.total_starting_gold), (4, 3, 2000))
        # Mercurius starts with 2000+3000=5000 gold, 0.70x income, (40009, 50009).
        self.assertEqual(
            (MERCURIUS_GUILD.guild_id, MERCURIUS_GUILD.starting_gold, MERCURIUS_GUILD.gold_income_multiplier),
            (9, 3000, 0.70),
        )
        self.assertEqual(MERCURIUS_GUILD.starting_relic_ids, (40009, 50009))
        self.assertEqual((MERCURIUS_GUILD.total_starting_units, MERCURIUS_GUILD.total_starting_relics, MERCURIUS_GUILD.total_starting_gold), (3, 2, 5000))
        # Twinkle starts with (40002, 50002) -> non-boss revive charge; Gourmet starts with (40001, 50001).
        self.assertEqual(TWINKLE_GUILD.starting_relic_ids, (40002, 50002))
        self.assertEqual(GOURMET_GUILD.starting_relic_ids, (40001, 50001))

        # Lookup by object, id, key, case-insensitive key, Chinese name, numeric string, None, and unknown fallback.
        for query, expected in (
            (None, STANDARD_GUILD),
            (STANDARD_GUILD, STANDARD_GUILD),
            (SAREN_GUILD, SAREN_GUILD),
            (0, STANDARD_GUILD),
            (1, GOURMET_GUILD),
            (2, TWINKLE_GUILD),
            (3, SAREN_GUILD),
            (5, LABYRINTH_GUILD),
            (9, MERCURIUS_GUILD),
            ("saren", SAREN_GUILD),
            ("  SAREN  ", SAREN_GUILD),
            ("咲恋救济院", SAREN_GUILD),
            ("破晓之星", TWINKLE_GUILD),
            ("拉比林斯", LABYRINTH_GUILD),
            ("墨丘利财团", MERCURIUS_GUILD),
            ("9", MERCURIUS_GUILD),
            (999, STANDARD_GUILD),
            ("unknown-guild", STANDARD_GUILD),
            ("", STANDARD_GUILD),
        ):
            self.assertEqual(guild_economy_for(query), expected)

        # Verify opening_resources respects enhance nodes #11 (+1000g) and #31 (extra 5000x guild relic).
        lab_full = MacroEconomyProfile(guild=LABYRINTH_GUILD)
        self.assertEqual(lab_full.opening_resources(), (4, 3, 2000, (106801,), (40005, 50005)))
        lab_no_11_31 = MacroEconomyProfile(guild=LABYRINTH_GUILD, has_enhance_node_11=False, has_enhance_node_31=False)
        self.assertEqual(lab_no_11_31.opening_resources(), (4, 1, 1000, (106801,), (40005,)))

        # Verify per-area event pools match master_cn.db / UnknownEventPool.kt.
        self.assertEqual(AREA_EVENT_POOLS[1], (1101, 1102, 1103, 1104, 1105))
        self.assertEqual(AREA_EVENT_POOLS[2], (1101, 1102, 1103, 1104, 1107, 1108, 1109))
        self.assertEqual(AREA_EVENT_POOLS[3], (1107, 1108, 1110, 1111, 1112, 1113))
        self.assertEqual(AREA_EVENT_POOLS[4], (1110, 1111, 1112, 1314, 1315, 1316, 1117))
        self.assertEqual(AREA_EVENT_POOLS[5], (1314, 1315, 1316, 1117))
        self.assertEqual(event_pool_for_area(0), AREA_EVENT_POOLS[1])
        self.assertEqual(event_pool_for_area(6), AREA_EVENT_POOLS[5])

        custom = GuildEconomy(42, "custom", "自定义", extra_shop_discount_pct=5)
        self.assertIs(guild_economy_for(custom), custom)

    def test_guild_validation(self):
        with self.assertRaises(ValueError):
            GuildEconomy(-1, "bad", "bad")
        with self.assertRaises(ValueError):
            GuildEconomy(1, "", "bad")
        with self.assertRaises(ValueError):
            GuildEconomy(1, "bad", "bad", extra_shop_discount_pct=-1)
        with self.assertRaises(ValueError):
            GuildEconomy(1, "bad", "bad", starting_gold=-10)
        with self.assertRaises(ValueError):
            GuildEconomy(1, "bad", "bad", gold_income_multiplier=-0.1)
        with self.assertRaises(ValueError):
            GuildEconomy(1, "bad", "bad", gold_income_multiplier=float("nan"))
        with self.assertRaises(TypeError):
            guild_economy_for(True)  # type: ignore[arg-type]


class RegionalShopTests(unittest.TestCase):
    def test_default_specs_and_validation(self):
        self.assertEqual(sorted(DEFAULT_REGIONAL_SHOP_SPECS), [2, 3, 4, 5])
        self.assertEqual(DEFAULT_REGIONAL_SHOP_SPECS[2].relic_star_probs, (0.58, 0.36, 0.06))
        self.assertEqual(DEFAULT_REGIONAL_SHOP_SPECS[3].relic_star_probs, (0.58, 0.36, 0.06))
        a4 = DEFAULT_REGIONAL_SHOP_SPECS[4]
        self.assertEqual((a4.relic_slots, a4.random_imprint_slots, a4.choice_imprint_slots), (1, 2, 1))
        self.assertEqual((a4.relic_star_probs, a4.fixed_relic_slots, a4.fixed_relic_kind), ((0.0, 0.0, 1.0), 5, "RELIC_4STAR"))
        a5 = DEFAULT_REGIONAL_SHOP_SPECS[5]
        self.assertEqual((a5.relic_slots, a5.random_imprint_slots, a5.choice_imprint_slots), (3, 2, 1))
        self.assertEqual(a5.relic_star_probs, (0.49, 0.44, 0.07))

        # Validation: relic_slots > 0 requires probs summing to 1.
        with self.assertRaises(ValueError):
            RegionalShopSpec(2, 3, 3, 0, (0.5, 0.5, 0.5))
        with self.assertRaises(ValueError):
            RegionalShopSpec(2, 1, 2, 0, (0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            RegionalShopSpec(2, 1, 2, 0, (-0.1, 0.6, 0.5))
        with self.assertRaises(ValueError):
            RegionalShopSpec(0, 1, 0, 0, (1.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            RegionalShopSpec(2, 1, 0, 0, (1.0, 0.0, 0.0), fixed_relic_kind="NOT_A_KIND")

        # relic_slots == 0 allows zero probs.
        zero_spec = RegionalShopSpec(2, 0, 2, 1, (0.0, 0.0, 0.0))
        model = build_regional_shelf_model(zero_spec)
        self.assertEqual(len(model.shelves), 1)
        self.assertEqual(model.shelves[0][0], 1.0)
        self.assertEqual(len(model.shelves[0][1]), 3)

    def test_exact_multinomial_shelf_models(self):
        for area in (2, 3, 5):
            spec = DEFAULT_REGIONAL_SHOP_SPECS[area]
            model = build_regional_shelf_model(spec)
            # C(3 + 3 - 1, 2) = 10 distinct (n1, n2, n3) shelves.
            self.assertEqual(len(model.shelves), 10)
            self.assertAlmostEqual(math.fsum(p for p, _ in model.shelves), 1.0, places=14)

            expected_slots = spec.relic_slots + spec.random_imprint_slots + spec.choice_imprint_slots
            e1 = e2 = e3 = 0.0
            for prob, shelf in model.shelves:
                self.assertEqual(len(shelf), expected_slots)
                n1 = sum(it.kind == ShopItemKind.RELIC_1STAR for it in shelf)
                n2 = sum(it.kind == ShopItemKind.RELIC_2STAR for it in shelf)
                n3 = sum(it.kind == ShopItemKind.RELIC_3STAR for it in shelf)
                n_rand = sum(it.kind == ShopItemKind.RANDOM_IMPRINT for it in shelf)
                n_choice = sum(it.kind == ShopItemKind.CHOICE_IMPRINT for it in shelf)
                self.assertEqual(n1 + n2 + n3, spec.relic_slots)
                self.assertEqual(n_rand, spec.random_imprint_slots)
                self.assertEqual(n_choice, spec.choice_imprint_slots)
                p1, p2, p3 = spec.relic_star_probs
                exact = (
                    math.factorial(3)
                    // (math.factorial(n1) * math.factorial(n2) * math.factorial(n3))
                    * (p1 ** n1)
                    * (p2 ** n2)
                    * (p3 ** n3)
                )
                self.assertAlmostEqual(prob, exact, places=13)
                e1 += prob * n1
                e2 += prob * n2
                e3 += prob * n3

            self.assertAlmostEqual(e1, 3 * spec.relic_star_probs[0], places=12)
            self.assertAlmostEqual(e2, 3 * spec.relic_star_probs[1], places=12)
            self.assertAlmostEqual(e3, 3 * spec.relic_star_probs[2], places=12)

        # Area 5 excluding choice imprint.
        a5_no_choice = build_regional_shelf_model(DEFAULT_REGIONAL_SHOP_SPECS[5], include_choice_imprint=False)
        self.assertEqual(len(a5_no_choice.shelves), 10)
        for _, shelf in a5_no_choice.shelves:
            self.assertEqual(len(shelf), 5)
            self.assertEqual(sum(it.kind == ShopItemKind.CHOICE_IMPRINT for it in shelf), 0)

        # Area 4 deterministic 3* + imprints, with and without fixed 4* relics.
        a4_no_fixed = build_regional_shelf_model(DEFAULT_REGIONAL_SHOP_SPECS[4], include_fixed_relics=False)
        self.assertEqual(len(a4_no_fixed.shelves), 1)
        self.assertEqual(a4_no_fixed.shelves[0][0], 1.0)
        self.assertEqual(
            [it.kind for it in a4_no_fixed.shelves[0][1]],
            [
                ShopItemKind.RELIC_3STAR,
                ShopItemKind.RANDOM_IMPRINT,
                ShopItemKind.RANDOM_IMPRINT,
                ShopItemKind.CHOICE_IMPRINT,
            ],
        )

        a4_with_fixed = build_regional_shelf_model(DEFAULT_REGIONAL_SHOP_SPECS[4], include_fixed_relics=True)
        self.assertEqual(len(a4_with_fixed.shelves), 1)
        fixed_items = [it for it in a4_with_fixed.shelves[0][1] if it.kind == ShopItemKind.RELIC_4STAR]
        self.assertEqual(len(fixed_items), 5)
        if hasattr(fixed_items[0], "fixed_slot_id"):
            self.assertEqual([it.fixed_slot_id for it in fixed_items], [0, 1, 2, 3, 4])

    def test_fixed_slot_id_graceful_detection_both_paths(self):
        @dataclass(frozen=True)
        class FixedAwareShopItem:
            kind: ShopItemKind | str
            fixed_slot_id: int | None = None

            def __post_init__(self):
                object.__setattr__(self, "kind", ShopItemKind(self.kind))

        with mock.patch.object(shop_dp, "ShopItem", FixedAwareShopItem):
            model = build_regional_shelf_model(DEFAULT_REGIONAL_SHOP_SPECS[4], include_fixed_relics=True)
            fixed = [it for it in model.shelves[0][1] if it.kind == ShopItemKind.RELIC_4STAR]
            self.assertEqual([it.fixed_slot_id for it in fixed], [0, 1, 2, 3, 4])

    def test_regional_shelf_models_for_areas_and_shop_dp_compat(self):
        models = regional_shelf_models_for_areas([2, 3, 4, 5])
        self.assertEqual(len(models), 4)
        self.assertEqual([len(m.shelves) for m in models], [10, 10, 1, 10])
        # Verify built shelf model works directly with shop_dp.gold_to_pts_curve.
        pts = gold_to_pts_curve(
            3000,
            1,
            SS,
            5,
            discount_model=DEFAULT_MACRO_ECONOMY.shop_discount_model(),
            shelf_model=models[0],
        )
        self.assertGreater(pts, 400.0)
        self.assertEqual(regional_shelf_models_for_areas(()), ())


class BattleGoldAndProfileTests(unittest.TestCase):
    def test_battle_gold_reward_formulas(self):
        # Normal: (rem * 10) * 1.5
        self.assertEqual(battle_gold_reward(B.NORMAL_BATTLE, area=1, rem_sec=62.0), 930)
        self.assertEqual(battle_gold_reward(B.NORMAL_BATTLE, area=1, rem_sec=62.0, has_enhance_node_41=False), 620)
        self.assertEqual(battle_gold_reward(B.NORMAL_BATTLE, area=1, rem_sec=-5.0), 0)

        # EX: (rem * 10 + 300) * 1.5
        self.assertEqual(battle_gold_reward(B.EX_BATTLE, area=2, rem_sec=50.0), 1200)
        self.assertEqual(battle_gold_reward(B.EX_BATTLE, area=2, rem_sec=0.0), 450)
        self.assertEqual(battle_gold_reward(B.EX_BATTLE, area=2, rem_sec=50.0, has_enhance_node_41=False), 800)

        # Mid boss (area < final_area): team bonus (2300, 1400, 0) clamped to [1, 3].
        self.assertEqual(battle_gold_reward(B.BOSS, area=3, final_area=5, rem_sec=42.0, boss_teams_used=1), 4080)
        self.assertEqual(battle_gold_reward(B.BOSS, area=3, final_area=5, rem_sec=42.0, boss_teams_used=0), 4080)
        self.assertEqual(battle_gold_reward(B.BOSS, area=3, final_area=5, rem_sec=42.0, boss_teams_used=2), 2730)
        self.assertEqual(battle_gold_reward(B.BOSS, area=3, final_area=5, rem_sec=42.0, boss_teams_used=3), 630)
        self.assertEqual(battle_gold_reward(B.BOSS, area=3, final_area=5, rem_sec=42.0, boss_teams_used=5), 630)

        # Mercurius guild (0.70x) — verify exact rational arithmetic avoids float drift.
        # In IEEE-754 float, 70 * (1.5 * 0.70) = 73.49999999999999 (rounds to 73),
        # whereas exact rational 70 * (3/2) * (7/10) = 147/2 = 73.5 (rounds-to-even -> 74).
        self.assertEqual(
            battle_gold_reward(B.NORMAL_BATTLE, area=1, rem_sec=7.0, has_enhance_node_41=True, guild=MERCURIUS_GUILD),
            74,
        )
        self.assertEqual(
            battle_gold_reward(B.NORMAL_BATTLE, area=1, rem_sec=5.0, has_enhance_node_41=True, guild=MERCURIUS_GUILD),
            52,
        )
        self.assertEqual(
            battle_gold_reward(B.BOSS, area=3, final_area=5, rem_sec=42.0, guild=MERCURIUS_GUILD, boss_teams_used=1),
            2856,
        )
        self.assertEqual(
            battle_gold_reward(B.EX_BATTLE, area=4, rem_sec=50.0, has_enhance_node_41=False, guild=MERCURIUS_GUILD),
            560,
        )

        # Final boss & non-battles yield 0 gold.
        self.assertEqual(battle_gold_reward(B.BOSS, area=5, final_area=5, rem_sec=80.0), 0)
        self.assertEqual(battle_gold_reward(B.BOSS, area=6, final_area=5, rem_sec=80.0), 0)
        for non_battle in (B.START, B.LINK, B.EVENT, B.RELIC, B.SHOP, B.CLEAR, B.UNKNOWN):
            self.assertEqual(battle_gold_reward(non_battle, area=2, rem_sec=90.0), 0)

    def test_profile_hashable_inflows_and_helpers(self):
        p = DEFAULT_MACRO_ECONOMY
        self.assertEqual(hash(p), hash(MacroEconomyProfile()))
        self.assertEqual(p.area_gold_inflow_prior, DEFAULT_AREA_GOLD_INFLOW_PRIOR)
        self.assertEqual([p.expected_area_gold_inflow(a) for a in range(1, 6)], [2200, 3200, 5600, 4400, 4600])
        self.assertEqual(p.expected_area_gold_inflow(6), 0)

        no_41 = replace(p, has_enhance_node_41=False)
        for a in range(1, 6):
            self.assertEqual(no_41.expected_area_gold_inflow(a), int(round(p.expected_area_gold_inflow(a) / 1.5)))

        merc = replace(p, guild=MERCURIUS_GUILD)
        for a in range(1, 6):
            self.assertEqual(merc.expected_area_gold_inflow(a), int(round(p.expected_area_gold_inflow(a) * 0.70)))

        saren = replace(p, guild="saren")
        self.assertEqual(saren.guild, SAREN_GUILD)
        # Saren receives 25% (#21) + 10% (40003) = 35% without stacking extra_discount_pct!
        self.assertEqual(saren.shop_discount_model(), ShopDiscountModel(True, True, 0))
        self.assertEqual(saren.shop_discount_model(has_relic_40003=True), ShopDiscountModel(True, True, 0))
        self.assertEqual(saren.shop_discount_model().discount_pct, 35)

        # shop_spec_for_area exact match and area clamping fallback.
        self.assertEqual(p.shop_spec_for_area(4), DEFAULT_REGIONAL_SHOP_SPECS[4])
        fallback_a1 = p.shop_spec_for_area(1)
        self.assertEqual((fallback_a1.area, fallback_a1.relic_star_probs), (1, (0.58, 0.36, 0.06)))
        fallback_a6 = p.shop_spec_for_area(6)
        self.assertEqual((fallback_a6.area, fallback_a6.relic_star_probs), (6, (0.49, 0.44, 0.07)))

        # Dict inputs normalize to hashable sorted tuples.
        from_dicts = MacroEconomyProfile(
            regional_shop_specs=DEFAULT_REGIONAL_SHOP_SPECS,  # type: ignore[arg-type]
            area_gold_inflow_prior={2: 3000, 1: 2000},  # type: ignore[arg-type]
        )
        self.assertIsInstance(hash(from_dicts), int)
        self.assertEqual(from_dicts.area_gold_inflow_prior, ((1, 2000), (2, 3000)))


class CollectionsAndOutcomeSpecsTests(unittest.TestCase):
    def test_total_and_extra_collections_identity(self):
        cases = (
            (make_node(1, B.START, area=1), (0, 0), (0, 0)),
            (make_node(2, B.LINK, area=1), (3, 0), (2, 0)),
            (make_node(3, B.RELIC, area=1), (0, 1), (0, 0)),
            (make_node(4, B.NORMAL_BATTLE, area=1), (1, 0), (1, 0)),
            (make_node(5, B.EX_BATTLE, area=2), (1, 1), (1, 1)),
            (make_node(6, B.BOSS, area=3), (2, 1), (2, 1)),
            (make_node(7, B.BOSS, area=5), (0, 0), (0, 0)),
            (make_node(8, B.SHOP, area=4), (0, 0), (0, 0)),
            (make_node(9, B.EVENT, area=4), (0, 0), (0, 0)),
            (make_node(10, B.CLEAR, area=5), (0, 0), (0, 0)),
        )
        for nd, exp_total, exp_extra in cases:
            total = macro_total_collections(nd)
            extra = macro_extra_collections(nd)
            structural = node_score_counts(nd, False)
            self.assertEqual(total, exp_total, msg=f"total mismatch on {nd.block_type}")
            self.assertEqual(extra, exp_extra, msg=f"extra mismatch on {nd.block_type}")
            self.assertEqual((structural.units + extra[0], structural.relics + extra[1]), total)

    def test_build_macro_outcome_specs_exact_scores_gold_and_route_dp(self):
        # Fork comparing LINK (+3u -> 800 pts) vs RELIC (+1r -> 600 pts), then battles + mid/final bosses.
        nodes = [
            make_node(1, B.START, (2, 3), area=1, col=1),
            make_node(2, B.LINK, (4,), area=1, col=2),
            make_node(3, B.RELIC, (4,), area=1, col=2),
            make_node(4, B.NORMAL_BATTLE, (5,), area=1, col=3),
            make_node(5, B.EX_BATTLE, (6,), area=3, col=1),
            make_node(6, B.BOSS, (7,), area=3, col=2, last=True),
            make_node(7, B.BOSS, (), area=5, col=1, last=True),
        ]
        specs = build_macro_outcome_specs(nodes, SS, profile=DEFAULT_MACRO_ECONOMY)
        self.assertTrue(all(isinstance(s, _OfficialOutcome) and isinstance(s, NodeOutcomeSpec) for s in specs.values()))

        # Direct score checks at Difficulty 5 (rate = 200 -> 2x base).
        # Macro mode aligns with Desktop RouteDp.kt: START yields 0 pts (not counted in blocks_cleared).
        self.assertEqual(specs[1].direct_pts_buckets, 0)     # START excluded in macro mode
        self.assertEqual(specs[2].direct_pts_buckets, 800)   # block 100 + 3*unit(100)
        self.assertEqual(specs[3].direct_pts_buckets, 600)   # block 100 + 1*relic(200)
        self.assertEqual(specs[4].direct_pts_buckets, 1600)  # area 1 end (500) + block 100 + normal 100 + 1u(100)
        self.assertEqual(specs[5].direct_pts_buckets, 2800)  # block 100 + ex 1000 + 1u(100) + 1r(200)
        self.assertEqual(specs[6].direct_pts_buckets, 5000)  # area 3 end (500) + block 100 + boss 1500 + 2u(200) + 1r(200)
        self.assertEqual(specs[7].direct_pts_buckets, 4200)  # area 5 end (500) + block 100 + boss 1500

        # Timing & gold checks.
        self.assertEqual((specs[4].expected_time_sec, specs[4].fail_time_sec, specs[4].gold_delta), (28.0, 90.0, 930))
        self.assertEqual((specs[5].expected_time_sec, specs[5].fail_time_sec, specs[5].gold_delta), (40.0, 90.0, 1200))
        self.assertEqual((specs[6].expected_time_sec, specs[6].fail_time_sec, specs[6].gold_delta), (48.0, 90.0, 4080))
        self.assertEqual((specs[7].expected_time_sec, specs[7].fail_time_sec, specs[7].gold_delta), (65.0, 90.0, 0))
        self.assertEqual((specs[2].expected_time_sec, specs[2].fail_time_sec, specs[2].gold_delta), (1.0, None, 0))

        # Route DP picks LINK (800) over RELIC (600) and matches official compute_final_score (excluding START).
        result = solve_route_dp(nodes, SS, 5, specs)
        self.assertEqual([n.block_id for n in result.best_route], [1, 2, 4, 5, 6, 7])
        expected_counts = ScoreCounts(
            areas_cleared=(1, 3, 5),
            blocks_cleared=(1, 1, 3, 3, 5),
            units=3 + 1 + 1 + 2,
            relics=1 + 1,
            normal_wins=1,
            ex_wins=1,
            boss_wins=2,
        )
        self.assertEqual(result.expected_score, compute_final_score(SS, 5, expected_counts))

        # Opt-in count_start_block=True still counts START as 200 pts when requested.
        with_start = build_macro_outcome_specs(
            nodes, SS, profile=replace(DEFAULT_MACRO_ECONOMY, count_start_block=True)
        )
        self.assertEqual(with_start[1].direct_pts_buckets, 200)

    def test_fractional_settlement_and_overrides(self):
        fractional = ScoreSettings(
            area_clear_pts={1: 0},
            block_pts={1: 1},
            unit_pts=0,
            relic_pts=0,
            normal_pts=0,
            ex_pts=0,
            boss_pts=0,
            score_rates={1: 125},
        )
        nodes = [make_node(i, B.EVENT, (i + 1,) if i < 4 else (), area=1) for i in range(1, 5)]
        specs = build_macro_outcome_specs(nodes, fractional, difficulty=1)
        self.assertTrue(all(s.remainder == 25 for s in specs.values()))
        result = solve_route_dp(nodes, fractional, 1, specs)
        self.assertEqual(result.score_distribution, {5: 1.0})

        # Verify overrides: rem_secs, elapsed_secs, fail_secs, boss_teams, win_probs, only_ids.
        battle_nodes = [
            make_node(1, B.NORMAL_BATTLE, (2,), area=1),
            make_node(2, B.BOSS, (), area=3, last=True),
        ]
        graph = build_route_graph(battle_nodes)
        specs = build_macro_outcome_specs(
            graph,
            SS,
            win_probs={1: 0.9, 2: 0.8},
            rem_secs={1: 70.0},
            elapsed_secs={2: 50.0},
            fail_secs={1: 75.0},
            boss_teams={2: 2},
            only_ids=[1, 2],
        )
        self.assertEqual((specs[1].win_prob, specs[1].expected_time_sec, specs[1].fail_time_sec), (0.9, 20.0, 75.0))
        self.assertEqual(specs[1].gold_delta, battle_gold_reward(B.NORMAL_BATTLE, area=1, rem_sec=70.0))
        self.assertEqual((specs[2].win_prob, specs[2].expected_time_sec, specs[2].fail_time_sec), (0.8, 50.0, 90.0))
        self.assertEqual(
            specs[2].gold_delta,
            battle_gold_reward(B.BOSS, area=3, final_area=5, rem_sec=40.0, boss_teams_used=2),
        )


class CalibrationTests(unittest.TestCase):
    def test_empty_and_unobserved_calibration_falls_back(self):
        self.assertEqual(calibrate_economy_from_replays([]), DEFAULT_MACRO_ECONOMY)
        ep = MapReplayEpisode((make_node(1, B.START, area=1),))
        self.assertEqual(calibrate_economy_from_replays([ep]), DEFAULT_MACRO_ECONOMY)

    def test_calibrates_timings_and_regional_shop_probs(self):
        nodes = (
            make_node(1, B.NORMAL_BATTLE, (2,), area=1, quest=101),
            make_node(2, B.EX_BATTLE, (3,), area=2, quest=102),
            make_node(3, B.SHOP, (4,), area=2),
            make_node(4, B.BOSS, (5,), area=3, quest=103),
            make_node(5, B.BOSS, (), area=5, quest=105),
        )
        ep1 = MapReplayEpisode(
            nodes,
            node_data={
                1: NodeReplayData(battle_results=(BattleObservation(0, 20.0),)),
                2: NodeReplayData(battle_results=(BattleObservation(2, 82.0), BattleObservation(0, 34.0))),
                3: NodeReplayData(
                    shop_shelves=(
                        (
                            ShopItem("RELIC_1STAR"),
                            ShopItem("RELIC_1STAR"),
                            ShopItem("RELIC_2STAR"),
                            ShopItem("RANDOM_IMPRINT"),
                        ),
                        (
                            ShopItem("RELIC_2STAR"),
                            ShopItem("RELIC_3STAR"),
                            ShopItem("RELIC_4STAR"),  # ignored by 1-3* calibration
                            ShopItem("CHOICE_IMPRINT"),
                        ),
                    )
                ),
                4: NodeReplayData(battle_results=(BattleObservation(0, 44.0),)),
            },
            battle_samples=(
                BattleSample(
                    sample_id="s1",
                    round_id="r1",
                    source="live",
                    db_version="",
                    quest_id=105,
                    canonical_wave_sig="w",
                    bucket="BOSS",
                    area=5,
                    difficulty=5,
                    guild_id=0,
                    team_unit_ids=[],
                    owned_unit_ids=[],
                    owned_unit_count=0,
                    owned_role_counts=[0] * 8,
                    owned_talent_counts=[0] * 5,
                    relic_ids=[],
                    mark_stacks=[0] * 5,
                    alpha_rupee=0,
                    outcome_counts=[1, 1, 0],
                    runs=[
                        SingleRunResult(1, 0, 0, 3600, 90, 60.0, 0.33, 100, 1.0),
                        SingleRunResult(2, 2, 1, 5400, 90, 90.0, 0.0, 80, 0.8),
                    ],
                ),
            ),
        )
        ep2 = MapReplayEpisode(
            nodes,
            node_data={
                1: NodeReplayData(battle_results=(BattleObservation(0, 30.0),)),
            },
        )
        calibrated = calibrate_economy_from_replays([ep1, ep2], DEFAULT_MACRO_ECONOMY)
        self.assertAlmostEqual(calibrated.normal_elapsed_sec, 25.0)
        self.assertAlmostEqual(calibrated.ex_elapsed_sec, 34.0)
        self.assertAlmostEqual(calibrated.mid_boss_elapsed_sec, 44.0)
        self.assertAlmostEqual(calibrated.final_boss_elapsed_sec, 60.0)
        self.assertAlmostEqual(calibrated.fail_elapsed_sec, 86.0)

        # Area 2 observed 1*-3* counts: (2, 2, 1) -> (0.4, 0.4, 0.2). Unobserved Area 5 stays default.
        a2_probs = calibrated.shop_spec_for_area(2).relic_star_probs
        self.assertAlmostEqual(a2_probs[0], 0.4)
        self.assertAlmostEqual(a2_probs[1], 0.4)
        self.assertAlmostEqual(a2_probs[2], 0.2)
        self.assertEqual(calibrated.shop_spec_for_area(5), DEFAULT_REGIONAL_SHOP_SPECS[5])

        # With prior_weight > 0, blends smoothly toward base_profile.
        shrunk = calibrate_economy_from_replays([ep1, ep2], DEFAULT_MACRO_ECONOMY, prior_weight=2.0)
        self.assertAlmostEqual(shrunk.normal_elapsed_sec, (2.0 * 28.0 + 20.0 + 30.0) / 4.0)


if __name__ == "__main__":
    unittest.main()
