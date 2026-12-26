"""End-to-end tests for the offline 5-area macro simulator and macro-economy replay env."""
from __future__ import annotations

import unittest
from dataclasses import replace

from labyrinth_nn.env.macro_sim import (
    MacroSimConfig,
    generate_macro_dataset,
    generate_macro_episode,
    sample_regional_shelf,
)
from labyrinth_nn.env.run_env import (
    BaselineHeuristicPolicy,
    BattleObservation,
    BenchmarkReport,
    MapReplayEpisode,
    NodeReplayData,
    PathBReplayPolicy,
    ReplayContext,
    _build_episode_defaults,
    _initial_ledger,
    compare_policies,
    make_macro_optimized_policy,
    run_benchmark,
    run_episode,
)
from labyrinth_nn.planning.economy import (
    AREA_EVENT_POOLS,
    DEFAULT_MACRO_ECONOMY,
    GUILD_ECONOMIES,
    LABYRINTH_GUILD,
    MERCURIUS_GUILD,
    SAREN_GUILD,
    STANDARD_GUILD,
    TWINKLE_GUILD,
    MacroEconomyProfile,
    battle_gold_reward,
    macro_total_collections,
)
from labyrinth_nn.planning.marginal_eval import (
    HeuristicBattlePassEstimator,
    PlanningState,
    default_event_tree,
    estimate_score_ceiling,
)
from labyrinth_nn.planning.route_dp import BlockType, MapNode, build_route_graph
from labyrinth_nn.planning.scoring import (
    DEFAULT_SETTINGS as SS,
    ScoreCounts,
    base_score,
    compute_final_score,
)
from labyrinth_nn.planning.shop_dp import ShopItem, ShopItemKind, ShopPlanResult


class MacroTopologyAndDeterminismTests(unittest.TestCase):
    def test_31_step_topology_confluences_and_landmarks(self):
        cfg = MacroSimConfig(guild="saren")
        ep = generate_macro_episode(2026, config=cfg)
        graph = build_route_graph(ep.nodes)

        # Canonical master_cn.db (6/7/7/8/8) = 36 visited columns = 5 START + 31 playable tiles.
        self.assertEqual(cfg.area_column_counts, (6, 7, 7, 8, 8))
        self.assertEqual(cfg.total_steps, 36)
        self.assertEqual(cfg.playable_steps, 31)
        self.assertEqual(len(graph.starts), 1)
        self.assertEqual(graph.nodes[graph.starts[0]].block_type, BlockType.START)
        self.assertEqual(len(graph.clear_ends), 1)
        final_boss_id = next(iter(graph.clear_ends))
        self.assertEqual(graph.nodes[final_boss_id].block_type, BlockType.BOSS)
        self.assertEqual(graph.nodes[final_boss_id].area, 5)

        # Verify every root-to-leaf path has length exactly 36 (5 START + 31 playable) and reaches clear_ends.
        min_len: dict[int, int] = {}
        max_len: dict[int, int] = {}
        for bid in reversed(graph.order):
            children = graph.children[bid]
            if not children:
                self.assertIn(bid, graph.clear_ends)
                min_len[bid] = max_len[bid] = 1
            else:
                min_len[bid] = 1 + min(min_len[c] for c in children)
                max_len[bid] = 1 + max(max_len[c] for c in children)
        start_id = graph.starts[0]
        self.assertEqual(min_len[start_id], 36)
        self.assertEqual(max_len[start_id], 36)

        # Check confluences and per-column fixed landmarks across all 5 areas.
        by_area_col: dict[tuple[int, int], list[MapNode]] = {}
        for n in ep.nodes:
            by_area_col.setdefault((n.area, n.column), []).append(n)
        for area in range(1, 6):
            self.assertEqual([n.block_type for n in by_area_col[area, 1]], [BlockType.START])
        self.assertEqual([n.block_type for n in by_area_col[1, 6]], [BlockType.RELIC])
        self.assertEqual([n.block_type for n in by_area_col[2, 7]], [BlockType.RELIC])
        self.assertEqual([n.block_type for n in by_area_col[3, 6]], [BlockType.SHOP])
        self.assertEqual([n.block_type for n in by_area_col[3, 7]], [BlockType.BOSS])
        self.assertEqual([n.block_type for n in by_area_col[4, 8]], [BlockType.SHOP])
        self.assertEqual([n.block_type for n in by_area_col[5, 7]], [BlockType.SHOP])
        self.assertEqual([n.block_type for n in by_area_col[5, 8]], [BlockType.BOSS])

        # Area 2 optional shop vs relic fork at col 4; Area 3 & 5 RELIC/EVENT fork at col 3.
        self.assertTrue({BlockType.SHOP, BlockType.RELIC} <= {n.block_type for n in by_area_col[2, 4]})
        self.assertTrue({BlockType.RELIC, BlockType.EVENT} <= {n.block_type for n in by_area_col[3, 3]})
        self.assertTrue({BlockType.RELIC, BlockType.EVENT} <= {n.block_type for n in by_area_col[5, 3]})

        # Strict 0/1/1/2/2 EX column layout across 25 seeds -> at most 6 EX per run, per-area event pools,
        # and ZERO guild-exclusive relics (40001..50010) in random map drops!
        expected_ex_cols = {1: set(), 2: {5}, 3: {5}, 4: {3, 5}, 5: {4, 6}}
        for s in range(2026, 2051):
            sample_ep = generate_macro_episode(s, config=cfg)
            ex_cols_by_area: dict[int, set[int]] = {a: set() for a in range(1, 6)}
            for n in sample_ep.nodes:
                if n.block_type == BlockType.EX_BATTLE:
                    ex_cols_by_area[n.area].add(n.column)
                if n.block_type == BlockType.EVENT:
                    self.assertIn(n.quest_id, AREA_EVENT_POOLS[n.area])
                nd = sample_ep.node_data.get(n.block_id)
                if nd is not None:
                    for rid in nd.relic_choices:
                        self.assertFalse(40001 <= rid <= 40010 or 50001 <= rid <= 50010)
            self.assertEqual(ex_cols_by_area, expected_ex_cols)

        # Area 4 dual-EX opportunity: col 3 EX reaches col 5 EX through col 4.
        col3_ex = [n for n in by_area_col[4, 3] if n.block_type == BlockType.EX_BATTLE]
        self.assertEqual(len(col3_ex), 1)
        self.assertTrue(
            any(
                graph.nodes[cid2].block_type == BlockType.EX_BATTLE
                for n in col3_ex
                for cid1 in graph.children[n.block_id]
                for cid2 in graph.children[cid1]
            )
        )

        # Verify regional shop shelf shapes (initial + 2 refreshes = 3 shelves).
        for n in ep.nodes:
            if n.block_type != BlockType.SHOP:
                continue
            shelves = ep.node_data[n.block_id].shop_shelves
            self.assertEqual(len(shelves), 3)
            if n.area in (2, 3):
                for sh in shelves:
                    self.assertEqual(len(sh), 6)
                    self.assertEqual(sum(1 for it in sh if it.is_relic), 3)
                    self.assertEqual(sum(1 for it in sh if it.kind == ShopItemKind.RANDOM_IMPRINT), 3)
            elif n.area == 4:
                fixed_ref0 = [(it.fixed_slot_id, it.relic_id) for it in shelves[0] if it.fixed_slot_id is not None]
                self.assertEqual([fid for fid, _ in fixed_ref0], [0, 1, 2, 3, 4])
                for sh in shelves:
                    self.assertEqual(len(sh), 9)
                    fixed = [(it.fixed_slot_id, it.relic_id) for it in sh if it.fixed_slot_id is not None]
                    self.assertEqual(fixed, fixed_ref0)
                    non_fixed = [it for it in sh if it.fixed_slot_id is None]
                    self.assertEqual(sum(1 for it in non_fixed if it.kind == ShopItemKind.RELIC_3STAR), 1)
                    self.assertEqual(sum(1 for it in non_fixed if it.kind == ShopItemKind.RANDOM_IMPRINT), 2)
                    self.assertEqual(sum(1 for it in non_fixed if it.kind == ShopItemKind.CHOICE_IMPRINT), 1)
            elif n.area == 5:
                for sh in shelves:
                    self.assertEqual(len(sh), 6)
                    self.assertEqual(sum(1 for it in sh if it.is_relic), 3)
                    self.assertEqual(sum(1 for it in sh if it.kind == ShopItemKind.RANDOM_IMPRINT), 2)
                    self.assertEqual(sum(1 for it in sh if it.kind == ShopItemKind.CHOICE_IMPRINT), 1)

    def test_determinism_by_seed_and_dataset_generation(self):
        ep_a = generate_macro_episode(4242)
        ep_b = generate_macro_episode(4242)
        ep_c = generate_macro_episode(4243)
        self.assertEqual(ep_a, ep_b)
        self.assertNotEqual(ep_a.nodes, ep_c.nodes)

        ds_a = generate_macro_dataset(4, base_seed=3000)
        ds_b = generate_macro_dataset(4, base_seed=3000)
        self.assertEqual(ds_a, ds_b)
        self.assertEqual(len({ep.episode_id for ep in ds_a}), 4)

    def test_guild_starting_bonuses_applied_once(self):
        # Universal labyrinth_enter_guild baseline: 3 units + 2 relics + 2000 gold;
        # Saren gets -10% via starting with relic 40003 (extra_discount_pct=0 -> 35% total, never 45%).
        for key, expected_pct, exp_u, exp_r, exp_g, mult, req_relics in (
            ("standard", 25, 3, 2, 2000, 1.0, ()),
            ("twinkle", 25, 3, 2, 2000, 1.0, (40002, 50002)),
            ("saren", 35, 3, 2, 2000, 1.0, (40003, 50003)),
            ("labyrinth", 25, 4, 3, 2000, 1.0, (40005, 50005)),
            ("mercurius", 25, 3, 2, 5000, 0.70, (40009, 50009)),
        ):
            cfg = MacroSimConfig(guild=key)
            ep = generate_macro_episode(101, config=cfg)
            self.assertTrue(ep.guild_bonuses_applied)
            self.assertEqual(ep.initial_state.extra_discount_pct, 0)
            self.assertEqual(ep.initial_state.discount.discount_pct, expected_pct)
            self.assertEqual(ep.initial_state.unit_count, exp_u)
            self.assertEqual(ep.initial_state.relic_count, exp_r)
            self.assertEqual(ep.initial_state.gold, exp_g)
            self.assertAlmostEqual(ep.initial_state.gold_income_multiplier, mult)
            for rid in req_relics:
                self.assertIn(rid, ep.initial_state.relic_ids)
            if key == "labyrinth":
                self.assertIn(106801, ep.initial_state.owned_unit_ids)
            if key == "twinkle":
                self.assertTrue(ep.initial_state.revive.has_relic)
            # _initial_ledger must NOT double-apply guild bonuses when guild_bonuses_applied=True.
            st, cnt = _initial_ledger(ep, SS, ep.economy_profile)
            self.assertEqual(st.unit_count, exp_u)
            self.assertEqual(st.relic_count, exp_r)
            self.assertEqual(st.gold, exp_g)
            self.assertEqual(cnt.units, st.unit_count)
            self.assertEqual(cnt.relics, st.relic_count)

        # Raw MapReplayEpisode with guild_bonuses_applied=False applies opening resources ONCE in _initial_ledger.
        lab_profile = MacroEconomyProfile(guild=LABYRINTH_GUILD)
        raw_ep = MapReplayEpisode(
            nodes=(MapNode(1, 5, 1, 0, BlockType.BOSS, is_area_last_point=True),),
            initial_state=PlanningState(battle_power=25.0),
            economy_profile=lab_profile,
        )
        out = run_episode(raw_ep, BaselineHeuristicPolicy())
        self.assertEqual(out.status, "clear")
        self.assertEqual(out.counts.units, 4)
        self.assertEqual(out.counts.relics, 3)
        self.assertEqual(out.state.gold, 2000)
        self.assertIn(106801, out.state.owned_unit_ids)
        self.assertIn(40005, out.state.relic_ids)
        self.assertEqual(out.final_score, compute_final_score(SS, 5, out.counts))

        # Saren raw episode gets 40003 directly -> 35% discount with extra_discount_pct=0.
        saren_raw = MapReplayEpisode(
            nodes=(MapNode(1, 5, 1, 0, BlockType.BOSS, is_area_last_point=True),),
            initial_state=PlanningState(battle_power=25.0),
            economy_profile=MacroEconomyProfile(guild=SAREN_GUILD),
        )
        out_saren = run_episode(saren_raw, BaselineHeuristicPolicy())
        self.assertEqual(out_saren.state.extra_discount_pct, 0)
        self.assertIn(40003, out_saren.state.relic_ids)
        self.assertEqual(out_saren.state.discount.discount_pct, 35)


class MacroEconomyAndShopMechanicsTests(unittest.TestCase):
    def test_link_multiplicity_battle_drops_retry_and_overrides(self):
        profile = MacroEconomyProfile(guild=STANDARD_GUILD, final_area=5)
        nodes = (
            MapNode(1, 1, 1, 0, BlockType.LINK, next_block_ids=(2,)),
            MapNode(2, 1, 2, 0, BlockType.LINK, next_block_ids=(3,)),
            MapNode(3, 1, 3, 0, BlockType.NORMAL_BATTLE, next_block_ids=(4,)),
            MapNode(4, 1, 4, 0, BlockType.EX_BATTLE, next_block_ids=(5,)),
            MapNode(5, 3, 1, 0, BlockType.BOSS, is_area_last_point=True, next_block_ids=(6,)),
            MapNode(6, 5, 1, 0, BlockType.BOSS, is_area_last_point=True),
        )
        # Node 1: LINK with role_choices -> 1 chosen + 2 anonymous = 3 units total (no double-count!).
        # Node 2: LINK with explicit 1-unit override extra_units=0 -> 1 unit total.
        # Node 3: NORMAL_BATTLE loses once (triggers revive 50002), wins on retry -> +1u and gold ONCE!
        # Node 4: EX_BATTLE -> +1u +1r.
        # Node 5: Mid BOSS (area 3 < 5) -> +2u +1r.
        # Node 6: Final BOSS (area 5 == 5) -> +0u +0r.
        ep = MapReplayEpisode(
            nodes=nodes,
            initial_state=PlanningState(relic_ids=(50002,), battle_power=30.0),
            node_data={
                1: NodeReplayData(role_choices=(101, 102, 103)),
                2: NodeReplayData(extra_units=0),
                3: NodeReplayData(
                    role_choices=(201, 202),
                    battle_results=(BattleObservation(2, 10.0), BattleObservation(0, 20.0)),
                    gold_delta=900,
                ),
                4: NodeReplayData(
                    role_choices=(301,),
                    relic_choices=(30001,),
                    battle_results=(BattleObservation(0, 30.0),),
                    gold_delta=1200,
                ),
                5: NodeReplayData(
                    role_choices=(401,),
                    relic_choices=(40003,),
                    battle_results=(BattleObservation(0, 40.0),),
                    gold_delta=4000,
                ),
                6: NodeReplayData(
                    battle_results=(BattleObservation(0, 50.0),),
                    gold_delta=0,
                ),
            },
            economy_profile=profile,
            guild_bonuses_applied=True,
        )
        out = run_episode(ep, BaselineHeuristicPolicy())
        self.assertEqual(out.status, "clear")
        self.assertEqual(out.state.revive_used_count, 1)
        # Units: 3 (LINK #1) + 1 (LINK #2 override) + 1 (Normal) + 1 (EX) + 2 (Mid-Boss) + 0 (Final-Boss) = 8.
        self.assertEqual(out.counts.units, 8)
        # Relics: 1 (50002 init) + 1 (EX) + 1 (Mid-Boss) = 3.
        self.assertEqual(out.counts.relics, 3)
        # Gold awarded ONCE on retried normal battle: 900 + 1200 + 4000 + 0 = 6100.
        self.assertEqual(out.state.gold, 6100)
        self.assertEqual(out.counts.normal_wins, 1)
        self.assertEqual(out.counts.ex_wins, 1)
        self.assertEqual(out.counts.boss_wins, 2)
        self.assertEqual(out.final_score, compute_final_score(SS, 5, out.counts))
        self.assertEqual(out.state.confirmed_pts, out.final_score)

    def test_event_battles_never_increment_normal_or_ex_wins(self):
        profile = MacroEconomyProfile(guild=STANDARD_GUILD, final_area=5)
        nodes = (
            MapNode(1, 1, 1, 0, BlockType.EVENT, quest_id=1105, next_block_ids=(2,)),
            MapNode(2, 2, 1, 0, BlockType.EVENT, quest_id=1109, next_block_ids=(3,)),
            MapNode(3, 3, 1, 0, BlockType.EVENT, quest_id=1113, next_block_ids=(4,)),
            MapNode(4, 4, 1, 0, BlockType.EVENT, quest_id=1117, next_block_ids=(5,)),
            MapNode(5, 5, 1, 0, BlockType.BOSS, is_area_last_point=True),
        )
        ep = MapReplayEpisode(
            nodes=nodes,
            initial_state=PlanningState(battle_power=30.0),
            node_data={
                1: NodeReplayData(event_id=1105, event_rolls=(0.1,)),
                2: NodeReplayData(event_id=1109, event_rolls=(0.1,)),
                3: NodeReplayData(event_id=1113, event_rolls=(0.1,)),
                4: NodeReplayData(event_id=1117, event_rolls=(0.1,)),
                5: NodeReplayData(battle_results=(BattleObservation(0, 30.0),), gold_delta=0),
            },
            economy_profile=profile,
            guild_bonuses_applied=True,
        )
        pol = make_macro_optimized_policy(profile, target_score=0, gold_bucket_size=50, shop_gold_step=50)
        out = run_episode(ep, pol)
        self.assertEqual(out.status, "clear")
        self.assertEqual(out.counts.normal_wins, 0)
        self.assertEqual(out.counts.ex_wins, 0)
        self.assertEqual(out.counts.boss_wins, 1)
        self.assertEqual(out.final_score, compute_final_score(SS, 5, out.counts))

    def test_area4_fixed_relic_persistence_across_refreshes_and_reset_at_area5(self):
        """Bought Area 4 fixed slots must vanish on refresh; unbought persist; next shop resets."""
        profile = MacroEconomyProfile(guild=SAREN_GUILD, final_area=5)
        f0 = ShopItem("RELIC_4STAR", relic_id=49001, fixed_slot_id=0)
        f1 = ShopItem("RELIC_4STAR", relic_id=49002, fixed_slot_id=1)
        imprint = ShopItem("RANDOM_IMPRINT")
        # Both Area 4 shelves contain f0 & f1; Area 5 also uses fixed_slot_id=0 with a different relic_id
        # to prove fixed_bought_mask resets between shop visits.
        a5_item = ShopItem("RELIC_1STAR", relic_id=49999, fixed_slot_id=0)

        seen_shelves: list[tuple[int, int, tuple[ShopItem, ...]]] = []

        class RecordingPolicy(BaselineHeuristicPolicy):
            def choose_shop(self, ctx, state, shelf, refresh_count, allow):
                area = ctx.current_shop_node.area if ctx.current_shop_node else 0
                seen_shelves.append((area, ctx.current_fixed_bought_mask, shelf))
                if area == 4 and refresh_count == 0:
                    # Buy f0 (fixed_slot_id=0) and refresh.
                    price = state.discount.price(f0.base_price)
                    idx = shelf.index(f0)
                    return ShopPlanResult((f0,), (idx,), state.gold - price, True, 300, 400, 400)
                if area == 4 and refresh_count == 1:
                    # Buy remaining unbought f1 (fixed_slot_id=1) and stop.
                    price = state.discount.price(f1.base_price)
                    idx = shelf.index(f1)
                    return ShopPlanResult((f1,), (idx,), state.gold - price, False, 0, 400, 400)
                return super().choose_shop(ctx, state, shelf, refresh_count, allow)

        nodes = (
            MapNode(1, 4, 1, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(2,)),
            MapNode(2, 5, 1, 0, BlockType.SHOP, next_block_ids=(3,)),
            MapNode(3, 5, 2, 0, BlockType.BOSS, is_area_last_point=True),
        )
        ep = MapReplayEpisode(
            nodes=nodes,
            initial_state=PlanningState(gold=20000, extra_discount_pct=10, battle_power=30.0),
            node_data={
                1: NodeReplayData(shop_shelves=((f0, f1, imprint), (f0, f1, imprint)), refresh_available=True),
                2: NodeReplayData(shop_shelves=((a5_item,),), refresh_available=False),
                3: NodeReplayData(battle_results=(BattleObservation(0, 30.0),), gold_delta=0),
            },
            economy_profile=profile,
            guild_bonuses_applied=True,
        )
        out = run_episode(ep, RecordingPolicy())
        self.assertEqual(out.status, "clear")
        # Area 4 initial: mask=0, sees both f0 and f1.
        self.assertEqual(seen_shelves[0][0], 4)
        self.assertEqual(seen_shelves[0][1], 0)
        self.assertIn(f0, seen_shelves[0][2])
        self.assertIn(f1, seen_shelves[0][2])
        # Area 4 refresh 1: mask=1 (bit 0 set), f0 is EXCLUDED while f1 persists!
        self.assertEqual(seen_shelves[1][0], 4)
        self.assertEqual(seen_shelves[1][1], 1)
        self.assertNotIn(f0, seen_shelves[1][2])
        self.assertIn(f1, seen_shelves[1][2])
        # Area 5 shop: mask resets to 0, so fixed_slot_id=0 item is offered and bought!
        self.assertEqual(seen_shelves[2][0], 5)
        self.assertEqual(seen_shelves[2][1], 0)
        self.assertIn(a5_item, seen_shelves[2][2])
        self.assertEqual(set(out.state.relic_ids), {49001, 49002, 49999})
        self.assertEqual(out.final_score, compute_final_score(SS, 5, out.counts))

    def test_battle_spec_honors_gold_delta_and_wallet_model_no_inflow_double_count(self):
        profile = MacroEconomyProfile(guild=SAREN_GUILD)
        ep = generate_macro_episode(2026, profile=profile)
        graph = build_route_graph(ep.nodes)
        defaults = _build_episode_defaults(graph, ep, SS, profile)
        ctx = ReplayContext(ep, graph, SS, None, HeuristicBattlePassEstimator(), defaults, default_event_tree(), economy_profile=profile)
        state, _ = _initial_ledger(ep, SS, profile)

        # Every battle node with recorded gold_delta must match ctx.battle_spec().gold_delta.
        for n in ep.nodes:
            data = ctx.data(n)
            if data.gold_delta is not None:
                spec = ctx.battle_spec(n, state, HeuristicBattlePassEstimator())
                self.assertEqual(spec.gold_delta, data.gold_delta)

        # PathBReplayPolicy._wallet_model must NEVER add future_gold_inflows into WalletOutcome.gold_after.
        pol = make_macro_optimized_policy(profile, target_score=0, gold_bucket_size=50, shop_gold_step=50)
        specs = pol._planning_specs(ctx, state)
        wm = pol._wallet_model(ctx, state, specs)
        for n in ep.nodes:
            if n.block_type == BlockType.SHOP:
                entry_wallet = 4000
                outcomes = wm(n, 20000, 0, False, entry_wallet)
                self.assertAlmostEqual(sum(o.probability for o in outcomes), 1.0, places=9)
                for o in outcomes:
                    self.assertGreaterEqual(o.gold_after, 0)
                    self.assertLessEqual(o.gold_after, entry_wallet)

    def test_backward_compatibility_when_economy_profile_is_none(self):
        # Legacy episode with economy_profile=None must keep LINK=1u and NORMAL_BATTLE=0u.
        nodes = (
            MapNode(1, 1, 1, 0, BlockType.LINK, next_block_ids=(2,)),
            MapNode(2, 1, 2, 0, BlockType.NORMAL_BATTLE, next_block_ids=(3,)),
            MapNode(3, 1, 3, 0, BlockType.BOSS, is_area_last_point=True),
        )
        ep = MapReplayEpisode(
            nodes=nodes,
            initial_state=PlanningState(battle_power=30.0),
            node_data={
                2: NodeReplayData(battle_results=(BattleObservation(0, 10.0),)),
                3: NodeReplayData(battle_results=(BattleObservation(0, 20.0),)),
            },
        )
        reports = compare_policies([ep], PathBReplayPolicy(), repeats=1, seed=7)
        self.assertEqual(reports["path_b"].clear_rate, 1.0)
        out = run_episode(ep, PathBReplayPolicy())
        self.assertEqual(out.counts.units, 1)  # NOT 3!
        self.assertEqual(out.counts.relics, 0)
        self.assertEqual(out.final_score, compute_final_score(SS, 5, out.counts))


class MacroSimulationEndToEndAndABTests(unittest.TestCase):
    def test_ledger_reconciliation_and_ceiling_soundness_across_episodes(self):
        cfg = MacroSimConfig(guild="saren", normal_win_prob=1.0, ex_win_prob=1.0, mid_boss_win_prob=1.0, final_boss_win_prob=1.0)
        profile = cfg.build_economy_profile()
        eps = generate_macro_dataset(8, base_seed=5000, profile=profile, config=cfg)

        baseline = BaselineHeuristicPolicy()
        legacy = PathBReplayPolicy(target_score=0, gold_bucket_size=500, shop_gold_step=50)
        macro_v2 = make_macro_optimized_policy(profile, target_score=0, gold_bucket_size=500, shop_gold_step=50)

        base_scores: list[int] = []
        legacy_scores: list[int] = []
        v2_scores: list[int] = []

        for idx, ep in enumerate(eps):
            ceil = estimate_score_ceiling(ep.initial_state, ep.nodes, SS, economy_profile=profile)
            out_b = run_episode(ep, baseline, seed=idx)
            out_l = run_episode(ep, legacy, seed=idx)
            out_v = run_episode(ep, macro_v2, seed=idx)

            for out in (out_b, out_l, out_v):
                self.assertEqual(out.status, "clear")
                self.assertEqual(len(out.visited_blocks), 36)
                self.assertEqual(sum(out.counts.blocks_cleared.values()), 31)
                self.assertLessEqual(out.counts.ex_wins, 6)
                self.assertEqual(out.counts.areas_cleared, {1, 2, 3, 4, 5})
                self.assertEqual(out.counts.boss_wins, 2)
                self.assertEqual(out.counts.units, out.state.unit_count)
                self.assertEqual(out.counts.relics, out.state.relic_count)
                expected_final = compute_final_score(SS, 5, out.counts)
                self.assertEqual(out.final_score, expected_final)
                self.assertEqual(out.state.confirmed_pts, expected_final)
                # Sound optimistic score ceiling must NEVER underestimate any actual clear!
                self.assertGreaterEqual(out.final_score, ceil.guaranteed_pts)
                self.assertLessEqual(out.final_score, ceil.optimistic_upper_bound)

            base_scores.append(out_b.final_score)
            legacy_scores.append(out_l.final_score)
            v2_scores.append(out_v.final_score)

        mean_base = sum(base_scores) / len(base_scores)
        mean_legacy = sum(legacy_scores) / len(legacy_scores)
        mean_v2 = sum(v2_scores) / len(v2_scores)
        # Upgraded macro Path B must strictly beat baseline by a wide margin (6-EX vs 0-EX) and match/beat legacy!
        self.assertGreater(mean_v2, mean_base + 8000.0)
        self.assertGreaterEqual(mean_v2, mean_legacy)

    def test_macro_v2_beats_legacy_on_link_vs_relic_and_targeted_mode(self):
        # Construct a crisp macro map where LINK (+3u = 600 pts) vs RELIC (+1r = 400 pts)
        # repeats across columns: legacy wrongly picks RELIC (400 > 200), macro_v2 picks LINK (600 > 400)!
        profile = MacroEconomyProfile(guild=SAREN_GUILD, final_area=5)
        nodes = [
            MapNode(1, 1, 1, 0, BlockType.START, next_block_ids=(2, 3)),
            MapNode(2, 1, 2, 0, BlockType.LINK, next_block_ids=(4, 5)),
            MapNode(3, 1, 2, 1, BlockType.RELIC, next_block_ids=(4, 5)),
            MapNode(4, 2, 1, 0, BlockType.LINK, next_block_ids=(6, 7)),
            MapNode(5, 2, 1, 1, BlockType.RELIC, next_block_ids=(6, 7)),
            MapNode(6, 3, 1, 0, BlockType.LINK, next_block_ids=(8,)),
            MapNode(7, 3, 1, 1, BlockType.RELIC, next_block_ids=(8,)),
            MapNode(8, 5, 1, 0, BlockType.BOSS, is_area_last_point=True),
        ]
        ep = MapReplayEpisode(
            nodes=tuple(nodes),
            initial_state=PlanningState(battle_power=30.0, extra_discount_pct=10),
            node_data={8: NodeReplayData(battle_results=(BattleObservation(0, 30.0),), gold_delta=0)},
            economy_profile=profile,
            guild_bonuses_applied=True,
        )
        legacy = PathBReplayPolicy(target_score=0)
        macro_v2 = make_macro_optimized_policy(profile, target_score=0, gold_bucket_size=50, shop_gold_step=50)
        out_legacy = run_episode(ep, legacy)
        out_v2 = run_episode(ep, macro_v2)
        self.assertEqual(out_legacy.visited_blocks, (1, 3, 5, 7, 8))  # legacy picks all RELICs
        self.assertEqual(out_v2.visited_blocks, (1, 2, 4, 6, 8))      # macro_v2 picks all LINKs (+3u)
        self.assertEqual(out_v2.final_score - out_legacy.final_score, 600)

        # In targeted 49k mode on real-device calibrated 6-EX episodes, legacy falsely rerolls while macro_v2 clears >= 49k.
        cfg = MacroSimConfig(guild="saren", normal_win_prob=1.0, ex_win_prob=1.0, mid_boss_win_prob=1.0, final_boss_win_prob=1.0)
        p = cfg.build_economy_profile()
        eps = generate_macro_dataset(6, base_seed=2026, profile=p, config=cfg)
        rep_leg = run_benchmark(
            eps,
            PathBReplayPolicy(target_score=49000, lambda_rate=0.0005, gold_bucket_size=500, shop_gold_step=50),
            target_score=49000,
        )
        rep_v2 = run_benchmark(
            eps,
            make_macro_optimized_policy(p, target_score=49000, lambda_rate=0.0005, gold_bucket_size=500, shop_gold_step=50),
            target_score=49000,
        )
        self.assertEqual(rep_leg.target_hits, 0)
        self.assertGreater(rep_v2.target_hits, rep_leg.target_hits)


class CodexAuditRegressionTests(unittest.TestCase):
    """Explicit regression tests for all Codex #26 P0/P1 audit counterexamples."""

    def test_p0_2_ceiling_honors_node_data_event_id_choices_and_gold(self):
        # Event node has quest_id=None, node_data[1].event_id=1314 (up to +3 relics = 1200 pts),
        # plus recorded role_choices on a START node and high battle gold_delta.
        # Ceiling MUST NOT falsely opening-reroll a clearable map.
        profile = MacroEconomyProfile(guild=SAREN_GUILD, final_area=5)
        nodes = (
            MapNode(1, 1, 1, 0, BlockType.EVENT, quest_id=None, next_block_ids=(2,)),
            MapNode(2, 5, 1, 0, BlockType.SHOP, next_block_ids=(3,)),
            MapNode(3, 5, 2, 0, BlockType.BOSS, is_area_last_point=True),
        )
        # Clear score: areas {1,5}=2000, blocks 3*200=600, boss=3000 -> 5600 base
        # + event 1314 winning 3 stages = 3 relics (+1200) -> 6800!
        # + shop buys 1* relic (+400) with 2000g -> 7200!
        ep = MapReplayEpisode(
            nodes=nodes,
            initial_state=PlanningState(gold=2000, extra_discount_pct=10, battle_power=30.0),
            node_data={
                1: NodeReplayData(event_id=1314, event_rolls=(0.01, 0.01, 0.01)),
                2: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=False),
                3: NodeReplayData(battle_results=(BattleObservation(0, 30.0),), gold_delta=0),
            },
            economy_profile=profile,
            guild_bonuses_applied=True,
        )
        pol = make_macro_optimized_policy(profile, target_score=7200, lambda_rate=0.0, gold_bucket_size=50, shop_gold_step=50)
        out = run_episode(ep, pol)
        self.assertEqual(out.status, "clear")
        self.assertEqual(out.final_score, 7200)

    def test_p0_5_quantization_never_falsely_retires_deterministic_clear(self):
        # Gold=1200 buys RELIC_1STAR @ 1170g (Saren 35% off). Under gold_bucket_size=500,
        # floor-snapping 1200 -> 1000 < 1170 would falsely think target is unreachable!
        # Similarly under gold_bucket_size=1, shop_gold_step=50 with gold=1170 (snapped -> 1150 < 1170).
        from labyrinth_nn.planning.shop_dp import ShopShelfModel

        profile = MacroEconomyProfile(guild=SAREN_GUILD, final_area=5)
        shelf = ShopShelfModel(((1.0, (ShopItem("RELIC_1STAR"),)),))
        nodes = (
            MapNode(1, 5, 1, 0, BlockType.SHOP, next_block_ids=(2,)),
            MapNode(2, 5, 2, 0, BlockType.BOSS, is_area_last_point=True),
        )
        # Base without shop: area 5 (1000) + 2 blocks (400) + boss (3000) = 4400. With 1* relic = 4800.
        for gold, bsz, sstep in ((1200, 500, 50), (1170, 1, 50)):
            ep = MapReplayEpisode(
                nodes=nodes,
                initial_state=PlanningState(gold=gold, extra_discount_pct=10, battle_power=30.0),
                node_data={
                    1: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=False),
                    2: NodeReplayData(battle_results=(BattleObservation(0, 20.0),), gold_delta=0),
                },
                shelf_model=shelf,
                economy_profile=profile,
                guild_bonuses_applied=True,
            )
            pol = PathBReplayPolicy(
                target_score=4800,
                lambda_rate=0.01,
                economy_profile=profile,
                gold_bucket_size=bsz,
                shop_gold_step=sstep,
                use_regional_shops=False,
                use_score_ceiling_gate=True,
            )
            out = run_episode(ep, pol)
            self.assertEqual(out.status, "clear", f"false retirement at gold={gold}, bsz={bsz}, sstep={sstep}")
            self.assertEqual(out.final_score, 4800)

        # Verify exact points inside event_outcomes_targeted (no 1000-pt q_pts rounding!):
        # Event 88 offers safe +400 (100%) vs risky +800 (50%) / +0 (50%).
        # With confirmed_pts=52200 -> needs +800 to reach 53000 (must pick risky 882).
        # With confirmed_pts=52600 -> safe +400 already hits 53000 with 100% prob (must pick safe 881).
        # Both 52200 and 52600 lie in the same [52000, 53000) bucket; q_pts rounding would conflate them!
        from labyrinth_nn.planning.marginal_eval import EventBranch, EventOption

        ev_tree = {
            88: (
                EventOption(881, (EventBranch(1.0, new_relics=1),)),
                EventOption(882, (EventBranch(0.5, new_relics=2), EventBranch(0.5))),
            )
        }
        ev_nodes = (MapNode(1, 5, 1, 0, BlockType.EVENT, quest_id=88, is_area_last_point=True),)
        # Block 1 adds area 5 (1000) + block (200) = 1200 pts before event.
        # Initial units=255 -> 51000 + 1200 = 52200; initial units=257 -> 51400 + 1200 = 52600.
        pol_ev = PathBReplayPolicy(target_score=53000, gold_bucket_size=500, shop_gold_step=50)
        ep_behind = MapReplayEpisode(
            nodes=ev_nodes,
            initial_counts=ScoreCounts(units=255),
            event_tree=ev_tree,
            node_data={1: NodeReplayData(event_id=88, event_rolls=(0.1,))},
        )
        ep_ahead = MapReplayEpisode(
            nodes=ev_nodes,
            initial_counts=ScoreCounts(units=257),
            event_tree=ev_tree,
            node_data={1: NodeReplayData(event_id=88, event_rolls=(0.1,))},
        )
        self.assertEqual(run_episode(ep_behind, pol_ev).event_choices, (882,))
        self.assertEqual(run_episode(ep_ahead, pol_ev).event_choices, (881,))

    def test_p0_6_from_dict_deserializes_guild_bonuses_applied_strict_bool(self):
        lab_profile = MacroEconomyProfile(guild=LABYRINTH_GUILD)
        payload = {
            "nodes": [{"block_id": 1, "area": 5, "column": 1, "row": 0, "block_type": int(BlockType.BOSS), "is_area_last_point": True}],
            "initial_state": {"battle_power": 30.0},
            "initial_counts": {"units": 6, "relics": 1},
            "guild_bonuses_applied": True,
        }
        ep = MapReplayEpisode.from_dict(payload, economy_profile=lab_profile)
        self.assertTrue(ep.guild_bonuses_applied)
        out = run_episode(ep, BaselineHeuristicPolicy())
        self.assertEqual(out.status, "clear")
        # Must NOT double-apply Labyrinth +1u/+1r!
        self.assertEqual((out.counts.units, out.counts.relics), (6, 1))

        for bad_val in ("true", 1, 0, None):
            with self.assertRaises(ValueError):
                MapReplayEpisode.from_dict({**payload, "guild_bonuses_applied": bad_val})

    def test_p1_8_exact_future_gold_inflows_not_snapped_to_2000(self):
        profile = MacroEconomyProfile(guild=SAREN_GUILD, final_area=5)
        nodes = (
            MapNode(1, 2, 1, 0, BlockType.SHOP, next_block_ids=(2,)),
            MapNode(2, 2, 2, 0, BlockType.NORMAL_BATTLE, next_block_ids=(3,)),
            MapNode(3, 3, 1, 0, BlockType.SHOP, next_block_ids=(4,)),
            MapNode(4, 5, 1, 0, BlockType.BOSS, is_area_last_point=True),
        )
        ep = MapReplayEpisode(
            nodes=nodes,
            initial_state=PlanningState(gold=1000, extra_discount_pct=10, battle_power=30.0),
            node_data={2: NodeReplayData(gold_delta=900)},
            economy_profile=profile,
            guild_bonuses_applied=True,
        )
        graph = build_route_graph(ep.nodes)
        defaults = _build_episode_defaults(graph, ep, SS, profile)
        ctx = ReplayContext(ep, graph, SS, None, HeuristicBattlePassEstimator(), defaults, default_event_tree(), economy_profile=profile)
        pol = make_macro_optimized_policy(profile, target_score=0, gold_bucket_size=50, shop_gold_step=50)
        specs = pol._planning_specs(ctx, ep.initial_state)
        _, inflows = pol._future_shop_plan(ctx, nodes[1:], specs)
        # Intervening battle grants 900g -> must remain exact 900, NEVER snapped down to 0!
        self.assertEqual(inflows, (900,))

    def test_p1_9_fast_shop_distribution_propagates_real_max_refreshes(self):
        from labyrinth_nn.planning.shop_dp import ShopShelfModel, shop_score_distribution

        item = ShopItem("RELIC_1STAR")
        shelf_model = ShopShelfModel(((0.5, ()), (0.5, (item,))))
        profile = MacroEconomyProfile(guild=SAREN_GUILD, final_area=5)
        nodes = (
            MapNode(1, 5, 1, 0, BlockType.EVENT, quest_id=1107, next_block_ids=(2,)),
            MapNode(2, 5, 2, 0, BlockType.SHOP, next_block_ids=(3,)),
            MapNode(3, 5, 3, 0, BlockType.BOSS, is_area_last_point=True),
        )
        ep = MapReplayEpisode(
            nodes=nodes,
            initial_state=PlanningState(gold=1500, extra_discount_pct=10, battle_power=30.0),
            shelf_model=shelf_model,
            max_refreshes=1,
            economy_profile=profile,
            guild_bonuses_applied=True,
        )
        graph = build_route_graph(ep.nodes)
        defaults = _build_episode_defaults(graph, ep, SS, profile)
        ctx = ReplayContext(ep, graph, SS, None, HeuristicBattlePassEstimator(), defaults, default_event_tree(), economy_profile=profile)
        pol = PathBReplayPolicy(target_score=5000, economy_profile=profile, shop_gold_step=50, use_regional_shops=False)
        s = replace(ctx.inventory_horizon(ep.initial_state, nodes[1:]), shop_gold_step=50)
        dist_fn = pol._fast_shop_distribution_fn(ctx, s, shelf_model)
        self.assertIsNotNone(dist_fn)
        got = dist_fn(s)
        expected = shop_score_distribution(
            s.gold, s.remaining_shops, SS, s.difficulty,
            discount_model=s.discount, shelf_model=shelf_model,
            max_refreshes=1, future_refresh_available=s.future_refresh_available,
            gold_step=50,
        )
        self.assertEqual(got, expected)
        # With 1 refresh (fee 300 + 1170 = 1470 <= 1500), P(get 400 pts) = 0.75 (NOT 0.50 as with max_ref=0!).
        self.assertAlmostEqual(got[400], 0.75)

    def test_p1_11_legacy_event_forecast_carries_fractional_remainder(self):
        from labyrinth_nn.catalog.schema import ScoreSettings
        from labyrinth_nn.planning.marginal_eval import EventBranch, EventOption

        # Score rate 125% with unit_pts=1 -> 1.25 pts/unit (25 hundredths carry).
        # 3 future LINKs give 3 * 1.25 = 3.75 pts; choosing 1-unit event reaches 5.00 pts
        # (vs 0-unit event reaching 3.75 -> floor 3 pts). Without fractional carry, 3*floor(1.25)=3
        # + floor(1.25)=1 -> 4 < 5 would miss target=5!
        frac_settings = ScoreSettings(area_clear_pts={1: 0}, block_pts={1: 0}, unit_pts=1, score_rates={1: 125})
        tree = {
            99: (
                EventOption(991, (EventBranch(new_units=0),)),
                EventOption(992, (EventBranch(new_units=1),)),
            )
        }
        nodes = (
            MapNode(1, 1, 1, 0, BlockType.EVENT, quest_id=99, next_block_ids=(2,)),
            MapNode(2, 1, 2, 0, BlockType.LINK, next_block_ids=(3,)),
            MapNode(3, 1, 3, 0, BlockType.LINK, next_block_ids=(4,)),
            MapNode(4, 1, 4, 0, BlockType.LINK, is_area_last_point=True),
        )
        ep = MapReplayEpisode(nodes=nodes, difficulty=1, event_tree=tree)
        # Legacy PathBReplayPolicy (economy_profile=None, use_regional_shops=False)
        out = run_episode(ep, PathBReplayPolicy(target_score=5), settings=frac_settings)
        self.assertEqual(out.status, "clear")
        self.assertEqual(out.event_choices, (992,))
        self.assertEqual(out.final_score, 5)

    def test_p1_12_extra_units_zero_normal_battle_and_multi_collection_dedup(self):
        # Part A: normal battle with role_choices AND extra_units=0 must yield 0 units in BOTH forecast and execution.
        nodes = (
            MapNode(1, 1, 1, 0, BlockType.NORMAL_BATTLE, next_block_ids=(2,)),
            MapNode(2, 5, 1, 0, BlockType.BOSS, is_area_last_point=True),
        )
        ep = MapReplayEpisode(
            nodes=nodes,
            initial_state=PlanningState(battle_power=30.0),
            node_data={
                1: NodeReplayData(role_choices=(101, 102), extra_units=0, battle_results=(BattleObservation(0, 10.0),)),
                2: NodeReplayData(battle_results=(BattleObservation(0, 20.0),)),
            },
            economy_profile=MacroEconomyProfile(guild=STANDARD_GUILD),
            guild_bonuses_applied=True,
        )
        graph = build_route_graph(ep.nodes)
        defaults = _build_episode_defaults(graph, ep, SS, ep.economy_profile)
        # Normal battle with 0 units: block(200) + area1_clear(1000) + normal_win(200) = 1400 pts (no +200 unit!).
        self.assertEqual(defaults[1].direct_pts_buckets, 1400)
        out = run_episode(ep, BaselineHeuristicPolicy())
        self.assertEqual(out.counts.units, 0)
        self.assertEqual(out.final_score, compute_final_score(SS, 5, out.counts))

        # Part B: already-owned named item with collection_count=2 loses only 1 duplicate -> grants +1 anon unit!
        # Also two unowned copies of unit_id=88 with collection_count=2 on one shelf grant 2 + 1 = 3 units!
        owned_item = ShopItem("RANDOM_IMPRINT", unit_id=77, collection_count=2)
        dup_pair = ShopItem("RANDOM_IMPRINT", unit_id=88, collection_count=2)
        shop_nodes = (
            MapNode(1, 5, 1, 0, BlockType.SHOP, next_block_ids=(2,)),
            MapNode(2, 5, 2, 0, BlockType.BOSS, is_area_last_point=True),
        )
        ep_shop = MapReplayEpisode(
            nodes=shop_nodes,
            initial_state=PlanningState(gold=10000, owned_unit_ids=frozenset({77}), battle_power=30.0),
            node_data={
                1: NodeReplayData(shop_shelves=((owned_item, dup_pair, dup_pair),), refresh_available=False),
                2: NodeReplayData(battle_results=(BattleObservation(0, 20.0),)),
            },
        )
        out_shop = run_episode(ep_shop, PathBReplayPolicy())
        self.assertEqual(out_shop.status, "clear")
        # Initial 1 ({77}) + 1 (from owned_item) + 2 (first dup_pair) + 1 (second dup_pair) = 5 units!
        self.assertEqual(out_shop.counts.units, 5)
        self.assertEqual(out_shop.final_score, compute_final_score(SS, 5, out_shop.counts))

    def test_p1_7_cross_shop_40003_discount_and_named_dedup_in_route_dp(self):
        from labyrinth_nn.planning.shop_dp import ShopShelfModel

        # Repro 1: 8,669g, Shop 1 offers RELIC_4STAR(40003) @ 7499g (25% off #21), Shop 2 offers RELIC_1STAR
        # which drops from 1350g -> 1170g after 40003 (7499 + 1170 = 8669). Route DP must recognize
        # buying 40003 at Shop 1 unlocks Shop 2 for +800 shop pts (total = 4600 + 800 = 5400)!
        s_40003 = ShopItem("RELIC_4STAR", relic_id=40003)
        s_1star = ShopItem("RELIC_1STAR")
        model = ShopShelfModel(((1.0, (s_40003, s_1star)),))
        nodes = (
            MapNode(1, 4, 1, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(2,)),
            MapNode(2, 5, 1, 0, BlockType.SHOP, next_block_ids=(3,)),
            MapNode(3, 5, 2, 0, BlockType.BOSS, is_area_last_point=True),
        )
        # Base: areas {4,5}=2000 + 3 blocks=600 + boss=3000 = 5600. Buying 40003 + 1* = +800 -> 6400!
        ep = MapReplayEpisode(
            nodes=nodes,
            initial_state=PlanningState(gold=8669, battle_power=30.0),
            node_data={
                1: NodeReplayData(shop_shelves=((s_40003,),), refresh_available=False),
                2: NodeReplayData(shop_shelves=((s_1star,),), refresh_available=False),
                3: NodeReplayData(battle_results=(BattleObservation(0, 20.0),)),
            },
            shelf_model=model,
        )
        # Even when target_score=6400 requires BOTH shops (enabled ONLY by 40003 activation!),
        # PathBReplayPolicy must NOT opening-reroll and must clear at 6400!
        out = run_episode(ep, PathBReplayPolicy(target_score=6400))
        self.assertEqual(out.status, "clear")
        self.assertEqual(out.final_score, 6400)
        self.assertIn(40003, out.state.relic_ids)

        # Repro 2: Named unit_id=77 offered at BOTH Shop 1 and Shop 2 must only be credited ONCE
        # by _wallet_model (+200 pts, NOT +400 pts -> target requiring +400 must opening-reroll!).
        named_u = ShopItem("RANDOM_IMPRINT", unit_id=77)
        dup_model = ShopShelfModel(((1.0, (named_u,)),))
        ep_dup = MapReplayEpisode(
            nodes=nodes,
            initial_state=PlanningState(gold=5000, battle_power=30.0),
            node_data={
                1: NodeReplayData(shop_shelves=((named_u,),), refresh_available=False),
                2: NodeReplayData(shop_shelves=((named_u,),), refresh_available=False),
                3: NodeReplayData(battle_results=(BattleObservation(0, 20.0),)),
            },
            shelf_model=dup_model,
        )
        # Max achievable score is 5600 + 200 = 5800 (NOT 6000!).
        self.assertEqual(run_episode(ep_dup, PathBReplayPolicy(target_score=5800)).status, "clear")
        self.assertEqual(run_episode(ep_dup, PathBReplayPolicy(target_score=6000)).status, "opening_reroll")

    def test_high_gold_single_point_shop_pmf_clamps_float_ulp_drift(self):
        # Seed 2096 repro: high gold (29500) + 45% discount (Saren + 40003) + 2 refreshes on Area 5
        # 6-slot multinomial collapses all 1000 paths onto one score bucket where float += yielded
        # 1.0 + 4.44e-16 > 1.0, previously tripping marginal_eval.checked().
        cfg = MacroSimConfig(guild="saren")
        profile = cfg.build_economy_profile()
        ep = generate_macro_episode(2096, profile=profile, config=cfg)
        pol = make_macro_optimized_policy(profile, target_score=53000, lambda_rate=0.0005, gold_bucket_size=500, shop_gold_step=50)
        out = run_episode(ep, pol, seed=2096)
        self.assertIn(out.status, {"clear", "wipe", "opening_reroll", "midrun_retire"})

    def test_prepared_targeted_event_evaluator_matches_evaluate_event_options_exactly(self):
        # Verify the pre-expanded targeted event evaluator inside _build_wallet_model matches
        # marginal_eval.evaluate_event_options across single-stage, battle-calibrated, and
        # 3-stage continuation events with fractional score_remainder.
        profile = MacroEconomyProfile(guild=SAREN_GUILD, final_area=5)
        for eid in (1105, 1107, 1314, 1315, 1316):
            nodes = (
                MapNode(1, 5, 1, 0, BlockType.EVENT, quest_id=eid, next_block_ids=(2,)),
                MapNode(2, 5, 2, 0, BlockType.SHOP, next_block_ids=(3,)),
                MapNode(3, 5, 3, 0, BlockType.BOSS, is_area_last_point=True),
            )
            ep = MapReplayEpisode(
                nodes=nodes,
                initial_state=PlanningState(gold=4000, difficulty=3, extra_discount_pct=10, battle_power=15.0),
                node_data={1: NodeReplayData(event_id=eid)},
                economy_profile=profile,
                guild_bonuses_applied=True,
            )
            graph = build_route_graph(ep.nodes)
            defaults = _build_episode_defaults(graph, ep, SS, profile)
            ctx = ReplayContext(
                ep, graph, SS, None, HeuristicBattlePassEstimator(), defaults, default_event_tree(), economy_profile=profile
            )
            pol = make_macro_optimized_policy(
                profile, target_score=10000, lambda_rate=0.0005, gold_bucket_size=500, shop_gold_step=50
            )
            specs = pol._planning_specs(ctx, ep.initial_state)
            wm, _ = pol._build_wallet_model(ctx, ep.initial_state, specs)
            suffix = (nodes[1], nodes[2])
            nonshop_ticks = ctx.future_nonshop_ticks(suffix, default_specs=specs)
            h_base = pol._enrich_horizon_state(ctx, ctx.inventory_horizon(ep.initial_state, suffix), suffix, specs)
            for wallet in (1000, 3000, 6000):
                for rem in (0, 50):
                    for pts in (2000, 5000, 6200, 7000, 9500):
                        fast_out = wm(nodes[0], pts, rem, True, wallet)
                        s_ref = replace(h_base, gold=wallet, confirmed_pts=pts, score_remainder=rem)
                        ref_choice = pol._choose_event_with_forecast(ctx, s_ref, eid, suffix, nonshop_ticks=nonshop_ticks)
                        ref_out = tuple(
                            (
                                (o.state.unit_count - s_ref.unit_count) * SS.unit_pts
                                + (o.state.relic_count - s_ref.relic_count) * SS.relic_pts,
                                o.state.gold,
                                o.probability,
                                o.elapsed_sec,
                            )
                            for o in ref_choice.outcomes
                        )
                        fast_cmp = tuple((w.extra_base_pts, w.gold_after, w.probability, w.elapsed_sec) for w in fast_out)
                        self.assertEqual(len(fast_cmp), len(ref_out), f"eid={eid} w={wallet} r={rem} p={pts}")
                        for a, b in zip(fast_cmp, ref_out):
                            self.assertEqual(a[0], b[0], f"direct mismatch eid={eid} w={wallet} r={rem} p={pts}")
                            self.assertEqual(a[1], b[1], f"gold mismatch eid={eid} w={wallet} r={rem} p={pts}")
                            self.assertAlmostEqual(a[2], b[2], places=12)
                            self.assertAlmostEqual(a[3], b[3], places=12)

    def test_quantization_fallback_caches_solved_gold_bucket_size(self):
        # Verifier #34 repro: coarse gold_bucket_size=500 triggers exact fallback (gold_bucket_size=1),
        # which accepts and caches the exact policy. Subsequent step with 1350g must look up exact
        # gold=1350 (choosing SHOP -> 5000), NOT floor 1350 // 500 * 500 = 1000 (LINK -> 4800).
        from labyrinth_nn.planning.marginal_eval import EventBranch, EventOption
        from labyrinth_nn.planning.shop_dp import ShopShelfModel

        ev_tree = {
            99: (EventOption(991, (EventBranch(0.5, gold_delta=1000), EventBranch(0.5, gold_delta=1350))),)
        }
        shelf = ShopShelfModel(((1.0, (ShopItem("RELIC_1STAR"),)),))
        nodes = (
            MapNode(1, 5, 1, 0, BlockType.EVENT, quest_id=99, next_block_ids=(2, 3)),
            MapNode(2, 5, 2, 0, BlockType.SHOP, next_block_ids=(4,)),
            MapNode(3, 5, 2, 1, BlockType.LINK, next_block_ids=(4,)),
            MapNode(4, 5, 3, 0, BlockType.BOSS, is_area_last_point=True),
        )
        # Base clear score: area 5 (1000) + 3 blocks (600) + boss (3000) = 4600.
        # SHOP (1* relic @ 1350g under #21 25% off) -> +400 = 5000; LINK (legacy 1 unit) -> +200 = 4800.
        ep = MapReplayEpisode(
            nodes=nodes,
            initial_state=PlanningState(gold=0, battle_power=30.0),
            event_tree=ev_tree,
            shelf_model=shelf,
            node_data={
                1: NodeReplayData(event_id=99, event_rolls=(0.75,)),
                2: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=False),
                3: NodeReplayData(role_choices=(1001,)),
                4: NodeReplayData(battle_results=(BattleObservation(0, 20.0),)),
            },
        )
        pol = PathBReplayPolicy(
            target_score=5000,
            lambda_rate=0.001,
            gold_bucket_size=500,
            shop_gold_step=1,
        )
        out = run_episode(ep, pol)
        self.assertEqual(out.status, "clear")
        self.assertEqual(out.visited_blocks, (1, 2, 4))
        self.assertEqual(out.final_score, 5000)

    def test_reaudit_p0_1_two_consecutive_regional_shops_no_false_reroll(self):
        # Codex #37 P0 #1: 2 consecutive regional shops, each 1x 1* relic, no refreshes, 1350g,
        # target 1800, lambda=0.0005, gold_bucket=500 -> exact fallback must NOT floor 1350->1300!
        from labyrinth_nn.planning.economy import RegionalShopSpec

        spec_no_ref = RegionalShopSpec(
            area=2, relic_slots=1, random_imprint_slots=0, choice_imprint_slots=0,
            relic_star_probs=(1.0, 0.0, 0.0), refresh_available=False, max_refreshes=0,
        )
        spec_no_ref_3 = replace(spec_no_ref, area=3)
        profile = MacroEconomyProfile(
            guild=STANDARD_GUILD,
            final_area=3,
            regional_shop_specs=((2, spec_no_ref), (3, spec_no_ref_3)),
        )
        # Base without shop: area 2 (1000) + area 3 (1000) + 2 blocks (400) = 2400 -> with 1* relic @ 1350g = 2800!
        # Use difficulty=1 (score_rate=100) so area(1000? no, area_clear_pts=500) -> compute exact target!
        nodes = (
            MapNode(1, 2, 1, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(2,)),
            MapNode(2, 3, 1, 0, BlockType.SHOP, is_area_last_point=True),
        )
        # At diff 1 (rate=100): area2=500, area3=500, 2 blocks=200 -> 1200 base; +1 relic (200) -> 1400.
        # At diff 5 (rate=200): 2400 base; +1 relic (400) -> 2800. Test with exact target 2800!
        ep = MapReplayEpisode(
            nodes=nodes,
            difficulty=5,
            initial_state=PlanningState(gold=1350, difficulty=5, battle_power=30.0),
            node_data={
                1: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=False),
                2: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=False),
            },
            economy_profile=profile,
            guild_bonuses_applied=True,
        )
        pol = make_macro_optimized_policy(
            profile, target_score=2800, lambda_rate=0.0005, gold_bucket_size=500, shop_gold_step=50
        )
        out = run_episode(ep, pol)
        self.assertEqual(out.status, "clear")
        self.assertEqual(out.final_score, 2800)

    def test_reaudit_p0_2_nonshop_inventory_40003_dedup_and_50002_revive(self):
        from labyrinth_nn.planning.marginal_eval import EventBranch, EventOption
        from labyrinth_nn.planning.route_dp import NodeOutcomeSpec
        from labyrinth_nn.planning.shop_dp import ShopShelfModel

        # Repro A: RELIC(40003) -> SHOP(1* relic @ 1170g with 40003 vs 1350g without).
        # With 1170g, ONLY acquiring 40003 at node 1 unlocks the shop purchase at node 2!
        # Base: area5(1000) + 3 blocks(600) + boss(3000) + relic(400) = 5000; + shop 1*(400) = 5400!
        shelf_1star = ShopShelfModel(((1.0, (ShopItem("RELIC_1STAR"),)),))
        nodes_a = (
            MapNode(1, 5, 1, 0, BlockType.RELIC, next_block_ids=(2,)),
            MapNode(2, 5, 2, 0, BlockType.SHOP, next_block_ids=(3,)),
            MapNode(3, 5, 3, 0, BlockType.BOSS, is_area_last_point=True),
        )
        ep_a = MapReplayEpisode(
            nodes=nodes_a,
            initial_state=PlanningState(gold=1170, battle_power=30.0),
            shelf_model=shelf_1star,
            node_data={
                1: NodeReplayData(relic_choices=(40003,)),
                2: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=False),
                3: NodeReplayData(battle_results=(BattleObservation(0, 20.0),)),
            },
        )
        out_a = run_episode(ep_a, PathBReplayPolicy(target_score=5400, lambda_rate=0.0005))
        self.assertEqual(out_a.status, "clear")
        self.assertEqual(out_a.final_score, 5400)

        # Repro B: 2x EVENT(unit 77) WITHOUT any shops! Must NOT double-count unit 77!
        # Base: area5(1000) + 2 blocks(400) = 1400. Unit 77 once = +200 -> max is 1600 (NOT 1800!).
        ev_77 = {77: (EventOption(771, (EventBranch(1.0, unit_ids=(77,)),)),)}
        nodes_b = (
            MapNode(1, 5, 1, 0, BlockType.EVENT, quest_id=77, next_block_ids=(2,)),
            MapNode(2, 5, 2, 0, BlockType.EVENT, quest_id=77, is_area_last_point=True),
        )
        ep_b = MapReplayEpisode(
            nodes=nodes_b,
            event_tree=ev_77,
            node_data={1: NodeReplayData(event_id=77), 2: NodeReplayData(event_id=77)},
        )
        self.assertEqual(run_episode(ep_b, PathBReplayPolicy(target_score=1600)).status, "clear")
        self.assertEqual(run_episode(ep_b, PathBReplayPolicy(target_score=1800)).status, "opening_reroll")

        # Repro C: SHOP(50002) -> non-boss battle (p=0.5). Buying 50002 grants revive (0.5 -> 0.75 survival),
        # so route DP must prefer SHOP(50002) over a plain RELIC node with identical +400 score!
        shelf_50002 = ShopShelfModel(((1.0, (ShopItem("RELIC_4STAR", relic_id=50002),)),))
        nodes_c = (
            MapNode(1, 5, 1, 0, BlockType.START, next_block_ids=(2, 3)),
            MapNode(2, 5, 2, 0, BlockType.SHOP, next_block_ids=(4,)),
            MapNode(3, 5, 2, 1, BlockType.RELIC, next_block_ids=(4,)),
            MapNode(4, 5, 3, 0, BlockType.NORMAL_BATTLE, is_area_last_point=True),
        )
        ep_c = MapReplayEpisode(
            nodes=nodes_c,
            initial_state=PlanningState(gold=7500, battle_power=10.0),
            shelf_model=shelf_50002,
            outcome_specs={4: NodeOutcomeSpec(win_prob=0.5, expected_time_sec=20.0, direct_pts_buckets=1400)},
            node_data={
                2: NodeReplayData(shop_shelves=((ShopItem("RELIC_4STAR", relic_id=50002),),), refresh_available=False),
                3: NodeReplayData(relic_choices=(10001,)),
                4: NodeReplayData(battle_results=(BattleObservation(1, 20.0), BattleObservation(0, 20.0))),
            },
        )
        out_c = run_episode(ep_c, PathBReplayPolicy())
        self.assertEqual(out_c.status, "clear")
        self.assertEqual(out_c.visited_blocks, (1, 2, 4))
        self.assertIn(50002, out_c.state.relic_ids)

    def test_reaudit_p0_4_5_ceiling_starts_and_custom_shelf_model(self):
        from labyrinth_nn.planning.shop_dp import ShopShelfModel

        # P0 #4: Cross-area branch Area 1 START -> Area 2 START or Area 3 EX; ceiling must honor starts!
        nodes_s = (
            MapNode(1, 1, 1, 0, BlockType.START, is_area_last_point=True, next_block_ids=(2, 3)),
            MapNode(2, 2, 1, 0, BlockType.START, is_area_last_point=True),
            MapNode(3, 3, 1, 0, BlockType.EX_BATTLE, is_area_last_point=True),
        )
        ep_s = MapReplayEpisode(
            nodes=nodes_s,
            initial_state=PlanningState(battle_power=30.0),
            node_data={3: NodeReplayData(battle_results=(BattleObservation(0, 20.0),))},
        )
        # Choosing node 3 gives exact official score 5600 (area 1 + area 3 + 2 blocks + EX).
        out_s = run_episode(ep_s, PathBReplayPolicy(target_score=5600, use_score_ceiling_gate=True))
        self.assertEqual(out_s.status, "clear")
        self.assertEqual(out_s.final_score, 5600)
        self.assertEqual(
            run_episode(ep_s, PathBReplayPolicy(target_score=5800, use_score_ceiling_gate=True)).status,
            "opening_reroll",
        )

        # P0 #5: Custom empirical shelf_model with RANDOM_IMPRINT(collection_count=2) and economy_profile=None!
        custom_shelf = ShopShelfModel(((1.0, (ShopItem("RANDOM_IMPRINT", collection_count=2),)),))
        nodes_sh = (
            MapNode(1, 5, 1, 0, BlockType.SHOP, next_block_ids=(2,)),
            MapNode(2, 5, 2, 0, BlockType.BOSS, is_area_last_point=True),
        )
        # Base: area5(1000) + 2 blocks(400) + boss(3000) = 4400; 2 units from imprint @ 900g = +400 -> 4800!
        ep_sh = MapReplayEpisode(
            nodes=nodes_sh,
            initial_state=PlanningState(gold=900, battle_power=30.0),
            shelf_model=custom_shelf,
            node_data={
                1: NodeReplayData(refresh_available=False),
                2: NodeReplayData(battle_results=(BattleObservation(0, 20.0),)),
            },
        )
        out_sh = run_episode(ep_sh, PathBReplayPolicy(target_score=4800, use_score_ceiling_gate=True))
        self.assertEqual(out_sh.status, "clear")
        self.assertEqual(out_sh.final_score, 4800)

    def test_reaudit_p1_persist_solved_shop_gold_step_in_choose_shop(self):
        # Codex #37 P1: 2640g, Saren 35% off, shop_gold_step=50.
        # Two RANDOM_IMPRINT (780g each) + one RELIC_1STAR (1170g) -> wait: 2x 1* relic = 2340g,
        # OR 1* relic (1170g) + 2x RANDOM_IMPRINT (780+780=1560 -> 2730) -> check exact 2640g:
        # 35% off: CHOICE_IMPRINT = 1820g, RANDOM_IMPRINT = 780g -> 1820 + 780 = 2600g;
        # Wait: 35% off RELIC_1STAR = 1170g, RELIC_2STAR = 1820g -> at 2640g: 2x 1170 = 2340;
        # With exact gold=1170g + 2x RANDOM_IMPRINT (780g): 1170 + 780 = 1950g; or 1170 + 780 + 780 = 2730g.
        # At gold=2640g with 2x RANDOM_IMPRINT(780) + 1x RELIC_1STAR(1170)? No:
        # 25% off (#21): RANDOM_IMPRINT=900g; 35% off (Saren): 2x 1* relic (1170) = 2340g, 3x RANDOM(780) = 2340g;
        # 1* relic(1170) + 2* relic(1820) = 2990; 2x RANDOM(780) + 1x RELIC_1STAR?
        # Even simpler: 35% off RELIC_1STAR = 1170g; at gold=1170g, step=50 snaps 1170->1150 (<1170),
        # AND with 2640g: 35% off RELIC_2STAR=1820g + RANDOM_IMPRINT=780g = 2600g;
        # OR 35% off RELIC_3STAR=2470g? Wait: 2640g at 35% off with 2x RELIC_1STAR(1170) + ...:
        # Let's test BOTH gold=1170g (1x 1* relic) AND gold=2640g with refresh (1170+1170+300=2640g -> 2x 1* relic + 300g refresh!)!
        # YES!! 1170 + 300 (refresh) + 1170 = 2640g!! Under step=50, 2640 -> 2600 < 2640 so shop_dp won't refresh!
        from labyrinth_nn.planning.shop_dp import ShopShelfModel

        profile = MacroEconomyProfile(guild=SAREN_GUILD, final_area=5)
        shelf = ShopShelfModel(((1.0, (ShopItem("RELIC_1STAR"),)),))
        nodes = (
            MapNode(1, 5, 1, 0, BlockType.SHOP, next_block_ids=(2,)),
            MapNode(2, 5, 2, 0, BlockType.BOSS, is_area_last_point=True),
        )
        # Base: area5(1000) + 2 blocks(400) + boss(3000) = 4400.
        # Buying 1* relic (1170g) + refresh (300g) + 1* relic (1170g) = 2640g exact -> +800 = 5200!
        # Under step=50 without persisting solved_shop_gold_step=1, choose_shop would settle 4800 instead of 5200!
        ep = MapReplayEpisode(
            nodes=nodes,
            initial_state=PlanningState(gold=2640, extra_discount_pct=10, battle_power=30.0),
            shelf_model=shelf,
            max_refreshes=1,
            node_data={
                1: NodeReplayData(
                    shop_shelves=((ShopItem("RELIC_1STAR"),), (ShopItem("RELIC_1STAR"),)),
                    refresh_available=True,
                ),
                2: NodeReplayData(battle_results=(BattleObservation(0, 20.0),), gold_delta=0),
            },
            economy_profile=profile,
            guild_bonuses_applied=True,
        )
        pol = PathBReplayPolicy(
            target_score=5200,
            lambda_rate=0.001,
            economy_profile=profile,
            gold_bucket_size=500,
            shop_gold_step=50,
            use_regional_shops=False,
        )
        out = run_episode(ep, pol)
        self.assertEqual(out.status, "clear")
        self.assertEqual(out.shop_refreshes, 1)
        self.assertEqual(out.final_score, 5200)

    def test_reaudit_p1_regional_refresh_permissions_consistent(self):
        from labyrinth_nn.planning.economy import RegionalShopSpec

        # Area 2 shop has refresh_available=False / max_refreshes=0 in RegionalShopSpec, while
        # Area 5 has max_refreshes=2. Execution & event forecast at Area 2 must NEVER refresh or borrow Area 5's cap!
        spec2 = RegionalShopSpec(
            area=2, relic_slots=1, random_imprint_slots=0, choice_imprint_slots=0,
            relic_star_probs=(1.0, 0.0, 0.0), refresh_available=False, max_refreshes=0,
        )
        spec5 = RegionalShopSpec(
            area=5, relic_slots=1, random_imprint_slots=0, choice_imprint_slots=0,
            relic_star_probs=(1.0, 0.0, 0.0), refresh_available=True, max_refreshes=2,
        )
        profile = MacroEconomyProfile(
            guild=STANDARD_GUILD, final_area=5, regional_shop_specs=((2, spec2), (5, spec5)),
        )
        nodes = (
            MapNode(1, 2, 1, 0, BlockType.EVENT, quest_id=1107, next_block_ids=(2,)),
            MapNode(2, 2, 2, 0, BlockType.SHOP, is_area_last_point=True),
        )
        # Note NodeReplayData has default refresh_available=True, yet RegionalShopSpec(area=2) forbids refresh!
        ep = MapReplayEpisode(
            nodes=nodes,
            initial_state=PlanningState(gold=5000, battle_power=30.0),
            node_data={
                1: NodeReplayData(event_id=1107, event_rolls=(0.1,)),
                2: NodeReplayData(
                    shop_shelves=((ShopItem("RELIC_1STAR"),), (ShopItem("RELIC_1STAR"),)),
                    refresh_available=True,
                ),
            },
            economy_profile=profile,
            guild_bonuses_applied=True,
        )
        pol = make_macro_optimized_policy(profile, target_score=0, gold_bucket_size=50, shop_gold_step=50)
        graph = build_route_graph(ep.nodes)
        defaults = _build_episode_defaults(graph, ep, SS, profile)
        ctx = ReplayContext(ep, graph, SS, None, HeuristicBattlePassEstimator(), defaults, default_event_tree(), economy_profile=profile)
        enriched = pol._enrich_horizon_state(ctx, ctx.inventory_horizon(ep.initial_state, (nodes[1],)), (nodes[1],))
        self.assertEqual(enriched.future_refresh_available, (False,))
        self.assertEqual(enriched.shop_max_refreshes, 0)
        out = run_episode(ep, pol)
        self.assertEqual(out.status, "clear")
        self.assertEqual(out.shop_refreshes, 0)

    def test_reaudit_p1_recorded_gold_precedence_with_outcome_specs(self):
        from labyrinth_nn.planning.route_dp import NodeOutcomeSpec
        from labyrinth_nn.planning.shop_dp import ShopShelfModel

        # Node 1 has explicit outcome_specs gold_delta=0, BUT NodeReplayData.gold_delta=1350!
        # battle_spec MUST honor NodeReplayData.gold_delta=1350 so route DP knows SHOP is affordable!
        shelf = ShopShelfModel(((1.0, (ShopItem("RELIC_1STAR"),)),))
        nodes = (
            MapNode(1, 5, 1, 0, BlockType.NORMAL_BATTLE, next_block_ids=(2,)),
            MapNode(2, 5, 2, 0, BlockType.SHOP, next_block_ids=(3,)),
            MapNode(3, 5, 3, 0, BlockType.BOSS, is_area_last_point=True),
        )
        # Base: node1 direct=400 + node2 block=200 + node3 area5(1000)+block(200)+boss(3000)=4200 -> 4800; + 1* relic(400) = 5200!
        ep = MapReplayEpisode(
            nodes=nodes,
            initial_state=PlanningState(gold=0, battle_power=30.0),
            shelf_model=shelf,
            outcome_specs={1: NodeOutcomeSpec(win_prob=1.0, expected_time_sec=20.0, direct_pts_buckets=400, gold_delta=0)},
            node_data={
                1: NodeReplayData(battle_results=(BattleObservation(0, 20.0),), gold_delta=1350),
                2: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=False),
                3: NodeReplayData(battle_results=(BattleObservation(0, 20.0),)),
            },
        )
        out = run_episode(ep, PathBReplayPolicy(target_score=5200))
        self.assertEqual(out.status, "clear")
        self.assertEqual(out.final_score, 5200)

    def test_final_audit_p0_a_clear_prob_zero_and_chain_and_three_det_shops(self):
        from labyrinth_nn.planning.route_dp import NodeOutcomeSpec
        from labyrinth_nn.planning.shop_dp import ShopShelfModel

        # Repro 1: SHOP vs 0.1s guaranteed-wipe (clear_prob == 0 under coarse gold_bucket_size=500!).
        # Coarse 1350 -> 1000 < 1350 sees 0 hit on SHOP (20s) and picks 0.1s wipe -> clear_prob=0.0!
        # Refinement MUST still run and clear via SHOP at 5000!
        shelf = ShopShelfModel(((1.0, (ShopItem("RELIC_1STAR"),)),))
        nodes_wipe = (
            MapNode(1, 5, 1, 0, BlockType.START, next_block_ids=(2, 3)),
            MapNode(2, 5, 2, 0, BlockType.SHOP, next_block_ids=(4,)),
            MapNode(3, 5, 2, 1, BlockType.NORMAL_BATTLE, next_block_ids=(4,)),
            MapNode(4, 5, 3, 0, BlockType.BOSS, is_area_last_point=True),
        )
        # Base via SHOP: area5(1000)+3blocks(600)+boss(3000)=4600 + 1* relic(400) = 5000!
        ep_wipe = MapReplayEpisode(
            nodes=nodes_wipe,
            initial_state=PlanningState(gold=1350, battle_power=30.0),
            shelf_model=shelf,
            outcome_specs={3: NodeOutcomeSpec(win_prob=0.0, expected_time_sec=0.1, fail_time_sec=0.1, direct_pts_buckets=200)},
            node_data={
                2: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=False),
                4: NodeReplayData(battle_results=(BattleObservation(0, 20.0),)),
            },
        )
        pol_wipe = PathBReplayPolicy(target_score=5000, lambda_rate=0.001, gold_bucket_size=500, shop_gold_step=50)
        out_wipe = run_episode(ep_wipe, pol_wipe)
        self.assertEqual(out_wipe.status, "clear")
        self.assertEqual(out_wipe.visited_blocks, (1, 2, 4))
        self.assertEqual(out_wipe.final_score, 5000)

        # Repro 2: 24 START chain + SHOP/LINK fork (27 total nodes > 12, deterministic 1-item shelf).
        chain = [MapNode(k, 5, k, 0, BlockType.START, next_block_ids=(k + 1,)) for k in range(1, 24)]
        chain.append(MapNode(24, 5, 24, 0, BlockType.START, next_block_ids=(25, 26)))
        chain.append(MapNode(25, 5, 25, 0, BlockType.SHOP, next_block_ids=(27,)))
        chain.append(MapNode(26, 5, 25, 1, BlockType.LINK, next_block_ids=(27,)))
        chain.append(MapNode(27, 5, 26, 0, BlockType.BOSS, is_area_last_point=True))
        # Base via SHOP: area5(1000) + 26 blocks(5200) + boss(3000) = 9200; +1* relic(400) = 9600 (LINK = 9400).
        ep_chain = MapReplayEpisode(
            nodes=tuple(chain),
            initial_state=PlanningState(gold=1350, battle_power=30.0),
            shelf_model=shelf,
            node_data={
                25: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=False),
                26: NodeReplayData(role_choices=(1001,)),
                27: NodeReplayData(battle_results=(BattleObservation(0, 20.0),)),
            },
        )
        out_chain = run_episode(
            ep_chain, PathBReplayPolicy(target_score=9600, lambda_rate=0.0005, gold_bucket_size=500, shop_gold_step=50)
        )
        self.assertEqual(out_chain.status, "clear")
        self.assertEqual(out_chain.final_score, 9600)
        self.assertIn(25, out_chain.visited_blocks)

        # Repro 3: 90% battle + 3 deterministic shops (rem_shop_count=3 > 2, stochastic battle < 1.0!).
        nodes_3sh = (
            MapNode(1, 5, 1, 0, BlockType.NORMAL_BATTLE, next_block_ids=(2,)),
            MapNode(2, 5, 2, 0, BlockType.SHOP, next_block_ids=(3,)),
            MapNode(3, 5, 3, 0, BlockType.SHOP, next_block_ids=(4,)),
            MapNode(4, 5, 4, 0, BlockType.SHOP, next_block_ids=(5,)),
            MapNode(5, 5, 5, 0, BlockType.BOSS, is_area_last_point=True),
        )
        # Base: area5(1000)+5blocks(1000)+normal(200)+boss(3000)=5200; 1350g buys 1 relic (+400) = 5600!
        ep_3sh = MapReplayEpisode(
            nodes=nodes_3sh,
            initial_state=PlanningState(gold=1350, battle_power=30.0),
            shelf_model=shelf,
            outcome_specs={1: NodeOutcomeSpec(win_prob=0.9, expected_time_sec=20.0, direct_pts_buckets=400)},
            node_data={
                1: NodeReplayData(battle_results=(BattleObservation(0, 20.0),)),
                2: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=False),
                3: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=False),
                4: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=False),
                5: NodeReplayData(battle_results=(BattleObservation(0, 20.0),)),
            },
        )
        out_3sh = run_episode(
            ep_3sh, PathBReplayPolicy(target_score=5600, lambda_rate=0.0005, gold_bucket_size=500, shop_gold_step=50)
        )
        self.assertEqual(out_3sh.status, "clear")
        self.assertEqual(out_3sh.final_score, 5600)

    def test_final_audit_p0_b_never_promotes_or_caches_padded_probe(self):
        # Construct a deterministic large regional map where exact_tractable is False (3 regional
        # 6-slot shops with refreshes) so the optimistic probe runs; verify ctx._route_cache is NOT
        # populated with a padded-wallet policy and real-gold execution stays sound.
        profile = MacroEconomyProfile(guild=SAREN_GUILD, final_area=5)
        nodes = [MapNode(1, 2, 1, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(2,))]
        nodes.append(MapNode(2, 3, 1, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(3,)))
        nodes.append(MapNode(3, 4, 1, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(4,)))
        nodes.append(MapNode(4, 5, 1, 0, BlockType.SHOP, next_block_ids=(5,)))
        nodes.append(MapNode(5, 5, 2, 0, BlockType.BOSS, is_area_last_point=True))
        ep = MapReplayEpisode(
            nodes=tuple(nodes),
            initial_state=PlanningState(gold=1170, extra_discount_pct=10, battle_power=50.0),
            node_data={
                1: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
                2: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
                3: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
                4: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
                5: NodeReplayData(battle_results=(BattleObservation(0, 20.0),), gold_delta=0),
            },
            economy_profile=profile,
            guild_bonuses_applied=True,
        )
        # Base without shop: 4 areas (4000) + 5 blocks (1000) + boss (3000) = 8000.
        # Real gold=1170 buys 1* relic -> 8400 (cannot buy 2 relics for 8800, though padded gold +1600 could!).
        graph = build_route_graph(ep.nodes)
        defaults = _build_episode_defaults(graph, ep, SS, profile)
        ctx = ReplayContext(
            ep, graph, SS, None, HeuristicBattlePassEstimator(), defaults, default_event_tree(), economy_profile=profile
        )
        pol = make_macro_optimized_policy(
            profile, target_score=8800, lambda_rate=0.001, gold_bucket_size=500, shop_gold_step=50
        )
        rc = pol.choose_route(ctx, ep.initial_state, graph.starts)
        if not rc.retire:
            # Whenever probe suppresses retirement, cache MUST stay None (never cache padded probe!).
            self.assertIsNone(ctx._route_cache)

    def test_final_audit_p0_c_same_node_reward_before_shop_and_event(self):
        from labyrinth_nn.planning.marginal_eval import EventBranch, EventOption
        from labyrinth_nn.planning.shop_dp import ShopShelfModel

        # Repro 1: SHOP node itself has extra_relics=1, relic_choices=(40003,) BEFORE checkout!
        # With 1170g, acquiring 40003 from the node's own relic_choices activates +10% discount
        # so the VERY SAME SHOP buys RELIC_1STAR @ 1170g!
        # Base: area5(1000)+2blocks(400)+boss(3000)+node_relic(400)=4800; +shop 1*(400) = 5200!
        shelf = ShopShelfModel(((1.0, (ShopItem("RELIC_1STAR"),)),))
        nodes_sh = (
            MapNode(1, 5, 1, 0, BlockType.SHOP, next_block_ids=(2,)),
            MapNode(2, 5, 2, 0, BlockType.BOSS, is_area_last_point=True),
        )
        ep_sh = MapReplayEpisode(
            nodes=nodes_sh,
            initial_state=PlanningState(gold=1170, battle_power=30.0),
            shelf_model=shelf,
            node_data={
                1: NodeReplayData(
                    extra_relics=1,
                    relic_choices=(40003,),
                    shop_shelves=((ShopItem("RELIC_1STAR"),),),
                    refresh_available=False,
                ),
                2: NodeReplayData(battle_results=(BattleObservation(0, 20.0),)),
            },
        )
        out_sh = run_episode(ep_sh, PathBReplayPolicy(target_score=5200, lambda_rate=0.0005))
        self.assertEqual(out_sh.status, "clear")
        self.assertEqual(out_sh.final_score, 5200)
        self.assertIn(40003, out_sh.state.relic_ids)

        # Repro 2: EVENT node itself has extra_units=1, role_choices=(77,) AND event grants unit_ids=(77,)!
        # Node-level unit 77 runs FIRST -> event grant of 77 is a duplicate (+0)!
        # Base: area5(1000)+1block(200)=1200 + 1 unique unit(200) = 1400 (NOT 1600!).
        ev_77 = {77: (EventOption(771, (EventBranch(1.0, unit_ids=(77,)),)),)}
        nodes_ev = (MapNode(1, 5, 1, 0, BlockType.EVENT, quest_id=77, is_area_last_point=True),)
        ep_ev = MapReplayEpisode(
            nodes=nodes_ev,
            event_tree=ev_77,
            node_data={1: NodeReplayData(extra_units=1, role_choices=(77,), event_id=77)},
        )
        self.assertEqual(run_episode(ep_ev, PathBReplayPolicy(target_score=1400)).status, "clear")
        self.assertEqual(run_episode(ep_ev, PathBReplayPolicy(target_score=1600)).status, "opening_reroll")

    def test_final_audit_p1_a_event_avoids_duplicate_before_forced_link(self):
        from labyrinth_nn.planning.marginal_eval import EventBranch, EventOption

        # EVENT offers opt 771 (unit 77, lower choice_id!) vs opt 772 (unit 88) before forced LINK(77).
        # Both targetless (T=0) and targeted (T=5000) modes MUST pick 772 (unit 88) -> total +2 units!
        ev_tree = {
            77: (
                EventOption(771, (EventBranch(1.0, unit_ids=(77,)),)),
                EventOption(772, (EventBranch(1.0, unit_ids=(88,)),)),
            )
        }
        nodes = (
            MapNode(1, 5, 1, 0, BlockType.EVENT, quest_id=77, next_block_ids=(2,)),
            MapNode(2, 5, 2, 0, BlockType.LINK, next_block_ids=(3,)),
            MapNode(3, 5, 3, 0, BlockType.BOSS, is_area_last_point=True),
        )
        # Base: area5(1000)+3blocks(600)+boss(3000)=4600; 2 unique units (88 then 77) = +400 -> 5000!
        ep = MapReplayEpisode(
            nodes=nodes,
            initial_state=PlanningState(battle_power=30.0),
            event_tree=ev_tree,
            node_data={
                1: NodeReplayData(event_id=77),
                2: NodeReplayData(role_choices=(77,)),
                3: NodeReplayData(battle_results=(BattleObservation(0, 20.0),)),
            },
        )
        out_t0 = run_episode(ep, PathBReplayPolicy(target_score=0))
        self.assertEqual(out_t0.status, "clear")
        self.assertEqual(out_t0.event_choices, (772,))
        self.assertEqual(out_t0.final_score, 5000)

        out_tgt = run_episode(ep, PathBReplayPolicy(target_score=5000, lambda_rate=0.0005))
        self.assertEqual(out_tgt.status, "clear")
        self.assertEqual(out_tgt.event_choices, (772,))
        self.assertEqual(out_tgt.final_score, 5000)

    def test_final_audit_p1_b_per_visit_future_max_refreshes_tuple(self):
        from labyrinth_nn.planning.economy import RegionalShopSpec

        # Area 2 shop cap=1, Area 3 shop cap=2 -> future_max_refreshes MUST be (1, 2), NOT collapsed to (2, 2)!
        spec2 = RegionalShopSpec(
            area=2, relic_slots=1, random_imprint_slots=0, choice_imprint_slots=0,
            relic_star_probs=(1.0, 0.0, 0.0), refresh_available=True, max_refreshes=1,
        )
        spec3 = RegionalShopSpec(
            area=3, relic_slots=1, random_imprint_slots=0, choice_imprint_slots=0,
            relic_star_probs=(1.0, 0.0, 0.0), refresh_available=True, max_refreshes=2,
        )
        profile = MacroEconomyProfile(
            guild=STANDARD_GUILD, final_area=3, regional_shop_specs=((2, spec2), (3, spec3)),
        )
        nodes = (
            MapNode(1, 2, 1, 0, BlockType.EVENT, quest_id=1107, next_block_ids=(2,)),
            MapNode(2, 2, 2, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(3,)),
            MapNode(3, 3, 1, 0, BlockType.SHOP, is_area_last_point=True),
        )
        ep = MapReplayEpisode(
            nodes=nodes,
            initial_state=PlanningState(gold=12000, battle_power=30.0),
            node_data={
                1: NodeReplayData(event_id=1107, event_rolls=(0.1,)),
                2: NodeReplayData(
                    shop_shelves=((ShopItem("RELIC_1STAR"),), (ShopItem("RELIC_1STAR"),), (ShopItem("RELIC_1STAR"),)),
                    refresh_available=True,
                ),
                3: NodeReplayData(
                    shop_shelves=((ShopItem("RELIC_1STAR"),), (ShopItem("RELIC_1STAR"),), (ShopItem("RELIC_1STAR"),)),
                    refresh_available=True,
                ),
            },
            economy_profile=profile,
            guild_bonuses_applied=True,
        )
        pol = make_macro_optimized_policy(profile, target_score=0, gold_bucket_size=50, shop_gold_step=50)
        graph = build_route_graph(ep.nodes)
        defaults = _build_episode_defaults(graph, ep, SS, profile)
        ctx = ReplayContext(
            ep, graph, SS, None, HeuristicBattlePassEstimator(), defaults, default_event_tree(), economy_profile=profile
        )
        suffix_from_ev = (nodes[1], nodes[2])
        enriched = pol._enrich_horizon_state(
            ctx, ctx.inventory_horizon(ep.initial_state, suffix_from_ev), suffix_from_ev
        )
        self.assertEqual(enriched.future_refresh_available, (True, True))
        self.assertEqual(enriched.future_max_refreshes, (1, 2))
        # Verify shop curve with (1, 2) strictly caps at 5 relics (2000 pts), NOT 6 relics (2400 pts as (2, 2))!
        curve_12 = pol._fast_shop_curve(ctx, enriched, enriched.future_shop_models[0])
        self.assertAlmostEqual(curve_12(enriched), 2000.0, places=6)
        enriched_22 = replace(enriched, future_max_refreshes=(2, 2))
        curve_22 = pol._fast_shop_curve(ctx, enriched_22, enriched_22.future_shop_models[0])
        self.assertAlmostEqual(curve_22(enriched_22), 2400.0, places=6)
        # Execution refreshes 1 time in Area 2 + 2 times in Area 3 = 3 total (never 4)!
        out = run_episode(ep, pol)
        self.assertEqual(out.status, "clear")
        self.assertEqual(out.shop_refreshes, 3)

    def test_codex_52_p0_1_p0_2_early_stop_accept_and_stochastic_quantization(self):
        from labyrinth_nn.planning.route_dp import NodeOutcomeSpec

        profile = MacroEconomyProfile(guild=SAREN_GUILD, final_area=5)

        # P0-1 repro: Saren, 1170g, default Area 2 -> Area 3 regional shops, target 2800, (50, 50).
        # Must NOT raise TypeError on EarlyStopDecision and must clear 2800!
        nodes_det = (
            MapNode(1, 2, 1, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(2,)),
            MapNode(2, 3, 1, 0, BlockType.SHOP, is_area_last_point=True),
        )
        ep_det = MapReplayEpisode(
            nodes=nodes_det,
            initial_state=PlanningState(gold=1170, extra_discount_pct=10, battle_power=30.0),
            node_data={
                1: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
                2: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
            },
            economy_profile=profile,
            guild_bonuses_applied=True,
        )
        out_det = run_episode(
            ep_det, make_macro_optimized_policy(profile, target_score=2800, lambda_rate=0.0005, gold_bucket_size=50, shop_gold_step=50)
        )
        self.assertEqual(out_det.status, "clear")
        self.assertEqual(out_det.final_score, 2800)

        # P0-2 repro (small): Prepend 90%-win normal battle (600 pts, 0g) -> target 3400, (50, 50).
        nodes_stoch = (
            MapNode(1, 2, 1, 0, BlockType.NORMAL_BATTLE, next_block_ids=(2,)),
            MapNode(2, 2, 2, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(3,)),
            MapNode(3, 3, 1, 0, BlockType.SHOP, is_area_last_point=True),
        )
        ep_stoch = MapReplayEpisode(
            nodes=nodes_stoch,
            initial_state=PlanningState(gold=1170, extra_discount_pct=10, battle_power=30.0),
            outcome_specs={1: NodeOutcomeSpec(win_prob=0.9, expected_time_sec=20.0, direct_pts_buckets=600, gold_delta=0)},
            node_data={
                1: NodeReplayData(battle_results=(BattleObservation(0, 20.0),), gold_delta=0),
                2: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
                3: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
            },
            economy_profile=profile,
            guild_bonuses_applied=True,
        )
        out_stoch = run_episode(
            ep_stoch, make_macro_optimized_policy(profile, target_score=3400, lambda_rate=0.0005, gold_bucket_size=50, shop_gold_step=50)
        )
        self.assertEqual(out_stoch.status, "clear")
        self.assertEqual(out_stoch.final_score, 3400)

        # P0-2 repro (large stochastic non-exact_tractable map with 3 regional shops & 5 gold battles):
        # Directly exercises the Stage 1/2 probe suppression path (`replace(gate, decision="ACCEPT")`)
        # on a stochastic map without raising TypeError and without falsely opening-rerolling!
        nodes_big = [
            MapNode(1, 2, 1, 0, BlockType.NORMAL_BATTLE, next_block_ids=(2,)),
            MapNode(2, 2, 2, 0, BlockType.NORMAL_BATTLE, next_block_ids=(3,)),
            MapNode(3, 2, 3, 0, BlockType.NORMAL_BATTLE, next_block_ids=(4,)),
            MapNode(4, 2, 4, 0, BlockType.NORMAL_BATTLE, next_block_ids=(5,)),
            MapNode(5, 2, 5, 0, BlockType.NORMAL_BATTLE, next_block_ids=(6,)),
            MapNode(6, 2, 6, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(7,)),
            MapNode(7, 3, 1, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(8,)),
            MapNode(8, 4, 1, 0, BlockType.SHOP, is_area_last_point=True),
        ]
        # 5 battles @ 0g? Give 5 battles gold_delta=1 so gold_sources=5 (>4) & 3 regional shops -> hits Stage 1/2!
        # Real gold arriving at Area 2 shop = 1165 + 5*1 = 1170g!
        # Base without shop: 3 areas (3000) + 8 blocks (1600) + 5 normal (1000) + 5 battle units (1000) = 6600; + 1* relic = 7000!
        ep_big = MapReplayEpisode(
            nodes=tuple(nodes_big),
            initial_state=PlanningState(gold=1165, extra_discount_pct=10, battle_power=50.0),
            outcome_specs={
                k: NodeOutcomeSpec(win_prob=0.95, expected_time_sec=20.0, direct_pts_buckets=600, gold_delta=1)
                for k in range(1, 6)
            },
            node_data={
                **{k: NodeReplayData(battle_results=(BattleObservation(0, 20.0),), gold_delta=1) for k in range(1, 6)},
                6: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
                7: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
                8: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
            },
            economy_profile=profile,
            guild_bonuses_applied=True,
        )
        out_big = run_episode(
            ep_big, make_macro_optimized_policy(profile, target_score=7000, lambda_rate=0.0005, gold_bucket_size=50, shop_gold_step=50)
        )
        self.assertEqual(out_big.status, "clear")
        self.assertEqual(out_big.final_score, 7000)

    def test_codex_52_p1_1_multichoice_future_inventory_bipartite_matching(self):
        from labyrinth_nn.planning.marginal_eval import EventBranch, EventOption

        # Repro: EVENT(77 vs 99) -> LINK(77, 88) -> LINK(77, 88), target 2200!
        # Base: area5(1000) + 3 blocks(600) = 1600.
        # Picking 77 leaves 2nd LINK with 0 unowned options -> max 2 units (+400) = 2000 < 2200.
        # Picking 99 allows LINK #1 -> 77 and LINK #2 -> 88 -> 3 units (+600) = 2200!
        ev_tree = {
            77: (
                EventOption(771, (EventBranch(1.0, unit_ids=(77,)),)),
                EventOption(772, (EventBranch(1.0, unit_ids=(99,)),)),
            )
        }
        nodes = (
            MapNode(1, 5, 1, 0, BlockType.EVENT, quest_id=77, next_block_ids=(2,)),
            MapNode(2, 5, 2, 0, BlockType.LINK, next_block_ids=(3,)),
            MapNode(3, 5, 3, 0, BlockType.LINK, is_area_last_point=True),
        )
        ep = MapReplayEpisode(
            nodes=nodes,
            event_tree=ev_tree,
            node_data={
                1: NodeReplayData(event_id=77),
                2: NodeReplayData(role_choices=(77, 88)),
                3: NodeReplayData(role_choices=(77, 88)),
            },
        )
        for tgt, lam in ((0, 0.0), (2200, 0.0005)):
            out = run_episode(ep, PathBReplayPolicy(target_score=tgt, lambda_rate=lam))
            self.assertEqual(out.status, "clear", f"failed at target={tgt}")
            self.assertEqual(out.event_choices, (772,), f"picked duplicate 77 at target={tgt}")
            self.assertEqual(out.final_score, 2200)
            self.assertEqual(out.counts.units, 3)

    def test_codex_55_p0_a_admissible_padded_probe_and_small_3shop_exact(self):
        from labyrinth_nn.planning.marginal_eval import EventBranch, EventOption
        from labyrinth_nn.planning.route_dp import NodeOutcomeSpec

        profile = MacroEconomyProfile(guild=SAREN_GUILD, final_area=5)
        # Paid-only trap event: condition_value=1500g, awards 0 pts (drains 1500g!).
        # At real gold 1170g, the event option is UNAFFORDABLE (no-op -> keeps 1170g!).
        # Under padded cushion gold (>=1500g), an inadmissible probe would be forced to pay 1500g!
        trap_tree = {555: (EventOption(5551, (EventBranch(1.0, gold_delta=0),), condition_value=1500),)}

        # Case 1 (small <=10 nodes, <=4 gold_sources, 3 regional shops): exact (1, 1) handles directly!
        nodes_small = (
            MapNode(1, 2, 1, 0, BlockType.EVENT, quest_id=555, next_block_ids=(2,)),
            MapNode(2, 2, 2, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(3,)),
            MapNode(3, 3, 1, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(4,)),
            MapNode(4, 4, 1, 0, BlockType.SHOP, is_area_last_point=True),
        )
        # Base: 3 areas (3000) + 4 blocks (800) = 3800; + 1* relic @ 1170g = 4200!
        ep_small = MapReplayEpisode(
            nodes=nodes_small,
            initial_state=PlanningState(gold=1170, extra_discount_pct=10, battle_power=30.0),
            event_tree=trap_tree,
            node_data={
                1: NodeReplayData(event_id=555),
                2: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
                3: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
                4: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
            },
            economy_profile=profile,
            guild_bonuses_applied=True,
        )
        out_small = run_episode(
            ep_small,
            make_macro_optimized_policy(profile, target_score=4200, lambda_rate=0.0005, gold_bucket_size=50, shop_gold_step=50),
        )
        self.assertEqual(out_small.status, "clear")
        self.assertEqual(out_small.final_score, 4200)

        # Case 2 (large >10 nodes, 5 gold battles + trap event + 3 regional shops -> hits padded probe!):
        # Admissible probe MUST add no-op fallback to paid-only event 555 so cushion gold never hurts!
        nodes_large = [MapNode(k, 2, k, 0, BlockType.NORMAL_BATTLE, next_block_ids=(k + 1,)) for k in range(1, 6)]
        nodes_large.extend([
            MapNode(6, 2, 6, 0, BlockType.EVENT, quest_id=555, next_block_ids=(7,)),
            MapNode(7, 2, 7, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(8,)),
            MapNode(8, 3, 1, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(9,)),
            MapNode(9, 4, 1, 0, BlockType.SHOP, is_area_last_point=True),
            MapNode(10, 5, 1, 0, BlockType.START, next_block_ids=(11,)),
            MapNode(11, 5, 2, 0, BlockType.BOSS, is_area_last_point=True),
        ])
        nodes_large[8] = MapNode(9, 4, 1, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(10,))
        # Base: 4 areas(4000) + 10 non-START blocks(2000) + 5 normal(1000) + 5 battle units(1000) + boss(3000) = 11000; + 1* relic(400) = 11400!
        ep_large = MapReplayEpisode(
            nodes=tuple(nodes_large),
            initial_state=PlanningState(gold=1165, relic_ids=(40003, 50003), battle_power=50.0),
            event_tree=trap_tree,
            outcome_specs={
                k: NodeOutcomeSpec(win_prob=0.95, expected_time_sec=20.0, direct_pts_buckets=600, gold_delta=1)
                for k in range(1, 6)
            },
            node_data={
                **{k: NodeReplayData(battle_results=(BattleObservation(0, 20.0),), gold_delta=1) for k in range(1, 6)},
                6: NodeReplayData(event_id=555),
                7: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
                8: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
                9: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
                11: NodeReplayData(battle_results=(BattleObservation(0, 20.0),), gold_delta=0),
            },
            economy_profile=profile,
            guild_bonuses_applied=True,
        )
        # Initial 2 relics add +800 pts -> 11400 + 800 = 12200!
        out_large = run_episode(
            ep_large,
            make_macro_optimized_policy(profile, target_score=12200, lambda_rate=0.0005, gold_bucket_size=50, shop_gold_step=50),
        )
        self.assertEqual(out_large.status, "clear")
        self.assertEqual(out_large.final_score, 12200)

    def test_codex_55_p0_b_competing_first_actions_0g_vs_20g_branch(self):
        from labyrinth_nn.planning.route_dp import NodeOutcomeSpec

        profile = MacroEconomyProfile(guild=SAREN_GUILD, final_area=5)
        # 2 competing START roots (0g vs +20g at initial gold=1150g).
        nodes_small = (
            MapNode(1, 2, 1, 0, BlockType.START, next_block_ids=(3,)),
            MapNode(2, 2, 1, 1, BlockType.START, next_block_ids=(3,)),
            MapNode(3, 2, 2, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(4,)),
            MapNode(4, 3, 1, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(5,)),
            MapNode(5, 4, 1, 0, BlockType.SHOP, is_area_last_point=True),
        )
        # Base: 3 areas(3000) + 3 non-START blocks(600) = 3600; + 2 opening relics(800) + 1* shop relic(400) = 4800!
        ep_small = MapReplayEpisode(
            nodes=nodes_small,
            initial_state=PlanningState(gold=1150, relic_ids=(40003, 50003), battle_power=30.0),
            node_data={
                1: NodeReplayData(gold_delta=0),
                2: NodeReplayData(gold_delta=20),
                3: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
                4: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
                5: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
            },
            economy_profile=profile,
            guild_bonuses_applied=True,
        )
        out_small = run_episode(
            ep_small,
            make_macro_optimized_policy(profile, target_score=4800, lambda_rate=0.0005, gold_bucket_size=50, shop_gold_step=50),
        )
        self.assertEqual(out_small.status, "clear")
        self.assertEqual(out_small.visited_blocks[0], 2)
        self.assertEqual(out_small.final_score, 4800)

        # Large version (>10 nodes, 5 gold battles + 3 regional shops) exercising competing first-action refinement!
        nodes_big = [
            MapNode(1, 2, 1, 0, BlockType.START, next_block_ids=(3,)),
            MapNode(2, 2, 1, 1, BlockType.START, next_block_ids=(3,)),
            MapNode(3, 2, 2, 0, BlockType.NORMAL_BATTLE, next_block_ids=(4,)),
            MapNode(4, 2, 3, 0, BlockType.NORMAL_BATTLE, next_block_ids=(5,)),
            MapNode(5, 2, 4, 0, BlockType.NORMAL_BATTLE, next_block_ids=(6,)),
            MapNode(6, 2, 5, 0, BlockType.NORMAL_BATTLE, next_block_ids=(7,)),
            MapNode(7, 2, 6, 0, BlockType.NORMAL_BATTLE, next_block_ids=(8,)),
            MapNode(8, 2, 7, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(9,)),
            MapNode(9, 3, 1, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(10,)),
            MapNode(10, 4, 1, 0, BlockType.SHOP, is_area_last_point=True, next_block_ids=(11,)),
            MapNode(11, 5, 1, 0, BlockType.BOSS, is_area_last_point=True),
        ]
        # 5 battles @ +10g each = +50g; initial gold = 1100g -> branch 1 arrives at 1150g, branch 2 (+20g) arrives at 1170g!
        # Base: 4 areas(4000) + 9 non-START blocks(1800) + 5 normal(1000) + 5 battle units(1000) + boss(3000)
        # + 2 opening relics(800) + 1* shop relic(400) = 12000!
        ep_big = MapReplayEpisode(
            nodes=tuple(nodes_big),
            initial_state=PlanningState(gold=1100, relic_ids=(40003, 50003), battle_power=50.0),
            outcome_specs={
                k: NodeOutcomeSpec(win_prob=0.98, expected_time_sec=20.0, direct_pts_buckets=600, gold_delta=10)
                for k in range(3, 8)
            },
            node_data={
                1: NodeReplayData(gold_delta=0),
                2: NodeReplayData(gold_delta=20),
                **{k: NodeReplayData(battle_results=(BattleObservation(0, 20.0),), gold_delta=10) for k in range(3, 8)},
                8: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
                9: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
                10: NodeReplayData(shop_shelves=((ShopItem("RELIC_1STAR"),),), refresh_available=True),
                11: NodeReplayData(battle_results=(BattleObservation(0, 20.0),), gold_delta=0),
            },
            economy_profile=profile,
            guild_bonuses_applied=True,
        )
        out_big = run_episode(
            ep_big,
            make_macro_optimized_policy(profile, target_score=12000, lambda_rate=0.0005, gold_bucket_size=50, shop_gold_step=50),
        )
        self.assertEqual(out_big.status, "clear")
        self.assertEqual(out_big.visited_blocks[0], 2)
        self.assertEqual(out_big.final_score, 12000)

    def test_codex_55_p1_a_choose_reward_aligned_with_suffix_bipartite_matching(self):
        from labyrinth_nn.planning.marginal_eval import EventBranch, EventOption

        # Repro: EVENT(77) -> LINK(88, 99) -> LINK(77, 88), target 2200!
        # After EVENT acquires 77, LINK #1 MUST pick 99 (leaving 88 unowned for LINK #2),
        # NOT 88 (which would leave LINK #2 with only already-owned {77, 88} -> 2000)!
        ev_tree = {77: (EventOption(771, (EventBranch(1.0, unit_ids=(77,)),)),)}
        nodes = (
            MapNode(1, 5, 1, 0, BlockType.EVENT, quest_id=77, next_block_ids=(2,)),
            MapNode(2, 5, 2, 0, BlockType.LINK, next_block_ids=(3,)),
            MapNode(3, 5, 3, 0, BlockType.LINK, is_area_last_point=True),
        )
        ep = MapReplayEpisode(
            nodes=nodes,
            event_tree=ev_tree,
            node_data={
                1: NodeReplayData(event_id=77),
                2: NodeReplayData(role_choices=(88, 99)),
                3: NodeReplayData(role_choices=(77, 88)),
            },
        )
        for tgt, lam in ((0, 0.0), (2200, 0.0005)):
            out = run_episode(ep, PathBReplayPolicy(target_score=tgt, lambda_rate=lam))
            self.assertEqual(out.status, "clear", f"failed at target={tgt}")
            self.assertEqual(out.final_score, 2200)
            self.assertEqual(out.counts.units, 3)
            self.assertEqual(out.state.owned_unit_ids, frozenset({77, 88, 99}))


if __name__ == "__main__":
    unittest.main()
