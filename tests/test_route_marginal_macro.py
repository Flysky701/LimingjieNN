"""Tests for macro-economy route_dp quantization, marginal_eval macro wiring, and score ceiling soundness."""
from __future__ import annotations

import math
import random
import time
import unittest
from dataclasses import replace

from labyrinth_nn.catalog.schema import ScoreSettings
from labyrinth_nn.planning.economy import (
    DEFAULT_MACRO_ECONOMY,
    GUILD_ECONOMIES,
    LABYRINTH_GUILD,
    MERCURIUS_GUILD,
    MacroEconomyProfile,
    RegionalShopSpec,
    SAREN_GUILD,
    STANDARD_GUILD,
    battle_gold_reward,
    macro_total_collections,
    regional_shelf_models_for_areas,
)
from labyrinth_nn.planning.marginal_eval import (
    BattleExam,
    EVENT_BATTLE_IDS,
    EventBranch,
    EventOption,
    HeuristicBattlePassEstimator,
    OPTIMISTIC_BATTLE_REM_SEC,
    PlanningState,
    ScoreCeilingEstimate,
    award_collections,
    convolve_official_score_pmf,
    default_event_tree,
    estimate_score_ceiling,
    evaluate_event_options,
    evaluate_relic_choices,
    evaluate_role_choices,
    macro_event_tree,
)
from labyrinth_nn.planning.route_dp import (
    BlockType as B,
    MapNode,
    NodeOutcomeSpec,
    WalletOutcome,
    build_route_graph,
    default_node_outcome_specs,
    node_score_counts,
    score_opening_map,
    solve_route_dp,
)
from labyrinth_nn.planning.scoring import (
    DEFAULT_SETTINGS as SS,
    ScoreCounts,
    base_score,
    compute_final_score,
)
from labyrinth_nn.planning.shop_dp import (
    BASE_PRICES,
    ShopDiscountModel,
    ShopItem,
    ShopItemKind,
    ShopShelfModel,
)


def _node(
    block_id: int,
    kind: int = B.START,
    edges: tuple[int, ...] | list[int] = (),
    *,
    area: int = 1,
    col: int | None = None,
    row: int = 0,
    last: bool = False,
    quest: int | None = None,
) -> MapNode:
    return MapNode(
        block_id=block_id,
        area=area,
        column=block_id if col is None else col,
        row=row,
        block_type=kind,
        quest_id=quest,
        next_block_ids=tuple(edges),
        is_area_last_point=last,
    )


def _build_five_area_31_step_map(seed: int = 2026) -> tuple[MapNode, ...]:
    """Build a realistic 5-area 31-column branching DAG with confluence at shops and bosses."""
    rng = random.Random(seed)
    area_cols = (5, 6, 6, 7, 7)
    assert sum(area_cols) == 31

    # Assign block types per (area, col, row) with realistic structure.
    next_id = 1
    grid: list[tuple[int, int, list[tuple[int, int, int | None]]]] = []
    event_pool = (1314, 1315, 1316, 1107, 1105, 1109, 1113, 1117)

    for area, ncols in enumerate(area_cols, start=1):
        for col in range(1, ncols + 1):
            entries: list[tuple[int, int, int | None]] = []
            if area == 1 and col == 1:
                entries.append((next_id, int(B.START), None))
                next_id += 1
            elif area == 3 and col == ncols:
                entries.append((next_id, int(B.BOSS), None))
                next_id += 1
            elif area == 5 and col == ncols:
                entries.append((next_id, int(B.BOSS), None))
                next_id += 1
            elif area in (3, 4, 5) and col == ncols - 2:
                # Mandatory confluence shop in Areas 3, 4, 5.
                entries.append((next_id, int(B.SHOP), None))
                next_id += 1
            elif area == 2 and col == 4:
                # Realistic Area 2 optional shop vs relic fork.
                entries.append((next_id, int(B.SHOP), None))
                next_id += 1
                entries.append((next_id, int(B.RELIC), None))
                next_id += 1
            elif area == 4 and col in (3, 4):
                # Area 4 dual-EX opportunity alongside normal/link options.
                entries.append((next_id, int(B.EX_BATTLE), None))
                next_id += 1
                entries.append((next_id, int(B.NORMAL_BATTLE), None))
                next_id += 1
                entries.append((next_id, int(B.LINK), None))
                next_id += 1
            else:
                nrows = 2 if (col == 1 or col == ncols) else rng.choice((2, 3))
                for _ in range(nrows):
                    roll = rng.random()
                    if roll < 0.30:
                        kind, qid = int(B.NORMAL_BATTLE), None
                    elif roll < 0.45:
                        kind, qid = int(B.EX_BATTLE), None
                    elif roll < 0.65:
                        kind, qid = int(B.LINK), None
                    elif roll < 0.80:
                        kind, qid = int(B.RELIC), None
                    else:
                        kind, qid = int(B.EVENT), rng.choice(event_pool)
                    entries.append((next_id, kind, qid))
                    next_id += 1
            grid.append((area, col, entries))

    nodes: list[MapNode] = []
    for idx, (area, col, entries) in enumerate(grid):
        is_last = idx + 1 == len(grid) or grid[idx + 1][0] != area
        next_ids = [bid for bid, _, _ in grid[idx + 1][2]] if not is_last else []
        for row, (bid, kind, qid) in enumerate(entries):
            if not is_last:
                # Connect to 1..2 adjacent rows in the next column so the DAG has genuine forks.
                if len(next_ids) == 1:
                    edges = tuple(next_ids)
                elif len(entries) == 1:
                    edges = tuple(next_ids)
                else:
                    lo = max(0, min(row, len(next_ids) - 1) - 1)
                    hi = min(len(next_ids), row + 2)
                    edges = tuple(next_ids[lo:hi])
            else:
                edges = ()
            nodes.append(
                MapNode(
                    block_id=bid,
                    area=area,
                    column=col,
                    row=row,
                    block_type=kind,
                    quest_id=qid,
                    next_block_ids=edges,
                    is_area_last_point=is_last,
                )
            )
    return tuple(nodes)


def _simple_shop_event_wallet_model(discount: ShopDiscountModel):
    """Fast stochastic shop/event wallet model with realistic 2-refresh shop spending."""
    p_relic = discount.price(BASE_PRICES[ShopItemKind.RELIC_1STAR])
    p_imp = discount.price(BASE_PRICES[ShopItemKind.RANDOM_IMPRINT])
    p_r3 = discount.price(BASE_PRICES[ShopItemKind.RELIC_3STAR])

    def model(node: MapNode, pts: int, rem: int, charge: bool, wallet: int):
        if node.block_type == B.SHOP:
            if node.area == 4:
                # Area 4: buy up to 6 imprints + up to 3x 3* relics across refreshes.
                buy_imp = min(6, wallet // p_imp)
                after_imp = wallet - buy_imp * p_imp
                buy_r3 = min(3, after_imp // p_r3)
                rem_gold = after_imp - buy_r3 * p_r3
                return (WalletOutcome(buy_imp * 100 + buy_r3 * 200, rem_gold, 1.0),)
            # Areas 2/3/5: stochastic 1* relics + random imprints across up to 2 refreshes.
            outcomes = []
            for prob, max_relics in ((0.6, 6), (0.4, 4)):
                k_r = min(max_relics, wallet // p_relic)
                after_r = wallet - k_r * p_relic
                k_u = min(6, after_r // p_imp)
                rem_gold = after_r - k_u * p_imp
                outcomes.append(WalletOutcome(k_r * 200 + k_u * 100, rem_gold, prob))
            return tuple(outcomes)
        if node.block_type == B.EVENT:
            qid = node.quest_id
            if qid == 1314:
                return (
                    WalletOutcome(200, wallet + 500, 0.375, 2.0),
                    WalletOutcome(400, wallet + 500, 0.1125, 3.0),
                    WalletOutcome(600, wallet, 0.0125, 3.0),
                    WalletOutcome(0, wallet + 500, 0.5, 1.0),
                )
            if qid == 1316:
                return (
                    WalletOutcome(0, wallet + 8000, 0.125, 3.0),
                    WalletOutcome(0, wallet + 500, 0.875, 1.5),
                )
            if qid == 1107:
                if wallet >= 2000:
                    return (WalletOutcome(200, wallet - 2000, 1.0),)
                return (
                    WalletOutcome(0, wallet + 1500, 0.5),
                    WalletOutcome(0, wallet + 2000, 0.5),
                )
            if qid in EVENT_BATTLE_IDS:
                return (WalletOutcome(0, wallet + 500, 1.0, 1.0),)
        return (WalletOutcome(0, wallet, 1.0),)

    return model


class RouteDPMacroAndQuantizationTests(unittest.TestCase):
    def test_gold_bucket_size_validation_and_exact_equivalence_at_one(self):
        nodes = [_node(1, B.START, [2]), _node(2, B.BOSS, last=True)]
        wallet_fn = lambda n, pts, rem, ch, w: (WalletOutcome(0, w, 1.0),)
        for bad in (0, -5, True, False, 1.5):
            with self.assertRaises(ValueError):
                solve_route_dp(nodes, SS, 5, gold_bucket_size=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                score_opening_map(nodes, SS, 5, gold_bucket_size=bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            solve_route_dp(nodes, SS, 5, wallet_model=wallet_fn, initial_gold=-1)

        base = solve_route_dp(nodes, SS, 5, wallet_model=wallet_fn, initial_gold=1234)
        explicit_one = solve_route_dp(
            nodes, SS, 5, wallet_model=wallet_fn, initial_gold=1234, gold_bucket_size=1
        )
        self.assertEqual(base.score_distribution, explicit_one.score_distribution)
        self.assertEqual(base.policy, explicit_one.policy)
        self.assertEqual(base.hard_upper_bound, explicit_one.hard_upper_bound)

    def test_gold_bucket_size_policy_distribution_and_rollout_consistency(self):
        nodes = [
            _node(1, B.START, [2, 3], col=1),
            _node(2, B.NORMAL_BATTLE, [4], col=2),
            _node(3, B.EX_BATTLE, [4], col=2),
            _node(4, B.EVENT, [5], col=3, quest=1316),
            _node(5, B.SHOP, [6], col=4),
            _node(6, B.BOSS, (), col=5, last=True),
        ]
        profile = replace(DEFAULT_MACRO_ECONOMY, final_area=1)
        specs = default_node_outcome_specs(nodes, SS, 5, win_probs={2: 0.95, 3: 0.80, 6: 0.90}, economy_profile=profile)
        wallet_fn = _simple_shop_event_wallet_model(ShopDiscountModel(True, False, 0))
        graph = build_route_graph(nodes)

        exact = solve_route_dp(
            graph, SS, 5, specs, target_score=7600, lambda_rate=0.0005, revive_available=True,
            wallet_model=wallet_fn, initial_gold=1237, gold_bucket_size=1,
        )
        for bucket_sz in (50, 100):
            res = solve_route_dp(
                graph, SS, 5, specs, target_score=7600, lambda_rate=0.0005, revive_available=True,
                wallet_model=wallet_fn, initial_gold=1237, gold_bucket_size=bucket_sz,
            )
            # Unit probability conservation and metric parity.
            self.assertAlmostEqual(math.fsum(res.score_distribution.values()), 1.0, places=12)
            dist_mean = math.fsum(s * p for s, p in res.score_distribution.items())
            self.assertAlmostEqual(dist_mean, res.expected_score, places=9)
            tail_hit = math.fsum(p for s, p in res.score_distribution.items() if s >= 7600)
            self.assertAlmostEqual(tail_hit, res.prob_reach_target, places=12)
            max_dist_score = max(s for s, p in res.score_distribution.items() if p > 0)
            self.assertLessEqual(max_dist_score, res.hard_upper_bound)

            # All policy keys carry nonnegative canonical quantized gold.
            self.assertTrue(res.policy)
            for key_tuple, child_id in res.policy.items():
                self.assertEqual(len(key_tuple), 4)
                bid, _, _, q_gold = key_tuple
                self.assertGreaterEqual(q_gold, 0)
                self.assertEqual(q_gold % bucket_sz, 0)
                self.assertIn(child_id, graph.children[bid])

            # Representative best_route is a valid edge-respecting trajectory to a clear end.
            self.assertIn(res.best_route[0].block_id, graph.starts)
            self.assertIn(res.best_route[-1].block_id, graph.clear_ends)
            for u, v in zip(res.best_route, res.best_route[1:]):
                self.assertIn(v.block_id, graph.children[u.block_id])

            # Floor quantization is conservative: cannot exceed exact hard_upper_bound.
            self.assertLessEqual(res.hard_upper_bound, exact.hard_upper_bound)

    def test_five_area_31_step_tractability_with_shops_events_and_battle_gold(self):
        nodes = _build_five_area_31_step_map(seed=2026)
        graph = build_route_graph(nodes)
        profile = replace(DEFAULT_MACRO_ECONOMY, guild=SAREN_GUILD)
        wallet_fn = _simple_shop_event_wallet_model(profile.shop_discount_model())

        t0 = time.perf_counter()
        result = solve_route_dp(
            graph,
            SS,
            5,
            target_score=38000,
            lambda_rate=0.0005,
            revive_available=True,
            wallet_model=wallet_fn,
            initial_gold=537,
            gold_bucket_size=100,
            economy_profile=profile,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertLess(elapsed_ms, 2000.0, f"5-area quantized route DP took {elapsed_ms:.1f}ms")
        self.assertEqual(len(result.best_route), 31)
        self.assertEqual([n.area for n in result.best_route].count(1), 5)
        self.assertEqual([n.area for n in result.best_route].count(5), 7)
        self.assertAlmostEqual(math.fsum(result.score_distribution.values()), 1.0, places=11)
        dist_mean = math.fsum(s * p for s, p in result.score_distribution.items())
        self.assertAlmostEqual(dist_mean, result.expected_score, places=8)
        self.assertLessEqual(
            max(s for s, p in result.score_distribution.items() if p > 0),
            result.hard_upper_bound,
        )
        for key_tuple in result.policy:
            self.assertEqual(key_tuple[3] % 100, 0)
            self.assertGreaterEqual(key_tuple[3], 0)

        # Also verify score_opening_map matches solve_route_dp with identical lambda_rate,
        # and verify expected-score mode (lambda_rate=0.0) maximizes score cleanly.
        opening = score_opening_map(
            graph,
            SS,
            5,
            target_score=38000,
            lambda_rate=0.0005,
            revive_available=True,
            wallet_model=wallet_fn,
            initial_gold=537,
            gold_bucket_size=100,
            economy_profile=profile,
        )
        self.assertEqual(len(opening.best_route), 31)
        self.assertAlmostEqual(opening.expected_score, result.expected_score, places=8)
        self.assertAlmostEqual(opening.prob_reach_target, result.prob_reach_target, places=12)

        ev_opening = score_opening_map(
            graph,
            SS,
            5,
            target_score=0,
            lambda_rate=0.0,
            revive_available=True,
            wallet_model=wallet_fn,
            initial_gold=537,
            gold_bucket_size=100,
            economy_profile=profile,
        )
        self.assertGreaterEqual(ev_opening.expected_score, result.expected_score)
        self.assertFalse(ev_opening.should_reroll)

    def test_score_opening_map_does_not_falsely_retire_on_floor_quantized_bound(self):
        # Construct a 1-shop map where exact gold 1170 buys 1x 1* relic (+400 pts -> 5000 pts),
        # but gold_bucket_size=200 floors 1170 -> 1000 (< 1170), so quantized hard_upper_bound is 4600 < 5000.
        # score_opening_map MUST NOT hard-retire because unquantized ceiling reaches 5000!
        nodes = [_node(1, B.SHOP, [2], area=5, col=1), _node(2, B.BOSS, (), area=5, col=2, last=True)]
        profile = replace(DEFAULT_MACRO_ECONOMY, guild=SAREN_GUILD)
        p_relic = profile.shop_discount_model().price(BASE_PRICES[ShopItemKind.RELIC_1STAR])  # 1170

        def shop_wallet(node, pts, rem, ch, wallet):
            if node.block_type == B.SHOP and wallet >= p_relic:
                return (WalletOutcome(200, wallet - p_relic, 1.0),)
            return (WalletOutcome(0, wallet, 1.0),)

        # Direct pts = SHOP(200) + BOSS(200 + 3000 + 1000) = 4400. With 1 relic (+400) = 4800.
        exact = solve_route_dp(
            nodes, SS, 5, wallet_model=shop_wallet, initial_gold=1170, gold_bucket_size=1, economy_profile=profile
        )
        self.assertEqual(exact.hard_upper_bound, 4800)

        quantized_opening = score_opening_map(
            nodes, SS, 5, target_score=4800, lambda_rate=0.0,
            wallet_model=shop_wallet, initial_gold=1170, gold_bucket_size=200, economy_profile=profile,
        )
        self.assertEqual(quantized_opening.hard_upper_bound, 4400)
        self.assertFalse(quantized_opening.should_reroll)
        self.assertEqual(quantized_opening.decision, "ACCEPT")

        # Conversely, when target exceeds the true unquantized ceiling too, it DOES hard-retire.
        impossible = score_opening_map(
            nodes, SS, 5, target_score=9000, lambda_rate=0.0,
            wallet_model=shop_wallet, initial_gold=1170, gold_bucket_size=200, economy_profile=profile,
        )
        self.assertTrue(impossible.should_reroll)
        self.assertEqual(impossible.decision, "RETIRE")

    def test_economy_profile_link_beats_relic_and_battle_drops_gold_flow(self):
        # Fork: START -> (LINK vs RELIC) -> BOSS
        nodes = [
            _node(1, B.START, [2, 3], area=5, col=1),
            _node(2, B.LINK, [4], area=5, col=2),
            _node(3, B.RELIC, [4], area=5, col=2),
            _node(4, B.BOSS, (), area=5, col=3, last=True),
        ]
        legacy = solve_route_dp(nodes, SS, 5)
        macro = solve_route_dp(nodes, SS, 5, economy_profile=DEFAULT_MACRO_ECONOMY)
        # Legacy: START (+200) + RELIC (+600) + BOSS (+4200) = 5000.
        self.assertEqual([n.block_id for n in legacy.best_route], [1, 3, 4])
        # Macro (count_start_block=False): START (0) + LINK (+800) + BOSS (+4200) = 5000!
        self.assertEqual([n.block_id for n in macro.best_route], [1, 2, 4])
        self.assertEqual(macro.expected_score, 5000)
        # With count_start_block=True, LINK (+600) beats RELIC (+400) by +200 directly.
        macro_with_start = solve_route_dp(
            nodes, SS, 5, economy_profile=replace(DEFAULT_MACRO_ECONOMY, count_start_block=True)
        )
        self.assertEqual(macro_with_start.expected_score - legacy.expected_score, 200)

        # Battle drops + battle gold flowing through wallet_model into a subsequent SHOP.
        battle_vs_link = [
            _node(1, B.START, [2, 3], area=2, col=1),
            _node(2, B.NORMAL_BATTLE, [4], area=2, col=2),
            _node(3, B.LINK, [4], area=2, col=2),
            _node(4, B.SHOP, [5], area=2, col=3),
            _node(5, B.BOSS, (), area=5, col=1, last=True),
        ]
        # Normal battle under macro: +200 block + 200 normal_win + 200 (1 unit drop) = 600 direct,
        # PLUS battle gold at rem_sec=62s * 10 * 1.5 = 930 gold -> enough for 1x RANDOM_IMPRINT (900g -> +200 pts) = 800 total.
        # Wait: LINK gives +200 block + 600 (3 units) = 800 direct, 0 gold!
        # With initial_gold=420, Normal battle reaches 1350g -> buys 1x 1* relic (+400 pts -> 1000 total) > LINK (800)!
        p_r1 = ShopDiscountModel(True, False, 0).price(BASE_PRICES[ShopItemKind.RELIC_1STAR])  # 1350

        def shop_fn(node, pts, rem, ch, wallet):
            if node.block_type == B.SHOP and wallet >= p_r1:
                return (WalletOutcome(200, wallet - p_r1, 1.0),)
            return (WalletOutcome(0, wallet, 1.0),)

        routed = solve_route_dp(
            battle_vs_link, SS, 5, wallet_model=shop_fn, initial_gold=420, economy_profile=DEFAULT_MACRO_ECONOMY
        )
        self.assertEqual([n.block_id for n in routed.best_route], [1, 2, 4, 5])

        # Explicit outcome_specs override only the specified block; remaining blocks still use economy_profile.
        overridden = solve_route_dp(
            nodes, SS, 5, outcome_specs={3: NodeOutcomeSpec(direct_pts_buckets=5000)}, economy_profile=DEFAULT_MACRO_ECONOMY
        )
        self.assertEqual([n.block_id for n in overridden.best_route], [1, 3, 4])
        # Verify default_node_outcome_specs propagates fractional remainders with economy_profile.
        frac_settings = replace(SS, score_rates={5: 125})
        frac_nodes = [_node(1, B.LINK, [2], area=1, col=1), _node(2, B.NORMAL_BATTLE, (), area=1, col=2, last=True)]
        frac_res = solve_route_dp(frac_nodes, frac_settings, 5, economy_profile=DEFAULT_MACRO_ECONOMY)
        expected_counts = ScoreCounts(areas_cleared=(1,), blocks_cleared={1: 2}, units=4, normal_wins=1)
        self.assertEqual(frac_res.score_distribution, {compute_final_score(frac_settings, 5, expected_counts): 1.0})

    def test_zero_win_prob_node_returns_wipe_without_keyerror(self):
        # Codex P0 #1: win_prob=0 emits no exits, leaving downstream children unvisited.
        chain = [_node(1, B.NORMAL_BATTLE, [2], area=1, col=1), _node(2, B.BOSS, (), area=1, col=2, last=True)]
        zero_spec = {1: NodeOutcomeSpec(win_prob=0.0, direct_pts_buckets=400, expected_time_sec=10.0, fail_time_sec=90.0)}
        wallet_fn = lambda n, pts, rem, ch, w, inv=None: (WalletOutcome(0, w, 1.0),)

        for wallet, gbs, rev, inv in (
            (None, 1, False, None),
            (None, 1, True, None),
            (wallet_fn, 1, False, None),
            (wallet_fn, 50, True, None),
            (wallet_fn, 50, False, ("init",)),
        ):
            res = solve_route_dp(
                chain, SS, 5, zero_spec, revive_available=rev,
                wallet_model=wallet, initial_gold=1000, gold_bucket_size=gbs, initial_inventory_key=inv,
            )
            self.assertEqual(res.score_distribution, {0: 1.0})
            self.assertEqual((res.expected_score, res.clear_prob, res.hard_upper_bound), (0.0, 0.0, 0))
            self.assertEqual([n.block_id for n in res.best_route], [1])
            self.assertAlmostEqual(res.expected_time_sec, 180.0 if rev else 90.0)

        # Mid-graph dead branch alongside a live branch (node 4 is unreachable through win_prob=0 node 2).
        fork = [
            _node(1, B.START, [2, 3], area=1, col=1),
            _node(2, B.EX_BATTLE, [4], area=1, col=2),
            _node(3, B.NORMAL_BATTLE, [5], area=1, col=2),
            _node(4, B.BOSS, (), area=1, col=3, last=True),
            _node(5, B.BOSS, (), area=1, col=3, last=True),
        ]
        res_fork = solve_route_dp(
            fork, SS, 5, {2: NodeOutcomeSpec(win_prob=0.0, direct_pts_buckets=2200, expected_time_sec=40.0)},
            wallet_model=wallet_fn, initial_gold=500, gold_bucket_size=50,
        )
        self.assertEqual([n.block_id for n in res_fork.best_route], [1, 3, 5])
        self.assertAlmostEqual(res_fork.clear_prob, 1.0)

    def test_score_opening_map_guards_custom_specs_and_lambda_under_quantization(self):
        # Codex P0 #5: custom outcome_specs and time-price gating must not falsely retire under quantization.
        nodes = [_node(1, B.SHOP, [2], area=5, col=1), _node(2, B.BOSS, (), area=5, col=2, last=True)]
        profile = replace(DEFAULT_MACRO_ECONOMY, guild=SAREN_GUILD)
        p_relic = profile.shop_discount_model().price(BASE_PRICES[ShopItemKind.RELIC_1STAR])  # 1170

        def shop_wallet(node, pts, rem, ch, wallet):
            if node.block_type == B.SHOP and wallet >= p_relic:
                return (WalletOutcome(200, wallet - p_relic, 1.0),)
            return (WalletOutcome(0, wallet, 1.0),)

        # With lambda_rate > 0, quantized gold 1170 -> 1000 gives quantized prob=0, but exact prob=1!
        ev_lambda = score_opening_map(
            nodes, SS, 5, target_score=4800, lambda_rate=0.001,
            wallet_model=shop_wallet, initial_gold=1170, gold_bucket_size=200, economy_profile=profile,
        )
        self.assertFalse(ev_lambda.should_reroll)
        self.assertEqual(ev_lambda.decision, "ACCEPT")

        # Custom high-value outcome_specs on node 2 (direct_pts=10000) must be respected by ceiling guard.
        custom_specs = {2: NodeOutcomeSpec(direct_pts_buckets=10000, expected_time_sec=5.0)}
        ev_custom = score_opening_map(
            nodes, SS, 5, outcome_specs=custom_specs, target_score=10600, lambda_rate=0.0,
            wallet_model=shop_wallet, initial_gold=1170, gold_bucket_size=200, economy_profile=profile,
        )
        self.assertFalse(ev_custom.should_reroll)
        self.assertEqual(ev_custom.decision, "ACCEPT")

    def test_wallet_outcome_inventory_key_propagation_and_quantization(self):
        # Codex P1 #7: carry named IDs / 40003 across shops via WalletOutcome.inventory_key.
        # Map: START(1) -> SHOP(2: buys 40003 for 1000g) -> NORMAL(3: non-shop, preserves inv_key!) -> SHOP(4: uses 40003 discount!)
        nodes = [
            _node(1, B.START, [2, 5], area=2, col=1),
            _node(2, B.SHOP, [3], area=2, col=2),
            _node(3, B.NORMAL_BATTLE, [4], area=2, col=3),
            _node(4, B.SHOP, [6], area=2, col=4),
            _node(5, B.LINK, [6], area=2, col=2),
            _node(6, B.BOSS, (), area=5, col=1, last=True),
        ]

        def inv_wallet(node, pts, rem, ch, wallet, inv_key=None):
            has_40003 = bool(inv_key)
            if node.block_type == B.SHOP and node.block_id == 2:
                if wallet >= 1000 and not has_40003:
                    return (
                        WalletOutcome(200, wallet - 1000, 0.5, inventory_key=("has_40003",)),
                        WalletOutcome(0, wallet, 0.5, inventory_key=()),
                    )
                return (WalletOutcome(0, wallet, 1.0),)
            if node.block_type == B.SHOP and node.block_id == 4:
                # Discounted relic costs 800 when 40003 was acquired at shop 2, else 1200!
                price = 800 if has_40003 else 1200
                if wallet >= price:
                    return (WalletOutcome(200, wallet - price, 1.0),)
                return (WalletOutcome(0, wallet, 1.0),)
            # Non-shop nodes omit inventory_key -> must preserve incoming inv_key!
            return (WalletOutcome(0, wallet, 1.0),)

        # Start with 1830g (quantized @ 50 -> 1800g):
        # Branch 1 (50%): shop 2 buys 40003 (-1000g -> 800g, inv=('has_40003',)) -> node 3 preserves inv -> shop 4 buys @ 800g (+200 base = +400 pts!) -> +800 shop pts total.
        # Branch 2 (50%): shop 2 skips (1800g, inv=()) -> shop 4 buys @ 1200g (+400 pts total).
        # With initial_inventory_key=() explicit:
        res_explicit = solve_route_dp(
            nodes, SS, 5, wallet_model=inv_wallet, initial_gold=1830, gold_bucket_size=50,
            initial_inventory_key=(),
        )
        self.assertAlmostEqual(math.fsum(res_explicit.score_distribution.values()), 1.0, places=12)
        self.assertTrue(all(len(k) == 5 for k in res_explicit.policy))
        # Also verify lazy upgrade when initial_inventory_key=None but an outcome emits non-None inventory_key!
        res_lazy = solve_route_dp(
            nodes, SS, 5, wallet_model=inv_wallet, initial_gold=1830, gold_bucket_size=50,
        )
        self.assertEqual(res_explicit.score_distribution, res_lazy.score_distribution)
        self.assertAlmostEqual(res_explicit.expected_score, res_lazy.expected_score, places=9)
        self.assertTrue(all(len(k) == 5 for k in res_lazy.policy))
        # Path 1->2->3->4->6 gets 50% (+800 shop) + 50% (+400 shop) = +600 expected shop pts;
        # without preserving inv_key across node 3, branch 1 would have failed 800 < 1200 and lost 400 pts!
        self.assertEqual(max(res_explicit.score_distribution) - min(res_explicit.score_distribution), 400)

    def test_score_opening_map_exact_fallback_returns_exact_result(self):
        # Codex #37 P1: when exact fallback (gold_bucket_size=1) flips RETIRE -> ACCEPT,
        # score_opening_map must return the exact RouteDPResult (SHOP route, prob=1.0), not stale coarse LINK.
        nodes = [
            _node(1, B.START, [2, 3], area=5, col=1),
            _node(2, B.SHOP, [4], area=5, col=2),
            _node(3, B.LINK, [4], area=5, col=2),
            _node(4, B.BOSS, (), area=5, col=3, last=True),
        ]
        # START(200) + SHOP(200) + BOSS(4200) + 1* relic(400) = 5000 vs START(200) + LINK(400) + BOSS(4200) = 4800.
        def shop_wallet(node, pts, rem, ch, wallet):
            if node.block_type == B.SHOP and wallet >= 1350:
                return (WalletOutcome(200, wallet - 1350, 1.0),)
            return (WalletOutcome(0, wallet, 1.0),)

        # Coarse gold_bucket_size=500 floors 1350 -> 1000 (< 1350), so coarse picks LINK (4800 < 5000, prob=0)
        # and wants to retire under lambda_rate=0.001; exact fallback accepts SHOP (5000, prob=1.0)!
        opening = score_opening_map(
            nodes, SS, 5, target_score=5000, lambda_rate=0.001,
            wallet_model=shop_wallet, initial_gold=1350, gold_bucket_size=500,
        )
        self.assertFalse(opening.should_reroll)
        self.assertEqual(opening.decision, "ACCEPT")
        self.assertEqual([n.block_id for n in opening.best_route], [1, 2, 4])
        self.assertAlmostEqual(opening.prob_reach_target, 1.0, places=12)
        self.assertEqual(opening.hard_upper_bound, 5000)

        # Codex #47 P0-A (1): >25 nodes (26 nodes = 24 START + SHOP/LINK fork + BOSS) must NOT skip exact fallback!
        long_chain = [_node(i, B.START, [i + 1], area=5, col=i) for i in range(1, 24)]
        long_chain.append(_node(24, B.START, [25, 26], area=5, col=24))
        long_chain.append(_node(25, B.SHOP, [27], area=5, col=25))
        long_chain.append(_node(26, B.LINK, [27], area=5, col=25))
        long_chain.append(_node(27, B.BOSS, (), area=5, col=26, last=True))
        # 24*200 + SHOP(200) + BOSS(4200) + 1* relic(400) = 9600 vs LINK = 9400.
        long_opening = score_opening_map(
            long_chain, SS, 5, target_score=9600, lambda_rate=0.001,
            wallet_model=shop_wallet, initial_gold=1350, gold_bucket_size=500,
        )
        self.assertFalse(long_opening.should_reroll)
        self.assertEqual(long_opening.decision, "ACCEPT")
        self.assertEqual(long_opening.best_route[-2].block_id, 25)
        self.assertAlmostEqual(long_opening.prob_reach_target, 1.0, places=12)

        # Codex #47 P0-A (2): coarse clear_prob == 0 (picks 0.1s guaranteed-wipe branch when coarse hit == 0)
        # must STILL run exact fallback and accept SHOP!
        wipe_fork = [
            _node(1, B.START, [2, 3], area=5, col=1),
            _node(2, B.SHOP, [4], area=5, col=2),
            _node(3, B.EX_BATTLE, [4], area=5, col=2),
            _node(4, B.BOSS, (), area=5, col=3, last=True),
        ]
        wipe_specs = {
            1: NodeOutcomeSpec(win_prob=1.0, direct_pts_buckets=200, expected_time_sec=1.0),
            2: NodeOutcomeSpec(win_prob=1.0, direct_pts_buckets=200, expected_time_sec=100.0),
            3: NodeOutcomeSpec(win_prob=0.0, direct_pts_buckets=2200, expected_time_sec=0.1, fail_time_sec=0.1),
            4: NodeOutcomeSpec(win_prob=1.0, direct_pts_buckets=4200, expected_time_sec=1.0),
        }
        # Confirm coarse alone picks node 3 (clear_prob == 0.0)!
        coarse_only = solve_route_dp(
            wipe_fork, SS, 5, wipe_specs, target_score=5000, lambda_rate=0.001,
            wallet_model=shop_wallet, initial_gold=1350, gold_bucket_size=500,
        )
        self.assertEqual(coarse_only.clear_prob, 0.0)
        # score_opening_map must STILL revalidate exact and accept SHOP!
        wipe_opening = score_opening_map(
            wipe_fork, SS, 5, wipe_specs, target_score=5000, lambda_rate=0.001,
            wallet_model=shop_wallet, initial_gold=1350, gold_bucket_size=500,
        )
        self.assertFalse(wipe_opening.should_reroll)
        self.assertEqual(wipe_opening.decision, "ACCEPT")
        self.assertEqual([n.block_id for n in wipe_opening.best_route], [1, 2, 4])
        self.assertAlmostEqual(wipe_opening.prob_reach_target, 1.0, places=12)

    def test_required_six_arg_wallet_model_initializes_without_typeerror(self):
        # Codex #37 P1: 6-arg wallet_model with required inv_key (no default) works even when initial_inventory_key=None.
        nodes = [_node(1, B.SHOP, [2], area=5, col=1), _node(2, B.BOSS, (), area=5, col=2, last=True)]
        seen_inv_keys = []

        def strict_six_arg_wallet(node, pts, rem, charge, wallet, inv_key):
            seen_inv_keys.append(inv_key)
            if node.block_type == B.SHOP and wallet >= 1350:
                return (WalletOutcome(200, wallet - 1350, 1.0, inventory_key=("bought",)),)
            return (WalletOutcome(0, wallet, 1.0),)

        res = solve_route_dp(nodes, SS, 5, wallet_model=strict_six_arg_wallet, initial_gold=1350, gold_bucket_size=50)
        self.assertIn(None, seen_inv_keys)
        self.assertIn(("bought",), seen_inv_keys)
        self.assertTrue(all(len(k) == 5 for k in res.policy))
        self.assertEqual(res.hard_upper_bound, 4800)

    def test_wallet_outcome_revive_granted_activates_nonboss_retry(self):
        # Codex #37 P0 #2 support: acquiring relic 50002 mid-run via WalletOutcome.revive_granted=True
        # activates a non-boss retry charge even when revive_available=False at entry.
        nodes = [
            _node(1, B.SHOP, [2], area=5, col=1),
            _node(2, B.EX_BATTLE, [3], area=5, col=2),
            _node(3, B.BOSS, (), area=5, col=3, last=True),
        ]
        specs = {
            1: NodeOutcomeSpec(win_prob=1.0, direct_pts_buckets=200, expected_time_sec=1.0),
            2: NodeOutcomeSpec(win_prob=0.5, direct_pts_buckets=2200, expected_time_sec=2.0, fail_time_sec=6.0),
            3: NodeOutcomeSpec(win_prob=1.0, direct_pts_buckets=4200, expected_time_sec=4.0),
        }

        def shop_grants_50002(node, pts, rem, charge, wallet, inv_key=None):
            if node.block_type == B.SHOP and wallet >= 1350:
                return (WalletOutcome(200, wallet - 1350, 1.0, inventory_key=inv_key, revive_granted=True),)
            return (WalletOutcome(0, wallet, 1.0),)

        # Without revive_granted: clear_prob = 0.5. With revive_granted=True: EX retry raises clear_prob to 0.75!
        for gbs, init_inv in ((1, None), (50, None), (1, ("no_50002",)), (50, ("no_50002",))):
            res = solve_route_dp(
                nodes, SS, 5, specs, revive_available=False,
                wallet_model=shop_grants_50002, initial_gold=1350, gold_bucket_size=gbs,
                initial_inventory_key=init_inv,
            )
            self.assertAlmostEqual(res.clear_prob, 0.75, places=12)
            self.assertAlmostEqual(res.score_distribution[0], 0.25, places=12)
            self.assertAlmostEqual(res.score_distribution[7000], 0.75, places=12)
            # Expected time: shop(1) + EX(0.5*2 + 0.5*6)*(1 + 0.5) + 0.75*boss(4) = 1 + 6 + 3 = 10.0s.
            self.assertAlmostEqual(res.expected_time_sec, 10.0, places=12)

        # Duplicate revive_granted=True on a battle that JUST spent an existing revive charge must NOT refill it.
        two_ex = [
            _node(1, B.EX_BATTLE, [2], area=5, col=1),
            _node(2, B.EX_BATTLE, (), area=5, col=2, last=True),
        ]
        two_specs = {
            1: NodeOutcomeSpec(win_prob=0.5, direct_pts_buckets=2200, expected_time_sec=2.0),
            2: NodeOutcomeSpec(win_prob=0.5, direct_pts_buckets=3200, expected_time_sec=2.0),
        }
        dup_wallet = lambda n, pts, rem, ch, w: (WalletOutcome(0, w, 1.0, revive_granted=(n.block_id == 1)),)
        res_dup = solve_route_dp(two_ex, SS, 5, two_specs, revive_available=True, wallet_model=dup_wallet)
        # Standard single-charge survival across two p=0.5 non-boss fights = 0.5*0.75 + 0.25*0.5 = 0.50 (NOT 0.5625!).
        self.assertAlmostEqual(res_dup.clear_prob, 0.5, places=12)


class MarginalEvalMacroTests(unittest.TestCase):
    estimator = HeuristicBattlePassEstimator()

    def test_planning_state_macro_fields_validation_and_saren_discount(self):
        # Saren Orphanage gets its -10% discount directly from starting with relic 40003 (extra_discount_pct=0).
        saren_state = PlanningState(
            gold=1170,
            remaining_shops=1,
            relic_ids=SAREN_GUILD.starting_relic_ids,
            extra_discount_pct=SAREN_GUILD.extra_shop_discount_pct,
            has_enhance_node_41=True,
            gold_income_multiplier=1.0,
            future_shop_models=(),
            future_gold_inflows=(),
            shop_gold_step=1,
        )
        # Hashable even with new tuple fields.
        self.assertIsInstance(hash(saren_state), int)
        self.assertEqual(saren_state.discount, ShopDiscountModel(True, True, 0))
        self.assertEqual(saren_state.discount.discount_pct, 35)

        # Adding 40003 again does NOT stack to 45% for Saren!
        self.assertEqual(replace(saren_state, relic_ids=(40003, 50003)).discount.discount_pct, 35)

        # Explicit custom extra_discount_pct=10 still works independently on PlanningState.
        custom_extra = PlanningState(gold=1170, remaining_shops=1, extra_discount_pct=10)
        self.assertEqual(custom_extra.discount, ShopDiscountModel(True, False, 10))
        self.assertEqual(custom_extra.discount.discount_pct, 35)
        with_40003 = replace(custom_extra, relic_ids=(40003,))
        self.assertEqual(with_40003.discount, ShopDiscountModel(True, True, 10))
        self.assertEqual(with_40003.discount.discount_pct, 45)

        # Verify all 8 newly added master_cn.db events (1101~1104, 1108, 1110, 1111, 1112) & Mercurius 0.70x scaling.
        tree = default_event_tree()
        for eid in (1101, 1102, 1103, 1104, 1108, 1110, 1111, 1112):
            self.assertIn(eid, tree)
        ev1101 = evaluate_event_options(PlanningState(), 1101, self.estimator)
        self.assertEqual(len(ev1101), 2)
        self.assertEqual(ev1101[0].direct_pts, 400)  # +2 random units
        self.assertEqual(ev1101[0].outcomes[0].state.gold, 200)
        # 1112 choice 11122: Jun (104701) + 2..4 units -> E[units] = 4 when unowned (800 pts), 3 when Jun owned (600 pts).
        ev1112_new = {c.candidate_id: c for c in evaluate_event_options(PlanningState(), 1112, self.estimator)}
        self.assertAlmostEqual(ev1112_new[11122].direct_pts, 800.0, places=9)
        ev1112_owned = {
            c.candidate_id: c
            for c in evaluate_event_options(PlanningState(owned_unit_ids=frozenset({104701})), 1112, self.estimator)
        }
        self.assertAlmostEqual(ev1112_owned[11122].direct_pts, 600.0, places=9)
        # Mercurius 0.70x event gold scaling: 1110 pays 2100/700 instead of 3000/1000; 11111 pays 1400 instead of 2000.
        merc_tree = macro_event_tree(MacroEconomyProfile(guild=MERCURIUS_GUILD))
        self.assertEqual(merc_tree[1111][0].branches[0].gold_delta, 1400)
        self.assertEqual([b.gold_delta for b in merc_tree[1110][0].branches], [2100, 700])
        # Area-restricted unknown event ceiling: Area 1 unknown event cannot fantasize about Area 5's 8000g slot jackpot.
        ev_a1 = [_node(1, B.EVENT, [2], area=1, col=1), _node(2, B.BOSS, (), area=5, col=1, last=True)]
        ev_a5 = [_node(1, B.EVENT, [2], area=5, col=1), _node(2, B.BOSS, (), area=5, col=2, last=True)]
        c_a1 = estimate_score_ceiling(PlanningState(), ev_a1, SS, economy_profile=DEFAULT_MACRO_ECONOMY)
        c_a5 = estimate_score_ceiling(PlanningState(), ev_a5, SS, economy_profile=DEFAULT_MACRO_ECONOMY)
        self.assertLess(c_a1.max_remaining_gold, 1000)   # Area 1 pool max gold is 500 (1105 loss) / 300 (1105 win) / 200 (1101~1104)
        self.assertGreaterEqual(c_a5.max_remaining_gold, 8000)  # Area 5 pool includes 1316 (8000g)

        for bad_kwargs in (
            dict(extra_discount_pct=-1),
            dict(gold_income_multiplier=-0.1),
            dict(gold_income_multiplier=float("nan")),
            dict(future_gold_inflows=(-100,)),
            dict(shop_gold_step=0),
            dict(shop_gold_step=True),
        ):
            with self.assertRaises(ValueError):
                PlanningState(**bad_kwargs)

        # Saren 10% extra discount changes relic 40003 marginal shop valuation!
        # At gold=990 with 1x 1* relic shelf:
        # - Standard (25% -> 35% with 40003): 1* relic costs 1350 -> 1170 (still unaffordable at 990 -> shop_pts=0).
        # - Saren (35% -> 45% with 40003): 1* relic costs 1170 -> 990 (becomes affordable! -> shop_pts=+400).
        shelf = ShopShelfModel(((1.0, (ShopItem("RELIC_1STAR"),)),))
        std_990 = PlanningState(gold=990, remaining_shops=1, extra_discount_pct=0)
        saren_990 = PlanningState(gold=990, remaining_shops=1, extra_discount_pct=10)
        std_40003, = evaluate_relic_choices(std_990, [40003], self.estimator, shelf_model=shelf)
        saren_40003, = evaluate_relic_choices(saren_990, [40003], self.estimator, shelf_model=shelf)
        self.assertEqual(std_40003.shop_pts, 0)
        self.assertEqual(saren_40003.shop_pts, 400)

        # Saren discount also shifts event 1107 preference: with 1170 gold & 1 shop,
        # Standard cannot afford a 1350 relic at the shop without extra gold, whereas Saren already can.
        ev_std = evaluate_event_options(
            PlanningState(gold=2000, remaining_shops=1, extra_discount_pct=0),
            1107,
            self.estimator,
            shelf_model=shelf,
        )
        ev_saren = evaluate_event_options(
            PlanningState(gold=2000, remaining_shops=1, extra_discount_pct=10),
            1107,
            self.estimator,
            shelf_model=shelf,
        )
        # Under Saren (1* relic=1170), gold=2000 already affords 1 relic; taking +1500/+2000 gold
        # still only yields 1 relic on a 1-item shelf, so spending 2000g for +1 relic now (11071)
        # gains +400 direct - 400 lost shop = 0, whereas taking gold gives 0; test 2-item shelf!
        two_shelf = ShopShelfModel(((1.0, (ShopItem("RELIC_1STAR"), ShopItem("RELIC_1STAR"))),))
        ev_std2 = {
            c.candidate_id: c
            for c in evaluate_event_options(
                PlanningState(gold=2340, remaining_shops=1, extra_discount_pct=0),
                1107,
                self.estimator,
                shelf_model=two_shelf,
            )
        }
        ev_saren2 = {
            c.candidate_id: c
            for c in evaluate_event_options(
                PlanningState(gold=2340, remaining_shops=1, extra_discount_pct=10),
                1107,
                self.estimator,
                shelf_model=two_shelf,
            )
        }
        # At gold=2340: Saren already affords BOTH 1170 relics (800 pts), so 11073 (+1500/+2000g) gives 0 shop_pts,
        # while Standard (1350 each -> 2700 for two) gains +400 shop_pts from 11073!
        self.assertEqual(ev_std2[11073].shop_pts, 400)
        self.assertEqual(ev_saren2[11073].shop_pts, 0)

    def test_future_shop_models_and_gold_inflows_affect_valuation(self):
        # Verify PlanningState.future_shop_models, future_gold_inflows, and shop_gold_step
        # flow through _wallet_value and evaluate_event_options into shop_dp.
        cheap_shop = ShopShelfModel(((1.0, (ShopItem("RELIC_1STAR"),)),))
        expensive_shop = ShopShelfModel(((1.0, (ShopItem("RELIC_3STAR"),)),))
        imprint_named_shop = ShopShelfModel(((1.0, (ShopItem("RANDOM_IMPRINT", unit_id=42),)),))

        # 1) Role marginal valuation with future_shop_models + future_gold_inflows:
        # Unit 42 is on the future shop shelf (900g). With gold=0 and inflow=900, taking unit 42 now
        # makes the future shop imprint a duplicate (-200 shop_pts), whereas unit 99 keeps +200 shop_pts!
        state_with_inflow = PlanningState(
            gold=0,
            remaining_shops=1,
            future_shop_models=(imprint_named_shop,),
            future_gold_inflows=(900,),
            shop_gold_step=10,
            battle_power=25.0,
        )
        roles = {c.candidate_id: c for c in evaluate_role_choices(state_with_inflow, [42, 99], self.estimator)}
        self.assertEqual(roles[42].shop_pts, -200)
        self.assertEqual(roles[99].shop_pts, 0)
        self.assertGreater(roles[99].value, roles[42].value)

        # Without the 900g inflow, the player cannot afford the shop imprint anyway, so unit 42 has 0 shop penalty.
        state_no_inflow = replace(state_with_inflow, future_gold_inflows=(0,))
        roles_no_inflow = {c.candidate_id: c for c in evaluate_role_choices(state_no_inflow, [42, 99], self.estimator)}
        self.assertEqual(roles_no_inflow[42].shop_pts, 0)

        # 2) Relic 40003 valuation with future_shop_models + future_gold_inflows:
        # At gold=500 + future inflow=2000 -> total 2500g at expensive 3* shop (2850g @25% vs 2470g @35%).
        # With inflow=2000, relic 40003 unlocks the 3* relic (+400 shop_pts); with inflow=0 it cannot!
        st_exp_inflow = PlanningState(
            gold=500,
            remaining_shops=1,
            future_shop_models=(expensive_shop,),
            future_gold_inflows=(2000,),
            shop_gold_step=10,
        )
        st_exp_no_inflow = replace(st_exp_inflow, future_gold_inflows=(0,))
        r_with, = evaluate_relic_choices(st_exp_inflow, [40003], self.estimator, shelf_model=cheap_shop)
        r_without, = evaluate_relic_choices(st_exp_no_inflow, [40003], self.estimator, shelf_model=cheap_shop)
        self.assertEqual(r_with.shop_pts, 400)
        self.assertEqual(r_without.shop_pts, 0)

        # 3) Event threshold evaluation uses future_shop_models and future_gold_inflows inside shop_score_distribution.
        ev_state = PlanningState(
            gold=0,
            confirmed_pts=50000,
            remaining_shops=1,
            future_shop_models=(expensive_shop,),
            future_gold_inflows=(2350,),
            shop_gold_step=10,
        )
        # Option 1 gives +500g -> total 2850g -> buys 3* relic (+400 pts -> 50400 >= 50400!).
        # Option 2 gives 0g -> total 2350g < 2850g -> 0 shop pts -> 50000 < 50400.
        opts = [
            EventOption(1, (EventBranch(1.0, gold_delta=500),)),
            EventOption(2, (EventBranch(1.0, gold_delta=0),)),
        ]
        rated = evaluate_event_options(
            ev_state, opts, self.estimator, shelf_model=cheap_shop, target_score=50400,
        )
        self.assertEqual([(c.candidate_id, c.prob_reach_target) for c in rated], [(1, 1.0), (2, 0.0)])

        # 4) Realistic multi-region 6-slot models from economy.py + inflows + gold_step=50.
        saren_profile = replace(DEFAULT_MACRO_ECONOMY, guild=SAREN_GUILD)
        regional_models = regional_shelf_models_for_areas((3, 4, 5), saren_profile)
        inflows = (0, saren_profile.expected_area_gold_inflow(4), saren_profile.expected_area_gold_inflow(5))
        macro_st = PlanningState(
            gold=3500,
            remaining_shops=3,
            extra_discount_pct=SAREN_GUILD.extra_shop_discount_pct,
            future_shop_models=regional_models,
            future_gold_inflows=inflows,
            shop_gold_step=50,
            battle_power=25.0,
        )
        relic_40003_eval, = evaluate_relic_choices(macro_st, [40003], self.estimator)
        self.assertEqual(relic_40003_eval.direct_pts, 400)
        self.assertGreater(relic_40003_eval.shop_pts, 0)
        ev_1107 = evaluate_event_options(macro_st, 1107, self.estimator)
        self.assertTrue(ev_1107)
        self.assertEqual(ev_1107[0].candidate_id, 11073)

    def test_fractional_carry_in_event_forecasts(self):
        # Custom 125% rate where 1 unit = 125 hundredths (1.25 pts).
        frac_settings = ScoreSettings(
            area_clear_pts={1: 0},
            block_pts={1: 1},
            unit_pts=1,
            relic_pts=2,
            score_rates={5: 125},
        )
        spec_a = default_node_outcome_specs([_node(1, B.START, area=1)], frac_settings, 5)[1]
        # 1 base pt -> 125 hundredths -> direct_pts_buckets=1, remainder=25.
        ticks_pmf = convolve_official_score_pmf([spec_a])
        self.assertEqual(ticks_pmf, {125: 1.0})

        # State has 10.75 pts (confirmed=10, remainder=75). Future node adds 1.25 pts -> exact total 12.00 pts!
        st_no_shop = PlanningState(confirmed_pts=10, score_remainder=75, remaining_shops=0)
        noop = [EventOption(1, (EventBranch(1.0),))]
        hit_res, = evaluate_event_options(
            st_no_shop,
            noop,
            self.estimator,
            settings=frac_settings,
            future_score_ticks_distribution=ticks_pmf,
            target_score=12,
        )
        self.assertEqual(hit_res.prob_reach_target, 1.0)

        # With 1 shop buying 1 unit (+1.25 pts): 10.50 + 1.25 (shop) + 1.25 (future) = 13.00 pts!
        st_shop = PlanningState(gold=1200, confirmed_pts=10, score_remainder=50, remaining_shops=1)
        imp_shelf = ShopShelfModel(((1.0, (ShopItem("RANDOM_IMPRINT"),)),))
        hit_shop, = evaluate_event_options(
            st_shop,
            noop,
            self.estimator,
            settings=frac_settings,
            shelf_model=imp_shelf,
            future_score_ticks_distribution=ticks_pmf,
            target_score=13,
        )
        self.assertEqual(hit_shop.prob_reach_target, 1.0)

        # Also verify expected-score mode (target_score=0) carries hundredths properly.
        gain_unit = [
            EventOption(1, (EventBranch(1.0, new_units=1),)),
            EventOption(2, (EventBranch(1.0),)),
        ]
        # state=10.50, future=1.25 -> baseline settled=11; +1 unit -> 10.50+1.25+1.25 = 13.00 (delta = +2 pts!).
        ev_exp = {
            c.candidate_id: c
            for c in evaluate_event_options(
                PlanningState(confirmed_pts=10, score_remainder=50, remaining_shops=0),
                gain_unit,
                self.estimator,
                settings=frac_settings,
                future_score_remainder=25,
                future_score_distribution={1: 1.0},
            )
        }
        self.assertAlmostEqual(ev_exp[1].value, 2.0, places=9)
        self.assertAlmostEqual(ev_exp[2].value, 0.0, places=9)

    def test_owned_relic_ids_and_refresh_limits_propagate_to_shop_valuation(self):
        # Codex P1 #9: owned_relic_ids, max_refreshes, and future_refresh_available flow into shop_dp.
        named_relic_shelf = ShopShelfModel(((1.0, (ShopItem("RELIC_1STAR", relic_id=44),)),))
        # Picking relic 44 now makes the future shop offering relic 44 a duplicate (-400 shop_pts),
        # whereas picking relic 55 keeps the future shop worth +400!
        st = PlanningState(gold=1350, remaining_shops=1, battle_power=25.0)
        rated = {c.candidate_id: c for c in evaluate_relic_choices(st, [44, 55], self.estimator, shelf_model=named_relic_shelf)}
        self.assertEqual(rated[44].shop_pts, -400)
        self.assertEqual(rated[55].shop_pts, 0)
        self.assertGreater(rated[55].value, rated[44].value)

        # Refresh propagation: 1 shop with 50% empty / 50% 1* relic, gold=1650 (300 refresh + 1350 relic).
        # With shop_max_refreshes=0: E[shop] = 200; with shop_max_refreshes=1 & refresh_available=True: E[shop] = 300!
        refresh_shelf = ShopShelfModel.from_observations([[], [ShopItem("RELIC_1STAR")]])
        opts = [
            EventOption(1, (EventBranch(1.0, gold_delta=300),)),
            EventOption(2, (EventBranch(1.0, gold_delta=0),)),
        ]
        # Starting at 1350g: +300g unlocks a refresh ONLY when max_refreshes >= 1 and refresh is allowed!
        st_no_ref = PlanningState(gold=1350, remaining_shops=1, confirmed_pts=50000, shop_max_refreshes=0)
        st_ref_on = PlanningState(
            gold=1350, remaining_shops=1, confirmed_pts=50000,
            shop_max_refreshes=1, future_refresh_available=(True,),
        )
        st_ref_off = replace(st_ref_on, future_refresh_available=(False,))

        ev_no_ref = {c.candidate_id: c for c in evaluate_event_options(st_no_ref, opts, self.estimator, shelf_model=refresh_shelf, target_score=50400)}
        ev_ref_on = {c.candidate_id: c for c in evaluate_event_options(st_ref_on, opts, self.estimator, shelf_model=refresh_shelf, target_score=50400)}
        ev_ref_off = {c.candidate_id: c for c in evaluate_event_options(st_ref_off, opts, self.estimator, shelf_model=refresh_shelf, target_score=50400)}
        self.assertAlmostEqual(ev_no_ref[1].prob_reach_target, 0.5, places=9)
        self.assertAlmostEqual(ev_ref_on[1].prob_reach_target, 0.75, places=9)
        self.assertAlmostEqual(ev_ref_off[1].prob_reach_target, 0.5, places=9)
        # Explicit max_refreshes override also works.
        ev_override = {c.candidate_id: c for c in evaluate_event_options(st_no_ref, opts, self.estimator, shelf_model=refresh_shelf, target_score=50400, max_refreshes=1)}
        self.assertAlmostEqual(ev_override[1].prob_reach_target, 0.75, places=9)

        # Codex #47 P1-B: PlanningState.future_max_refreshes validation & per-visit cap propagation.
        for bad_caps in ((-1,), (True,), (1.5,)):
            with self.assertRaises(ValueError):
                PlanningState(future_max_refreshes=bad_caps)  # type: ignore[arg-type]

        # Shop 1 offers deterministic 1* relic (1350g @ 25% off); Shop 2 offers empty shelf -> must refresh at Shop 1!
        # With gold = 4950 (enough for 3x 1350 + 300 + 600 = 4950 -> 3 relics = 1200 pts if Shop 1 has cap=2,
        # vs only 2x 1350 + 300 = 3000 -> 2 relics = 800 pts if Shop 1 has cap=1, since Shop 2 is empty!).
        r1_shelf = ShopShelfModel(((1.0, (ShopItem("RELIC_1STAR"),)),))
        empty_shelf = ShopShelfModel(((1.0, ()),))
        # Starting at gold=3000: +1950g buys a 3rd relic at Shop 1 ONLY when future_max_refreshes[0] == 2 (not 1!).
        st_cap_12 = PlanningState(
            gold=3000,
            confirmed_pts=50000,
            remaining_shops=2,
            shop_max_refreshes=2,
            future_max_refreshes=(1, 2),
            future_shop_models=(r1_shelf, empty_shelf),
        )
        self.assertIsInstance(hash(st_cap_12), int)
        st_cap_22 = replace(st_cap_12, future_max_refreshes=(2, 2))
        ev_opts = [
            EventOption(1, (EventBranch(1.0, gold_delta=1950),)),
            EventOption(2, (EventBranch(1.0, gold_delta=0),)),
        ]
        # Scalar (_wallet_value) check: +1950g adds +400 shop_pts under (2, 2) but 0 under (1, 2)!
        res_12 = {c.candidate_id: c for c in evaluate_event_options(st_cap_12, ev_opts, self.estimator)}
        res_22 = {c.candidate_id: c for c in evaluate_event_options(st_cap_22, ev_opts, self.estimator)}
        self.assertAlmostEqual(res_12[1].shop_pts, 0.0, places=9)
        self.assertAlmostEqual(res_22[1].shop_pts, 400.0, places=9)
        # PMF (shop_score_distribution, target_score=51200) check: hits 51200 ONLY under (2, 2)!
        hit_12 = {c.candidate_id: c for c in evaluate_event_options(st_cap_12, ev_opts, self.estimator, target_score=51200)}
        hit_22 = {c.candidate_id: c for c in evaluate_event_options(st_cap_22, ev_opts, self.estimator, target_score=51200)}
        self.assertAlmostEqual(hit_12[1].prob_reach_target, 0.0, places=9)
        self.assertAlmostEqual(hit_22[1].prob_reach_target, 1.0, places=9)


class ScoreCeilingSoundnessTests(unittest.TestCase):
    def test_ceiling_components_discount_area4_fixed_and_event_maxima(self):
        # Empty remaining nodes with and without remaining_areas.
        empty = estimate_score_ceiling(PlanningState(confirmed_pts=45000, gold=3000), (), SS)
        self.assertEqual(empty, ScoreCeilingEstimate(45000, 45000, 3000, 0))
        with_area = estimate_score_ceiling(PlanningState(confirmed_pts=45000, gold=3000), (), SS, remaining_areas=(5,))
        self.assertEqual(with_area, ScoreCeilingEstimate(46000, 46000, 3000, 0))

        # Additive max discount: Saren (45%) strictly exceeds Standard (35%) on same shop budget.
        shop_map = [_node(1, B.SHOP, [2], area=5, col=1), _node(2, B.BOSS, (), area=5, col=2, last=True)]
        std_est = estimate_score_ceiling(
            PlanningState(gold=9900), shop_map, SS, economy_profile=DEFAULT_MACRO_ECONOMY
        )
        saren_est = estimate_score_ceiling(
            PlanningState(gold=9900, extra_discount_pct=10),
            shop_map,
            SS,
            economy_profile=replace(DEFAULT_MACRO_ECONOMY, guild=SAREN_GUILD),
        )
        self.assertGreater(saren_est.max_shop_pts, std_est.max_shop_pts)
        self.assertGreater(saren_est.optimistic_upper_bound, std_est.optimistic_upper_bound)

        # Node #41 and Mercurius multiplier scale battle gold ceiling exactly at limit_time_sec (90s).
        battle_map = [_node(1, B.NORMAL_BATTLE, [2], area=1, col=1), _node(2, B.EX_BATTLE, (), area=1, col=2, last=True)]
        std_gold = estimate_score_ceiling(PlanningState(), battle_map, SS, economy_profile=DEFAULT_MACRO_ECONOMY)
        merc_profile = replace(DEFAULT_MACRO_ECONOMY, guild=MERCURIUS_GUILD)
        merc_gold = estimate_score_ceiling(
            PlanningState(gold_income_multiplier=MERCURIUS_GUILD.gold_income_multiplier),
            battle_map,
            SS,
            economy_profile=merc_profile,
        )
        no41_profile = replace(DEFAULT_MACRO_ECONOMY, has_enhance_node_41=False)
        no41_gold = estimate_score_ceiling(
            PlanningState(has_enhance_node_41=False),
            battle_map,
            SS,
            economy_profile=no41_profile,
        )

        expected_std_gold = (
            battle_gold_reward(B.NORMAL_BATTLE, area=1, rem_sec=DEFAULT_MACRO_ECONOMY.limit_time_sec, has_enhance_node_41=True, guild=STANDARD_GUILD)
            + battle_gold_reward(B.EX_BATTLE, area=1, rem_sec=DEFAULT_MACRO_ECONOMY.limit_time_sec, has_enhance_node_41=True, guild=STANDARD_GUILD)
        )
        expected_merc_gold = (
            battle_gold_reward(B.NORMAL_BATTLE, area=1, rem_sec=DEFAULT_MACRO_ECONOMY.limit_time_sec, has_enhance_node_41=True, guild=MERCURIUS_GUILD)
            + battle_gold_reward(B.EX_BATTLE, area=1, rem_sec=DEFAULT_MACRO_ECONOMY.limit_time_sec, has_enhance_node_41=True, guild=MERCURIUS_GUILD)
        )
        self.assertEqual(std_gold.max_remaining_gold, expected_std_gold)
        self.assertEqual(merc_gold.max_remaining_gold, expected_merc_gold)
        self.assertLess(no41_gold.max_remaining_gold, std_gold.max_remaining_gold)

        # Area 4 fixed slots counted AT MOST ONCE per visit (NOT multiplied across refreshes!).
        # Area 4 spec: 1x 3* relic + 2x random + 1x choice per shelf (3 shelves with 2 refreshes),
        # plus 5x fixed 4* relics ONCE. Total max items = 3 + 5 = 8 relics (3200 pts) + 9 units (1800 pts) = 5000 pts!
        area4_shop_only = [_node(1, B.SHOP, area=4, col=1, last=True)]
        huge_budget = estimate_score_ceiling(
            PlanningState(gold=200_000), area4_shop_only, SS, economy_profile=DEFAULT_MACRO_ECONOMY
        )
        self.assertEqual(huge_budget.max_shop_pts, 8 * 400 + 9 * 200)

        # Event maxima: 1314 (+3 relics / +500g), 1315 (+2 units / +500g), 1316 (+8000g deduct / +14000g no-deduct).
        ev1314 = estimate_score_ceiling(PlanningState(), [_node(1, B.EVENT, area=1, col=1, last=True, quest=1314)], SS)
        self.assertEqual(ev1314.optimistic_upper_bound, 200 + 1000 + 1200)
        self.assertEqual(ev1314.max_remaining_gold, 500)

        ev1315 = estimate_score_ceiling(PlanningState(), [_node(1, B.EVENT, area=1, col=1, last=True, quest=1315)], SS)
        self.assertEqual(ev1315.optimistic_upper_bound, 200 + 1000 + 400)
        self.assertEqual(ev1315.max_remaining_gold, 500)

        ev1316_ded = estimate_score_ceiling(PlanningState(), [_node(1, B.EVENT, area=1, col=1, last=True, quest=1316)], SS)
        self.assertEqual(ev1316_ded.optimistic_upper_bound, 200 + 1000)
        self.assertEqual(ev1316_ded.max_remaining_gold, 8000)

        ev1316_noded = estimate_score_ceiling(
            PlanningState(),
            [_node(1, B.EVENT, area=1, col=1, last=True, quest=1316)],
            SS,
            deduct_condition_principal=False,
        )
        self.assertEqual(ev1316_noded.max_remaining_gold, 14000)

        # Event 1107 respects entry gold condition (2000g needed for +1 relic).
        ev1107_poor = estimate_score_ceiling(PlanningState(gold=1999), [_node(1, B.EVENT, area=1, col=1, last=True, quest=1107)], SS)
        ev1107_rich = estimate_score_ceiling(PlanningState(gold=2000), [_node(1, B.EVENT, area=1, col=1, last=True, quest=1107)], SS)
        self.assertEqual(ev1107_poor.optimistic_upper_bound, 200 + 1000)
        self.assertEqual(ev1107_rich.optimistic_upper_bound, 200 + 1000 + 400)

        # remaining_areas does not double-count areas already represented in remaining_nodes.
        c_implicit = estimate_score_ceiling(PlanningState(), battle_map, SS)
        c_explicit = estimate_score_ceiling(PlanningState(), battle_map, SS, remaining_areas=(1,))
        self.assertEqual(c_implicit, c_explicit)

        # Fractional carry in integer hundredths.
        frac_settings = ScoreSettings(area_clear_pts={1: 0}, block_pts={1: 1}, score_rates={5: 125})
        frac_est = estimate_score_ceiling(
            PlanningState(confirmed_pts=10, score_remainder=75),
            [_node(1, B.START, area=1, col=1, last=True)],
            frac_settings,
        )
        self.assertEqual((frac_est.guaranteed_pts, frac_est.optimistic_upper_bound), (12, 12))

    def test_ceiling_codex_p0_counterexamples_90s_gold_prefix_event_and_replay_overrides(self):
        # Codex P0 #3: 1s normal battle -> rem_sec=89s -> 1,335 gold (exceeded old 85s ceiling of 1,275!).
        fast_battle = [_node(1, B.NORMAL_BATTLE, [2], area=1, col=1), _node(2, B.SHOP, (), area=2, col=1, last=True)]
        est_90 = estimate_score_ceiling(PlanningState(), fast_battle, SS, economy_profile=DEFAULT_MACRO_ECONOMY)
        actual_1s_gold = battle_gold_reward(B.NORMAL_BATTLE, area=1, rem_sec=89.0, has_enhance_node_41=True, guild=STANDARD_GUILD)
        self.assertEqual(actual_1s_gold, 1335)
        self.assertEqual(est_90.max_remaining_gold, 1350)
        self.assertGreaterEqual(est_90.max_remaining_gold, actual_1s_gold)

        # Custom limit_time_sec and unordered boss_team_gold_bonus use limit_time_sec + max(bonus).
        custom_prof = MacroEconomyProfile(limit_time_sec=120.0, boss_team_gold_bonus=(500, 3000, 100))
        mid_boss = [_node(1, B.BOSS, area=3, col=1, last=True)]
        est_boss = estimate_score_ceiling(PlanningState(), mid_boss, SS, economy_profile=custom_prof)
        expected_boss_gold = int(round((120.0 * 10.0 + 3000) * 1.5))
        self.assertEqual(est_boss.max_remaining_gold, expected_boss_gold)

        # Codex P0 #4: unaffordable event continuation retains prefix rewards (event 77 -> event 78).
        prefix_tree = {
            77: (EventOption(771, (EventBranch(1.0, new_relics=1, next_event_id=78),)),),
            78: (EventOption(781, (EventBranch(1.0, new_units=1),), condition_value=1),),
        }
        ev_node = [_node(1, B.EVENT, area=1, col=1, last=True, quest=77)]
        est_poor = estimate_score_ceiling(PlanningState(gold=0), ev_node, SS, event_tree=prefix_tree)
        # Block (200) + Area (1000) + stage-1 relic prefix (400) = 1600!
        self.assertEqual(est_poor.optimistic_upper_bound, 1600)
        est_rich = estimate_score_ceiling(PlanningState(gold=1), ev_node, SS, event_tree=prefix_tree)
        # With 1g, stage 2 also runs (+200 unit -> 1800).
        self.assertEqual(est_rich.optimistic_upper_bound, 1800)

        # Codex P0 #2 support: authoritative node_data, override_collections, override_gold_deltas,
        # effective_event_ids, and custom outcome_specs.
        class _FakeNodeData:
            def __init__(self, **kw):
                self.__dict__.update(kw)

        # Normal battle with recorded relic_choices, large gold_delta=5000, and EVENT with node_data.event_id=77.
        nodes = [
            _node(1, B.NORMAL_BATTLE, [2], area=1, col=1),
            _node(2, B.EVENT, [3], area=1, col=2, quest=None),
            _node(3, B.SHOP, (), area=4, col=1, last=True),
        ]
        nd = {
            1: _FakeNodeData(relic_choices=(30001,), gold_delta=5000),
            2: _FakeNodeData(event_id=77),
            # Recorded Area 4 shop with an extra cheap 1* relic and collection_count=2 imprint!
            3: _FakeNodeData(
                shop_shelves=((ShopItem("RELIC_1STAR"), ShopItem("RANDOM_IMPRINT", collection_count=2)),),
                refresh_available=True,
            ),
        }
        est_nd = estimate_score_ceiling(
            PlanningState(gold=0), nodes, SS,
            economy_profile=DEFAULT_MACRO_ECONOMY, event_tree=prefix_tree, node_data=nd,
        )
        # Node 1 grants normal battle + macro 1u + recorded 1r (400) and 5000g -> flows into shop 3!
        self.assertGreaterEqual(est_nd.max_remaining_gold, 5000)
        self.assertGreater(est_nd.max_shop_pts, 0)

        # Direct override_collections, override_gold_deltas, effective_event_ids, and outcome_specs.
        est_ov = estimate_score_ceiling(
            PlanningState(gold=0),
            [_node(1, B.START, [2], area=1, col=1), _node(2, B.EVENT, (), area=1, col=2, last=True)],
            SS,
            event_tree=prefix_tree,
            override_collections={1: (5, 2)},
            override_gold_deltas={1: 4200},
            effective_event_ids={2: 77},
            outcome_specs={1: NodeOutcomeSpec(direct_pts_buckets=8000, gold_delta=4500)},
        )
        self.assertEqual(est_ov.max_remaining_gold, 4500)
        # Node 1 outcome_spec direct 8000 + node 2 (block 200 + area 1000 + 77 relic 400 + 78 unit 200) = 9800!
        self.assertEqual(est_ov.optimistic_upper_bound, 9800)

    def test_ceiling_codex_reaudit_unconditional_event_start_ids_and_custom_shelf_model(self):
        class _FakeNodeData:
            def __init__(self, **kw):
                self.__dict__.update(kw)

        # Codex #37 P0 #3: EVENT with extra_relics=1, 0 gold, only root option requires condition_value=1.
        # Unconditional fallback (base_ticks, gold_gain, 0) must keep 200 + 1000 + 400 = 1600!
        costly_only_tree = {88: (EventOption(881, (EventBranch(1.0, new_units=1),), condition_value=1),)}
        ev_only = [_node(1, B.EVENT, area=1, col=1, last=True, quest=88)]
        nd_ev = {1: _FakeNodeData(extra_relics=1, gold_delta=0)}
        est_no_shop = estimate_score_ceiling(
            PlanningState(gold=0), ev_only, SS, event_tree=costly_only_tree, node_data=nd_ev,
        )
        self.assertEqual(est_no_shop.optimistic_upper_bound, 1600)

        # Also check with a subsequent shop (shop_ahead=True path) and a positive node gold_delta!
        ev_then_shop = [
            _node(1, B.EVENT, [2], area=1, col=1, quest=88),
            _node(2, B.SHOP, (), area=2, col=1, last=True),
        ]
        nd_ev_shop = {1: _FakeNodeData(extra_relics=1, gold_delta=0)}
        # With 0 gold, option 881 is unaffordable, so node 1 still gives block(200) + area1(1000) + relic(400) = 1600,
        # plus shop node block(200) + area2(1000) = 1200 -> 2800 total!
        est_with_shop = estimate_score_ceiling(
            PlanningState(gold=0), ev_then_shop, SS, event_tree=costly_only_tree, node_data=nd_ev_shop,
        )
        self.assertEqual(est_with_shop.optimistic_upper_bound, 2800)

        # Codex #37 P0 #4: explicit start_node_ids handles cross-area branches (Area 1 START -> Area 2 START or Area 3 EX).
        cross_area_nodes = [
            _node(1, B.START, [2, 3], area=1, col=1, last=True),
            _node(2, B.START, [4], area=2, col=1, last=True),
            _node(3, B.EX_BATTLE, [4], area=3, col=1, last=True),
            _node(4, B.BOSS, (), area=4, col=1, last=True),
        ]
        # Starting at (2, 3): Area 3 EX (200+1000+2000 = 3200) + Area 4 BOSS (200+1000+3000 = 4200) = 7400!
        # Without explicit start_node_ids, node 3 (Area 3) was unreachable from min(area)=2 (only 2->4 = 5400)!
        est_branch = estimate_score_ceiling(
            PlanningState(), cross_area_nodes[1:], SS, start_node_ids=(2, 3),
        )
        self.assertEqual(est_branch.optimistic_upper_bound, 7400)
        self.assertEqual(est_branch.guaranteed_pts, 5400)
        # Also works when full node list is passed with start_node_ids=(3,): ignores unreachable Area 1 & Area 2!
        est_from_3 = estimate_score_ceiling(
            PlanningState(), cross_area_nodes, SS, start_node_ids=(3,),
        )
        self.assertEqual(est_from_3.optimistic_upper_bound, 7400)
        self.assertEqual(est_from_3.guaranteed_pts, 7400)
        with self.assertRaises(ValueError):
            estimate_score_ceiling(PlanningState(), cross_area_nodes, SS, start_node_ids=(999,))

        # Codex #37 P0 #5: custom shelf_model with RANDOM_IMPRINT(collection_count=2) reflected regardless of economy_profile.
        double_imprint_shelf = ShopShelfModel(((1.0, (ShopItem("RANDOM_IMPRINT", collection_count=2),)),))
        shop_map = [_node(1, B.SHOP, area=4, col=1, last=True)]
        # With gold=1800 and 35% max discount (node #21 + 40003), RANDOM_IMPRINT costs 780g -> 2x buys = 4 units = 800 pts!
        # Without collection_count=2 awareness, 1800g at Area 4 (3* relic=2470, 1x random=780) only gives 2 units = 400 pts!
        for prof in (None, DEFAULT_MACRO_ECONOMY):
            est_custom_shelf = estimate_score_ceiling(
                PlanningState(gold=1800), shop_map, SS,
                economy_profile=prof, shelf_model=double_imprint_shelf,
            )
            self.assertGreaterEqual(est_custom_shelf.max_shop_pts, 800)
            self.assertGreaterEqual(est_custom_shelf.optimistic_upper_bound, 200 + 1000 + 800)

        # Codex #47 P0-D: ceiling must take optimistic union of state and economy_profile flags/multipliers,
        # never ANDing state.has_enhance_node_21=True down to False when profile has False!
        restrictive_profile = MacroEconomyProfile(
            guild=MERCURIUS_GUILD,
            has_enhance_node_21=False,
            has_enhance_node_41=False,
        )
        strong_state = PlanningState(
            gold=990,
            has_enhance_node_21=True,
            has_enhance_node_41=True,
            extra_discount_pct=10,
            gold_income_multiplier=1.0,
        )
        # Single unrefreshable Area 5 shop: at 45% (node 21 + 40003 + Saren 10%), 1* relic costs 990g (+400 pts),
        # whereas without node 21 (20% off) 1* relic costs 1440g (0 shop pts!).
        shop_and_battle = [
            _node(1, B.NORMAL_BATTLE, [2], area=1, col=1),
            _node(2, B.SHOP, (), area=5, col=1, last=True),
        ]
        est_union = estimate_score_ceiling(
            strong_state, shop_and_battle, SS, economy_profile=restrictive_profile,
        )
        # Battle gold must use state's node #41 (1.5x) and mult 1.0 -> 90*10*1.5 = 1350g (+990 = 2340g).
        self.assertEqual(est_union.max_remaining_gold, 990 + 1350)
        # Shop conversion must use state's node #21 (25%) + 40003 (10%) + Saren (10%) = 45% -> 990g/relic!
        # With 2340g: buys 2x 1* relics (1980g -> 800 pts) instead of 1x relic under node_21=False!
        self.assertGreaterEqual(est_union.max_shop_pts, 800)

        # Symmetrically, when state has False/0.70 and profile has True/1.0, union honors profile's True/1.0!
        weak_state = PlanningState(
            gold=990,
            has_enhance_node_21=False,
            has_enhance_node_41=False,
            extra_discount_pct=0,
            gold_income_multiplier=0.70,
        )
        est_union_rev = estimate_score_ceiling(
            weak_state, shop_and_battle, SS, economy_profile=replace(DEFAULT_MACRO_ECONOMY, guild=SAREN_GUILD),
        )
        self.assertEqual(est_union_rev.max_remaining_gold, 990 + 1350)
        self.assertGreaterEqual(est_union_rev.max_shop_pts, 800)

    def test_event_battles_never_inflate_normal_or_ex_win_counts(self):
        tree = default_event_tree()
        expected_gold = {1105: 500, 1109: 500, 1113: 600, 1117: 750}
        for event_id, max_gold in expected_gold.items():
            # Protocol event tree grants zero units/relics and never mutates battle win counts.
            for option in tree[event_id]:
                for branch in option.branches:
                    self.assertEqual((branch.new_units, branch.new_relics, branch.unit_ids, branch.relic_ids), (0, 0, (), ()))

            ev_node = _node(1, B.EVENT, area=2, col=1, last=True, quest=event_id)
            counts = node_score_counts(ev_node, area_end=True)
            self.assertEqual((counts.normal_wins, counts.ex_wins, counts.boss_wins), (0, 0, 0))

            # Direct ceiling equals ONLY block_pts (200) + area_clear_pts (1000) = 1200 (NO normal/EX pts!).
            for profile in (None, DEFAULT_MACRO_ECONOMY):
                est = estimate_score_ceiling(PlanningState(), [ev_node], SS, economy_profile=profile)
                self.assertEqual(est.guaranteed_pts, 1200)
                self.assertEqual(est.optimistic_upper_bound, 1200)
                self.assertEqual(est.max_remaining_gold, max_gold)
                self.assertEqual(est.max_shop_pts, 0)

    def test_ceiling_never_underestimates_randomized_clear_trajectories(self):
        """Fuzz 240 randomized 5-area 31-step clear trajectories (including adversarial lucky rolls)."""
        guilds = list(GUILD_ECONOMIES.values())
        tree = default_event_tree()

        for trial in range(240):
            rng = random.Random(10_000 + trial)
            guild = guilds[trial % len(guilds)]
            has_21 = (trial % 7) != 0
            has_41 = (trial % 5) != 0
            use_macro = (trial % 6) != 0
            profile = (
                MacroEconomyProfile(
                    guild=guild,
                    has_enhance_node_21=has_21,
                    has_enhance_node_41=has_41,
                )
                if use_macro
                else None
            )
            nodes = _build_five_area_31_step_map(seed=5000 + trial)
            graph = build_route_graph(nodes)

            # Initial state & official counts (mirroring guild starting resources).
            init_u = guild.starting_units if use_macro else 0
            init_r = guild.starting_relics if use_macro else 0
            init_g = guild.starting_gold if use_macro else rng.choice((0, 1500, 3000))
            counts = ScoreCounts(areas_cleared=set(), blocks_cleared={}, units=init_u, relics=init_r)
            init_pts, init_rem = divmod(base_score(SS, counts) * SS.score_rates[5], 100)
            state = PlanningState(
                difficulty=5,
                gold=init_g,
                confirmed_pts=init_pts,
                score_remainder=init_rem,
                has_enhance_node_21=has_21,
                has_enhance_node_41=has_41,
                extra_discount_pct=guild.extra_shop_discount_pct,
                gold_income_multiplier=guild.gold_income_multiplier,
                unidentified_units=init_u,
                unidentified_relics=init_r,
            )

            # Record opening + per-area-boundary checkpoints (state, remaining_nodes).
            checkpoints: list[tuple[PlanningState, tuple[MapNode, ...], int]] = []
            cur = rng.choice(graph.starts)
            visited_areas: set[int] = set()
            total_shop_pts_from: list[int] = []
            shop_pts_so_far = 0
            next_uid = 1000
            next_rid = 1000

            while True:
                node = graph.nodes[cur]
                if node.area not in visited_areas:
                    visited_areas.add(node.area)
                    # Collect all nodes reachable from `cur` (including `cur`) as remaining subgraph.
                    reachable: set[int] = {cur}
                    stack = [cur]
                    while stack:
                        x = stack.pop()
                        for ch in graph.children[x]:
                            if ch not in reachable:
                                reachable.add(ch)
                                stack.append(ch)
                    rem_nodes = tuple(graph.nodes[bid] for bid in graph.order if bid in reachable)
                    checkpoints.append((state, rem_nodes, shop_pts_so_far))

                # Step 1: structural block/area/battle counts.
                delta = node_score_counts(node, cur in graph.area_ends)
                blocks = dict(counts.blocks_cleared)
                if node.block_type not in (B.CLEAR, B.UNKNOWN):
                    blocks[node.area] = blocks.get(node.area, 0) + 1
                counts = replace(
                    counts,
                    areas_cleared=counts.areas_cleared | delta.area_ids(SS),
                    blocks_cleared=blocks,
                    normal_wins=counts.normal_wins + delta.normal_wins,
                    ex_wins=counts.ex_wins + delta.ex_wins,
                    boss_wins=counts.boss_wins + delta.boss_wins,
                )

                # Step 2: battle gold (adversarially fast up to full limit_time_sec=90s!).
                if node.block_type in (B.NORMAL_BATTLE, B.EX_BATTLE, B.BOSS):
                    limit_sec = profile.limit_time_sec if profile is not None else OPTIMISTIC_BATTLE_REM_SEC
                    rem_sec = limit_sec if (trial % 4 == 0) else rng.uniform(25.0, limit_sec)
                    b_gold = battle_gold_reward(
                        node.block_type,
                        area=node.area,
                        final_area=5,
                        rem_sec=rem_sec,
                        has_enhance_node_41=has_41,
                        guild=guild,
                        boss_teams_used=1,
                    )
                    state = replace(state, gold=state.gold + b_gold)

                # Step 3: direct node collections (sometimes awarding 40003 mid-run!).
                if use_macro and profile is not None:
                    add_u, add_r = macro_total_collections(node, profile)
                else:
                    add_u, add_r = delta.units, delta.relics
                for _ in range(add_u):
                    state = award_collections(state, SS, unit_ids=(next_uid,))
                    next_uid += 1
                for _ in range(add_r):
                    if 40003 not in state.relic_ids and rng.random() < 0.25:
                        rid = 40003
                    else:
                        rid = next_rid
                        next_rid += 1
                    state = award_collections(state, SS, relic_ids=(rid,))

                # Step 4: shop purchases (adversarially lucky all-1* shelves + 2 refreshes + Area 4 fixed 4*!).
                if node.block_type == B.SHOP:
                    spec = (
                        profile.shop_spec_for_area(node.area)
                        if profile is not None
                        else RegionalShopSpec(node.area, 3, 3, 0, (0.58, 0.36, 0.06))
                    )
                    fixed_bought = 0
                    max_r = min(spec.max_refreshes, len(SS.shop_refresh_costs)) if spec.refresh_available else 0
                    for r in range(max_r + 1):
                        if r > 0:
                            fee = SS.shop_refresh_costs[r - 1]
                            if state.gold < fee:
                                break
                            state = replace(state, gold=state.gold - fee)
                        # Sample either lucky cheapest relics or realistic star mix.
                        lucky = (trial % 3 == 0)
                        star_kinds = (ShopItemKind.RELIC_1STAR, ShopItemKind.RELIC_2STAR, ShopItemKind.RELIC_3STAR)
                        cheapest = next(k for k, p in zip(star_kinds, spec.relic_star_probs) if p > 0)
                        shelf_items: list[ShopItem] = []
                        for _ in range(spec.relic_slots):
                            kind = cheapest if lucky else rng.choices(star_kinds, weights=spec.relic_star_probs, k=1)[0]
                            shelf_items.append(ShopItem(kind))
                        shelf_items.extend(ShopItem(ShopItemKind.RANDOM_IMPRINT) for _ in range(spec.random_imprint_slots))
                        shelf_items.extend(ShopItem(ShopItemKind.CHOICE_IMPRINT) for _ in range(spec.choice_imprint_slots))
                        # Unbought fixed slots persist once across refreshes.
                        unbought_fixed = spec.fixed_relic_slots - fixed_bought
                        for _ in range(unbought_fixed):
                            shelf_items.append(ShopItem(spec.fixed_relic_kind))

                        # Buy greedily by best pts/gold to push score high.
                        disc = state.discount
                        shelf_items.sort(
                            key=lambda it: disc.price(it.base_price) / (400 if it.is_relic else 200)
                        )
                        for it in shelf_items:
                            price = disc.price(it.base_price)
                            if state.gold >= price:
                                state = replace(state, gold=state.gold - price)
                                if it.is_relic:
                                    if it.kind == ShopItemKind(spec.fixed_relic_kind) and unbought_fixed > 0:
                                        fixed_bought += 1
                                        unbought_fixed -= 1
                                    rid = 40003 if (40003 not in state.relic_ids and rng.random() < 0.2) else next_rid
                                    if rid == next_rid:
                                        next_rid += 1
                                    state = award_collections(state, SS, relic_ids=(rid,))
                                    shop_pts_so_far += 400
                                else:
                                    state = award_collections(state, SS, unit_ids=(next_uid,))
                                    next_uid += 1
                                    shop_pts_so_far += 200

                # Step 5: event execution (including lucky 3-stage 1314/1316 streaks!).
                if node.block_type == B.EVENT:
                    eid = node.quest_id if node.quest_id in tree else rng.choice(tuple(tree))
                    cur_e: int | None = eid
                    while cur_e is not None and cur_e in tree:
                        feasible = [opt for opt in tree[cur_e] if state.gold >= opt.condition_value]
                        if not feasible:
                            break
                        opt = feasible[0] if (trial % 2 == 0) else rng.choice(feasible)
                        # Adversarially pick winning branch half the time to stress-test ceiling!
                        branch = opt.branches[0] if (trial % 3 == 0) else rng.choices(
                            opt.branches, weights=[b.probability for b in opt.branches], k=1
                        )[0]
                        state = replace(state, gold=state.gold - opt.condition_value + branch.gold_delta)
                        for _ in range(branch.new_units):
                            state = award_collections(state, SS, unit_ids=(next_uid,))
                            next_uid += 1
                        for _ in range(branch.new_relics):
                            rid = 40003 if (40003 not in state.relic_ids and rng.random() < 0.2) else next_rid
                            if rid == next_rid:
                                next_rid += 1
                            state = award_collections(state, SS, relic_ids=(rid,))
                        cur_e = branch.next_event_id

                # Sync ledger score onto state.
                counts = replace(counts, units=state.unit_count, relics=state.relic_count)
                pts, rem = divmod(base_score(SS, counts) * SS.score_rates[5], 100)
                state = replace(state, confirmed_pts=pts, score_remainder=rem)

                if cur in graph.clear_ends:
                    break
                cur = rng.choice(graph.children[cur])

            final_score = compute_final_score(SS, 5, counts)
            self.assertEqual(state.confirmed_pts, final_score)

            for ck_state, rem_nodes, shop_pts_before in checkpoints:
                est = estimate_score_ceiling(ck_state, rem_nodes, SS, economy_profile=profile)
                self.assertLessEqual(
                    est.guaranteed_pts,
                    final_score,
                    f"trial={trial} guaranteed_pts {est.guaranteed_pts} > actual {final_score}",
                )
                self.assertGreaterEqual(
                    est.optimistic_upper_bound,
                    final_score,
                    f"trial={trial} ceiling {est.optimistic_upper_bound} < actual {final_score}",
                )
                self.assertGreaterEqual(
                    est.max_shop_pts,
                    shop_pts_so_far - shop_pts_before,
                    f"trial={trial} max_shop_pts {est.max_shop_pts} < actual {shop_pts_so_far - shop_pts_before}",
                )


if __name__ == "__main__":
    unittest.main()
