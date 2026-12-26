"""Checks for the fixed six-map diagnostic, independent of the policy decision."""
import unittest
from itertools import combinations

from scripts.diagnose_macro_opening import (
    env, fixed_map_upper, generate_macro_episode, shop_frontier, trace_opening,
)


class OpeningTests(unittest.TestCase):
    def test_shop_frontier_against_subsets(self):
        episode = generate_macro_episode(20261226)
        data = next(d for d in episode.node_data.values() if len(d.shop_shelves) >= 2)
        shelves = data.shop_shelves[:2]
        discount = episode.economy_profile.shop_discount_model(has_relic_40003=True)
        fees = env.DEFAULT_SETTINGS.shop_refresh_costs
        items = shelves[0] + shelves[1]
        for wallet in (2000, 8000):
            feasible = set()
            for size in range(len(items) + 1):
                for subset in combinations(range(len(items)), size):
                    fee = fees[0] if any(i >= len(shelves[0]) for i in subset) else 0
                    gold = wallet - fee - sum(discount.price(items[i].base_price) for i in subset)
                    if gold >= 0:
                        score = sum((400 if items[i].is_relic else 200) * items[i].collection_count
                                    for i in subset)
                        feasible.add((score, gold))
            expected = {(s, g) for s, g in feasible if not any(
                t >= s and h >= g and (s, g) != (t, h) for t, h in feasible)}
            self.assertEqual(set(shop_frontier([(0, wallet)], shelves, fees, discount, 200, 400)), expected)

    def test_fixed_panel_bounds(self):
        bounds = [fixed_map_upper(generate_macro_episode(seed)) for seed in range(20261226, 20261232)]
        self.assertEqual(bounds, [52600, 50400, 49600, 51800, 49800, 49800])

    def test_pruning_precedes_solver(self):
        row = trace_opening(20261228, "path_b_macro_v2")
        self.assertEqual(row["solves"], [])
        self.assertEqual(row["ceiling"]["optimistic_upper_bound"], 52200)
        self.assertEqual((row["status"], row["elapsed"]), ("opening_reroll", 15.0))
