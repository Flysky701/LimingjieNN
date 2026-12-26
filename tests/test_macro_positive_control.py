"""Feasible actions and necessary outcomes on a single synthetic macro map."""
import unittest
from fractions import Fraction

from scripts.macro_positive_control import (
    ROUTE, SEED, control, env, event_requirements, generate_macro_episode, witness,
)


class PositiveControlTests(unittest.TestCase):
    def test_route_settlement_across_threshold(self):
        for roll, expected in ((0.1, 52800), (0.5, 53000), (0.9, 53200)):
            with self.subTest(roll=roll):
                result = witness(control(roll))
                self.assertEqual(result.visited_blocks, ROUTE)
                self.assertEqual(sum(result.counts.blocks_cleared.values()), 31)
                self.assertEqual((result.counts.ex_wins, result.counts.boss_wins), (6, 2))
                self.assertEqual(result.final_score, expected)
                self.assertEqual(result.final_score, env.compute_final_score(env.DEFAULT_SETTINGS, 5, result.counts))
                self.assertEqual(result.state.gold, 915)
                self.assertAlmostEqual(result.elapsed_sec, 584.02)

    def test_necessary_events_and_original_failure(self):
        bounds, probability = event_requirements()
        self.assertEqual(bounds, {4041: 52600, 4070: 52800, 5032: 52800, 5051: 52600})
        self.assertEqual(probability, Fraction(1, 7680))
        original = generate_macro_episode(SEED)
        self.assertGreater(original.node_data[4041].event_rolls[0], 0.5)
        with self.assertRaisesRegex(ValueError, "infeasible purchase"):
            witness(original)
