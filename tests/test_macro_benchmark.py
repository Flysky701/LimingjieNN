"""Check paired score arithmetic independently of the map generator."""
import unittest

from scripts.benchmark_macro_dp import paired_comparison


class PairedBenchmarkTests(unittest.TestCase):
    def test_align_by_seed_and_count_crossings_in_both_directions(self):
        result = paired_comparison({1: 0, 2: 53000, 3: 49000}, {3: 49000, 1: 53000, 2: 50000}, 53000)
        self.assertEqual(result, dict(attempts=3, mean_score_delta=50000 / 3,
                                     higher=1, equal=1, lower=1, target_score=53000,
                                     hits_gained=1, hits_lost=1))

    def test_no_partial_matching(self):
        with self.assertRaises(ValueError):
            paired_comparison({1: 0}, {2: 0}, 53000)
