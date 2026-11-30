"""Synthetic tests; test output never contains input keys."""

import unittest
from itertools import combinations

from alias_bounds import summarize


class AliasBoundsTests(unittest.TestCase):
    def setUp(self):
        self.left = {0, 1, 2, 3, 4, 5, 6}
        self.right = {0, 1, 2, 7, 8, 9}
        self.prior = {0, 3, 4, 7, 10}
        self.other = {1, 5, 8, 11}

    def summary(self, hits=None):
        return summarize(self.left, self.right, self.prior, self.other, hits)

    def test_partition_counts(self):
        result = self.summary()
        self.assertEqual(
            result,
            {
                "shared": {
                    "total": 3, "known_prior": 1, "known_other": 1, "unknown": 1
                },
                "left_only": {
                    "total": 4, "known_prior": 2, "known_other": 1, "unknown": 1
                },
                "right_only": {
                    "total": 3, "known_prior": 1, "known_other": 1, "unknown": 1
                },
                "interval": (-2, 1),
            },
        )

    def test_extremal_removals(self):
        lower, upper = self.summary()["interval"]
        self.assertEqual(self.summary({3, 4})["realized_correction"], lower)
        self.assertEqual(self.summary({7})["realized_correction"], upper)

    def test_every_removal_subset_obeys_bounds(self):
        lower, upper = self.summary()["interval"]
        corrections = []
        original = len(self.left) - len(self.right)
        for size in range(len(self.prior) + 1):
            for subset in combinations(sorted(self.prior), size):
                hits = set(subset)
                actual = self.summary(hits)["realized_correction"]
                corrected = len(self.left - hits) - len(self.right - hits)
                self.assertEqual(actual, corrected - original)
                self.assertLessEqual(lower, actual)
                self.assertLessEqual(actual, upper)
                corrections.append(actual)
        self.assertEqual((min(corrections), max(corrections)), (lower, upper))

    def test_shared_and_outside_hits_cancel(self):
        self.assertEqual(self.summary({0, 10})["realized_correction"], 0)
        self.assertEqual(self.summary(set())["realized_correction"], 0)
        self.assertEqual(self.summary(self.prior)["realized_correction"], -1)

    def test_empty_inputs(self):
        result = summarize(set(), set(), set(), set(), set())
        self.assertEqual(result["interval"], (0, 0))
        self.assertEqual(result["realized_correction"], 0)
        for group in ("shared", "left_only", "right_only"):
            self.assertEqual(sum(result[group].values()), 0)

    def test_disjoint_classes_required(self):
        with self.assertRaisesRegex(ValueError, "must be disjoint"):
            summarize(set(), set(), {0}, {0})

    def test_only_prior_hits_are_removed(self):
        self.assertEqual(self.summary({1, 2, 12})["realized_correction"], 0)
        self.assertEqual(self.summary({1, 2, 3, 7})["realized_correction"], 0)

    def test_swapping_sides_reverses_correction(self):
        result = summarize(self.right, self.left, self.prior, self.other, {3})
        self.assertEqual(result["interval"], (-1, 2))
        self.assertEqual(result["realized_correction"], 1)


if __name__ == "__main__":
    unittest.main()
