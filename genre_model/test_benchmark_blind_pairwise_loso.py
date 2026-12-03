import unittest

import numpy as np

import benchmark_blind_pairwise_loso as bench
import retrospective_blind_fixed_diffusion as retrospective


class PairwisePreferenceTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.clips = rng.normal(size=(4, 3, 8)).astype(np.float32)
        self.clips /= np.linalg.norm(self.clips, axis=2, keepdims=True)
        self.groups = np.array([0, 1, 2, 3], dtype=np.int64)
        self.pairs = np.array([
            [0, 0, 1], [0, 0, 2], [0, 1, 2],
            [1, 1, 0],
            [2, 2, 1], [2, 2, 0],
            [3, 0, 2], [3, 1, 2],
        ], dtype=np.int64)

    def test_unordered_ties_and_abstentions_remain_uncompared(self):
        self.assertEqual(retrospective.preference_pairs({"selected": ["B", "A"]}),
                         [("B", "C"), ("A", "C")])
        self.assertEqual(retrospective.preference_pairs({"selected": ["A", "B", "C"]}), [])
        self.assertEqual(retrospective.preference_pairs({"tiers": [["A", "B"], ["C"]]}),
                         [("A", "C"), ("B", "C")])
        self.assertEqual(retrospective.pair_correctness([2., 2., 0.], [("A", "B"), ("A", "C")]), .75)

    def test_training_augmentation_is_sign_symmetric_and_source_weighted(self):
        x, y, weights, pair_groups = bench.make_symmetric_training_data(
            self.groups, self.clips, self.pairs, heldout_group=0)
        n = len(self.pairs[self.groups[self.pairs[:, 0]] != 0])
        np.testing.assert_array_equal(x[n:], -x[:n])
        np.testing.assert_array_equal(y[:n], np.ones(n, dtype=np.int8))
        np.testing.assert_array_equal(y[n:], np.zeros(n, dtype=np.int8))
        for group in np.unique(pair_groups):
            pair_count = np.sum(pair_groups == group)
            row_count = 2 * pair_count
            self.assertAlmostEqual(weights[np.r_[pair_groups == group, pair_groups == group]].sum(), 1.)
            self.assertAlmostEqual(row_count * (1. / (2 * pair_count)), 1.)

    def test_leave_one_source_out_is_fixed_no_intercept_logistic(self):
        scores = bench.fit_leave_one_source_out(self.groups, self.clips, self.pairs)
        self.assertEqual(scores.shape, (4, 3))
        self.assertTrue(np.isfinite(scores).all())
        classifier = bench.LogisticRegression(C=1., fit_intercept=False, solver="lbfgs", max_iter=1000)
        self.assertFalse(classifier.fit_intercept)
        self.assertEqual(classifier.C, 1.)

    def test_per_song_aggregation_weights_songs_not_pairs(self):
        groups = np.array([0, 0, 1], dtype=np.int64)
        pairs = np.array([[0, 0, 1], [0, 0, 2], [1, 1, 2], [2, 2, 1]], dtype=np.int64)
        model = np.array([[3., 2., 0.], [0., 1., 1.], [0., 2., 1.]])
        baseline = np.array([[2., 1., 0.], [0., 1., 2.], [0., 2., 1.]])
        _, values = bench.grouped_concordance(groups, pairs, model, baseline)
        # Group 0 averages its two observations before the equal-weight song mean.
        self.assertEqual(values.shape, (2, 2))
        self.assertAlmostEqual(values[0, 0], (1. + .5) / 2)
        self.assertAlmostEqual(values[0, 1], (1. + 0.) / 2)
        self.assertEqual(bench.pair_concordance(np.ones(3), np.array([[0, 1], [2, 0]])), .5)

    def test_bootstrap_is_deterministic_and_song_paired(self):
        values = np.array([[.75, .5], [.25, .5], [.5, .5]])
        first = bench.paired_summary(values)
        self.assertEqual(first, bench.paired_summary(values))
        self.assertEqual((first["pairwise_wins"], first["exact_ties"], first["pairwise_losses"]), (1, 1, 1))
        self.assertEqual(first["bootstrap_unit"], "source song")

    def test_numeric_input_requires_unit_vectors(self):
        baseline = np.zeros((4, 3), dtype=np.float64)
        checked = bench.validate_numeric_inputs(self.groups, self.clips, self.pairs, baseline)
        self.assertEqual(checked[1].shape, (4, 3, 8))
        invalid = self.clips.copy()
        invalid[0, 0] *= 2
        with self.assertRaises(bench.Invalid):
            bench.validate_numeric_inputs(self.groups, invalid, self.pairs, baseline)

    def test_duplicate_audio_flag_is_cross_group_only(self):
        digest_a, digest_b = b"a", b"b"
        self.assertFalse(bench.duplicate_summary({digest_a: {1}, digest_b: {2}})[
            "audio_identical_duplicate_flag"])
        result = bench.duplicate_summary({digest_a: {1, 2}, digest_b: {2, 3}})
        self.assertTrue(result["audio_identical_duplicate_flag"])
        self.assertEqual(result["duplicate_decoded_audio_fingerprints_across_groups"], 2)
        self.assertEqual(result["source_song_pairs_with_shared_identical_clip"], 2)


if __name__ == "__main__":
    unittest.main()
