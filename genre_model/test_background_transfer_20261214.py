"""Synthetic tests only; no private data are loaded."""
import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np

import audit_background_transfer_20261214 as subject


class SyntheticTests(unittest.TestCase):
    def test_float64_unit_and_recording_exclusion(self):
        x = subject.unit_rows(np.array([[2, 0], [0, 3], [4, 0], [0, 5], [-2, 0]], np.float32))
        self.assertEqual(x.dtype, np.float64)
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1)
        groups = np.array([7, 8, 7, 9, 10])
        scores = subject.score(x[2:], x, [1, 1, 0, 0, 0], groups[2:, None] != groups)
        np.testing.assert_allclose(scores[0], [0, 1/3, 1/3])
        np.testing.assert_allclose(scores[1], [.5, -.25, .25])
        # Retrospective clips keep the entire seed-inclusive background.
        np.testing.assert_allclose(subject.score(x[2:3], x, [1, 1, 0, 0, 0])[0], [.5, -.2, .3])
        for bad in (np.zeros((2, 2)), np.full((2, 2), np.nan)):
            with self.assertRaises(subject.Error):
                subject.unit_rows(bad)
        with self.assertRaises(subject.Error):
            subject.score(x, x, [1, 1, 0, 0, 0], np.zeros((5, 5), bool))

    def test_linear_right_closed_quartiles_and_weighted_auc(self):
        g = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4])
        a = np.array([0, 0, 3, 2, 0, 1, 4, 2, 5])
        scores = np.column_stack((a, -g, a-g))
        growth = np.array([1, 0, 1, 0, 0, 1, 1, 0, 0], bool)
        r = subject.mechanism(scores, growth)
        self.assertEqual(r['G_quartile_cuts'], [1, 2, 3])
        self.assertEqual([c['songs'] for c in r['G_bands']], [4, 2, 2, 1])
        self.assertEqual(r['within_G_band']['pairs'], 6)
        self.assertAlmostEqual(r['within_G_band']['auc']['A'], 4.5/6)
        self.assertIsNone(r['G_bands'][-1]['auc']['A'])
        self.assertEqual(subject.auc([1, 2], [1, 3]), .375)
        r = subject.mechanism(np.zeros((8, 3)), np.array([0, 1]*4))
        self.assertEqual([c['songs'] for c in r['G_bands']], [8, 0, 0, 0])
        self.assertEqual(r['within_G_band']['auc']['A'], .5)
        self.assertIsNone(r['spearman_A_G'])

    def test_song_equal_concordance_ties_and_bootstrap(self):
        scores = np.zeros((2, 3, 3))
        scores[0, :, 0] = [3, 2, 1]
        scores[0, :, 2] = [1, 2, 3]
        scores[1, :, 0] = [0, 0, 0]
        scores[1, :, 2] = [1, 0, 0]
        pairs = np.array([[0, 0, 1], [0, 0, 2], [0, 1, 2], [1, 0, 1]])
        r = subject.clip_summary(np.array([0, 1]), pairs, scores)
        self.assertEqual(r['song_equal_concordance'], {'A': .75, '-G': .5, 'B': .5})
        self.assertEqual(r['B_minus_A'], -.25)
        self.assertEqual(r['B_vs_A_song_wins_ties_losses'], [1, 0, 1])
        rng = np.random.default_rng(2026)
        expected = np.array([-1., .5])[rng.integers(0, 2, (10_000, 2))].mean(axis=1)
        np.testing.assert_array_equal(r['B_minus_A_bootstrap_95_percentile'],
                                      np.percentile(expected, [2.5, 97.5]))
        self.assertEqual(r, subject.clip_summary(np.array([0, 1]), pairs, scores))
        with self.assertRaises(subject.Error):
            subject.clip_summary(np.array([0, 1]), np.array([[0, 0, 0]]), scores)

    def test_safe_cli_failure(self):
        output = io.StringIO()
        with patch.object(subject.NUMERIC.__class__, 'read_bytes', side_effect=ValueError('synthetic secret')), \
                patch.object(subject.frozen.prior.audit, '_read', return_value=b''), \
                contextlib.redirect_stderr(output), self.assertRaises(SystemExit):
            subject.main([])
        self.assertNotIn('synthetic secret', output.getvalue())
        self.assertIn('private details suppressed', output.getvalue())


if __name__ == '__main__':
    unittest.main()
