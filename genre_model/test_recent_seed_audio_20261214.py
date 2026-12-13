"""Synthetic-only tests: no private inputs or row-level diagnostic output."""
import contextlib
import hashlib
import io
import unittest
from unittest.mock import patch

import numpy as np

import audit_recent_seed_audio_20261214 as subject


class SyntheticTests(unittest.TestCase):
    def fixture(self):
        ids = ["s", "t", "2", "10", "z"]
        songs = [{"behavior": {"signal_ids": [s]}} for s in ids]
        raw = np.array([[2, 0], [0, 3], [4, 0], [0, 5], [-2, 0]], dtype=np.float32)
        vectors, groups = subject.map_audio(ids, songs, raw, np.array([7, 8, 7, 9, 10]))
        return ids, songs, raw, vectors, groups

    def test_float64_alignment_and_normalization(self):
        ids, songs, raw, vectors, groups = self.fixture()
        self.assertEqual(vectors.dtype, np.float64)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1)
        reversed_vectors, reversed_groups = subject.map_audio(ids[::-1], songs, raw, groups)
        np.testing.assert_array_equal(reversed_vectors, vectors[::-1])
        np.testing.assert_array_equal(reversed_groups, groups[::-1])

    def test_mapping_rejects_missing_duplicate_multiple_and_bad_vectors(self):
        ids, songs, raw, _, groups = self.fixture()
        for altered in (songs[:-1], songs + [songs[0]],
                        [{"behavior": {"signal_ids": ["s", "extra"]}}] + songs[1:]):
            with self.assertRaises(subject.Error):
                subject.map_audio(ids, altered, raw, groups)
        for altered in ([songs[0]] + songs[:-1], songs[:-1]):
            with self.assertRaises(subject.Error):
                subject.map_audio(ids, altered, raw[:len(altered)], groups[:len(altered)])
        for bad in (np.zeros_like(raw), np.full_like(raw, np.nan)):
            with self.assertRaises(subject.Error):
                subject.map_audio(ids, songs, bad, groups)
        with self.assertRaises(subject.Error):
            subject.map_audio(ids, songs, raw, groups[:-1])

    def test_recording_exclusion_background_includes_seeds_and_candidates(self):
        ids, _, _, vectors, groups = self.fixture()
        candidates, scores, coverage = subject.score_candidates(
            ids, vectors, groups, {"s", "t"}, dict.fromkeys(ids, 1))
        # Candidate 2 excludes itself AND seed s, leaving seed t only.
        self.assertEqual(candidates, ["2", "10", "z"])
        self.assertAlmostEqual(scores["A"]["2"], 0)
        self.assertAlmostEqual(scores["B"]["2"], 1 / 3)
        # Candidate 10 background contains both seeds and both other candidates.
        self.assertAlmostEqual(scores["A"]["10"], .5)
        self.assertAlmostEqual(scores["B"]["10"], .25)
        self.assertEqual(coverage["excluded_seed_pairs"], 1)
        self.assertEqual(coverage["excluded_background_pairs_beyond_self"], 1)
        self.assertEqual(coverage["candidate_seed_reference_min_max"], [1, 2])
        # C ties all receive rank 2; B ascending ranks are z=1, 10=2, 2=3.
        self.assertEqual(scores["D"], {"2": 5., "10": 4., "z": 3.})
        with self.assertRaises(subject.Error):
            subject.score_candidates(ids, vectors, np.zeros(5, dtype=int), {"s", "t"},
                                     dict.fromkeys(ids, 1))

    def test_auc_ties_pair_weighting_and_string_top50_ties(self):
        ids = [str(i) for i in range(52)]
        scores = {m: dict.fromkeys(ids, 0.) for m in subject.METHODS}
        ordered = sorted(ids)
        increments = dict.fromkeys(ids, 0)
        increments[ordered[0]] = 3
        increments[ordered[-1]] = 7
        bands = {s: int(i >= 10) for i, s in enumerate(ordered)}
        result = subject.metrics(ids, scores, bands, increments)
        self.assertEqual(result["global"]["pairs"], 100)
        self.assertEqual(result["within_band"]["pairs"], 50)
        for m in subject.METHODS:
            self.assertEqual(result["global"]["auc"][m], .5)
            self.assertEqual(result["top50"][m], {"selected": 50, "growth_hits": 1, "increment_sum": 3})
        scores = {m: {s: float(i) for i, s in enumerate(ordered)} for m in subject.METHODS}
        result = subject.metrics(ids, scores, bands, increments)
        self.assertAlmostEqual(result["within_band"]["auc"]["A"], 41 / 50)
        self.assertIsNone(result["bands"][2]["auc"]["A"])

    def test_frozen_banding_ties_not_split(self):
        ids = {str(i) for i in range(8)}
        _, bands, sizes = subject.prior.matched._bands(ids, {"recent_add": dict.fromkeys(ids, 1.)})
        self.assertEqual(sizes, [8, 0, 0, 0])
        self.assertEqual(set(bands.values()), {0})

    def test_digests_and_safe_cli_failure(self):
        for i in range(4):
            raws = [b"synthetic"] * 4
            raws[i] += b"changed"
            expected = [hashlib.sha256(b"synthetic").hexdigest()] * 4
            with self.assertRaises(subject.Error):
                subject.prior.evaluate(raws, expected)
        for name in subject.MODEL_DIGESTS:
            expected = {n: hashlib.sha256(b"synthetic").hexdigest() for n in subject.MODEL_DIGESTS}
            raws = dict.fromkeys(expected, b"synthetic")
            raws[name] = b"modified"
            with patch.object(subject.prior, "evaluate", return_value={}), \
                    patch.object(subject, "MODEL_DIGESTS", expected), self.assertRaises(subject.Error):
                subject.evaluate([], raws)
        output = io.StringIO()
        with patch.object(subject.prior.audit, "_read", side_effect=ValueError("synthetic secret")), \
                contextlib.redirect_stderr(output), self.assertRaises(SystemExit):
            subject.main([])
        self.assertNotIn("synthetic secret", output.getvalue())
        self.assertIn("private details suppressed", output.getvalue())


if __name__ == "__main__":
    unittest.main()
