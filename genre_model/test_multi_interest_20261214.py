"""Synthetic-only multi-interest checks; never load private inputs."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import rankdata

import audit_multi_interest_20261214 as subject


class SyntheticTests(unittest.TestCase):
    def fixture(self):
        ids = ["s4", "s2", "s1", "s3", "2", "10", "z"]
        vectors = np.array([[1, .1], [0, 1], [1, 0], [-1, .1], [1, 1], [1, -1], [-1, -1]], dtype=np.float64)
        vectors /= np.linalg.norm(vectors, axis=1)[:, None]
        groups = np.array([1, 2, 3, 4, 1, 5, 6])
        return ids, vectors, groups, set(ids[:4]), dict.fromkeys(ids, 1.)

    def test_exclusion_cluster_means_background_and_ranks(self):
        ids, vectors, groups, seeds, daily = self.fixture()
        candidates, scores, coverage = subject.score_candidates(ids, vectors, groups, seeds, daily)
        # Candidate 2 excludes s4: three singleton clusters. Background includes all
        # remaining seeds and both other candidates, excluding itself and s4.
        cosine = vectors @ vectors.T
        expected = max(cosine[4, j] for j in [1, 2, 3]) - cosine[4, [1, 2, 3, 5, 6]].mean()
        self.assertAlmostEqual(scores["M"]["2"], expected)
        self.assertEqual(coverage["excluded_seed_pairs"], 1)
        self.assertEqual(coverage["cluster_size_patterns"], [
            {"sizes_ascending": [1, 1, 1], "candidates": 1},
            {"sizes_ascending": [1, 1, 2], "candidates": 2}])
        for m, source in (("D", "B"), ("F", "M")):
            expected_ranks = rankdata([scores[source][s] for s in candidates]) + 2
            np.testing.assert_array_equal([scores[m][s] for s in candidates], expected_ranks)
        # A permuted input must still send seed vectors in STRING ID order.
        with patch.object(subject, "linkage", wraps=subject.linkage) as wrapped:
            perm = list(range(len(ids)))[::-1]
            c2, sc2, _ = subject.score_candidates([ids[i] for i in perm], vectors[perm], groups[perm], seeds, daily)
            np.testing.assert_array_equal(wrapped.call_args_list[0].args[0], vectors[[2, 1, 3, 0]])
        for m in subject.ALL_METHODS:
            for s in candidates:
                self.assertAlmostEqual(scores[m][s], sc2[m][s])
        self.assertEqual(subject.fingerprint(candidates, scores), subject.fingerprint(c2, sc2))

    def test_fixed_linkage_and_max_cluster_average(self):
        args = self.fixture()
        with patch.object(subject, "linkage", wraps=subject.linkage) as link, \
                patch.object(subject, "cut_tree", wraps=subject.cut_tree) as cut:
            candidates, scores, _ = subject.score_candidates(*args)
        self.assertTrue(all(c.kwargs == {"method": "average", "metric": "cosine"} for c in link.call_args_list))
        self.assertTrue(all(c.kwargs == {"n_clusters": 3} for c in cut.call_args_list))
        ids, vectors, groups, seeds, _ = args
        # Independent three-cluster construction: the closest pair is s1/s4.
        i = ids.index("10")
        means = [vectors[[2, 0]].mean(axis=0), vectors[1], vectors[3]]
        expected = max(vectors[i] @ center for center in means) - (vectors[groups != groups[i]] @ vectors[i]).mean()
        self.assertAlmostEqual(scores["M"]["10"], expected)
        with self.assertRaises(subject.Error):
            subject.score_candidates(ids, vectors, groups, {"s4", "s2", "s1"}, args[-1])

    def test_ties_fingerprint_overlap_and_metrics(self):
        ids = [str(i) for i in range(52)]
        scores = {m: dict.fromkeys(ids, 0.) for m in subject.ALL_METHODS}
        expected = hashlib.sha256(json.dumps([sorted(ids)] * 5, separators=(",", ":")).encode()).hexdigest()
        summary = subject.ranking_summary(ids, scores)
        self.assertEqual(summary["ranking_sha256"], expected)
        self.assertEqual(set(summary["top50_overlap"].values()), {50})
        increments = dict.fromkeys(ids, 0)
        increments[sorted(ids)[0]], increments[sorted(ids)[-1]] = 3, 7
        bands = {s: int(i >= 10) for i, s in enumerate(sorted(ids))}
        result = subject.metrics(ids, scores, bands, increments)
        self.assertEqual(result["global"]["F_minus_D"], 0.)
        self.assertEqual(result["within_band"]["pairs"], 50)
        for m in subject.ALL_METHODS:
            self.assertEqual(result["global"]["auc"][m], .5)
            self.assertEqual(result["top50"][m]["growth_hits"], 1)
            self.assertEqual(result["top50"][m]["increment_sum"], 3)
        for m in subject.ALL_METHODS:
            scores[m] = {s: float(i) for i, s in enumerate(sorted(ids))}
        result = subject.metrics(ids, scores, bands, increments)
        self.assertAlmostEqual(result["within_band"]["auc"]["F"], 41 / 50)
        self.assertIsNone(result["bands"][3]["auc"]["F"])

    def test_private_exclusive_creation_comparison_and_safe_failure(self):
        with TemporaryDirectory(dir="C:/Users/QiuNan/AppData/Local/Temp/opencode") as folder:
            path = Path(folder) / "synthetic.private.json"
            document = {"candidates": [{"id": "synthetic", "scores": {"F": 2.}}]}
            first = subject.save_private(document, path)
            before = path.read_bytes()
            self.assertEqual(first["status"], "created")
            self.assertEqual(subject.save_private(document, path)["status"], "verified_existing")
            with self.assertRaises(subject.Error):
                subject.save_private({}, path)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(first["sha256"], hashlib.sha256(before).hexdigest())
        output = io.StringIO()
        with patch.object(subject.base.prior.audit, "_read", side_effect=ValueError("synthetic secret")), \
                contextlib.redirect_stderr(output), self.assertRaises(SystemExit):
            subject.main([])
        self.assertNotIn("synthetic secret", output.getvalue())
        self.assertIn("private details suppressed", output.getvalue())

    def test_frozen_digest_rejection(self):
        for i in range(4):
            raws = [b"changed"] * 4
            with self.assertRaises(subject.Error):
                subject.evaluate(raws, {})
        with patch.object(subject.base.prior, "evaluate", return_value={}):
            for name in subject.base.MODEL_DIGESTS:
                with self.assertRaises(subject.Error):
                    subject.evaluate([], dict.fromkeys(subject.base.MODEL_DIGESTS, b"changed"))


if __name__ == "__main__":
    unittest.main()
