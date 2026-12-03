import tempfile
from pathlib import Path
import unittest

import numpy as np

import verify_blind_pairwise_loso as verify


class IndependentVerifierTest(unittest.TestCase):
    def test_independent_numeric_recomputation_and_public_report_match(self):
        groups = np.array([0, 1, 2], dtype=np.int64)
        clips = np.eye(3, dtype=np.float32)[np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]])]
        pairs = np.array([[0, 0, 1], [1, 1, 2], [2, 2, 0]], dtype=np.int64)
        baseline = np.array([[2., 1., 0.], [0., 2., 1.], [1., 0., 2.]])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            numeric = root / "anonymous.npz"
            np.savez_compressed(numeric, song_group=groups, clip_unit_vectors=clips,
                                pair_endpoints=pairs, frozen_relative_diffusion_scores=baseline)
            result = verify.independent_recompute(numeric)
            report = root / "report.md"
            report.write_text("\n".join([
                f"| Pairwise L2 logistic LOSO | {result['pairwise_loso_mean_per_song_concordance']:.4%} |",
                f"| 冻结 RelativeDiff 基线 | {result['relative_diffusion_mean_per_song_concordance']:.4%} |",
                f"配对差值（新模型−基线）：**{result['paired_difference']:+.4%}**",
                f"**{result['songs']} 首** {result['observations']} 个观测 "
                f"{result['strict_directed_preference_pairs']} 个严格有向偏好对",
            ]), encoding="utf-8")
            self.assertTrue(verify.verify_report(result, report))

    def test_verifier_rejects_nonunit_numeric_clip_vectors(self):
        groups = np.array([0, 1], dtype=np.int64)
        clips = np.ones((2, 3, 4), dtype=np.float32)
        pairs = np.array([[0, 0, 1], [1, 1, 2]], dtype=np.int64)
        baseline = np.zeros((2, 3), dtype=np.float64)
        with tempfile.TemporaryDirectory() as folder:
            numeric = Path(folder) / "anonymous.npz"
            np.savez_compressed(numeric, song_group=groups, clip_unit_vectors=clips,
                                pair_endpoints=pairs, frozen_relative_diffusion_scores=baseline)
            with self.assertRaises(ValueError):
                verify.independent_recompute(numeric)


if __name__ == "__main__":
    unittest.main()
