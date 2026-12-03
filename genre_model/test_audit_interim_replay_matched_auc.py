"""Synthetic-only tests for the Dec. 3 within-recency matched AUC diagnostic."""
from datetime import timedelta
import hashlib
import json
import unittest

import numpy as np

import audit_interim_replay_forecast as prior_audit
import audit_interim_replay_matched_auc as audit


class InterimReplayMatchedAUCTests(unittest.TestCase):
    def test_linear_quantile_bands_are_right_closed_and_never_split_ties(self):
        ids = {f"SYNTHETIC_{index}" for index in range(8)}
        values = [0.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        scores = {audit.RECENCY_METHOD: dict(zip(sorted(ids), values, strict=True))}

        cutoffs, bands, sizes = audit._bands(ids, scores)

        expected = np.quantile(values, [0.25, 0.5, 0.75], method="linear")
        np.testing.assert_allclose(cutoffs, expected)
        self.assertEqual(sizes, [4, 0, 2, 2])
        tied_bands = {bands[sid] for sid in ids if scores[audit.RECENCY_METHOD][sid] == 1.0}
        self.assertEqual(len(tied_bands), 1)
        self.assertEqual(sum(sizes), 8)
        for sid, score in scores[audit.RECENCY_METHOD].items():
            self.assertEqual(bands[sid], int(np.searchsorted(cutoffs, score, side="left")))

    def test_pair_weighted_auc_and_cross_band_decomposition_reconstruct_overall(self):
        positives = []
        unchanged = []
        for band in range(4):
            positives.append({"band": band, audit.RECENCY_METHOD: float(band),
                              audit.COMPARISON_METHOD: 1.0})
            unchanged.append({"band": band, audit.RECENCY_METHOD: float(band),
                              audit.COMPARISON_METHOD: 0.0})
        cells = [audit._pair_cell(positives, unchanged, p_band, n_band)
                 for p_band in range(4) for n_band in range(4)]
        within = [cell for cell in cells if cell["positive_band"] == cell["unchanged_band"]]
        cross = [cell for cell in cells if cell["positive_band"] != cell["unchanged_band"]]

        self.assertEqual(sum(cell["available_pairs"] for cell in within), 4)
        self.assertEqual(sum(cell["available_pairs"] for cell in cross), 12)
        self.assertEqual(audit._weighted_auc(within, "recency_auc"), 0.5)
        self.assertEqual(audit._weighted_auc(within, "count_per_day_auc"), 1.0)
        self.assertEqual(audit._weighted_auc(cross, "recency_auc"), 0.5)
        self.assertEqual(audit._weighted_auc(cross, "count_per_day_auc"), 1.0)
        self.assertEqual(audit._weighted_auc(cells, "recency_auc"), 0.5)
        self.assertEqual(audit._weighted_auc(cells, "count_per_day_auc"), 1.0)

    def _synthetic_inputs(self):
        ids = [f"SYNTHETIC_{index:03d}" for index in range(prior_audit.EXPECTED_IDS)]
        start = "2026-11-29T00:00:00+08:00"
        baseline_stamp = "2026-12-01T00:40:00+08:00"
        cutoff = prior_audit.OBSERVED_SINCE
        endpoint = {
            "updatedAt": (cutoff + timedelta(minutes=15)).isoformat(),
            "counts": {
                sid: {
                    "playCount": 11 if index % 2 == 0 else 10,
                    "observedAt": (cutoff + timedelta(seconds=1)).isoformat(),
                    "privateText": f"PRIVATE_TEST_MARKER_{sid}",
                }
                for index, sid in enumerate(ids)
            },
        }
        forecast = {
            "start": start,
            "methods": list(prior_audit.METHODS),
            "rows": [[sid, *[float(index) for _ in prior_audit.METHODS]]
                     for index, sid in enumerate(ids)],
        }
        baseline = {
            "updatedAt": baseline_stamp,
            "counts": {
                sid: {"playCount": 10, "observedAt": baseline_stamp}
                for sid in ids
            },
        }
        raw = [json.dumps(doc, separators=(",", ":")).encode()
               for doc in (forecast, baseline, endpoint)]
        return raw

    def _report(self):
        raws = self._synthetic_inputs()
        digests = [hashlib.sha256(raw).hexdigest() for raw in raws]
        return audit._build_report_from_raw(
            *raws, *digests, prior_audit.OBSERVED_SINCE,
        )

    def test_report_is_aggregate_only_and_pair_decomposition_is_complete(self):
        report = self._report()

        self.assertEqual(report["valid_ids"], 360)
        self.assertEqual(report["banding"]["frozen_band_sizes"], [90, 90, 90, 90])
        self.assertEqual(report["banding"]["valid_band_sizes"], [90, 90, 90, 90])
        self.assertEqual(len(report["within_recency_bands"]), 4)
        decomposition = report["pair_weighted_decomposition"]
        self.assertEqual(decomposition["available_pairs"], 180 * 180)
        self.assertEqual(decomposition["within_band_pairs"]
                         + decomposition["cross_band_pairs"], 180 * 180)
        self.assertEqual(report["prior_report_top50"]["overlap_counts"][
            "count:recent_add"], 50)
        encoded = json.dumps(report, ensure_ascii=False)
        self.assertNotIn("SYNTHETIC_000", encoded)
        self.assertNotIn("PRIVATE_TEST_MARKER", encoded)

    def test_rejects_published_checkpoint_digest_mismatch(self):
        raws = self._synthetic_inputs()
        forecast_sha, baseline_sha = [hashlib.sha256(raw).hexdigest() for raw in raws[:2]]
        with self.assertRaisesRegex(prior_audit.AuditError, "checkpoint digest"):
            audit._build_report_from_raw(
                *raws, forecast_sha, baseline_sha, "0" * 64,
                prior_audit.OBSERVED_SINCE,
            )


if __name__ == "__main__":
    unittest.main()
