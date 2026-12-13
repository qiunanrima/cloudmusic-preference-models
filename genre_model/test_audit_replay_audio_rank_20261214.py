"""Synthetic regression tests only; never load private inputs."""
import contextlib
import hashlib
import io
import json
import unittest
from unittest.mock import patch

import audit_replay_audio_rank_20261214 as target


class AudioRankTests(unittest.TestCase):
    def inputs(self):
        ids = [f"SYNTHETIC_{i:03d}" for i in range(360)]
        forecast = {"start": "2026-11-29T00:00:00+08:00",
                    "methods": list(target.audit.METHODS),
                    "rows": [[sid, i, i, i % 7, -i] for i, sid in enumerate(ids)]}
        docs = [forecast]
        for k, stamp in enumerate(("2026-12-01T00:40:00+08:00",
                                   "2026-12-03T08:00:00+08:00",
                                   "2026-12-14T01:00:00+08:00")):
            docs.append({"updatedAt": stamp, "counts": {
                sid: {"playCount": 10 + (int(i % 2 == 0) if k >= 1 else 0)
                      + (int(i % 3 == 0) if k == 2 else 0), "observedAt": stamp,
                      "privateText": "PRIVATE_MARKER"} for i, sid in enumerate(ids)}})
        return docs

    def evaluate(self, docs):
        raws = [json.dumps(d).encode() for d in docs]
        return target.evaluate(raws, [hashlib.sha256(r).hexdigest() for r in raws])

    def test_disjoint_periods_and_aggregate_privacy(self):
        report = self.evaluate(self.inputs())
        early, late = report["periods"].values()
        self.assertEqual(early["global"]["growth"], 180)
        self.assertEqual(late["global"]["growth"], 120)
        self.assertEqual(late["global"]["pairs"], 120 * 240)
        self.assertEqual(report["frozen_band_sizes"], [90] * 4)
        self.assertNotIn("SYNTHETIC", json.dumps(report))
        self.assertNotIn("PRIVATE_MARKER", json.dumps(report))

    def test_average_ranks_are_global_and_ties_are_half(self):
        scores = {"count_per_day": dict(a=1, b=1, c=3),
                  "diffusion_peak": dict(a=3, b=2, c=1)}
        combo = target.add_combination(set("abc"), scores)["equal_rank_sum"]
        self.assertEqual(combo, dict(a=4.5, b=3.5, c=4.0))
        self.assertEqual(target.matched._auc([1, 2], [1, 3]), 0.375)
        self.assertEqual(target.matched._auc([1], [1]), 0.5)
        self.assertIsNone(target.matched._auc([], [1]))

    def test_right_closed_ties_and_empty_bands(self):
        ids = set("abcdefgh")
        scores = {"recent_add": dict(zip(sorted(ids), [0, 1, 1, 1, 2, 3, 4, 5]))}
        cuts, bands, sizes = target.matched._bands(ids, scores)
        self.assertEqual(cuts, [1.0, 1.5, 3.25])
        self.assertEqual(sizes, [4, 0, 2, 2])
        self.assertEqual({bands[s] for s in "bcd"}, {0})

    def test_pair_weighting_not_band_mean_and_missing_class(self):
        ids = set("abcdefg")
        scores = {m: dict(zip("abcdefg", [2, 1, 0, 0, 1, 1, 1])) for m in target.METHODS}
        bands = dict(zip("abcdefg", [0, 0, 0, 1, 1, 1, 1]))
        before = dict.fromkeys(ids, 0)
        after = {s: int(s in "ad") for s in ids}
        result = target.period_report(ids, scores, bands, before, after)
        self.assertEqual(result["within_band"]["pairs"], 5)
        self.assertEqual(result["within_band"]["auc"]["recent_add"], 0.4)
        self.assertIsNone(result["bands"][2]["auc"]["recent_add"])
        self.assertEqual(result["within_band"]["combination_minus_daily"], 0.0)

    def test_rejects_invalid_inputs(self):
        for mutation in ("missing", "unknown_time", "stale", "reverse", "decline"):
            docs = self.inputs()
            sid = "SYNTHETIC_000"
            if mutation == "missing":
                del docs[3]["counts"][sid]
            elif mutation == "unknown_time":
                del docs[3]["counts"][sid]["observedAt"]
            elif mutation == "stale":
                docs[3]["counts"][sid]["observedAt"] = "2026-12-13T23:59:59+08:00"
            elif mutation == "reverse":
                docs[2]["counts"][sid]["observedAt"] = docs[1]["updatedAt"]
            else:
                docs[3]["counts"][sid]["playCount"] = 0
            with self.subTest(mutation=mutation), self.assertRaises(target.audit.AuditError):
                self.evaluate(docs)
        with self.assertRaises(target.audit.AuditError):
            target.evaluate([b"PRIVATE_MARKER"] * 4)

    def test_cli_suppresses_private_exception(self):
        stderr = io.StringIO()
        with patch.object(target.audit, "_read", side_effect=ValueError("PRIVATE_MARKER")):
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
                target.main([])
        self.assertNotIn("PRIVATE_MARKER", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
