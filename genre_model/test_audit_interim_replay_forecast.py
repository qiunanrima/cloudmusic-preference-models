"""Synthetic-only tests for Dec. 3 interim frozen replay metrics."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
import unittest

import audit_interim_replay_forecast as audit


class InterimReplayForecastTests(unittest.TestCase):
    def setUp(self):
        self.ids = [f"SYNTHETIC_{index:03d}" for index in range(audit.EXPECTED_IDS)]
        self.cutoff = audit.OBSERVED_SINCE
        self.start = datetime(2026, 11, 29, tzinfo=timezone(timedelta(hours=8)))
        self.base_stamp = datetime(2026, 12, 1, 0, 40, tzinfo=timezone(timedelta(hours=8)))
        self.end_stamp = self.cutoff + timedelta(minutes=15)
        forecast = {
            "start": self.start.isoformat(),
            "methods": list(audit.METHODS),
            "rows": [[sid, *[float(360 - i) for _ in audit.METHODS]]
                     for i, sid in enumerate(self.ids)],
        }
        baseline = {
            "updatedAt": self.base_stamp.isoformat(),
            "counts": {
                sid: {"playCount": 10,
                      "observedAt": (self.base_stamp - timedelta(minutes=1)).isoformat()}
                for sid in self.ids
            },
        }
        endpoint_counts = {}
        for i, sid in enumerate(self.ids):
            stamp = self.cutoff if i == 0 else self.cutoff + timedelta(seconds=1)
            endpoint_counts[sid] = {
                "playCount": 11 if i < 25 else 10,
                "observedAt": stamp.isoformat(),
                "privateText": f"PRIVATE_TEST_MARKER_{sid}",
            }
        endpoint = {"updatedAt": self.end_stamp.isoformat(), "counts": endpoint_counts}
        self.forecast_raw = json.dumps(forecast, separators=(",", ":")).encode()
        self.baseline_raw = json.dumps(baseline, separators=(",", ":")).encode()
        self.endpoint_raw = json.dumps(endpoint, separators=(",", ":")).encode()

    def report(self):
        return audit._evaluate(self.forecast_raw, self.baseline_raw, self.endpoint_raw,
                               hashlib.sha256(self.forecast_raw).hexdigest(),
                               hashlib.sha256(self.baseline_raw).hexdigest(), self.cutoff)

    def test_aggregates_all_four_metrics_and_never_emits_private_rows(self):
        report = self.report()
        self.assertEqual(report["valid_ids"], 360)
        self.assertEqual(report["excluded"], {
            "missing_count": 0, "stale_observation": 0,
            "unknown_observation_time": 0, "decreased_count": 0,
        })
        self.assertEqual(report["increment_summary"]["positive_ids"], 25)
        self.assertEqual(report["increment_summary"]["total_positive_increment"], 25)
        for method in audit.METHODS:
            self.assertGreater(report["forecasts"][method]["spearman_increment"], 0)
            self.assertIsNotNone(report["forecasts"][method]["auc_any_increment"])
            self.assertEqual(report["forecasts"][method]["top50_growth_hits"], 25)
        self.assertEqual(len(report["top50_pairwise_hit_decomposition"]), 6)
        encoded = json.dumps(report, ensure_ascii=False)
        self.assertNotIn("SYNTHETIC_000", encoded)
        self.assertNotIn("PRIVATE_TEST_MARKER", encoded)

    def test_cutoff_is_inclusive_and_fixed_top50_does_not_replace(self):
        report = self.report()
        self.assertEqual(report["observed_since_inclusive"], audit._report_time(self.cutoff))
        first = report["forecasts"]["count"]
        self.assertEqual(first["top50_growth_hits"], 25)

    def test_reports_common_and_exclusive_hits_separately(self):
        row = self.report()["top50_pairwise_hit_decomposition"][0]
        self.assertEqual(row["common_top50"], 50)
        self.assertEqual(row["common_growth_hits"], 25)
        self.assertEqual(row["left_only_growth_hits"], 0)
        self.assertEqual(row["right_only_growth_hits"], 0)
        self.assertEqual(row["left_minus_right_growth_hits"], 0)

    def test_rejects_wrong_precommitted_digest(self):
        with self.assertRaisesRegex(audit.AuditError, "forecast digest"):
            audit._evaluate(self.forecast_raw, self.baseline_raw, self.endpoint_raw,
                            "0" * 64, hashlib.sha256(self.baseline_raw).hexdigest(), self.cutoff)

    def test_rejects_incomplete_or_different_endpoint_id_set(self):
        doc = json.loads(self.endpoint_raw)
        doc["counts"].pop(self.ids[-1])
        altered = json.dumps(doc).encode()
        with self.assertRaisesRegex(audit.AuditError, "checkpoint does not match"):
            audit._evaluate(self.forecast_raw, self.baseline_raw, altered, None, None, self.cutoff)

    def test_excludes_stale_unknown_and_decreased_rows(self):
        doc = json.loads(self.endpoint_raw)
        doc["counts"][self.ids[0]]["observedAt"] = (self.cutoff - timedelta(microseconds=1)).isoformat()
        doc["counts"][self.ids[1]].pop("observedAt")
        doc["counts"][self.ids[2]]["playCount"] = None
        doc["counts"][self.ids[3]]["playCount"] = 9
        self.endpoint_raw = json.dumps(doc).encode()
        report = self.report()
        self.assertEqual(report["valid_ids"], 356)
        self.assertEqual(report["excluded"], {
            "missing_count": 1, "stale_observation": 1,
            "unknown_observation_time": 1, "decreased_count": 1,
        })

    def test_preexisting_ties_are_broken_by_ascending_string_id(self):
        forecast = json.loads(self.forecast_raw)
        for row in forecast["rows"]:
            row[1:] = [0.0] * len(audit.METHODS)
        forecast["rows"][0][1:] = [1.0] * len(audit.METHODS)
        forecast["rows"][1][1:] = [1.0] * len(audit.METHODS)
        self.forecast_raw = json.dumps(forecast, separators=(",", ":")).encode()
        _, _, scores = audit._forecast(forecast)
        ranked = sorted(scores["count"], key=lambda sid: (-scores["count"][sid], sid))
        self.assertEqual(ranked[:2], sorted(self.ids[:2]))


if __name__ == "__main__":
    unittest.main()
