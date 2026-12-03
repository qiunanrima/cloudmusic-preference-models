"""Synthetic-only tests for the aggregate replay-growth audit."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest

import audit_replay_growth as audit


class ReplayGrowthAuditTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="replay-growth-synthetic-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.ids = [f"SYNTHETIC_PRIVATE_ID_{index:03d}" for index in range(360)]
        self.id_file = self.root / "frozen_ids.txt"
        self.id_file.write_text("\n".join(self.ids) + "\n", encoding="utf-8")
        self.baseline_file = self.root / "baseline.json"
        self.checkpoints = self.root / "checkpoints"
        self.checkpoints.mkdir()
        self.base_time = datetime(2026, 12, 1, tzinfo=timezone(timedelta(hours=8)))
        self.write_snapshot(self.baseline_file, 0, baseline=True)
        self.write_snapshot(self.checkpoints / "checkpoint_001.private.json", 1)

    def build_report(self):
        return audit.build_report(self.id_file, self.baseline_file, self.checkpoints,
                                  expected_baseline_sha256=None)

    def write_snapshot(self, path, generation, baseline=False, ids=None):
        stamp = self.base_time + timedelta(days=generation, seconds=500)
        records = {}
        selected_ids = self.ids if ids is None else ids
        for index, record_id in enumerate(selected_ids):
            previous = index + 10
            increment = (index % 3) - 1
            count = previous if baseline else previous + increment
            row_time = self.base_time + timedelta(seconds=index)
            if not baseline:
                row_time += timedelta(days=1, seconds=index % 5)
            records[record_id] = {
                "playCount": count,
                "observedAt": row_time.isoformat(),
                "text": "PRIVATE_SYNTHETIC_TEXT_MARKER",
            }
        document = {"updatedAt": stamp.isoformat(), "counts": records}
        path.write_text(json.dumps(document), encoding="utf-8")

    def test_aggregates_complete_exact_id_set_without_private_values(self):
        report = self.build_report()
        counts = report["counts"]
        self.assertTrue(report["id_set_exact"])
        self.assertEqual(report["valid_ids"], 360)
        self.assertEqual(counts["growth_ids"], 120)
        self.assertEqual(counts["unchanged_ids"], 120)
        self.assertEqual(counts["decrease_ids"], 120)
        self.assertEqual(counts["growth_sum"], 120)
        self.assertEqual(counts["decrease_magnitude_sum"], 120)
        self.assertEqual(counts["net_change_sum"], 0)
        self.assertEqual(report["timestamps"]["snapshot_interval_seconds"], 86400.0)
        self.assertGreater(report["timestamps"]["per_id_observation_interval"]["minimum_seconds"], 0)
        encoded = json.dumps(report, ensure_ascii=False)
        self.assertNotIn("SYNTHETIC_PRIVATE_ID_", encoded)
        self.assertNotIn("PRIVATE_SYNTHETIC_TEXT_MARKER", encoded)

    def test_latest_incomplete_checkpoint_is_not_replaced_by_older_complete_one(self):
        self.write_snapshot(self.checkpoints / "checkpoint_002.private.json", 2,
                            ids=self.ids[:-1])
        with self.assertRaisesRegex(ValueError, "exact frozen ID set"):
            self.build_report()

    def test_rejects_same_size_but_different_id_set(self):
        wrong_ids = [*self.ids[:-1], "SYNTHETIC_PRIVATE_EXTRA_ID"]
        self.write_snapshot(self.checkpoints / "checkpoint_002.private.json", 2,
                            ids=wrong_ids)
        with self.assertRaisesRegex(ValueError, "exact frozen ID set"):
            self.build_report()

    def test_rejects_missing_or_naive_observation_timestamp(self):
        document = json.loads(self.baseline_file.read_text(encoding="utf-8"))
        first = next(iter(document["counts"].values()))
        first["observedAt"] = "2026-12-01T00:00:00"
        self.baseline_file.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "timezone"):
            self.build_report()

    def test_rejects_boolean_count_and_stale_timestamp(self):
        endpoint = self.checkpoints / "checkpoint_001.private.json"
        document = json.loads(endpoint.read_text(encoding="utf-8"))
        row = next(iter(document["counts"].values()))
        row["playCount"] = True
        endpoint.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid count"):
            self.build_report()

    def test_rejects_baseline_digest_mismatch(self):
        with self.assertRaisesRegex(ValueError, "integrity digest"):
            audit.build_report(self.id_file, self.baseline_file, self.checkpoints)

    def test_rejects_row_timestamp_after_snapshot_timestamp(self):
        endpoint = self.checkpoints / "checkpoint_001.private.json"
        document = json.loads(endpoint.read_text(encoding="utf-8"))
        first = next(iter(document["counts"].values()))
        first["observedAt"] = "2026-12-04T00:00:00+08:00"
        endpoint.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exceeds its snapshot"):
            self.build_report()


if __name__ == "__main__":
    unittest.main()
