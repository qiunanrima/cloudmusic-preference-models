"""Synthetic-only coverage for aggregate two-interval replay persistence."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import timedelta
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import audit_interim_replay_persistence as persistence


class ReplayPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.ids = [f"SYNTHETIC_{i:03d}" for i in range(360)]
        self.start = persistence.audit._timestamp("2026-11-29T14:41:00+08:00")
        self.middle = persistence.audit._timestamp("2026-12-01T00:43:00+08:00")
        self.cutoff = persistence.audit.OBSERVED_SINCE
        self.end = self.cutoff + timedelta(minutes=15)
        self.forecast = {
            "start": self.start.isoformat(), "methods": list(persistence.audit.METHODS),
            "rows": [[sid, 10, -float(i + 1), 10 / (i + 1), float(i)]
                     for i, sid in enumerate(self.ids)],
        }
        self.november = {"updatedAt": self.start.isoformat(), "counts": {
            sid: {"playCount": 10, "privateText": "PRIVATE_TEST_MARKER"} for sid in self.ids}}
        self.baseline = {"updatedAt": self.middle.isoformat(), "counts": {}}
        self.checkpoint = {"updatedAt": self.end.isoformat(), "counts": {}}
        for i, sid in enumerate(self.ids):
            base = 11 if i < 40 else 10
            self.baseline["counts"][sid] = {
                "playCount": base,
                "observedAt": (self.middle - timedelta(seconds=360 - i)).isoformat(),
            }
            self.checkpoint["counts"][sid] = {
                "playCount": base + int(i < 12 or 40 <= i < 60),
                "observedAt": (self.cutoff + timedelta(seconds=i)).isoformat(),
            }

    def raws(self):
        return tuple(json.dumps(document, separators=(",", ":")).encode()
                     for document in (self.forecast, self.november, self.baseline, self.checkpoint))

    def report(self):
        raws = self.raws()
        return persistence._build_report_from_raw(
            *raws, tuple(hashlib.sha256(raw).hexdigest() for raw in raws))

    def test_table_rates_difference_and_totals(self):
        report = self.report()
        self.assertEqual(report["valid_songs"], 360)
        self.assertEqual(report["excluded_songs"], 0)
        self.assertEqual(report["two_by_two"]["counts"], [[12, 28], [20, 300]])
        groups = report["subgroups"]
        self.assertEqual(groups["prior_growth"]["later_growth_rate"], 0.3)
        self.assertEqual(groups["prior_unchanged"]["later_growth_rate"], 0.0625)
        self.assertEqual(report["risk_difference"]["estimate"], 0.2375)
        changes = report["count_changes_before_time_and_decline_exclusions"]
        self.assertEqual(changes["november_to_dec1"]["positive_increment_sum"], 40)
        self.assertEqual(changes["dec1_to_dec3"]["positive_increment_sum"], 32)

    def test_output_contains_no_private_rows_or_paths(self):
        encoded = json.dumps(self.report(), allow_nan=False)
        for marker in (*self.ids, "PRIVATE_TEST_MARKER", "playCount", "observedAt\""):
            self.assertNotIn(marker, encoded)

    def test_growth_uses_positive_difference_regardless_of_magnitude(self):
        self.baseline["counts"][self.ids[0]]["playCount"] = 21
        self.checkpoint["counts"][self.ids[0]]["playCount"] = 26
        report = self.report()
        self.assertEqual(report["two_by_two"]["counts"], [[12, 28], [20, 300]])
        changes = report["count_changes_before_time_and_decline_exclusions"]
        self.assertEqual(changes["november_to_dec1"]["positive_increment_sum"], 50)
        self.assertEqual(changes["dec1_to_dec3"]["positive_increment_sum"], 36)

    def test_missing_original_times_are_not_invented_or_excluded(self):
        times = self.report()["timestamps"]
        original = times["valid_november_to_dec1_measured_intervals"]
        self.assertEqual(original["songs_with_measured_interval"], 0)
        self.assertIsNone(original["median_seconds"])
        self.assertIsNone(times["november_observation_window"]["earliest"])
        later = times["valid_dec1_to_dec3_measured_intervals"]
        expected = (self.cutoff - self.middle).total_seconds() + 360
        self.assertEqual(later["songs_with_measured_interval"], 360)
        for field in ("minimum_seconds", "median_seconds", "maximum_seconds"):
            self.assertEqual(later[field], expected)

    def test_known_original_times_produce_measured_intervals(self):
        for row in self.november["counts"].values():
            row["observedAt"] = (self.start - timedelta(minutes=1)).isoformat()
        measured = self.report()["timestamps"]["valid_november_to_dec1_measured_intervals"]
        self.assertEqual(measured["songs_with_measured_interval"], 360)
        self.assertLess(measured["minimum_seconds"], measured["maximum_seconds"])

    def test_cutoff_is_inclusive(self):
        self.checkpoint["counts"][self.ids[0]]["observedAt"] = self.cutoff.isoformat()
        self.assertEqual(self.report()["valid_songs"], 360)
        self.checkpoint["counts"][self.ids[0]]["observedAt"] = (
            self.cutoff - timedelta(microseconds=1)).isoformat()
        report = self.report()
        self.assertEqual(report["valid_songs"], 359)
        self.assertEqual(report["two_by_two"]["counts"][0][0], 11)

    def test_missing_counts_declines_and_unknown_times_are_separate(self):
        self.november["counts"].pop(self.ids[0])
        self.baseline["counts"][self.ids[1]]["playCount"] = None
        self.checkpoint["counts"][self.ids[2]].pop("playCount")
        self.baseline["counts"][self.ids[3]]["playCount"] = 9
        self.checkpoint["counts"][self.ids[4]]["playCount"] = 10
        self.baseline["counts"][self.ids[5]].pop("observedAt")
        self.checkpoint["counts"][self.ids[6]].pop("observedAt")
        report = self.report()
        self.assertEqual(report["valid_songs"], 353)
        self.assertEqual(report["exclusion_reasons_may_overlap"], {
            "missing_any_count": 3, "prior_count_decline": 1, "later_count_decline": 1,
            "unknown_baseline_observation_time": 1, "unknown_checkpoint_observation_time": 1,
            "stale_checkpoint_observation": 0,
        })
        changes = report["count_changes_before_time_and_decline_exclusions"]
        self.assertEqual(changes["november_to_dec1"]["missing_either_count"], 2)
        self.assertEqual(changes["november_to_dec1"]["declined_songs"], 1)
        self.assertEqual(changes["dec1_to_dec3"]["missing_either_count"], 2)
        self.assertEqual(changes["dec1_to_dec3"]["declined_songs"], 1)

    def test_overlapping_exclusions_count_each_song_once(self):
        sid = self.ids[0]
        self.baseline["counts"][sid]["playCount"] = 9
        self.checkpoint["counts"][sid]["playCount"] = 8
        self.checkpoint["counts"][sid].pop("observedAt")
        report = self.report()
        self.assertEqual(report["excluded_songs"], 1)
        self.assertEqual(sum(report["exclusion_reasons_may_overlap"].values()), 3)
        self.assertEqual(report["two_by_two"]["counts"], [[11, 28], [20, 300]])

    def test_november_extras_are_ignored_but_later_extras_rejected(self):
        self.november["counts"]["SYNTHETIC_EXTRA"] = {"unrelated": "ignored"}
        self.assertEqual(self.report()["valid_songs"], 360)
        for document in (self.baseline, self.checkpoint):
            document["counts"]["SYNTHETIC_EXTRA"] = {"playCount": 1}
            with self.assertRaisesRegex(persistence.audit.AuditError, "unexpected"):
                self.report()
            document["counts"].pop("SYNTHETIC_EXTRA")

    def test_checks_all_four_digests_before_parsing(self):
        raws = self.raws()
        expected = [hashlib.sha256(raw).hexdigest() for raw in raws]
        for i in range(4):
            with self.subTest(input_index=i):
                incorrect = expected.copy()
                incorrect[i] = "0" * 64
                with patch.object(persistence.audit, "_json") as decode:
                    with self.assertRaisesRegex(persistence.audit.AuditError, "digest mismatch"):
                        persistence._build_report_from_raw(*raws, tuple(incorrect))
                    decode.assert_not_called()

    def test_mismatched_frozen_original_count_is_rejected(self):
        self.november["counts"][self.ids[0]]["playCount"] = 9
        with self.assertRaisesRegex(persistence.audit.AuditError, "differs from the frozen"):
            self.report()

    def test_invalid_counts_are_rejected(self):
        for document in (self.november, self.baseline, self.checkpoint):
            row = document["counts"][self.ids[0]]
            old = row["playCount"]
            for invalid in (-1, True, 1.5, "10"):
                row["playCount"] = invalid
                with self.assertRaisesRegex(persistence.audit.AuditError, "play count"):
                    self.report()
            row["playCount"] = old

    def test_invalid_frozen_population_and_noninteger_original_are_rejected(self):
        self.forecast["rows"][0][1] = 10.0
        with self.assertRaisesRegex(persistence.audit.AuditError, "frozen November count"):
            self.report()
        self.forecast["rows"][0][1] = 10
        self.forecast["rows"].pop()
        with self.assertRaisesRegex(persistence.audit.AuditError, "360"):
            self.report()

    def test_snapshot_and_row_chronology_are_validated(self):
        self.november["updatedAt"] = (self.start + timedelta(seconds=1)).isoformat()
        with self.assertRaisesRegex(persistence.audit.AuditError, "snapshot timestamps"):
            self.report()
        self.november["updatedAt"] = self.start.isoformat()
        self.baseline["counts"][self.ids[0]]["observedAt"] = self.start.isoformat()
        with self.assertRaisesRegex(persistence.audit.AuditError, "baseline observation"):
            self.report()
        self.baseline["counts"][self.ids[0]]["observedAt"] = self.middle.isoformat()
        self.checkpoint["counts"][self.ids[0]]["observedAt"] = (
            self.end + timedelta(seconds=1)).isoformat()
        with self.assertRaisesRegex(persistence.audit.AuditError, "exceeds the snapshot"):
            self.report()

    def test_timezone_required_and_zoned_equivalent_accepted(self):
        row = self.checkpoint["counts"][self.ids[0]]
        row["observedAt"] = "2026-12-03T07:50:00"
        with self.assertRaisesRegex(persistence.audit.AuditError, "no timezone"):
            self.report()
        row["observedAt"] = "2026-12-02T23:50:00Z"
        self.assertEqual(self.report()["valid_songs"], 360)

    def test_reference_intervals_and_empty_denominators(self):
        low, high = persistence._wilson(5, 10)
        self.assertAlmostEqual(low, 0.2365930905)
        self.assertAlmostEqual(high, 0.7634069095)
        self.assertIsNone(persistence._group(0, 0)["later_growth_rate"])
        self.assertIsNone(persistence._risk_difference([[0, 0], [1, 2]])["estimate"])
        self.assertIsNone(persistence._risk_difference([[1, 2], [0, 0]])["newcombe_wilson_95"])
        difference = persistence._risk_difference([[5, 5], [5, 5]])
        self.assertEqual(difference["estimate"], 0)
        self.assertAlmostEqual(difference["newcombe_wilson_95"][0], -0.37251363)
        self.assertAlmostEqual(difference["newcombe_wilson_95"][1], 0.37251363)

    def test_all_growth_and_no_growth_keep_zero_cells(self):
        for all_growth in (False, True):
            for sid in self.ids:
                self.baseline["counts"][sid]["playCount"] = 10 + int(all_growth)
                self.checkpoint["counts"][sid]["playCount"] = 10 + 2 * int(all_growth)
            report = self.report()
            self.assertEqual(report["two_by_two"]["counts"],
                             [[360, 0], [0, 0]] if all_growth else [[0, 0], [0, 360]])
            self.assertIsNone(report["risk_difference"]["estimate"])
            self.assertIsNone(report["risk_difference"]["newcombe_wilson_95"])

    def test_all_missing_counts_leave_table_empty(self):
        self.checkpoint["counts"] = {}
        report = self.report()
        self.assertEqual(report["valid_songs"], 0)
        self.assertEqual(report["excluded_songs"], 360)
        self.assertEqual(report["two_by_two"]["counts"], [[0, 0], [0, 0]])
        self.assertIsNone(report["subgroups"]["prior_growth"]["later_growth_rate"])

    def test_build_report_reads_only_named_files_and_keeps_them_unchanged(self):
        raws = self.raws()
        digests = tuple(hashlib.sha256(raw).hexdigest() for raw in raws)
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / f"synthetic_{i}.json" for i in range(4)]
            for path, raw in zip(paths, raws):
                path.write_bytes(raw)
            with patch.object(persistence, "PUBLISHED_DIGESTS", digests):
                report = persistence.build_report(*paths)
            self.assertEqual(report["valid_songs"], 360)
            self.assertEqual(tuple(path.read_bytes() for path in paths), raws)

    def test_cli_errors_do_not_echo_private_details(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(persistence, "build_report", side_effect=ValueError("PRIVATE_TEST_MARKER")):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as stopped:
                    persistence.main(["--forecast", "PRIVATE_FORECAST", "--november", "PRIVATE_NOVEMBER",
                                      "--baseline", "PRIVATE_BASELINE", "--checkpoint", "PRIVATE_ENDPOINT"])
        self.assertEqual(stopped.exception.code, 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertNotIn("PRIVATE_", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_cli_success_outputs_only_aggregate_json(self):
        stdout = io.StringIO()
        with patch.object(persistence, "build_report", return_value=self.report()):
            with redirect_stdout(stdout):
                result = persistence.main(["--forecast", "synthetic", "--november", "synthetic",
                                           "--baseline", "synthetic", "--checkpoint", "synthetic"])
        self.assertEqual(result, 0)
        self.assertEqual(json.loads(stdout.getvalue())["valid_songs"], 360)
        self.assertNotIn("SYNTHETIC_", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
