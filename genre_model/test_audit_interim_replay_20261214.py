"""Synthetic-only tests for Dec. 14 interim aggregates.

中文核算说明：前期 40 首各增 1；后期前 30 首各增 1，另有
前 15 首和第 40—54 首各增 1，故后期 45 首增长、共增 60。
累计 55 首增长、共增 100；固定前 50 后期命中 40 首、共增 55。
在 genre 环境运行：python -B -m unittest discover -s genre_model
-p "test_audit_interim*.py" -v。测试仅使用合成数据，不读取私有快照。
2026-12-14 本机验证：上述 40 项测试通过；另行只读实测快照，
已发布报告的复现代码、新脚本及 CLI 的两个窗口、四法前 50、
持续增长分组、摘要与时间边界核对一致：215 首／+331、202 首／+292。
信号快照的整张歌单可包含冻结队列之外的歌曲，自动定位须唯一；
末次逐曲观测以 UTC+8 的 12 月 14 日零点为含边界下限。
"""
from datetime import timedelta
import hashlib
import json
import unittest
from unittest.mock import patch

import audit_interim_replay_20261214 as audit


def iso(value):
    return value.isoformat()


class InterimReplayDec14Tests(unittest.TestCase):
    def setUp(self):
        self.ids = [f"SYNTHETIC_{index:03d}" for index in range(360)]
        self.start = audit._timestamp("2026-11-29T14:41:00+08:00")
        self.baseline_time = audit._timestamp("2026-12-01T00:43:00+08:00")
        self.checkpoint_time = audit._timestamp("2026-12-03T08:05:00+08:00")
        self.endpoint_time = audit._timestamp("2026-12-14T09:00:00+08:00")
        self.cutoff = audit.forecast_audit.OBSERVED_SINCE
        self.forecast = {
            "start": iso(self.start), "methods": list(audit.METHODS),
            "rows": [[song_id, *[float(360 - index) for _ in audit.METHODS]]
                     for index, song_id in enumerate(self.ids)],
        }
        self.baseline = {"updatedAt": iso(self.baseline_time), "counts": {}}
        self.checkpoint = {"updatedAt": iso(self.checkpoint_time), "counts": {}}
        self.endpoint = {"updatedAt": iso(self.endpoint_time), "counts": {}}
        for index, song_id in enumerate(self.ids):
            prior = 100 + int(index < 40)
            current = prior + int(index < 30)
            final = current + int(index < 15 or 40 <= index < 55)
            self.baseline["counts"][song_id] = {
                "playCount": 100,
                "observedAt": iso(self.baseline_time - timedelta(seconds=360 - index)),
            }
            self.checkpoint["counts"][song_id] = {
                "playCount": prior,
                "observedAt": iso(self.cutoff + timedelta(seconds=index + 1)),
            }
            self.endpoint["counts"][song_id] = {
                "playCount": final,
                "observedAt": iso(self.endpoint_time - timedelta(seconds=360 - index)),
            }
        self.old_signals = self.signal_doc(
            "same-account", "same-playlist", self.ids, self.start)
        self.new_signals = self.signal_doc(
            "same-account", "same-playlist", self.ids, self.endpoint_time)

    @staticmethod
    def signal_doc(uid, playlist_id, ids, generated):
        upper_ms = int(generated.timestamp() * 1000)
        songs = [{"id": song_id, "playlists": {
            playlist_id: upper_ms - (index + 1) * 1000,
        }} for index, song_id in enumerate(ids)]
        return {
            "uid": uid,
            "generatedAt": iso(generated),
            "songCount": len(songs),
            "playlists": [{"id": playlist_id, "tracks": len(songs),
                           "trackCount": len(songs), "capturedAt": iso(generated)}],
            "songs": songs,
        }

    def raw(self, document):
        return json.dumps(document, separators=(",", ":")).encode()

    def report(self):
        raws = [self.raw(doc) for doc in (
            self.forecast, self.baseline, self.checkpoint, self.endpoint,
            self.old_signals, self.new_signals,
        )]
        expected = dict(zip(
            ("forecast", "baseline", "checkpoint"),
            (hashlib.sha256(raws[index]).hexdigest() for index in range(3)),
        ))
        with patch.object(audit, "PUBLISHED_DIGESTS", expected):
            return audit._evaluate(*raws)

    def test_period_hit_tables_groups_and_total_growth_are_aggregated(self):
        result = self.report()
        self.assertEqual(result["frozen_cohort"]["forecast_count"], 360)
        self.assertEqual(result["dec3_to_dec14"]["valid_ids"], 360)
        self.assertEqual(result["dec3_to_dec14"]["increment_summary"]["positive_ids"], 45)
        self.assertEqual(result["dec3_to_dec14"]["increment_summary"]["total_positive_increment"], 60)
        self.assertEqual(result["dec1_to_dec14"]["increment_summary"]["positive_ids"], 55)
        self.assertEqual(result["dec1_to_dec14"]["increment_summary"]["total_positive_increment"], 100)
        groups = result["dec3_to_dec14"]["previous_interval_status"]["groups"]
        self.assertEqual(groups["previously_increased"]["songs"], 40)
        self.assertEqual(groups["previously_increased"]["later_growth_songs"], 30)
        self.assertEqual(groups["previously_increased"]["later_positive_increment_sum"], 45)
        self.assertEqual(groups["previously_increased"]["later_growth_rate"], 0.75)
        self.assertEqual(groups["previously_stable"]["songs"], 320)
        self.assertEqual(groups["previously_stable"]["later_growth_songs"], 15)
        self.assertEqual(groups["previously_stable"]["later_positive_increment_sum"], 15)
        for method in audit.METHODS:
            self.assertEqual(result["dec3_to_dec14"]["forecasts"][method]["top50_growth_hits"], 40)
            self.assertEqual(result["dec3_to_dec14"]["forecasts"][method]["top50_positive_increment_sum"], 55)

    def test_endpoint_observation_cutoff_is_dec14_midnight_inclusive(self):
        self.endpoint["counts"][self.ids[0]]["observedAt"] = iso(
            audit.ENDPOINT_OBSERVED_SINCE - timedelta(microseconds=1))
        self.endpoint["counts"][self.ids[1]]["observedAt"] = iso(
            audit.ENDPOINT_OBSERVED_SINCE)
        result = self.report()
        for window in ("dec3_to_dec14", "dec1_to_dec14"):
            self.assertEqual(result[window]["valid_ids"], 359)
            self.assertEqual(result[window]["excluded"]["stale_observation"], 1)

    def test_signal_compare_reports_only_aggregate_membership_and_times(self):
        old = self.signal_doc("same-account", "same-playlist", self.ids[:4], self.start)
        new = self.signal_doc(
            "same-account", "same-playlist", [*self.ids[1:4], self.ids[4]], self.endpoint_time)
        result = audit.compare_signals(old, new)
        self.assertEqual(result["membership_changes"], {
            "additions": 1, "removals": 1, "retained": 3,
        })
        self.assertEqual(result["retained_membership_timestamp_comparison"]["same_timestamp"], 0)
        self.assertEqual(result["retained_membership_timestamp_comparison"]["changed_timestamp"], 3)
        encoded = json.dumps(result)
        for song_id in self.ids[:5]:
            self.assertNotIn(song_id, encoded)

    def test_signal_compare_can_identify_same_frozen_cohort_playlist(self):
        old = self.signal_doc("account", "target", self.ids, self.start)
        new = self.signal_doc("account", "target", self.ids, self.endpoint_time)
        result = audit.compare_signals(old, new, set(self.ids))
        self.assertTrue(result["playlist_match"])
        self.assertEqual(result["earlier_playlist_tracks"], 360)
        self.assertEqual(result["membership_changes"]["additions"], 0)
        self.assertEqual(result["membership_changes"]["removals"], 0)

    def test_rejects_different_account_or_nonmatching_playlist(self):
        wrong_account = self.signal_doc("different-account", "same-playlist", self.ids[:4], self.endpoint_time)
        with self.assertRaisesRegex(audit.AuditError, "different accounts"):
            audit.compare_signals(self.old_signals, wrong_account)
        wrong_playlist = self.signal_doc("same-account", "other-playlist", self.ids[:4], self.endpoint_time)
        with self.assertRaisesRegex(audit.AuditError, "common playlist"):
            audit.compare_signals(self.old_signals, wrong_playlist)

    def test_frozen_cohort_can_be_a_subset_of_the_full_playlist(self):
        old = self.signal_doc("account", "target", [*self.ids, "SYNTHETIC_EXTRA"], self.start)
        new = self.signal_doc("account", "target", [*self.ids, "SYNTHETIC_ADDED"], self.endpoint_time)
        result = audit.compare_signals(old, new, set(self.ids))
        self.assertEqual(result["earlier_playlist_tracks"], 361)
        self.assertEqual(result["membership_changes"], {
            "additions": 1, "removals": 1, "retained": 360,
        })
        old["playlists"].append({**old["playlists"][0], "id": "ambiguous"})
        for song in old["songs"]:
            song["playlists"]["ambiguous"] = song["playlists"]["target"]
        with self.assertRaisesRegex(audit.AuditError, "does not identify one playlist"):
            audit.compare_signals(old, new, set(self.ids))

    def test_rejects_incomplete_endpoint_and_published_digest_mismatch(self):
        self.endpoint["counts"].pop(self.ids[-1])
        with self.assertRaisesRegex(audit.AuditError, "exact frozen ID set"):
            self.report()
        self.endpoint["counts"][self.ids[-1]] = {
            "playCount": 100, "observedAt": iso(self.checkpoint_time + timedelta(seconds=500)),
        }
        raws = [self.raw(doc) for doc in (
            self.forecast, self.baseline, self.checkpoint, self.endpoint,
            self.old_signals, self.new_signals,
        )]
        with patch.object(audit, "PUBLISHED_DIGESTS", {
            "forecast": "0" * 64, "baseline": "0" * 64, "checkpoint": "0" * 64,
        }):
            with self.assertRaisesRegex(audit.AuditError, "forecast digest"):
                audit._evaluate(*raws)

    def test_report_contains_no_private_rows_or_fields(self):
        encoded = json.dumps(self.report(), ensure_ascii=False)
        for marker in (*self.ids, "playCount", "observedAt", "same-playlist", "same-account"):
            self.assertNotIn(marker, encoded)


if __name__ == "__main__":
    unittest.main()
