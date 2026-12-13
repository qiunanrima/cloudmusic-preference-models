"""Synthetic-only tests; no personal data or network access."""
import contextlib
import copy
from datetime import datetime
import io
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import audit_outside_coverage_20261214 as audit


def ms(value):
    return int(datetime.fromisoformat(value).timestamp() * 1000)


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.old = self.snapshot("2026-12-03T12:00:00+08:00", range(1497))
        self.new = self.snapshot("2026-12-14T12:00:00+08:00", range(1, 1501))
        for row in self.new["songs"]:
            if int(row["id"]) >= 1497:
                row["playlists"]["target"] = ms("2026-12-10T12:00:00+08:00")

    def snapshot(self, stamp, ids):
        songs = [{"id": str(i), "playlists": {"target": ms("2026-11-29T12:00:00+08:00")}}
                 for i in ids]
        return {"uid": "synthetic", "generatedAt": stamp, "receivedAt": stamp,
                "songCount": len(songs), "songs": songs,
                "playlists": [{"id": "target", "tracks": len(songs),
                               "trackCount": len(songs), "capturedAt": stamp}]}

    def compare(self, mapping=None):
        return audit.compare(self.old, self.new, "synthetic", "target", mapping or {},
                             {"baseline.mp3"}, {"candidate.mp3"}, [0, 0])

    def test_exact_intersection_and_unverified_are_separate(self):
        r = self.compare({"1497": "candidate.mp3", "1498": "baseline.mp3", "1499": "other.mp3"})
        self.assertEqual((r["added_ids"], r["removed_ids"], r["retained_ids"]), (4, 1, 1496))
        for key in ("verified_frozen_candidate_intersection", "verified_frozen_baseline_intersection",
                    "verified_outside_frozen_candidates_and_baseline", "unverified_same_version_audio"):
            self.assertEqual(r[key], 1)
        self.assertEqual(r["eligible_frozen_candidate_intersection"], 1)

    def test_no_evidence_never_means_outside(self):
        r = self.compare()
        self.assertEqual(r["unverified_same_version_audio"], 4)
        self.assertEqual(r["verified_outside_frozen_candidates_and_baseline"], 0)

    def test_unknown_and_old_time_excluded_from_eligible(self):
        self.new["songs"][-1]["playlists"]["target"] = None
        self.new["songs"][-2]["playlists"]["target"] = ms("2026-12-03T12:00:00+08:00")
        r = self.compare({"1500": "candidate.mp3"})
        self.assertEqual(r["added_time_unknown"], 1)
        self.assertEqual(r["added_time_before_or_at_earlier_snapshot"], 1)
        self.assertEqual(r["eligible_frozen_candidate_intersection"], 0)

    def test_invalid_snapshots_rejected(self):
        mutations = [lambda d: d.update(uid="wrong"),
                     lambda d: d.update(songCount=0),
                     lambda d: d["songs"].append(copy.deepcopy(d["songs"][0])),
                     lambda d: d["playlists"][0].update(id="wrong"),
                     lambda d: d["playlists"][0].update(trackCount=1),
                     lambda d: d.update(receivedAt="2026-12-01T12:00:00+08:00"),
                     lambda d: d.update(generatedAt="2026-12-15T12:00:00+08:00"),
                     lambda d: d["songs"][0]["playlists"].update(target=None),
                     lambda d: d["songs"][-1]["playlists"].update(target=ms("2026-12-20T12:00:00+08:00"))]
        original = copy.deepcopy(self.new)
        for mutate in mutations:
            with self.subTest(case=mutations.index(mutate)):
                self.new = copy.deepcopy(original)
                mutate(self.new)
                with self.assertRaises(ValueError):
                    self.compare()

    def test_bad_freeze_digest_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "synthetic.json"
            p.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                audit.load_freeze(p)

    def test_cli_suppresses_private_diagnostics(self):
        def failure(*args):
            print("synthetic-private-detail")
            raise ValueError("synthetic-private-detail")
        out, err = io.StringIO(), io.StringIO()
        with patch.object(audit, "run", side_effect=failure), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(audit.main([]), 2)
        self.assertNotIn("synthetic-private-detail", out.getvalue() + err.getvalue())

    def test_cli_success_has_aggregates_only(self):
        out = io.StringIO()
        with patch.object(audit, "run", return_value={"added_ids": 4}), contextlib.redirect_stdout(out):
            self.assertEqual(audit.main([]), 0)
        self.assertEqual(out.getvalue().strip(), '{"added_ids": 4}')


if __name__ == "__main__":
    unittest.main()
