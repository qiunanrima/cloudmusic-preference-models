"""Synthetic regression tests; no local or private inputs are read."""

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import reconcile_likes_20261203 as reconciliation
from reconcile_likes_20261203 import (
    _write_private_output,
    parse_aware_time,
    reconcile_snapshot,
    verify_received_time,
    verify_reference_identity,
)


def epoch_ms(value):
    return int(datetime.fromisoformat(value).timestamp() * 1000)


def reference_snapshot():
    return {
        "uid": "synthetic-account",
        "songCount": 2,
        "playlists": [{"id": "synthetic-playlist", "tracks": 2, "trackCount": 2}],
        "songs": [
            {"id": "old-1", "playlists": {"synthetic-playlist": None}},
            {"id": "old-2", "playlists": {"synthetic-playlist": None}},
        ],
    }


def retry_snapshot():
    return {
        "uid": "synthetic-account",
        "generatedAt": "2026-12-03T02:00:00+08:00",
        "songCount": 4,
        "playlists": [{
            "id": "synthetic-playlist",
            "tracks": 4,
            "trackCount": 4,
            "capturedAt": "2026-12-03T01:59:00+08:00",
        }],
        "songs": [
            {"id": "old-1", "playlists": {"synthetic-playlist": epoch_ms("2026-12-01T23:00:00+08:00")}},
            {"id": "new-1", "playlists": {"synthetic-playlist": epoch_ms("2026-12-02T01:00:00+08:00")}},
            {"id": "undated-1", "playlists": {"synthetic-playlist": None}},
            {"id": "new-unknown-audio", "playlists": {"synthetic-playlist": epoch_ms("2026-12-03T00:30:00+08:00")}},
        ],
    }


class ReconciliationTests(unittest.TestCase):
    def test_reference_playlist_is_identified_by_exact_frozen_id_set(self):
        uid, playlist_id = verify_reference_identity(
            reference_snapshot(), ["old-1", "old-2"],
        )
        self.assertEqual(uid, "synthetic-account")
        self.assertEqual(playlist_id, "synthetic-playlist")

    def test_reference_playlist_must_be_unique_and_complete(self):
        snapshot = reference_snapshot()
        snapshot["playlists"].append({
            "id": "second-match", "tracks": 2, "trackCount": 2,
        })
        for song in snapshot["songs"]:
            song["playlists"]["second-match"] = None
        with self.assertRaisesRegex(ValueError, "not unique"):
            verify_reference_identity(snapshot, ["old-1", "old-2"])

        snapshot = reference_snapshot()
        snapshot["songCount"] += 1
        with self.assertRaisesRegex(ValueError, "incomplete"):
            verify_reference_identity(snapshot, ["old-1", "old-2"])

    def test_receipt_time_is_timezone_aware_and_not_before_generation(self):
        snapshot = retry_snapshot()
        received, source = verify_received_time(
            snapshot, datetime(2026, 12, 3, 4, tzinfo=timezone.utc).timestamp(),
        )
        self.assertEqual(source, "local_file_mtime")
        self.assertEqual(received, datetime(2026, 12, 3, 4, tzinfo=timezone.utc))

        snapshot["receivedAt"] = "2026-12-03T01:00:00+08:00"
        with self.assertRaisesRegex(ValueError, "precedes"):
            verify_received_time(snapshot, 0)
        with self.assertRaisesRegex(ValueError, "timezone"):
            parse_aware_time("2026-12-03T01:00:00")

    def test_reconciliation_uses_endpoint_validation_and_separates_evidence(self):
        snapshot = retry_snapshot()
        received = datetime(2026, 12, 2, 20, tzinfo=timezone.utc)
        document, counts = reconcile_snapshot(
            snapshot,
            "synthetic-account",
            "synthetic-playlist",
            {"old-1": "old.mp3", "new-1": "new.mp3", "undated-1": "undated.mp3"},
            parse_aware_time("2026-12-02T00:00:00+08:00"),
            received,
            "local_file_mtime",
            {"excluded_edges": 0},
        )
        self.assertEqual(counts["known_additions_since_cutoff"], 2)
        self.assertEqual(counts["audio_present_additions"], 1)
        self.assertEqual(counts["unknown_additions"], 1)
        self.assertEqual(counts["unknown_addition_time"], 1)
        self.assertEqual(counts["confirmed_missing_additions"], 0)
        self.assertEqual(document["additions"][0]["id"], "new-1")
        self.assertEqual(document["audio_present"][0]["name"], "new.mp3")
        self.assertEqual(document["confirmed_missing"], [])
        self.assertEqual({row["id"] for row in document["unknown"]}, {"undated-1", "new-unknown-audio"})

    def test_rejects_account_mismatch_and_incomplete_retry_snapshot(self):
        with self.assertRaisesRegex(ValueError, "uid mismatch"):
            reconcile_snapshot(
                retry_snapshot(), "different-account", "synthetic-playlist", {},
                parse_aware_time("2026-12-02T00:00:00+08:00"),
                datetime(2026, 12, 2, 20, tzinfo=timezone.utc), "local_file_mtime", {},
            )

        snapshot = retry_snapshot()
        snapshot["songCount"] += 1
        with self.assertRaisesRegex(ValueError, "song count"):
            reconcile_snapshot(
                snapshot, "synthetic-account", "synthetic-playlist", {},
                parse_aware_time("2026-12-02T00:00:00+08:00"),
                datetime(2026, 12, 2, 20, tzinfo=timezone.utc), "local_file_mtime", {},
            )

    def test_cutoff_is_inclusive_across_timezones(self):
        snapshot = retry_snapshot()
        cutoff_ms = epoch_ms("2026-12-02T00:00:00+08:00")
        snapshot["songs"][0]["playlists"]["synthetic-playlist"] = cutoff_ms - 1
        snapshot["songs"][1]["playlists"]["synthetic-playlist"] = cutoff_ms
        document, counts = reconcile_snapshot(
            snapshot, "synthetic-account", "synthetic-playlist", {},
            parse_aware_time("2026-12-01T16:00:00Z"),
            datetime(2026, 12, 2, 20, tzinfo=timezone.utc), "local_file_mtime", {},
        )
        self.assertEqual(counts["known_additions_since_cutoff"], 2)
        self.assertEqual({row["id"] for row in document["additions"]}, {"new-1", "new-unknown-audio"})

    def test_duplicate_json_keys_are_rejected_without_disclosing_keys(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "synthetic.json"
            path.write_text('{"synthetic-private-key": 1, "synthetic-private-key": 2}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "^duplicate JSON key$"):
                reconciliation.read_json(path)

    def test_private_output_is_written_atomically_and_only_to_tmp(self):
        with TemporaryDirectory() as temporary:
            tmp = Path(temporary)
            output = tmp / "private-result.json"
            document = {"counts": {"items": 1}, "audio_present": []}
            _write_private_output(output, tmp, document)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), document)
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                _write_private_output(output, tmp, document)
            with self.assertRaisesRegex(ValueError, "private tmp"):
                _write_private_output(tmp.parent / "outside.json", tmp, document)

    def test_concurrent_output_is_preserved_and_temporary_file_is_removed(self):
        with TemporaryDirectory() as temporary:
            tmp = Path(temporary)
            output = tmp / "private-result.json"
            original_dump = json.dump

            def create_concurrent_output(*args, **kwargs):
                output.write_text("preserve concurrent output", encoding="utf-8")
                return original_dump(*args, **kwargs)

            with patch.object(reconciliation.json, "dump", side_effect=create_concurrent_output):
                with self.assertRaises(FileExistsError):
                    _write_private_output(output, tmp, {"counts": {"items": 1}})
            self.assertEqual(output.read_text(encoding="utf-8"), "preserve concurrent output")
            self.assertEqual(list(tmp.iterdir()), [output])

    def test_failed_serialization_leaves_no_private_temporary_file(self):
        with TemporaryDirectory() as temporary:
            tmp = Path(temporary)
            output = tmp / "private-result.json"
            with self.assertRaises(TypeError):
                _write_private_output(output, tmp, {"synthetic-private-record": object()})
            self.assertEqual(list(tmp.iterdir()), [])

    def test_download_evidence_is_bound_to_the_configured_audio_root(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio = root / "audio"
            audio.mkdir()
            tmp = root / "tmp"
            tmp.mkdir()
            outside = root / "same-name.mp3"
            outside.write_bytes(b"verified external audio")
            (audio / outside.name).write_bytes(b"different local audio")
            stat = outside.stat()
            (tmp / reconciliation.EVIDENCE_LOGS[0]).write_text(json.dumps({
                "items": {"synthetic-id": {
                    "id": "synthetic-id", "ok": True, "path": str(outside),
                    "bytes": stat.st_size, "at": stat.st_mtime,
                }},
            }), encoding="utf-8")
            with patch.object(reconciliation, "tag_evidence", return_value=([], {})):
                mapping, counts, _conflicts = reconciliation.collect_stable_mapping(audio, tmp, None)
            self.assertEqual(mapping, {})
            self.assertEqual(counts[f"{reconciliation.EVIDENCE_LOGS[0]}_verified"], 0)

            local_audio = audio / outside.name
            stat = local_audio.stat()
            (tmp / reconciliation.EVIDENCE_LOGS[0]).write_text(json.dumps({
                "items": {"synthetic-id": {
                    "id": "synthetic-id", "ok": True, "path": str(local_audio),
                    "bytes": stat.st_size, "at": stat.st_mtime,
                }},
            }), encoding="utf-8")
            with patch.object(reconciliation, "tag_evidence", return_value=([], {})):
                mapping, counts, _conflicts = reconciliation.collect_stable_mapping(audio, tmp, None)
            self.assertEqual(mapping, {"synthetic-id": local_audio.name})
            self.assertEqual(counts[f"{reconciliation.EVIDENCE_LOGS[0]}_verified"], 1)

    def test_reused_log_basenames_exclude_even_otherwise_verified_evidence(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio = root / "shared.mp3"
            audio.write_bytes(b"synthetic audio")
            tmp = root / "tmp"
            tmp.mkdir()
            stat = audio.stat()
            for filename, song_id in zip(reconciliation.EVIDENCE_LOGS, ("synthetic-1", "synthetic-2")):
                (tmp / filename).write_text(json.dumps({"items": {song_id: {
                    "id": song_id, "ok": True, "path": str(audio),
                    "bytes": stat.st_size, "at": stat.st_mtime,
                }}}), encoding="utf-8")
            with patch.object(reconciliation, "tag_evidence", return_value=([
                ("synthetic-1", audio.name, "synthetic-tag"),
            ], {})):
                mapping, counts, _conflicts = reconciliation.collect_stable_mapping(root, tmp, None)
            self.assertEqual(mapping, {})
            self.assertEqual(counts["reused_log_basenames_excluded"], 1)

    def test_missing_optional_tag_reader_does_not_disable_other_evidence(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "verified.mp3").write_bytes(b"synthetic")
            tmp = root / "tmp"
            tmp.mkdir()

            def no_tag_reader(_root):
                raise ModuleNotFoundError("optional dependency unavailable", name="mutagen")

            with patch.object(reconciliation, "db_evidence", return_value=[
                ("synthetic-id", "verified.mp3", "synthetic-db"),
            ]), patch.object(reconciliation, "tag_evidence", side_effect=no_tag_reader):
                mapping, _counts, conflicts = reconciliation.collect_stable_mapping(
                    root, tmp, root,
                )
            self.assertEqual(mapping, {"synthetic-id": "verified.mp3"})
            self.assertEqual(conflicts["excluded_edges"], 0)

    def test_cli_success_emits_only_counts_and_keeps_named_results_private(self):
        with TemporaryDirectory() as temporary:
            tmp = Path(temporary)
            snapshot = retry_snapshot()
            snapshot["receivedAt"] = "2026-12-03T03:00:00+08:00"
            (tmp / "signals_20261203_retry.json").write_text(json.dumps(snapshot), encoding="utf-8")
            (tmp / reconciliation.REFERENCE_SNAPSHOT).write_text(json.dumps(reference_snapshot()), encoding="utf-8")
            (tmp / reconciliation.REFERENCE_IDS).write_text("old-1\nold-2\n", encoding="utf-8")
            output = tmp / "private-result.json"
            stdout, stderr = StringIO(), StringIO()
            with patch.object(reconciliation, "collect_stable_mapping", return_value=(
                {"new-1": "synthetic-private-song.mp3"}, {}, {},
            )), redirect_stdout(stdout), redirect_stderr(stderr):
                result = reconciliation.main([
                    "--private-tmp", str(tmp), "--audio-root", str(tmp), "--output", str(output),
                ])
            self.assertEqual(result, 0)
            self.assertEqual(stderr.getvalue(), "")
            counts = json.loads(stdout.getvalue())
            self.assertTrue(all(type(value) is int for value in counts.values()))
            self.assertEqual(counts["known_additions_since_cutoff"], 2)
            self.assertEqual(counts["audio_present_additions"], 1)
            self.assertNotIn("synthetic-private", stdout.getvalue())
            self.assertNotIn(str(tmp), stdout.getvalue())
            document = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(document["audio_present"][0]["name"], "synthetic-private-song.mp3")

    def test_cli_failures_do_not_disclose_private_exception_values(self):
        stdout, stderr = StringIO(), StringIO()
        with patch.object(reconciliation, "run", side_effect=ValueError(
            "synthetic-private-path synthetic-private-id synthetic-private-song",
        )), redirect_stdout(stdout), redirect_stderr(stderr):
            result = reconciliation.main([])
        self.assertEqual(result, 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(stderr.getvalue(), "error: reconciliation failed; private inputs were not emitted\n")

    def test_cli_argument_errors_do_not_disclose_private_values(self):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as raised:
                reconciliation.main(["--synthetic-invalid-option", "synthetic-private-path"])
        self.assertEqual(raised.exception.code, 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(stderr.getvalue(), "error: invalid reconciliation arguments\n")


if __name__ == "__main__":
    unittest.main()
