"""Synthetic-only PCM audit checks; never read real audio, models, or caches."""
import contextlib
import csv
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

import audit_train_pcm_overlap as audit


def write_audio(path, samples=None, rate=22050, subtype="PCM_16"):
    if samples is None:
        samples = np.array([[-0.5], [0.25], [0.75], [0.0]], dtype=np.float64)
    sf.write(path, samples, rate, format="WAV", subtype=subtype)
    return path


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def candidate(index, identity, like=False, score=None):
    return {"name": f"synthetic-{index:04d}.mp3", "identity": identity,
            "like": like, "score": float(index) if score is None else score,
            "top50": index < 50}


class PCMOverlapTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix=".pcm-test-", dir=audit.HERE)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.audio = write_audio(self.root / "synthetic.wav")

    def test_self_test_is_synthetic_only(self):
        with patch.object(audit, "run_audit", side_effect=AssertionError("real loader")):
            self.assertEqual(audit.synthetic_checks(), {"synthetic_checks": "passed"})

    def test_default_64_and_all_1846_selection_and_validation(self):
        rows = [{"file": f"synthetic-{i:04d}.mp3", "new_like": str(i < 15),
                 "mse_center": str(10000 if i == 0 else -i if i >= 15 else -10000 - i)}
                for i in range(1846)]
        full = self.root / "pool.csv"
        write_csv(full, rows, ("file", "new_like", "mse_center"))
        with patch.object(audit, "FULL_POOL", full):
            targeted = audit.candidate_pool()
            all_rows = audit.candidate_pool(True)
            self.assertEqual(len(targeted), 64)
            self.assertEqual(sum(row["like"] for row in targeted), 15)
            self.assertEqual(sum(row["top50"] for row in targeted), 50)
            self.assertEqual(len(all_rows), 1846)
            self.assertEqual({row["name"] for row in all_rows}, {row["file"] for row in rows})
            for bad in ({"mse_center": "nan"}, {"new_like": "maybe"}, {"file": "../escape"},
                        {"file": rows[1]["file"]}):
                broken = [dict(row) for row in rows]
                broken[0].update(bad)
                write_csv(full, broken, ("file", "new_like", "mse_center"))
                with self.assertRaises(ValueError):
                    audit.candidate_pool(True)

    def test_full_pcm_tail_not_prefix_or_declared_duration(self):
        samples = np.zeros((audit.PREFIX_FRAMES + 3, 1), dtype=np.float64)
        first = write_audio(self.root / "long-a.wav", samples)
        samples[-1] = .25
        second = write_audio(self.root / "long-b.wav", samples)
        a, b = audit.decode_stable(first), audit.decode_stable(second)
        self.assertEqual(a.frames, audit.PREFIX_FRAMES + 3)
        self.assertEqual(audit.prefix_key(first), audit.prefix_key(second))
        self.assertNotEqual(a.pcm_key, b.pcm_key)
        self.assertNotEqual(a.file_sha256, b.file_sha256)
        other = write_audio(self.root / "other.wav", np.ones((4, 1)) * .125)
        index = {"same-prefix": [second], "excluded": [other], "missing": [],
                 "ambiguous": [first, second], "identical": [first]}
        with patch.object(audit, "decode_pcm", wraps=audit.decode_pcm) as decode:
            records, counts = audit.training_records(list(index), index, {}, {audit.prefix_key(first)})
        self.assertEqual(counts, {"requested": 5, "screened": 3, "decoded": 2,
                                 "prefix_excluded": 1, "missing": 1, "ambiguous": 1,
                                 "decode_errors": 0, "unstable_files": 0})
        self.assertEqual(decode.call_count, 2)
        queries = [candidate(0, a)]
        hits = audit.overlap_counts(queries, audit.overlap_masks(queries, records, []))
        self.assertEqual(hits["union"]["targeted_rows"], 1)
        with self.assertRaises(audit.UnstableAudioError):
            audit.prefix_key(first, b.file_sha256)

    def test_cache_reopen_and_cross_path_reuse_hashes_bytes_twice(self):
        database = self.root / "private.sqlite"
        a = audit.decode_stable(self.audio)
        with audit.FingerprintCache(database) as cache:
            self.assertEqual(audit.decode_stable(self.audio, cache), a)
            self.assertEqual(cache.counts["writes"], 1)
        other = self.root / "renamed.wav"
        shutil.copyfile(self.audio, other)
        with audit.FingerprintCache(database) as cache:
            with patch.object(audit, "decode_pcm", side_effect=AssertionError("unneeded decode")), \
                    patch.object(audit, "file_sha256", wraps=audit.file_sha256) as hashes:
                self.assertEqual(audit.decode_stable(other, cache), a)
            self.assertEqual(hashes.call_count, 2)
            self.assertEqual(cache.counts, {"hits": 1, "misses": 0, "invalid_entries": 0, "writes": 0})
            schema = cache.connection.execute("PRAGMA table_info(fingerprints)").fetchall()
            self.assertNotIn("path", [row[1] for row in schema])

    def test_cache_never_trusts_same_path_size_or_mtime(self):
        with audit.FingerprintCache(self.root / "cache.sqlite") as cache:
            first = audit.decode_stable(self.audio, cache)
            before = self.audio.stat()
            write_audio(self.audio, np.array([[.5], [.25], [.75], [0.0]]))
            os.utime(self.audio, ns=(before.st_atime_ns, before.st_mtime_ns))
            self.assertEqual(self.audio.stat().st_size, before.st_size)
            with patch.object(audit, "decode_pcm", wraps=audit.decode_pcm) as decode:
                second = audit.decode_stable(self.audio, cache)
            self.assertNotEqual(first.file_sha256, second.file_sha256)
            self.assertNotEqual(first.pcm_key, second.pcm_key)
            self.assertEqual(decode.call_count, 1)
            self.assertEqual(cache.counts["hits"], 0)
            # The legacy path map also cannot bypass verification without SQLite.
            memory = {str(self.audio.resolve()): (first, None)}
            actual, error = audit.load_audio("test", {"test": [self.audio]}, memory)
            self.assertIsNone(error)
            self.assertEqual(actual, second)

    def test_cache_versions_and_algorithm_are_independent_keys(self):
        database = self.root / "cache.sqlite"
        with audit.FingerprintCache(database) as cache:
            original = audit.decode_stable(self.audio, cache)
        variants = ((sf, "__version__", "synthetic-other-soundfile"),
                    (sf, "__libsndfile_version__", "synthetic-other-libsndfile"),
                    (audit, "PCM_ALGORITHM", "synthetic-other-algorithm"))
        for module, name, value in variants:
            with self.subTest(name=name), patch.object(module, name, value):
                with audit.FingerprintCache(database) as cache:
                    with patch.object(audit, "decode_pcm", wraps=audit.decode_pcm) as decode:
                        self.assertEqual(audit.decode_stable(self.audio, cache), original)
                    self.assertEqual(decode.call_count, 1)
                    self.assertEqual(cache.counts["hits"], 0)
        with audit.FingerprintCache(database) as cache:
            self.assertEqual(cache.connection.execute("SELECT count(*) FROM fingerprints").fetchone()[0], 4)
            self.assertEqual(audit.decode_stable(self.audio, cache), original)
            self.assertEqual(cache.counts["hits"], 1)

    def test_cache_invalid_values_redecoded_and_repaired(self):
        with audit.FingerprintCache(self.root / "cache.sqlite") as cache:
            expected = audit.decode_stable(self.audio, cache)
            for column, value in (("pcm_sha256", "not-a-sha"), ("sample_rate", 0),
                                  ("channels", -1), ("frames", 0), ("frames", 2.5)):
                with self.subTest(column=column, value=value):
                    cache.connection.execute(f"UPDATE fingerprints SET {column}=?", (value,))
                    cache.connection.commit()
                    with patch.object(audit, "decode_pcm", wraps=audit.decode_pcm) as decode:
                        self.assertEqual(audit.decode_stable(self.audio, cache), expected)
                    self.assertEqual(decode.call_count, 1)
            self.assertEqual(cache.counts["invalid_entries"], 5)
            with self.assertRaises(ValueError):
                cache.put(replace(expected, frames=True))
            with self.assertRaises(ValueError):
                cache.put(replace(expected, file_sha256="invalid"))

    def test_unstable_decode_and_cache_hit_are_rejected_before_store_or_return(self):
        original_hash = audit.file_sha256
        with audit.FingerprintCache(self.root / "cache.sqlite") as cache:
            for warm in (False, True):
                if warm:
                    audit.decode_stable(self.audio, cache)
                with self.subTest(warm=warm), patch.object(
                        audit, "file_sha256", side_effect=[original_hash(self.audio), "0" * 64]):
                    with self.assertRaises(audit.UnstableAudioError):
                        audit.decode_stable(self.audio, cache)
                if not warm:
                    self.assertEqual(cache.counts["writes"], 0)
            with patch.object(audit, "stat_identity", side_effect=[(1, 2, 3, 4), (1, 2, 3, 5)]):
                with self.assertRaises(audit.UnstableAudioError):
                    audit.decode_stable(self.audio, cache)

    def test_cache_rejects_remote_uri_and_unrelated_database(self):
        for path in ("//server/share/private.sqlite", "file:private.sqlite?mode=ro"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                audit.FingerprintCache(path)
        other = self.root / "unrelated.sqlite"
        with contextlib.closing(sqlite3.connect(other)) as connection:
            connection.execute("CREATE TABLE user_data (value TEXT)")
            connection.commit()
        with self.assertRaises(ValueError):
            audit.FingerprintCache(other)
        with contextlib.closing(sqlite3.connect(other)) as connection:
            self.assertEqual(connection.execute("SELECT name FROM sqlite_master").fetchall(), [("user_data",)])

    def test_duplicate_groups_and_cross_train_rows_are_separate(self):
        a = audit.decode_stable(self.audio)
        other = write_audio(self.root / "float.wav", subtype="FLOAT")
        b = audit.decode_stable(other)
        distinct = audit.decode_stable(write_audio(self.root / "distinct.wav", rate=44100))
        rows = [candidate(0, a, True), candidate(1, a), candidate(2, b, True),
                candidate(3, distinct), candidate(4, None)]
        duplicates = audit.internal_duplicates(rows)
        self.assertEqual(duplicates["file_bytes"], {"unique_identities": 3, "duplicate_groups": 1,
                         "rows_in_duplicate_groups": 2, "rows_beyond_first": 1})
        self.assertEqual(duplicates["pcm"], {"unique_identities": 2, "duplicate_groups": 1,
                         "rows_in_duplicate_groups": 3, "rows_beyond_first": 2})
        self.assertEqual(duplicates["candidate_internal_rows_removed"], 0)
        pcm = audit.overlap_counts(rows, audit.overlap_masks(rows, [a], [b, distinct]))
        files = audit.overlap_counts(rows, audit.overlap_masks(rows, [a], [b, distinct], True))
        self.assertEqual(pcm["union"]["targeted_rows"], 4)
        self.assertEqual(pcm["both"]["targeted_rows"], 3)
        self.assertEqual(files["both"]["targeted_rows"], 0)
        self.assertEqual(files["union"]["targeted_rows"], 4)

    def test_central_auc_ties_top50_and_class_edge_cases(self):
        rows = [candidate(i, None, i % 3 == 0, float(i // 2)) for i in range(80)]
        def pairwise_auc(selected):
            positives = [row["score"] for row in selected if row["like"]]
            negatives = [row["score"] for row in selected if not row["like"]]
            return sum((p > n) + .5 * (p == n) for p in positives for n in negatives) / (len(positives) * len(negatives))
        summary = audit.central_summary(rows)
        self.assertEqual(summary["original_center_auc_vs_unmarked"], pairwise_auc(rows))
        expected_top = sorted(rows, key=lambda row: (-row["score"], row["name"]))[:50]
        self.assertEqual(summary["original_center_top50_new_like_hits"], sum(row["like"] for row in expected_top))
        for selected in ([], [row for row in rows if row["like"]], [row for row in rows if not row["like"]]):
            self.assertIsNone(audit.central_summary(selected)["original_center_auc_vs_unmarked"])
        self.assertIsNone(audit.central_summary(rows[:49])["original_center_top50_new_like_hits"])
        self.assertEqual(audit.central_summary([candidate(i, None, i % 2 == 0, .5) for i in range(80)])
                         ["original_center_auc_vs_unmarked"], .5)

    def test_metrics_separate_missing_candidates_and_conditional_training(self):
        identity = audit.decode_stable(self.audio)
        rows = [candidate(i, identity if i < 2 else replace(identity, pcm_sha256=f"{i:064x}"),
                          i % 3 == 0, float(80 - i)) for i in range(80)]
        complete = {"requested": 2, "screened": 2}
        missing = {"requested": 2, "screened": 1}
        counts = {"expected": 80, "decoded": 80, "source_missing": 0}
        report = audit.full_pool_metrics(rows, [identity], [], complete, missing, counts)
        groups = report["after_checked_train_removal"]
        self.assertFalse(groups["personal_train"]["conditional_on_checked_training_sources"])
        self.assertTrue(groups["background_train"]["conditional_on_checked_training_sources"])
        self.assertTrue(groups["union"]["conditional_on_checked_training_sources"])
        self.assertEqual(groups["union"]["cross_train_removed"]["candidate_rows"], 2)
        self.assertEqual(groups["union"]["full_pool_after_removal"], audit.central_summary(rows[2:]))
        self.assertEqual(groups["union"]["full_pool_after_removal"]["candidate_rows"], 78)
        rows[-1]["identity"] = None
        counts.update(decoded=79, source_missing=1)
        partial = audit.full_pool_metrics(rows, [identity], [], complete, complete, counts)
        self.assertEqual(partial["full_pool_before_removal"]["candidate_rows"], 80)
        self.assertEqual(partial["checked_candidates_before_removal"]["candidate_rows"], 79)
        self.assertEqual(partial["unchecked_candidates"]["candidate_rows"], 1)
        union = partial["after_checked_train_removal"]["union"]
        self.assertEqual(union["checked_candidates_after_removal"]["candidate_rows"], 77)
        self.assertIsNone(union["full_pool_after_removal"])
        self.assertFalse(union["conditional_on_checked_training_sources"])
        # Labels/scores can change reporting, never PCM match masks or duplicate membership.
        changed = [{**row, "like": not row["like"], "score": -row["score"]} for row in rows]
        self.assertEqual(audit.overlap_masks(rows, [identity], []), audit.overlap_masks(changed, [identity], []))
        self.assertEqual(audit.internal_duplicates(rows), audit.internal_duplicates(changed))

    def test_source_protocol_coverage_failures_and_no_source_substitution(self):
        positive = {"name": "positive.mp3", "like": True, "score": 1., "top50": True}
        control = {"name": "control.mp3", "like": False, "score": 0., "top50": False}
        p = write_audio(self.root / positive["name"])
        c = write_audio(self.root / control["name"], rate=44100)
        fetch, central = {positive["name"]: [str(p)]}, {control["name"]: [str(c)]}
        records, counts = audit.candidate_records([positive, control], fetch, central, {}, {})
        self.assertEqual(counts["decoded"], 2)
        self.assertNotEqual(records[0]["identity"].pcm_key, records[1]["identity"].pcm_key)
        for sources, expected in (([], "source_missing"), ([str(p), str(p)], "source_ambiguous"),
                                  ([str(self.root / "missing.mp3")], "library_missing")):
            _, counts = audit.candidate_records([positive], {positive["name"]: sources}, {},
                                                {}, {})
            self.assertEqual(counts[expected], 1)
            self.assertEqual(counts["decoded"], 0)
        for error, expected in ((ValueError("PRIVATE"), "decode_errors"),
                                (audit.UnstableAudioError(), "unstable_files")):
            with patch.object(audit, "decode_stable", side_effect=error):
                _, counts = audit.candidate_records([positive], fetch, {}, {}, {})
            self.assertEqual(counts[expected], 1)

    def test_run_all_with_synthetic_frozen_artifacts_and_legacy_default(self):
        library, personal, background = [self.root / name for name in ("library", "personal", "background")]
        for directory in (library, personal, background):
            directory.mkdir()
        (personal / "split.json").write_text(json.dumps({"train": ["train-p.mp3", "excluded-p.mp3"]}))
        (background / "split.json").write_text(json.dumps({"background_train": ["train-b.mp3", "missing-b.mp3"]}))
        write_audio(library / "train-p.mp3")
        write_audio(library / "train-b.mp3", rate=44100)
        write_audio(library / "excluded-p.mp3", np.ones((4, 1)) * .125)
        files, paths, downloads = [], [], {}
        for i in range(70):
            name = f"synthetic-{i:03d}.mp3"
            path = write_audio(self.root / name, rate=22050 if i < 2 else 44100 + i)
            files.append({"file": name, "new_like": str(i < 15),
                          "mse_center": str(10000 if i == 0 else -i if i >= 15 else -10000 - i)})
            if i < 15:
                downloads[str(i)] = {"ok": True, "id": i, "path": str(path)}
            else:
                paths.append({"file": name, "audio_path": str(path)})
        full, central, fetch = [self.root / name for name in ("pool.csv", "central.csv", "fetch.json")]
        write_csv(full, files, ("file", "new_like", "mse_center"))
        write_csv(central, paths, ("file", "audio_path"))
        fetch.write_text(json.dumps({"items": downloads}))
        with patch.multiple(audit, PERSONAL=personal, BACKGROUND=background, FULL_POOL=full,
                            CENTRAL_CANDIDATES=central, FETCH=fetch, EXPECTED_POOL=70, EXPECTED_TRAIN=2):
            targeted = audit.run_audit(library)
            database = self.root / "private.sqlite"
            first = audit.run_audit(library, all_candidates=True, cache_path=database)
            second = audit.run_audit(library, all_candidates=True, cache_path=database)
        self.assertEqual(targeted["pool"]["targeted_subset_expected"], 64)
        self.assertNotIn("full_pool_central_metrics", targeted)
        self.assertFalse(targeted["limited_subset_rank_effects"]["training_complete"])
        self.assertIn("conditional", targeted["limited_subset_rank_effects"]["status"])
        self.assertEqual(first["pool"]["all_candidates_decoded"], 70)
        self.assertEqual(first["training_coverage"]["personal_train"]["prefix_excluded"], 1)
        self.assertEqual(first["training_coverage"]["background_train"]["missing"], 1)
        self.assertEqual(first["pcm_identity_hits"]["union"]["all_candidate_rows"], 2)
        self.assertEqual(first["candidate_internal_duplicates"]["pcm"]["rows_beyond_first"], 1)
        self.assertEqual(first["full_pool_central_metrics"]["after_checked_train_removal"]["union"]
                         ["full_pool_after_removal"]["candidate_rows"], 68)
        self.assertEqual(second["fingerprint_cache"]["writes"], 0)
        first.pop("fingerprint_cache")
        second.pop("fingerprint_cache")
        self.assertEqual(first, second)
        rendered = json.dumps(first, allow_nan=False)
        self.assertNotIn(str(self.root), rendered)
        self.assertNotIn("synthetic-", rendered)
        self.assertNotIn(audit.file_sha256(self.audio), rendered)

    def test_cli_routing_redaction_self_test_isolation_and_no_overwrite(self):
        output = self.root / "report.json"
        aggregate = {"aggregate_only": True}
        with patch.object(audit, "run_audit", return_value=aggregate) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(audit.main(["--library-root", str(self.root), "--all", "--cache",
                                         str(self.root / "private.sqlite"), "--output", str(output)]), 0)
        run.assert_called_once_with(self.root, all_candidates=True, cache_path=self.root / "private.sqlite")
        self.assertEqual(json.loads(output.read_text(encoding="utf-8")), aggregate)
        with patch.object(audit, "run_audit") as run, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(audit.main(["--library-root", str(self.root), "--output", str(output)]), 1)
        run.assert_not_called()
        for error in (RuntimeError("PRIVATE_PATH_DIGEST"), sqlite3.DatabaseError("PRIVATE_SQLITE_PATH")):
            stdout, stderr = io.StringIO(), io.StringIO()
            with patch.object(audit, "run_audit", side_effect=error), \
                    contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                self.assertEqual(audit.main(["--library-root", str(self.root)]), 1)
            self.assertNotIn("PRIVATE", stdout.getvalue() + stderr.getvalue())
            self.assertEqual(stdout.getvalue(), "")
        with patch.object(audit, "run_audit", side_effect=AssertionError("real loader")), \
                patch.object(audit, "synthetic_checks", return_value={"synthetic_checks": "passed"}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(audit.main(["--self-test", "--all", "--cache", str(self.root / "ignored.sqlite")]), 0)
        self.assertFalse((self.root / "ignored.sqlite").exists())


if __name__ == "__main__":
    unittest.main()
