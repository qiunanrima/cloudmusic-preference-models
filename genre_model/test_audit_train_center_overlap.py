"""Synthetic-only tests: no real model, cache, audio, private inputs, or git."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
from sklearn.metrics import roc_auc_score

import audit_train_center_overlap as audit


SYNTHETIC_ROOT = Path(__file__).resolve().parent


def unit_rows(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class CenterOverlapTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261201)
        self.x = rng.standard_normal((8, audit.DIM), dtype=np.float32)
        self.mean = np.zeros(audit.DIM, dtype=np.float32)
        self.std = np.ones(audit.DIM, dtype=np.float32)

    def test_byte_exact_endianness_layout_ulp_and_signed_zero(self):
        expected = audit.row_bytes(self.x)
        self.assertEqual(expected, audit.row_bytes(self.x.astype(">f4")))
        self.assertEqual(expected, audit.row_bytes(np.asfortranarray(self.x)))
        changed = self.x.copy()
        changed[0, -1] = np.nextafter(changed[0, -1], np.float32(np.inf))
        self.assertNotEqual(expected[0], audit.row_bytes(changed)[0])
        zeros = np.zeros((2, audit.DIM), dtype=np.float32)
        zeros[1, 0] = -0.0
        self.assertNotEqual(*audit.row_bytes(zeros))
        with self.assertRaises(ValueError):
            audit.row_bytes(self.x.astype(np.float64))
        for bad in (self.x[:, :-1], self.x * np.float32(np.nan)):
            with self.assertRaises(ValueError):
                audit.row_bytes(bad)

    def test_membership_not_filename_and_duplicate_candidate_removal_auc(self):
        query = self.x.copy()
        query[3] = query[1]
        # Both references have unrelated keys; held-out row 6 must stay untouched.
        personal = audit.select_members(["reference", "heldout"], self.x[[1, 6]], ["reference"])
        background = self.x[[1, 5]]
        labels = np.array([True, False, True, True, False, False, False, False])
        scores = np.array([.3, .9, .5, .9, .1, .7, .2, .5])
        report = audit.compare_inputs(query, personal, background, labels, scores)
        union = report["removals"]["union"]
        self.assertEqual(union["matched_candidate_rows"], 3)
        self.assertEqual(union["matched_unique_inputs"], 2)
        self.assertEqual(union["removed_new_like"], 1)
        self.assertEqual(report["removals"]["both"]["matched_candidate_rows"], 2)
        keep = np.array([True, False, True, False, True, False, True, True])
        self.assertEqual(union["after_removal"]["original_center_auc"],
                         roc_auc_score(labels[keep], scores[keep]))
        self.assertEqual(report["before_removal"]["original_center_auc"],
                         roc_auc_score(labels, scores))
        self.assertNotIn("reference", json.dumps(report))

    def test_standardization_can_create_exact_match(self):
        query = np.zeros((1, audit.DIM), dtype=np.float32)
        ref = query.copy()
        ref[0, 0] = np.nextafter(np.float32(0), np.float32(1))
        mean = np.ones(audit.DIM, dtype=np.float32)
        report = audit.audit_stages(query, ref, self.x[:1], mean, self.std, np.array([True]))
        self.assertEqual(report["pre_standard"]["removals"]["union"]["matched_candidate_rows"], 0)
        self.assertEqual(report["standardized_clean_float32"]["removals"]["union"]["matched_candidate_rows"], 1)
        for bad in (np.zeros(audit.DIM, dtype=np.float32), -self.std):
            with self.assertRaises(ValueError):
                audit.standardize(query, mean, bad)

    def test_coverage_and_partitions_fail_closed(self):
        for names, members in ((["a", "a"], ["a"]), (["a", "b"], ["missing"])):
            with self.assertRaises(ValueError):
                audit.select_members(names, self.x[:2], members)
        with self.assertRaises(ValueError):
            audit.partitions({"train": ["a"], "test": ["a"]}, ("train", "test"))
        with self.assertRaises(ValueError):
            audit.unique_names(["../escape"])

    def test_single_class_empty_and_zero_removals(self):
        for labels in (np.ones(2, dtype=bool), np.zeros(2, dtype=bool)):
            report = audit.compare_inputs(self.x[:2], self.x[:2], self.x[2:3], labels, np.ones(2))
            self.assertIsNone(report["before_removal"]["original_center_auc"])
            after = report["removals"]["union"]["after_removal"]
            self.assertEqual(after["rows"], 0)
            self.assertIsNone(after["original_center_auc"])
        labels = np.array([True, False])
        report = audit.compare_inputs(self.x[:2], self.x[2:3], self.x[3:4], labels, np.array([1., 0.]))
        self.assertEqual(report["removals"]["union"]["matched_candidate_rows"], 0)
        self.assertEqual(report["removals"]["union"]["after_removal"]["original_center_auc"], 1.)

    def test_archive_verification_uses_actual_content(self):
        with tempfile.TemporaryDirectory(dir=SYNTHETIC_ROOT) as directory:
            wrong, right = [Path(directory) / name for name in ("wrong.npz", "right.npz")]
            wrong.write_bytes(b"synthetic other archive")
            right.write_bytes(b"synthetic recorded archive")
            expected = audit.file_sha256(right)
            selected, identity = audit.verify_archive([wrong, right], expected)
            self.assertEqual(selected, right)
            self.assertEqual(identity["actual_sha256"], expected)
            self.assertEqual(identity["files_checked"], 2)
            with self.assertRaises(ValueError):
                audit.verify_archive([wrong], expected)
            right.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                audit.verify_archive([right], expected)
            with self.assertRaises(ValueError):
                audit.verify_archive([right], None)

    def test_real_loader_routing_with_synthetic_artifacts_only(self):
        """Exercise both unit_rows calls, archive identity, November, and history."""
        import joblib

        with tempfile.TemporaryDirectory(dir=SYNTHETIC_ROOT) as directory:
            root = Path(directory)
            personal, background, knn_dir, out = [root / n for n in ("personal", "background", "knn", "out")]
            for path in (personal, background, knn_dir, out):
                path.mkdir()
            ps = {"train": ["p0"], "validation": ["p1"], "test": ["p2"]}
            bs = {"personal_model": str(personal), "background_train": ["b0"],
                  "background_validation": ["b1"], "background_test": ["c0", "c1"]}
            archive = root / "archive.npz"
            archive.write_bytes(b"synthetic archive bytes")
            config = {"cache_sha256": audit.file_sha256(archive)}
            pm = {"knn_model_dir": str(knn_dir), "vector_cache": str(archive),
                  "preprocess_id": "synthetic", "input_dimension": audit.DIM,
                  "train_favorites": 1, "validation_favorites": 1, "test_favorites": 1}
            bm = {"personal_model": str(personal), "vector_cache": str(archive),
                  "preprocess_id": "synthetic", "background_train": 1,
                  "background_validation": 1, "background_test": 2}
            for path, record in ((personal / "split.json", ps), (personal / "metrics.json", pm),
                                 (background / "split.json", bs), (background / "metrics.json", bm),
                                 (knn_dir / "config.json", config)):
                path.write_text(json.dumps(record), encoding="utf-8")
            (knn_dir / "model.npz").write_bytes(b"synthetic KNN bytes")
            (out / "outside_likes_full_20261130.csv").write_text("synthetic CSV", encoding="utf-8")
            np.savez(out / "october_holdout_timestep_20261130.npz",
                     files=np.array(["p2", "c0", "c1"]), favorite=np.array([True, False, False]))
            joblib.dump({"mean": self.mean, "std": self.std}, personal / "features.joblib")
            # Deliberately nonunit loader outputs make an omitted/extra call observable.
            knn_vectors, raw = self.x[:3].copy(), self.x[:7].copy()
            archive_names = ["p0", "p1", "p2", "b0", "b1", "c0", "c1"]
            centers = np.stack([unit_rows(knn_vectors)[0], unit_rows(raw)[3], raw[6]])
            names, labels, scores = np.array(["new", "c0", "c1"]), np.array([True, False, False]), np.array([.9, .1, .2])
            normalize = Mock(side_effect=unit_rows)
            modules = {
                "compare_diffusion_errors": types.SimpleNamespace(november_inputs=lambda: (names, labels, centers, scores)),
                "export_128k_comparison": types.SimpleNamespace(DIRS={"conditional_diffusion": personal, "diffusion_background": background}, OUT=out),
                "msclap_audio": types.SimpleNamespace(DIM=audit.DIM, PREPROCESS_ID="synthetic",
                    default_vector_cache=lambda: root / "missing.npz", unit_rows=normalize,
                    read_vectors=lambda path: (self.assertEqual(path, archive) or archive_names, raw)),
                "preference_knn": types.SimpleNamespace(PreferenceModel=lambda path: types.SimpleNamespace(
                    rows=[{"文件": n} for n in ("p0", "p1", "p2")], vectors=knn_vectors, config=config)),
            }
            with patch.dict("sys.modules", modules), patch.object(audit, "EXPECTED_ROWS", 3), patch.object(audit, "EXPECTED_POSITIVES", 1):
                report = audit.run_audit()
            self.assertEqual(normalize.call_count, 2)
            np.testing.assert_array_equal(normalize.call_args_list[0].args[0], knn_vectors)
            np.testing.assert_array_equal(normalize.call_args_list[1].args[0], raw)
            current = report["november_actual_centers"]["pre_standard"]
            self.assertEqual(current["fingerprints"]["candidates"], audit.fingerprint(audit.row_bytes(centers)))
            self.assertEqual(current["removals"]["personal_train"]["matched_candidate_rows"], 1)
            self.assertEqual(current["removals"]["background_train"]["matched_candidate_rows"], 1)
            self.assertEqual(current["removals"]["union"]["after_removal"]["rows"], 1)
            history = report["historical_archive_protocol"]
            expected_controls = audit.fingerprint(audit.row_bytes(raw[[5, 6]]))
            self.assertEqual(history["controls"]["pre_standard"]["fingerprints"]["candidates"], expected_controls)
            self.assertEqual(history["separately_reencoded_positives"]["persisted_rows"], 0)
            self.assertIsNone(history["full_protocol_auc"])
            self.assertFalse(report["archive_identity"]["background_training_hash_recorded"])
            rendered = json.dumps(report, allow_nan=False)
            self.assertNotIn(str(root), rendered)
            self.assertNotIn('"c0"', rendered)

    def test_historical_coverage_does_not_substitute_positives(self):
        names, labels = np.array(["new", "control"]), np.array([True, False])
        historical = audit.historical_controls(names, labels, ["control"], np.array([False]),
                                               ["control", "new"], self.x[:2])
        np.testing.assert_array_equal(historical, self.x[:1])
        with self.assertRaises(ValueError):
            audit.historical_controls(names, labels, ["other"], np.array([False]),
                                      ["control", "new"], self.x[:2])
        with self.assertRaises(ValueError):
            audit.historical_controls(names, labels, ["control", "new"], np.array([False, True]),
                                      ["control", "new"], self.x[:2])

    def test_cli_redacts_errors_and_refuses_overwrite(self):
        with patch.object(audit, "run_audit", side_effect=RuntimeError("PRIVATE_PATH_AND_NAME")):
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                self.assertEqual(audit.main([]), 1)
            self.assertNotIn("PRIVATE_PATH_AND_NAME", stdout.getvalue() + stderr.getvalue())
        with tempfile.TemporaryDirectory(dir=SYNTHETIC_ROOT) as directory:
            output = Path(directory) / "report.json"
            output.write_text("keep existing", encoding="utf-8")
            with patch.object(audit, "run_audit") as run, contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(audit.main(["--output", str(output)]), 1)
            run.assert_not_called()
            self.assertEqual(output.read_text(encoding="utf-8"), "keep existing")

    def test_cli_new_output_contains_only_aggregate_result(self):
        report = {"coverage": {"rows": 3}, "original_center_auc": None}

        def synthetic_run(_archive):
            print("SYNTHETIC_LOADER_DIAGNOSTIC")
            return report

        with tempfile.TemporaryDirectory(dir=SYNTHETIC_ROOT) as directory:
            output = Path(directory) / "new.json"
            stdout = io.StringIO()
            with patch.object(audit, "run_audit", side_effect=synthetic_run), contextlib.redirect_stdout(stdout):
                self.assertEqual(audit.main(["--output", str(output)]), 0)
            self.assertEqual(json.loads(stdout.getvalue()), report)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), report)
            self.assertNotIn("SYNTHETIC_LOADER_DIAGNOSTIC", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
