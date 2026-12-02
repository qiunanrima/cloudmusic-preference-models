"""Synthetic clips, identities, model assets, and import doubles only."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import retrospective_blind_fixed_diffusion as bench


class PreferenceTest(unittest.TestCase):
    def test_unordered_selected_have_no_internal_or_unselected_pairs(self):
        self.assertEqual(bench.preference_pairs({"selected": ["B", "A"]}), [("B", "C"), ("A", "C")])
        self.assertEqual(bench.preference_pairs({"selected": ["A.mp3"]}), [("A", "B"), ("A", "C")])
        self.assertEqual(bench.preference_pairs({"selected": list("ABC")}), [])
        self.assertEqual(bench.preference_pairs({"selected": []}), [])

    def test_ranked_applies_only_to_selected_and_requires_boolean(self):
        self.assertEqual(bench.preference_pairs({"selected": ["B", "A"], "ranked": True}),
                         [("B", "A"), ("B", "C"), ("A", "C")])
        self.assertEqual(bench.preference_pairs({"selected": ["B", "A"], "ranked": False}),
                         [("B", "C"), ("A", "C")])
        for ranked in (1, "true", None):
            with self.subTest(ranked=ranked), self.assertRaises(bench.Invalid):
                bench.preference_pairs({"selected": ["B", "A"], "ranked": ranked})

    def test_explicit_tiers_override_selected_and_ranked_and_beat_unlisted(self):
        self.assertEqual(bench.preference_pairs({"tiers": [["B", "A"]],
                                                "selected": ["C"], "ranked": True}),
                         [("B", "C"), ("A", "C")])
        self.assertEqual(bench.preference_pairs({"tiers": [["C"], ["A"]]}),
                         [("C", "A"), ("C", "B"), ("A", "B")])
        self.assertEqual(bench.preference_pairs({"tiers": [["C"], ["B", "A"]]}),
                         [("C", "B"), ("C", "A")])
        self.assertEqual(bench.preference_pairs({"tiers": [], "selected": ["B", "A"], "ranked": True}),
                         [("B", "A"), ("B", "C"), ("A", "C")])
        for row in ({"tiers": [["A"], ["A"]]}, {"selected": ["A", "A"]},
                    {"selected": ["D"]}, {"tiers": [[]]}):
            with self.subTest(row=row), self.assertRaises(bench.Invalid):
                bench.preference_pairs(row)

    def test_larger_scores_win_and_exact_model_ties_get_half_credit(self):
        pairs = [("A", "B"), ("A", "C")]
        self.assertEqual(bench.pair_correctness([3, 2, 1], pairs), 1.)
        self.assertEqual(bench.pair_correctness([1, 2, 3], pairs), 0.)
        self.assertEqual(bench.pair_correctness([2, 2, 1], pairs), .75)
        self.assertEqual(bench.pair_correctness([2, 2, 2], pairs), .5)
        self.assertIsNone(bench.pair_correctness([3, 2, 1], []))


class RetrospectiveTest(unittest.TestCase):
    def setUp(self):
        # Keep every test file in the public repository and remove it on cleanup.
        temporary = tempfile.TemporaryDirectory(prefix="synthetic_blind_", dir=Path(__file__).parent)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.private = self.root / "synthetic_input"
        self.private.mkdir()
        self.assets = {}
        for key in ("personal_model", "background_model", "features"):
            path = self.root / key
            path.write_bytes(("synthetic " + key).encode())
            self.assets[key] = path
        self.hashes = {key: bench.file_sha256(path) for key, path in self.assets.items()}
        self.encoder = SimpleNamespace(device="cpu", embed_file=Mock(side_effect=self.embed))
        self.compute = Mock(side_effect=self.score)
        self.sync = Mock()
        self.runtime = self.encoder, self.compute, self.sync, self.assets, self.hashes
        self.score_by_marker = {}

    def write_json(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    def round(self, name, rows, scores=None):
        folder = self.private / name
        self.write_json(folder / "feedback.json", {"songs": rows})
        for song, row in rows.items():
            directory = folder / row.get("directory", song)
            directory.mkdir(parents=True, exist_ok=True)
            for index, choice in enumerate(bench.LABELS):
                marker = len(self.score_by_marker) + 1
                (directory / (choice + ".mp3")).write_bytes(str(marker).encode())
                self.score_by_marker[marker] = (scores or {}).get(song, [3., 2., 1.])[index]
        return folder

    def embed(self, path):
        # These are fake received clips; no audio decoder or real model is used.
        marker = int(Path(path).read_bytes())
        vector = np.zeros(1024, dtype=np.float32)
        vector[0] = marker
        return vector

    def score(self, vectors, **config):
        self.assertEqual(vectors.shape, (3, 1024))
        self.assertEqual(config, {"repeats": 8, "seed": 2026, "timesteps": (5, 15, 30, 50),
                                  "absolute": False, "antithetic": False, "repeat_offset": 0})
        return np.array([self.score_by_marker[int(vector[0])] for vector in vectors])

    def evaluate(self, **options):
        return bench.evaluate(self.private, self.runtime, **options)

    def test_flat_feedback_private_key_and_received_override(self):
        folder = self.private / 'listening_round_synthetic_flat'
        folder.mkdir()
        self.write_json(folder / 'feedback.json', {'selected':['A'], 'ranked':False,
                        'clip_overrides':{'A':'A_retake.mp3'}})
        self.write_json(folder / 'private_key.json', {'source':'synthetic identity',
                        'clips':{'A':{'start':0,'end':7}}})
        for name, marker, score in [('A.mp3',1,0),('B.mp3',2,2),('C.mp3',3,1),('A_retake.mp3',4,3)]:
            (folder / name).write_bytes(str(marker).encode())
            self.score_by_marker[marker] = score
        result = self.evaluate()
        self.assertEqual(result['aggregate']['songs'],1)
        self.assertEqual(result['aggregate']['mean_pair_correctness'],1)

    def test_received_clips_stack_once_per_song_and_repeated_source_weighting(self):
        self.round("listening_round_01", {
            "one": {"SOURCE": "private source alpha", "selected": ["A"]},
            "two": {"SOURCE": "private source beta", "tiers": [["C"], ["A"], ["B"]]},
        }, {"one": [3, 2, 1], "two": [3, 2, 1]})
        self.round("listening_round_02", {
            "another-folder": {"SOURCE": "private source alpha", "selected": ["A"]},
        }, {"another-folder": [1, 2, 3]})
        result = self.evaluate()
        # alpha: mean(1,0)=1/2; beta: one of three pairs correct=1/3.
        self.assertAlmostEqual(result["aggregate"]["mean_pair_correctness"], (1 / 2 + 1 / 3) / 2)
        self.assertNotAlmostEqual(result["aggregate"]["mean_pair_correctness"], (1 + 1 / 3) / 3)
        coverage = result["coverage"]
        self.assertEqual(coverage["observations_evaluated"], 3)
        self.assertEqual(coverage["unique_source_songs"], 2)
        self.assertEqual(coverage["repeated_source_observations"], 1)
        self.assertEqual(coverage["pairs_evaluated"], 7)
        self.assertEqual(self.encoder.embed_file.call_count, 9)
        self.assertEqual(self.compute.call_count, 3)
        self.assertEqual(self.sync.call_count, 6)
        for call in self.compute.call_args_list:
            np.testing.assert_array_equal(np.diff(call.args[0][:, 0]), [1, 1])
        metadata = result["metadata"]
        self.assertTrue(metadata["retrospective"])
        self.assertFalse(metadata["frozen_predictions"])
        self.assertEqual(metadata["asset_sha256"], self.hashes)
        seconds = sum(song["score_seconds"] for round_ in result["rounds"] for song in round_["songs"])
        self.assertEqual(metadata["score_seconds"], seconds)
        self.assertGreaterEqual(seconds, 0)
        text = json.dumps(result)
        for secret in ("private source", "another-folder", str(self.private), "selected", "tiers"):
            self.assertNotIn(secret, text)

    def test_bootstrap_resamples_source_songs_not_rounds_or_pairs(self):
        by_source = {"s0": [0., 1., 0.], "s1": [1.], "s2": [.5], "s3": [.25]}
        actual = bench.aggregate(by_source)
        means = np.array([1 / 3, 1., .5, .25])
        rng = np.random.default_rng(2026)
        expected = means[rng.integers(0, 4, (10_000, 4))].mean(axis=1)
        np.testing.assert_array_equal(actual["bootstrap_95_interval"], np.quantile(expected, [.025, .975]))
        self.assertEqual(actual, bench.aggregate(by_source))
        self.assertEqual(actual["random_baseline"], .5)
        self.assertEqual(actual["bootstrap_replicates"], 10_000)
        self.assertIsNone(bench.aggregate({})["mean_pair_correctness"])
        self.assertIsNone(bench.aggregate({})["bootstrap_95_interval"])

    def test_only_round_feedback_and_default_retake_exclusion(self):
        self.round("listening_round", {"ok": {"source": "source1", "selected": ["A"]}})
        # Non-round feedback and retake feedback must not even be parsed.
        for name in ("other", "not_listening_round", "listening_round_02"):
            directory = self.private / name
            directory.mkdir(exist_ok=True)
            (directory / "feedback.json").write_text("NOT JSON", encoding="utf-8")
        retake = self.private / "listening_round_02"
        (retake / "retake.json").write_text("manual review needed", encoding="utf-8")
        actual_read = bench.read_json
        with patch.object(bench, "read_json", wraps=actual_read) as read:
            result = self.evaluate()
        self.assertEqual([call.args[0].parent.name for call in read.call_args_list], ["listening_round"])
        self.assertEqual(result["coverage"]["rounds_discovered"], 2)
        self.assertEqual(result["coverage"]["rounds_excluded_retakes"], 1)
        self.assertEqual(result["rounds"][1]["status"], "excluded_retake_pending_manual_review")
        self.assertTrue(result["rounds"][1]["manual_review_required"])
        self.assertEqual(self.compute.call_count, 1)

    def test_manually_reviewed_retakes_are_still_flagged(self):
        folder = self.round("listening_round_retake", {"song": {"SOURCE": "s", "selected": ["A"]}})
        (folder / "retake.json").write_text("{}", encoding="utf-8")
        result = self.evaluate(include_retakes=True)
        self.assertTrue(result["rounds"][0]["retake_flag"])
        self.assertEqual(result["rounds"][0]["status"], "included_after_manual_review")
        self.assertEqual(result["aggregate"]["songs"], 1)

    def test_manifest_mapping_uses_received_files_and_not_manifest_preferences(self):
        folder = self.round("listening_round_manifest", {"song": {"selected": ["A"]}})
        # Swap labels through explicit actual-file paths; saved predictions are ignored.
        self.write_json(folder / "manifest.json", {"songs": {"song": {
            "SOURCE": "opaque identity", "selected": ["C"], "ranked": True,
            "scores": [9000, 8000, 7000],
            "clips": {"A.mp3": {"file": "song/C.mp3"}, "B": "song/B.mp3", "C": "song/A.mp3"},
        }}})
        result = self.evaluate()
        song = result["rounds"][0]["songs"][0]
        self.assertEqual(song["score_vector"], [1, 2, 3])
        self.assertEqual(result["aggregate"]["mean_pair_correctness"], 0.)
        self.assertEqual([call.args[0].name for call in self.encoder.embed_file.call_args_list],
                         ["C.mp3", "B.mp3", "A.mp3"])
        stacked = self.compute.call_args.args[0]
        self.assertEqual(song["features_sha256"], bench.features_sha256(stacked))
        self.assertNotEqual(bench.features_sha256(stacked), bench.features_sha256(stacked[::-1]))
        (folder / "song/SOURCE.txt").write_text("opaque identity\n", encoding="utf-8")
        self.assertEqual(self.evaluate()["aggregate"]["songs"], 1)

    def test_missing_clips_source_no_comparisons_and_invalid_preferences_reported(self):
        folder = self.round("listening_round_missing", {
            "missing": {"SOURCE": "source1", "selected": ["A"]},
            "unidentified": {"selected": ["A"]},
            "tied": {"SOURCE": "source3", "selected": ["A", "B", "C"]},
            "bad": {"SOURCE": "source4", "selected": ["D"]},
        })
        (folder / "missing/B.mp3").unlink()
        result = self.evaluate()
        self.assertEqual(result["coverage"]["songs_in_considered_rounds"], 4)
        self.assertEqual(result["coverage"]["songs_with_scores"], 3)
        self.assertEqual(result["coverage"]["observations_evaluated"], 0)
        self.assertEqual(result["coverage"]["evaluation_fraction"], 0)
        for reason in ("missing_clips", "missing_source_identity", "no_comparisons", "invalid_feedback"):
            self.assertEqual(result["missing"][reason], 1)
        self.assertEqual(result["missing"]["clips_by_label"], {"A": 0, "B": 1, "C": 0})
        self.assertEqual(self.encoder.embed_file.call_count, 9)

    def test_path_escape_and_conflicting_source_are_excluded(self):
        folder = self.round("listening_round_bad", {
            "escape": {"SOURCE": "source1", "selected": ["A"],
                       "clips": {"A": "../original.mp3", "B": "escape/B.mp3", "C": "escape/C.mp3"}},
            "conflict": {"SOURCE": "different", "selected": ["A"]},
        })
        (folder / "conflict/SOURCE").write_text("other identity", encoding="utf-8")
        result = self.evaluate()
        self.assertEqual(result["missing"]["invalid_clip_mapping"], 1)
        self.assertEqual(result["missing"]["invalid_source_identity"], 1)
        self.assertEqual(result["aggregate"]["songs"], 0)
        self.assertEqual(self.encoder.embed_file.call_count, 3)

    def test_source_files_single_song_feedback_and_exact_source_identity(self):
        single = self.round("listening_round_single", {".": {"selected": ["A"]}})
        self.write_json(single / "feedback.json", {"selected": ["A"]})
        (single / "SOURCE.txt").write_text("origin/one/shared-name.mp3\n", encoding="utf-8")
        other = self.round("listening_round_other", {"different": {"selected": ["C"]}})
        self.write_json(other / "feedback.json", {"different": ["C"]})
        (other / "different/SOURCE").write_text("origin/two/shared-name.mp3", encoding="utf-8")
        result = self.evaluate()
        self.assertEqual(result["coverage"]["unique_source_songs"], 2)
        self.assertEqual(result["coverage"]["repeated_source_observations"], 0)
        self.assertEqual(result["aggregate"]["mean_pair_correctness"], .5)
        self.assertNotIn("shared-name", json.dumps(result))

    def test_nonfinite_or_wrong_shaped_embeddings_and_scores_are_excluded(self):
        self.round("listening_round_invalid", {"song": {"SOURCE": "s", "selected": ["A"]}})
        self.encoder.embed_file.side_effect = None
        for value in (np.full(1024, np.nan), np.zeros((1, 1024)), np.zeros(7)):
            self.encoder.embed_file.return_value = value
            result = self.evaluate()
            self.assertEqual(result["missing"]["embedding_failed"], 1)
            self.assertEqual(result["aggregate"]["songs"], 0)
        self.compute.assert_not_called()
        self.encoder.embed_file.side_effect = self.embed
        self.compute.side_effect = None
        for value in (np.array([np.inf, 1, 2]), np.array([[1, 2, 3]]), np.array([1, 2])):
            self.compute.return_value = value
            result = self.evaluate()
            self.assertEqual(result["missing"]["scoring_failed"], 1)
            self.assertIsNone(result["rounds"][0]["songs"][0]["score_vector"])

    def test_each_actual_asset_hash_is_recorded_and_changes_rejected(self):
        for name, path in self.assets.items():
            original = path.read_bytes()
            self.assertEqual(self.hashes[name], hashlib.sha256(original).hexdigest())
            path.write_bytes(original + b"changed")
            with self.assertRaises(bench.Invalid):
                self.evaluate()
            path.write_bytes(original)

    def test_loader_imports_requested_project_and_original_scorer_with_actual_assets(self):
        dirs = {name: self.root / name for name in ("conditional_diffusion", "diffusion_background")}
        for folder in dirs.values():
            folder.mkdir()
            (folder / "model.pt").write_bytes(b"synthetic checkpoint")
        (dirs["conditional_diffusion"] / "features.joblib").write_bytes(b"synthetic features")
        benchmark, audio = ModuleType("benchmark_window_rerank"), ModuleType("msclap_audio")
        benchmark.DIRS = dirs
        benchmark.scorer = Mock(return_value=self.compute)
        audio.AudioEmbedder = Mock(return_value=self.encoder)
        with patch.dict(sys.modules, {benchmark.__name__: benchmark, audio.__name__: audio}), \
                patch.object(sys, "path", sys.path.copy()):
            loaded = bench.load_runtime(self.root)
            self.assertIn(str(self.root.resolve()), sys.path)
            self.assertIn(str((self.root / "genre_model").resolve()), sys.path)
        audio.AudioEmbedder.assert_called_once_with()
        benchmark.scorer.assert_called_once_with("RelativeDiff", "cpu")
        self.assertEqual(loaded[4]["features"], bench.file_sha256(dirs["conditional_diffusion"] / "features.joblib"))
        self.assertEqual(set(loaded[4]), {"personal_model", "background_model", "features"})

    def test_cli_private_output_sanitized_logs_errors_and_aggregate_only_stdout(self):
        self.round("listening_round_cli", {"song": {"SOURCE": "secret-identity", "selected": ["A"]}})
        output = self.private / "reports/result.json"

        def noisy_runtime(project):
            print("secret-identity and private model path")
            print("private decoder preferences", file=sys.stderr)
            return self.runtime

        out, err = io.StringIO(), io.StringIO()
        argv = ["--project-root", str(self.root), "--private-root", str(self.private), "--output", str(output)]
        with patch.object(bench, "load_runtime", side_effect=noisy_runtime), redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(bench.main(argv), 0)
        self.assertEqual(err.getvalue(), "")
        self.assertEqual(set(json.loads(out.getvalue())), {"aggregate", "coverage", "missing"})
        saved = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(saved["rounds"][0]["songs"][0]["score_vector"], [3, 2, 1])
        self.assertTrue(saved["metadata"]["private"])
        for secret in ("secret-identity", str(self.root), "selected", "decoder"):
            self.assertNotIn(secret, out.getvalue() + err.getvalue() + output.read_text(encoding="utf-8"))

        def failure(*args, **kwargs):
            print("secret-identity", file=sys.stderr)
            raise OSError("secret-identity and preferences")

        out, err = io.StringIO(), io.StringIO()
        with patch.object(bench, "evaluate", side_effect=failure), \
                patch.object(bench, "load_runtime", return_value=self.runtime), \
                redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(bench.main(argv), 1)
        self.assertEqual(out.getvalue(), "")
        self.assertNotIn("secret-identity", err.getvalue())
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit) as raised:
            bench.main(["secret-identity"])
        self.assertEqual(raised.exception.code, 2)
        self.assertNotIn("secret-identity", err.getvalue())

    def test_cli_rejects_public_output_and_input_overwrite_before_loading_models(self):
        folder = self.round("listening_round_paths", {"song": {"SOURCE": "s", "selected": ["A"]}})
        original = (folder / "feedback.json").read_bytes()
        for output in (self.root / "public.json", folder / "Feedback.json"):
            with self.subTest(output=output.name), patch.object(bench, "load_runtime") as load, \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(bench.main(["--project-root", str(self.root), "--private-root", str(self.private),
                                             "--output", str(output)]), 1)
                load.assert_not_called()
        self.assertEqual((folder / "feedback.json").read_bytes(), original)
        self.assertFalse((self.root / "public.json").exists())


if __name__ == "__main__":
    unittest.main()
