from contextlib import redirect_stdout
import io
import json
import tempfile
from pathlib import Path
import unittest

import numpy as np

import prospective_blind_clip_scoring as prospective


def unit_rows(values):
    values = np.asarray(values, dtype=np.float32)
    return values / np.linalg.norm(values, axis=-1, keepdims=True)


def synthetic_training():
    rng = np.random.default_rng(814)
    groups = np.arange(8, dtype=np.int64)
    clips = unit_rows(rng.normal(size=(8, 3, 12)))
    preference_axis = np.arange(1, 13, dtype=np.float64)
    pairs = []
    for song in range(len(groups)):
        order = np.argsort(clips[song] @ preference_axis)[::-1]
        pairs.extend((song, int(order[i]), int(order[j]))
                     for i in range(3) for j in range(i + 1, 3))
    return groups, clips, np.asarray(pairs, dtype=np.int64)


class ProspectiveBlindClipScoringTest(unittest.TestCase):
    def setUp(self):
        self.groups, self.training_clips, self.pairs = synthetic_training()
        self.model = prospective.fit_full_model(self.groups, self.training_clips, self.pairs)
        rng = np.random.default_rng(907)
        self.heldout_clips = unit_rows(rng.normal(size=(2, 3, 12)))
        self.candidate_ids = np.asarray(["heldout-one", "heldout-two"])
        self.source_ids = np.asarray(["source-new-one", "source-new-two"])
        self.input_digest = prospective.score_input_digest(
            self.candidate_ids.tolist(), self.source_ids.tolist(), self.heldout_clips)

    def test_full_data_freeze_is_deterministic_and_uses_every_training_group(self):
        repeated = prospective.fit_full_model(self.groups, self.training_clips, self.pairs)
        self.assertEqual(self.model["model_digest"], repeated["model_digest"])
        self.assertEqual(self.model["training_digest"], repeated["training_digest"])
        self.assertEqual(self.model["training_coverage"]["source_groups"], 8)
        self.assertEqual(self.model["training_coverage"]["strict_directed_preference_pairs"], 24)
        np.testing.assert_array_equal(self.model["coefficient"], repeated["coefficient"])

    def test_score_only_prediction_then_later_tied_feedback_end_to_end(self):
        predictions = prospective.predict(
            self.model, self.candidate_ids, self.source_ids, self.heldout_clips,
            self.input_digest, generated_at_utc="2026-12-03T10:00:00Z")
        self.assertEqual(len(predictions["scored_candidates"]), 2)
        self.assertEqual(predictions["excluded_candidates"], [])
        self.assertEqual(predictions["model_digest"], self.model["model_digest"])

        feedback = {
            "schema": prospective.FEEDBACK_SCHEMA,
            "collected_at_utc": "2026-12-03T11:00:00Z",
            "songs": [
                {"candidate_id": "heldout-one", "tiers": [["A"], ["B", "C"]]},
                {"candidate_id": "heldout-two", "tiers": [["A", "B", "C"]]},
            ],
        }
        result = prospective.evaluate_feedback(
            predictions, feedback, evaluated_at_utc="2026-12-03T11:01:00Z")
        self.assertEqual(result["scored_songs"], 2)
        self.assertEqual(result["songs_with_strict_picks"], 1)
        self.assertEqual(result["songs_without_strict_picks"], 1)
        self.assertEqual(result["strict_directed_preference_pairs"], 2)
        self.assertEqual(result["tied_pick_pairs_excluded"], 4)
        self.assertIn(result["mean_per_song_pairwise_concordance"], (0., .5, 1.))

    def test_training_clip_overlap_excludes_candidate_without_scoring_it(self):
        vectors = self.heldout_clips.copy()
        vectors[0, 0] = self.training_clips[0, 0]
        input_digest = prospective.score_input_digest(
            self.candidate_ids.tolist(), self.source_ids.tolist(), vectors)
        predictions = prospective.predict(
            self.model, self.candidate_ids, self.source_ids, vectors, input_digest,
            generated_at_utc="2026-12-03T10:00:00Z")
        self.assertEqual([row["candidate_id"] for row in predictions["scored_candidates"]],
                         ["heldout-two"])
        self.assertEqual(predictions["excluded_candidates"], [{
            "candidate_id": "heldout-one",
            "reasons": ["exact_training_clip_vector_overlap"],
        }])

    def test_duplicate_source_ids_and_within_batch_clip_overlap_are_excluded(self):
        with self.assertRaisesRegex(prospective.Invalid, "duplicate source IDs"):
            prospective.predict(self.model, self.candidate_ids,
                                 np.asarray(["same", "same"]), self.heldout_clips,
                                 self.input_digest)
        vectors = self.heldout_clips.copy()
        vectors[1, 2] = vectors[0, 2]
        input_digest = prospective.score_input_digest(
            self.candidate_ids.tolist(), self.source_ids.tolist(), vectors)
        predictions = prospective.predict(self.model, self.candidate_ids, self.source_ids,
                                           vectors, input_digest,
                                           generated_at_utc="2026-12-03T10:00:00Z")
        self.assertEqual(predictions["scored_candidates"], [])
        self.assertEqual(len(predictions["excluded_candidates"]), 2)

    def test_feedback_must_follow_prediction_and_ignore_tied_pick_pairs(self):
        predictions = prospective.predict(
            self.model, self.candidate_ids, self.source_ids, self.heldout_clips,
            self.input_digest, generated_at_utc="2026-12-03T10:00:00Z")
        feedback = {
            "schema": prospective.FEEDBACK_SCHEMA,
            "collected_at_utc": "2026-12-03T09:59:59Z",
            "songs": [{"candidate_id": candidate, "tiers": [["A"], ["B"], ["C"]]}
                      for candidate in self.candidate_ids],
        }
        with self.assertRaisesRegex(prospective.Invalid, "must follow"):
            prospective.evaluate_feedback(predictions, feedback)

    def test_prediction_and_model_artifacts_are_digest_checked_and_immutable(self):
        predictions = prospective.predict(
            self.model, self.candidate_ids, self.source_ids, self.heldout_clips,
            self.input_digest, generated_at_utc="2026-12-03T10:00:00Z")
        tampered = json.loads(json.dumps(predictions))
        tampered["scored_candidates"][0]["scores"]["A"] += 1.
        with self.assertRaisesRegex(prospective.Invalid, "digest mismatch"):
            prospective.validate_predictions(tampered)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model_file = root / "private-model.json"
            model_artifact = {**self.model, "created_at_utc": "2026-12-03T10:00:00Z"}
            prospective.write_immutable(model_file, model_artifact)
            self.assertEqual(prospective.load_model(model_file)["model_digest"],
                             self.model["model_digest"])
            with self.assertRaisesRegex(prospective.Invalid, "already exists"):
                prospective.write_immutable(model_file, model_artifact)

            prediction_file = root / "predictions.json"
            prospective.write_immutable(prediction_file, predictions)
            self.assertEqual(prospective.load_predictions(prediction_file)["prediction_digest"],
                             predictions["prediction_digest"])

    def test_score_input_schema_is_unlabeled_and_has_no_feedback_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "unlabeled.npz"
            np.savez_compressed(path, candidate_id=self.candidate_ids,
                                source_id=self.source_ids, clip_unit_vectors=self.heldout_clips,
                                picks=np.asarray(["private feedback"]))
            with self.assertRaisesRegex(prospective.Invalid, "only candidate IDs"):
                prospective.load_score_input(path, self.model["feature_dimension"])

    def test_score_cli_writes_a_timestamped_immutable_prediction_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model_file = root / "private-model.json"
            prospective.write_immutable(
                model_file, {**self.model, "created_at_utc": "2026-12-03T10:00:00Z"})
            vectors_file = root / "unlabeled-abc.npz"
            np.savez_compressed(vectors_file, candidate_id=self.candidate_ids,
                                source_id=self.source_ids,
                                clip_unit_vectors=self.heldout_clips)
            output_dir = root / "immutable-predictions"
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(prospective.main([
                    "score", "--model", str(model_file), "--vectors", str(vectors_file),
                    "--output-dir", str(output_dir),
                ]), 0)
            summary = json.loads(output.getvalue())
            self.assertTrue(summary["saved"])
            files = list(output_dir.glob("predictions_*.json"))
            self.assertEqual(len(files), 1)
            self.assertEqual(len(prospective.load_predictions(files[0])["scored_candidates"]), 2)

    def test_later_feedback_cli_writes_only_aggregate_evaluation(self):
        predictions = prospective.predict(
            self.model, self.candidate_ids, self.source_ids, self.heldout_clips,
            self.input_digest, generated_at_utc="2000-01-01T10:00:00Z")
        feedback = {
            "schema": prospective.FEEDBACK_SCHEMA,
            "collected_at_utc": "2000-01-01T11:00:00Z",
            "songs": [
                {"candidate_id": "heldout-one", "tiers": [["A"], ["B", "C"]]},
                {"candidate_id": "heldout-two", "tiers": [["A", "B"], ["C"]]},
            ],
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            prediction_file = root / "predictions.json"
            feedback_file = root / "later-feedback.json"
            result_file = root / "aggregate-result.json"
            prospective.write_immutable(prediction_file, predictions)
            feedback_file.write_text(json.dumps(feedback), encoding="utf-8")
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(prospective.main([
                    "evaluate", "--predictions", str(prediction_file), "--feedback",
                    str(feedback_file), "--output", str(result_file),
                ]), 0)
            summary = json.loads(output.getvalue())
            self.assertEqual(summary["songs_with_strict_picks"], 2)
            self.assertEqual(summary["strict_directed_preference_pairs"], 4)
            self.assertEqual(json.loads(result_file.read_text(encoding="utf-8")),
                             {key: value for key, value in summary.items()
                              if key != "saved_aggregate_result"})


if __name__ == "__main__":
    unittest.main()
