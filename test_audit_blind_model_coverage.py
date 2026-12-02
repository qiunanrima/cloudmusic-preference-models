"""Synthetic-only tests for the aggregate blind-coverage audit."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import audit_blind_model_coverage as audit


class BlindModelCoverageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="blind-coverage-synthetic-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.round = self.root / "listening_round_synthetic"
        self.round.mkdir()
        self.mapping = self.root / "private_key.json"
        self.feedback = self.round / "feedback.json"

    def write_inputs(self, feedback=None):
        mapping = [{
            "source": "PRIVATE_SOURCE_MARKER",
            "rank": 4,
            "ranking_file": "PRIVATE_FILE_MARKER",
            "liked": True,
            "clips": {
                "A": {"identity": "PRIVATE_IDENTITY_MARKER", "start": 12.0,
                      "end": 19.0, "min_second_dbfs": -24.0,
                      "similarities": [0.4, 0.5], "model_score": 0.83,
                      "prediction_timestamp": "2026-12-02T11:59:00Z"},
                "B": {"identity": "PRIVATE_IDENTITY_MARKER_2", "start": 20.0,
                      "end": 27.0, "similarities": [0.1]},
                "C": {"identity": "PRIVATE_IDENTITY_MARKER_3", "start": 30.0,
                      "end": 37.0, "similarities": [0.2]},
            },
        }]
        if feedback is None:
            feedback = {
                "selected": ["PRIVATE_IDENTITY_MARKER", "PRIVATE_IDENTITY_MARKER_2"],
                "ranked_tier": "PRIVATE_PREFERENCE_MARKER",
                "feedback_timestamp": "2026-12-02T12:00:00Z",
                "options": [{"selected": True}, {"selected": False}],
            }
        self.mapping.write_text(json.dumps(mapping), encoding="utf-8")
        self.feedback.write_text(json.dumps(feedback), encoding="utf-8")

    def test_counts_only_explicit_fields_and_never_serializes_private_values(self):
        self.write_inputs()
        original_mapping = self.mapping.read_bytes()
        original_feedback = self.feedback.read_bytes()

        report = audit.build_report(str(self.root), str(self.root / "report.json"))
        self.assertEqual(report["mappings"]["records"], 1)
        self.assertEqual(report["feedback"]["feedback_files"], 1)
        self.assertEqual(report["feedback"]["selection_feedbacks"], 1)
        self.assertEqual(report["feedback"]["selected_choices"], 2)
        self.assertEqual(report["feedback"]["multi_select_feedbacks"], 1)
        self.assertEqual(report["feedback"]["explicit_ranked_tier_feedbacks"], 1)
        self.assertEqual(report["feedback"]["explicit_feedback_timestamp_fields"], 1)
        self.assertEqual(report["feedback"]["choice_sets_with_explicit_selected_and_unselected"], 1)
        self.assertEqual(report["feedback"]["unordered_within_selection_pairs_computed"], 0)
        self.assertEqual(report["clip_metadata"]["score_field_occurrences"], 1)
        self.assertEqual(report["clip_metadata"]["clip_metadata_objects"], 3)
        self.assertEqual(report["clip_metadata"]["numeric_score_field_values"], 1)
        self.assertEqual(report["clip_metadata"]["explicit_prediction_timestamp_fields"], 1)
        self.assertEqual(report["clip_metadata"]["valid_prediction_timestamp_fields"], 1)

        encoded = json.dumps(report, ensure_ascii=False)
        for private_marker in (
                "PRIVATE_SOURCE_MARKER", "PRIVATE_FILE_MARKER", "PRIVATE_IDENTITY_MARKER",
                "PRIVATE_PREFERENCE_MARKER", "0.83", "2026-12-02T11:59:00Z"):
            self.assertNotIn(private_marker, encoded)
        self.assertEqual(self.mapping.read_bytes(), original_mapping)
        self.assertEqual(self.feedback.read_bytes(), original_feedback)

    def test_audio_positions_similarities_and_mtime_are_not_evidence(self):
        self.write_inputs()
        report = audit.build_report(str(self.root), str(self.root / "report.json"))
        self.assertEqual(report["clip_metadata"]["explicit_prediction_timestamp_fields"], 1)
        self.assertFalse(report["interpretation"]["audio_positions_are_prediction_timestamps"])
        self.assertFalse(report["interpretation"]["file_mtime_proves_freeze"])
        self.assertFalse(report["interpretation"]["pair_agreement_computed"])
        self.assertTrue(report["interpretation"][
            "pair_agreement_requires_explicit_pre_feedback_model_scores_and_timestamps"])

    def test_unlabeled_clip_values_never_become_invented_scores_or_timestamps(self):
        self.write_inputs()
        mappings = json.loads(self.mapping.read_text(encoding="utf-8"))
        mappings[0]["clips"] = {
            "A": ["PRIVATE_CLIP_MARKER", 12, 999],
            "B": ["PRIVATE_CLIP_MARKER_2", 23, 888],
            "C": ["PRIVATE_CLIP_MARKER_3", 34, 777],
        }
        self.mapping.write_text(json.dumps(mappings), encoding="utf-8")
        report = audit.build_report(str(self.root), str(self.root / "report.json"))
        self.assertEqual(report["clip_metadata"]["clip_metadata_objects"], 0)
        self.assertEqual(report["clip_metadata"]["score_field_occurrences"], 0)
        self.assertEqual(report["clip_metadata"]["explicit_prediction_timestamp_fields"], 0)
        self.assertNotIn("PRIVATE_CLIP_MARKER", json.dumps(report))

    def test_cli_writes_aggregate_json_and_prints_no_input_paths(self):
        self.write_inputs()
        output = self.root / "private-report.json"
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            status = audit.main(["--private-root", str(self.root), "--output", str(output)])
        self.assertEqual(status, 0)
        self.assertTrue(output.is_file())
        self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["mappings"]["records"], 1)
        self.assertNotIn(str(self.root), stdout.getvalue())
        self.assertNotIn("PRIVATE_IDENTITY_MARKER", output.read_text(encoding="utf-8"))

    def test_rejects_output_overwriting_an_input(self):
        self.write_inputs()
        original_mapping = self.mapping.read_bytes()
        with self.assertRaisesRegex(ValueError, "must not overwrite"):
            audit.build_report(str(self.root), str(self.mapping))
        self.assertEqual(self.mapping.read_bytes(), original_mapping)

    def test_invalid_json_error_does_not_echo_private_input(self):
        self.mapping.write_text("PRIVATE_PARSE_ERROR_MARKER {", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "could not read valid local JSON input") as error:
            audit.build_report(str(self.root), str(self.root / "report.json"))
        self.assertNotIn("PRIVATE_PARSE_ERROR_MARKER", str(error.exception))


if __name__ == "__main__":
    unittest.main()
