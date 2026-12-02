import unittest

from audit_anonymous_reconciliation import COUNT_FIELDS, audit_counts


def valid_counts():
    return dict(
        snapshot_total=1497,
        confirmed_local_audio=476,
        unverified=1021,
        confirmed_missing=0,
        missing_evidence_count=0,
        confirmed_encrypted_only=0,
        encrypted_evidence_count=0,
        collection_rounds=74,
        feedback_records=73,
        distinct_songs=73,
        directional_records=60,
        unordered_all_selected_records=8,
        empty_selection_records=5,
    )


class AnonymousReconciliationTests(unittest.TestCase):
    def test_valid_aggregates_preserve_denominators_and_response_classes(self):
        source = valid_counts()

        result = audit_counts(source)

        self.assertEqual(result, source)
        self.assertEqual(result["confirmed_local_audio"] + result["unverified"], 1497)
        self.assertEqual(
            result["directional_records"]
            + result["unordered_all_selected_records"]
            + result["empty_selection_records"],
            result["feedback_records"],
        )

    def test_missing_is_never_inferred_from_unverified(self):
        counts = valid_counts()
        counts["confirmed_missing"] = counts["unverified"]

        with self.assertRaisesRegex(ValueError, "separate missing evidence"):
            audit_counts(counts)

    def test_confirmed_missing_requires_explicit_independent_evidence_count(self):
        counts = valid_counts()
        counts["confirmed_missing"] = 1

        with self.assertRaisesRegex(ValueError, "separate missing evidence"):
            audit_counts(counts)

        counts["missing_evidence_count"] = 2
        self.assertEqual(audit_counts(counts)["confirmed_missing"], 1)

    def test_encrypted_only_requires_explicit_evidence(self):
        counts = valid_counts()
        counts["confirmed_encrypted_only"] = 1

        with self.assertRaisesRegex(ValueError, "separate evidence"):
            audit_counts(counts)

    def test_snapshot_denominator_must_reconcile(self):
        counts = valid_counts()
        counts["unverified"] -= 1

        with self.assertRaisesRegex(ValueError, "snapshot denominator"):
            audit_counts(counts)

    def test_directional_records_cannot_exceed_feedback_records(self):
        counts = valid_counts()
        counts["directional_records"] = 74
        counts["unordered_all_selected_records"] = 0
        counts["empty_selection_records"] = 0

        with self.assertRaisesRegex(ValueError, "directional records"):
            audit_counts(counts)

    def test_feedback_response_classes_must_reconcile(self):
        counts = valid_counts()
        counts["empty_selection_records"] = 4

        with self.assertRaisesRegex(ValueError, "response classes"):
            audit_counts(counts)

    def test_rejects_non_integer_negative_and_unknown_data(self):
        for field, value in (("snapshot_total", True), ("unverified", -1), ("extra", 1)):
            with self.subTest(field=field):
                counts = valid_counts()
                counts[field] = value
                with self.assertRaises(ValueError):
                    audit_counts(counts)

    def test_requires_all_anonymous_count_fields(self):
        counts = valid_counts()
        del counts[COUNT_FIELDS[-1]]

        with self.assertRaisesRegex(ValueError, "exactly the supported"):
            audit_counts(counts)


if __name__ == "__main__":
    unittest.main()
