import traceback
import unittest

from id_concordance import resolve


class ResolveTests(unittest.TestCase):
    def assert_resolution(self, evidence, accepted, counts):
        self.assertEqual(resolve(evidence), (accepted, dict(zip((
            "ids_with_multiple_names",
            "basenames_with_multiple_ids",
            "basenames_with_multiple_spellings",
            "excluded_edges",
        ), counts))))

    def test_empty(self):
        self.assert_resolution(iter(()), {}, (0, 0, 0, 0))

    def test_duplicates_sources_and_exact_values(self):
        evidence = [
            (7, "Caf\u00e9.FLAC", "source-a"),
            (7, "Caf\u00e9.FLAC", ["unhashable source"]),
            ("7", "Other.flac", None),
        ]
        self.assert_resolution(
            (row for row in evidence),
            {7: "Caf\u00e9.FLAC", "7": "Other.flac"}, (0, 0, 0, 0),
        )

    def test_conflict_categories(self):
        cases = [
            ([(1, "One.flac", "s"), (1, "Two.flac", "s")],
             (1, 0, 0, 2)),
            ([(1, "Shared.flac", "s"), (2, "Shared.flac", "s")],
             (0, 1, 0, 2)),
            ([(1, "Stra\u00dfe.flac", "s"), (1, "STRASSE.FLAC", "s")],
             (1, 0, 1, 2)),
            ([(1, "Stra\u00dfe.flac", "s"), (2, "STRASSE.FLAC", "s")],
             (0, 1, 1, 2)),
        ]
        for evidence, counts in cases:
            with self.subTest(counts=counts):
                self.assert_resolution(evidence, {}, counts)

    def test_overlapping_conflicts_no_salvage_or_order_dependence(self):
        evidence = [
            (1, "A.flac", "s1"), (1, "B.flac", "s1"),
            (2, "A.flac", "s2"), (2, "A.flac", "s3"),
            (3, "C.flac", "s1"), (3, "c.flac", "s1"),
            (4, "Safe.flac", "s1"),
        ]
        for rows in (evidence, reversed(evidence)):
            self.assert_resolution(rows, {4: "Safe.flac"}, (2, 1, 1, 5))

    def test_errors_do_not_disclose_values(self):
        private = "SYNTHETIC_PRIVATE_VALUE"

        def failing_iterator():
            yield (private, "Example.flac", private)
            raise RuntimeError(private)

        class FailingKey:
            def __hash__(self):
                raise RuntimeError(private)

        cases = [
            None,
            [(private, private)],
            [(private, private, private, private)],
            [([private], private, private)],
            [(private, None, private)],
            [private],
            [(FailingKey(), private, private)],
            failing_iterator(),
        ]
        for evidence in cases:
            try:
                resolve(evidence)
            except ValueError as error:
                self.assertEqual(str(error), "Invalid evidence.")
                self.assertIsNone(error.__cause__)
                self.assertNotIn(private, "".join(traceback.format_exception(
                    type(error), error, error.__traceback__,
                )))
            else:
                self.fail("Invalid evidence was accepted")


if __name__ == "__main__":
    unittest.main()
