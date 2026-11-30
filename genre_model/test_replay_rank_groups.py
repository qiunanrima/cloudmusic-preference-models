"""Synthetic tests; no real replay, outcome or coverage data is needed."""

from copy import deepcopy
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import permutations
import unittest

from replay_rank_groups import rank_groups


class RankGroupsTests(unittest.TestCase):
    def test_independent_groups_and_all_pair_counts(self):
        rows = [
            {"id": "a", "first": 9, "second": 1, "third": 2},
            {"id": "b", "first": 8, "second": 9, "third": 1},
            {"id": "c", "first": 2, "second": 8, "third": 9},
            {"id": "d", "first": 1, "second": 2, "third": 8},
        ]
        self.assertEqual(
            rank_groups(rows, ["first", "second", "third"], k=2),
            {
                "memberships": {
                    "first": {"a", "b"},
                    "second": {"b", "c"},
                    "third": {"c", "d"},
                },
                "pairwise": {
                    ("first", "second"): {"shared": 1, "only_a": 1, "only_b": 1},
                    ("first", "third"): {"shared": 0, "only_a": 2, "only_b": 2},
                    ("second", "third"): {"shared": 1, "only_a": 1, "only_b": 1},
                },
            },
        )

    def test_ties_at_cutoff_are_independent_of_row_order(self):
        rows = [
            {"id": "winner", "score": 20},
            {"id": "2", "score": 10},
            {"id": "10", "score": 10},
            {"id": "01", "score": 10},
        ]
        for ordering in permutations(rows):
            with self.subTest(ids=[row["id"] for row in ordering]):
                self.assertEqual(
                    rank_groups(ordering, ["score"], 3)["memberships"],
                    {"score": {"winner", "01", "10"}},
                )

    def test_opaque_ids_use_exact_string_order(self):
        rows = [{"id": value, "score": 1} for value in ["a", "A", " a", "", "é"]]
        self.assertEqual(
            rank_groups(rows, ["score"], 3)["memberships"]["score"],
            {"", " a", "A"},
        )

    def test_extra_fields_never_filter_or_replace_members(self):
        rows = [
            {"id": "a", "score": 10, "outcome": None, "coverage": 0},
            {"id": "b", "score": 9, "outcome": False, "coverage": None},
            {"id": "c", "score": 8, "outcome": True, "coverage": 1},
        ]
        expected = rank_groups(rows, ["score"], 2)
        self.assertEqual(expected["memberships"]["score"], {"a", "b"})
        changed = deepcopy(rows)
        for row in changed:
            row["outcome"] = object()
            row["coverage"] = float("nan")
            row["unrequested_score"] = float("inf")
        self.assertEqual(rank_groups(changed, ["score"], 2), expected)
        stripped = [{"id": row["id"], "score": row["score"]} for row in rows]
        self.assertEqual(rank_groups(stripped, ["score"], 2), expected)

    def test_default_k_is_fifty_and_scores_descend(self):
        rows = [{"id": f"item-{i:02}", "score": i - 60} for i in range(60)]
        self.assertEqual(
            rank_groups(rows, ["score"])["memberships"]["score"],
            {f"item-{i:02}" for i in range(10, 60)},
        )

    def test_zero_k_empty_rows_and_oversized_k(self):
        empty_result = {
            "memberships": {"a": set(), "b": set()},
            "pairwise": {("a", "b"): {"shared": 0, "only_a": 0, "only_b": 0}},
        }
        rows = [{"id": "x", "a": -1, "b": -2}]
        self.assertEqual(rank_groups([], ["a", "b"]), empty_result)
        self.assertEqual(rank_groups(rows, ["a", "b"], 0), empty_result)
        self.assertEqual(
            rank_groups(rows, ["a", "b"], 100),
            {
                "memberships": {"a": {"x"}, "b": {"x"}},
                "pairwise": {("a", "b"): {"shared": 1, "only_a": 0, "only_b": 0}},
            },
        )

    def test_generators_input_immutability_and_independent_result_sets(self):
        rows = [{"id": "a", "x": 1, "y": 1}, {"id": "b", "x": 0, "y": 0}]
        before = deepcopy(rows)
        result = rank_groups((row for row in rows), (m for m in ["y", "x"]), 1)
        self.assertEqual(rows, before)
        self.assertEqual(list(result["pairwise"]), [("y", "x")])
        result["memberships"]["x"].clear()
        self.assertEqual(result["memberships"]["y"], {"a"})
        self.assertEqual(rank_groups(rows, ["x"], 1)["memberships"]["x"], {"a"})

    def test_scores_are_snapshotted_before_ranking(self):
        row = {"id": "a", "score": 10}

        def reused_mapping():
            yield row
            row.update(id="b", score=0)
            yield row

        self.assertEqual(
            rank_groups(reused_mapping(), ["score"], 1)["memberships"]["score"],
            {"a"},
        )

    def test_finite_scores_preserve_exact_precision(self):
        score_pairs = [
            (2**53, 2**53 + 1),
            (10**1000, 10**1000 + 1),
            (Fraction(1, 3), Fraction(1, 3) + Fraction(1, 10**1000)),
            (Decimal("1e1000"), Decimal("2e1000")),
            (Decimal("1.00000000000000000000000000001"),
             Decimal("1.00000000000000000000000000002")),
        ]
        with localcontext() as context:
            context.prec = 10
            for low, high in score_pairs:
                with self.subTest(score_type=type(low).__name__, low=low):
                    rows = [{"id": "a", "score": low}, {"id": "z", "score": high}]
                    self.assertEqual(
                        rank_groups(rows, ["score"], 1)["memberships"]["score"],
                        {"z"},
                    )

    def test_equal_mixed_numeric_scores_share_the_id_tiebreak(self):
        rows = [
            {"id": "d", "score": 1.0},
            {"id": "c", "score": Fraction(1)},
            {"id": "b", "score": Decimal("1")},
            {"id": "a", "score": 1},
        ]
        self.assertEqual(
            rank_groups(rows, ["score"], 2)["memberships"]["score"], {"a", "b"}
        )


class ValidationTests(unittest.TestCase):
    def test_invalid_k(self):
        for k in [True, False, 1.5, "1", None]:
            with self.subTest(k=k), self.assertRaises(TypeError):
                rank_groups([], ["score"], k)
        with self.assertRaises(ValueError):
            rank_groups([], ["score"], -1)

    def test_invalid_methods(self):
        cases = [
            (None, TypeError),
            (12, TypeError),
            ("score", TypeError),
            (b"score", TypeError),
            (["score", 2], TypeError),
            ([[]], TypeError),
            ([], ValueError),
            ([""], ValueError),
            (["id"], ValueError),
            (["score", "score"], ValueError),
        ]
        for methods, error in cases:
            with self.subTest(methods=methods), self.assertRaises(error):
                rank_groups([], methods)

    def test_invalid_rows_container_or_row(self):
        for rows in [None, 1, "rows", b"rows", {}, {"id": "a", "score": 1}, [None], [["a", 1]]]:
            with self.subTest(rows=rows), self.assertRaises(TypeError):
                rank_groups(rows, ["score"])

    def test_missing_fields(self):
        for row in [{"score": 1}, {"id": "a"}]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                rank_groups([row], ["score"])
        with self.assertRaises(ValueError):
            rank_groups([{"id": "a", "first": 1}], ["first", "second"])

    def test_ids_must_be_strings_and_unique(self):
        for row_id in [None, 1, True, b"a", ["a"]]:
            with self.subTest(row_id=row_id), self.assertRaises(TypeError):
                rank_groups([{"id": row_id, "score": 1}], ["score"])
        with self.assertRaises(ValueError):
            rank_groups([{"id": "a", "score": 1}, {"id": "a", "score": 2}], ["score"])

    def test_invalid_score_types(self):
        for score in [None, "1.5", True, False, 1 + 0j, [], {}]:
            with self.subTest(score=score), self.assertRaises(TypeError):
                rank_groups([{"id": "a", "score": score}], ["score"])

    def test_nonfinite_scores(self):
        for score in [float("nan"), float("inf"), -float("inf"),
                      Decimal("NaN"), Decimal("sNaN"), Decimal("Infinity"),
                      Decimal("-Infinity")]:
            with self.subTest(score=score), self.assertRaises(ValueError):
                rank_groups([{"id": "a", "score": score}], ["score"])

    def test_validation_includes_rows_outside_top_k_and_zero_k(self):
        for k in [0, 1]:
            rows = [{"id": "a", "score": 100}, {"id": "b", "score": float("nan")}]
            with self.subTest(k=k), self.assertRaises(ValueError):
                rank_groups(rows, ["score"], k)
        with self.assertRaises(ValueError):
            rank_groups([{"id": "a", "score": 1}, {"id": "a", "score": -1}], ["score"], 0)


if __name__ == "__main__":
    unittest.main()
