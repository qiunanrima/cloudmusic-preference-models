"""Synthetic checks only; never open local score or embedding archives."""

import ast
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
from io import StringIO
from itertools import combinations, permutations
import json
from pathlib import Path
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np

import check_phase_exact_influence as exact


def brute_force_terms(scores, phase, labels):
    """Independent oracle enumerating permutations of labeled phase slots."""
    positive = np.flatnonzero(labels)
    unlabeled = np.flatnonzero(~labels)

    def terms(assigned):
        selected = [scores[i, p] for i, p in enumerate(assigned)]
        return tuple(
            sum((Fraction(int(selected[i] > selected[j]))
                 + Fraction(int(selected[i] == selected[j]), 2)
                 for j in unlabeled), Fraction(0)) / len(unlabeled)
            for i in positive
        )

    total = [Fraction(0)] * len(positive)
    draws = 0
    for assigned in permutations(phase.tolist()):
        for i, value in enumerate(terms(assigned)):
            total[i] += value
        draws += 1
    return terms(phase), tuple(value / draws for value in total)


class ExactInfluenceTests(unittest.TestCase):
    def setUp(self):
        # Six anonymous rows, repeated and absent phases, multiple exact ties.
        self.scores = np.array([
            [0, 2, 1, 7, 8], [2, 0, 1, 7, 8], [1, 1, 0, 7, 8],
            [1, 2, 0, 7, 8], [0, 1, 2, 7, 8], [2, 1, 1, 7, 8],
        ], dtype=float)
        self.phase = np.array([0, 0, 1, 1, 2, 2])
        self.labels = np.array([True, True, True, False, False, False])

    def test_exact_terms_match_all_720_slot_permutations(self):
        self.assertEqual(
            exact.positive_auc_terms(self.scores, self.phase, self.labels),
            brute_force_terms(self.scores, self.phase, self.labels),
        )

    def test_mixed_label_order_matches_exhaustive_oracle(self):
        order = np.array([3, 0, 5, 1, 4, 2])
        inputs = self.scores[order], self.phase[order], self.labels[order]
        self.assertEqual(exact.positive_auc_terms(*inputs), brute_force_terms(*inputs))

    def test_without_replacement_and_half_credit_ties(self):
        scores = np.array([[0, 2], [0, 2], [1, 2], [1, 2]], dtype=float)
        phase = np.array([0, 1, 0, 1])
        labels = np.array([True, True, False, False])
        observed, expected = exact.positive_auc_terms(scores, phase, labels)
        self.assertEqual(observed, (Fraction(0), Fraction(3, 4)))
        self.assertEqual(expected, (Fraction(5, 12),) * 2)
        # Independent phase draws would give 3/8, not 5/12.
        self.assertNotEqual(expected[0], Fraction(3, 8))
        report = exact.aggregate_report(scores, phase, labels)
        self.assertEqual(report["observed_minus_expected_auc"], float(Fraction(-1, 24)))
        self.assertEqual(report["positive_endpoint_difference_distribution"]["sign_counts"],
                         {"positive": 1, "negative": 1, "zero": 0})

    def test_all_ties_are_half_and_zero_difference(self):
        report = exact.aggregate_report(np.ones((6, 5)), self.phase, self.labels)
        self.assertEqual(report["observed_auc"], .5)
        self.assertEqual(report["exact_expected_auc"], .5)
        self.assertEqual(report["positive_endpoint_difference_distribution"]["sign_counts"],
                         {"positive": 0, "negative": 0, "zero": 3})
        for deletion in report["endpoint_average_after_deletion"]:
            self.assertEqual(deletion["ranges"]["observed_minus_expected_auc"], [0., 0.])

    def test_one_used_phase_is_deterministic(self):
        observed, expected = exact.positive_auc_terms(
            self.scores, np.full(6, 2), self.labels
        )
        self.assertEqual(observed, expected)

    def test_one_and_two_deletions_match_full_pool_oracle(self):
        observed, expected = brute_force_terms(self.scores, self.phase, self.labels)
        difference = tuple(a - b for a, b in zip(observed, expected))
        report = exact.aggregate_report(self.scores, self.phase, self.labels)
        for deletion in report["endpoint_average_after_deletion"]:
            deleted = deletion["deleted_positive_endpoints"]
            self.assertEqual(deletion["subsets"], len(list(combinations(range(3), deleted))))
            for name, terms in (("observed_auc", observed),
                                ("exact_expected_auc", expected),
                                ("observed_minus_expected_auc", difference)):
                means = [sum((terms[i] for i in keep), Fraction(0)) / len(keep)
                         for keep in combinations(range(3), 3 - deleted)]
                limits = [min(means), max(means)]
                self.assertEqual(exact.endpoint_average_range(terms, deleted), limits)
                self.assertEqual(deletion["ranges"][name], [float(x) for x in limits])

        # Physically removing even one positive changes the null. It is NOT
        # what the endpoint-only diagnostic is allowed to do.
        mask = np.array([False, True, True, True, True, True])
        _, shrunken = exact.positive_auc_terms(
            self.scores[mask], self.phase[mask], self.labels[mask]
        )
        self.assertNotEqual(expected[1:], shrunken)

    def test_deletion_uses_paired_differences(self):
        # Difference extrema cannot be obtained by subtracting the separate
        # extrema of observed and expected endpoint averages.
        observed = (Fraction(1), Fraction(1, 2), Fraction(0))
        expected = (Fraction(3, 4), Fraction(0), Fraction(1, 4))
        difference = tuple(a - b for a, b in zip(observed, expected))
        self.assertEqual(exact.endpoint_average_range(difference, 1),
                         [Fraction(0), Fraction(3, 8)])

    def test_small_pools_and_undefined_deletions(self):
        for npos in (1, 2):
            n = npos + 1
            scores = self.scores[:n]
            labels = np.arange(n) < npos
            phase = self.phase[:n]
            self.assertEqual(exact.positive_auc_terms(scores, phase, labels),
                             brute_force_terms(scores, phase, labels))
            report = exact.aggregate_report(scores, phase, labels)
            for deletion in report["endpoint_average_after_deletion"]:
                if deletion["deleted_positive_endpoints"] >= npos:
                    self.assertTrue(all(x is None for x in deletion["ranges"].values()))

    def test_nearby_floats_are_not_ties(self):
        scores = np.array([[np.nextafter(1., 2.)], [1.]])
        observed, expected = exact.positive_auc_terms(
            scores, np.array([0, 0]), np.array([True, False])
        )
        self.assertEqual(observed, (Fraction(1),))
        self.assertEqual(expected, observed)

    def test_invalid_inputs_fail_without_values(self):
        bad_inputs = [
            (self.scores[:, 0], self.phase, self.labels),
            (self.scores, self.phase[:-1], self.labels),
            (self.scores, self.phase.astype(float), self.labels),
            (self.scores, np.full(6, 5), self.labels),
            (self.scores, np.full(6, -1), self.labels),
            (self.scores, self.phase, np.full(6, 2)),
            (self.scores, self.phase, np.ones(6, bool)),
            (self.scores, self.phase, np.zeros(6, bool)),
            (np.full((6, 5), np.nan), self.phase, self.labels),
            (np.full((6, 5), np.inf), self.phase, self.labels),
        ]
        for inputs in bad_inputs:
            with self.assertRaises(ValueError):
                exact.aggregate_report(*inputs)
        for deleted in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                exact.endpoint_average_range((Fraction(0),), deleted)

    def test_phase_rule_and_loader_reuse_with_synthetic_inputs(self):
        # Read only public source, extracting the helper without importing the
        # legacy module's audio/model dependency chain or opening any cache.
        source = Path(__file__).with_name("check_audio_phase_selection.py")
        tree = ast.parse(source.read_text(encoding="utf-8"))
        helper = next(node for node in tree.body
                      if isinstance(node, ast.FunctionDef) and node.name == "select_audio_phase")
        namespace = {"np": np}
        exec(compile(ast.Module(body=[helper], type_ignores=[]), str(source), "exec"), namespace)
        select = namespace["select_audio_phase"]
        rng = np.random.default_rng(731)
        embeddings = rng.normal(size=(6, 15, 8)).astype(np.float32)
        expected_phase = []
        for x in embeddings:
            thirds = x.astype(np.float64).reshape(3, 5, -1)
            cosines = (thirds @ thirds.transpose(0, 2, 1)).mean(axis=1)
            phase, actual_cosines = select(x)
            self.assertEqual(phase, cosines.sum(axis=0).argmax())
            np.testing.assert_array_equal(actual_cosines, cosines)
            expected_phase.append(phase)
        self.assertEqual(select(np.ones((15, 8)))[0], 0)

        names = np.array([f"synthetic-{i}" for i in range(6)])
        windows = rng.integers(0, 5, size=(6, 15)).astype(np.float32)
        data = {"files": names, "new_like": self.labels, "diffusion": windows}
        module = ModuleType("check_audio_phase_selection")
        module.OUT = source.parent / "synthetic-not-opened"
        module.outside_windows = unittest.mock.Mock(return_value=iter(embeddings))
        module.select_audio_phase = unittest.mock.Mock(side_effect=select)
        archive = unittest.mock.MagicMock()
        archive.__enter__.return_value = data
        with patch.dict("sys.modules", {"check_audio_phase_selection": module}), \
                patch.object(exact.np, "load", return_value=archive) as load:
            scores, phase, labels = exact.load_outside_inputs()
        load.assert_called_once_with(
            module.OUT / "outside_ar_diffusion_full_20261130.npz", allow_pickle=False
        )
        module.outside_windows.assert_called_once()
        self.assertIs(module.outside_windows.call_args.args[0], names)
        self.assertIs(module.outside_windows.call_args.args[1], self.labels)
        self.assertEqual(module.select_audio_phase.call_count, 6)
        np.testing.assert_array_equal(phase, expected_phase)
        np.testing.assert_array_equal(labels, self.labels)
        np.testing.assert_array_equal(
            scores, np.column_stack([windows.astype(float)[:, j::5].mean(axis=1)
                                     for j in range(5)])
        )

    def test_cli_prints_only_aggregate_json_and_sanitizes_errors(self):
        output = StringIO()
        with patch.object(exact, "load_outside_inputs", return_value=(
                self.scores, self.phase, self.labels)), redirect_stdout(output):
            self.assertEqual(exact.main([]), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report, exact.aggregate_report(self.scores, self.phase, self.labels))
        self.assertNotIn("files", report)
        self.assertNotIn("observed_terms", report)
        self.assertNotIn("expected_terms", report)
        error = StringIO()
        with patch.object(exact, "load_outside_inputs", side_effect=OSError("hidden-value")), \
                redirect_stderr(error), self.assertRaises(SystemExit) as raised:
            exact.main([])
        self.assertEqual(raised.exception.code, 1)
        self.assertNotIn("hidden-value", error.getvalue())


if __name__ == "__main__":
    unittest.main()
