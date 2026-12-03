from contextlib import redirect_stderr, redirect_stdout
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import benchmark_blind_pairwise_loso as benchmark
import evaluate_blind_top_choice as top


class TopChoiceTest(unittest.TestCase):
    def test_maximal_clips_respect_direction_and_transitive_dominance(self):
        pairs = np.array([[0, 0, 1], [0, 1, 2], [1, 0, 2], [1, 1, 2], [2, 0, 1]])
        np.testing.assert_array_equal(top.maximal_mask(pairs, 3),
                                      [[True, False, False], [True, True, False], [True, False, True]])

    def test_maximal_matches_all_linear_extensions_of_every_three_clip_dag(self):
        edges = list(itertools.permutations(range(3), 2))
        for bits in itertools.product((False, True), repeat=len(edges)):
            selected = [edge for edge, include in zip(edges, bits) if include]
            extensions = [order for order in itertools.permutations(range(3))
                          if all(order.index(a) < order.index(b) for a, b in selected)]
            pairs = np.array([[0, a, b] for a, b in selected], dtype=np.int64).reshape(-1, 3)
            if not extensions:
                with self.assertRaises(benchmark.Invalid):
                    top.maximal_mask(pairs, 1)
            else:
                possible_tops = {order[0] for order in extensions}
                np.testing.assert_array_equal(top.maximal_mask(pairs, 1)[0],
                                              [clip in possible_tops for clip in range(3)])

    def test_duplicate_edges_do_not_change_maximal_set(self):
        pairs = np.array([[0, 0, 1], [0, 0, 1]])
        np.testing.assert_array_equal(top.maximal_mask(pairs, 1), [[True, False, True]])

    def test_invalid_endpoints_and_self_preferences_fail(self):
        for pair in ([0, 1, 1], [1, 0, 1], [0, -1, 1], [0, 0, 3]):
            with self.assertRaises(benchmark.Invalid):
                top.maximal_mask(np.array([pair]), 1)

    def test_exact_top_ties_are_uniform_and_near_ties_are_not(self):
        scores = np.array([[3., 3., 0.], [1., 1., 1.], [1., np.nextafter(1., 2.), 0.]])
        np.testing.assert_array_equal(top.top_distribution(scores),
                                      [[.5, .5, 0.], [1 / 3, 1 / 3, 1 / 3], [0., 1., 0.]])

    def test_nonfinite_scores_cannot_silently_abstain(self):
        for invalid in (np.nan, np.inf, -np.inf):
            with self.assertRaises(benchmark.Invalid):
                top.top_distribution(np.array([[0., invalid, 1.]]))

    def fixture(self):
        pairs = np.array([[0, 0, 1], [0, 0, 2], [1, 0, 2], [1, 1, 2]])
        learned = np.array([[2., 0., 0.], [2., 2., 0.]])
        diffusion = np.array([[0., 2., 0.], [0., 0., 2.]])
        return np.arange(2), pairs, learned, diffusion

    def test_stratification_and_song_specific_random_baseline(self):
        result = top.evaluate_scores(*self.fixture())
        self.assertEqual(result["maximal_count_histogram"], {"1": 1, "2": 1})
        for key, expected in (("maximal_1", 1 / 3), ("maximal_2", 2 / 3), ("all", .5)):
            self.assertEqual(result["strata"][key]["methods"]["random"]["mean_acceptable_probability"], expected)
        overall = result["strata"]["all"]
        self.assertEqual(overall["methods"]["learned"]["expected_acceptable_songs"], 2.)
        self.assertEqual(overall["methods"]["diffusion"]["expected_acceptable_songs"], 0.)
        paired = overall["acceptable_paired_comparisons"]["learned_minus_diffusion"]
        self.assertEqual((paired["mean_difference"], paired["wins"], paired["ties"], paired["losses"]), (1., 2, 0, 0))

    def test_fractional_tie_credit_is_not_half_credit_by_default(self):
        groups, pairs, _, diffusion = self.fixture()
        learned = np.array([[1., 1., 1.], [1., 1., 1.]])
        result = top.evaluate_scores(groups, pairs, learned, diffusion)
        overall = result["strata"]["all"]["methods"]["learned"]
        self.assertEqual(overall["mean_acceptable_probability"], .5)
        self.assertEqual(overall["fractional_acceptable_songs"], 2)
        self.assertEqual(overall["three_way_exact_score_top_ties"], 2)
        self.assertEqual(overall["prediction_abstentions"], 0)

    def test_identification_bounds_use_common_unknown_best(self):
        pairs = np.array([[0, 0, 2], [0, 1, 2]])
        # Equal mixed predictions: marginal accuracy bounds both [0, 1/2],
        # but the paired difference is point identified as zero.
        scores = np.array([[2., 0., 2.]])
        result = top.evaluate_scores(np.array([0]), pairs, scores, scores)["strata"]["all"]
        self.assertEqual(result["methods"]["learned"]["unique_best_accuracy_identification_interval"], [0., .5])
        self.assertEqual(result["unique_best_paired_difference_identification_intervals"]["learned_minus_diffusion"], [0., 0.])

    def test_two_different_maxima_are_acceptable_but_unique_best_is_unidentified(self):
        pairs = np.array([[0, 0, 2], [0, 1, 2]])
        result = top.evaluate_scores(np.array([0]), pairs, np.array([[2., 0., 0.]]),
                                     np.array([[0., 2., 0.]]))["strata"]["all"]
        self.assertEqual(result["methods"]["learned"]["mean_acceptable_probability"], 1.)
        self.assertEqual(result["methods"]["learned"]["unique_best_accuracy_identification_interval"], [0., 1.])
        self.assertEqual(result["unique_best_paired_difference_identification_intervals"]["learned_minus_diffusion"], [-1., 1.])
        self.assertEqual(result["methods"]["random"]["unique_best_accuracy_identification_interval"], [1 / 3, 1 / 3])

    def test_identification_bounds_are_sharp_by_enumerating_possible_truths(self):
        maxima = np.array([[True, True, False], [True, False, False]])
        learned = np.array([[.5, .5, 0.], [0., 1., 0.]])
        diffusion = np.array([[0., 1., 0.], [.5, .5, 0.]])
        result = top.summarize_stratum(maxima, learned, diffusion)
        possible = list(itertools.product(*[np.flatnonzero(row) for row in maxima]))
        differences = [np.mean([learned[i, clip] - diffusion[i, clip] for i, clip in enumerate(truth)])
                       for truth in possible]
        self.assertEqual(result["unique_best_paired_difference_identification_intervals"]["learned_minus_diffusion"],
                         [min(differences), max(differences)])

    def test_no_preferences_and_repeated_source_groups_fail_closed(self):
        groups, pairs, learned, diffusion = self.fixture()
        with self.assertRaises(benchmark.Invalid):
            top.evaluate_scores(groups, pairs[pairs[:, 0] == 0], learned, diffusion)
        with self.assertRaises(benchmark.Invalid):
            top.evaluate_scores(np.array([0, 0]), pairs, learned, diffusion)

    def test_bootstrap_reuses_original_benchmark_settings_and_pairing(self):
        values = np.array([[1., 0., 1 / 3], [0., 1., 2 / 3], [.5, .5, 1 / 3]])
        result = top.paired_comparisons(values)
        self.assertEqual(result, top.paired_comparisons(values))
        original = benchmark.paired_summary(values[:, :2])
        comparison = result["learned_minus_diffusion"]
        self.assertEqual(comparison["mean_difference"], original["paired_difference"])
        self.assertEqual(comparison["paired_bootstrap_95_interval"], original["paired_difference_bootstrap_95_interval"])

    def test_exact_fold_scores_match_independent_logistic_and_no_heldout_feedback(self):
        rng = np.random.default_rng(31)
        clips = rng.normal(size=(4, 3, 7)).astype(np.float32)
        clips /= np.linalg.norm(clips, axis=2, keepdims=True)
        groups = np.arange(4)
        pairs = np.array([[0, 0, 1], [0, 0, 2], [1, 1, 0], [2, 2, 0], [3, 1, 2]])
        actual = benchmark.fit_leave_one_source_out(groups, clips, pairs)
        with threadpool_limits(limits=1):
            for heldout in groups:
                selected = pairs[pairs[:, 0] != heldout]
                raw = np.stack([clips[song, a] - clips[song, b] for song, a, b in selected])
                weights = np.array([1 / (2 * np.sum(selected[:, 0] == song)) for song in selected[:, 0]])
                model = LogisticRegression(C=1., fit_intercept=False, solver="lbfgs", max_iter=1000)
                model.fit(np.concatenate((raw, -raw)), np.r_[np.ones(len(raw)), np.zeros(len(raw))],
                          sample_weight=np.r_[weights, weights])
                np.testing.assert_array_equal(actual[heldout], clips[heldout] @ model.coef_[0])
        altered = pairs.copy()
        altered[altered[:, 0] == 0, 1:] = altered[altered[:, 0] == 0, 1:][:, ::-1]
        np.testing.assert_array_equal(actual[0], benchmark.fit_leave_one_source_out(groups, clips, altered)[0])

    def test_numeric_loader_preserves_existing_dtypes_and_values(self):
        groups, pairs, _, diffusion = self.fixture()
        clips = np.tile(np.eye(3, dtype=np.float32), (2, 1, 1))
        with tempfile.TemporaryDirectory() as directory:
            numeric = Path(directory) / "fixture.npz"
            np.savez_compressed(numeric, song_group=groups, clip_unit_vectors=clips,
                                pair_endpoints=pairs, frozen_relative_diffusion_scores=diffusion)
            loaded = top.load_numeric(numeric)
            for actual, expected in zip(loaded, (groups, clips, pairs, diffusion)):
                np.testing.assert_array_equal(actual, expected)
            self.assertEqual(loaded[1].dtype, np.dtype("float32"))

    def test_cli_failure_never_prints_private_exception_or_partial_report(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.md"
            stdout, stderr = io.StringIO(), io.StringIO()
            with patch.object(top, "run", side_effect=ValueError("PRIVATE_ROW_SENTINEL")), \
                    redirect_stdout(stdout), redirect_stderr(stderr):
                status = top.main(["--numeric-input", "unused.npz", "--report-output", str(output)])
            self.assertEqual(status, 1)
            self.assertEqual(stdout.getvalue(), "")
            self.assertNotIn("PRIVATE_ROW_SENTINEL", stderr.getvalue())
            self.assertFalse(output.exists())

    def run_fixture(self, directory):
        root = Path(directory)
        numeric, report = root / "fixture.npz", root / "prior.md"
        rng = np.random.default_rng(91)
        clips = rng.normal(size=(3, 3, 1024)).astype(np.float32)
        clips /= np.linalg.norm(clips, axis=2, keepdims=True)
        groups = np.arange(3)
        pairs = np.array([[0, 0, 1], [0, 0, 2], [1, 0, 2], [1, 1, 2], [2, 2, 0], [2, 2, 1]])
        diffusion = np.array([[3., 2., 1.], [1., 2., 3.], [2., 1., 3.]])
        np.savez_compressed(numeric, song_group=groups, clip_unit_vectors=clips,
                            pair_endpoints=pairs, frozen_relative_diffusion_scores=diffusion)
        scores = benchmark.fit_leave_one_source_out(groups, clips, pairs)
        _, metrics = benchmark.grouped_concordance(groups, pairs, scores, diffusion)
        summary = benchmark.paired_summary(metrics)
        report.write_text("\n".join([
            "基线覆盖 4 首反馈歌曲，其中 1 首无严格偏好",
            "**3 首** 3 个观测 6 个严格有向偏好对",
            f"| Pairwise L2 logistic LOSO | {summary['pairwise_loso_mean_per_song_concordance']:.4%} |",
            f"| 冻结 RelativeDiff 基线 | {summary['relative_diffusion_mean_per_song_concordance']:.4%} |",
            f"配对差值（新模型−基线）：**{summary['paired_difference']:+.4%}**",
        ]), encoding="utf-8")
        return numeric, report

    def test_run_calls_existing_fitter_and_exports_aggregates_only(self):
        with tempfile.TemporaryDirectory() as directory:
            numeric, report = self.run_fixture(directory)
            with patch.object(top, "EXPECTED_SONGS", 3), patch.object(top, "EXPECTED_PAIRS", 6), \
                    patch.object(benchmark, "fit_leave_one_source_out", wraps=benchmark.fit_leave_one_source_out) as fit:
                result = top.run(numeric, report)
            self.assertEqual(fit.call_count, 1)
            self.assertEqual(result["songs"], 3)
            self.assertEqual(result["maximal_count_histogram"], {"1": 2, "2": 1})
            self.assertEqual(result["feedback_coverage_from_prior_public_report"]["excluded_without_strict_preferences"], 1)
            serialized = json.dumps(result)
            for private_key in ("song_group", "clip_unit_vectors", "pair_endpoints", "model_scores", "per_song"):
                self.assertNotIn(f'"{private_key}"', serialized)

    def test_run_rejects_changed_original_coverage_before_fitting(self):
        with tempfile.TemporaryDirectory() as directory:
            numeric, report = self.run_fixture(directory)
            with patch.object(benchmark, "fit_leave_one_source_out") as fit, self.assertRaises(benchmark.Invalid):
                top.run(numeric, report)
            fit.assert_not_called()

    def test_run_rejects_original_metric_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            numeric, report = self.run_fixture(directory)
            report.write_text(report.read_text(encoding="utf-8").replace("| 冻结 RelativeDiff 基线 |", "| changed |"),
                              encoding="utf-8")
            with patch.object(top, "EXPECTED_SONGS", 3), patch.object(top, "EXPECTED_PAIRS", 6), \
                    self.assertRaises(ValueError):
                top.run(numeric, report)

    def test_run_rejects_unverifiable_feedback_exclusions(self):
        with tempfile.TemporaryDirectory() as directory:
            numeric, report = self.run_fixture(directory)
            report.write_text(report.read_text(encoding="utf-8").replace("4 首反馈", "5 首反馈"), encoding="utf-8")
            with patch.object(top, "EXPECTED_SONGS", 3), patch.object(top, "EXPECTED_PAIRS", 6), \
                    self.assertRaises(benchmark.Invalid):
                top.run(numeric, report)

    def test_successful_cli_writes_reproducible_chinese_report_and_aggregate_json(self):
        with tempfile.TemporaryDirectory() as directory:
            numeric, prior = self.run_fixture(directory)
            original_bytes = numeric.read_bytes()
            output = Path(directory) / "top.md"
            stdout = io.StringIO()
            with patch.object(top, "EXPECTED_SONGS", 3), patch.object(top, "EXPECTED_PAIRS", 6), \
                    redirect_stdout(stdout):
                status = top.main(["--numeric-input", str(numeric), "--pairwise-report", str(prior),
                                   "--report-output", str(output)])
            self.assertEqual(status, 0)
            result = json.loads(stdout.getvalue())
            self.assertEqual(output.read_text(encoding="utf-8"), top.public_report(result))
            self.assertIn("唯一真实最优只能部分识别", output.read_text(encoding="utf-8"))
            self.assertEqual(numeric.read_bytes(), original_bytes)

    def test_cli_never_overwrites_numeric_input_or_prior_report(self):
        for output in ("private.npz", "prior.md"):
            with patch.object(top, "run") as run, redirect_stderr(io.StringIO()):
                self.assertEqual(top.main(["--numeric-input", "private.npz", "--pairwise-report", "prior.md",
                                           "--report-output", output]), 1)
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
