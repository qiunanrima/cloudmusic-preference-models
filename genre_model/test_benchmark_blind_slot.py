"""Synthetic tests only. No private inputs or model files required."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

import benchmark_blind_slot as slot


def synthetic_sample():
    audio = np.eye(180, 1024, dtype=np.float32).reshape(60, 3, 1024)
    pairs = [(i, 0, j) for i in range(60) for j in (1, 2)]
    pairs.extend((i, 1, 2) for i in range(12))
    return {"song_group": np.arange(60)[::-1], "clip_unit_vectors": audio,
            "pair_endpoints": np.array(pairs)[::-1]}


class BlindSlotTest(unittest.TestCase):
    def test_fixed_input_uses_only_three_arrays_and_preserves_order(self):
        data = synthetic_sample()
        with patch.object(np, "load", return_value=nullcontext(data)) as load:
            groups, audio, pairs = slot.load_fixed()
        load.assert_called_once_with(slot.NUMERIC, allow_pickle=False)
        np.testing.assert_array_equal(groups, data["song_group"])
        np.testing.assert_array_equal(pairs, data["pair_endpoints"])
        np.testing.assert_array_equal(audio, data["clip_unit_vectors"])
        self.assertEqual(slot.shared_vectors(audio), 0)
        audio[0, 1] = audio[0, 0]
        self.assertEqual(slot.shared_vectors(audio), 0)
        audio[1, 2] = audio[0, 0]
        self.assertEqual(slot.shared_vectors(audio), 1)

    def test_rejects_repeated_source_missing_song_and_invalid_pairs(self):
        for problem in ("source", "coverage", "duplicate", "count"):
            data = synthetic_sample()
            pairs = data["pair_endpoints"]
            if problem == "source":
                data["song_group"][0] = data["song_group"][1]
            elif problem == "coverage":
                pairs[pairs[:, 0] == 59, 0] = 58
            elif problem == "duplicate":
                pairs[0] = pairs[1, [0, 2, 1]]
            else:
                data["pair_endpoints"] = pairs[:-1]
            with self.subTest(problem=problem), patch.object(np, "load", return_value=nullcontext(data)):
                with self.assertRaises(slot.loso.Invalid):
                    slot.load_fixed()

    def test_all_views_exclude_every_held_out_candidate_and_balance_songs(self):
        groups = np.array([7, 3, 9])
        audio = np.eye(9, dtype=np.float32).reshape(3, 3, 9)
        pairs = np.array([[0, 0, 1], [1, 2, 0], [1, 2, 1],
                          [2, 1, 0], [2, 1, 2], [2, 0, 2]])
        build = slot.loso.make_symmetric_training_data
        folds = []

        def checked_build(group, features, endpoints, heldout):
            x, y, weights, owners = build(group, features, endpoints, heldout)
            train = pairs[groups[pairs[:, 0]] != heldout]
            rows, left, right = train.T
            expected = features[rows, left] - features[rows, right]
            np.testing.assert_array_equal(x, np.vstack([expected, -expected]))
            np.testing.assert_array_equal(y, np.repeat([1, 0], len(train)))
            np.testing.assert_array_equal(owners, groups[rows])
            self.assertNotIn(heldout, owners)
            np.testing.assert_array_equal(*np.split(weights, 2))
            for source in set(groups) - {heldout}:
                self.assertAlmostEqual(weights[np.tile(owners, 2) == source].sum(), 1.)
            folds.append((features.shape[-1], heldout))
            return x, y, weights, owners

        with patch.object(slot.loso, "make_symmetric_training_data", checked_build):
            result = slot.evaluate(groups, audio, pairs)
        self.assertCountEqual(folds, [(width, group) for width in (9, 3, 12) for group in groups])
        self.assertEqual(result["directions"], {k: 1 for k in ("A>B", "B>A", "A>C", "C>A", "B>C", "C>B")})

    def test_song_means_ties_directions_and_one_paired_bootstrap_in_row_order(self):
        data = synthetic_sample()
        groups, audio, pairs = data.values()
        rows = np.arange(60)
        # Only A varies. B=C always gets half credit on the 12 three-pair songs.
        margins = [np.sign(rows - 19), np.sign(rows % 4 - 2), np.sign(30 - rows)]
        scores = [np.column_stack((v, np.zeros((60, 2)))) for v in margins]
        draws = np.random.default_rng(2026).integers(0, 60, size=(10000, 60))
        rng = Mock()
        rng.integers.return_value = draws
        with patch.object(slot.loso, "fit_leave_one_source_out", side_effect=scores) as fit, \
                patch.object(np.random, "default_rng", return_value=rng) as seed:
            result = slot.evaluate(groups, audio, pairs)
        seed.assert_called_once_with(2026)
        rng.integers.assert_called_once_with(0, 60, size=(10000, 60))
        slots = np.tile(np.eye(3), (60, 1, 1))
        views = [call.args[1] for call in fit.call_args_list]
        np.testing.assert_array_equal(views[0], audio)
        np.testing.assert_array_equal(views[1], slots)
        np.testing.assert_array_equal(views[2], np.concatenate((audio, slots), axis=2))
        self.assertEqual(result["directions"], {"A>B": 60, "A>C": 60, "B>C": 12,
                                                "B>A": 0, "C>A": 0, "C>B": 0})

        def check_estimate(actual, expected):
            self.assertAlmostEqual(actual["mean"], expected.mean())
            limits = np.quantile(expected[draws].mean(axis=1), [.025, .975])
            np.testing.assert_allclose(actual["bootstrap_95"], limits)

        expected = [(v + 1) / 2 for v in margins]
        for name, values in zip(("audio", "slot", "audio_slot"), expected, strict=True):
            values[:12] = (2 * values[:12] + .5) / 3
            check_estimate(result["methods"][name], values)
        for name, values in (("audio", expected[0]), ("audio_slot", expected[2])):
            comparison = result["comparisons"][name + "_minus_slot"]
            delta = values - expected[1]
            check_estimate(comparison, delta)
            self.assertEqual([comparison[k] for k in ("wins", "ties", "losses")],
                             [(delta > 0).sum(), (delta == 0).sum(), (delta < 0).sum()])

    def test_cli_emits_only_aggregate_metrics(self):
        groups = np.array([7, 3, 9])
        audio = np.eye(9, dtype=np.float32).reshape(3, 3, 9)
        pairs = np.array([[0, 0, 1], [1, 1, 2], [2, 2, 0]])
        out, err = io.StringIO(), io.StringIO()
        with patch.object(slot, "load_fixed", return_value=(groups, audio, pairs)), \
                redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(slot.main([]), 0)
        self.assertEqual(err.getvalue(), "")
        result = json.loads(out.getvalue())
        self.assertEqual(set(result), {"songs", "strict_pairs", "directions", "exact_vectors_across_songs",
                                       "methods", "comparisons"})
        self.assertEqual(set(result["methods"]), {"audio", "slot", "audio_slot"})
        self.assertEqual(set(result["comparisons"]), {"audio_minus_slot", "audio_slot_minus_slot"})
        for estimate in result["methods"].values():
            self.assertEqual(set(estimate), {"mean", "bootstrap_95"})
        for comparison in result["comparisons"].values():
            self.assertEqual(set(comparison), {"mean", "bootstrap_95", "wins", "ties", "losses"})

    def test_cli_suppresses_errors_and_intermediate_output(self):
        def fail():
            print("synthetic marker")
            raise ValueError("synthetic marker")

        out, err = io.StringIO(), io.StringIO()
        with patch.object(slot, "load_fixed", fail), redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(slot.main([]), 1)
        self.assertEqual(out.getvalue(), "")
        self.assertNotIn("synthetic marker", err.getvalue())


if __name__ == "__main__":
    unittest.main()
