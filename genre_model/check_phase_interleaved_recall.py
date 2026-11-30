"""Compare equal, coverage-weighted and equal-first interleaved candidate pools.

Only the default CLI loads existing outside inputs. Imports, --help and
--self-test do not load real data. Output is aggregate JSON; no files are written.
"""

import argparse
import json

import numpy as np


TOP_K = 50
BUDGETS = (100, 50, 200)  # Primary first, followed by the two secondary budgets.


def _order(names, scores):
    """Descending float64 score, then ascending filename; exact ties only."""
    return np.lexsort((names, -scores))


def _budget(value, size):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer)) or not 1 <= value <= size):
        raise ValueError("budget must be a positive integer within the unique pool")
    return int(value)


def interleave(first, second, budget):
    """Alternate full permutations, first stream first; skips do not spend turns."""
    first, second = np.asarray(first), np.asarray(second)
    n = first.size
    for order in (first, second):
        if (order.shape != (n,) or order.dtype.kind not in "iu"
                or not np.array_equal(np.sort(order), np.arange(n))):
            raise ValueError("each stream must be a permutation of the same row indices")
    budget = _budget(budget, n)
    streams, positions = (first, second), [0, 0]
    seen, result = np.zeros(n, dtype=bool), np.empty(budget, dtype=np.intp)
    for turn in range(budget):
        stream = turn % 2
        order = streams[stream]
        while seen[order[positions[stream]]]:
            positions[stream] += 1
        track = order[positions[stream]]
        positions[stream] += 1
        result[turn], seen[track] = track, True
    return result


def select_candidates(names, selected_scores, weights, budget):
    """Select exactly B unique rows using only names and three-window inputs.

    Full15 scores, the other twelve windows and labels are not arguments.
    The returned internal row indices are never included in CLI output.
    """
    names = np.asarray(names)
    selected_scores = np.asarray(selected_scores, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    n = names.size
    if (names.shape != (n,) or names.dtype.kind not in "US"
            or len(np.unique(names)) != n):
        raise ValueError("expected unique filenames")
    budget = _budget(budget, n)
    if selected_scores.shape != (n, 3) or not np.isfinite(selected_scores).all():
        raise ValueError("expected three finite representative scores per track")
    if (weights.shape != (n, 3) or not np.isfinite(weights).all()
            or np.any(weights < 0)
            or not np.allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-12)):
        raise ValueError("expected normalized nonnegative coverage weights")
    equal = selected_scores.mean(axis=1)
    weighted = (selected_scores * weights).sum(axis=1)
    # Preserve the existing Voronoi diagnostic's arithmetic for exact thirds.
    thirds = (weights == 1 / 3).all(axis=1)
    weighted[thirds] = equal[thirds]
    if not np.isfinite(equal).all() or not np.isfinite(weighted).all():
        raise ValueError("representative score arithmetic must remain finite")
    first, second = _order(names, equal), _order(names, weighted)
    return {
        "equal_only": first[:budget],
        "weighted_only": second[:budget],
        "interleaved_equal_first": interleave(first, second, budget),
    }


def aggregate_report(names, labels, scores, representatives, weights):
    """Freeze candidate pools before full15 reranking; return aggregates only."""
    names, labels = np.asarray(names), np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    representatives = np.asarray(representatives)
    n = names.size
    if names.shape != (n,) or n < max(BUDGETS):
        raise ValueError("all fixed budgets require at least two hundred tracks")
    if labels.shape != (n,) or not np.isin(labels, (0, 1)).all():
        raise ValueError("expected one binary loader-routing label per track")
    if scores.shape != (n, 15) or not np.isfinite(scores).all():
        raise ValueError("expected fifteen finite window scores per track")
    if (representatives.shape != (n, 3) or representatives.dtype.kind not in "iu"
            or np.any(representatives < 0) or np.any(representatives >= 15)
            or np.any(np.diff(np.sort(representatives, axis=1), axis=1) == 0)):
        raise ValueError("expected three distinct valid representative indices per track")
    selected = np.take_along_axis(scores, representatives, axis=1)
    pools = {budget: select_candidates(names, selected, weights, budget)
             for budget in BUDGETS}

    # Candidate selection is complete. Full scores enter only below this line.
    full = scores.mean(axis=1)
    if not np.isfinite(full).all():
        raise ValueError("full score arithmetic must remain finite")
    full_order = _order(names, full)
    full_rank = np.empty(n, dtype=np.intp)
    full_rank[full_order] = np.arange(n)
    reference_mean = float(full[full_order[:TOP_K]].mean())
    metrics = {}
    for budget, methods in pools.items():
        metrics[str(budget)] = {}
        for method, pool in methods.items():
            top = pool[_order(names[pool], full[pool])[:TOP_K]]
            recalled = int((full_rank[top] < TOP_K).sum())
            # Canonical summation makes identical final sets have zero regret.
            final_mean = float(full[top[np.argsort(full_rank[top])]].mean())
            metrics[str(budget)][method] = {
                "candidate_count": int(pool.size),
                "kept_count": int(top.size),
                "full_top50_recall_count": recalled,
                "full_top50_missed_count": TOP_K - recalled,
                "full_top50_recall_fraction": recalled / TOP_K,
                "mean_full_score_on_top50": final_mean,
                "top50_regret": reference_mean - final_mean,
            }
    return {
        "pool": {"tracks": n, "shortlist_size": TOP_K},
        "primary_budget": BUDGETS[0],
        "secondary_budgets": list(BUDGETS[1:]),
        "full_top50_mean_score": reference_mean,
        "metrics": metrics,
        "rules": {
            "inputs": "existing outside loader, audio phase representatives and Voronoi weights",
            "candidate_scores": "equal: mean of the same 3; weighted: coverage-weighted sum; "
                                "exact thirds reuse equal arithmetic",
            "ranking": "score descending then filename ascending; exact float64 ties only",
            "interleaving": "equal first; alternate one highest unseen track per turn; "
                            "skip duplicates within the same turn until exactly B unique tracks",
            "reranking": "freeze each B-track pool, then rank by full15 mean and keep exactly 50",
            "recall": "intersection of reranked top50 with global full15 top50; fraction / 50",
            "regret": "global full-top50 mean minus reranked-top50 full-score mean; "
                      "both means summed in full-rank order, original score units",
            "labels": "existing loader routing only; no label-based selection or metrics",
        },
    }


def synthetic_checks():
    """In-memory fixtures and independent sorting/selection/metric oracles."""
    from contextlib import redirect_stderr, redirect_stdout
    from io import StringIO
    import sys
    from types import ModuleType
    from unittest.mock import Mock, patch

    def rejects(call):
        try:
            call()
        except ValueError:
            return
        raise AssertionError("invalid synthetic input was accepted")

    # Identical tops and long duplicate runs must not spend turns or budget.
    first = np.arange(6)
    second = np.array([0, 2, 1, 5, 4, 3])
    expected = np.array([0, 2, 1, 5, 3, 4])
    for budget in range(1, 7):
        np.testing.assert_array_equal(interleave(first, second, budget), expected[:budget])
        np.testing.assert_array_equal(interleave(first, first, budget), first[:budget])
    for budget in (0, -1, 7, 1.5, True):
        rejects(lambda: interleave(first, second, budget))
    rejects(lambda: interleave(first, [0, 0, 2, 3, 4, 5], 3))
    rejects(lambda: interleave(first, first[:-1], 3))

    n = 240
    names = np.array([f"synthetic-{i:03d}.mp3" for i in range(n)])
    labels = np.zeros(n, dtype=bool)
    reps = np.tile([0, 5, 10], (n, 1))
    weights = np.tile(np.array([9, 5, 1]) / 15, (n, 1))
    thirds = np.full((n, 3), 1 / 3)

    def oracle(windows, representatives, coverage, check_names=names):
        report = aggregate_report(check_names, labels, windows, representatives, coverage)
        selected = np.take_along_axis(windows, representatives, axis=1)
        equal = selected.mean(axis=1)
        weighted = (selected * coverage).sum(axis=1)
        mask = (coverage == 1 / 3).all(axis=1)
        weighted[mask] = equal[mask]
        full = windows.mean(axis=1)

        def order(values):
            return sorted(range(n), key=lambda i: (-float(values[i]), str(check_names[i])))

        full_order, first, second = order(full), order(equal), order(weighted)
        reference = set(full_order[:TOP_K])
        for budget in BUDGETS:
            # Independent oracle rescans the whole list each turn, without cursors.
            mixed = []
            for turn in range(budget):
                mixed.append(next(i for i in (first, second)[turn % 2] if i not in mixed))
            expected_pools = (first[:budget], second[:budget], mixed)
            pools = select_candidates(check_names, selected, coverage, budget)
            for (method, pool), expected_pool in zip(pools.items(), expected_pools, strict=True):
                np.testing.assert_array_equal(pool, expected_pool)
                assert len(set(pool)) == len(pool) == budget
                final = sorted(expected_pool, key=lambda i: (
                    -float(full[i]), str(check_names[i])))[:TOP_K]
                final_set = set(final)
                metric = report["metrics"][str(budget)][method]
                hits = len(reference & final_set)
                assert metric["candidate_count"] == budget and metric["kept_count"] == TOP_K
                assert hits == len(reference & set(expected_pool))
                assert metric["full_top50_recall_count"] == hits
                assert metric["full_top50_missed_count"] == TOP_K - hits
                assert metric["full_top50_recall_fraction"] == hits / TOP_K
                reference_mean = sum(float(full[i]) for i in full_order[:TOP_K]) / TOP_K
                final_mean = sum(float(full[i]) for i in full_order if i in final_set) / TOP_K
                np.testing.assert_allclose(metric["mean_full_score_on_top50"], final_mean,
                                           rtol=0, atol=1e-12)
                np.testing.assert_allclose(metric["top50_regret"], reference_mean - final_mean,
                                           rtol=0, atol=1e-12)
                identity = (sum(float(full[i]) for i in reference - final_set)
                            - sum(float(full[i]) for i in final_set - reference)) / TOP_K
                np.testing.assert_allclose(metric["top50_regret"], identity, rtol=0, atol=1e-12)
        assert "synthetic-" not in json.dumps(report, allow_nan=False)
        return report

    # Hand-calculable complementarity fixture: each stream buries half of full top50.
    equal_order = np.r_[0:25, 50:125, 25:50, 125:n]
    weighted_order = np.r_[25:50, 125:200, 0:25, 50:125, 200:n]
    equal, weighted = np.empty(n), np.empty(n)
    equal[equal_order] = weighted[weighted_order] = np.arange(n, 0, -1) * 8
    full = np.arange(n, 0, -1, dtype=np.float64) * 4
    windows = np.repeat(((5 * full - equal) / 4)[:, None], 15, axis=1)
    delta = 15 * (weighted - equal) / 8
    windows[:, 0], windows[:, 5], windows[:, 10] = equal + delta, equal, equal - delta
    fixture = oracle(windows, reps, weights)
    assert fixture["full_top50_mean_score"] == 862
    for budget in (50, 100):
        for method, recall, mean, regret in (("equal_only", 25, 812, 50),
                                             ("weighted_only", 25, 612, 250),
                                             ("interleaved_equal_first", 50, 862, 0)):
            metric = fixture["metrics"][str(budget)][method]
            assert metric["full_top50_recall_count"] == recall
            assert metric["mean_full_score_on_top50"] == mean
            assert metric["top50_regret"] == regret
    assert all(m["full_top50_recall_count"] == 50 and m["top50_regret"] == 0
               for m in fixture["metrics"]["200"].values())

    # All ties, reversed input; filename decides candidate AND full15 boundaries.
    tied = oracle(np.zeros((n, 15)), reps, thirds, names[::-1])
    assert all(m["full_top50_recall_count"] == 50 and m["top50_regret"] == 0
               for methods in tied["metrics"].values() for m in methods.values())
    selected = np.zeros((n, 3))
    selected[-1] = np.nextafter(0., 1.) * 3
    pools = select_candidates(names, selected, thirds, 50)
    assert all(pool[0] == n - 1 for pool in pools.values())
    # Decimal exact-thirds arithmetic must produce identical rankings and pools.
    decimal = np.tile(np.array([.1, .2, .3]), (n, 1))
    pools = select_candidates(names[::-1], decimal, thirds, 100)
    assert all(np.array_equal(pool, np.arange(n - 1, n - 101, -1))
               for pool in pools.values())

    rng = np.random.default_rng(20261201)
    windows = rng.normal(size=(n, 15))
    reps = rng.integers(0, 5, size=(n, 1)) + [0, 5, 10]
    weights[::7] = 1 / 3
    copies = [x.copy() for x in (names, labels, windows, reps, weights)]
    random_report = oracle(windows, reps, weights)
    permutation = rng.permutation(n)
    assert aggregate_report(names[permutation], labels, windows[permutation],
                            reps[permutation], weights[permutation]) == random_report
    assert aggregate_report(names, ~labels, windows, reps, weights) == random_report
    for original, saved in zip((names, labels, windows, reps, weights), copies, strict=True):
        np.testing.assert_array_equal(original, saved)

    # Changing every unselected score may affect evaluation, never candidate pools.
    changed = windows.copy()
    unselected = np.ones_like(windows, dtype=bool)
    np.put_along_axis(unselected, reps, False, axis=1)
    changed[unselected] = rng.normal(100, 10, size=int(unselected.sum()))
    for budget in BUDGETS:
        before = select_candidates(names, np.take_along_axis(windows, reps, axis=1), weights, budget)
        after = select_candidates(names, np.take_along_axis(changed, reps, axis=1), weights, budget)
        assert all(np.array_equal(before[key], after[key]) for key in before)

    # A full-score boundary tie can reduce recall while leaving regret exactly zero.
    boundary = np.zeros((n, 15))
    boundary[:49] = 100
    boundary[50, [0, 5, 10]] = 4
    boundary[50, [1, 2, 3]] = -4
    boundary_report = oracle(boundary, np.tile([0, 5, 10], (n, 1)), thirds)
    assert boundary_report["metrics"]["50"]["equal_only"]["full_top50_recall_count"] == 49
    assert boundary_report["metrics"]["50"]["equal_only"]["top50_regret"] == 0
    assert aggregate_report(names[:200], labels[:200], windows[:200], reps[:200],
                            weights[:200])["metrics"]["200"]["equal_only"]["top50_regret"] == 0

    bad_names = names.copy()
    bad_names[1] = bad_names[0]
    bad_scores, bad_reps, bad_weights = windows.copy(), reps.copy(), weights.copy()
    bad_scores[0, 0], bad_reps[0, 1], bad_weights[0] = np.nan, bad_reps[0, 0], [-1, 1, 1]
    base = [names, labels, windows, reps, weights]
    rejects(lambda: aggregate_report(*(x[:199] for x in base)))
    for index, replacement in ((0, bad_names), (1, np.full(n, 2)), (2, bad_scores),
                                (3, bad_reps), (4, bad_weights), (4, weights[:, :2])):
        invalid = base.copy()
        invalid[index] = replacement
        rejects(lambda: aggregate_report(*invalid))

    # Default CLI fixture replaces the loader module: no archive or audio is opened.
    loader = ModuleType("check_phase_voronoi_weights")
    loader.load_outside_inputs = Mock(return_value=tuple(base))
    with patch.dict(sys.modules, {loader.__name__: loader}), \
            patch.object(np, "load", side_effect=AssertionError("real load forbidden")):
        output = StringIO()
        with redirect_stdout(output):
            assert main([]) == 0
        loader.load_outside_inputs.assert_called_once_with()
        assert json.loads(output.getvalue()) == random_report
        assert "synthetic-" not in output.getvalue()
        loader.load_outside_inputs.reset_mock()
        help_output = StringIO()
        with redirect_stdout(help_output):
            try:
                main(["--help"])
            except SystemExit as exit_info:
                assert exit_info.code == 0
            else:
                raise AssertionError("help must exit")
        loader.load_outside_inputs.assert_not_called()
        loader.load_outside_inputs.side_effect = OSError("synthetic-private-path")
        error, output = StringIO(), StringIO()
        with redirect_stderr(error), redirect_stdout(output):
            try:
                main([])
            except SystemExit as exit_info:
                assert exit_info.code == 1
            else:
                raise AssertionError("loader failure must exit")
        assert "synthetic-private-path" not in error.getvalue() and not output.getvalue()
    return {"synthetic_checks": "passed"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="synthetic fixtures; no real data")
    args = parser.parse_args(argv)
    try:
        with np.errstate(over="raise", invalid="raise"):
            if args.self_test:
                report = synthetic_checks()
            else:
                # Reuse the original archive, cache routing, phase selector and weights.
                from check_phase_voronoi_weights import load_outside_inputs

                report = aggregate_report(*load_outside_inputs())
            output = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    except (OSError, KeyError, ValueError, AssertionError, ImportError, ArithmeticError):
        # Upstream failures can contain private paths or values; never echo them.
        parser.exit(1, "Unable to evaluate: check inputs, dependencies, shapes or synthetic checks.\n")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
