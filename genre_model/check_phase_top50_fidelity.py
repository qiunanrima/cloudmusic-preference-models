"""Compare full, equal and Voronoi-weighted phase top50 fidelity.

Only the default CLI calls check_phase_voronoi_weights.load_outside_inputs.
Imports, --help and --self-test do not load real inputs. Output is aggregate
JSON only; no identities, per-track arrays or files are emitted.
"""

import argparse
import json

import numpy as np


TOP_K = 50
PROBABILITIES = (0, .1, .25, .5, .75, .9, 1)


def _validate_inputs(names, labels, scores, representatives, weights):
    names, labels = np.asarray(names), np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    representatives = np.asarray(representatives)
    weights = np.asarray(weights, dtype=np.float64)
    if (names.ndim != 1 or names.dtype.kind not in "US"
            or names.size <= TOP_K or len(np.unique(names)) != names.size):
        raise ValueError("top50 boundary requires at least 51 unique filenames")
    n = names.size
    if labels.shape != (n,) or not np.isin(labels, (0, 1)).all():
        raise ValueError("expected one binary routing label per track")
    if scores.shape != (n, 15) or not np.isfinite(scores).all():
        raise ValueError("expected finite fifteen-window diffusion scores")
    if (representatives.shape != (n, 3) or representatives.dtype.kind not in "iu"
            or np.any(representatives < 0) or np.any(representatives >= 15)
            or np.any(np.diff(np.sort(representatives, axis=1), axis=1) == 0)):
        raise ValueError("expected three distinct representative indices per track")
    if (weights.shape != (n, 3) or not np.isfinite(weights).all()
            or np.any(weights < 0)
            or not np.allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-12)):
        raise ValueError("expected normalized nonnegative weight triples")
    return names, scores, representatives, weights


def _method_scores(scores, representatives, weights):
    selected = np.take_along_axis(scores, representatives, axis=1)
    full, equal = scores.mean(axis=1), selected.mean(axis=1)
    weighted = (selected * weights).sum(axis=1)
    equal_triples = (weights == 1 / 3).all(axis=1)
    # Match the original diagnostic's arithmetic exactly for equal thirds.
    weighted[equal_triples] = equal[equal_triples]
    return {"full": full, "equal": equal, "weighted": weighted}, int(equal_triples.sum())


def _order(names, scores):
    """Strict float64 score order, then ascending filename; no fuzzy ties."""
    return np.lexsort((names, -scores))


def aggregate_report(names, labels, scores, representatives, weights):
    """Summarize fidelity to full scores separately from shortlist agreement."""
    names, scores, representatives, weights = _validate_inputs(
        names, labels, scores, representatives, weights)
    estimates, equal_triples = _method_scores(scores, representatives, weights)
    full = estimates["full"]
    full_order = _order(names, full)
    full_rank = np.empty(len(names), dtype=np.intp)
    full_rank[full_order] = np.arange(1, len(names) + 1)
    full_top_mean = float(full[full_order[:TOP_K]].mean())
    metrics, shortlists = {}, {}
    for method, estimate in estimates.items():
        order = _order(names, estimate)
        top = shortlists[method] = order[:TOP_K]
        overlap = int((full_rank[top] <= TOP_K).sum())
        # Canonical summation order makes identical sets have exactly zero regret,
        # even when their internal approximate ordering differs.
        top_in_full_order = top[np.argsort(full_rank[top])]
        selected_full_mean = float(full[top_in_full_order].mean())
        displacement = np.abs(full_rank[top] - np.arange(1, TOP_K + 1))
        metrics[method] = {
            "top50_overlap_full": overlap,
            "top50_missed_full": TOP_K - overlap,
            "top50_overlap_full_fraction": overlap / TOP_K,
            "mean_full_score_on_top50": selected_full_mean,
            "top50_regret": full_top_mean - selected_full_mean,
            "boundary_score_gap_50_51": float(
                estimate[order[TOP_K - 1]] - estimate[order[TOP_K]]),
            "top50_abs_rank_displacement_quantiles": {
                str(p): float(q) for p, q in zip(
                    PROBABILITIES, np.quantile(displacement, PROBABILITIES), strict=True)
            },
        }
    common = int(np.intersect1d(shortlists["equal"], shortlists["weighted"]).size)
    return {
        "pool": {"tracks": len(names), "shortlist_size": TOP_K},
        "full_top50_mean_score": full_top_mean,
        "metrics": metrics,
        "equal_vs_weighted_top50": {
            "overlap": common,
            "overlap_fraction": common / TOP_K,
            "equal_only": TOP_K - common,
            "weighted_only": TOP_K - common,
            "jaccard": common / (2 * TOP_K - common),
        },
        "equal_weight_triples": equal_triples,
        "rules": {
            "scores": "full: mean of 15; equal: mean of same 3 representatives; "
                      "weighted: their existing Voronoi weights, exact thirds reuse equal",
            "ranking": "exactly 50; score descending then filename ascending; exact ties only",
            "regret": "mean full score on full top50 minus mean full score on method top50; "
                      "both means summed in full-rank order",
            "boundary_gap": "method's own score at rank 50 minus its own score at rank 51",
            "rank_displacement": "abs(full rank of track - method rank of track), "
                                 "over method top50; both ranks are one-based over the full pool",
            "relative_overlap": "equal vs weighted intersection / 50; "
                                "Jaccard is intersection / union; separate from fidelity to full",
            "quantiles": "NumPy default linear interpolation",
            "labels": "loader routing only; not used for scoring or fidelity",
        },
    }


def synthetic_checks():
    """Check exact boundaries, rank displacement and the missed/extra regret identity."""
    n = 60
    names = np.array([f"synthetic-{i:02d}.mp3" for i in range(n)])
    labels = np.zeros(n, dtype=bool)
    representatives = np.tile([0, 5, 10], (n, 1))
    thirds = np.full((n, 3), 1 / 3)

    def fixture(full, equal):
        # Multiples of four give exact integer window scores in these fixtures.
        windows = np.repeat(((5 * full - equal) / 4)[:, None], 15, axis=1)
        windows[:, [0, 5, 10]] = equal[:, None]
        return windows

    def oracle(check_names, windows, reps, weights):
        report = aggregate_report(check_names, labels, windows, reps, weights)
        estimates, _ = _method_scores(windows, reps, weights)
        full = estimates["full"]
        reference = sorted(range(n), key=lambda i: (-float(full[i]), str(check_names[i])))
        ranks = {track: rank for rank, track in enumerate(reference, 1)}
        full_top = set(reference[:TOP_K])
        tops = {}
        for method, estimate in estimates.items():
            ordered = sorted(range(n), key=lambda i: (
                -float(estimate[i]), str(check_names[i])))
            tops[method] = set(ordered[:TOP_K])
            missed, extra = full_top - tops[method], tops[method] - full_top
            metric = report["metrics"][method]
            assert metric["top50_overlap_full"] == len(full_top & tops[method])
            assert metric["top50_missed_full"] == len(missed) == len(extra)
            assert metric["top50_overlap_full_fraction"] == 1 - len(missed) / TOP_K
            identity = (sum(float(full[i]) for i in sorted(missed))
                        - sum(float(full[i]) for i in sorted(extra))) / TOP_K
            np.testing.assert_allclose(metric["top50_regret"], identity, rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                metric["top50_regret"], report["full_top50_mean_score"]
                - metric["mean_full_score_on_top50"], rtol=0, atol=0)
            assert metric["boundary_score_gap_50_51"] == (
                estimate[ordered[49]] - estimate[ordered[50]])
            shifts = [abs(ranks[i] - rank) for rank, i in enumerate(ordered[:TOP_K], 1)]
            np.testing.assert_array_equal(
                list(metric["top50_abs_rank_displacement_quantiles"].values()),
                np.quantile(shifts, PROBABILITIES))
        pair = report["equal_vs_weighted_top50"]
        common = len(tops["equal"] & tops["weighted"])
        assert pair == {"overlap": common, "overlap_fraction": common / TOP_K,
                        "equal_only": TOP_K - common, "weighted_only": TOP_K - common,
                        "jaccard": common / len(tops["equal"] | tops["weighted"])}
        assert "synthetic-" not in json.dumps(report, allow_nan=False)
        return report

    # All ties, reversed input: names, not input row order, choose the boundary.
    zeros = np.zeros((n, 15))
    np.testing.assert_array_equal(_order(names[::-1], np.zeros(n)), np.arange(n)[::-1])
    tied = oracle(names[::-1], zeros, representatives, thirds)
    assert all(m["top50_overlap_full"] == TOP_K and m["top50_regret"] == 0
               and m["boundary_score_gap_50_51"] == 0
               and not any(m["top50_abs_rank_displacement_quantiles"].values())
               for m in tied["metrics"].values())

    # Full ranks 50 and 51 tie. Changing membership can still have zero regret.
    full = np.arange(n, 0, -1, dtype=np.float64) * 4
    full[50] = full[49]
    equal = full.copy()
    equal[49] -= 4
    windows = fixture(full, equal)
    tied = oracle(names, windows, representatives, thirds)
    for method in ("equal", "weighted"):
        metric = tied["metrics"][method]
        assert metric["top50_overlap_full"] == 49 and metric["top50_missed_full"] == 1
        assert metric["top50_regret"] == 0 and metric["boundary_score_gap_50_51"] == 4
        assert metric["top50_abs_rank_displacement_quantiles"]["1"] == 1
    assert tied["metrics"]["full"]["boundary_score_gap_50_51"] == 0
    assert aggregate_report(names[::-1], labels, windows[::-1], representatives[::-1],
                            thirds[::-1]) == tied

    # A genuinely worse replacement costs (44 - 40) / 50 in full-score units.
    full = np.arange(n, 0, -1, dtype=np.float64) * 4
    equal = full.copy()
    equal[49] -= 8
    worse = oracle(names, fixture(full, equal), representatives, thirds)
    np.testing.assert_allclose(worse["metrics"]["equal"]["top50_regret"], .08,
                               rtol=0, atol=1e-12)
    assert worse["metrics"]["full"]["boundary_score_gap_50_51"] == 4

    # Same membership, reversed internal order: zero regret but nonzero displacement.
    equal = full.copy()
    equal[:TOP_K] = equal[:TOP_K][::-1]
    reordered = oracle(names, fixture(full, equal), representatives, thirds)
    assert reordered["metrics"]["equal"]["top50_regret"] == 0
    assert reordered["metrics"]["equal"]["top50_abs_rank_displacement_quantiles"]["1"] == 49

    # Exact thirds must reuse mean arithmetic, not a multiply/sum approximation.
    decimal_windows = np.full((n, 15), .1)
    decimal, count = _method_scores(decimal_windows, representatives, thirds)
    np.testing.assert_array_equal(decimal["equal"], decimal["weighted"])
    assert count == n
    near_thirds = thirds.copy()
    near_thirds[0, 0] = np.nextafter(1 / 3, 1.)
    near_thirds[0, 2] = np.nextafter(1 / 3, 0.)
    assert _method_scores(decimal_windows, representatives, near_thirds)[1] == n - 1

    # Nonuniform weights, differing phases, mixed signs and multiple replacements.
    rng = np.random.default_rng(20261201)
    windows = rng.normal(size=(n, 15))
    reps = rng.integers(0, 5, size=(n, 1)) + [0, 5, 10]
    weights = np.tile(np.array([9, 5, 1]) / 15, (n, 1))
    weights[::7] = 1 / 3
    random_report = oracle(names, windows, reps, weights)
    assert random_report["equal_vs_weighted_top50"]["overlap"] < TOP_K
    permutation = rng.permutation(n)
    assert aggregate_report(names[permutation], labels, windows[permutation],
                            reps[permutation], weights[permutation]) == random_report
    # Labels are routing metadata, and need not contain both classes here.
    assert aggregate_report(names, ~labels, windows, reps, weights) == random_report

    # Reject a missing 51st row, duplicate names, and malformed numerical inputs.
    invalid = []
    base = [names, labels, windows, reps, weights]
    invalid.append([x[:50] for x in base])
    duplicate = names.copy()
    duplicate[1] = duplicate[0]
    bad_scores = windows.copy()
    bad_scores[0, 0] = np.nan
    bad_reps = reps.copy()
    bad_reps[0, 1] = bad_reps[0, 0]
    bad_weights = weights.copy()
    bad_weights[0] = [-1, 1, 1]
    for index, replacement in ((0, duplicate), (1, np.full(n, 2)), (2, bad_scores),
                                (3, bad_reps), (4, bad_weights)):
        case = base.copy()
        case[index] = replacement
        invalid.append(case)
    for case in invalid:
        try:
            aggregate_report(*case)
        except ValueError:
            continue
        raise AssertionError("invalid synthetic input was accepted")
    return {"synthetic_checks": "passed"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="synthetic checks; no real data")
    args = parser.parse_args(argv)
    try:
        with np.errstate(over="raise", invalid="raise"):
            if args.self_test:
                report = synthetic_checks()
            else:
                # Preserve the existing archive, cache routing, phase selector and weights.
                from check_phase_voronoi_weights import load_outside_inputs

                report = aggregate_report(*load_outside_inputs())
            output = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    except (OSError, KeyError, ValueError, AssertionError, ImportError, ArithmeticError):
        # Upstream errors may contain private paths or arrays. Do not echo them.
        parser.exit(1, "Unable to evaluate: check inputs, dependencies, shapes or synthetic checks.\n")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
