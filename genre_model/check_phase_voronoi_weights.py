"""Compare equal and audio-only Voronoi weights for the same phase representatives.

Only the default CLI loads local outside inputs; --self-test uses synthetic arrays.
Output is aggregate JSON only. No files are written.
"""

import argparse
import json

import numpy as np
from scipy.stats import rankdata


def voronoi_weights(x, representatives):
    """Assign all 15 windows globally; split exact cosine ties uniformly."""
    x = np.asarray(x, dtype=np.float64)
    representatives = np.asarray(representatives)
    if x.ndim != 2 or x.shape[0] != 15 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("expected fifteen finite embedding vectors")
    if (representatives.shape != (3,) or representatives.dtype.kind not in "iu"
            or np.any(representatives < 0) or np.any(representatives >= 15)
            or len(np.unique(representatives)) != 3):
        raise ValueError("expected three distinct representative indices")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.allclose(norms, 1, rtol=0, atol=1e-5):
        raise ValueError("embedding vectors must already be normalized")
    # Remove residual norm drift for cosine assignment, without changing phase selection.
    x = x / norms
    cosine = x @ x[representatives].T
    nearest = cosine == cosine.max(axis=1, keepdims=True)
    # Tie multiplicities are 1, 2 or 3. Integer sixths preserve equal triples exactly.
    mass = (nearest * (6 // nearest.sum(axis=1))[:, None]).sum(axis=0)
    return mass / 90


def ranksum_auc(labels, scores):
    """Positive-vs-unlabeled AUC, with average ranks (half credit for ties)."""
    positives = int(labels.sum())
    return float((rankdata(scores, method="average")[labels].sum()
                  - positives * (positives + 1) / 2)
                 / (positives * (len(labels) - positives)))


def aggregate_report(names, labels, scores, representatives, weights):
    """Keep identities, per-track scores and weight triples out of the report."""
    names, labels = np.asarray(names), np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    representatives = np.asarray(representatives)
    weights = np.asarray(weights, dtype=np.float64)
    n = len(names)
    if (names.shape != (n,) or names.dtype.kind not in "US"
            or len(np.unique(names)) != n or n < 50):
        raise ValueError("fixed top50 requires at least fifty unique track names")
    if labels.shape != (n,) or not np.isin(labels, (0, 1)).all():
        raise ValueError("expected one binary label per track")
    labels = labels.astype(bool)
    if not labels.any() or labels.all():
        raise ValueError("AUC requires positives and unlabeled comparators")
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
    selected = np.take_along_axis(scores, representatives, axis=1)
    full, equal = scores.mean(axis=1), selected.mean(axis=1)
    weighted = (selected * weights).sum(axis=1)
    equal_triples = (weights == 1 / 3).all(axis=1)
    # Canonical arithmetic prevents artificial score/rank changes for equal weights.
    weighted[equal_triples] = equal[equal_triples]
    full_top = np.lexsort((names, -full))[:50]
    metrics = {}
    for method, estimate in (("full", full), ("equal", equal), ("voronoi", weighted)):
        top = np.lexsort((names, -estimate))[:50]
        metrics[method] = {
            "mae_vs_full": float(np.abs(estimate - full).mean()),
            "auc_vs_unlabeled": ranksum_auc(labels, estimate),
            "top50_new_likes": int(labels[top].sum()),
            "top50_overlap_full": int(np.isin(top, full_top).sum()),
        }
    equal_error, weighted_error = np.abs(equal - full), np.abs(weighted - full)
    maximum = weights.max(axis=1)
    probabilities = (0, .1, .25, .5, .75, .9, 1)
    return {
        "pool": {"tracks": n, "new_likes": int(labels.sum()),
                 "unlabeled": int((~labels).sum())},
        "metrics": metrics,
        "voronoi_minus_equal_mae": float((weighted_error - equal_error).mean()),
        "per_song_absolute_error_vs_equal": {
            "improved": int((weighted_error < equal_error).sum()),
            "worse": int((weighted_error > equal_error).sum()),
            "equal": int((weighted_error == equal_error).sum()),
        },
        "max_weight_distribution": {
            "mean": float(maximum.mean()),
            "quantiles": {str(p): float(q) for p, q in zip(
                probabilities, np.quantile(maximum, probabilities), strict=True)},
        },
        "equal_weight_triples": int(equal_triples.sum()),
        "rules": {
            "representatives": "existing select_audio_phase: [p, p+5, p+10]",
            "assignment": "all 15 normalized vectors vs all 3 representatives; exact ties split",
            "auc": "rank-sum, higher scores first, tied scores receive half credit",
            "top50": "fixed pool, exactly 50, score descending then filename ascending",
            "error_comparison": "exact float64 comparisons; no tolerance",
        },
        "duplicate_vector_caveat": (
            "Duplicate windows retain their multiplicity. Identical representatives share "
            "tied mass, but identical embeddings need not have identical diffusion scores. "
            "Weights describe audio coverage, not diffusion-score accuracy."
        ),
    }


def load_outside_inputs():
    """Reuse the existing outside loader, archive and unmodified phase selector."""
    from check_audio_phase_selection import OUT, outside_windows, select_audio_phase

    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz", allow_pickle=False) as data:
        names, labels = data["files"], data["new_like"]
        scores = data["diffusion"].astype(np.float64)
    if scores.shape != (len(names), 15):
        raise ValueError("outside diffusion must have fifteen scores per track")
    representatives, weights = [], []
    for x in outside_windows(names, labels):
        phase, _ = select_audio_phase(x)
        selected = np.array([0, 5, 10]) + phase
        representatives.append(selected)
        weights.append(voronoi_weights(x, selected))
    return names, labels, scores, np.asarray(representatives), np.asarray(weights)


def synthetic_checks():
    """Hand-calculable global assignment, exact ties, duplicates and metric checks."""
    axes, reps = np.eye(3), np.array([0, 5, 10])
    x = axes[[0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 2, 1, 1, 1, 1]]
    np.testing.assert_array_equal(voronoi_weights(x, reps), np.array([9, 5, 1]) / 15)
    for vector, expected in (([1, 1, 0], np.array([7, 7, 1]) / 15),
                             ([1, 1, 1], np.full(3, 1 / 3)),
                             ([1, np.nextafter(1., 0.), 0], np.array([13, 1, 1]) / 15)):
        x = np.tile(vector / np.linalg.norm(vector), (15, 1))
        x[reps] = axes
        np.testing.assert_array_equal(voronoi_weights(x, reps), expected)
    x = np.tile(axes[0], (15, 1))
    np.testing.assert_array_equal(voronoi_weights(x, reps), np.full(3, 1 / 3))
    x[10] = axes[1]  # Two duplicate representatives split fourteen windows equally.
    np.testing.assert_array_equal(voronoi_weights(x, reps), np.array([7, 7, 1]) / 15)
    np.testing.assert_array_equal(voronoi_weights(x, reps[[2, 0, 1]]),
                                  np.array([1, 7, 7]) / 15)

    names = np.array([f"synthetic-{i:02d}" for i in range(60)])
    labels, scores = np.arange(60) < 10, np.zeros((60, 15))
    representatives = np.tile(reps, (60, 1))
    weights = np.tile(np.array([9, 5, 1]) / 15, (60, 1))
    report = aggregate_report(names[::-1], labels[::-1], scores, representatives, weights)
    assert all(m["top50_new_likes"] == 10 and m["auc_vs_unlabeled"] == .5
               for m in report["metrics"].values())
    assert report["max_weight_distribution"]["quantiles"]["1"] == .6
    scores[0, 0], scores[1, 10], scores[2] = 15, 15, .1
    weights[2] = 1 / 3
    report = aggregate_report(names, labels, scores, representatives, weights)
    assert report["per_song_absolute_error_vs_equal"] == {
        "improved": 1, "worse": 1, "equal": 58}
    assert report["equal_weight_triples"] == 1
    for estimate in (scores.mean(axis=1), np.arange(60) % 3,
                     np.where(labels, np.nextafter(1., 2.), 1.)):
        positive, unlabeled = estimate[labels, None], estimate[None, ~labels]
        expected = ((positive > unlabeled) + .5 * (positive == unlabeled)).mean()
        assert ranksum_auc(labels, estimate) == expected
    assert "synthetic-" not in json.dumps(report, allow_nan=False)
    return {"synthetic_checks": "passed"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="synthetic checks; no local data")
    args = parser.parse_args(argv)
    try:
        report = synthetic_checks() if args.self_test else aggregate_report(*load_outside_inputs())
    except (OSError, KeyError, ValueError, AssertionError, ImportError):
        # Legacy exceptions can contain private paths or arrays; never echo them.
        parser.exit(1, "Unable to evaluate: check inputs, dependencies, shapes or synthetic checks.\n")
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
