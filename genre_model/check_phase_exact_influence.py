"""Aggregate exact outside-diffusion AUC influence on a fixed assignment pool.

Only main() loads local inputs. Imports, --help, and synthetic tests do not
read scores, embeddings, labels, or track identities from private files.
"""

import argparse
from fractions import Fraction
import json
from math import comb

import numpy as np


def _validate_inputs(scores, phase, labels):
    scores = np.asarray(scores, dtype=np.float64)
    phase = np.asarray(phase)
    labels = np.asarray(labels)
    if scores.ndim != 2 or not scores.shape[1]:
        raise ValueError("scores must be a nonempty N by K phase-score matrix")
    n, k = scores.shape
    if phase.shape != (n,) or labels.shape != (n,):
        raise ValueError("phase and labels must have one entry per score row")
    if not np.isfinite(scores).all():
        raise ValueError("phase scores must be finite")
    if not np.issubdtype(phase.dtype, np.integer):
        raise ValueError("phase must contain integer indices")
    if np.any(phase < 0) or np.any(phase >= k):
        raise ValueError("phase indices must be in the phase-score column range")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("labels must be boolean or binary")
    labels = labels.astype(bool)
    if not labels.any() or labels.all():
        raise ValueError("AUC requires both positives and unlabeled comparators")
    return scores, phase.astype(np.intp), labels


def positive_auc_terms(scores, phase, labels):
    """Return internal observed and exact-null terms for positive endpoints.

    A term averages comparisons against all original unlabeled rows; ties
    receive 1/2. Under the null, the entire observed phase vector is uniformly
    permuted across ALL original rows. These internal arrays are never printed.
    Fractions preserve exact ties, cancellations, and difference signs.
    """
    scores, phase, labels = _validate_inputs(scores, phase, labels)
    n, k = scores.shape
    positive = scores[labels]
    unlabeled = scores[~labels]
    npos, nunlabeled = len(positive), len(unlabeled)
    selected = scores[np.arange(n), phase]
    observed_twice = (
        2 * (selected[labels, None] > selected[None, ~labels]).sum(axis=1)
        + (selected[labels, None] == selected[None, ~labels]).sum(axis=1)
    )
    counts = np.bincount(phase, minlength=k).tolist()
    # Python integer accumulation avoids overflow of the weighted win counts.
    expected_twice = [0] * npos
    for a in range(k):
        for b in range(k):
            weight = counts[a] * (counts[b] - int(a == b))
            if not weight:
                continue
            twice = (
                2 * (positive[:, a, None] > unlabeled[None, :, b]).sum(axis=1)
                + (positive[:, a, None] == unlabeled[None, :, b]).sum(axis=1)
            )
            for i, value in enumerate(twice.tolist()):
                expected_twice[i] += weight * value
    observed = tuple(Fraction(int(value), 2 * nunlabeled) for value in observed_twice)
    expected = tuple(
        Fraction(value, 2 * nunlabeled * n * (n - 1)) for value in expected_twice
    )
    return observed, expected


def endpoint_average_range(terms, deleted):
    """Sharp mean range after dropping endpoints only; never rebuild a null."""
    if type(deleted) is not int or deleted < 0:
        raise ValueError("deleted must be a nonnegative integer")
    if deleted >= len(terms):
        return None
    ordered = sorted(terms)
    total = sum(terms, Fraction(0))
    if not deleted:
        return [total / len(terms)] * 2
    remaining = len(terms) - deleted
    return [
        (total - sum(ordered[-deleted:], Fraction(0))) / remaining,
        (total - sum(ordered[:deleted], Fraction(0))) / remaining,
    ]


def aggregate_report(scores, phase, labels):
    """Return aggregate statistics only, without identities or endpoint arrays."""
    scores, phase, labels = _validate_inputs(scores, phase, labels)
    observed, expected = positive_auc_terms(scores, phase, labels)
    difference = tuple(a - b for a, b in zip(observed, expected, strict=True))
    npos = len(difference)
    values = np.array([float(value) for value in difference])
    probabilities = (0, .025, .25, .5, .75, .975, 1)
    quantiles = np.quantile(values, probabilities)
    deletion = []
    for deleted in (1, 2):
        ranges = {}
        for name, terms in (("observed_auc", observed),
                            ("exact_expected_auc", expected),
                            ("observed_minus_expected_auc", difference)):
            limits = endpoint_average_range(terms, deleted)
            ranges[name] = None if limits is None else [float(x) for x in limits]
        deletion.append({
            "deleted_positive_endpoints": deleted,
            "remaining_positive_endpoints": max(npos - deleted, 0),
            "subsets": comb(npos, deleted) if deleted <= npos else 0,
            "status": "defined" if deleted < npos else "undefined_no_positive_endpoint",
            "ranges": ranges,
        })
    return {
        "pool": {
            "tracks": len(scores),
            "positive_endpoints": npos,
            "unlabeled_comparators": int((~labels).sum()),
            "phase_counts": np.bincount(
                phase, minlength=scores.shape[1]
            ).tolist(),
        },
        "null": "uniform permutations of the observed phase vector over the full pool",
        "observed_auc": float(sum(observed, Fraction(0)) / npos),
        "exact_expected_auc": float(sum(expected, Fraction(0)) / npos),
        "observed_minus_expected_auc": float(sum(difference, Fraction(0)) / npos),
        "positive_endpoint_difference_distribution": {
            "definition": "observed positive-vs-unlabeled term minus exact null term",
            "count": npos,
            "mean": float(sum(difference, Fraction(0)) / npos),
            "population_std": float(values.std()),
            "quantiles": {
                str(p): float(q) for p, q in zip(probabilities, quantiles, strict=True)
            },
            "sign_counts": {
                "positive": sum(value > 0 for value in difference),
                "negative": sum(value < 0 for value in difference),
                "zero": sum(value == 0 for value in difference),
            },
        },
        "endpoint_average_after_deletion": deletion,
        "deletion_scope": (
            "Drop positives from the endpoint average only. Keep all original rows, "
            "phase counts, N*(N-1) joint denominator, and unlabeled comparators. "
            "Each metric's range is optimized separately over endpoint subsets."
        ),
    }


def load_outside_inputs():
    """Reuse the original outside diffusion inputs and exact audio phase rule."""
    # Lazy import keeps synthetic validation independent of the private layout
    # and of the legacy loader's optional audio/model dependencies.
    from check_audio_phase_selection import OUT, outside_windows, select_audio_phase

    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz", allow_pickle=False) as data:
        names = data["files"]
        labels = data["new_like"]
        windows = data["diffusion"].astype(np.float64)
    if windows.shape != (len(names), 15):
        raise ValueError("outside diffusion scores must have fifteen windows per row")
    phase = np.array([
        select_audio_phase(x)[0] for x in outside_windows(names, labels)
    ], dtype=np.intp)
    scores = np.column_stack([windows[:, j::5].mean(axis=1) for j in range(5)])
    return scores, phase, labels


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    # No file is written, and neither identities nor internal endpoint terms
    # are included in the serialized report.
    try:
        report = aggregate_report(*load_outside_inputs())
    except (OSError, KeyError, ValueError, AssertionError, ImportError):
        # Legacy loader exceptions can include private filenames or arrays.
        parser.exit(1, "Unable to evaluate: check local inputs, dependencies, and shapes.\n")
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
