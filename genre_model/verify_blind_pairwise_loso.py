"""Independently recompute the blind pairwise LOSO aggregate from numeric input.

This verifier reads only the anonymized local NPZ and the public aggregate
report. It never opens feedback, source identities, or audio files.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import os
import warnings
import json
from pathlib import Path
import re
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 2026


def concordance(scores, pair_endpoints):
    preferred = scores[pair_endpoints[:, 0]]
    other = scores[pair_endpoints[:, 1]]
    return float(np.mean((preferred > other) + .5 * (preferred == other)))


def independent_recompute(npz_path):
    with np.load(npz_path, allow_pickle=False) as archive:
        song_group = np.asarray(archive["song_group"])
        clips = np.asarray(archive["clip_unit_vectors"])
        endpoints = np.asarray(archive["pair_endpoints"])
        baseline = np.asarray(archive["frozen_relative_diffusion_scores"])
    n = len(song_group)
    if (song_group.shape != (n,) or song_group.dtype.kind not in "iu"
            or endpoints.dtype.kind not in "iu" or clips.dtype.kind not in "fiu"
            or baseline.dtype.kind not in "fiu"
            or clips.ndim != 3 or clips.shape[:2] != (n, 3)
            or endpoints.ndim != 2 or endpoints.shape[1] != 3 or baseline.shape != (n, 3)
            or not len(endpoints) or not np.isfinite(clips).all()
            or not np.isfinite(baseline).all()):
        raise ValueError("invalid numeric input")
    if not np.allclose(np.linalg.norm(clips, axis=2), 1., rtol=0., atol=1e-5):
        raise ValueError("non-unit clip vector")
    if (endpoints[:, 0].min() < 0 or endpoints[:, 0].max() >= n
            or endpoints[:, 1:].min() < 0 or endpoints[:, 1:].max() > 2
            or (endpoints[:, 1] == endpoints[:, 2]).any()):
        raise ValueError("invalid pair endpoint")

    predictions = np.full((n, 3), np.nan, dtype=np.float64)
    groups = np.unique(song_group)
    with threadpool_limits(limits=1):
        for heldout in groups:
            training = endpoints[song_group[endpoints[:, 0]] != heldout]
            if not len(training):
                raise ValueError("empty training fold")
            raw = np.stack([clips[s, a] - clips[s, b] for s, a, b in training])
            source = song_group[training[:, 0]]
            ids, counts = np.unique(source, return_counts=True)
            per_song = dict(zip(ids.tolist(), counts.tolist()))
            base_weight = np.asarray([1. / (2 * per_song[group]) for group in source])
            design = np.concatenate((raw, -raw), axis=0)
            labels = np.concatenate((np.ones(len(raw)), np.zeros(len(raw))))
            weights = np.concatenate((base_weight, base_weight))
            for group in ids:
                if not np.isclose(weights[np.concatenate((source == group, source == group))].sum(), 1.):
                    raise ValueError("training source-song weights do not sum to one")
            classifier = LogisticRegression(C=1., fit_intercept=False, solver="lbfgs", max_iter=1000)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                classifier.fit(design, labels, sample_weight=weights)
            held = song_group == heldout
            predictions[held] = clips[held] @ classifier.coef_[0]
    if not np.isfinite(predictions).all():
        raise ValueError("missing held-out predictions")

    per_group = {}
    for song, group in enumerate(song_group):
        pairs = endpoints[endpoints[:, 0] == song, 1:]
        if not len(pairs):
            continue
        bucket = per_group.setdefault(int(group), [[], []])
        bucket[0].append(concordance(predictions[song], pairs))
        bucket[1].append(concordance(baseline[song], pairs))
    values = np.asarray([[np.mean(per_group[group][0]), np.mean(per_group[group][1])]
                         for group in sorted(per_group)])
    delta = values[:, 0] - values[:, 1]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty(BOOTSTRAP_REPLICATES)
    for start in range(0, BOOTSTRAP_REPLICATES, 256):
        stop = min(start + 256, BOOTSTRAP_REPLICATES)
        draws[start:stop] = delta[rng.integers(0, len(delta), (stop - start, len(delta)))].mean(axis=1)
    low, high = np.quantile(draws, [.025, .975])
    return {
        "songs": int(len(values)),
        "observations": int(n),
        "strict_directed_preference_pairs": int(len(endpoints)),
        "pairwise_loso_mean_per_song_concordance": float(values[:, 0].mean()),
        "relative_diffusion_mean_per_song_concordance": float(values[:, 1].mean()),
        "paired_difference": float(delta.mean()),
        "paired_difference_bootstrap_95_interval": [float(low), float(high)],
        "pairwise_wins": int(np.sum(delta > 0)),
        "exact_ties": int(np.sum(delta == 0)),
        "pairwise_losses": int(np.sum(delta < 0)),
    }


def verify_report(result, report_path):
    text = Path(report_path).read_text(encoding="utf-8")
    checks = {
        "Pairwise L2 logistic LOSO": result["pairwise_loso_mean_per_song_concordance"],
        "冻结 RelativeDiff 基线": result["relative_diffusion_mean_per_song_concordance"],
    }
    for label, value in checks.items():
        match = re.search(rf"\| {re.escape(label)} \| ([+-]?[0-9.]+)% \|", text)
        if not match or not np.isclose(float(match.group(1)) / 100., value, atol=5.1e-5, rtol=0.):
            raise ValueError("public aggregate report differs from independent recomputation")
    difference = result["paired_difference"]
    delta_match = re.search(r"配对差值（新模型−基线）：\*\*([+-]?[0-9.]+)%\*\*", text)
    if (not delta_match or not np.isclose(float(delta_match.group(1)) / 100., difference,
                                         atol=5.1e-5, rtol=0.)):
        raise ValueError("public paired difference differs from independent recomputation")
    if (f"**{result['songs']} 首**" not in text
            or f"{result['observations']} 个观测" not in text
            or f"{result['strict_directed_preference_pairs']} 个严格有向偏好对" not in text):
        raise ValueError("public coverage differs from independent recomputation")
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numeric_input", type=Path)
    parser.add_argument("public_report", type=Path)
    args = parser.parse_args(argv)
    try:
        with open(os.devnull, "w", encoding="utf-8") as silent, \
                redirect_stdout(silent), redirect_stderr(silent):
            result = independent_recompute(args.numeric_input)
            verify_report(result, args.public_report)
        result["independent_recomputation_matches_public_report"] = True
        print(json.dumps(result, allow_nan=False))
        return 0
    except Exception:
        print("error: numeric verification failed", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
