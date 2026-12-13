"""Fixed recent-seed audio replay diagnostic; anonymous aggregates only."""
from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

import audit_replay_audio_rank_20261214 as prior


MODEL_DIR = Path("F:/CloudMusic/models_archive/knn_preference/20261030_128k_liked_files_v1")
MODEL_DIGESTS = {
    "songs.json": "0fb36157e8ca51ccf28ec4170ad71a6a75f58b6b4f11dc0ac6aaa83c68c15c1b",
    "model.npz": "3534ba072fb9567ec3d0b67e6a47a95447a207def31acf269be502558f6d6bc8",
}
METHODS = ("A", "B", "C", "D")
Error = prior.audit.AuditError


def map_audio(ids, songs, vectors, groups):
    """Map exact signal IDs to same-row stored vectors/groups, never metadata."""
    vectors = np.asarray(vectors, dtype=np.float64)
    groups = np.asarray(groups)
    if (not isinstance(songs, list) or vectors.ndim != 2 or vectors.shape[1] < 1
            or vectors.shape[0] != len(songs) or groups.shape != (len(songs),)
            or groups.dtype.kind not in "iu"):
        raise Error("model row alignment invalid")
    mapping = {}
    for i, row in enumerate(songs):
        signals = row.get("behavior", {}).get("signal_ids", [])
        if not isinstance(signals, list) or any(not isinstance(s, str) or not s for s in signals):
            raise Error("model signal structure invalid")
        relevant = set(signals) & set(ids)
        if relevant and (len(signals) != 1 or next(iter(relevant)) in mapping):
            raise Error("ambiguous frozen ID mapping")
        if relevant:
            mapping[signals[0]] = i
    if set(mapping) != set(ids):
        raise Error("incomplete frozen audio coverage")
    indices = [mapping[sid] for sid in ids]
    selected = vectors[indices]
    norms = np.linalg.norm(selected, axis=1)
    if not np.isfinite(selected).all() or not np.isfinite(norms).all() or (norms <= 0).any():
        raise Error("invalid frozen vectors")
    return selected / norms[:, None], groups[indices]


def score_candidates(ids, vectors, groups, seeds, daily):
    """No endpoint access: normalized audio plus frozen daily-count score only."""
    seed_mask = np.array([sid in seeds for sid in ids])
    candidates = [sid for sid in ids if sid not in seeds]
    if not seeds or not candidates or not set(seeds) <= set(ids):
        raise Error("invalid seed partition")
    cosine = vectors @ vectors.T
    scores = {m: {} for m in METHODS}
    seed_sizes, background_sizes, excluded_seeds, excluded_background = [], [], [], []
    for i, sid in enumerate(ids):
        if seed_mask[i]:
            continue
        keep = groups != groups[i]
        seed_keep = keep & seed_mask
        ns, nb = int(seed_keep.sum()), int(keep.sum())
        if not ns or not nb:
            raise Error("empty recording-excluded reference")
        a = float(cosine[i, seed_keep].mean())
        scores["A"][sid] = a
        scores["B"][sid] = a - float(cosine[i, keep].mean())
        scores["C"][sid] = float(daily[sid])
        seed_sizes.append(ns)
        background_sizes.append(nb)
        excluded_seeds.append(int((seed_mask & ~keep).sum()))
        excluded_background.append(int((~keep).sum()))
    ranks = [rankdata([scores[m][s] for s in candidates], method="average") for m in ("B", "C")]
    scores["D"] = {s: float(ranks[0][i] + ranks[1][i]) for i, s in enumerate(candidates)}
    if any(not np.isfinite(list(scores[m].values())).all() for m in METHODS):
        raise Error("nonfinite score")
    coverage = {
        "frozen_songs": len(ids), "mapped_audio_songs": len(ids),
        "seed_songs": len(seeds), "candidate_songs": len(candidates),
        "scored_candidates": len(scores["A"]),
        "candidate_seed_reference_min_max": [min(seed_sizes), max(seed_sizes)],
        "candidate_background_reference_min_max": [min(background_sizes), max(background_sizes)],
        "candidates_with_excluded_seeds": sum(n > 0 for n in excluded_seeds),
        "excluded_seed_pairs": sum(excluded_seeds),
        "excluded_background_pairs_including_self": sum(excluded_background),
        "excluded_background_pairs_beyond_self": sum(excluded_background) - len(candidates),
    }
    return candidates, scores, coverage


def metrics(candidates, scores, bands, increments):
    def cell(subset):
        positive = [s for s in subset if increments[s] > 0]
        unchanged = [s for s in subset if increments[s] == 0]
        return {"growth": len(positive), "unchanged": len(unchanged),
                "pairs": len(positive) * len(unchanged),
                "auc": {m: prior.matched._auc([scores[m][s] for s in positive],
                                              [scores[m][s] for s in unchanged]) for m in METHODS}}
    cells = [{"band": b + 1, **cell([s for s in candidates if bands[s] == b])} for b in range(4)]
    pairs = sum(c["pairs"] for c in cells)
    top = {}
    for m in METHODS:
        chosen = sorted(candidates, key=lambda s: (-scores[m][s], s))[:50]
        top[m] = {"selected": len(chosen), "growth_hits": sum(increments[s] > 0 for s in chosen),
                  "increment_sum": sum(increments[s] for s in chosen)}
    return {"global": cell(candidates), "bands": cells,
            "within_band": {"pairs": pairs, "auc": {
                m: sum(c["pairs"] * c["auc"][m] for c in cells if c["pairs"]) / pairs
                if pairs else None for m in METHODS}},
            "candidate_increment_sum": sum(increments[s] for s in candidates), "top50": top}


def evaluate(raws, model_raws):
    # Reuse every original digest, cohort, timestamp, monotonicity and band check.
    validated = prior.evaluate(raws)
    model_sha = {name: prior.audit._verify_digest(model_raws[name], digest, "model")
                 for name, digest in MODEL_DIGESTS.items()}
    _, frozen, frozen_scores = prior.audit.forecast_audit._forecast(prior.audit._json(raws[0]))
    ids = sorted(frozen)
    counts = [prior.audit._counts(prior.audit._json(raw), frozen, label)[0]
              for raw, label in zip(raws[1:], ("baseline", "checkpoint", "endpoint"), strict=True)]
    seeds = {s for s in ids if counts[1][s] > counts[0][s]}
    if len(ids) != 360 or len(seeds) != 37 or len(ids) - len(seeds) != 323:
        raise Error("frozen partition mismatch")
    songs = prior.audit._json(model_raws["songs.json"])
    with np.load(BytesIO(model_raws["model.npz"]), allow_pickle=False) as data:
        vectors, groups = map_audio(ids, songs, data["vectors"], data["recording_groups"])
    candidates, scores, coverage = score_candidates(ids, vectors, groups, seeds,
                                                   frozen_scores["count_per_day"])
    _, bands, sizes = prior.matched._bands(frozen, frozen_scores)
    increments = {s: counts[2][s] - counts[1][s] for s in candidates}
    return {"schema": "recent-seed-audio-20261214-v1",
            "stage": "exploratory_interim_not_dec31_endpoint",
            "sha256": validated["sha256"], "model_sha256": model_sha,
            "coverage": coverage, "frozen_band_sizes": sizes,
            "evaluation": metrics(candidates, scores, bands, increments)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        report = evaluate([prior.audit._read(p) for p in prior.DEFAULT_PATHS],
                          {name: prior.audit._read(MODEL_DIR / name) for name in MODEL_DIGESTS})
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    except Exception:
        parser.exit(2, "Aggregate evaluation failed; private details suppressed.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
