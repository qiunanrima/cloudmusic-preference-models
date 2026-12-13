"""Fixed multi-interest replay and future freeze; public aggregates only."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.stats import rankdata

import audit_recent_seed_audio_20261214 as base

METHODS = ("B", "C", "D", "M", "F")
ALL_METHODS = ("A",) + METHODS
PRIVATE_PATH = Path("F:/CloudMusic/ncm-playback-dl/tmp/multi_interest_20261214.private.json")
Error = base.Error


def ranked(candidates, scores, method):
    return sorted(candidates, key=lambda s: (-scores[method][s], s))


def fingerprint(candidates, scores):
    rows = [ranked(candidates, scores, m) for m in METHODS]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()


def score_candidates(ids, vectors, groups, seeds, daily):
    candidates, scores, coverage = base.score_candidates(ids, vectors, groups, seeds, daily)
    positions = {s: i for i, s in enumerate(ids)}
    cosine = vectors @ vectors.T
    sizes = Counter()
    scores["M"] = {}
    for sid in candidates:
        i = positions[sid]
        selected = [positions[s] for s in sorted(seeds) if groups[positions[s]] != groups[i]]
        if len(selected) < 3:
            raise Error("fewer than three eligible seeds")
        tree = linkage(vectors[selected], method="average", metric="cosine")
        labels = cut_tree(tree, n_clusters=3).ravel()
        clusters = [np.asarray(selected)[labels == k] for k in range(3)]
        if any(len(c) == 0 for c in clusters):
            raise Error("empty fixed cluster")
        sizes[tuple(sorted(len(c) for c in clusters))] += 1
        background = float(cosine[i, groups != groups[i]].mean())
        scores["M"][sid] = max(float(cosine[i, c].mean()) for c in clusters) - background
    ranks = [rankdata([scores[m][s] for s in candidates], method="average") for m in ("M", "C")]
    scores["F"] = {s: float(ranks[0][i] + ranks[1][i]) for i, s in enumerate(candidates)}
    if any(not np.isfinite(list(scores[m].values())).all() for m in ALL_METHODS):
        raise Error("nonfinite score")
    coverage["cluster_size_patterns"] = [{"sizes_ascending": list(k), "candidates": v}
                                          for k, v in sorted(sizes.items())]
    return candidates, scores, coverage


def ranking_summary(candidates, scores):
    top = {m: set(ranked(candidates, scores, m)[:50]) for m in METHODS}
    return {"ranking_sha256": fingerprint(candidates, scores),
            "top50_overlap": {f"{a}:{b}": len(top[a] & top[b])
                              for j, a in enumerate(METHODS) for b in METHODS[j + 1:]},
            "score_tie_excess": {m: len(candidates) - len(set(scores[m].values())) for m in METHODS}}


def metrics(candidates, scores, bands, increments):
    def cell(subset):
        pos = [s for s in subset if increments[s] > 0]
        flat = [s for s in subset if increments[s] == 0]
        auc = {m: base.prior.matched._auc([scores[m][s] for s in pos],
                                         [scores[m][s] for s in flat]) for m in ALL_METHODS}
        return {"growth": len(pos), "unchanged": len(flat), "pairs": len(pos) * len(flat),
                "auc": auc, "F_minus_D": auc["F"] - auc["D"] if pos and flat else None}
    cells = [{"band": b + 1, **cell([s for s in candidates if bands[s] == b])} for b in range(4)]
    pairs = sum(c["pairs"] for c in cells)
    weighted = {m: sum(c["pairs"] * c["auc"][m] for c in cells if c["pairs"]) / pairs
                if pairs else None for m in ALL_METHODS}
    return {"global": cell(candidates), "bands": cells,
            "within_band": {"pairs": pairs, "auc": weighted,
                            "F_minus_D": weighted["F"] - weighted["D"] if pairs else None},
            "candidate_increment_sum": sum(increments.values()),
            "top50": {m: {"selected": min(50, len(candidates)),
                          "growth_hits": sum(increments[s] > 0 for s in ranked(candidates, scores, m)[:50]),
                          "increment_sum": sum(increments[s] for s in ranked(candidates, scores, m)[:50])}
                      for m in ALL_METHODS}}


def evaluate(raws, model_raws):
    validated = base.prior.evaluate(raws)
    model_sha = {n: base.prior.audit._verify_digest(model_raws[n], d, "model")
                 for n, d in base.MODEL_DIGESTS.items()}
    _, frozen, frozen_scores = base.prior.audit.forecast_audit._forecast(base.prior.audit._json(raws[0]))
    ids = sorted(frozen)
    counts = [base.prior.audit._counts(base.prior.audit._json(r), frozen, label)[0]
              for r, label in zip(raws[1:], ("baseline", "checkpoint", "endpoint"), strict=True)]
    with np.load(BytesIO(model_raws["model.npz"]), allow_pickle=False) as data:
        vectors, groups = base.map_audio(ids, base.prior.audit._json(model_raws["songs.json"]),
                                        data["vectors"], data["recording_groups"])
    _, bands, band_sizes = base.prior.matched._bands(frozen, frozen_scores)
    report = {"schema": "multi-interest-20261214-v1", "stage": "exploratory_interim",
              "sha256": validated["sha256"], "model_sha256": model_sha,
              "frozen_band_sizes": band_sizes, "primary_comparison": "F-D global AUC"}
    future = None
    for label, left, right, expected in (("interim", 0, 1, (37, 323)), ("future", 1, 2, (202, 158))):
        seeds = {s for s in ids if counts[right][s] > counts[left][s]}
        if len(ids) != 360 or (len(seeds), len(ids) - len(seeds)) != expected:
            raise Error("frozen partition mismatch")
        candidates, scores, coverage = score_candidates(ids, vectors, groups, seeds, frozen_scores["count_per_day"])
        report[label] = {"coverage": coverage, **ranking_summary(candidates, scores)}
        if label == "interim":
            increments = {s: counts[2][s] - counts[1][s] for s in candidates}
            report[label]["evaluation"] = metrics(candidates, scores, bands, increments)
        else:
            report[label]["evaluation"] = None
            future = {"schema": report["schema"], "input_sha256": report["sha256"],
                      "model_sha256": model_sha, "methods": list(METHODS),
                      "ranking_sha256": report[label]["ranking_sha256"],
                      "primary_comparison": report["primary_comparison"],
                      "endpoint_not_before": "2026-12-31T00:00:00+08:00",
                      "candidates": [{"id": s, "scores": {m: scores[m][s] for m in METHODS}}
                                     for s in sorted(candidates)]}
    return report, future


def save_private(document, path=PRIVATE_PATH):
    """Exclusive creation; an existing artifact must match every byte."""
    raw = json.dumps(document, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    try:
        with path.open("xb") as stream:
            stream.write(raw)
        status = "created"
    except FileExistsError:
        if path.is_symlink() or not path.is_file() or path.read_bytes() != raw:
            raise Error("existing private freeze mismatch") from None
        status = "verified_existing"
    return {"status": status, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        report, future = evaluate([base.prior.audit._read(p) for p in base.prior.DEFAULT_PATHS],
                                  {n: base.prior.audit._read(base.MODEL_DIR / n) for n in base.MODEL_DIGESTS})
        report["private_freeze"] = save_private(future)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    except Exception:
        parser.exit(2, "Aggregate evaluation failed; private details suppressed.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
