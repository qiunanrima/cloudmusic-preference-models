"""Aggregate-only, fixed exploratory rank comparison on two disjoint intervals."""
from __future__ import annotations

import argparse
import json
import sys

from scipy.stats import rankdata

import audit_interim_replay_20261214 as audit
import audit_interim_replay_matched_auc as matched


METHODS = ("recent_add", "count_per_day", "diffusion_peak", "equal_rank_sum")
DIGESTS = (audit.PUBLISHED_DIGESTS["forecast"], audit.PUBLISHED_DIGESTS["baseline"],
           audit.PUBLISHED_DIGESTS["checkpoint"],
           "58414026a8707606eb2dcead739cf26f23e2ee73c401f6d48b9d241b1992acf9")
DEFAULT_PATHS = (
    "F:/CloudMusic/genre_model/outputs/replay_forecasts_from_november.json",
    "F:/CloudMusic/ncm-playback-dl/tmp/replay_counts_20261201.json",
    "F:/CloudMusic/ncm-playback-dl/tmp/replay_recovery_20261203_0750/checkpoint_037.private.json",
    "F:/CloudMusic/ncm-playback-dl/tmp/replay_counts_20261214.private.json",
)


def add_combination(ids, scores):
    """Average ascending ranks on the entire frozen cohort; no outcome access."""
    ordered = sorted(ids)
    ranks = [rankdata([scores[m][sid] for sid in ordered], method="average")
             for m in ("count_per_day", "diffusion_peak")]
    return {**scores, "equal_rank_sum": {
        sid: float(ranks[0][i] + ranks[1][i]) for i, sid in enumerate(ordered)}}


def period_report(ids, scores, bands, before, after):
    positive = [sid for sid in sorted(ids) if after[sid] > before[sid]]
    unchanged = [sid for sid in sorted(ids) if after[sid] == before[sid]]

    def cell(left, right):
        aucs = {m: matched._auc([scores[m][sid] for sid in left],
                                [scores[m][sid] for sid in right]) for m in METHODS}
        return {"growth": len(left), "unchanged": len(right),
                "pairs": len(left) * len(right), "auc": aucs,
                "combination_minus_daily": (
                    aucs["equal_rank_sum"] - aucs["count_per_day"]
                    if left and right else None)}

    cells = [{"band": b + 1, **cell([sid for sid in positive if bands[sid] == b],
                                   [sid for sid in unchanged if bands[sid] == b])}
             for b in range(4)]
    pairs = sum(c["pairs"] for c in cells)
    weighted = {m: (sum(c["pairs"] * c["auc"][m] for c in cells if c["pairs"])
                    / pairs if pairs else None) for m in METHODS}
    return {"global": cell(positive, unchanged), "bands": cells,
            "within_band": {"pairs": pairs, "auc": weighted,
                            "combination_minus_daily": (
                                weighted["equal_rank_sum"] - weighted["count_per_day"]
                                if pairs else None)}}


def evaluate(raws, expected=DIGESTS):
    if len(raws) != 4 or len(expected) != 4:
        raise audit.AuditError("four inputs required")
    digests = [audit._verify_digest(raw, sha, label)
               for raw, sha, label in zip(raws, expected,
                                         ("forecast", "baseline", "checkpoint", "endpoint"),
                                         strict=True)]
    start, ids, scores = audit.forecast_audit._forecast(audit._json(raws[0]))
    snapshots = [audit._counts(audit._json(raw), ids, label)
                 for raw, label in zip(raws[1:], ("baseline", "checkpoint", "endpoint"),
                                       strict=True)]
    if not start < snapshots[0][2] < snapshots[1][2] < snapshots[2][2]:
        raise audit.AuditError("snapshot order invalid")
    if any(set(times) != ids for _, times, _ in snapshots):
        raise audit.AuditError("complete row timestamps required")
    if (min(snapshots[1][1].values()) < audit.forecast_audit.OBSERVED_SINCE
            or min(snapshots[2][1].values()) < audit.ENDPOINT_OBSERVED_SINCE):
        raise audit.AuditError("stale observation")
    for left, right in zip(snapshots, snapshots[1:]):
        if any(left[1][sid] >= right[1][sid] or left[0][sid] > right[0][sid] for sid in ids):
            raise audit.AuditError("row time order or count decline")
    _, bands, sizes = matched._bands(ids, scores)
    scores = add_combination(ids, scores)
    return {"schema": "replay-audio-rank-20261214-v1", "sha256": digests,
            "stage": "descriptive_interim_not_dec31_endpoint", "valid_songs": len(ids),
            "frozen_band_sizes": sizes,
            "time_ranges_utc8": [{"earliest": audit._report_time(min(t.values())),
                                  "latest": audit._report_time(max(t.values())),
                                  "updated": audit._report_time(u)} for _, t, u in snapshots],
            "periods": {label: period_report(ids, scores, bands, left[0], right[0])
                        for label, left, right in zip(
                            ("dec1_to_dec3", "dec3_to_dec14"), snapshots, snapshots[1:])}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in zip(("forecast", "baseline", "checkpoint", "endpoint"), DEFAULT_PATHS):
        parser.add_argument("--" + name, default=default)
    args = parser.parse_args(argv)
    try:
        report = evaluate([audit._read(getattr(args, name))
                           for name in ("forecast", "baseline", "checkpoint", "endpoint")])
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    except Exception:
        parser.exit(2, "Aggregate evaluation failed; private details suppressed.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
