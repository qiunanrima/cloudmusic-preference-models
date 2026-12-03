"""Aggregate-only, descriptive within-recency matched AUC for the Dec. 3 replay."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import hmac
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

import audit_interim_replay_forecast as audit


CHECKPOINT_SHA256 = "ea084fc44da1fe3067a08da5aa8b4835ea400f7215489c076d4831c515b0f189"
RECENCY_METHOD = "recent_add"
COMPARISON_METHOD = "count_per_day"
BAND_COUNT = 4
BAND_EDGES = (0.25, 0.5, 0.75)


def _bands(frozen_ids: set[str], scores: dict[str, dict[str, float]]
           ) -> tuple[list[float], dict[str, int], list[int]]:
    """Assign ascending-score, right-closed empirical quartile bands without splitting ties."""
    ordered_ids = sorted(frozen_ids)
    values = np.asarray([scores[RECENCY_METHOD][sid] for sid in ordered_ids], dtype=np.float64)
    cuts = np.quantile(values, BAND_EDGES, method="linear")
    # side='left' makes each interval right-closed. Equal scores, including scores
    # on an edge, always receive the same band; IDs never break score ties.
    assigned = np.searchsorted(cuts, values, side="left")
    bands = {sid: int(band) for sid, band in zip(ordered_ids, assigned, strict=True)}
    sizes = [int(np.count_nonzero(assigned == band)) for band in range(BAND_COUNT)]
    return [float(cut) for cut in cuts], bands, sizes


def _auc(positive_scores: list[float], unchanged_scores: list[float]) -> float | None:
    if not positive_scores or not unchanged_scores:
        return None
    positive = np.asarray(positive_scores, dtype=np.float64)[:, None]
    unchanged = np.asarray(unchanged_scores, dtype=np.float64)[None, :]
    wins = np.count_nonzero(positive > unchanged)
    ties = np.count_nonzero(positive == unchanged)
    return float((wins + 0.5 * ties) / (positive.size * unchanged.size))


def _pair_cell(positives: list[dict[str, Any]], unchanged: list[dict[str, Any]],
               positive_band: int, unchanged_band: int) -> dict[str, Any]:
    left = [row for row in positives if row["band"] == positive_band]
    right = [row for row in unchanged if row["band"] == unchanged_band]
    pairs = len(left) * len(right)
    recency_auc = _auc([row[RECENCY_METHOD] for row in left],
                       [row[RECENCY_METHOD] for row in right])
    comparison_auc = _auc([row[COMPARISON_METHOD] for row in left],
                          [row[COMPARISON_METHOD] for row in right])
    return {
        "positive_band": positive_band + 1,
        "unchanged_band": unchanged_band + 1,
        "positive_ids": len(left),
        "unchanged_ids": len(right),
        "available_pairs": pairs,
        "recency_auc": audit._metric(recency_auc),
        "count_per_day_auc": audit._metric(comparison_auc),
        "_recency_auc_raw": recency_auc,
        "_count_per_day_auc_raw": comparison_auc,
        "count_per_day_minus_recency_auc": audit._metric(
            None if recency_auc is None or comparison_auc is None
            else comparison_auc - recency_auc),
    }


def _weighted_auc(cells: list[dict[str, Any]], field: str) -> float | None:
    available = [cell for cell in cells if cell["available_pairs"] and cell[field] is not None]
    total_pairs = sum(cell["available_pairs"] for cell in available)
    if not total_pairs:
        return None
    return sum(cell["available_pairs"] * cell[field] for cell in available) / total_pairs


def _build_report_from_raw(forecast_raw: bytes, baseline_raw: bytes, checkpoint_raw: bytes,
                           expected_forecast_sha256: str | None,
                           expected_baseline_sha256: str | None,
                           expected_checkpoint_sha256: str | None,
                           observed_since: datetime) -> dict[str, Any]:
    """Validate with the established interim audit, then return only aggregates."""
    checkpoint_sha = hashlib.sha256(checkpoint_raw).hexdigest()
    if (expected_checkpoint_sha256 is not None
            and not hmac.compare_digest(checkpoint_sha, expected_checkpoint_sha256)):
        raise audit.AuditError("published checkpoint digest mismatch")

    prior = audit._evaluate(
        forecast_raw, baseline_raw, checkpoint_raw,
        expected_forecast_sha256, expected_baseline_sha256, observed_since,
    )
    _, frozen_ids, scores = audit._forecast(audit._json(forecast_raw))
    baseline_doc = audit._json(baseline_raw)
    checkpoint_doc = audit._json(checkpoint_raw)
    baseline_counts, _ = audit._counts(baseline_doc, "baseline")
    checkpoint_counts, checkpoint_times = audit._counts(
        checkpoint_doc, "checkpoint", allow_missing=True)

    cuts, band_for_id, frozen_band_sizes = _bands(frozen_ids, scores)
    positives: list[dict[str, Any]] = []
    unchanged: list[dict[str, Any]] = []
    valid_band_sizes = [0] * BAND_COUNT
    for sid in frozen_ids:
        count = checkpoint_counts[sid]
        stamp = checkpoint_times.get(sid)
        if count is None or stamp is None or stamp < observed_since:
            continue
        delta = count - baseline_counts[sid]
        if delta < 0:
            continue
        record = {
            "band": band_for_id[sid],
            RECENCY_METHOD: scores[RECENCY_METHOD][sid],
            COMPARISON_METHOD: scores[COMPARISON_METHOD][sid],
        }
        valid_band_sizes[record["band"]] += 1
        (positives if delta > 0 else unchanged).append(record)

    cells = [
        _pair_cell(positives, unchanged, positive_band, unchanged_band)
        for positive_band in range(BAND_COUNT)
        for unchanged_band in range(BAND_COUNT)
    ]
    within_cells = [cell for cell in cells
                    if cell["positive_band"] == cell["unchanged_band"]]
    cross_cells = [cell for cell in cells
                   if cell["positive_band"] != cell["unchanged_band"]]
    within_pairs = sum(cell["available_pairs"] for cell in within_cells)
    cross_pairs = sum(cell["available_pairs"] for cell in cross_cells)
    all_pairs = within_pairs + cross_pairs

    band_reports = []
    for band in range(BAND_COUNT):
        cell = next(cell for cell in within_cells if cell["positive_band"] == band + 1)
        band_reports.append({
            "band": band + 1,
            "frozen_ids": frozen_band_sizes[band],
            "valid_ids": valid_band_sizes[band],
            "positive_ids": cell["positive_ids"],
            "unchanged_ids": cell["unchanged_ids"],
            "available_pairs": cell["available_pairs"],
            "recency_auc": cell["recency_auc"],
            "count_per_day_auc": cell["count_per_day_auc"],
            "count_per_day_minus_recency_auc": cell[
                "count_per_day_minus_recency_auc"],
        })

    decomposition = {
        "available_pairs": all_pairs,
        "within_band_pairs": within_pairs,
        "cross_band_pairs": cross_pairs,
        "within_band_recency_auc": audit._metric(
            _weighted_auc(within_cells, "_recency_auc_raw")),
        "within_band_count_per_day_auc": audit._metric(
            _weighted_auc(within_cells, "_count_per_day_auc_raw")),
        "cross_band_recency_auc": audit._metric(
            _weighted_auc(cross_cells, "_recency_auc_raw")),
        "cross_band_count_per_day_auc": audit._metric(
            _weighted_auc(cross_cells, "_count_per_day_auc_raw")),
        "overall_recency_auc": audit._metric(_weighted_auc(cells, "_recency_auc_raw")),
        "overall_count_per_day_auc": audit._metric(
            _weighted_auc(cells, "_count_per_day_auc_raw")),
    }
    if all_pairs != len(positives) * len(unchanged):
        raise audit.AuditError("matched pair decomposition is incomplete")

    return {
        "schema": "interim-replay-recency-matched-auc-v1",
        "evaluation_stage": prior["evaluation_stage"],
        "checkpoint_index": prior["checkpoint_index"],
        "forecast_sha256": prior["forecast_sha256"],
        "baseline_sha256": prior["baseline_sha256"],
        "checkpoint_sha256": checkpoint_sha,
        "valid_ids": prior["valid_ids"],
        "outcome_definition": "positive: increment > 0; unchanged: increment = 0",
        "banding": {
            "score": RECENCY_METHOD,
            "population": "all frozen forecast IDs",
            "quantile_method": "empirical linear interpolation (NumPy method=linear)",
            "quantile_cutoffs_ascending": [audit._metric(value) for value in cuts],
            "assignment": "four ascending-score right-closed bands; equal scores are never split; edge ties stay in the lower-score band; no ID tie-break",
            "frozen_band_sizes": frozen_band_sizes,
            "valid_band_sizes": valid_band_sizes,
        },
        "within_recency_bands": band_reports,
        "pair_weighted_decomposition": decomposition,
        "positive_band_by_unchanged_band": [
            {key: value for key, value in cell.items() if not key.startswith("_")}
            for cell in cells
        ],
        "prior_report_top50": {
            "overlap_counts": prior["preregistered_top50_overlap_counts"],
            "overlaps_match_preregistered": prior["preregistered_top50_overlaps_match"],
            "growth_hits_and_increment_sums": {
                method: {
                    "growth_hits": prior["forecasts"][method]["top50_growth_hits"],
                    "positive_increment_sum": prior["forecasts"][method][
                        "top50_positive_increment_sum"],
                }
                for method in audit.METHODS
            },
            "pairwise_hit_decomposition": prior["top50_pairwise_hit_decomposition"],
        },
        "interpretation": (
            "Descriptive matched discrimination on this interim snapshot only; no tuning, "
            "independent inference, or causal claim."
        ),
    }


def build_report(forecast_path: str | Path, baseline_path: str | Path,
                 checkpoint_path: str | Path) -> dict[str, Any]:
    """Read the three explicit local inputs and return anonymous aggregates only."""
    return _build_report_from_raw(
        audit._read(forecast_path), audit._read(baseline_path), audit._read(checkpoint_path),
        audit.FORECAST_SHA256, audit.BASELINE_SHA256, CHECKPOINT_SHA256,
        audit.OBSERVED_SINCE,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", required=True, help="local frozen replay forecast JSON")
    parser.add_argument("--baseline", required=True, help="local verified Dec. 1 baseline JSON")
    parser.add_argument("--checkpoint", required=True, help="local checkpoint_037 JSON")
    args = parser.parse_args(argv)
    try:
        report = build_report(args.forecast, args.baseline, args.checkpoint)
    except (audit.AuditError, OSError, OverflowError, RecursionError, ValueError, TypeError):
        parser.exit(2, "Matched interim AUC unavailable; verify local inputs and published digests.\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
