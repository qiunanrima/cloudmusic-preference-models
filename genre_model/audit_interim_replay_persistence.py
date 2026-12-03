"""Aggregate-only descriptive persistence across two fixed replay-count intervals.

Only the four explicitly supplied local files are read. No client, collection,
model fitting, ranking, or future prediction is invoked.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hmac
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

import audit_interim_replay_forecast as audit


SCHEMA = "interim-replay-persistence-v1"
NOVEMBER_SHA256 = "12ecdbfb73a9642b4eae877ad259b0c3bce4008713a9259c054922a62702ce00"
CHECKPOINT_SHA256 = "ea084fc44da1fe3067a08da5aa8b4835ea400f7215489c076d4831c515b0f189"
PUBLISHED_DIGESTS = (
    audit.FORECAST_SHA256, NOVEMBER_SHA256, audit.BASELINE_SHA256, CHECKPOINT_SHA256,
)
INPUT_LABELS = ("forecast", "november", "baseline", "checkpoint")


def _snapshot(document: Any, frozen_ids: set[str], label: str,
              allow_extra: bool = False) -> tuple[dict, dict, datetime, dict]:
    if not isinstance(document, dict) or not isinstance(document.get("counts"), dict):
        raise audit.AuditError(f"invalid {label} count structure")
    records = document["counts"]
    if not allow_extra and set(records) - frozen_ids:
        raise audit.AuditError(f"unexpected {label} count records")
    updated = audit._timestamp(document.get("updatedAt"))
    counts: dict[str, int | None] = {}
    times: dict[str, datetime] = {}
    for sid in frozen_ids:
        row = records.get(sid, {})
        if not isinstance(row, dict):
            raise audit.AuditError(f"invalid {label} count record")
        count = row.get("playCount")
        if count is not None and (type(count) is not int or count < 0):
            raise audit.AuditError(f"invalid {label} play count")
        counts[sid] = count
        if row.get("observedAt") is not None:
            stamp = audit._timestamp(row["observedAt"])
            if stamp > updated:
                raise audit.AuditError(f"{label} row timestamp exceeds the snapshot")
            times[sid] = stamp
    quality = {
        "present_frozen_records": len(frozen_ids & set(records)),
        "missing_frozen_records": len(frozen_ids - set(records)),
        "missing_count_including_absent_record": sum(n is None for n in counts.values()),
        "known_observation_times": len(times),
        "missing_observation_times": len(frozen_ids) - len(times),
    }
    return counts, times, updated, quality


def _count_changes(before: dict, after: dict) -> dict[str, int]:
    deltas = [after[sid] - count for sid, count in before.items()
              if count is not None and after[sid] is not None]
    return {
        "comparable_songs": len(deltas),
        "missing_either_count": len(before) - len(deltas),
        "growth_songs": sum(delta > 0 for delta in deltas),
        "unchanged_songs": sum(delta == 0 for delta in deltas),
        "declined_songs": sum(delta < 0 for delta in deltas),
        "positive_increment_sum": sum(delta for delta in deltas if delta > 0),
        "decline_magnitude_sum": -sum(delta for delta in deltas if delta < 0),
        "net_increment_sum": sum(deltas),
    }


def _wilson(successes: int, total: int) -> tuple[float, float] | None:
    if not total:
        return None
    z = statistics.NormalDist().inv_cdf(0.975)
    rate = successes / total
    scale = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / scale
    half = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / scale
    return max(0.0, center - half), min(1.0, center + half)


def _rounded_interval(interval: tuple[float, float] | None) -> list[float] | None:
    return None if interval is None else [round(value, 8) for value in interval]


def _group(growth: int, unchanged: int) -> dict[str, Any]:
    total = growth + unchanged
    return {
        "songs": total,
        "later_growth_songs": growth,
        "later_growth_rate": round(growth / total, 8) if total else None,
        "later_growth_rate_wilson_95": _rounded_interval(_wilson(growth, total)),
    }


def _risk_difference(table: list[list[int]]) -> dict[str, Any]:
    (a, b), (c, d) = table
    result: dict[str, Any] = {
        "direction": "prior growth minus prior unchanged",
        "estimate": None,
        "newcombe_wilson_95": None,
    }
    if not a + b or not c + d:
        return result
    p, q = a / (a + b), c / (c + d)
    low_p, high_p = _wilson(a, a + b)
    low_q, high_q = _wilson(c, c + d)
    difference = p - q
    result["estimate"] = round(difference, 8)
    result["newcombe_wilson_95"] = _rounded_interval((
        max(-1.0, difference - math.hypot(p - low_p, high_q - q)),
        min(1.0, difference + math.hypot(high_p - p, q - low_q)),
    ))
    return result


def _time_window(times: dict[str, datetime]) -> dict[str, Any]:
    return {
        "known_song_timestamps": len(times),
        "earliest": audit._report_time(min(times.values())) if times else None,
        "latest": audit._report_time(max(times.values())) if times else None,
    }


def _intervals(before: dict, after: dict, valid: list[str]) -> dict[str, Any]:
    seconds = [(after[sid] - before[sid]).total_seconds()
               for sid in valid if sid in before and sid in after]
    if any(value <= 0 for value in seconds):
        raise audit.AuditError("per-song observation timestamps are out of order")
    return {
        "songs_with_measured_interval": len(seconds),
        "minimum_seconds": round(min(seconds), 3) if seconds else None,
        "median_seconds": round(statistics.median(seconds), 3) if seconds else None,
        "maximum_seconds": round(max(seconds), 3) if seconds else None,
    }


def _build_report_from_raw(forecast_raw: bytes, november_raw: bytes,
                           baseline_raw: bytes, checkpoint_raw: bytes,
                           expected_digests: tuple[str, str, str, str]) -> dict[str, Any]:
    raws = (forecast_raw, november_raw, baseline_raw, checkpoint_raw)
    digests = tuple(audit._sha256(raw) for raw in raws)
    # Verify every byte digest before decoding any input or interpreting counts.
    for actual, expected, label in zip(digests, expected_digests, INPUT_LABELS, strict=True):
        if not hmac.compare_digest(actual, expected):
            raise audit.AuditError(f"published {label} digest mismatch")
    forecast = audit._json(forecast_raw)
    frozen_start, frozen_ids, _ = audit._forecast(forecast)
    original, original_times, original_updated, original_quality = _snapshot(
        audit._json(november_raw), frozen_ids, "november", allow_extra=True)
    baseline, baseline_times, baseline_updated, baseline_quality = _snapshot(
        audit._json(baseline_raw), frozen_ids, "baseline")
    checkpoint, checkpoint_times, checkpoint_updated, checkpoint_quality = _snapshot(
        audit._json(checkpoint_raw), frozen_ids, "checkpoint")
    for sid, count, *_ in forecast["rows"]:
        if type(count) is not int or count < 0:
            raise audit.AuditError("invalid frozen November count")
        if original[sid] is not None and original[sid] != count:
            raise audit.AuditError("original November count differs from the frozen count")
    if (original_updated != frozen_start
            or not original_updated < baseline_updated < audit.OBSERVED_SINCE < checkpoint_updated):
        raise audit.AuditError("snapshot timestamps disagree or are out of order")
    if any(stamp <= original_updated for stamp in baseline_times.values()):
        raise audit.AuditError("baseline observation does not follow the November snapshot")

    table = [[0, 0], [0, 0]]
    reasons = dict.fromkeys((
        "missing_any_count", "prior_count_decline", "later_count_decline",
        "unknown_baseline_observation_time", "unknown_checkpoint_observation_time",
        "stale_checkpoint_observation",
    ), 0)
    valid: list[str] = []
    for sid in sorted(frozen_ids):
        prior = (None if original[sid] is None or baseline[sid] is None
                 else baseline[sid] - original[sid])
        later = (None if baseline[sid] is None or checkpoint[sid] is None
                 else checkpoint[sid] - baseline[sid])
        flags = {
            "missing_any_count": prior is None or later is None,
            "prior_count_decline": prior is not None and prior < 0,
            "later_count_decline": later is not None and later < 0,
            "unknown_baseline_observation_time": sid not in baseline_times,
            "unknown_checkpoint_observation_time": sid not in checkpoint_times,
            "stale_checkpoint_observation": (
                sid in checkpoint_times and checkpoint_times[sid] < audit.OBSERVED_SINCE),
        }
        for reason, present in flags.items():
            reasons[reason] += int(present)
        if any(flags.values()):
            continue
        valid.append(sid)
        table[0 if prior > 0 else 1][0 if later > 0 else 1] += 1

    return {
        "schema": SCHEMA,
        "analysis": "descriptive_two_interval_persistence_not_forecast",
        "evaluation_stage": "interim_not_december_31_endpoint",
        "checkpoint_index": 37,
        "sha256": dict(zip(INPUT_LABELS, digests, strict=True)),
        "frozen_songs": len(frozen_ids),
        "valid_songs": len(valid),
        "excluded_songs": len(frozen_ids) - len(valid),
        "exclusion_reasons_may_overlap": reasons,
        "snapshot_quality": {
            "november": original_quality, "baseline": baseline_quality,
            "checkpoint": checkpoint_quality,
        },
        "count_changes_before_time_and_decline_exclusions": {
            "november_to_dec1": _count_changes(original, baseline),
            "dec1_to_dec3": _count_changes(baseline, checkpoint),
        },
        "growth_definition": "strictly positive count difference; unchanged means exactly zero",
        "two_by_two": {
            "rows": ["prior_growth", "prior_unchanged"],
            "columns": ["later_growth", "later_unchanged"],
            "counts": table,
        },
        "subgroups": {
            "prior_growth": _group(*table[0]),
            "prior_unchanged": _group(*table[1]),
        },
        "risk_difference": _risk_difference(table),
        "uncertainty_limits": (
            "Unadjusted 95% Wilson rate and Newcombe-Wilson difference intervals assume "
            "independent Bernoulli songs; one account's songs and these adjacent periods "
            "may be dependent. These are descriptive reference intervals, not independent "
            "confirmation, causal effects, or future prediction intervals."
        ),
        "timestamps": {
            "timezone": "+08:00",
            "checkpoint_observed_since_inclusive": audit._report_time(audit.OBSERVED_SINCE),
            "november_snapshot_updated_at": audit._report_time(original_updated),
            "baseline_snapshot_updated_at": audit._report_time(baseline_updated),
            "checkpoint_snapshot_updated_at": audit._report_time(checkpoint_updated),
            "november_to_dec1_snapshot_interval_seconds": round(
                (baseline_updated - original_updated).total_seconds(), 3),
            "dec1_to_dec3_snapshot_interval_seconds": round(
                (checkpoint_updated - baseline_updated).total_seconds(), 3),
            "november_observation_window": _time_window(original_times),
            "baseline_observation_window": _time_window(baseline_times),
            "checkpoint_observation_window": _time_window(checkpoint_times),
            "valid_november_to_dec1_measured_intervals": _intervals(
                original_times, baseline_times, valid),
            "valid_dec1_to_dec3_measured_intervals": _intervals(
                baseline_times, checkpoint_times, valid),
            "november_limit": (
                "November updatedAt is file-level metadata, not a substitute for missing "
                "per-song observedAt. Unequal periods and batch timing prevent exact "
                "November exposure durations or per-day persistence comparisons; "
                "cumulative snapshots do not reveal individual playback times."
            ),
        },
        "interpretation": (
            "Retrospective description of the same frozen 360 songs and one interim "
            "checkpoint; no tuning, ranking changes, client calls, or future extrapolation."
        ),
    }


def build_report(forecast_path: str | Path, november_path: str | Path,
                 baseline_path: str | Path, checkpoint_path: str | Path) -> dict[str, Any]:
    """Read exactly four named local files and return anonymous aggregates only."""
    return _build_report_from_raw(
        audit._read(forecast_path), audit._read(november_path),
        audit._read(baseline_path), audit._read(checkpoint_path), PUBLISHED_DIGESTS,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", required=True, help="local frozen 360-song forecast JSON")
    parser.add_argument("--november", required=True, help="local original November count JSON")
    parser.add_argument("--baseline", required=True, help="local Dec. 1 supplementary baseline JSON")
    parser.add_argument("--checkpoint", required=True, help="local fixed Dec. 3 checkpoint_037 JSON")
    args = parser.parse_args(argv)
    try:
        report = build_report(args.forecast, args.november, args.baseline, args.checkpoint)
    except (audit.AuditError, OSError, OverflowError, RecursionError, ValueError, TypeError):
        parser.exit(2, "Replay persistence unavailable; verify local inputs and published digests.\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
