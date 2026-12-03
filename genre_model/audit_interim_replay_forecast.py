"""Aggregate-only, prespecified evaluation of the Dec. 3 replay interim."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


SCHEMA = "interim-replay-forecast-v1"
FORECAST_SHA256 = "0824345d7a94b0aab7fa63f865fe64d74ff5ce2b1ee8c4db58c064d9c655bbf9"
BASELINE_SHA256 = "2f1b6be09198e3edc8a6e8063136a7ab043b5e91f2423ea5f7a446c1f04ef1d2"
OBSERVED_SINCE = datetime.fromisoformat("2026-12-03T07:50:00+08:00")
REPORT_TIMEZONE = timezone(timedelta(hours=8))
METHODS = ("count", "recent_add", "count_per_day", "diffusion_peak")
METHOD_LABELS = {
    "count": "累计播放数",
    "recent_add": "最近入单优先",
    "count_per_day": "累计次数／入单天数",
    "diffusion_peak": "冻结扩散峰值",
}
EXPECTED_TOP50_OVERLAPS = {
    ("count", "recent_add"): 2,
    ("count", "count_per_day"): 15,
    ("count", "diffusion_peak"): 6,
    ("recent_add", "count_per_day"): 30,
    ("recent_add", "diffusion_peak"): 9,
    ("count_per_day", "diffusion_peak"): 6,
}
EXPECTED_IDS = 360
TOP_K = 50


class AuditError(ValueError):
    """Input validation error with a public-safe message."""


def _reject_constant(_value: str) -> None:
    raise AuditError("non-finite JSON number")


def _json(raw: bytes) -> Any:
    try:
        return json.loads(raw.decode("utf-8-sig"), parse_constant=_reject_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise AuditError("invalid local JSON") from None


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _timestamp(value: Any) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise AuditError("missing or invalid timestamp")
    try:
        result = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        raise AuditError("missing or invalid timestamp") from None
    if result.tzinfo is None or result.utcoffset() is None:
        raise AuditError("timestamp has no timezone")
    return result


def _report_time(value: datetime) -> str:
    return value.astimezone(REPORT_TIMEZONE).isoformat()


def _regular_file(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError):
        raise AuditError("local input is unavailable") from None
    if candidate.is_symlink() or not resolved.is_file():
        raise AuditError("local input must be a regular file")
    return resolved


def _read(path: str | Path) -> bytes:
    try:
        return _regular_file(path).read_bytes()
    except OSError:
        raise AuditError("local input is unavailable") from None


def _counts(document: Any, label: str, allow_missing: bool = False
            ) -> tuple[dict[str, int | None], dict[str, datetime]]:
    if not isinstance(document, dict) or not isinstance(document.get("counts"), dict):
        raise AuditError(f"invalid {label} count structure")
    counts: dict[str, int | None] = {}
    observed: dict[str, datetime] = {}
    for record_id, row in document["counts"].items():
        if not isinstance(record_id, str) or not isinstance(row, dict):
            raise AuditError(f"invalid {label} count record")
        count = row.get("playCount")
        if count is None and allow_missing:
            counts[record_id] = None
        elif type(count) is int and count >= 0:
            counts[record_id] = count
        else:
            raise AuditError(f"invalid {label} play count")
        if "observedAt" in row and row["observedAt"] is not None:
            observed[record_id] = _timestamp(row["observedAt"])
    return counts, observed


def _forecast(document: Any) -> tuple[datetime, set[str], dict[str, dict[str, float]]]:
    if (not isinstance(document, dict) or document.get("methods") != list(METHODS)
            or not isinstance(document.get("rows"), list)):
        raise AuditError("invalid frozen forecast structure")
    start = _timestamp(document.get("start"))
    record_ids: set[str] = set()
    scores: dict[str, dict[str, float]] = {method: {} for method in METHODS}
    for row in document["rows"]:
        if not isinstance(row, list) or len(row) != 5:
            raise AuditError("invalid frozen forecast row")
        record_id = row[0]
        if not isinstance(record_id, str) or not record_id or record_id in record_ids:
            raise AuditError("invalid frozen forecast identity or count")
        record_ids.add(record_id)
        for method, score in zip(METHODS, row[1:], strict=True):
            if (isinstance(score, bool) or not isinstance(score, (int, float))
                    or not math.isfinite(score)):
                raise AuditError("invalid frozen forecast score")
            scores[method][record_id] = float(score)
    if len(record_ids) != EXPECTED_IDS:
        raise AuditError("frozen forecast is not the exact 360-ID set")
    if [row[0] for row in document["rows"]] != sorted(record_ids):
        raise AuditError("frozen forecast IDs are not in canonical order")
    return start, record_ids, scores


def _metric(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), 8)


def _evaluate(forecast_raw: bytes, baseline_raw: bytes, endpoint_raw: bytes,
              expected_forecast_sha256: str | None,
              expected_baseline_sha256: str | None,
              observed_since: datetime) -> dict[str, Any]:
    forecast_sha = _sha256(forecast_raw)
    baseline_sha = _sha256(baseline_raw)
    if (expected_forecast_sha256 is not None
            and not hmac.compare_digest(forecast_sha, expected_forecast_sha256)):
        raise AuditError("published forecast digest mismatch")
    if (expected_baseline_sha256 is not None
            and not hmac.compare_digest(baseline_sha, expected_baseline_sha256)):
        raise AuditError("published baseline digest mismatch")

    frozen_start, frozen_ids, scores = _forecast(_json(forecast_raw))
    baseline_doc = _json(baseline_raw)
    endpoint_doc = _json(endpoint_raw)
    baseline_counts, baseline_rows = _counts(baseline_doc, "baseline")
    endpoint_counts, endpoint_rows = _counts(endpoint_doc, "checkpoint", allow_missing=True)
    if set(baseline_counts) != frozen_ids:
        raise AuditError("baseline does not match the frozen ID set")
    if set(endpoint_counts) != frozen_ids:
        raise AuditError("checkpoint does not match the frozen ID set")

    baseline_updated = _timestamp(baseline_doc.get("updatedAt"))
    endpoint_updated = _timestamp(endpoint_doc.get("updatedAt"))
    if not frozen_start < baseline_updated < endpoint_updated:
        raise AuditError("snapshot timestamps are out of order")
    if observed_since.tzinfo is None or observed_since.utcoffset() is None:
        raise AuditError("observation cutoff must include a timezone")
    if not baseline_updated < observed_since < endpoint_updated:
        raise AuditError("observation cutoff is outside the replay period")
    if any(stamp > baseline_updated for stamp in baseline_rows.values()):
        raise AuditError("baseline row timestamp exceeds the snapshot")
    if any(stamp > endpoint_updated for stamp in endpoint_rows.values()):
        raise AuditError("checkpoint row timestamp exceeds the snapshot")
    missing = stale = unknown_observation = decreased = 0
    valid_ids: list[str] = []
    increments: dict[str, int] = {}
    positive_increments: list[int] = []
    unchanged = 0
    for sid in frozen_ids:
        count = endpoint_counts.get(sid)
        if count is None:
            missing += 1
            continue
        stamp = endpoint_rows.get(sid)
        if stamp is None:
            unknown_observation += 1
            continue
        if stamp < observed_since:
            stale += 1
            continue
        delta = count - baseline_counts[sid]
        if delta < 0:
            decreased += 1
            continue
        valid_ids.append(sid)
        increments[sid] = delta
        if delta > 0:
            positive_increments.append(delta)
        else:
            unchanged += 1

    outcomes = np.asarray([increments[sid] for sid in valid_ids], dtype=np.int64)
    positive = outcomes > 0
    usable = len(valid_ids)
    top_ids = {
        method: sorted(scores[method], key=lambda sid: (-scores[method][sid], sid))[:TOP_K]
        for method in METHODS
    }
    overlaps = {
        f"{left}:{right}": len(set(top_ids[left]) & set(top_ids[right]))
        for i, left in enumerate(METHODS)
        for right in METHODS[i + 1:]
    }
    overlap_matches = all(
        overlaps[f"{left}:{right}"] == expected
        for (left, right), expected in EXPECTED_TOP50_OVERLAPS.items()
    )
    if forecast_sha == FORECAST_SHA256 and not overlap_matches:
        raise AuditError("frozen top-50 rankings disagree with their preregistered overlaps")

    method_reports: dict[str, Any] = {}
    for method in METHODS:
        ranking = top_ids[method]
        hits = [sid for sid in ranking if sid in increments and increments[sid] > 0]
        method_scores = np.asarray([scores[method][sid] for sid in valid_ids], dtype=np.float64)
        rho = None
        auc = None
        if usable and len(np.unique(outcomes)) > 1 and len(np.unique(method_scores)) > 1:
            rho = _metric(spearmanr(outcomes, method_scores).statistic)
        if len(np.unique(positive)) == 2:
            auc = _metric(roc_auc_score(positive, method_scores))
        method_reports[method] = {
            "label": METHOD_LABELS[method],
            "spearman_increment": rho,
            "auc_any_increment": auc,
            "top50_growth_hits": len(hits),
            "top50_positive_increment_sum": sum(increments[sid] for sid in hits),
        }

    pair_reports: list[dict[str, Any]] = []
    for i, left in enumerate(METHODS):
        left_set = set(top_ids[left])
        left_hits = {sid for sid in left_set if sid in increments and increments[sid] > 0}
        for right in METHODS[i + 1:]:
            right_set = set(top_ids[right])
            right_hits = {sid for sid in right_set if sid in increments and increments[sid] > 0}
            common = left_set & right_set
            left_exclusive = left_set - right_set
            right_exclusive = right_set - left_set
            pair_reports.append({
                "left": left,
                "right": right,
                "common_top50": len(common),
                "left_only_top50": len(left_exclusive),
                "right_only_top50": len(right_exclusive),
                "common_growth_hits": len(common & left_hits),
                "left_only_growth_hits": len(left_exclusive & left_hits),
                "right_only_growth_hits": len(right_exclusive & right_hits),
                "left_minus_right_growth_hits": len(left_hits) - len(right_hits),
            })

    return {
        "schema": SCHEMA,
        "evaluation_stage": "interim_not_december_31_endpoint",
        "checkpoint_index": 37,
        "forecast_sha256": forecast_sha,
        "baseline_sha256": baseline_sha,
        "checkpoint_sha256": _sha256(endpoint_raw),
        "observed_since_inclusive": _report_time(observed_since),
        "baseline_updated_at": _report_time(baseline_updated),
        "checkpoint_updated_at": _report_time(endpoint_updated),
        "forecast_count": len(frozen_ids),
        "baseline_exact_id_set": True,
        "checkpoint_exact_id_set": True,
        "valid_ids": usable,
        "excluded": {
            "missing_count": missing,
            "stale_observation": stale,
            "unknown_observation_time": unknown_observation,
            "decreased_count": decreased,
        },
        "increment_summary": {
            "positive_ids": len(positive_increments),
            "unchanged_ids": unchanged,
            "total_positive_increment": sum(positive_increments),
            "valid_baseline_play_count_sum": sum(baseline_counts[sid] for sid in valid_ids),
            "valid_checkpoint_play_count_sum": sum(endpoint_counts[sid] for sid in valid_ids),
        },
        "top50_tie_break": "descending frozen score, then ascending string ID; no replacement",
        "preregistered_top50_overlap_counts": overlaps,
        "preregistered_top50_overlaps_match": overlap_matches,
        "forecasts": method_reports,
        "top50_pairwise_hit_decomposition": pair_reports,
        "interpretation": (
            "Descriptive interim cumulative-count changes only; this is not the Dec. 31 endpoint."
        ),
    }


def build_report(forecast_path: str | Path, baseline_path: str | Path,
                 checkpoint_path: str | Path) -> dict[str, Any]:
    """Read exactly the specified local inputs and return anonymous aggregates."""
    forecast_raw = _read(forecast_path)
    baseline_raw = _read(baseline_path)
    endpoint_raw = _read(checkpoint_path)
    return _evaluate(forecast_raw, baseline_raw, endpoint_raw,
                     FORECAST_SHA256, BASELINE_SHA256, OBSERVED_SINCE)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", required=True, help="local frozen replay forecast JSON")
    parser.add_argument("--baseline", required=True, help="local verified Dec. 1 baseline JSON")
    parser.add_argument("--checkpoint", required=True,
                        help="local numbered interim checkpoint JSON (not a Dec. 31 endpoint)")
    args = parser.parse_args(argv)
    try:
        report = build_report(args.forecast, args.baseline, args.checkpoint)
    except (AuditError, OSError, OverflowError, RecursionError, ValueError, TypeError):
        parser.exit(2, "Interim replay evaluation unavailable; verify local inputs and published digests.\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
