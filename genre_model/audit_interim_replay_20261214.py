"""Aggregate-only evaluation of the Dec. 14 replay interim.

The four frozen forecast columns and their tie rule are imported from the
published Dec. 3 evaluator.  This module reads only explicitly named local
files, validates the exact frozen 360-song cohort, and emits aggregate counts,
rates, and timestamp ranges.  It never emits IDs, titles, artists, individual
counts, individual membership times, or source paths.
"""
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

import audit_interim_replay_forecast as forecast_audit
import audit_interim_replay_persistence as persistence_audit


SCHEMA = "interim-replay-20261214-v1"
CHECKPOINT_INDEX = 37
CHECKPOINT_SHA256 = persistence_audit.CHECKPOINT_SHA256
PUBLISHED_DIGESTS = {
    "forecast": forecast_audit.FORECAST_SHA256,
    "baseline": forecast_audit.BASELINE_SHA256,
    "checkpoint": CHECKPOINT_SHA256,
}
REPORT_TIMEZONE = timezone(timedelta(hours=8))
ENDPOINT_OBSERVED_SINCE = datetime(2026, 12, 14, tzinfo=REPORT_TIMEZONE)
METHODS = forecast_audit.METHODS
METHOD_LABELS = forecast_audit.METHOD_LABELS
EXPECTED_IDS = forecast_audit.EXPECTED_IDS
TOP_K = forecast_audit.TOP_K


class AuditError(ValueError):
    """Input validation error with a public-safe message."""


def _reject_constant(_value: str) -> None:
    raise AuditError("non-finite JSON number")


def _json(raw: bytes) -> Any:
    try:
        return json.loads(raw.decode("utf-8-sig"), parse_constant=_reject_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise AuditError("invalid local JSON") from None


def _timestamp(value: Any) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise AuditError("missing or invalid timestamp")
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        raise AuditError("missing or invalid timestamp") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise AuditError("timestamp has no timezone")
    return parsed


def _report_time(value: datetime) -> str:
    return value.astimezone(REPORT_TIMEZONE).isoformat()


def _read(path: str | Path) -> bytes:
    try:
        candidate = Path(path).expanduser()
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError):
        raise AuditError("local input is unavailable") from None
    if candidate.is_symlink() or not resolved.is_file():
        raise AuditError("local input must be a regular file")
    try:
        return resolved.read_bytes()
    except OSError:
        raise AuditError("local input is unavailable") from None


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _verify_digest(raw: bytes, expected: str, label: str) -> str:
    actual = _sha256(raw)
    if not hmac.compare_digest(actual, expected):
        raise AuditError(f"published {label} digest mismatch")
    return actual


def _counts(document: Any, frozen_ids: set[str], label: str,
            allow_missing: bool = False) -> tuple[dict[str, int | None], dict[str, datetime], datetime]:
    if not isinstance(document, dict) or not isinstance(document.get("counts"), dict):
        raise AuditError(f"invalid {label} count structure")
    records = document["counts"]
    if set(records) != frozen_ids:
        raise AuditError(f"{label} does not match the exact frozen ID set")
    updated = _timestamp(document.get("updatedAt"))
    counts: dict[str, int | None] = {}
    observed: dict[str, datetime] = {}
    for record_id in frozen_ids:
        row = records[record_id]
        if not isinstance(row, dict):
            raise AuditError(f"invalid {label} count record")
        count = row.get("playCount")
        if count is None and allow_missing:
            counts[record_id] = None
        elif type(count) is int and count >= 0:
            counts[record_id] = count
        else:
            raise AuditError(f"invalid {label} play count")
        if row.get("observedAt") is not None:
            stamp = _timestamp(row["observedAt"])
            if stamp > updated:
                raise AuditError(f"{label} row timestamp exceeds its snapshot")
            observed[record_id] = stamp
    return counts, observed, updated


def _window(stamps: list[datetime]) -> dict[str, Any]:
    return {
        "known_song_timestamps": len(stamps),
        "earliest": _report_time(min(stamps)) if stamps else None,
        "latest": _report_time(max(stamps)) if stamps else None,
    }


def _duration_summary(seconds: list[float]) -> dict[str, Any]:
    return {
        "songs_with_measured_interval": len(seconds),
        "minimum_seconds": round(min(seconds), 3) if seconds else None,
        "median_seconds": round(statistics.median(seconds), 3) if seconds else None,
        "maximum_seconds": round(max(seconds), 3) if seconds else None,
    }


def _metric(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), 8)


def _rankings(scores: dict[str, dict[str, float]]) -> tuple[dict[str, list[str]], dict[str, int], bool]:
    top_ids = {
        method: sorted(scores[method], key=lambda song_id: (-scores[method][song_id], song_id))[:TOP_K]
        for method in METHODS
    }
    overlaps = {
        f"{left}:{right}": len(set(top_ids[left]) & set(top_ids[right]))
        for index, left in enumerate(METHODS)
        for right in METHODS[index + 1:]
    }
    expected = forecast_audit.EXPECTED_TOP50_OVERLAPS
    matches = all(overlaps[f"{left}:{right}"] == value
                  for (left, right), value in expected.items())
    return top_ids, overlaps, matches


def _period(before: dict[str, int | None], before_times: dict[str, datetime],
            after: dict[str, int | None], after_times: dict[str, datetime],
            before_updated: datetime, after_updated: datetime,
            cutoff: datetime, frozen_ids: set[str],
            scores: dict[str, dict[str, float]], top_ids: dict[str, list[str]],
            prior_status: dict[str, str] | None = None) -> dict[str, Any]:
    missing = unknown_time = stale = decreased = 0
    valid_ids: list[str] = []
    increments: dict[str, int] = {}
    for song_id in sorted(frozen_ids):
        count = after[song_id]
        stamp = after_times.get(song_id)
        if count is None:
            missing += 1
            continue
        if stamp is None:
            unknown_time += 1
            continue
        if stamp < cutoff:
            stale += 1
            continue
        if before[song_id] is None:
            missing += 1
            continue
        delta = count - before[song_id]
        if delta < 0:
            decreased += 1
            continue
        valid_ids.append(song_id)
        increments[song_id] = delta

    if after_updated <= before_updated:
        raise AuditError("snapshot timestamps are out of order")
    interval_seconds = [
        (after_times[song_id] - before_times[song_id]).total_seconds()
        for song_id in valid_ids
        if song_id in before_times and song_id in after_times
    ]
    if any(value <= 0 for value in interval_seconds):
        raise AuditError("per-song observation timestamps are out of order")

    outcomes = [increments[song_id] for song_id in valid_ids]
    positive = [value for value in outcomes if value > 0]
    method_reports: dict[str, Any] = {}
    for method in METHODS:
        method_scores = [scores[method][song_id] for song_id in valid_ids]
        has_score_variation = len(set(method_scores)) > 1
        has_outcome_variation = len(set(outcomes)) > 1
        rho = None
        auc = None
        if outcomes and has_score_variation and has_outcome_variation:
            rho = _metric(forecast_audit.spearmanr(outcomes, method_scores).statistic)
        positive_flags = [value > 0 for value in outcomes]
        if len(set(positive_flags)) == 2 and has_score_variation:
            auc = _metric(forecast_audit.roc_auc_score(positive_flags, method_scores))
        hits = [song_id for song_id in top_ids[method]
                if song_id in increments and increments[song_id] > 0]
        method_reports[method] = {
            "label": METHOD_LABELS[method],
            "spearman_increment": rho,
            "auc_any_increment": auc,
            "top50_growth_hits": len(hits),
            "top50_positive_increment_sum": sum(increments[song_id] for song_id in hits),
        }

    result: dict[str, Any] = {
        "valid_ids": len(valid_ids),
        "excluded": {
            "missing_count": missing,
            "unknown_observation_time": unknown_time,
            "stale_observation": stale,
            "decreased_count": decreased,
        },
        "increment_summary": {
            "positive_ids": len(positive),
            "unchanged_ids": sum(value == 0 for value in outcomes),
            "total_positive_increment": sum(positive),
            "net_increment": sum(outcomes),
            "valid_before_play_count_sum": sum(before[song_id] for song_id in valid_ids
                                               if before[song_id] is not None),
            "valid_after_play_count_sum": sum(after[song_id] for song_id in valid_ids
                                              if after[song_id] is not None),
        },
        "forecasts": method_reports,
        "timestamps": {
            "before_snapshot_updated_at": _report_time(before_updated),
            "after_snapshot_updated_at": _report_time(after_updated),
            "snapshot_interval_seconds": round(
                (after_updated - before_updated).total_seconds(), 3),
            "before_observation_window": _window(list(before_times.values())),
            "after_observation_window": _window(list(after_times.values())),
            "valid_per_id_observation_interval": _duration_summary(interval_seconds),
        },
    }

    if prior_status is not None:
        groups: dict[str, dict[str, int]] = {
            "previously_increased": {"songs": 0, "later_growth_songs": 0,
                                     "later_positive_increment_sum": 0},
            "previously_stable": {"songs": 0, "later_growth_songs": 0,
                                   "later_positive_increment_sum": 0},
        }
        for song_id in valid_ids:
            group = prior_status.get(song_id)
            if group not in groups:
                continue
            delta = increments[song_id]
            groups[group]["songs"] += 1
            groups[group]["later_growth_songs"] += int(delta > 0)
            groups[group]["later_positive_increment_sum"] += max(delta, 0)
        for values in groups.values():
            values["later_growth_rate"] = (
                round(values["later_growth_songs"] / values["songs"], 8)
                if values["songs"] else None
            )
        result["previous_interval_status"] = {
            "definition": "previously increased means positive Dec. 1 to Dec. 3 count difference; stable means zero",
            "groups": groups,
            "excluded_prior_decline_or_missing": sum(
                value not in {"previously_increased", "previously_stable"}
                for value in prior_status.values()
            ),
        }
    return result


def _prior_status(baseline: dict[str, int | None], baseline_times: dict[str, datetime],
                  checkpoint: dict[str, int | None], checkpoint_times: dict[str, datetime],
                  baseline_updated: datetime, cutoff: datetime,
                  frozen_ids: set[str]) -> dict[str, str]:
    status: dict[str, str] = {}
    for song_id in frozen_ids:
        if (baseline[song_id] is None or checkpoint[song_id] is None
                or song_id not in baseline_times or song_id not in checkpoint_times
                or checkpoint_times[song_id] < cutoff
                or checkpoint_times[song_id] <= baseline_updated):
            status[song_id] = "excluded"
        else:
            delta = checkpoint[song_id] - baseline[song_id]
            status[song_id] = (
                "previously_increased" if delta > 0
                else "previously_stable" if delta == 0
                else "previously_declined"
            )
    return status


def _membership_timestamp(value: Any, upper: datetime) -> datetime | None:
    if value is None:
        return None
    if type(value) is not int or not 10**12 <= value <= int(upper.timestamp() * 1000):
        raise AuditError("invalid playlist membership timestamp")
    return datetime.fromtimestamp(value / 1000, tz=timezone.utc)


def _signal_snapshot(document: Any, label: str) -> tuple[
        str, datetime, int, dict[str, dict[str, datetime | None]], dict[str, dict[str, Any]]]:
    if not isinstance(document, dict):
        raise AuditError(f"invalid {label} signal snapshot")
    uid = document.get("uid")
    generated = _timestamp(document.get("generatedAt"))
    songs = document.get("songs")
    playlists = document.get("playlists")
    if not isinstance(uid, str) or not uid or not isinstance(songs, list) or not isinstance(playlists, list):
        raise AuditError(f"invalid {label} signal snapshot")
    if document.get("songCount") != len(songs):
        raise AuditError(f"{label} song count mismatch")

    songs_by_id: dict[str, dict[str, Any]] = {}
    for song in songs:
        if not isinstance(song, dict) or not isinstance(song.get("id"), str) or not song["id"]:
            raise AuditError(f"invalid {label} song record")
        song_id = song["id"]
        if song_id in songs_by_id:
            raise AuditError(f"duplicate {label} song ID")
        memberships = song.get("playlists")
        if memberships is not None and not isinstance(memberships, dict):
            raise AuditError(f"invalid {label} playlist memberships")
        songs_by_id[song_id] = song

    playlist_by_id: dict[str, dict[str, Any]] = {}
    for playlist in playlists:
        if not isinstance(playlist, dict) or not isinstance(playlist.get("id"), str) or not playlist["id"]:
            raise AuditError(f"invalid {label} playlist record")
        playlist_id = playlist["id"]
        if playlist_id in playlist_by_id:
            raise AuditError(f"duplicate {label} playlist ID")
        counts = (playlist.get("tracks"), playlist.get("trackCount"))
        if not all(type(value) is int and value >= 0 for value in counts) or counts[0] != counts[1]:
            raise AuditError(f"invalid {label} playlist count")
        captured = generated
        if playlist.get("capturedAt") is not None:
            captured = _timestamp(playlist["capturedAt"])
            if captured > generated:
                raise AuditError(f"{label} playlist capture is after generation")
        playlist_by_id[playlist_id] = {"row": playlist, "upper": captured}

    memberships: dict[str, dict[str, datetime | None]] = {}
    for playlist_id, info in playlist_by_id.items():
        upper = info["upper"]
        member_times: dict[str, datetime | None] = {}
        for song_id, song in songs_by_id.items():
            song_memberships = song.get("playlists") or {}
            if playlist_id in song_memberships:
                member_times[song_id] = _membership_timestamp(song_memberships[playlist_id], upper)
        if len(member_times) != info["row"]["tracks"]:
            raise AuditError(f"{label} playlist membership count mismatch")
        memberships[playlist_id] = member_times
    return uid, generated, len(songs), memberships, playlist_by_id


def _signal_window(values: list[datetime | None]) -> dict[str, Any]:
    known = [value for value in values if value is not None]
    return {
        "membership_timestamps_known": len(known),
        "membership_timestamps_unknown": len(values) - len(known),
        "earliest": _report_time(min(known)) if known else None,
        "latest": _report_time(max(known)) if known else None,
    }


def _signal_interval(values: list[float]) -> dict[str, Any]:
    return {
        "known_timestamp_pairs": len(values),
        "minimum_seconds": round(min(values), 3) if values else None,
        "median_seconds": round(statistics.median(values), 3) if values else None,
        "maximum_seconds": round(max(values), 3) if values else None,
    }


def compare_signals(old_document: Any, new_document: Any,
                    expected_ids: set[str] | None = None,
                    playlist_id: str | None = None) -> dict[str, Any]:
    """Compare two snapshots without returning any membership identity."""
    old_uid, old_generated, old_song_rows, old_memberships, old_playlists = _signal_snapshot(
        old_document, "earlier")
    new_uid, new_generated, new_song_rows, new_memberships, new_playlists = _signal_snapshot(
        new_document, "later")
    if old_uid != new_uid:
        raise AuditError("signal snapshots are from different accounts")
    if new_generated <= old_generated:
        raise AuditError("later signal snapshot does not follow earlier snapshot")

    if playlist_id is None and expected_ids is not None:
        candidates = [candidate for candidate in old_playlists
                      if expected_ids <= old_memberships[candidate].keys()]
        if len(candidates) != 1:
            raise AuditError("frozen cohort does not identify one playlist")
        playlist_id = candidates[0]
    if playlist_id is None:
        candidates = sorted(set(old_memberships) & set(new_memberships))
        if len(candidates) != 1:
            raise AuditError("signal snapshots do not identify one common playlist")
        playlist_id = candidates[0]
    if playlist_id not in old_memberships or playlist_id not in new_memberships:
        raise AuditError("target playlist is not present in both signal snapshots")

    old_set = set(old_memberships[playlist_id])
    new_set = set(new_memberships[playlist_id])
    added = new_set - old_set
    removed = old_set - new_set
    retained = old_set & new_set
    old_times = old_memberships[playlist_id]
    new_times = new_memberships[playlist_id]

    timestamp_states = {
        "same_timestamp": 0,
        "changed_timestamp": 0,
        "old_unknown": 0,
        "new_unknown": 0,
        "both_unknown": 0,
    }
    timestamp_deltas: list[float] = []
    for song_id in retained:
        old_time, new_time = old_times[song_id], new_times[song_id]
        if old_time is None and new_time is None:
            timestamp_states["both_unknown"] += 1
        elif old_time is None:
            timestamp_states["old_unknown"] += 1
        elif new_time is None:
            timestamp_states["new_unknown"] += 1
        elif old_time == new_time:
            timestamp_states["same_timestamp"] += 1
            timestamp_deltas.append((new_time - old_time).total_seconds())
        else:
            timestamp_states["changed_timestamp"] += 1
            timestamp_deltas.append((new_time - old_time).total_seconds())

    added_times = [new_times[song_id] for song_id in added]
    removed_times = [old_times[song_id] for song_id in removed]
    return {
        "account_match": True,
        "playlist_match": True,
        "earlier_snapshot_song_rows": old_song_rows,
        "later_snapshot_song_rows": new_song_rows,
        "earlier_playlist_tracks": len(old_set),
        "later_playlist_tracks": len(new_set),
        "membership_changes": {
            "additions": len(added),
            "removals": len(removed),
            "retained": len(retained),
        },
        "membership_timestamp_windows": {
            "earlier_membership": _signal_window(list(old_times.values())),
            "later_membership": _signal_window(list(new_times.values())),
            "additions": _signal_window(added_times),
            "removals": _signal_window(removed_times),
        },
        "retained_membership_timestamp_comparison": {
            **timestamp_states,
            "timestamp_delta_seconds": _signal_interval(timestamp_deltas),
        },
        "snapshot_times": {
            "earlier_generated_at": _report_time(old_generated),
            "later_generated_at": _report_time(new_generated),
            "snapshot_interval_seconds": round(
                (new_generated - old_generated).total_seconds(), 3),
        },
    }


def _period_prior_status(baseline: dict[str, int | None], checkpoint: dict[str, int | None],
                         baseline_times: dict[str, datetime], checkpoint_times: dict[str, datetime],
                         baseline_updated: datetime, cutoff: datetime,
                         frozen_ids: set[str]) -> dict[str, str]:
    return _prior_status(baseline, baseline_times, checkpoint, checkpoint_times,
                         baseline_updated, cutoff, frozen_ids)


def _evaluate(forecast_raw: bytes, baseline_raw: bytes, checkpoint_raw: bytes,
              endpoint_raw: bytes, signals_old_raw: bytes, signals_new_raw: bytes,
              playlist_id: str | None = None) -> dict[str, Any]:
    # Verify all published bytes before decoding any input.
    forecast_sha = _verify_digest(forecast_raw, PUBLISHED_DIGESTS["forecast"], "forecast")
    baseline_sha = _verify_digest(baseline_raw, PUBLISHED_DIGESTS["baseline"], "baseline")
    checkpoint_sha = _verify_digest(checkpoint_raw, PUBLISHED_DIGESTS["checkpoint"], "checkpoint")
    endpoint_sha = _sha256(endpoint_raw)

    frozen_start, frozen_ids, scores = forecast_audit._forecast(_json(forecast_raw))
    baseline, baseline_times, baseline_updated = _counts(
        _json(baseline_raw), frozen_ids, "baseline")
    checkpoint, checkpoint_times, checkpoint_updated = _counts(
        _json(checkpoint_raw), frozen_ids, "checkpoint")
    endpoint, endpoint_times, endpoint_updated = _counts(
        _json(endpoint_raw), frozen_ids, "Dec. 14 endpoint", allow_missing=True)
    if not frozen_start < baseline_updated < checkpoint_updated < endpoint_updated:
        raise AuditError("snapshot timestamps are out of order")
    if endpoint_updated <= checkpoint_updated:
        raise AuditError("Dec. 14 endpoint does not follow checkpoint 037")

    top_ids, overlaps, overlap_matches = _rankings(scores)
    if forecast_sha == forecast_audit.FORECAST_SHA256 and not overlap_matches:
        raise AuditError("frozen top-50 rankings disagree with published overlaps")

    prior_status = _period_prior_status(
        baseline, checkpoint, baseline_times, checkpoint_times,
        baseline_updated, forecast_audit.OBSERVED_SINCE, frozen_ids,
    )
    dec3_to_dec14 = _period(
        checkpoint, checkpoint_times, endpoint, endpoint_times,
        checkpoint_updated, endpoint_updated, ENDPOINT_OBSERVED_SINCE,
        frozen_ids, scores, top_ids, prior_status,
    )
    dec1_to_dec14 = _period(
        baseline, baseline_times, endpoint, endpoint_times,
        baseline_updated, endpoint_updated, ENDPOINT_OBSERVED_SINCE,
        frozen_ids, scores, top_ids,
    )
    signal_report = compare_signals(
        _json(signals_old_raw), _json(signals_new_raw), frozen_ids, playlist_id)

    return {
        "schema": SCHEMA,
        "evaluation_stage": "interim_not_december_31_endpoint",
        "checkpoint_index": CHECKPOINT_INDEX,
        "sha256": {
            "forecast": forecast_sha,
            "baseline": baseline_sha,
            "checkpoint": checkpoint_sha,
            "dec14_endpoint": endpoint_sha,
        },
        "frozen_cohort": {
            "forecast_count": len(frozen_ids),
            "exact_id_set_for_baseline": True,
            "exact_id_set_for_checkpoint": True,
            "exact_id_set_for_dec14_endpoint": True,
            "top50_tie_break": "descending frozen score, then ascending string ID; no replacement",
            "preregistered_top50_overlap_counts": overlaps,
            "preregistered_top50_overlaps_match": overlap_matches,
        },
        "dec3_to_dec14": dec3_to_dec14,
        "dec1_to_dec14": dec1_to_dec14,
        "signals_20261203_to_signals_20261214": signal_report,
        "interpretation": (
            "Descriptive interim cumulative-count and playlist-membership changes only; "
            "this is not the Dec. 31 endpoint and does not extrapolate future behavior."
        ),
    }


def build_signal_report(old_path: str | Path, new_path: str | Path,
                        expected_ids: set[str] | None = None,
                        playlist_id: str | None = None) -> dict[str, Any]:
    """Read two named local signal snapshots and return anonymous aggregates."""
    return compare_signals(_json(_read(old_path)), _json(_read(new_path)),
                           expected_ids, playlist_id)


def build_report(forecast_path: str | Path, baseline_path: str | Path,
                 checkpoint_path: str | Path, endpoint_path: str | Path,
                 signals_old_path: str | Path, signals_new_path: str | Path,
                 playlist_id: str | None = None) -> dict[str, Any]:
    """Read exactly the six named local files and return anonymous aggregates."""
    return _evaluate(
        _read(forecast_path), _read(baseline_path), _read(checkpoint_path),
        _read(endpoint_path), _read(signals_old_path), _read(signals_new_path),
        playlist_id,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", help="local frozen 360-song forecast JSON")
    parser.add_argument("--baseline", help="local verified Dec. 1 baseline JSON")
    parser.add_argument("--checkpoint", help="local fixed Dec. 3 checkpoint_037 JSON")
    parser.add_argument("--endpoint", help="local Dec. 14 replay-count JSON")
    parser.add_argument("--signals-old", required=True,
                        help="local Dec. 3 signal snapshot JSON")
    parser.add_argument("--signals-new", required=True,
                        help="local Dec. 14 signal snapshot JSON")
    parser.add_argument("--playlist-id", help="optional local target playlist ID")
    parser.add_argument("--signals-only", action="store_true",
                        help="only compare the two signal snapshots")
    parser.add_argument("--output", help="optional path for aggregate JSON")
    args = parser.parse_args(argv)
    try:
        if args.signals_only:
            report = build_signal_report(args.signals_old, args.signals_new,
                                         playlist_id=args.playlist_id)
        else:
            if not all((args.forecast, args.baseline, args.checkpoint, args.endpoint)):
                raise AuditError("replay inputs are required")
            report = build_report(
                args.forecast, args.baseline, args.checkpoint, args.endpoint,
                args.signals_old, args.signals_new, args.playlist_id,
            )
        encoded = json.dumps(report, ensure_ascii=False, indent=2,
                             sort_keys=True, allow_nan=False)
        if args.output:
            destination = Path(args.output).expanduser().resolve()
            if destination.name.endswith(".private.json"):
                raise AuditError("aggregate output must not be a private input")
            destination.write_text(encoded + "\n", encoding="utf-8")
        else:
            print(encoded)
    except (AuditError, OSError, OverflowError, RecursionError, ValueError, TypeError):
        parser.exit(2, "Dec. 14 interim evaluation unavailable; verify local inputs.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
