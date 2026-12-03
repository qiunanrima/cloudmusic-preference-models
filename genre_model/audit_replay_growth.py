"""Aggregate-only verification for a complete 360-ID replay checkpoint.

Inputs are opened read-only. Reports contain aggregate counts and timestamp
ranges only; record identifiers, text, and individual values are never emitted.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import statistics
import tempfile
from typing import Any


SCHEMA = "replay-growth-audit-v1"
EXPECTED_IDS = 360
EXPECTED_BASELINE_SHA256 = "2f1b6be09198e3edc8a6e8063136a7ab043b5e91f2423ea5f7a446c1f04ef1d2"
REPORT_TIMEZONE = timezone(timedelta(hours=8))
CHECKPOINT_PATTERN = re.compile(r"^checkpoint_(\d+)\.private\.json$")


def _read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            return json.load(stream, parse_constant=_reject_constant)
    except (OSError, UnicodeError, ValueError, TypeError, RecursionError):
        raise ValueError("could not read valid local JSON input") from None


def _read_verified_baseline(path: Path, expected_sha256: str | None) -> Any:
    try:
        raw = path.read_bytes()
    except OSError:
        raise ValueError("could not read valid local JSON input") from None
    if expected_sha256 is not None:
        if (not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256)
                or not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), expected_sha256.lower())):
            raise ValueError("baseline integrity digest mismatch")
    try:
        return json.loads(raw.decode("utf-8-sig"), parse_constant=_reject_constant)
    except (UnicodeError, ValueError, TypeError, RecursionError):
        raise ValueError("could not read valid local JSON input") from None


def _reject_constant(_value: str) -> None:
    raise ValueError("non-finite JSON constant")


def _timestamp(value: Any) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("timestamp is missing or invalid")
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise ValueError("timestamp is missing or invalid") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamp must include a timezone")
    return parsed


def _iso(value: datetime) -> str:
    return value.astimezone(REPORT_TIMEZONE).isoformat()


def _local_file(path: Path, label: str) -> Path:
    try:
        resolved = path.expanduser().resolve(strict=True)
    except (OSError, RuntimeError):
        raise ValueError(f"{label} must be a readable local file") from None
    if not resolved.is_file() or path.is_symlink():
        raise ValueError(f"{label} must be a regular local file")
    return resolved


def _read_ids(path: Path) -> set[str]:
    id_path = _local_file(path, "ID list")
    try:
        lines = id_path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError):
        raise ValueError("could not read the frozen ID list") from None
    ids = [line.strip() for line in lines if line.strip()]
    if len(ids) != EXPECTED_IDS or len(set(ids)) != EXPECTED_IDS:
        raise ValueError("frozen ID list is not an exact 360-ID set")
    return set(ids)


def _count_map(document: Any, expected_ids: set[str], label: str) -> tuple[dict[str, int], dict[str, datetime]]:
    if not isinstance(document, dict) or not isinstance(document.get("counts"), dict):
        raise ValueError(f"{label} has an invalid aggregate structure")
    records = document["counts"]
    if set(records) != expected_ids:
        raise ValueError(f"{label} does not have the exact frozen ID set")

    values: dict[str, int] = {}
    times: dict[str, datetime] = {}
    for record_id, record in records.items():
        if not isinstance(record, dict):
            raise ValueError(f"{label} contains an invalid record")
        count = record.get("playCount")
        if type(count) is not int or count < 0:
            raise ValueError(f"{label} contains an invalid count")
        values[record_id] = count
        times[record_id] = _timestamp(record.get("observedAt"))
    return values, times


def _latest_checkpoint(directory: Path) -> tuple[Path, int]:
    try:
        root = directory.expanduser().resolve(strict=True)
    except (OSError, RuntimeError):
        raise ValueError("checkpoint directory must be a local directory") from None
    if not root.is_dir() or directory.is_symlink():
        raise ValueError("checkpoint directory must be a regular local directory")
    candidates: list[tuple[int, Path]] = []
    try:
        for path in root.iterdir():
            match = CHECKPOINT_PATTERN.fullmatch(path.name)
            if match:
                if path.is_symlink() or not path.is_file():
                    raise ValueError("checkpoint inputs must be regular local files")
                candidates.append((int(match.group(1)), path))
    except OSError:
        raise ValueError("could not enumerate local checkpoints") from None
    if not candidates:
        raise ValueError("no private checkpoints were found")
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1], candidates[-1][0]


def _snapshot_timestamp(document: Any, label: str) -> datetime:
    if not isinstance(document, dict):
        raise ValueError(f"{label} has an invalid aggregate structure")
    return _timestamp(document.get("updatedAt"))


def _timestamp_window(stamps: list[datetime]) -> dict[str, str]:
    return {"earliest": _iso(min(stamps)), "latest": _iso(max(stamps))}


def _duration_summary(seconds: list[float]) -> dict[str, float]:
    return {
        "minimum_seconds": round(min(seconds), 3),
        "median_seconds": round(statistics.median(seconds), 3),
        "maximum_seconds": round(max(seconds), 3),
    }


def build_report(ids_path: str | Path, baseline_path: str | Path,
                 checkpoint_directory: str | Path,
                 expected_baseline_sha256: str | None = EXPECTED_BASELINE_SHA256) -> dict[str, Any]:
    """Compare the latest numbered checkpoint, requiring a complete exact set."""
    frozen_ids = _read_ids(Path(ids_path))
    baseline_file = _local_file(Path(baseline_path), "baseline")
    checkpoint, _checkpoint_number = _latest_checkpoint(Path(checkpoint_directory))
    if checkpoint.resolve() == baseline_file:
        raise ValueError("checkpoint must not overwrite or alias the baseline")

    baseline = _read_verified_baseline(baseline_file, expected_baseline_sha256)
    endpoint = _read_json(checkpoint)
    before, before_times = _count_map(baseline, frozen_ids, "baseline")
    after, after_times = _count_map(endpoint, frozen_ids, "latest checkpoint")

    baseline_updated = _snapshot_timestamp(baseline, "baseline")
    endpoint_updated = _snapshot_timestamp(endpoint, "latest checkpoint")
    if endpoint_updated <= baseline_updated:
        raise ValueError("latest checkpoint timestamp does not follow the baseline")
    if (any(stamp > baseline_updated for stamp in before_times.values())
            or any(stamp > endpoint_updated for stamp in after_times.values())):
        raise ValueError("row observation timestamp exceeds its snapshot timestamp")

    deltas = [after[record_id] - before[record_id] for record_id in frozen_ids]
    intervals = [
        (after_times[record_id] - before_times[record_id]).total_seconds()
        for record_id in frozen_ids
    ]
    if any(seconds <= 0 for seconds in intervals):
        raise ValueError("latest per-ID timestamps do not follow baseline timestamps")

    positive = [delta for delta in deltas if delta > 0]
    negative = [delta for delta in deltas if delta < 0]
    baseline_times_list = list(before_times.values())
    endpoint_times_list = list(after_times.values())
    return {
        "schema": SCHEMA,
        "id_set_exact": True,
        "expected_ids": EXPECTED_IDS,
        "valid_ids": len(deltas),
        "counts": {
            "growth_ids": len(positive),
            "unchanged_ids": sum(delta == 0 for delta in deltas),
            "decrease_ids": len(negative),
            "growth_sum": sum(positive),
            "decrease_magnitude_sum": -sum(negative),
            "baseline_sum": sum(before.values()),
            "endpoint_sum": sum(after.values()),
            "net_change_sum": sum(deltas),
        },
        "timestamps": {
            "baseline_snapshot_updated_at": _iso(baseline_updated),
            "endpoint_snapshot_updated_at": _iso(endpoint_updated),
            "snapshot_interval_seconds": round(
                (endpoint_updated - baseline_updated).total_seconds(), 3),
            "baseline_observation_window": _timestamp_window(baseline_times_list),
            "endpoint_observation_window": _timestamp_window(endpoint_times_list),
            "per_id_observation_interval": _duration_summary(intervals),
        },
    }


def _write_report(path: Path, report: dict[str, Any]) -> None:
    temporary: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            prefix=".replay-growth-audit-", suffix=".tmp", dir=path.parent)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except OSError:
        raise ValueError("could not write the aggregate report") from None
    finally:
        if temporary is not None:
            try:
                Path(temporary).unlink(missing_ok=True)
            except OSError:
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", required=True, help="local frozen 360-ID list")
    parser.add_argument("--baseline", required=True, help="local Dec. 1 count snapshot")
    parser.add_argument("--baseline-sha256", default=EXPECTED_BASELINE_SHA256,
                        help="expected SHA-256 for the Dec. 1 baseline")
    parser.add_argument("--checkpoints", required=True,
                        help="directory containing numbered private checkpoints")
    parser.add_argument("--output", help="optional local path for aggregate JSON")
    args = parser.parse_args(argv)
    try:
        report = build_report(args.ids, args.baseline, args.checkpoints,
                              expected_baseline_sha256=args.baseline_sha256)
        if args.output:
            destination = Path(args.output).expanduser().resolve()
            protected = {
                _local_file(Path(args.ids), "ID list"),
                _local_file(Path(args.baseline), "baseline"),
            }
            if destination in protected or destination.name.endswith(".private.json"):
                raise ValueError("output must not overwrite private inputs")
            _write_report(destination, report)
        else:
            print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    except (OSError, ValueError, RecursionError):
        parser.exit(2, "Audit unavailable; verify that the latest checkpoint is complete.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
