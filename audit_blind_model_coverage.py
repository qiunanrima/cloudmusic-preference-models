"""Count blind-listening audit coverage without exposing private values.

Uses only the Python standard library. Input files are opened read-only; the
only written file is the caller-selected aggregate JSON report.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterator


SCHEMA = "blind-model-coverage-v1"
MAPPING_FIELDS = frozenset({"source", "clips"})
SELECTION_FIELDS = ("selected", "selections", "selected_clips", "chosen")
TIER_FIELDS = frozenset({"ranked_tier", "selected_tier", "preference_tier", "tier"})
TIER_GROUP_FIELDS = ("ranked_tiers", "tiers")
FEEDBACK_TIME_FIELDS = frozenset({
    "feedback_at", "feedback_timestamp", "feedback_recorded_at",
    "response_timestamp", "responded_at", "submitted_at", "submitted_timestamp",
})
PREDICTION_TIME_FIELDS = frozenset({
    "inference_at", "inference_timestamp", "model_prediction_time",
    "model_prediction_timestamp", "model_scored_at", "model_timestamp",
    "prediction_created_at", "prediction_time", "prediction_timestamp",
    "predicted_at", "predicted_timestamp", "scored_at", "score_timestamp",
    "scoring_timestamp",
})


def _local_path(raw: str, option: str) -> Path:
    """Reject URI/network paths so the audit is explicitly local-only."""
    if (raw.startswith(("\\\\", "//"))
            or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", raw)
            or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", raw)
            and not re.match(r"^[A-Za-z]:[\\/]", raw)):
        raise ValueError(f"{option} must be a local filesystem path")
    resolved = Path(raw).expanduser().resolve()
    if str(resolved).startswith(("\\\\", "//")):
        raise ValueError(f"{option} must be a local filesystem path")
    return resolved


def _read_json(path: Path) -> Any:
    """Load JSON without leaking paths, parser details, or input values."""
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            return json.load(stream, parse_constant=_reject_nonstandard_constant)
    except (OSError, UnicodeError, ValueError, TypeError, RecursionError):
        raise ValueError("could not read valid local JSON input") from None


def _reject_nonstandard_constant(_value: str) -> None:
    raise ValueError("non-finite JSON constant")


def _objects(value: Any) -> Iterator[dict[str, Any]]:
    """Yield JSON objects in a document; never return their contents to output."""
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _objects(child)
    elif isinstance(value, list):
        for child in value:
            yield from _objects(child)


def _walk_clip_objects(clips: Any) -> Iterator[dict[str, Any]]:
    """Yield metadata objects beneath a mapping's clips field."""
    if isinstance(clips, dict):
        for child in clips.values():
            yield from _objects(child)
    elif isinstance(clips, list):
        for child in clips:
            yield from _objects(child)


def _score_field(key: Any) -> bool:
    if not isinstance(key, str):
        return False
    normalized = key.casefold()
    return (normalized in {
        "score", "model_prediction", "personal_log_likelihood",
        "background_log_likelihood", "log_likelihood",
    } or normalized.endswith("_score") or normalized.startswith("score_"))


def _valid_timestamp(value: Any) -> bool:
    """Validate a timestamp's representation without inferring one from audio."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value > 0
    if isinstance(value, float):
        return math.isfinite(value) and value > 0
    if not isinstance(value, str) or not value.strip():
        return False
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        datetime.fromisoformat(text)
    except ValueError:
        return False
    return "T" in text or " " in text


def _finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def _choice_count(value: Any) -> int:
    if isinstance(value, list):
        return len(value)
    if isinstance(value, dict):
        return sum(item is True for item in value.values())
    if value is None or isinstance(value, bool):
        return 0
    return 1


def _has_tier(record: dict[str, Any]) -> bool:
    return (any(key in record and record[key] is not None for key in TIER_FIELDS)
            or any(key in record and record[key] is not None for key in TIER_GROUP_FIELDS))


def _mapping_record_count(document: Any) -> int:
    return sum(MAPPING_FIELDS.issubset(record) for record in _objects(document))


def _clip_and_mapping_counts(document: Any) -> dict[str, int]:
    result = {
        "clip_metadata_objects": 0,
        "score_field_occurrences": 0,
        "numeric_score_field_values": 0,
        "explicit_prediction_timestamp_fields": 0,
        "valid_prediction_timestamp_fields": 0,
    }
    for record in _objects(document):
        if not MAPPING_FIELDS.issubset(record):
            continue
        for metadata in _walk_clip_objects(record["clips"]):
            result["clip_metadata_objects"] += 1
            for key, value in metadata.items():
                if _score_field(key):
                    result["score_field_occurrences"] += 1
                    if _finite_number(value):
                        result["numeric_score_field_values"] += 1
                if isinstance(key, str) and key.casefold() in PREDICTION_TIME_FIELDS:
                    result["explicit_prediction_timestamp_fields"] += 1
                    result["valid_prediction_timestamp_fields"] += _valid_timestamp(value)
    return result


def _feedback_counts(documents: list[Any]) -> dict[str, int]:
    result = {
        "feedback_files": len(documents),
        "feedback_records": 0,
        "selection_feedbacks": 0,
        "selected_choices": 0,
        "multi_select_feedbacks": 0,
        "explicit_ranked_tier_feedbacks": 0,
        "explicit_tier_field_occurrences": 0,
        "explicit_feedback_timestamp_fields": 0,
        "valid_feedback_timestamp_fields": 0,
        "choice_sets_with_explicit_selected_and_unselected": 0,
        "unordered_within_selection_pairs_computed": 0,
    }
    for document in documents:
        for record in [document]:
            selection_values = [record[key] for key in SELECTION_FIELDS if key in record]
            has_selection = any(not isinstance(value, bool) for value in selection_values)
            has_tier = _has_tier(record)
            if has_selection or has_tier:
                result["feedback_records"] += 1
            if has_selection:
                result["selection_feedbacks"] += 1
                selected_value = selection_values[0]
                count = _choice_count(selected_value)
                result["selected_choices"] += count
                result["multi_select_feedbacks"] += count > 1
            if has_tier:
                result["explicit_ranked_tier_feedbacks"] += 1
                result["explicit_tier_field_occurrences"] += sum(
                    key in record and record[key] is not None
                    for key in (*TIER_FIELDS, *TIER_GROUP_FIELDS))
            for key, value in record.items():
                if isinstance(key, str) and key.casefold() in FEEDBACK_TIME_FIELDS:
                    result["explicit_feedback_timestamp_fields"] += 1
                    result["valid_feedback_timestamp_fields"] += _valid_timestamp(value)
            for key, value in record.items():
                if key not in {"choices", "options", "candidates", "presented"}:
                    continue
                if not isinstance(value, list) or not value:
                    continue
                statuses = [item.get("selected") for item in value
                            if isinstance(item, dict) and isinstance(item.get("selected"), bool)]
                if len(statuses) == len(value) and True in statuses and False in statuses:
                    result["choice_sets_with_explicit_selected_and_unselected"] += 1
    return result


def build_report(private_root: str, output: str) -> dict[str, Any]:
    root = _local_path(private_root, "--private-root")
    destination = _local_path(output, "--output")
    if not root.is_dir():
        raise ValueError("--private-root must name a local directory")

    key_path = root / "private_key.json"
    key_paths = [key_path] if key_path.is_file() else sorted(root.glob("listening_round*/private_key.json"))
    if not key_paths or any(p.is_symlink() for p in key_paths):
        raise ValueError("private mappings must be regular local files")
    feedback_paths = sorted(root.glob("listening_round*/feedback.json"))
    for path in feedback_paths:
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
            raise ValueError("feedback inputs must be regular local files")
    protected_inputs = {*(p.resolve() for p in key_paths), *(path.resolve() for path in feedback_paths)}
    if destination in protected_inputs:
        raise ValueError("--output must not overwrite an input file")

    mappings = [_read_json(p) for p in key_paths]
    feedback_documents = [_read_json(path) for path in feedback_paths]
    clip_counts = _clip_and_mapping_counts(mappings)
    return {
        "schema": SCHEMA,
        "mappings": {"records": _mapping_record_count(mappings)},
        "feedback": _feedback_counts(feedback_documents),
        "clip_metadata": clip_counts,
        "interpretation": {
            "whole_song_rank_validates_within_song_segment_preference": False,
            "audio_positions_are_prediction_timestamps": False,
            "file_mtime_proves_freeze": False,
            "pair_agreement_computed": False,
            "pair_agreement_requires_explicit_pre_feedback_model_scores_and_timestamps": True,
            "score_values_or_negative_labels_inferred": False,
        },
    }


def _write_report(destination: Path, report: dict[str, Any]) -> None:
    temporary_path: str | None = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_path = tempfile.mkstemp(
            prefix=".audit-blind-model-", suffix=".tmp", dir=destination.parent)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, destination)
    except OSError:
        raise ValueError("could not write the aggregate report to the local output") from None
    finally:
        if temporary_path is not None:
            try:
                Path(temporary_path).unlink(missing_ok=True)
            except OSError:
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-root", required=True,
                        help="local directory containing private_key.json and listening rounds")
    parser.add_argument("--output", required=True,
                        help="local path for the aggregate-only JSON report")
    args = parser.parse_args(argv)
    try:
        report = build_report(args.private_root, args.output)
        _write_report(_local_path(args.output, "--output"), report)
    except (OSError, ValueError, RecursionError):
        parser.exit(2, "Audit failed; private input values and paths were not displayed.\n")
    print("Aggregate-only blind model coverage report written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
