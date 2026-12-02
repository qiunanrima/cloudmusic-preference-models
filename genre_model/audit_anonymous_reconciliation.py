"""Validate anonymous collection and feedback aggregates using stdlib only.

The command reads one JSON object from standard input and writes only a
validated aggregate summary. It never reads local collection data or paths.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from typing import TextIO


COUNT_FIELDS = (
    "snapshot_total",
    "confirmed_local_audio",
    "unverified",
    "confirmed_missing",
    "missing_evidence_count",
    "confirmed_encrypted_only",
    "encrypted_evidence_count",
    "collection_rounds",
    "feedback_records",
    "distinct_songs",
    "directional_records",
    "unordered_all_selected_records",
    "empty_selection_records",
)


def audit_counts(counts: Mapping[str, object]) -> dict[str, int]:
    """Validate aggregate counts and return a copy with no inferred statuses.

    ``confirmed_missing`` must be supported by its own explicit evidence
    count. It is never calculated from ``unverified`` or from a denominator
    remainder. The encrypted-only count follows the same evidence rule.
    """

    if not isinstance(counts, Mapping):
        raise ValueError("input must be an object of anonymous counts")

    keys = set(counts)
    expected = set(COUNT_FIELDS)
    if keys != expected:
        raise ValueError("input must contain exactly the supported count fields")

    values: dict[str, int] = {}
    for field in COUNT_FIELDS:
        value = counts[field]
        if type(value) is not int:
            raise ValueError("all count values must be integers")
        if value < 0:
            raise ValueError("count values cannot be negative")
        values[field] = value

    if values["confirmed_local_audio"] + values["unverified"] != values["snapshot_total"]:
        raise ValueError("local-audio and unverified counts must match the snapshot denominator")

    if values["missing_evidence_count"] > values["snapshot_total"]:
        raise ValueError("missing evidence count cannot exceed the snapshot denominator")
    if values["confirmed_missing"] > values["missing_evidence_count"]:
        raise ValueError("confirmed missing count requires separate missing evidence")

    if values["encrypted_evidence_count"] > values["snapshot_total"]:
        raise ValueError("encrypted evidence count cannot exceed the snapshot denominator")
    if values["confirmed_encrypted_only"] > values["encrypted_evidence_count"]:
        raise ValueError("confirmed encrypted-only count requires separate evidence")

    if values["feedback_records"] > values["collection_rounds"]:
        raise ValueError("feedback records cannot exceed collection rounds")
    if values["distinct_songs"] > values["feedback_records"]:
        raise ValueError("distinct songs cannot exceed feedback records")
    if values["directional_records"] > values["feedback_records"]:
        raise ValueError("directional records cannot exceed feedback records")

    response_classes = (
        values["directional_records"]
        + values["unordered_all_selected_records"]
        + values["empty_selection_records"]
    )
    if response_classes != values["feedback_records"]:
        raise ValueError("feedback response classes must match the feedback denominator")

    return values


def main(stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> int:
    """Validate one JSON object from stdin and print its anonymous summary."""

    try:
        payload = json.load(stdin)
        result = audit_counts(payload)
    except (json.JSONDecodeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(result, ensure_ascii=False, sort_keys=True), file=stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
