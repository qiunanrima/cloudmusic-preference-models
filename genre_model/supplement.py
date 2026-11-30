"""Append one method's scores to a copied JSON result dictionary."""

import math
from collections.abc import Mapping
from copy import deepcopy


def _finite_float(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Scores must be finite numbers.")
    try:
        result = float(value)
    except (OverflowError, ValueError):
        raise ValueError("Scores must be finite numbers.") from None
    if not math.isfinite(result):
        raise ValueError("Scores must be finite numbers.")
    return result


def extend(original, scores):
    """Return a deep copy with ``october_knn`` and its scores appended.

    ``original`` must contain ``methods``, ``songs``, and ``baseline``.
    Each song row is a nonblank string key followed by one finite number
    per existing method. ``scores`` maps exactly those keys to finite
    numbers. Baseline and other metadata are copied without modification.
    Invalid inputs raise ValueError without including input values.
    """
    if not isinstance(original, dict) or not {
        "methods", "songs", "baseline"
    }.issubset(original):
        raise ValueError("Required result fields are missing or invalid.")
    methods = original["methods"]
    songs = original["songs"]
    if not isinstance(methods, list) or any(
        not isinstance(method, str) or not method.strip() for method in methods
    ):
        raise ValueError("Methods must be a list of nonblank strings.")
    if len(set(methods)) != len(methods) or "october_knn" in methods:
        raise ValueError("Duplicate methods are not allowed.")
    if not isinstance(songs, list) or not isinstance(scores, Mapping):
        raise ValueError("Song rows or score mapping are invalid.")

    keys = set()
    for row in songs:
        if not isinstance(row, list) or len(row) != len(methods) + 1:
            raise ValueError("Song rows must match the method count.")
        key = row[0]
        if not isinstance(key, str) or not key.strip() or key in keys:
            raise ValueError("Song keys must be nonblank and unique.")
        keys.add(key)
        for value in row[1:]:
            _finite_float(value)
    if set(scores) != keys:
        raise ValueError("Score keys must exactly match song keys.")

    additions = [_finite_float(scores[row[0]]) for row in songs]
    result = deepcopy(original)
    result["methods"].append("october_knn")
    for row, value in zip(result["songs"], additions):
        row.append(value)
    return result
