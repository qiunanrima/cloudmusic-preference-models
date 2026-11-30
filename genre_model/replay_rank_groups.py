"""Select fixed top-k groups from supplied scores, using only the standard library.

Rows are mappings such as {"id": "item-01", "baseline": 0.8, "replay": 0.9}.
Only IDs and the explicitly requested score fields affect membership. All other
fields, including outcomes and coverage, are ignored.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from decimal import Decimal
from itertools import combinations
from math import isfinite
from numbers import Rational, Real
from typing import TypedDict


class PairCounts(TypedDict):
    shared: int
    only_a: int
    only_b: int


class RankGroupsResult(TypedDict):
    memberships: dict[str, set[str]]
    pairwise: dict[tuple[str, str], PairCounts]


def _validate_score(score: object, row_index: int, method: str) -> None:
    label = f"rows[{row_index}][{method!r}]"
    if isinstance(score, bool) or not isinstance(score, (Real, Decimal)):
        raise TypeError(f"{label} must be a real numeric score, excluding bool")

    # Do not convert scores to float: large finite integers, fractions and
    # decimals can overflow, and conversion can erase differences in rank.
    if isinstance(score, Decimal):
        finite = score.is_finite()
    elif isinstance(score, Rational):
        finite = True
    else:
        finite = isfinite(score)
    if not finite:
        raise ValueError(f"{label} must be finite")


def rank_groups(
    rows: Iterable[Mapping[str, object]], methods: Iterable[str], k: int = 50
) -> RankGroupsResult:
    """Return independently ranked membership sets and pairwise cardinalities.

    Each row must have a unique string ``id`` and a finite real numeric score
    under every requested method name. Python real numbers and Decimal scores
    are accepted; booleans and numeric strings are rejected. IDs are opaque:
    no parsing, trimming, normalization or case folding is performed.

    ``methods`` must be a nonempty iterable of unique nonempty strings other
    than the reserved field name ``id``. ``k`` must be a nonnegative integer
    (not bool). Each group contains min(k, number of rows) IDs, ordered for
    selection by descending supplied score, then ascending Python string order
    of ID. Inputs are read once into a snapshot and are never mutated.

    The result has two keys:

    * ``memberships``: method -> set of selected IDs.
    * ``pairwise``: (a, b) -> {"shared": int, "only_a": int, "only_b": int},
      for each unordered pair in the supplied method order. Counts refer to
      intersection, a minus b, and b minus a, respectively.

    Empty rows and k=0 produce empty sets and zero counts. Missing fields,
    duplicate IDs/methods and invalid values raise ValueError; invalid types
    raise TypeError. Validation includes rows outside the selected groups.
    """
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer, excluding bool")
    if k < 0:
        raise ValueError("k must be nonnegative")

    if isinstance(methods, (str, bytes)):
        raise TypeError("methods must be an iterable of method names")
    try:
        method_names = tuple(methods)
    except TypeError as exc:
        raise TypeError("methods must be an iterable of method names") from exc
    if not method_names:
        raise ValueError("methods must not be empty")
    seen_methods: set[str] = set()
    for method in method_names:
        if not isinstance(method, str):
            raise TypeError("each method name must be a string")
        if not method or method == "id":
            raise ValueError("method names must be nonempty and cannot be 'id'")
        if method in seen_methods:
            raise ValueError(f"duplicate method name: {method!r}")
        seen_methods.add(method)

    if isinstance(rows, (str, bytes, Mapping)):
        raise TypeError("rows must be an iterable of row mappings")
    try:
        row_iterator = iter(rows)
    except TypeError as exc:
        raise TypeError("rows must be an iterable of row mappings") from exc

    seen_ids: set[str] = set()
    snapshot: list[tuple[str, tuple[Real | Decimal, ...]]] = []
    for row_index, row in enumerate(row_iterator):
        if not isinstance(row, Mapping):
            raise TypeError(f"rows[{row_index}] must be a mapping")
        if "id" not in row:
            raise ValueError(f"rows[{row_index}] is missing 'id'")
        row_id = row["id"]
        if not isinstance(row_id, str):
            raise TypeError(f"rows[{row_index}]['id'] must be a string")
        if row_id in seen_ids:
            raise ValueError(f"duplicate row id: {row_id!r}")
        seen_ids.add(row_id)

        scores = []
        for method in method_names:
            if method not in row:
                raise ValueError(f"rows[{row_index}] is missing score {method!r}")
            score = row[method]
            _validate_score(score, row_index, method)
            scores.append(score)
        snapshot.append((row_id, tuple(scores)))

    # A stable descending score sort preserves this ascending ID order for
    # ties. Comparing scores directly also avoids rounding Decimal negation.
    snapshot.sort(key=lambda item: item[0])
    memberships: dict[str, set[str]] = {}
    for column, method in enumerate(method_names):
        ranked = sorted(snapshot, key=lambda item: item[1][column], reverse=True)
        memberships[method] = {row_id for row_id, _ in ranked[:k]}

    pairwise: dict[tuple[str, str], PairCounts] = {}
    for a, b in combinations(method_names, 2):
        group_a, group_b = memberships[a], memberships[b]
        pairwise[a, b] = {
            "shared": len(group_a & group_b),
            "only_a": len(group_a - group_b),
            "only_b": len(group_b - group_a),
        }

    return {"memberships": memberships, "pairwise": pairwise}
