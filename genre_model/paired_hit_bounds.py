"""Compute sharp bounds for a paired top-50 hit-count difference.

The frozen phase and fixed rankings share 37 tracks and have 13 exclusive
tracks each.  Shared tracks contribute the same indicator to both hit counts,
so only the two exclusive groups are needed for the difference.
"""

from __future__ import annotations

import argparse
import json
from typing import Sequence


GROUP_SIZE = 13


def _validate_count(name: str, value: int) -> int:
    """Validate one count without accepting bools or non-integral values."""

    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if not 0 <= value <= GROUP_SIZE:
        raise ValueError(f"{name} must be between 0 and {GROUP_SIZE}")
    return value


def calculate_bounds(
    phase_confirmed: int,
    phase_unresolved: int,
    fixed_confirmed: int,
    fixed_unresolved: int,
) -> dict[str, int]:
    """Return sharp inclusive bounds for phase hits minus fixed hits.

    ``confirmed`` is the number of definitely new tracks in an exclusive
    group.  ``unresolved`` is the number whose new/not-new status is not yet
    known.  Thus a group's actual hit count is independently in
    ``[confirmed, confirmed + unresolved]``.  The remaining tracks are known
    not to be new.
    """

    values = {
        "phase_confirmed": phase_confirmed,
        "phase_unresolved": phase_unresolved,
        "fixed_confirmed": fixed_confirmed,
        "fixed_unresolved": fixed_unresolved,
    }
    for name, value in values.items():
        _validate_count(name, value)

    for method in ("phase", "fixed"):
        confirmed = values[f"{method}_confirmed"]
        unresolved = values[f"{method}_unresolved"]
        if confirmed + unresolved > GROUP_SIZE:
            raise ValueError(
                f"{method}_confirmed + {method}_unresolved must be at most {GROUP_SIZE}"
            )

    phase_min = phase_confirmed
    phase_max = phase_confirmed + phase_unresolved
    fixed_min = fixed_confirmed
    fixed_max = fixed_confirmed + fixed_unresolved
    return {
        "group_size": GROUP_SIZE,
        "phase_min": phase_min,
        "phase_max": phase_max,
        "fixed_min": fixed_min,
        "fixed_max": fixed_max,
        "difference_min": phase_min - fixed_max,
        "difference_max": phase_max - fixed_min,
    }


# Descriptive alias for callers that prefer the CLI's terminology.
aggregate_bounds = calculate_bounds


def _integer(text: str) -> int:
    """argparse converter that rejects floats and other non-integers."""

    try:
        return int(text, 10)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from exc


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Bound newly collected top-50 hits for frozen phase minus fixed "
            "ranks. Counts are phase-confirmed, phase-unresolved, "
            "fixed-confirmed, fixed-unresolved."
        )
    )
    parser.add_argument(
        "counts",
        nargs="*",
        type=_integer,
        metavar="COUNT",
        help="four counts in the order phase-confirmed phase-unresolved fixed-confirmed fixed-unresolved",
    )
    parser.add_argument(
        "--phase-confirmed",
        "--phase-confirmed-new",
        dest="phase_confirmed",
        type=_integer,
        help="confirmed new hits in the phase-only group",
    )
    parser.add_argument(
        "--phase-unresolved",
        dest="phase_unresolved",
        type=_integer,
        help="unresolved tracks in the phase-only group",
    )
    parser.add_argument(
        "--fixed-confirmed",
        "--fixed-confirmed-new",
        dest="fixed_confirmed",
        type=_integer,
        help="confirmed new hits in the fixed-only group",
    )
    parser.add_argument(
        "--fixed-unresolved",
        dest="fixed_unresolved",
        type=_integer,
        help="unresolved tracks in the fixed-only group",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit a machine-readable JSON result",
    )
    args = parser.parse_args(argv)

    named = (
        args.phase_confirmed,
        args.phase_unresolved,
        args.fixed_confirmed,
        args.fixed_unresolved,
    )
    if args.counts and any(value is not None for value in named):
        parser.error("use either four positional counts or the named count options, not both")
    if args.counts:
        if len(args.counts) != 4:
            parser.error("expected exactly four positional counts")
        (
            args.phase_confirmed,
            args.phase_unresolved,
            args.fixed_confirmed,
            args.fixed_unresolved,
        ) = args.counts
    elif any(value is None for value in named):
        parser.error(
            "provide four positional counts or all of --phase-confirmed, "
            "--phase-unresolved, --fixed-confirmed, and --fixed-unresolved"
        )
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        result = calculate_bounds(
            args.phase_confirmed,
            args.phase_unresolved,
            args.fixed_confirmed,
            args.fixed_unresolved,
        )
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from exc

    if args.json:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    else:
        print(
            f"phase exclusive hits: [{result['phase_min']}, {result['phase_max']}]"
        )
        print(
            f"fixed exclusive hits: [{result['fixed_min']}, {result['fixed_max']}]"
        )
        print(
            "phase minus fixed: "
            f"[{result['difference_min']}, {result['difference_max']}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
