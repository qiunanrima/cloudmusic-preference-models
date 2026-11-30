"""Anonymous overlap counts and sharp bounds for removing prior-class hits."""


def summarize(left, right, known_prior, known_other, hits=None):
    """Return counts only; optional ``hits`` identifies the actual top hits.

    The original difference is left hits minus right hits. The correction is
    corrected minus original when removing only known-prior hits, with no refill.
    Unknown keys contribute to counts but are never eligible for removal.
    """
    left, right, known_prior, known_other = map(
        set, (left, right, known_prior, known_other)
    )
    if known_prior & known_other:
        raise ValueError("Known classes must be disjoint.")

    groups = {
        "shared": left & right,
        "left_only": left - right,
        "right_only": right - left,
    }
    result = {
        label: {
            "total": len(keys),
            "known_prior": len(keys & known_prior),
            "known_other": len(keys & known_other),
            "unknown": len(keys - known_prior - known_other),
        }
        for label, keys in groups.items()
    }
    result["interval"] = (
        -result["left_only"]["known_prior"],
        result["right_only"]["known_prior"],
    )
    if hits is not None:
        hits = set(hits) & known_prior
        result["realized_correction"] = len(hits & groups["right_only"]) - len(
            hits & groups["left_only"]
        )
    return result
