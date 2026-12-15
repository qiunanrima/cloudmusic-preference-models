"""Compare audio, ABC slots and their concatenation on the fixed blind LOSO sample."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import json
from pathlib import Path
import sys

import numpy as np

import benchmark_blind_pairwise_loso as loso


NUMERIC = Path("F:/CloudMusic/genre_model/outputs/blind_loso_numeric_private.npz")
SONGS = 60
PAIRS = 132


def load_fixed():
    with np.load(NUMERIC, allow_pickle=False) as data:
        # The shared validator requires a fourth matrix for the old comparator.
        # Supply a placeholder so no previous model's scores are read.
        groups, audio, pairs, _ = loso.validate_numeric_inputs(
            data["song_group"], data["clip_unit_vectors"], data["pair_endpoints"],
            np.zeros((SONGS, 3)))
    if (audio.shape != (SONGS, 3, 1024) or np.unique(groups).size != SONGS
            or len(pairs) != PAIRS or np.unique(pairs[:, 0]).size != SONGS):
        raise loso.Invalid("unexpected fixed sample coverage")
    unordered = np.column_stack((pairs[:, 0], np.sort(pairs[:, 1:], axis=1)))
    if len(np.unique(unordered, axis=0)) != PAIRS:
        raise loso.Invalid("repeated strict pair within a song")
    return groups, audio, pairs


def shared_vectors(audio):
    """Count distinct exact vectors present in more than one source row."""
    _, codes = np.unique(audio.reshape(-1, audio.shape[-1]), axis=0, return_inverse=True)
    present = np.zeros((len(audio), codes.size), dtype=bool)
    present[np.arange(len(audio))[:, None], codes.reshape(-1, 3)] = True
    return int(np.count_nonzero(present.sum(axis=0) > 1))


def directed_counts(pairs):
    counts = np.zeros((3, 3), dtype=int)
    np.add.at(counts, (pairs[:, 1], pairs[:, 2]), 1)
    return {f"{left}>{right}": int(counts[i, j])
            for i, left in enumerate("ABC") for j, right in enumerate("ABC") if i != j}


def estimate(values, draws):
    means = values[draws].mean(axis=1)
    return {"mean": float(values.mean()),
            "bootstrap_95": np.percentile(means, [2.5, 97.5]).tolist()}


def evaluate(groups, audio, pairs):
    n = len(groups)
    slots = np.broadcast_to(np.eye(3, dtype=audio.dtype), (n, 3, 3))
    features = {"audio": audio, "slot": slots,
                "audio_slot": np.concatenate((audio, slots), axis=2)}
    # Each row is a distinct source. Keep NPZ row order even for unsorted group IDs.
    local_pairs = [pairs[pairs[:, 0] == row, 1:] for row in range(n)]
    per_song = {}
    for name, vectors in features.items():
        scores = loso.fit_leave_one_source_out(groups, vectors, pairs)
        per_song[name] = np.array([loso.pair_concordance(scores[row], endpoints)
                                   for row, endpoints in enumerate(local_pairs)])

    draws = np.random.default_rng(2026).integers(0, n, size=(10_000, n))
    methods = {name: estimate(values, draws) for name, values in per_song.items()}
    comparisons = {}
    for name in ("audio", "audio_slot"):
        delta = per_song[name] - per_song["slot"]
        comparisons[f"{name}_minus_slot"] = {
            **estimate(delta, draws),
            "wins": int(np.count_nonzero(delta > 0)),
            "ties": int(np.count_nonzero(delta == 0)),
            "losses": int(np.count_nonzero(delta < 0)),
        }
    return {"songs": n, "strict_pairs": len(pairs), "directions": directed_counts(pairs),
            "exact_vectors_across_songs": shared_vectors(audio),
            "methods": methods, "comparisons": comparisons}


def main(argv=None):
    loso.PublicParser(description=__doc__).parse_args(argv)
    try:
        with redirect_stdout(None), redirect_stderr(None):
            summary = json.dumps(evaluate(*load_fixed()), allow_nan=False)
    except Exception:
        print("Blind slot evaluation failed. Private details suppressed.", file=sys.stderr)
        return 1
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
