"""Compare artist coverage of fixed-size discovery lists from frozen rankings."""
from itertools import combinations

import numpy as np

from audit_outside_artists import credits
from check_discovery_ranks import discovery_scores
from check_interleaved_discovery import interleave
from export_128k_comparison import OUT, readrows


def main():
    names, y, scores = discovery_scores()
    audit = readrows(OUT / "outside_artist_audit_full_20261130.csv")
    np.testing.assert_array_equal([r["file"] for r in audit], names)
    group = np.array([r["artist_group"] for r in audit])
    artists = [credits(n) for n in names]

    def measure(indices):
        known = [artists[i] for i in indices if artists[i]]
        return [len(set().union(*known)), sum(bool(a & b) for a, b in combinations(known, 2)),
                int((group[indices] == "unseen").sum()), len(indices) - len(known)]

    four, single, ar = [np.lexsort((names, -s)) for s in scores]
    for method, rank in (("four", four), ("single", single), ("AR", ar),
                         ("four+AR", interleave(four, ar)), ("AR+four", interleave(ar, four)),
                         ("single+AR", interleave(single, ar)), ("AR+single", interleave(ar, single))):
        idx = rank[:50]
        print(method, "distinct, overlapping pairs, unseen tracks, unknown", measure(idx),
              "hit groups", group[idx[y[idx]]].tolist())
    rng = np.random.default_rng(731)
    random = [measure(rng.choice(len(names), 50, replace=False)) for _ in range(2000)]
    print("random quantiles", np.quantile(random, [.025, .5, .975], axis=0))


if __name__ == "__main__":
    main()
