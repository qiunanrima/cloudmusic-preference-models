"""Compare aligned excerpt cosine with every circular shift on high-cosine tracks."""
from itertools import combinations

import numpy as np

from check_discovery_ranks import discovery_scores
from check_holdout_cache_transfer import matched_windows
from check_interleaved_discovery import interleave


def main():
    names, _, scores = discovery_scores()
    indices, windows = zip(*matched_windows(names))
    np.testing.assert_array_equal(indices, np.arange(len(names)))
    x = np.stack(windows)
    mean = x.mean(axis=1)
    mean /= np.linalg.norm(mean, axis=1, keepdims=True)
    sim = mean @ mean.T
    a, b = np.triu_indices(len(names), 1)
    high = sim[a, b] >= np.quantile(sim[a, b], .999)
    four, single, ar = [np.lexsort((names, -s)) for s in scores]
    listed = set()
    for order in (four, single, ar, interleave(four, ar), interleave(single, ar)):
        listed.update(combinations(sorted(order[:50]), 2))
    x /= np.linalg.norm(x, axis=2, keepdims=True)
    pos = np.arange(15)
    measures, shortlist = [], []
    for i, j in zip(a[high], b[high]):
        block = x[i] @ x[j].T
        shifts = block[pos, (pos + pos[:, None]) % 15].mean(axis=1)
        measures.append([shifts[0], shifts[0] - shifts[1:].mean(),
                         shifts[0] >= shifts[1:].max()])
        shortlist.append((i, j) in listed)
    all_rows = np.array(measures)
    for name, rows in (("all high", all_rows), ("top50 high", all_rows[shortlist])):
        print(name, len(rows), "aligned cosine and gain q10/50/90",
              np.quantile(rows[:, :2], [.1, .5, .9], axis=0),
              "aligned best including ties", rows[:, 2].sum())


if __name__ == "__main__":
    main()
