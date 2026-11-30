"""Repeated subset selection and transfer for fixed diffusion window positions."""
from itertools import combinations

import numpy as np

from check_discovery_window_cohesion import OUT


def main():
    triples = np.array(list(combinations(range(15), 3)))
    mid, = np.flatnonzero((triples == [2, 7, 12]).all(axis=1))
    pools = []
    for filename, key in (("outside_ar_diffusion_full_20261130.npz", "diffusion"),
                          ("archive_windows_20261130.npz", "RelativeDiff")):
        with np.load(OUT / filename) as d:
            w = d[key].astype(np.float64)
            errors = abs(w[:, triples].mean(axis=2) - w.mean(axis=1, keepdims=True))
            pools.append((d["files"], errors))
    assert set(pools[0][0]).isdisjoint(pools[1][0])
    for source, (_, errors) in enumerate(pools):
        other = pools[1-source][1].mean(axis=0)
        for count in sorted({180, len(errors)//2}):
            rng = np.random.default_rng(731)
            picks, gains = [], []
            for _ in range(500):
                order = rng.permutation(len(errors))
                train = errors[order[:count]].mean(axis=0)
                chosen = train.argmin()
                hold = errors[order[count:]][:, [mid, chosen]].mean(axis=0)
                picks.append(chosen)
                gains.append([1-train[chosen]/train[mid], 1-hold[1]/hold[0], 1-other[chosen]/other[mid]])
            freq = np.bincount(picks, minlength=len(triples))
            mode = freq.argmax()
            gains = 100*np.array(gains)
            print("pool/sample", source, count, "unique / mode / count", (freq>0).sum(), triples[mode]+1, freq[mode])
            print("gain percentiles 10/50/90 (train, held, transferred)", np.quantile(gains, [.1,.5,.9], axis=0))
            print("strict improvements", (gains > 0).sum(axis=0))


if __name__ == "__main__":
    main()
