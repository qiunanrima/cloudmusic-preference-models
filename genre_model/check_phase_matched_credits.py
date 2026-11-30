"""Compare phase errors using the same distribution of exact credit sets."""
from collections import defaultdict

import numpy as np

from audit_outside_artists import OUT, credits


def main():
    pools = []
    for filename, key in (("outside_ar_diffusion_full_20261130.npz", "diffusion"),
                          ("archive_windows_20261130.npz", "RelativeDiff")):
        with np.load(OUT / filename) as d:
            names, scores = d["files"], d[key]
        groups = defaultdict(list)
        for i, name in enumerate(names):
            credit = tuple(sorted(credits(name)))
            if credit:
                groups[credit].append(i)
        phases = np.column_stack([scores[:, i::5].mean(axis=1) for i in range(5)])
        pools.append((groups, abs(phases - scores.mean(axis=1, keepdims=True)), names))
    assert set(pools[0][2]).isdisjoint(pools[1][2])
    shared = sorted(pools[0][0].keys() & pools[1][0].keys())
    assert shared
    gaps = []
    print("shared credits", len(shared))
    for groups, errors, names in pools:
        cells = [errors[groups[k]] for k in shared]
        means = np.stack([c.mean(axis=0) for c in cells])
        print("matched/total", sum(map(len, cells)), len(names))
        for label, avg in (("all", errors.mean(axis=0)), ("matched songs", np.concatenate(cells).mean(axis=0)),
                           ("matched credits", means.mean(axis=0))):
            print(label, avg, "late minus early", avg[3]-avg[1])
        gaps.append(means[:, 3] - means[:, 1])
    delta = gaps[1] - gaps[0]
    rng = np.random.default_rng(731)
    boot = delta[rng.integers(len(delta), size=(5000, len(delta)))].mean(axis=1)
    print("matched favorite minus outside gap / interval", delta.mean(), np.quantile(boot, [.025,.975]))


if __name__ == "__main__":
    main()
