"""Measure agreement on the highest-scored window, controlling for position bias."""
import numpy as np
from scipy.stats import rankdata

from export_128k_comparison import OUT
from check_holdout_cache_transfer import matched_windows


def main():
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as data:
        names = data["files"]
        diffusion, ar = data["diffusion"], data["ar"]
        assert diffusion.shape == ar.shape == (len(set(data["files"])), 15)
    assert np.isfinite(diffusion).all() and np.isfinite(ar).all()
    peaks = []
    for name, scores in (("diffusion", diffusion), ("AR", ar)):
        peaks.append(scores.argmax(axis=1))
        print(name, "tied maxima", ((scores == scores.max(axis=1,keepdims=True)).sum(axis=1)>1).sum())
    first, second = peaks
    n = len(first)
    actual = np.abs(first-second)
    counts = np.outer(np.bincount(first,minlength=15), np.bincount(second,minlength=15))
    gaps = np.abs(np.arange(15)[:,None]-np.arange(15))
    for max_gap in (0,1):
        hits = int((actual<=max_gap).sum())
        unrelated = (counts[gaps<=max_gap].sum()-hits)/(n*(n-1))
        print(max_gap, "same song", hits, n, hits/n, "all distinct-song pairings", unrelated)
    a, b = [rankdata(x, axis=1) for x in (diffusion,ar)]
    a -= a.mean(axis=1,keepdims=True)
    b -= b.mean(axis=1,keepdims=True)
    denom = np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    assert (denom>0).all()
    rho = (a*b).sum(axis=1)/denom
    print("within-song rank correlation q25/median/q75", np.quantile(rho,[.25,.5,.75]),
          "fraction positive", (rho>0).mean())
    selected, differences, wins = [], [], []
    no_control = 0
    for i, x in matched_windows(names):
        lo, hi = sorted((first[i], second[i]))
        if lo == hi:
            continue
        lag = hi-lo
        same_lag = np.diagonal(x @ x.T, offset=lag)
        value = same_lag[lo]
        selected.append(value)
        controls = np.delete(same_lag, lo)
        if not len(controls):
            no_control += 1
            continue
        differences.append(value-controls.mean())
        wins.append(np.mean((controls<value)+.5*(controls==value)))
    assert len(selected) == np.count_nonzero(actual)
    print("distinct peaks",len(selected),"q05/median/q95",np.quantile(selected,[.05,.5,.95]),
          "below .7",np.mean(np.array(selected)<.7))
    print("no comparator",no_control,"eligible",len(wins),"mean paired difference",np.mean(differences),
          "mean comparison win fraction",np.mean(wins))
    rng = np.random.default_rng(731)
    means = [np.mean(rng.choice(wins,len(wins),replace=True)) for _ in range(2000)]
    print("song-bootstrap win interval", np.quantile(means,[.025,.975]))


if __name__ == "__main__":
    main()
