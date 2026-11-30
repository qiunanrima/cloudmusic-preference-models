"""Measure agreement on the highest-scored window, controlling for position bias."""
import numpy as np
from scipy.stats import rankdata

from export_128k_comparison import OUT


def main():
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as data:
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


if __name__ == "__main__":
    main()
