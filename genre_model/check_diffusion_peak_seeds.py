"""Test sensitivity of each track's top-scored window to diffusion sampling noise."""
import argparse
from itertools import combinations

import numpy as np
import torch
from scipy.stats import hypergeom, rankdata

from benchmark_window_rerank import scorer
from check_holdout_cache_transfer import matched_windows
from export_128k_comparison import OUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer", action="store_true", help="Validate a one-or-two window shortlist on other files")
    transfer = parser.parse_args().transfer
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as data:
        selected = np.random.default_rng(731).choice(len(data["files"]), 256, replace=False)
        if transfer:
            remaining = np.setdiff1d(np.arange(len(data["files"])), selected)
            selected = np.random.default_rng(732).choice(remaining, 256, replace=False)
        names, archived = data["files"][selected], data["diffusion"][selected]
    rows = list(matched_windows(names))
    np.testing.assert_array_equal([i for i, _ in rows], np.arange(len(names)))
    x = np.stack([w for _, w in rows]).reshape(-1, 1024)
    compute = scorer("RelativeDiff", torch.device("cuda"))
    scores = {seed: compute(x, seed=seed).reshape(-1,15) for seed in (2026,2027,2028)}
    np.testing.assert_allclose(scores[2026], archived, atol=1e-6, rtol=0)
    peaks = {seed: s.argmax(axis=1) for seed,s in scores.items()}
    stable = (peaks[2026]==peaks[2027]) & (peaks[2026]==peaks[2028])
    print("three-way identical", stable.sum(), "/", len(names))
    for a,b in combinations(scores,2):
        ra, rb = [rankdata(scores[seed],axis=1)-8 for seed in (a,b)]
        rho = (ra*rb).sum(axis=1)/(np.linalg.norm(ra,axis=1)*np.linalg.norm(rb,axis=1))
        print(a,b,"identical", (peaks[a]==peaks[b]).sum(), "median rho",np.median(rho))
    ordered = np.sort(scores[2026],axis=1)
    margin = ordered[:,-1]-ordered[:,-2]
    median = 0.005161606706678867 if transfer else np.median(margin)
    for mask in (margin<=median, margin>median):
        print("margin threshold", median, "stable / stratum",stable[mask].sum(),mask.sum())
    if transfer:
        order = np.argsort(-scores[2026], axis=1, kind="stable")
        windows = x.reshape(len(names), 15, 1024)
        ids = np.arange(len(names))
        pair_cos = (windows[ids,order[:,0]] * windows[ids,order[:,1]]).sum(axis=1)
        similar = pair_cos >= 0.98207708  # 95th percentile in the 3,266-track cosine audit
        removed = (margin<=median) & similar
        print("ambiguous top-two cosine q25/median/q75", np.quantile(pair_cos[margin<=median],[.25,.5,.75]),
              "high cosine pairs", removed.sum(), "adjacent among those",
              (removed & (np.abs(order[:,0]-order[:,1])==1)).sum())
        totals = {}
        for name, give_two in (("one", np.zeros(len(names), dtype=bool)),
                               ("adaptive", margin<=median), ("filtered", (margin<=median) & ~similar),
                               ("two", np.ones(len(names), dtype=bool))):
            covered = [(order[:,0]==peaks[seed]) | (give_two & (order[:,1]==peaks[seed])) for seed in (2027,2028)]
            totals[name] = int((covered[0]&covered[1]).sum())
            print(name, "mean list size", 1+give_two.mean(), "coverage counts", [c.sum() for c in covered],
                  "both", (covered[0]&covered[1]).sum())
        # An extra slot changes both-seed coverage only on recoverable tracks.
        extras = int((margin <= median).sum())
        recoverable = totals["two"] - totals["one"]
        null = hypergeom(len(names), recoverable, extras)
        print("uniform allocation, expected coverage", totals["one"] + null.mean(),
              "central 95% allocation range", totals["one"] + null.ppf([.025,.975]),
              "recovered by margin / recoverable", totals["adaptive"]-totals["one"], recoverable)


if __name__ == "__main__":
    main()
