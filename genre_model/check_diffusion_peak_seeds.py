"""Test sensitivity of each track's top-scored window to diffusion sampling noise."""
from itertools import combinations

import numpy as np
import torch
from scipy.stats import rankdata

from benchmark_window_rerank import scorer
from check_holdout_cache_transfer import matched_windows
from export_128k_comparison import OUT


def main():
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as data:
        selected = np.random.default_rng(731).choice(len(data["files"]), 256, replace=False)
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
    median = np.median(margin)
    for mask in (margin<=median, margin>median):
        print("archived margin median", median, "stable / stratum",stable[mask].sum(),mask.sum())


if __name__ == "__main__":
    main()
