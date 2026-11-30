"""Time reduced-budget excerpt selection against an independent-noise reference."""
from time import perf_counter

import numpy as np
import torch

from benchmark_window_rerank import scorer
from check_holdout_cache_transfer import matched_windows
from export_128k_comparison import OUT


def main():
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as data:
        remaining = np.arange(len(data["files"]))
        for seed in range(731, 737):
            selected = np.random.default_rng(seed).choice(remaining, 256, replace=False)
            remaining = np.setdiff1d(remaining, selected)
        names = data["files"][selected]
        archived = data["diffusion"][selected]
    indices, windows = zip(*matched_windows(names))
    np.testing.assert_array_equal(indices, np.arange(len(names)))
    x = np.stack(windows).reshape(-1, 1024)
    torch.set_num_threads(4)
    compute = scorer("RelativeDiff", torch.device("cuda"))
    reference = compute(x, seed=2040, repeats=64).reshape(-1, 15).argmax(axis=1)
    configs = [(False, 8), (True, 8), (True, 4)]
    times = {c: [] for c in configs}
    peaks = {c: [] for c in configs}
    for i, seed in enumerate((2026, 2027, 2028)):
        for paired, repeats in configs[i:] + configs[:i]:
            torch.cuda.synchronize()
            start = perf_counter()
            scores = compute(x, seed=seed, repeats=repeats, antithetic=paired).reshape(-1, 15)
            torch.cuda.synchronize()
            times[paired, repeats].append(perf_counter() - start)
            if not paired and seed == 2026:
                np.testing.assert_allclose(scores, archived, atol=1e-6, rtol=0)
            peaks[paired, repeats].append(scores.argmax(axis=1))
    for config in configs:
        a, b, c = peaks[config]
        print(config, "seconds", np.round(times[config], 3), "three-way stable",
              ((a == b) & (b == c)).sum(), "agree with reference",
              [int((p == reference).sum()) for p in peaks[config]])


if __name__ == "__main__":
    main()
