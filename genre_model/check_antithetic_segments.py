"""Measure peak repeatability and agreement with a higher-budget reference."""
import numpy as np
import torch

from benchmark_window_rerank import scorer
from check_holdout_cache_transfer import matched_windows
from export_128k_comparison import OUT


def main():
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as data:
        remaining = np.arange(len(data["files"]))
        for seed in (731, 732):
            previous = np.random.default_rng(seed).choice(remaining, 256, replace=False)
            remaining = np.setdiff1d(remaining, previous)
        selected = np.random.default_rng(733).choice(remaining, 256, replace=False)
        names, archived = data["files"][selected], data["diffusion"][selected]
    indices, windows = zip(*matched_windows(names))
    np.testing.assert_array_equal(indices, np.arange(len(names)))
    x = np.stack(windows).reshape(-1, 1024)
    torch.set_num_threads(4)
    compute = scorer("RelativeDiff", torch.device("cuda"))
    ref = compute(x, seed=2030, repeats=32, antithetic=True).reshape(-1, 15).argmax(axis=1)
    stable = []
    for paired in (False, True):
        peaks = []
        for seed in (2026, 2027, 2028):
            scores = compute(x, seed=seed, repeats=8, antithetic=paired).reshape(-1, 15)
            if not paired and seed == 2026:
                np.testing.assert_allclose(scores, archived, atol=1e-6, rtol=0)
            peaks.append(scores.argmax(axis=1))
        stable.append((peaks[0] == peaks[1]) & (peaks[1] == peaks[2]))
        print(paired, "three-seed stable", stable[-1].sum(), "reference overlap",
              [int((p == ref).sum()) for p in peaks], flush=True)
    print("gained/lost stability", (stable[1] & ~stable[0]).sum(), (stable[0] & ~stable[1]).sum())


if __name__ == "__main__":
    main()
