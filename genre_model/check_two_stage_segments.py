"""Compare two-stage excerpt selection with scoring every window at full budget."""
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
            used = np.random.default_rng(seed).choice(remaining, 256, replace=False)
            remaining = np.setdiff1d(remaining, used)
        names = data["files"][remaining]
    indices, windows = zip(*matched_windows(names))
    np.testing.assert_array_equal(indices, np.arange(len(names)))
    assert len(set(names)) == 310
    x = np.stack(windows)
    rows = np.arange(len(x))
    compute = scorer("RelativeDiff", torch.device("cuda"))
    torch.set_num_threads(4)
    compute(x[0], antithetic=True)
    for i, seed in enumerate((2026, 2027, 2028, 2029)):
        for staged in ((False, True) if i % 2 == 0 else (True, False)):
            torch.cuda.synchronize()
            start = perf_counter()
            scores = compute(x.reshape(-1, 1024), seed=seed, repeats=4 if staged else 8,
                             antithetic=True).reshape(-1, 15)
            if staged:
                top = np.argsort(-scores, axis=1, kind="stable")[:, :2]
                # Sort temporally so final ties prefer the same position as full argmax.
                shortlist = np.sort(top, axis=1)
                refined = compute(x[rows[:, None], shortlist].reshape(-1, 1024), seed=seed,
                                  repeats=8, antithetic=True).reshape(-1, 2)
                selected = shortlist[rows, refined.argmax(axis=1)]
            else:
                full = scores
            torch.cuda.synchronize()
            print(seed, "staged" if staged else "full", round(perf_counter() - start, 3), flush=True)
        peak = full.argmax(axis=1)
        np.testing.assert_allclose(refined, full[rows[:, None], shortlist], atol=1e-6, rtol=0)
        print("matches before/after", (top[:, 0] == peak).sum(), (selected == peak).sum(),
              "worst full-score loss", (full[rows, peak] - full[rows, selected]).max(), flush=True)


if __name__ == "__main__":
    main()
