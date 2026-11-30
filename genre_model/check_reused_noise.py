"""Validate refinement by continuing the coarse noise sequence on three finalists."""
from time import perf_counter

import numpy as np
import torch

from benchmark_window_rerank import scorer
from check_holdout_cache_transfer import matched_windows
from check_two_stage_shortlists import listening_lists
from export_128k_comparison import OUT


def main():
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as data:
        names = np.random.default_rng(910).choice(data["files"], 310, replace=False)
    indices, windows = zip(*matched_windows(names))
    np.testing.assert_array_equal(indices, np.arange(len(names)))
    x = np.stack(windows)
    torch.set_num_threads(4)
    compute = scorer("RelativeDiff", torch.device("cuda"))
    compute(x[0], antithetic=True)
    for i, seed in enumerate((2026, 2027, 2028, 2029)):
        results = {}
        for reuse in ((False, True) if i % 2 == 0 else (True, False)):
            torch.cuda.synchronize()
            start = perf_counter()
            coarse = compute(x.reshape(-1, 1024), seed=seed, repeats=4,
                             antithetic=True).reshape(-1, 15)
            pos = np.sort(np.argsort(-coarse, axis=1, kind="stable")[:, :3], axis=1)
            selected = x[np.arange(len(x))[:, None], pos].reshape(-1, 1024)
            refined = compute(selected, seed=seed, repeats=4 if reuse else 8,
                              repeat_offset=4 if reuse else 0, antithetic=True).reshape(-1, 3)
            if reuse:
                refined = (np.take_along_axis(coarse, pos, axis=1) + refined) / 2
            lists = listening_lists(refined, pos)
            torch.cuda.synchronize()
            results[reuse] = (refined, lists, perf_counter() - start)
        old, new = results[False], results[True]
        np.testing.assert_allclose(new[0], old[0], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(new[1], old[1])
        print(seed, "old/new seconds", old[2], new[2], "max error",
              np.abs(old[0] - new[0]).max(), "two excerpts", (new[1][:, 1] >= 0).sum(), flush=True)


if __name__ == "__main__":
    main()
