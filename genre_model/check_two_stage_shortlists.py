"""Audit ordered one-or-two excerpt lists with actual shortlisted re-scoring."""
import numpy as np
import torch

from benchmark_window_rerank import scorer
from check_holdout_cache_transfer import matched_windows
from export_128k_comparison import OUT


def listening_lists(scores, positions):
    order = np.argsort(-scores, axis=1, kind="stable")[:, :2]
    peaks = np.take_along_axis(positions, order, axis=1)
    values = np.take_along_axis(scores, order, axis=1)
    peaks[values[:, 0] - values[:, 1] > 0.0007454585283994675, 1] = -1
    return peaks


def main():
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as data:
        names = data["files"]
    assert len(set(names)) == len(names) == 1846
    torch.set_num_threads(4)
    compute = scorer("RelativeDiff", torch.device("cuda"))
    results = {k: [] for k in (2, 3)}
    references = []
    for batch in np.array_split(names, 8):
        indices, windows = zip(*matched_windows(batch))
        np.testing.assert_array_equal(indices, np.arange(len(batch)))
        x = np.stack(windows)
        flat = x.reshape(-1, 1024)
        coarse = compute(flat, repeats=4, antithetic=True).reshape(-1, 15)
        full = compute(flat, repeats=8, antithetic=True).reshape(-1, 15)
        references.append(listening_lists(full, np.broadcast_to(np.arange(15), full.shape)))
        order = np.argsort(-coarse, axis=1, kind="stable")
        for k in results:
            pos = np.sort(order[:, :k], axis=1)
            shortlisted = x[np.arange(len(x))[:, None], pos].reshape(-1, 1024)
            refined = compute(shortlisted, repeats=8, antithetic=True).reshape(-1, k)
            np.testing.assert_allclose(refined, np.take_along_axis(full, pos, axis=1),
                                       atol=1e-6, rtol=0)
            results[k].append(listening_lists(refined, pos))
    ref = np.concatenate(references)
    multi = ref[:, 1] >= 0
    print("reference with second", multi.sum())
    for k, batches in results.items():
        actual = np.concatenate(batches)
        same = (actual == ref).all(axis=1)
        second = actual[:, 1] >= 0
        print(k, "exact, exact among doubles, wrong first, missing second, extra second",
              same.sum(), same[multi].sum(), (actual[:, 0] != ref[:, 0]).sum(),
              (multi & ~second).sum(), (~multi & second).sum())


if __name__ == "__main__":
    main()
