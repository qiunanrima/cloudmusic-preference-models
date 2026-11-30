"""Calibrate a 10% extra-excerpt budget and evaluate on separate filenames."""
import numpy as np
import torch

from benchmark_window_rerank import scorer
from check_holdout_cache_transfer import matched_windows
from export_128k_comparison import OUT


def main():
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as data:
        names = data["files"]
    assert len(set(names)) == len(names)
    remaining = np.arange(len(names))
    torch.set_num_threads(4)
    compute = scorer("RelativeDiff", torch.device("cuda"))
    for seed in range(731, 736):
        selected = np.random.default_rng(seed).choice(remaining, 256, replace=False)
        remaining = np.setdiff1d(remaining, selected)
        if seed < 734:
            continue  # Exclude the three cohorts used in earlier shortlist studies.
        indices, windows = zip(*matched_windows(names[selected]))
        np.testing.assert_array_equal(indices, np.arange(256))
        x = np.stack(windows).reshape(-1, 1024)
        scores = compute(x, seed=2026, antithetic=True).reshape(-1, 15)
        order = np.argsort(-scores, axis=1, kind="stable")
        ranked = np.take_along_axis(scores, order, axis=1)
        gap = ranked[:, 0] - ranked[:, 1]
        if seed == 734:
            threshold = np.quantile(gap, .1)
            print("calibration threshold", threshold, "extra", (gap <= threshold).sum(), flush=True)
            continue
        extra = gap <= threshold
        peaks = np.column_stack([compute(x, seed=s, antithetic=True).reshape(-1, 15).argmax(axis=1)
                                 for s in (2027, 2028)])
        one = peaks == order[:, :1]
        two = one | (peaks == order[:, 1:2])
        adaptive = one | (extra[:, None] & two)
        for label, hits in (("one", one), ("adaptive", adaptive), ("two", two)):
            print(label, "covered in both seeds", hits.all(axis=1).sum())
        recoverable = two.all(axis=1) & ~one.all(axis=1)
        print("extra", extra.sum(), "recoverable", recoverable.sum(),
              "uniform expected extra coverage", extra.mean() * recoverable.sum())


if __name__ == "__main__":
    main()
