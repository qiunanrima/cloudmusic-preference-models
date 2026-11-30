"""Recompute both window archives on one device and compare systematic phases."""
import numpy as np
import torch

from benchmark_window_rerank import scorer
from check_discovery_window_cohesion import OUT, outside_windows


def phase_errors(w):
    target = w.mean(axis=1)
    return np.array([abs(w[:, i::5].mean(axis=1) - target).mean() for i in range(5)])


def main():
    torch.set_num_threads(4)
    compute = scorer("RelativeDiff", torch.device("cuda"))
    for filename, key in (("outside_ar_diffusion_full_20261130.npz", "diffusion"),
                          ("archive_windows_20261130.npz", "RelativeDiff")):
        with np.load(OUT / filename) as d:
            files, old = d["files"], d[key]
            liked = d["new_like"] if "new_like" in d else np.ones(len(files), bool)
        live = {seed: np.empty(old.shape, dtype=np.float64) for seed in (2026, 2027)}
        for i in range(0, len(files), 128):
            x = np.stack(list(outside_windows(files[i:i+128], liked[i:i+128])))
            for seed, dest in live.items():
                dest[i:i+len(x)] = compute(x.reshape(-1, 1024), seed=seed).reshape(-1, 15)
        print(filename, len(files), "matched-seed absolute discrepancy mean / max",
              abs(live[2026]-old).mean(), abs(live[2026]-old).max(), flush=True)
        for label, w in (("archive", old), *live.items()):
            errors = phase_errors(w)
            print(label, "MAE by phase", errors, "best phase", 1+errors.argmin(), flush=True)


if __name__ == "__main__":
    main()
