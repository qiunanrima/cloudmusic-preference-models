"""Evaluate antithetic peak scores against verified monthly playback increments."""
import numpy as np
import torch
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

from benchmark_window_rerank import scorer
from check_holdout_cache_transfer import matched_windows
from export_128k_comparison import OUT


def main():
    with np.load(OUT / "archive_windows_20261130.npz") as d:
        names, y, groups, archived = (d[k] for k in ("files", "delta", "groups", "RelativeDiff"))
    indices, windows = zip(*matched_windows(names))
    np.testing.assert_array_equal(indices, np.arange(len(names)))
    x = np.stack(windows).reshape(-1, 1024)
    torch.set_num_threads(4)
    compute = scorer("RelativeDiff", torch.device("cuda"))
    np.testing.assert_allclose(compute(x).reshape(-1, 15), archived, atol=1e-6, rtol=0)
    paired = compute(x, antithetic=True).reshape(-1, 15)
    for method, s in (("independent", archived), ("paired", paired)):
        for key, v in (("center", s[:, 7]), ("mean", s.mean(axis=1)), ("peak", s.max(axis=1))):
            top = np.lexsort((names, -v))[:100]
            print(method, key, spearmanr(y, v).statistic, roc_auc_score(y > 0, v), y[top].sum())
    columns = np.column_stack((y, paired.max(axis=1), paired[:, 7], paired.mean(axis=1)))
    buckets = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(731)
    boot = []
    for _ in range(2000):
        rows = np.concatenate([buckets[j] for j in rng.integers(len(buckets), size=len(buckets))])
        r = np.corrcoef(rankdata(columns[rows], axis=0).T)[0, 1:]
        boot.append(r[0] - r[1:])
    print("songs, groups, replay-positive", len(y), len(buckets), (y > 0).sum(),
          "peak minus center/mean rho intervals", np.quantile(boot, [.025, .975], axis=0))


if __name__ == "__main__":
    main()
