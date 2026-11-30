"""Does a diffusion peak rank future replay within equal historical play counts?"""
import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

from benchmark_window_rerank import scorer
from check_holdout_cache_transfer import matched_windows
from export_128k_comparison import DIRS, OUT
from preference_knn import PreferenceModel


def main():
    with np.load(OUT / "archive_windows_20261130.npz") as d:
        names, y, groups = (d[k] for k in ("files", "delta", "groups"))
    model = PreferenceModel(DIRS["knn_preference"])
    before = np.array([model.counts[model.by_name[name]] for name in names])
    assert np.isfinite(before).all()
    idx, windows = zip(*matched_windows(names))
    np.testing.assert_array_equal(idx, np.arange(len(names)))
    torch.set_num_threads(4)
    compute = scorer("RelativeDiff", torch.device("cuda"))
    peak = compute(np.stack(windows).reshape(-1, 1024), antithetic=True).reshape(-1, 15).max(axis=1)
    order = np.lexsort((names, -peak, -before))
    history_rank = rankdata(before)
    _, combined_rank = np.unique(np.column_stack((before, peak)), axis=0, return_inverse=True)
    np.testing.assert_array_equal(order, np.lexsort((names, -combined_rank)))
    print("history/peak/tiebreak rho", [spearmanr(y, s).statistic for s in (before, peak, combined_rank)])
    cutoff = np.sort(before)[-100]
    above, tied = before > cutoff, before == cutoff
    expected = y[above].sum() + (100 - above.sum()) * y[tied].mean()
    print("cutoff count, above, tied", cutoff, above.sum(), tied.sum(),
          "expected top100 plays random ties / actual peak ties", expected, y[order[:100]].sum())
    a, b = np.triu_indices(len(names), 1)
    keep = (before[a] == before[b]) & (y[a] != y[b])
    correct = np.sign(peak[a[keep]] - peak[b[keep]]) * np.sign(y[a[keep]] - y[b[keep]])
    print("informative equal-history pairs", keep.sum(), "concordance", (1 + correct.mean()) / 2)
    buckets = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(731)
    boot = []
    for _ in range(2000):
        ids = np.concatenate([buckets[g] for g in rng.integers(len(buckets), size=len(buckets))])
        r = np.corrcoef(rankdata(np.column_stack((y, history_rank, combined_rank))[ids], axis=0).T)
        boot.append(r[0, 2] - r[0, 1])
    print("tiebreak minus history rho interval", np.quantile(boot, [.025, .975]))


if __name__ == "__main__":
    main()
