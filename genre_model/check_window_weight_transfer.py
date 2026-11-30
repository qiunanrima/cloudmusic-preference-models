"""Evaluate the historical count pooling rule on held-out artist groups."""
import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold

from fit_window_preference import OUT, fit_weights, pooled


def correlations(matrix):
    return np.corrcoef(rankdata(matrix, axis=0).T)[0, 1:]


def main():
    with np.load(OUT / "archive_windows_20261130.npz") as data, np.load(
            OUT / "history_audio_20261130.npz") as history:
        for key in ("files", "groups"):
            np.testing.assert_array_equal(data[key], history[key])
        counts, groups = history["october_counts"], data["groups"]
        assert np.isfinite(counts).all() and (counts >= 0).all()
        buckets = [np.flatnonzero(groups == g) for g in np.unique(groups)]
        print(len(counts), "files;", len(buckets), "groups")
        for model in ("RelativeDiff", "RelativeAR"):
            windows = data[model]
            oof = np.full(len(counts), np.nan)
            for train, test in GroupKFold(n_splits=5).split(windows, groups=groups):
                assert set(groups[train]).isdisjoint(groups[test]) and np.isnan(oof[test]).all()
                params = fit_weights(windows[train], counts[train])
                oof[test] = pooled(windows[test], params)
            assert np.isfinite(oof).all()
            matrix = np.column_stack((counts, windows[:, 7], windows.mean(axis=1), oof))
            rho = correlations(matrix)
            rng = np.random.default_rng(731)
            deltas = []
            for _ in range(2000):
                idx = np.concatenate([buckets[i] for i in rng.integers(len(buckets), size=len(buckets))])
                _, mean, adaptive = correlations(matrix[idx])
                deltas.append(adaptive - mean)
            print(model, "center/mean/adaptive", rho, "delta", rho[2]-rho[1],
                  "conditional interval", np.quantile(deltas, [.025, .975]))


if __name__ == "__main__":
    main()
