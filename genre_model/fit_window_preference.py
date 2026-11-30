"""Fit a small adaptive pooling rule to historical replay counts."""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from export_128k_comparison import OUT


def pooled(windows, params):
    centered = windows - windows.mean(axis=1, keepdims=True)
    local = centered / np.maximum(windows.std(axis=1, keepdims=True), 1e-8)
    # Two position offsets relative to the middle third; one within-song score slope.
    offsets = np.repeat([params[0], 0., params[1]], 5)
    weights = softmax(offsets + params[2] * local, axis=1)
    return (windows * weights).sum(axis=1)


def fit_weights(windows, counts):
    x = (windows - windows.mean()) / windows.std()
    y = np.log1p(counts)
    y = (y - y.mean()) / y.std()

    def residual(p):
        errors = p[3] + p[4] * pooled(x, p) - y
        return np.r_[errors / np.sqrt(len(y)), 0.1 * p[:3]]

    fit = least_squares(residual, [0., 0., 0., 0., 1.], bounds=([-3]*4+[0], [3]*5))
    assert fit.success
    return fit.x


def main():
    with np.load(OUT / "archive_windows_20261130.npz") as training, np.load(
            OUT / "history_audio_20261130.npz") as history, np.load(
            OUT / "outside_ar_diffusion_full_20261130.npz") as evaluation:
        np.testing.assert_array_equal(training["files"], history["files"])
        assert set(training["files"]).isdisjoint(evaluation["files"])
        counts = history["october_counts"]
        keep = np.isfinite(counts) & (counts >= 0)
        y = np.log1p(counts[keep])
        y = (y - y.mean()) / y.std()
        print("training", len(y), "range", counts[keep].min(), counts[keep].max())
        for archive, key in (("RelativeDiff", "diffusion"), ("RelativeAR", "ar")):
            windows = training[archive][keep]
            params = fit_weights(windows, counts[keep])
            print(key, "parameters", params, "training rho", spearmanr(pooled(windows,params),y).statistic)
            labels, files = evaluation["new_like"], evaluation["files"]
            test = evaluation[key]
            assert labels.sum() == 15 and len(test) == 1846
            for name, scores in (("mean",test.mean(axis=1)), ("adaptive",pooled(test,params))):
                order = np.lexsort((files,-scores))
                print(name, roc_auc_score(labels,scores), [int(labels[order[:k]].sum()) for k in (10,50,100)])
            differences = []
            for i in np.flatnonzero(labels):
                mask = np.arange(len(labels)) != i
                differences.append(roc_auc_score(labels[mask], scores[mask])
                                   - roc_auc_score(labels[mask], test[mask].mean(axis=1)))
            print("leave-one-new-like-out AUC difference range", min(differences), max(differences))


if __name__ == "__main__":
    main()
