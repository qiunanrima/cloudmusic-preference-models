"""Compare center, mean and peak in the same historical replay regression."""
import argparse
import hashlib

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from check_temporal_replay_ridge import replay_data
from prospective_replay_counts import DIRS, OUT, PreferenceModel


def bootstrap_auc(scores, positive, weights):
    # Each row contains song multiplicities from one paired artist resample.
    order = np.argsort(scores)
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(scores[order]))]
    p = np.add.reduceat(weights[:, order] * positive[order], starts, axis=1)
    n = np.add.reduceat(weights[:, order] * ~positive[order], starts, axis=1)
    return (p * (n.cumsum(axis=1) - 0.5 * n)).sum(axis=1) / (p.sum(axis=1) * n.sum(axis=1))


def load_windows(playlist, names):
    ids, train, test, prev, y, _ = replay_data(playlist)
    model = PreferenceModel(DIRS["knn_preference"])
    path = OUT / "archive_windows_20261130.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "47af8582dd98d3af2d0e6c51c45a882d9dae642c8319590731c5d6a585468eeb"
    with np.load(path) as archive:
        by_id = {}
        for i, name in enumerate(archive["files"]):
            sid, = model.behavior[model.by_name[name]]["signal_ids"]
            assert sid not in by_id
            by_id[sid] = i
        assert set(ids) == set(by_id)
        order = [by_id[sid] for sid in ids]
        np.testing.assert_array_equal(prev, archive["delta"][order])
        data = {name: archive[name][order] for name in names}
        groups = archive["groups"][order]
    np.testing.assert_array_equal(train[:, 2], data["RelativeDiff"].max(axis=1))
    return train, test, prev, y, data, groups


def main(playlist, all_models=False):
    names = ("KNN", "MLP", "RF", "Diff128", "Diff1024", "RelativeDiff", "AR", "RelativeAR")
    train, test, prev, y, data, groups = load_windows(playlist, names if all_models else ("RelativeDiff",))
    positive = y > 0
    buckets = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(731)
    draws = [np.concatenate([buckets[i] for i in rng.integers(len(buckets), size=len(buckets))])
             for _ in range(2000)]
    draws = [i for i in draws if np.unique(positive[i]).size == 2]
    weights = np.stack([np.bincount(i, minlength=len(y)) for i in draws])
    print("groups / valid draws", len(buckets), len(draws))
    for name, windows in data.items():
        assert windows.shape == (len(y), 15)
        print(name)
        compare(windows, train, test, prev, y, weights)


def compare(windows, train, test, prev, y, weights):
    positive = y > 0
    for name, feature in (("center", windows[:, 7]), ("mean", windows.mean(axis=1)),
                          ("peak", windows.max(axis=1))):
        reg = make_pipeline(StandardScaler(), Ridge(alpha=1))
        reg.fit(np.column_stack([train[:, :2], feature]), np.log1p(prev))
        score = reg.predict(np.column_stack([test[:, :2], feature]))
        cutoff = np.sort(score)[-50]
        top = score >= cutoff
        assert top.sum() == 50
        boot = bootstrap_auc(score, positive, weights)
        np.testing.assert_allclose(boot[0], roc_auc_score(positive, score, sample_weight=weights[0]))
        if name == "center":
            center_boot, center_top = boot, top
        print(name, "rho / AUC / hits", spearmanr(y, score).statistic,
              roc_auc_score(positive, score), positive[top].sum(),
              "swapped / gained hits / lost hits", (top & ~center_top).sum(),
              positive[top & ~center_top].sum(), positive[center_top & ~top].sum(),
              "paired delta AUC CI", np.quantile(boot - center_boot, [.025, .975]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("playlist")
    parser.add_argument("--all-models", action="store_true")
    args = parser.parse_args()
    main(args.playlist, args.all_models)
