"""Check temporal replay predictions with target song or artist withheld from ridge fitting."""
import argparse

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from check_temporal_diffusion_windows import load_windows


def main(playlist):
    train, test, prev, y, data, groups = load_windows(playlist, ("RelativeDiff",))
    windows = data["RelativeDiff"]
    assert windows.shape == (len(y), 15)
    features = {"behavior": None, "center": windows[:, 7], "mean": windows.mean(axis=1),
                "peak": windows.max(axis=1)}
    n = len(y)
    _, sizes = np.unique(groups, return_counts=True)
    print("groups / singleton groups / max group", len(sizes), sum(sizes == 1), max(sizes))
    for label, grouping in (("full", None), ("song", np.arange(n)), ("artist", groups)):
        partitions = [np.ones(n, dtype=bool)] if grouping is None else [
            grouping == g for g in np.unique(grouping)]
        np.testing.assert_array_equal(np.sum(partitions, axis=0), np.ones(n))
        for name, feature in features.items():
            x, z = train[:, :2], test[:, :2]
            if feature is not None:
                x, z = np.column_stack([x, feature]), np.column_stack([z, feature])
            scores = np.full(n, np.nan)
            for held in partitions:
                use = np.ones(n, dtype=bool) if grouping is None else ~held
                model = make_pipeline(StandardScaler(), Ridge(alpha=1))
                model.fit(x[use], np.log1p(prev[use]))
                scores[held] = model.predict(z[held])
            assert np.isfinite(scores).all()
            top = scores >= np.sort(scores)[-50]
            assert top.sum() == 50
            print(label, name, roc_auc_score(y > 0, scores), spearmanr(y, scores).statistic,
                  (y[top] > 0).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("playlist")
    main(parser.parse_args().playlist)
