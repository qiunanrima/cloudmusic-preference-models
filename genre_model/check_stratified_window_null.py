"""Exact random-three-window expectations for score error and behavioral AUC."""
from itertools import product

import numpy as np
from sklearn.metrics import roc_auc_score

from check_discovery_window_cohesion import OUT, outside_windows


def expected_auc(values, labels):
    # Songs choose independently. Each positive-negative combination has equal mass.
    negative = np.sort(values[~labels].ravel())
    pos = values[labels].ravel()
    lo = np.searchsorted(negative, pos, side="left")
    hi = np.searchsorted(negative, pos, side="right")
    return ((lo + hi) / (2 * len(negative))).mean()


def main():
    choices = np.array(list(product(range(5), range(5, 10), range(10, 15))))
    for filename, key in (("outside_ar_diffusion_full_20261130.npz", "diffusion"),
                          ("archive_windows_20261130.npz", "RelativeDiff")):
        with np.load(OUT / filename) as data:
            names, scores = data["files"], data[key].astype(np.float64)
            liked = data["new_like"] if "new_like" in data else np.ones(len(names), bool)
            labels = liked if "new_like" in data else data["delta"] > 0
        full = scores.mean(axis=1)
        random_scores = scores[:, choices].mean(axis=2)
        np.testing.assert_allclose(random_scores.mean(axis=1), full, atol=1e-12, rtol=0)
        expected_error = abs(random_scores - full[:, None]).mean(axis=1)
        representatives = []
        for w in outside_windows(names, liked):
            x = w.astype(np.float64)
            representatives.append([i + (a @ a.T).sum(axis=0).argmax()
                                    for i, a in zip((0, 5, 10), np.split(x, 3))])
        print(filename, "random MAE / AUC", expected_error.mean(), expected_auc(random_scores, labels))
        for method, pred in (("middle", scores[:, [2, 7, 12]].mean(axis=1)),
                             ("representative", np.take_along_axis(scores, np.array(representatives), axis=1).mean(axis=1))):
            error = abs(pred - full)
            auc = roc_auc_score(labels, pred)
            np.testing.assert_allclose(expected_auc(pred[:, None], labels), auc)
            print(method, "MAE / AUC / songs below random expected error", error.mean(), auc,
                  (error < expected_error).sum(), len(names))


if __name__ == "__main__":
    main()
