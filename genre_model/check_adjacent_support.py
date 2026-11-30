"""Require two high window scores, then test whether their order matters."""
import numpy as np
from sklearn.metrics import roc_auc_score

from compare_outside_cosine import compare_auc
from export_128k_comparison import OUT


def adjacent(scores):
    return np.minimum(scores[:, :-1], scores[:, 1:]).max(axis=1)


def main():
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as data:
        names, labels = data["files"], data["new_like"]
        assert len(set(names)) == len(names) == 1846 and labels.dtype == bool and labels.sum() == 15
        for model in ("diffusion", "ar"):
            scores = data[model]
            assert scores.shape == (len(names), 15) and np.isfinite(scores).all()
            peak = scores.max(axis=1)
            second = np.partition(scores, -2, axis=1)[:, -2]
            supported = adjacent(scores)
            np.testing.assert_array_equal(supported, adjacent(scores[:, ::-1]))
            assert np.all(supported <= second) and np.all(second <= peak)
            for method, values in (("peak", peak), ("second", second), ("adjacent", supported)):
                order = np.lexsort((names, -values))
                print(model, method, roc_auc_score(labels, values),
                      [int(labels[order[:k]].sum()) for k in (10, 50, 100)])
            for label, baseline in (("peak", peak), ("second", second)):
                print("adjacent minus", label, *compare_auc(labels, supported, baseline))
            # Relabel the 15 positions identically across songs to preserve position effects.
            rng = np.random.default_rng(731)
            null = np.array([roc_auc_score(labels, adjacent(scores[:, rng.permutation(15)]))
                             for _ in range(999)])
            print("permuted AUC quantiles", np.quantile(null, [.025, .5, .975]),
                  "fraction >= observed, plus-one", (1 + (null >= roc_auc_score(labels, supported)).sum()) / 1000)


if __name__ == "__main__":
    main()
