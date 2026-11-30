"""Test center versus mean by within-song cosine on historical outside candidates."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from cache_liked_windows import CACHE
from export_128k_comparison import OUT


def outside_windows(names, labels):
    for name, liked in zip(names, labels, strict=True):
        if liked:
            with np.load(CACHE / (name + ".npz")) as data:
                x = data["windows"]
        else:
            x = np.load(CACHE.parent / "outside_windows_20261130" / (name + ".npy"))
        assert x.shape == (15, 1024)
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
        yield x


def main():
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as archive:
        names, y, diffusion, ar = [archive[k] for k in ("files", "new_like", "diffusion", "ar")]
    pair = np.triu_indices(15, 1)
    similarities = [(x @ x.T)[pair] for x in outside_windows(names, y)]
    pairs = np.stack(similarities)
    cohesion = pairs.mean(axis=1)
    high = cohesion >= np.median(cohesion)
    print("song-mean p10/50/90", np.quantile(cohesion, [.1,.5,.9]),
          "all pairs p10/50/90", np.quantile(pairs, [.1,.5,.9]))
    for name, s in (("diffusion", diffusion), ("AR", ar)):
        center, mean = s[:, 7], s.mean(axis=1)
        print(name, "rho(cohesion, abs(center-mean))", spearmanr(cohesion, abs(center-mean)).statistic)
        for group, mask in (("low", ~high), ("high", high)):
            print(group, mask.sum(), y[mask].sum(),
                  [roc_auc_score(y[mask], score[mask]) for score in (center, mean)])
        for method, score in (("center", center), ("mean", mean), ("mixed", np.where(high, center, mean))):
            order = np.lexsort((names, -score))
            print(method, roc_auc_score(y, score), y[order[:50]].sum())


if __name__ == "__main__":
    main()
