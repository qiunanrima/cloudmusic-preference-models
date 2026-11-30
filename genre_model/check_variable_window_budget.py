"""Allocate a fixed diffusion score budget by audio coverage gains alone."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from check_discovery_window_cohesion import OUT, outside_windows


def main():
    for filename, key in (("outside_ar_diffusion_full_20261130.npz", "diffusion"),
                          ("archive_windows_20261130.npz", "RelativeDiff")):
        with np.load(OUT / filename) as d:
            names, scores = d["files"], d[key].astype(np.float64)
            liked = d["new_like"] if "new_like" in d else np.ones(len(names), bool)
            outcome = liked if "new_like" in d else d["delta"] > 0
        assert len(names) % 2 == 0
        segments = {n: np.array_split(np.arange(15), n) for n in (3, 4, 5)}
        cover, pred = np.empty((2, 3, len(names)))
        for i, windows in enumerate(outside_windows(names, liked)):
            x = windows.astype(np.float64)
            sim = x @ x.T
            for j, spans in enumerate(segments.values()):
                mapping = []
                for span in spans:
                    best = sim[np.ix_(span, span)].sum(axis=0).argmax()
                    mapping.extend([span[best]] * len(span))
                cover[j, i] = sim[np.arange(15), mapping].mean()
                pred[j, i] = scores[i, mapping].mean()
        def allocate(gain):
            use_five = np.zeros(len(names), bool)
            use_five[np.lexsort((names, -gain))[:len(names)//2]] = True
            assert np.where(use_five, 5, 3).sum() == 4 * len(names)
            return np.where(use_five, pred[2], pred[0])
        target = scores.mean(axis=1)
        benefit = abs(pred[0] - target) - abs(pred[2] - target)
        gain = cover[2] - cover[0]
        print(filename, "coverage vs error reduction rho", spearmanr(gain, benefit).statistic,
              "random allocation expected MAE", abs(pred[[0, 2]] - target).mean())
        for method, s in (("four", pred[1]), ("coverage", allocate(gain)),
                          ("oracle", allocate(benefit))):
            top = np.lexsort((names, -s))[:50]
            print(method, "MAE / rho / AUC / hits", abs(s - target).mean(),
                  spearmanr(s, target).statistic, roc_auc_score(outcome, s), outcome[top].sum())


if __name__ == "__main__":
    main()
