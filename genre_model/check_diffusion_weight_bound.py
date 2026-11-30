"""Measure the exact MAE floor of convex weighting of fixed diffusion excerpts."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from check_discovery_window_cohesion import OUT, outside_windows


def measure(scores, selected):
    target = scores.mean(axis=1)
    lower, upper = selected.min(axis=1), selected.max(axis=1)
    best = np.clip(target, lower, upper)
    uniform = abs(selected.mean(axis=1) - target)
    floor = abs(best - target)
    assert np.all(floor <= uniform + 1e-12)
    spread = upper - lower
    hi_weight = np.divide(best - lower, spread, out=np.zeros_like(best), where=spread > 0)
    np.testing.assert_allclose(lower * (1 - hi_weight) + upper * hi_weight, best, atol=1e-12)
    print("below/above, attainable, equal MAE, minimum MAE, residual fraction",
          (target < lower).sum(), (target > upper).sum(), (floor == 0).sum(),
          uniform.mean(), floor.mean(), floor.sum() / uniform.sum())


def main():
    for filename, key in (("outside_ar_diffusion_full_20261130.npz", "diffusion"),
                          ("archive_windows_20261130.npz", "RelativeDiff")):
        with np.load(OUT / filename) as d:
            names, scores = d["files"], d[key].astype(np.float64)
            liked = d["new_like"] if "new_like" in d else np.ones(len(names), bool)
            outcome = liked if "new_like" in d else d["delta"] > 0
        selections = {3: [], 5: []}
        for w in outside_windows(names, liked):
            x = w.astype(np.float64)
            sim = x @ x.T
            for n, rows in selections.items():
                width = 15 // n
                rows.append([i + sim[i:i+width, i:i+width].sum(axis=0).argmax()
                             for i in range(0, 15, width)])
        print(filename, len(scores))
        for n, rows in selections.items():
            print("representatives", n)
            selected = np.take_along_axis(scores, np.array(rows), axis=1)
            measure(scores, selected)
            pred = selected.mean(axis=1)
            top = np.lexsort((names, -pred))[:50]
            print("equal weights: teacher rho / behavior AUC / hits", spearmanr(pred, scores.mean(axis=1)).statistic,
                  roc_auc_score(outcome, pred), outcome[top].sum())


if __name__ == "__main__":
    main()
