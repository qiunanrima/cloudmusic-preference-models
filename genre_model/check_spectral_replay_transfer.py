"""Evaluate spectral preselection on held-out songs using archived window scores."""
import argparse

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from check_temporal_diffusion_windows import load_windows
from evaluate_chroma_boundaries import ROOT, spectral_representatives


def main(playlist):
    _, _, month, short, data, groups = load_windows(playlist, ("files", "RelativeDiff", "RelativeAR"))
    names = data["files"]
    idx = np.stack([spectral_representatives(ROOT / str(name)) for name in names])
    fixed = [2, 7, 12]
    print("changed songs / individual windows", (idx != fixed).any(axis=1).sum(), (idx != fixed).sum())
    rng = np.random.default_rng(731)
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    draws = [np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
             for _ in range(2000)]
    for model in ("RelativeDiff", "RelativeAR"):
        w = data[model]
        full = w.mean(axis=1)
        mid = w[:, fixed].mean(axis=1)
        rep = np.take_along_axis(w, idx, axis=1).mean(axis=1)
        for method, s in (("mid", mid), ("spectral", rep), ("full", full)):
            top = np.lexsort((names, -s))[:50]
            print(model, method, "MAE/rho", abs(s-full).mean(), spearmanr(s, full).statistic,
                  "month/short AUC and hits", [(roc_auc_score(y > 0, s), (y[top] > 0).sum())
                                              for y in (month, short)])
        diff = abs(rep-full) - abs(mid-full)
        print("MAE change and grouped interval", diff.mean(), np.quantile([diff[d].mean() for d in draws], [.025, .975]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("playlist")
    main(parser.parse_args().playlist)
