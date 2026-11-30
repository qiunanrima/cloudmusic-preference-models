"""Choose a common triple by source MAE and evaluate it on separate tracks."""
from itertools import combinations

import numpy as np
from sklearn.metrics import roc_auc_score

from check_discovery_window_cohesion import OUT


def main():
    triples = np.array(list(combinations(range(15), 3)))
    middle, = np.flatnonzero((triples == [2, 7, 12]).all(axis=1))
    sets = []
    for file, keys in (("outside_ar_diffusion_full_20261130.npz", ("diffusion", "ar")),
                       ("archive_windows_20261130.npz", ("RelativeDiff", "RelativeAR"))):
        with np.load(OUT / file) as d:
            names = d["files"]
            y = d["new_like"] if "new_like" in d else d["delta"] > 0
            models = []
            for key in keys:
                w = d[key].astype(np.float64)
                pred = w[:, triples].mean(axis=2)
                mae = abs(pred - w.mean(axis=1, keepdims=True)).mean(axis=0)
                models.append((mae, pred))
            sets.append((names, y, models))
    assert set(sets[0][0]).isdisjoint(sets[1][0])
    for source, target in ((0, 1), (1, 0)):
        names, y, models = sets[target]
        for model, (mae, pred) in enumerate(models):
            source_mae = sets[source][2][model][0]
            chosen = np.argmin(source_mae)
            print("source/model", source, model, "triple", triples[chosen]+1,
                  "source MAE middle/chosen", source_mae[[middle, chosen]], "target rank of 455",
                  1 + (mae < mae[chosen]).sum())
            for i in (middle, chosen):
                s = pred[:, i]
                top = np.lexsort((names, -s))[:50]
                print("target MAE / AUC / hits", mae[i], roc_auc_score(y, s), y[top].sum())


if __name__ == "__main__":
    main()
