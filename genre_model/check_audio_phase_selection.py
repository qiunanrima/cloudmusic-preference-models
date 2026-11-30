"""Choose a per-track systematic sampling phase using audio coverage only."""
import numpy as np
from sklearn.metrics import roc_auc_score

from check_discovery_window_cohesion import OUT, outside_windows


def main():
    starts = np.array([0, 5, 10])
    for filename, keys in (("outside_ar_diffusion_full_20261130.npz", ("diffusion", "ar")),
                           ("archive_windows_20261130.npz", ("RelativeDiff", "RelativeAR"))):
        with np.load(OUT / filename) as d:
            names = d["files"]
            liked = d["new_like"] if "new_like" in d else np.ones(len(names), bool)
            y = liked if "new_like" in d else d["delta"] > 0
            scores = {k: d[k].astype(np.float64) for k in keys}
        shared, free, coverage = [], [], []
        for x in outside_windows(names, liked):
            thirds = x.astype(np.float64).reshape(3, 5, -1)
            cosines = (thirds @ thirds.transpose(0, 2, 1)).mean(axis=1)
            phase = cosines.sum(axis=0).argmax()
            reps = cosines.argmax(axis=1)
            shared.append(starts + phase)
            free.append(starts + reps)
            coverage.append([cosines[:, 2].mean(), cosines[:, phase].mean(), cosines.max(axis=1).mean()])
        assert (np.diff(coverage, axis=1) >= -1e-12).all()
        print(filename, "phase counts", np.bincount(np.array(shared)[:, 0], minlength=5),
              "coverage", np.mean(coverage, axis=0))
        for model, w in scores.items():
            full = w.mean(axis=1)
            for name, idx in (("fixed", np.tile(starts+2, (len(w), 1))), ("shared", shared), ("free", free)):
                s = np.take_along_axis(w, np.asarray(idx), axis=1).mean(axis=1)
                top = np.lexsort((names, -s))[:50]
                print(model, name, "MAE/AUC/hits", abs(s-full).mean(), roc_auc_score(y, s), y[top].sum())


if __name__ == "__main__":
    main()
