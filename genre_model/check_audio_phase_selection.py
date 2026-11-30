"""Choose a per-track systematic sampling phase using audio coverage only."""
import argparse
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from check_discovery_window_cohesion import OUT, outside_windows


def shuffle_control(w, phase, labels):
    scores = np.column_stack([w[:, j::5].mean(axis=1) for j in range(5)])
    target = w.mean(axis=1)
    errors = abs(scores-target[:, None])
    n = len(w)
    exact = errors.mean(axis=0) @ (np.bincount(phase, minlength=5)/n)
    row = np.arange(n)
    rng = np.random.default_rng(731)
    npos = int(labels.sum())
    def metrics(p):
        s = scores[row, p]
        auc = (rankdata(s)[labels].sum() - npos*(npos+1)/2) / (npos*(n-npos))
        return errors[row, p].mean(), auc
    observed = metrics(phase)
    np.testing.assert_allclose(observed[1], roc_auc_score(labels, scores[row, phase]))
    draws = np.array([metrics(rng.permutation(phase)) for _ in range(2000)])
    print("actual MAE/AUC", observed, "exact shuffled MAE", exact,
          "shuffled MAE/AUC quantiles", np.quantile(draws, [.025,.5,.975], axis=0))


def main(shuffle=False):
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
            if shuffle:
                shuffle_control(w, np.array(shared)[:, 0], y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shuffle", action="store_true")
    main(parser.parse_args().shuffle)
