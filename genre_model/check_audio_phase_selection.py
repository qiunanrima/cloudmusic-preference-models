"""Choose a per-track systematic sampling phase using audio coverage only."""
import argparse
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from check_discovery_window_cohesion import OUT, outside_windows
from audit_outside_artists import credits


def select_audio_phase(x):
    """Return the shared phase and coverage matrix, using audio only."""
    thirds = x.astype(np.float64).reshape(3, 5, -1)
    cosines = (thirds @ thirds.transpose(0, 2, 1)).mean(axis=1)
    phase = cosines.sum(axis=0).argmax()
    return phase, cosines


def shuffle_control(w, phase, labels, names=None):
    scores = np.column_stack([w[:, j::5].mean(axis=1) for j in range(5)])
    target = w.mean(axis=1)
    errors = abs(scores-target[:, None])
    n = len(w)
    row = np.arange(n)
    blocks = [row]
    if names is not None:
        by_credit = defaultdict(list)
        for i, name in enumerate(names):
            key = tuple(sorted(credits(name)))
            if key:
                by_credit[key].append(i)
        blocks = [np.asarray(ids) for ids in by_credit.values() if np.unique(phase[ids]).size > 1]
    expected = errors[row, phase].copy()
    for ids in blocks:
        expected[ids] = errors[ids] @ (np.bincount(phase[ids], minlength=5) / len(ids))
    exact = expected.mean()
    if names is not None and blocks:
        movable = np.concatenate(blocks)
        print("movable groups / songs / events", len(blocks), len(movable), labels[movable].sum(),
              "movable observed / expected MAE", errors[movable, phase[movable]].mean(), expected[movable].mean())
    rng = np.random.default_rng(731)
    npos = int(labels.sum())
    def metrics(p):
        s = scores[row, p]
        auc = (rankdata(s)[labels].sum() - npos*(npos+1)/2) / (npos*(n-npos))
        return errors[row, p].mean(), auc
    observed = metrics(phase)
    np.testing.assert_allclose(observed[1], roc_auc_score(labels, scores[row, phase]))
    draws = []
    for _ in range(2000):
        shuffled = phase.copy()
        for ids in blocks:
            shuffled[ids] = rng.permutation(phase[ids])
        draws.append(metrics(shuffled))
    print("actual MAE/AUC", observed, "exact shuffled MAE", exact,
          "shuffled MAE/AUC quantiles", np.quantile(draws, [.025,.5,.975], axis=0))


def check_rerank(w, idx, names, y):
    idx = np.asarray(idx)
    selected = np.zeros(w.shape, dtype=bool)
    np.put_along_axis(selected, idx, True, axis=1)
    assert (selected.sum(axis=1) == 3).all()
    first = np.take_along_axis(w, idx, axis=1).sum(axis=1)
    order = np.lexsort((names, -first))
    full = w.mean(axis=1)
    exact = np.lexsort((names, -full))[:50]
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(order)+1)
    print("shortlist needed for exact top50", ranks[exact].max(), "full hits", y[exact].sum())
    for size in (50, 100, 150):
        pool = order[:size]
        rest = w[pool][~selected[pool]].reshape(size, 12)
        updated = (first[pool] + rest.sum(axis=1))/15
        np.testing.assert_allclose(updated, full[pool], rtol=0, atol=1e-12)
        # Use canonical sums for reproducible ordering of mathematically tied scores.
        top = pool[np.lexsort((names[pool], -full[pool]))[:50]]
        print("pool / total windows / recovered / behavior hits", size, 3*len(w)+12*size,
              len(set(top) & set(exact)), y[top].sum())


def main(shuffle=False, by_credit=False, rerank=False):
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
            phase, cosines = select_audio_phase(x)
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
                if rerank:
                    check_rerank(w, idx, names, y)
            if shuffle:
                shuffle_control(w, np.array(shared)[:, 0], y)
            if by_credit:
                shuffle_control(w, np.array(shared)[:, 0], y, names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--by-credit", action="store_true")
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()
    main(args.shuffle, args.by_credit, args.rerank)
