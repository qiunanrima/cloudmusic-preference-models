"""Separate effects of section boundaries, window choice, and duration weighting."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from check_three_section_sampling import OUT, compare_auc, outside_windows, sections


def component_windows(windows):
    rows = []
    for x in windows:
        v = x.astype(np.float64)
        sim = v @ v.T
        reps, lengths = sections(sim)
        starts = np.r_[0, np.cumsum(lengths)[:-1]]
        middle = starts + (np.array(lengths) - 1) // 2
        fixed_reps = [i + sim[i:i+5, i:i+5].sum(axis=0).argmax() for i in (0, 5, 10)]
        rows.append(([2, 7, 12], fixed_reps, middle, reps, lengths))
    return np.array(rows).transpose(1, 0, 2)


def main():
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as archive:
        names, labels, diffusion, ar = [archive[k] for k in ("files", "new_like", "diffusion", "ar")]
    fixed, fixed_reps, middle, reps, lengths = component_windows(outside_windows(names, labels))
    assert np.all(lengths > 0) and np.all(lengths.sum(axis=1) == 15)
    print("songs with unequal lengths", (lengths != 5).any(axis=1).sum())
    for model, scores in (("diffusion", diffusion), ("AR", ar)):
        results = {}
        for name, idx, weights in (("fixed-mid", fixed, None), ("fixed-rep", fixed_reps, None),
                                   ("adaptive-mid", middle, None), ("adaptive-rep", reps, None),
                                   ("weighted-mid", middle, lengths), ("weighted-rep", reps, lengths)):
            raw = np.take_along_axis(scores, idx, axis=1)
            s = raw.mean(axis=1) if weights is None else np.average(raw, axis=1, weights=weights)
            results[name] = s
            top = np.lexsort((names, -s))[:50]
            print(model, name, roc_auc_score(labels, s), labels[top].sum(),
                  spearmanr(scores.mean(axis=1), s).statistic)
        for before, after in (("fixed-mid", "fixed-rep"), ("fixed-rep", "adaptive-rep"),
                              ("adaptive-rep", "weighted-rep")):
            print(before, "to", after, compare_auc(labels, results[after], results[before]))


if __name__ == "__main__":
    main()
