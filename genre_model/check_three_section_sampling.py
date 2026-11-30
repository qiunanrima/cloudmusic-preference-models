"""Choose three contiguous sections and one actual window per section."""
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from check_discovery_window_cohesion import OUT, outside_windows
from compare_outside_cosine import compare_auc


def sections(sim):
    n = len(sim)
    sums = np.pad(sim.cumsum(axis=0), ((1, 0), (0, 0)))
    best = {}
    for start in range(n):
        for end in range(start + 1, n + 1):
            mass = (sums[end] - sums[start])[start:end]
            j = int(np.argmax(mass))
            best[start, end] = (mass[j], start + j)
    options = [((0, a), (a, b), (b, n)) for a, b in combinations(range(1, n), 2)]
    chosen = max(options, key=lambda spans: sum(best[s][0] for s in spans))
    reps = [best[s][1] for s in chosen]
    lengths = [b - a for a, b in chosen]
    return reps, lengths


def main():
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as archive:
        names, labels, diffusion, ar = [archive[k] for k in ("files", "new_like", "diffusion", "ar")]
    fixed = np.repeat([2, 7, 12], 5)
    assignment, coverage = [], []
    for x in outside_windows(names, labels):
        sim = x.astype(np.float64) @ x.astype(np.float64).T
        reps, lengths = sections(sim)
        mapped = np.repeat(reps, lengths)
        assert len(set(mapped)) == 3 and len(mapped) == 15
        old, new = (sim[np.arange(15), mapping].mean() for mapping in (fixed, mapped))
        assert new >= old - 1e-10
        assignment.append(mapped)
        coverage.append([old, new])
    assignment = np.stack(assignment)
    print("mean coverage fixed / optimized", np.mean(coverage, axis=0))
    for name, scores in (("diffusion", diffusion), ("AR", ar)):
        full = scores.mean(axis=1)
        uniform = scores[:, [2, 7, 12]].mean(axis=1)
        adaptive = np.take_along_axis(scores, assignment, axis=1).mean(axis=1)
        print(name, "adaptive minus fixed AUC", compare_auc(labels, adaptive, uniform))
        for method, s in (("fixed", uniform), ("adaptive", adaptive), ("full", full)):
            top = np.lexsort((names, -s))[:50]
            print(name, method, "rho vs full / AUC / hits", spearmanr(full, s).statistic,
                  roc_auc_score(labels, s), labels[top].sum())


if __name__ == "__main__":
    main()
