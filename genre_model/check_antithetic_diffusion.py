"""Equal-compute seed stability on the frozen November central-window cohort."""
from itertools import combinations

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from benchmark_window_rerank import scorer
from compare_diffusion_errors import november_inputs


def main():
    names, y, vectors, archived = november_inputs()
    assert len(set(names)) == 1846 and y.sum() == 15
    torch.set_num_threads(4)
    compute = scorer("RelativeDiff", torch.device("cuda"))
    for paired in (False, True):
        values, lists = [], []
        for seed in (2026, 2027, 2028, 2029):
            scores = compute(vectors, repeats=8, seed=seed, antithetic=paired)
            if not paired and seed == 2026:
                np.testing.assert_allclose(scores, archived, atol=1e-6, rtol=0)
            top = np.lexsort((names, -scores))[:50]
            lists.append(set(top))
            values.append(scores)
            print(paired, seed, "AUC, hits@50", roc_auc_score(y, scores), y[top].sum(), flush=True)
        pairs = list(combinations(range(len(values)), 2))
        print("rho", [round(spearmanr(values[a], values[b]).statistic, 5) for a, b in pairs],
              "top50 shared", [len(lists[a] & lists[b]) for a, b in pairs],
              "median per-song seed SD", np.median(np.std(values, axis=0, ddof=1)), flush=True)


if __name__ == "__main__":
    main()
