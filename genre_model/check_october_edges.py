"""Apply the edge-window ablation to October held-out collection retrieval."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from benchmark_window_rerank import scorer
from check_holdout_cache_transfer import matched_windows
from compare_diffusion_errors import october_inputs
from export_128k_comparison import OUT


def credits(scores, labels):
    delta = scores[labels, None] - scores[~labels]
    return (delta > 0).astype(float) + .5 * (delta == 0)


def main():
    files, labels, _, _ = october_inputs()
    indices, windows = zip(*matched_windows(files))
    names, labels = files[list(indices)], labels[list(indices)]
    windows = np.stack(windows)
    assert windows.shape == (2219, 15, 1024) and labels.sum() == 372
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as outside:
        print("shared filenames", len(set(names) & set(outside["files"])), flush=True)
    torch.set_num_threads(4)
    for model in ("RelativeDiff", "RelativeAR"):
        compute = scorer(model, torch.device("cuda"))
        scores = np.concatenate([compute(group.reshape(-1, 1024)).reshape(-1, 15)
                                 for group in np.array_split(windows, 8)])
        assert np.isfinite(scores).all()
        for pool in (np.mean, np.max):
            full = pool(scores, axis=1)
            base = credits(full, labels)
            for title, subset in (("all", scores), ("trim edges", scores[:, 1:-1]),
                                  ("trim 2 and 14", np.delete(scores, [1, 13], axis=1))):
                reduced = pool(subset, axis=1)
                auc = roc_auc_score(labels, reduced)
                diff = credits(reduced, labels) - base
                np.testing.assert_allclose(diff.mean(), auc - base.mean(), atol=1e-12)
                # Paired DeLong variance from per-case and per-control placements.
                se = np.sqrt(sum(np.var(v, ddof=1) / len(v)
                                 for v in (diff.mean(axis=0), diff.mean(axis=1))))
                order = np.lexsort((names, -reduced))
                print(model, pool.__name__, title, "AUC, change, 95% CI, hits@50",
                      auc, diff.mean(), diff.mean() + np.array([-1.96, 1.96]) * se,
                      labels[order[:50]].sum(), flush=True)


if __name__ == "__main__":
    main()
