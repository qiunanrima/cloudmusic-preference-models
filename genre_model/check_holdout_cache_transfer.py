"""Swap center-window caches on matched October holdout filenames and labels."""
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from benchmark_window_rerank import scorer
from cache_liked_windows import CACHE
from compare_diffusion_errors import october_inputs
from compare_outside_cosine import compare_auc
from msclap_audio import default_vector_cache


def matched_windows(names):
    for i, name in enumerate(names):
        liked_file = CACHE / (name + ".npz")
        outside_file = CACHE.parent / "outside_windows_20261130" / (name + ".npy")
        if liked_file.is_file():
            with np.load(liked_file) as data:
                windows = data["windows"]
        elif outside_file.is_file():
            windows = np.load(outside_file)
        else:
            continue
        assert windows.shape == (15, 1024)
        yield i, windows


def main():
    names, labels, old, archived = october_inputs()
    matched, centers = [], []
    for i, windows in matched_windows(names):
        matched.append(i)
        centers.append(windows[7].copy())
    x = np.stack(centers)
    names, labels, old = names[matched], labels[matched], old[matched]
    assert len(set(names)) == len(names)
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1., atol=1e-5)
    print("matched favorites/background", labels.sum(), (~labels).sum())
    similarity = (old*x).sum(axis=1)
    with np.load(default_vector_cache()) as bank:
        positions = {Path(p).name: i for i, p in enumerate(bank["paths"])}
    assert len(positions) == 4277
    indices = np.array([positions[name] for name in names])
    # October log: first 160 in batches of four, then 4112 in full batches of eight.
    archive_batches = np.where(indices < 160, 4, np.where(indices < 4272, 8, 5))
    for label in (True, False):
        print(label, "cosine p10/median/p90", np.quantile(similarity[labels == label], [.1,.5,.9]))
    compute = scorer("RelativeDiff", torch.device("cuda"))
    before, after = compute(old), compute(x)
    for size in (4, 8, 5):
        mask = archive_batches == size
        if mask.any():
            print("archive batch", size, "cases/controls", labels[mask].sum(), (~labels[mask]).sum(),
                  "min/median/max cosine", np.quantile(similarity[mask], [0,.5,1]),
                  "above .9999", (similarity[mask] > .9999).sum(),
                  "median abs score change", np.median(np.abs(after[mask]-before[mask])))
    np.testing.assert_allclose(before, archived[matched], atol=1e-6, rtol=0)
    for scores in (before, after):
        order = np.lexsort((names, -scores))
        print("AUC/hits", roc_auc_score(labels,scores), [int(labels[order[:k]].sum()) for k in (10,50,100)])
    print("paired difference", *compare_auc(labels, after, before))
    print("rank correlation", spearmanr(before,after).statistic)


if __name__ == "__main__":
    main()
