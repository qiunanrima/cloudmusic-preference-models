"""Compare independent and antithetic diffusion scores for subsequent collections."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from benchmark_window_rerank import scorer
from check_holdout_cache_transfer import matched_windows
from compare_outside_cosine import compare_auc
from export_128k_comparison import OUT


def main():
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as data:
        names, labels, original = data["files"], data["new_like"], data["diffusion"]
    assert len(set(names)) == 1846 and labels.dtype == bool and labels.sum() == 15
    paired = []
    torch.set_num_threads(4)
    compute = scorer("RelativeDiff", torch.device("cuda"))
    for index in np.array_split(np.arange(len(names)), 8):
        positions, windows = zip(*matched_windows(names[index]))
        np.testing.assert_array_equal(positions, np.arange(len(index)))
        vectors = np.stack(windows).reshape(-1, 1024)
        np.testing.assert_allclose(compute(vectors[:15]), original[index[0]], atol=1e-6, rtol=0)
        paired.append(compute(vectors, antithetic=True).reshape(-1, 15))
    paired = np.concatenate(paired)
    for name, pool in (("center", lambda s: s[:, 7]), ("mean", lambda s: s.mean(axis=1)),
                       ("max", lambda s: s.max(axis=1))):
        old, new = pool(original), pool(paired)
        orders = [np.lexsort((names, -s)) for s in (old, new)]
        auc = [roc_auc_score(labels, s) for s in (old, new)]
        delta, interval = compare_auc(labels, new, old)
        np.testing.assert_allclose(delta, auc[1] - auc[0], atol=1e-12)
        print(name, "auc", auc, "delta", delta, interval,
              "hits@50", [labels[o[:50]].sum() for o in orders], "replaced",
              len(set(orders[0][:50]) - set(orders[1][:50])), flush=True)


if __name__ == "__main__":
    main()
