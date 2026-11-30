"""Compare a central window and 15-window mean on the same October retrieval task."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from benchmark_window_rerank import scorer
from check_holdout_cache_transfer import matched_windows
from compare_diffusion_errors import october_inputs
from compare_outside_cosine import compare_auc
from export_128k_comparison import OUT


def compare_three(period, model, names, labels, scores):
    three = scores[:, [2, 7, 12]].mean(axis=1)
    full = scores.mean(axis=1)
    shortlists = []
    for key, values in (("three", three), ("fifteen", full)):
        order = np.lexsort((names, -values))
        shortlists.append(set(order[:50]))
        print(period, model, key, roc_auc_score(labels, values), "hits@50", int(labels[order[:50]].sum()))
    print("three minus fifteen", *compare_auc(labels, three, full), "top50 overlap",
          len(shortlists[0] & shortlists[1]), flush=True)


def main():
    files, liked, _, _ = october_inputs()
    rows = list(matched_windows(files))
    indices = [i for i, _ in rows]
    windows = np.stack([x for _, x in rows])
    del rows
    names, labels = files[indices], liked[indices]
    assert len(set(names)) == 2219 and labels.sum() == 372
    torch.set_num_threads(4)
    for model in ("RelativeDiff", "RelativeAR"):
        compute = scorer(model, torch.device("cuda"))
        # Keep peak memory bounded when preprocessing the feature matrix.
        batches = [compute(chunk.reshape(-1, 1024)).reshape(-1, 15)
                   for chunk in np.array_split(windows, 8)]
        scores = np.concatenate(batches)
        center, pooled = scores[:, 7], scores.mean(axis=1)
        standalone = compute(windows[:, 7])
        np.testing.assert_allclose(center, standalone, atol=2e-4 if model == "RelativeAR" else 1e-6, rtol=0)
        np.testing.assert_array_equal(np.sort(np.lexsort((names,-center))[:100]),
                                      np.sort(np.lexsort((names,-standalone))[:100]))
        print("center maximum absolute discrepancy", np.max(np.abs(center-standalone)))
        orders = []
        for key, values in (("center", center), ("mean", pooled)):
            order = np.lexsort((names,-values))
            orders.append(order)
            print(model, key, roc_auc_score(labels,values), [int(labels[order[:k]].sum()) for k in (10,50,100)])
        print("paired delta", *compare_auc(labels, pooled, center),
              "shared top50", len(set(orders[0][:50]) & set(orders[1][:50])), flush=True)
        compare_three("October", model, names, labels, scores)
        with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as outside:
            field = "diffusion" if model == "RelativeDiff" else "ar"
            compare_three("November", model, outside["files"], outside["new_like"], outside[field])


if __name__ == "__main__":
    main()
