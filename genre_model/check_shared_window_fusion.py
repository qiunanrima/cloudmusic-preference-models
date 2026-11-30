"""Compare late and same-window peak fusion of two frozen scorers."""
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from compare_outside_cosine import compare_auc
from export_128k_comparison import OUT


def main():
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as data:
        names, labels = data["files"], data["new_like"]
        raw = np.stack([data["diffusion"], data["ar"]])
    assert raw.shape == (2,len(set(names)),15) and np.isfinite(raw).all()
    ranks = np.stack([rankdata(s).reshape(s.shape)/s.size for s in raw])
    joint = ranks.mean(axis=0)
    shared = joint.max(axis=1)
    separate = ranks.max(axis=2).mean(axis=0)
    assert np.all(shared <= separate)
    same_peak = raw[0].argmax(axis=1) == raw[1].argmax(axis=1)
    np.testing.assert_array_equal(shared[same_peak], separate[same_peak])
    tops = {}
    for method, score in (("mean", joint.mean(axis=1)), ("separate", separate), ("shared", shared)):
        order = np.lexsort((names,-score))
        tops[method] = set(order[:50])
        print(method, "AUC", roc_auc_score(labels,score), "hits", [labels[order[:k]].sum() for k in (10,50,100)],
              "median rank", np.median((np.argsort(order)+1)[labels]))
    print("shared minus separate", *compare_auc(labels, shared, separate))
    print("shared/separate top50 overlap", len(tops["shared"] & tops["separate"]))
    print("shared minus mean", *compare_auc(labels, shared, joint.mean(axis=1)))


if __name__ == "__main__":
    main()
