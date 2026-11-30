"""Compare edge removal with retaining all windows and an equal-budget control."""
import numpy as np
from sklearn.metrics import roc_auc_score

from compare_outside_cosine import compare_auc
from export_128k_comparison import OUT


def main():
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as data:
        names, labels = data["files"], data["new_like"]
        assert labels.dtype == bool and labels.shape == names.shape
        print("cases/candidates", labels.sum(), len(names))
        for model in ("diffusion", "ar"):
            scores = data[model]
            assert scores.shape == (len(set(names)), 15) and np.isfinite(scores).all()
            for pool in (np.mean, np.max):
                full = pool(scores, axis=1)
                original = np.lexsort((names, -full))[:50]
                print(model, pool.__name__, "baseline", roc_auc_score(labels, full),
                      "top50 hits", labels[original].sum())
                for removed in ([0, 14], [1, 13]):
                    reduced = pool(np.delete(scores, removed, axis=1), axis=1)
                    shortlist = np.lexsort((names, -reduced))[:50]
                    delta, interval = compare_auc(labels, reduced, full)
                    auc = roc_auc_score(labels, reduced)
                    np.testing.assert_allclose(delta, auc - roc_auc_score(labels, full), atol=1e-12)
                    print("removed", np.array(removed) + 1, "auc/delta/interval", auc, delta,
                          interval, "top50 replaced/hits", len(set(original) - set(shortlist)),
                          labels[shortlist].sum())


if __name__ == "__main__":
    main()
