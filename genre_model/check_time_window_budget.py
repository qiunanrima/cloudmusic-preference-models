"""Compare time-versus-window allocations at equal denoising work."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from check_discovery_window_cohesion import OUT, outside_windows


def main():
    with np.load(OUT / "outside_timestep_selection_full_20261130.npz") as archive:
        names, y = archive["files"], archive["labels"]
        steps, w = archive["steps"], archive["scores"].transpose(1, 0, 2)
        assert list(steps) == [5, 15, 30, 50] and int(archive["selected"]) == 15
    n = len(names)
    full = w.mean(axis=(1, 2))
    exact = np.lexsort((names, -full))[:50]
    mask = np.zeros((n, 4, 15), bool)
    shared = mask.copy()
    fixed = mask.copy()
    fixed[:, :, 2::5] = True
    for i, x in enumerate(outside_windows(names, y)):
        thirds = x.astype(np.float64).reshape(3, 5, -1)
        phase = (thirds @ thirds.transpose(0, 2, 1)).mean(axis=1).sum(axis=0).argmax()
        shared[i, :, phase::5] = True
    wide = mask.copy()
    idx = ((np.arange(12)+.5)*15/12).astype(int)
    wide[:, 1, idx] = True
    for name, selected in (("fixed 3x4", fixed), ("audio 3x4", shared), ("fixed 12x1", wide)):
        assert np.all(selected.sum(axis=(1, 2)) == 12)
        first = w[selected].reshape(n, 12).sum(axis=1)
        ranking = np.lexsort((names, -first))
        pool = ranking[:100]
        rest = w[pool][~selected[pool]].reshape(100, 48).sum(axis=1)
        np.testing.assert_allclose((first[pool]+rest)/60, full[pool], atol=1e-12, rtol=0)
        top = pool[np.lexsort((names[pool], -full[pool]))[:50]]
        print(name, "rho / shortlist AUC / coarse hits / recovered / final hits", spearmanr(full, first).statistic,
              roc_auc_score(y, first), y[ranking[:50]].sum(), len(set(top) & set(exact)), y[top].sum())
    print("total vs full", n*12+100*48, n*60)


if __name__ == "__main__":
    main()
