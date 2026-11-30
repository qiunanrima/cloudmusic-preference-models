"""Retrospective ranks for the three methods chosen for prospective evaluation."""
import json

import numpy as np
from scipy.stats import hypergeom

from export_128k_comparison import OUT, readrows
from prospective_outside import LOCK, METHODS


def discovery_scores():
    rows = readrows(OUT / "outside_likes_full_20261130.csv")
    names = np.array([r["file"] for r in rows])
    y = np.array([r["new_like"] == "True" for r in rows])
    with np.load(OUT / "outside_timestep_selection_full_20261130.npz") as t, np.load(
            OUT / "outside_ar_diffusion_full_20261130.npz") as ar:
        for data, key in ((t, "labels"), (ar, "new_like")):
            np.testing.assert_array_equal(data["files"], names)
            np.testing.assert_array_equal(data[key], y)
        four = np.array([float(r["mse_center"]) for r in rows])
        single = t["scores"][t["steps"].tolist().index(15), :, 7]
        weighted = (ar["weights"] * ar["ar"]).sum(axis=1)
    locked = json.loads(LOCK.read_bytes())
    unseen = np.flatnonzero(~y)
    unseen = unseen[np.argsort(names[unseen])]
    np.testing.assert_array_equal(names[unseen], [r[0] for r in locked["songs"]])
    assert tuple(locked["methods"]) == METHODS
    scores = (four, single, weighted)
    for j, score in enumerate(scores, 1):
        np.testing.assert_array_equal(score[unseen], [r[j] for r in locked["songs"]])
    return names, y, scores


def main():
    names, y, scores = discovery_scores()
    n, m = len(y), int(y.sum())
    null = hypergeom(n, m, 50)
    harmonic = np.sum(1 / np.arange(1, n + 1))
    random_ap = (harmonic + (m - 1) * (n - harmonic) / (n - 1)) / n
    print("random mean hits, P(at least one), mean AP", null.mean(), null.sf(0), random_ap)
    for method, score in zip(METHODS, scores):
        order = np.lexsort((names, -score))
        ranks = 1 + np.flatnonzero(y[order])
        hits = (ranks <= 50).sum()
        print(method, "ranks", ranks.tolist(), "AP", np.mean(np.arange(1, m + 1) / ranks),
              "hits@50", hits, names[order[:50]][y[order[:50]]].tolist(),
              "random tail", null.sf(hits - 1))


if __name__ == "__main__":
    main()
