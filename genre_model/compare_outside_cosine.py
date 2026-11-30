"""Compare nearest-favorite cosine and diffusion on the same outside candidates."""
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from cache_liked_windows import CACHE
from export_128k_comparison import DIRS, OUT, load, readrows
from msclap_audio import default_vector_cache, read_vectors


def main():
    refs = load(DIRS["conditional_diffusion"] / "split.json")["train"]
    paths, bank = read_vectors(default_vector_cache())
    idx = {Path(p).name: i for i, p in enumerate(paths)}
    assert len(idx) == len(paths) and len(set(refs)) == len(refs)
    bank = bank[[idx[name] for name in refs]]
    rows = readrows(OUT / "outside_likes_full_20261130.csv")
    names = np.array([r["file"] for r in rows])
    labels = np.array([r["new_like"] == "True" for r in rows])
    assert set(refs).isdisjoint(names) and len(set(names)) == len(rows)
    centers = []
    for name, liked in zip(names, labels):
        if liked:
            with np.load(CACHE / (name + ".npz")) as data:
                centers.append(data["windows"][7])
        else:
            centers.append(np.load(CACHE.parent / "outside_windows_20261130" / (name + ".npy"))[7])
    x = np.stack(centers)
    for matrix in (x, bank):
        np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1., atol=1e-5)
    cosine = (x @ bank.T).max(axis=1)
    diffusion = np.array([float(r["mse_center"]) for r in rows])
    print("refs, queries, likes", len(bank), len(names), labels.sum())
    print("max cosine, count >= .9999", cosine.max(), (cosine >= .9999).sum())
    hits = []
    for method, scores in (("nearest cosine", cosine), ("four-step", diffusion)):
        order = np.lexsort((names, -scores))
        ranks = np.argsort(order) + 1
        print(method, "AUC", roc_auc_score(labels, scores), "hits",
              [int(labels[order[:k]].sum()) for k in (10, 50, 100)],
              "median positive rank", np.median(ranks[labels]))
        hits.append(set(order[:50]))
    print("top50 overlap", len(hits[0] & hits[1]), "shared hits", labels[list(hits[0] & hits[1])].sum())
    for method, top in zip(("cosine", "four-step"), hits):
        print(method, "top50 new likes", sorted(names[i] for i in top if labels[i]))
    def credits(scores):
        diff = scores[labels, None] - scores[~labels]
        return (diff > 0).astype(float) + 0.5 * (diff == 0)

    difference = credits(diffusion) - credits(cosine)
    rng = np.random.default_rng(731)
    bootstrap = []
    for _ in range(5000):
        pos = rng.integers(len(difference), size=len(difference))
        neg = rng.integers(difference.shape[1], size=difference.shape[1])
        bootstrap.append(difference[pos].mean(axis=0)[neg].mean())
    print("paired AUC difference", difference.mean(), np.quantile(bootstrap, [.025, .975]))


if __name__ == "__main__":
    main()
