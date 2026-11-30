"""Compare nearest-favorite cosine and diffusion on the same outside candidates."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from cache_liked_windows import CACHE
from export_128k_comparison import DIRS, OUT, load, readrows
from msclap_audio import default_vector_cache, read_vectors


def compare_auc(labels, first, baseline):
    def credits(scores):
        diff = scores[labels, None] - scores[~labels]
        return (diff > 0).astype(float) + 0.5 * (diff == 0)

    difference = credits(first) - credits(baseline)
    rng = np.random.default_rng(731)
    bootstrap = []
    for _ in range(5000):
        pos = rng.integers(len(difference), size=len(difference))
        neg = rng.integers(difference.shape[1], size=difference.shape[1])
        bootstrap.append(difference[pos].mean(axis=0)[neg].mean())
    return difference.mean(), np.quantile(bootstrap, [.025, .975])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relative", action="store_true",
                        help="Subtract nearest background-training cosine from nearest favorite cosine")
    parser.add_argument("--windows", action="store_true", help="Also compare fifteen-window pooling")
    parser.add_argument("--five-neighbors", action="store_true",
                        help="Audit the central-window relative score averaged over five neighbors per bank")
    args = parser.parse_args()
    if args.five_neighbors and not args.relative:
        parser.error("--five-neighbors requires --relative")
    refs = load(DIRS["conditional_diffusion"] / "split.json")["train"]
    paths, bank = read_vectors(default_vector_cache())
    idx = {Path(p).name: i for i, p in enumerate(paths)}
    assert len(idx) == len(paths) and len(set(refs)) == len(refs)
    favorites = bank[[idx[name] for name in refs]]
    rows = readrows(OUT / "outside_likes_full_20261130.csv")
    names = np.array([r["file"] for r in rows])
    labels = np.array([r["new_like"] == "True" for r in rows])
    assert set(refs).isdisjoint(names) and len(set(names)) == len(rows)
    inputs = []
    for name, liked in zip(names, labels):
        if liked:
            with np.load(CACHE / (name + ".npz")) as data:
                windows = data["windows"]
        else:
            windows = np.load(CACHE.parent / "outside_windows_20261130" / (name + ".npy"))
        inputs.append(windows if args.windows else windows[7].copy())
    audio = np.stack(inputs)
    x = audio[:, 7] if args.windows else audio
    for matrix in (x, favorites):
        np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1., atol=1e-5)
    personal_similarity = x @ favorites.T
    cosine = personal_similarity.max(axis=1)
    diffusion = np.array([float(r["mse_center"]) for r in rows])
    print("refs, queries, likes", len(favorites), len(names), labels.sum())
    print("max cosine, count >= .9999", cosine.max(), (cosine >= .9999).sum())
    formula = "nearest cosine"
    if args.relative:
        background = load(DIRS["diffusion_background"] / "split.json")["background_train"]
        assert len(set(background)) == len(refs) == len(background)
        assert set(background).isdisjoint(names) and set(background).isdisjoint(refs)
        vectors = bank[[idx[name] for name in background]]
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1., atol=1e-5)
        background_similarity = x @ vectors.T
        nearest = background_similarity.max(axis=1)
        print("background size, max cosine", len(background), nearest.max())
        cosine = cosine - nearest
        formula = "relative nearest cosine"
        if args.five_neighbors:
            sides = []
            for side, similarities in (("favorite", personal_similarity), ("background", background_similarity)):
                best = np.sort(similarities, axis=1)[:, -6:][:, ::-1].astype(np.float64)
                five = best[:, :5].mean(axis=1)
                sides.append(five)
                # Replace the strongest match by the next available reference.
                for k, change in ((1, best[:, 0]-best[:, 1]), (5, five-best[:, 1:6].mean(axis=1))):
                    print(side, k, "median/p95 absolute score change", np.quantile(change, [.5, .95]))
            score = sides[0] - sides[1]
            order = np.lexsort((names, -score))
            print("five-neighbor AUC", roc_auc_score(labels, score), "hits",
                  [int(labels[order[:k]].sum()) for k in (10, 50, 100)],
                  "median positive rank", np.median((np.argsort(order) + 1)[labels]),
                  "difference vs nearest", *compare_auc(labels, score, cosine))
            print("five-neighbor top50 new likes", names[order[:50]][labels[order[:50]]].tolist())
    if args.windows:
        with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as archived:
            np.testing.assert_array_equal(names, archived["files"])
            np.testing.assert_array_equal(labels, archived["new_like"])
            weights = archived["weights"]
        assert weights.shape == audio.shape[:2] and np.all(weights >= 0)
        np.testing.assert_allclose(weights.sum(axis=1), 1., atol=1e-5)
        batches = []
        for start in range(0, len(audio), 64):
            batch = audio[start:start+64].reshape(-1, audio.shape[-1])
            np.testing.assert_allclose(np.linalg.norm(batch, axis=1), 1., atol=1e-5)
            values = (batch @ favorites.T).max(axis=1)
            if args.relative:
                values -= (batch @ vectors.T).max(axis=1)
            batches.append(values.reshape(-1, audio.shape[1]))
        scores = np.concatenate(batches)
        np.testing.assert_allclose(scores[:, 7], cosine, rtol=0, atol=2e-6)
        for mode, pred in (("mean", scores.mean(axis=1)), ("weighted", (weights*scores).sum(axis=1))):
            order = np.lexsort((names, -pred))
            print(mode, "AUC", roc_auc_score(labels, pred), "hits", [int(labels[order[:k]].sum()) for k in (10,50,100)],
                  "delta vs center", *compare_auc(labels, pred, cosine))
    hits = []
    for method, scores in ((formula, cosine), ("four-step", diffusion)):
        order = np.lexsort((names, -scores))
        ranks = np.argsort(order) + 1
        print(method, "AUC", roc_auc_score(labels, scores), "hits",
              [int(labels[order[:k]].sum()) for k in (10, 50, 100)],
              "median positive rank", np.median(ranks[labels]))
        hits.append(set(order[:50]))
    print("top50 overlap", len(hits[0] & hits[1]), "shared hits", labels[list(hits[0] & hits[1])].sum())
    for method, top in zip((formula, "four-step"), hits):
        print(method, "top50 new likes", sorted(names[i] for i in top if labels[i]))
    print("paired AUC difference", *compare_auc(labels, diffusion, cosine))


if __name__ == "__main__":
    main()
