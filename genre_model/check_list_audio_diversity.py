"""Measure pairwise and nearest-neighbor cosine within fixed-size discovery lists."""
import numpy as np

from check_discovery_ranks import discovery_scores
from check_holdout_cache_transfer import matched_windows
from check_interleaved_discovery import interleave


def audio_representations(names):
    centers, means = [], []
    for idx, windows in matched_windows(names):
        assert idx == len(means)
        centers.append(windows[7].copy())
        means.append(windows.mean(axis=0))
    assert len(means) == len(names)
    return centers, means


def main():
    names, _, scores = discovery_scores()
    centers, means = audio_representations(names)
    four, single, ar = [np.lexsort((names, -s)) for s in scores]
    lists = [("four", four), ("single", single), ("AR", ar),
             ("four+AR", interleave(four, ar)), ("single+AR", interleave(single, ar))]
    tri = np.triu_indices(50, 1)
    for encoding, vectors in (("center", centers), ("mean15", means)):
        x = np.stack(vectors)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        cosine = x @ x.T
        np.testing.assert_allclose(cosine.diagonal(), 1., atol=2e-6)
        np.fill_diagonal(cosine, -np.inf)

        def measure(idx):
            similarities = cosine[np.ix_(idx, idx)]
            return similarities[tri].mean(), np.median(similarities.max(axis=1))

        for name, ranking in lists:
            print(encoding, name, *measure(ranking[:50]))
        rng = np.random.default_rng(731)
        random = [measure(rng.choice(len(names), 50, replace=False)) for _ in range(2000)]
        print(encoding, "random quantiles", np.quantile(random, [.025, .5, .975], axis=0))


if __name__ == "__main__":
    main()
