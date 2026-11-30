"""Measure raw within-recording window cosine against random other recordings."""
import numpy as np

from cache_liked_windows import CACHE
from check_holdout_cache_transfer import matched_windows


def main():
    outside = CACHE.parent / "outside_windows_20261130"
    names = sorted({p.stem for p in CACHE.glob("*.npz")} | {p.stem for p in outside.glob("*.npy")})
    assert len(names) > 1
    x = np.stack([w for _, w in matched_windows(names)])
    assert len(x) == len(names)
    np.testing.assert_allclose(np.linalg.norm(x, axis=2), 1., atol=1e-5)
    left, right = np.triu_indices(15, 1)
    shuffled = np.random.default_rng(731).permutation(len(x))
    partner = np.empty_like(shuffled)
    partner[shuffled] = np.roll(shuffled, 1)
    assert np.all(partner != np.arange(len(x)))
    same, other = [], []
    for start in range(0, len(x), 64):
        batch = x[start:start+64]
        same.append((batch @ batch.transpose(0,2,1))[:, left, right])
        cross = x[partner[start:start+64]]
        other.append((batch @ cross.transpose(0,2,1))[:, left, right])
    same, other = np.concatenate(same), np.concatenate(other)
    print("songs/pairs per song", same.shape)
    for label, scores in (("within",same), ("cross",other), ("adjacent",same[:,right-left == 1]),
                          ("at least half a song apart",same[:,right-left >= 8])):
        print(label, "q05/median/q95", np.quantile(scores,[.05,.5,.95]),
              "fraction below .5/.7", (scores<.5).mean(), (scores<.7).mean())
    for cutoff in (.5,.7):
        print("cutoff", cutoff, "songs with any pair below", (same.min(axis=1)<cutoff).sum(),
              "songs with median below", (np.median(same,axis=1)<cutoff).sum())
    print("matched position fraction higher within", (same > other).mean())


if __name__ == "__main__":
    main()
