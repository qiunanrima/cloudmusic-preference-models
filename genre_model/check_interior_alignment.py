"""Compare interior alignment to shuffled partners with identical track frequencies."""
import numpy as np

from check_discovery_ranks import discovery_scores
from check_holdout_cache_transfer import matched_windows


def alignment(x, left, right, trim):
    width = 15 - 2 * trim
    pos = np.arange(width)
    values = []
    for i, j in zip(left, right):
        block = x[i, trim:trim + width] @ x[j, trim:trim + width].T
        shifts = block[pos, (pos + pos[:, None]) % width].mean(axis=1)
        values.append((shifts[0] - shifts[1:].mean(), shifts[0] >= shifts[1:].max()))
    return np.asarray(values)


def main():
    names, _, _ = discovery_scores()
    indices, windows = zip(*matched_windows(names))
    np.testing.assert_array_equal(indices, np.arange(len(names)))
    x = np.stack(windows)
    mean = x.mean(axis=1)
    mean /= np.linalg.norm(mean, axis=1, keepdims=True)
    sim = mean @ mean.T
    a, b = np.triu_indices(len(x), 1)
    threshold = np.quantile(sim[a, b], .999)
    keep = sim[a, b] >= threshold
    left, right = a[keep], b[keep]
    x /= np.linalg.norm(x, axis=2, keepdims=True)
    rng = np.random.default_rng(731)
    controls = []
    for _ in range(20):
        p = rng.permutation(right)
        # Cross-swap invalid partners while preserving both endpoint frequency tables.
        for i in np.flatnonzero((left == p) | (sim[left, p] >= threshold)):
            allowed = ((p != left[i]) & (left != p[i]) &
                       (sim[left[i], p] < threshold) & (sim[left, p[i]] < threshold))
            j = rng.choice(np.flatnonzero(allowed))
            p[i], p[j] = p[j], p[i]
        assert np.all(left != p) and np.all(sim[left, p] < threshold)
        np.testing.assert_array_equal(np.sort(p), np.sort(right))
        controls.append(p)
    for trim in (0, 1, 3):
        actual = alignment(x, left, right, trim)
        baseline = [alignment(x, left, p, trim) for p in controls]
        summaries = np.array([(np.median(v[:, 0]), v[:, 1].mean()) for v in baseline])
        print("trim each end", trim, "pairs", len(left), "actual median gain/best rate",
              np.median(actual[:, 0]), actual[:, 1].mean(), "control min/median/max",
              np.quantile(summaries, [0, .5, 1], axis=0), flush=True)


if __name__ == "__main__":
    main()
