"""Decompose the early-versus-late phase error by archived artist component."""
import numpy as np

from check_phase_rescore import OUT, phase_errors


def main():
    with np.load(OUT / "archive_windows_20261130.npz") as d:
        w, groups = d["RelativeDiff"], d["groups"]
    phases = np.stack([w[:, i::5].mean(axis=1) for i in range(5)], axis=1)
    errors = abs(phases - w.mean(axis=1, keepdims=True))
    _, idx, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    means = np.array([errors[idx == g].mean(axis=0) for g in range(len(sizes))])
    largest = sizes.argmax()
    assert (sizes == sizes.max()).sum() == 1
    overall = np.average(means, weights=sizes, axis=0)
    np.testing.assert_allclose(overall, phase_errors(w))
    for name, avg in (("by song", overall), ("by group", means.mean(axis=0)),
                      ("largest only", means[largest]), ("others by song", errors[idx != largest].mean(axis=0))):
        print(name, "MAE by phase / late minus early", avg, avg[3]-avg[1])
    gap = means[:, 3] - means[:, 1]
    rng = np.random.default_rng(731)
    draws = rng.integers(len(sizes), size=(5000, len(sizes)))
    print("songs/groups/largest", len(w), len(sizes), sizes[largest])
    print("groups early / tie / late", (gap>0).sum(), (gap==0).sum(), (gap<0).sum())
    print("group-equal gap interval", np.quantile(gap[draws].mean(axis=1), [.025, .975]))
    print("song-weighted gap contributions: largest / others",
          gap[largest]*sizes[largest]/len(w), np.sum(np.delete(gap*sizes, largest))/len(w))


if __name__ == "__main__":
    main()
