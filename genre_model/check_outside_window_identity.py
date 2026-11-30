"""Compare center-to-edge identification against same-credit and disjoint-credit files."""
import numpy as np

from audit_outside_artists import credits
from check_discovery_window_cohesion import OUT, outside_windows


def main():
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as archive:
        names, labels = archive["files"], archive["new_like"]
    assert len(set(names)) == len(names)
    x = np.stack([w[[0, 7, 14]] for w in outside_windows(names, labels)])
    credited = [credits(name) for name in names]
    overlap = np.array([[bool(a & b) for b in credited] for a in credited])
    known = np.array([bool(c) for c in credited])
    different = known[:, None] & known[None, :] & ~overlap
    np.fill_diagonal(overlap, False)
    usable = overlap.any(axis=1) & different.any(axis=1)
    print("eligible / all", usable.sum(), len(names))
    for edge in (0, 2):
        sim = x[:, 1] @ x[:, edge].T
        own = sim.diagonal()
        print("edge", edge, "own median", np.median(own[usable]))
        for label, mask in (("shared", overlap), ("disjoint", different)):
            rows = []
            for i in np.flatnonzero(usable):
                other = sim[i, mask[i]]
                wins = np.mean((own[i] > other) + .5 * (own[i] == other))
                best = other.max()
                first = float(own[i] >= best) / (1 + np.sum(own[i] == other))
                rows.append([np.median(other), wins, first, 1 / (len(other) + 1)])
            median_other, wins, first, chance = np.array(rows).T
            print(label, "median of other medians / mean wins / top1 / random top1",
                  np.median(median_other), wins.mean(), first.mean(), chance.mean())


if __name__ == "__main__":
    main()
