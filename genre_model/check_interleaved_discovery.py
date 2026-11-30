"""Alternate two frozen ranking methods under the same unique-track budget."""
import numpy as np

from check_discovery_ranks import discovery_scores


def interleave(first, second):
    streams = (iter(first), iter(second))
    seen = set()
    result = []
    for turn in range(len(first)):
        track = next(i for i in streams[turn % 2] if i not in seen)
        seen.add(track)
        result.append(track)
    return np.asarray(result)


def main():
    names, labels, scores = discovery_scores()
    four, single, ar = [np.lexsort((names, -s)) for s in scores]
    for name, diffusion in (("four", four), ("single", single)):
        for first, second in ((diffusion, ar), (ar, diffusion)):
            ranking = interleave(first, second)
            np.testing.assert_array_equal(np.sort(ranking), np.arange(len(labels)))
            prefix = ranking[:50]
            hits = np.flatnonzero(labels[prefix])
            print(name, "AR first", first is ar, "top50 hit positions", hits + 1,
                  "songs", names[prefix[hits]].tolist(), "all positive ranks",
                  (np.flatnonzero(labels[ranking]) + 1).tolist(),
                  "top50 overlap with diffusion/AR",
                  len(set(prefix) & set(diffusion[:50])), len(set(prefix) & set(ar[:50])))


if __name__ == "__main__":
    main()
