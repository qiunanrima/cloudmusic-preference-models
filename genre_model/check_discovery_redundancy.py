"""Skip extremely similar recordings when filling a fixed 50-track list."""
import numpy as np

from check_discovery_ranks import discovery_scores
from check_interleaved_discovery import interleave
from check_list_audio_diversity import audio_representations


def main():
    names, labels, scores = discovery_scores()
    _, means = audio_representations(names)
    x = np.stack(means)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    similarity = x @ x.T
    unique_pairs = similarity[np.triu_indices(len(names), 1)]
    threshold = np.quantile(unique_pairs, .999)
    print("pairs, threshold", len(unique_pairs), threshold)
    four, single, ar = [np.lexsort((names, -s)) for s in scores]
    for method, ranking in (("four", four), ("single", single), ("AR", ar),
                            ("four+AR", interleave(four, ar)), ("single+AR", interleave(single, ar))):
        selected = []
        for depth, i in enumerate(ranking, 1):
            if selected and similarity[i, selected].max() >= threshold:
                continue
            selected.append(i)
            if len(selected) == 50:
                break
        assert len(selected) == 50
        old = ranking[:50]
        count = []
        mean = []
        for idx in (old, selected):
            pairs = similarity[np.ix_(idx, idx)][np.triu_indices(50, 1)]
            count.append(int((pairs >= threshold).sum()))
            mean.append(round(float(pairs.mean()), 5))
        assert count[1] == 0
        print(method, "pairs", count, "mean", mean, "replacements", len(set(selected) - set(old)),
              "depth", depth, "hits", labels[old].sum(), labels[selected].sum(),
              "retained hits", len(set(old[labels[old]]) & set(np.array(selected)[labels[selected]])))


if __name__ == "__main__":
    main()
