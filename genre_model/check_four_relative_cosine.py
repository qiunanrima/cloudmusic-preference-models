"""Calibrate the four archived queries against the October holdout, excluding self."""
from pathlib import Path

import numpy as np

from export_128k_comparison import DIRS, OUT, load
from msclap_audio import default_vector_cache, read_vectors


def main():
    paths, library = read_vectors(default_vector_cache())
    index = {Path(p).name: i for i, p in enumerate(paths)}
    assert len(index) == len(paths)
    liked = np.array(load(DIRS["conditional_diffusion"] / "split.json")["train"])
    bg = np.array(load(DIRS["diffusion_background"] / "split.json")["background_train"])
    with np.load(OUT / "october_holdout_timestep_20261130.npz") as ref:
        held = ref["files"]
    assert set(held).isdisjoint(liked) and set(held).isdisjoint(bg)
    query_paths, queries = read_vectors(OUT / "four_song_vectors_128k.npz")
    matrix = np.vstack((queries, library[[index[n] for n in held]]))
    similarities = [matrix @ library[[index[n] for n in names]].T for names in (liked, bg)]
    for i, path in enumerate(query_paths):
        name = Path(path).name
        favorite, background = [s[:, names != name].max(axis=1) for s, names in zip(similarities, (liked, bg))]
        for scores, refs in ((favorite, liked), (background, bg)):
            direct = max(float(queries[i] @ library[index[n]]) for n in refs if n != name)
            np.testing.assert_allclose(scores[i], direct, atol=2e-6, rtol=0)
        gain = favorite - background
        keep = held != name
        def percentile(scores):
            comparison = scores[len(queries):][keep]
            return 100 * (np.mean(comparison < scores[i]) + .5 * np.mean(comparison == scores[i]))
        print(name, "ref exclusions", sum(liked == name), sum(bg == name), "calibration", keep.sum(),
              "fav/bg/difference", favorite[i], background[i], gain[i],
              "percentiles single/relative", percentile(favorite), percentile(gain))


if __name__ == "__main__":
    main()
