"""Ablate frozen diffusion errors on historical favorites or later discoveries."""
import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from benchmark_window_rerank import scorer
from cache_liked_windows import CACHE
from compare_outside_cosine import compare_auc
from export_128k_comparison import DIRS, OUT, load, readrows
from msclap_audio import default_vector_cache, read_vectors


def november_inputs():
    rows = readrows(OUT / "outside_likes_full_20261130.csv")
    names = np.array([r["file"] for r in rows])
    labels = np.array([r["new_like"] == "True" for r in rows])
    centers = []
    for name, liked in zip(names, labels):
        if liked:
            with np.load(CACHE / (name + ".npz")) as data:
                centers.append(data["windows"][7])
        else:
            centers.append(np.load(CACHE.parent / "outside_windows_20261130" / (name + ".npy"))[7])
    return names, labels, np.stack(centers), np.array([float(r["mse_center"]) for r in rows])


def october_inputs():
    with np.load(OUT / "october_holdout_timestep_20261130.npz") as data:
        names, labels, archived = data["files"], data["favorite"], data["four"]
    personal = load(DIRS["conditional_diffusion"] / "split.json")
    bg = load(DIRS["diffusion_background"] / "split.json")
    np.testing.assert_array_equal(names, personal["test"] + bg["background_test"])
    np.testing.assert_array_equal(labels, np.isin(names, personal["test"]))
    assert set(names).isdisjoint(personal["train"] + personal["validation"] +
                                 bg["background_train"] + bg["background_validation"])
    paths, vectors = read_vectors(default_vector_cache())
    index = {Path(p).name: i for i, p in enumerate(paths)}
    assert len(index) == len(paths)
    return names, labels, vectors[[index[n] for n in names]], archived


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--october", action="store_true", help="Evaluate held-out October favorites")
    names, labels, x, archived = october_inputs() if parser.parse_args().october else november_inputs()
    compute = scorer("RelativeDiff", torch.device("cuda"))
    personal, background = compute(x, return_errors=True)
    relative = background - personal
    np.testing.assert_allclose(relative, archived, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(np.lexsort((names, -relative))[:100], np.lexsort((names, -archived))[:100])
    np.testing.assert_allclose(compute(x[:8]), relative[:8], atol=1e-6, rtol=0)
    print("files, cases, maximum error", len(names), labels.sum(), np.abs(relative-archived).max())
    print("error rank correlation", spearmanr(personal, background).statistic)
    for name, scores in (("negative personal", -personal), ("positive background", background),
                         ("background minus personal", relative)):
        order = np.lexsort((names, -scores))
        print(name, roc_auc_score(labels, scores), [int(labels[order[:k]].sum()) for k in (10,50,100)],
              "median positive rank", np.median((np.argsort(order)+1)[labels]))
    print("relative minus negative personal", *compare_auc(labels, relative, -personal))
    print("relative minus positive background", *compare_auc(labels, relative, background))


if __name__ == "__main__":
    main()
