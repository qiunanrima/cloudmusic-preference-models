"""Retrospective paired comparison using the archived October KNN."""
import hashlib
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from cache_liked_windows import CACHE
from compare_outside_cosine import compare_auc
from export_128k_comparison import DIRS, OUT, ROOT, readrows
from msclap_audio import default_vector_cache, unit_rows
from preference_knn import PreferenceModel, percentile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def paired_inputs():
    model = PreferenceModel(DIRS["knn_preference"])
    config = model.config
    for key, path in (("signals", Path(config["signals_path"])), ("labels", Path(config["labels_path"])),
                      ("liked_files", ROOT / "ncm-playback-dl/tmp/liked-files.txt")):
        assert digest(path) == config[key + "_sha256"]
    cache_paths = [default_vector_cache(), *(OUT.parent / "cache").glob("library_msclap*.npz")]
    archived_cache = next((p for p in dict.fromkeys(cache_paths)
                           if p.is_file() and digest(p) == config["cache_sha256"]), None)
    assert archived_cache is not None
    rows = readrows(OUT / "outside_likes_full_20261130.csv")
    assert {r["new_like"] for r in rows} == {"True", "False"}
    names = np.array([r["file"] for r in rows])
    labels = np.array([r["new_like"] == "True" for r in rows])
    assert len(set(names)) == len(rows) == 1846 and labels.sum() == 15
    assert set(names).isdisjoint(model.by_name)
    windows = []
    for name, added in zip(names, labels):
        if added:
            with np.load(CACHE / (name + ".npz")) as data:
                windows.append(data["windows"][7])
        else:
            windows.append(np.load(CACHE.parent / "outside_windows_20261130" / (name + ".npy"))[7])
    query = unit_rows(np.stack(windows))
    reference = unit_rows(model.vectors)
    raw = []
    for batch in np.array_split(query, (len(query) + 31) // 32):
        similarity = np.clip(batch @ reference.T, -1., 1.)
        raw.extend(model._index(False).predict(similarity, similarity > .995)[0])
    raw = np.array(raw)
    score = np.round(percentile(raw, model.calibration_audio), 2)
    for i in np.linspace(0, len(query)-1, 4, dtype=int):
        result = model.predict_vector(query[i])
        assert np.isclose(result["raw_support"], raw[i], atol=1e-5) and result["match_score"] == score[i]
    diffusion = np.array([float(r["mse_center"]) for r in rows])
    return names, labels, diffusion, score, raw, archived_cache, len(reference), np.isnan(model.counts).sum()


def main():
    names, labels, diffusion, score, raw, _, n_reference, unknown = paired_inputs()
    print("reference, unknown playback", n_reference, unknown)
    print("candidates, added", len(names), labels.sum())
    for method, values in (("knn", score), ("knn_raw", raw), ("diffusion", diffusion)):
        top = np.lexsort((names, -values))[:50]
        print(method, roc_auc_score(labels, values), labels[top].sum())
    print("paired diffusion minus KNN AUC", compare_auc(labels, diffusion, score))


if __name__ == "__main__":
    main()
