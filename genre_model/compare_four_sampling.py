"""Compare archived four-song center queries and available current multi-window audio."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from cache_liked_windows import CACHE, MODEL
from msclap_audio import AudioEmbedder, read_vectors
from preference_knn import ROOT, PositiveKNN, PreferenceModel


def main():
    out = Path(__file__).parent / "outputs"
    paths, archived = read_vectors(out / "four_song_vectors_128k.npz")
    prior = PreferenceModel(ROOT / "models_archive/knn_preference/20261030_128k_liked_files_v1")
    current = PreferenceModel(MODEL)
    centers = []
    for row in current.rows:
        with np.load(CACHE / (row["文件"] + ".npz")) as f:
            centers.append(f["windows"][7])
    centers = np.stack(centers)
    index = PositiveKNN(centers @ centers.T, current.weights, current.counts,
                        current.config["k"], current.config["tau"])
    encoder = None
    rows = []
    for path, vector in zip(map(Path, paths), archived):
        result = prior.predict_vector(vector, filename=path.name)
        row = dict(song=path.name, archived_center_percentile=result["match_score"],
                   archived_center_cosine=result["nearest_audio_cosine"],
                   archived_neighbor=result["neighbors"][0]["file"])
        source = path if path.exists() else ROOT / path.name
        if source.is_file():
            target = CACHE / (source.name + ".npz")
            if target.exists() and source.parent == ROOT:
                with np.load(target) as f:
                    blocks = f["windows"]
            else:
                encoder = encoder or AudioEmbedder()
                blocks = encoder.embed_file(source, blocks=15)
            sim = blocks @ centers.T
            exclude = sim > .995
            known = current.by_name.get(source.name)
            if known is not None:
                exclude |= current.recordings == current.recordings[known]
            raw = index.predict(sim, exclude)[0]
            nearest = np.where(exclude, -np.inf, sim).argmax(axis=1)
            cosine = sim[np.arange(15), nearest]
            row.update(source=str(source), current_center_cosine=cosine[7],
                       current_center_neighbor=current.rows[nearest[7]]["文件"],
                       five_weighted_cosine=np.average(cosine[1::3], weights=[3, 4, 2, 1, 1]),
                       current_center_support=raw[7],
                       five_weighted_support=np.average(raw[1::3], weights=[3, 4, 2, 1, 1]))
        rows.append(row)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (out / "four_sampling_20261129.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, ensure_ascii=False, indent=2, default=float))
    with np.load(out / "replay_delta_windows_20261129.npz") as data:
        labels = data["delta"] > 0
        print("any new play", labels.sum(), "no new play", (~labels).sum())
        print(dict(zip(data["schemes"], [round(roc_auc_score(labels, s), 4)
                                         for s in data["predictions"].T])))


if __name__ == "__main__":
    main()
