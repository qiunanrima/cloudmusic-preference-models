"""Fit and score audio-only ridge models of observed log1p playback counts."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from msclap_audio import AudioEmbedder, PREPROCESS_ID, adaptive_pool, read_vectors, unit_rows


def section_feature(blocks):
    """Combine section embeddings with the same song-specific weights at fit and inference."""
    _, sections = adaptive_pool(blocks, np.zeros(len(blocks)))
    pooled = np.zeros(blocks.shape[1])
    for section in sections:
        a = round(section["start_fraction"] * len(blocks))
        b = round(section["end_fraction"] * len(blocks))
        pooled += section["weight"] * blocks[a:b].mean(axis=0)
    return unit_rows(pooled[None])[0]


def fit_ridge(features, target):
    mean = features.mean(axis=0)
    x = features - mean
    kernel = x @ x.T
    kernel.flat[::len(x) + 1] += 1.
    coef = x.T @ solve(kernel, target - target.mean(), assume_a="pos")
    return coef, float(target.mean() - mean @ coef)


def main():
    from cache_liked_windows import CACHE, MODEL
    from preference_knn import PreferenceModel
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    train = commands.add_parser("train")
    train.add_argument("--mode", choices=["center", "windows", "sections", "hybrid"], required=True)
    train.add_argument("--out", type=Path, required=True)
    predict = commands.add_parser("predict")
    predict.add_argument("audio", type=Path)
    predict.add_argument("--model", type=Path, required=True)
    rank = commands.add_parser("rank", help="Rank unlabeled library songs with a center model")
    rank.add_argument("--model", type=Path, required=True)
    rank.add_argument("--cache", type=Path, required=True)
    rank.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "train":
        model = PreferenceModel(MODEL)
        ids = np.flatnonzero(np.isfinite(model.counts))
        features = model.vectors[ids]
        extra = {}
        if args.mode != "center":
            means, centers = [], []
            for i in ids:
                with np.load(CACHE / (model.rows[i]["文件"] + ".npz")) as f:
                    if str(f["protocol"]) != PREPROCESS_ID:
                        raise ValueError("Window cache preprocessing mismatch")
                    blocks = f["windows"]
                    centers.append(blocks[7])
                    means.append(section_feature(blocks) if args.mode == "sections"
                                 else blocks.mean(axis=0))
            features = unit_rows(means)
            if args.mode == "hybrid":
                extra = dict(centers=np.stack(centers), counts=model.counts[ids],
                             weights=model.weights[ids], k=model.config["k"], tau=model.config["tau"],
                             filenames=[model.rows[i]["文件"] for i in ids], recordings=model.recordings[ids])
        coef, intercept = fit_ridge(features, np.log1p(model.counts[ids]))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        temp = args.out.with_suffix(".tmp.npz")
        np.savez_compressed(temp, coef=coef, intercept=intercept, mode=args.mode,
                            protocol=PREPROCESS_ID, training_songs=len(ids), source=str(MODEL), **extra)
        temp.replace(args.out)
        print(args.out, len(ids))
    else:
        with np.load(args.model) as data:
            if str(data["protocol"]) != PREPROCESS_ID:
                raise ValueError("Model preprocessing mismatch")
            mode = str(data["mode"])
            coef, intercept = data["coef"], float(data["intercept"])
            if mode == "hybrid":
                extra = {k: data[k] for k in ("centers", "counts", "weights", "k", "tau", "filenames", "recordings")}
        if args.action == "rank":
            import csv
            if mode != "center":
                raise ValueError("Library cache contains central-window embeddings")
            paths, vectors = read_vectors(args.cache)
            favorites = PreferenceModel(MODEL)
            scores = vectors @ coef + intercept
            candidates = [i for i, p in enumerate(paths) if Path(p).name not in favorites.by_name]
            candidates.sort(key=lambda i: -scores[i])
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(["rank", "file", "predicted_log_replay"])
                for rank_number, i in enumerate(candidates, 1):
                    writer.writerow([rank_number, paths[i], float(scores[i])])
            print(args.out, len(candidates))
            return
        blocks = AudioEmbedder().embed_file(args.audio, blocks=1 if mode == "center" else 15)
        result = {"file": str(args.audio), "mode": mode}
        if mode != "center":
            scores = blocks @ coef + intercept
            result["adaptive_log_replay"], result["sections"] = adaptive_pool(blocks, scores)
            feature = (section_feature(blocks) if mode == "sections"
                       else unit_rows(blocks.mean(axis=0, keepdims=True))[0])
        else:
            feature = blocks
        result["predicted_log_replay"] = float(feature @ coef + intercept)
        if mode == "hybrid":
            from preference_knn import PositiveKNN, ROOT
            ref = extra["centers"]
            sim = blocks[7:8] @ ref.T
            exclude = sim > .995
            query = args.audio.resolve()
            same = np.flatnonzero(extra["filenames"] == query.name)
            if query.parent == ROOT and len(same):
                exclude |= extra["recordings"][None] == extra["recordings"][same[0]]
            knn = PositiveKNN(ref @ ref.T, extra["weights"], extra["counts"],
                              int(extra["k"]), float(extra["tau"]))
            neighbor = float(knn.predict(sim, exclude)[1][0])
            result["ridge_log_replay"] = result["predicted_log_replay"]
            result["neighbor_log_replay"] = neighbor
            result["predicted_log_replay"] = (result["ridge_log_replay"] + neighbor) / 2
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
