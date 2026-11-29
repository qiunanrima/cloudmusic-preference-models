"""Forecast increases between two observed wiki snapshots with October-only training."""
import json
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

from preference_knn import ROOT, PositiveKNN, PreferenceModel, artist_groups
from window_replay import fit_ridge


def report_delta(path):
    """Paired uncertainty for learned vs frozen weights on the same November increments."""
    from scipy.stats import rankdata
    with np.load(path) as data:
        predictions = data["predictions"]
        names = list(data["schemes"])
        outcomes, groups = data["delta"], data["groups"]
    neural, fixed = (predictions[:, names.index(k)] for k in ("neural_gate", "frozen_gate"))
    def difference(ids):
        ranks = rankdata(np.column_stack((outcomes[ids], neural[ids], fixed[ids])), axis=0)
        corr = np.corrcoef(ranks.T)
        return corr[0, 1] - corr[0, 2]
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(284)
    boot = [difference(np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))]))
            for _ in range(2000)]
    print("neural minus frozen", difference(np.arange(len(groups))), np.quantile(boot, [.025, .975]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", action="store_true")
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.compare:
        report_delta(args.compare)
        return
    model = PreferenceModel(ROOT / "models_archive/knn_preference/20261030_128k_liked_files_v1")
    tmp = ROOT / "ncm-playback-dl/tmp"
    old, new = [json.loads((tmp / f).read_text(encoding="utf-8-sig"))["counts"]
                for f in ("playcounts.json", "playcounts_20261129.json")]
    groups = artist_groups(model.rows, model.recordings)
    ids = np.flatnonzero(np.isfinite(model.counts))
    if args.windows:
        from cache_liked_windows import CACHE
        from learned_sections import describe
        import section_network as net
        from window_replay import section_feature
        native_path = Path(__file__).parent / "cache/library_msclap.npz"
        with np.load(native_path, allow_pickle=False) as native:
            native_map = {Path(p).name: v for p, v in zip(native["paths"], native["vectors"])}
        rows, features, means, centers, five_windows, kept = [], [], [], [], [], []
        for i in ids:
            name = model.rows[i]["文件"]
            path = CACHE / (name + ".npz")
            if not path.exists():
                continue
            with np.load(path) as data:
                blocks = data["windows"]
                original = native_map.get(name)
                native_match = (original is not None and
                                blocks[7] @ original / np.linalg.norm(original) >= .95)
                if blocks[7] @ model.vectors[i] < .999 and not native_match:
                    continue
                kept.append(i)
                centers.append(blocks[7])
                five_windows.append(blocks[1::3])
                mean = blocks.mean(axis=0)
                means.append(mean / np.linalg.norm(mean))
                rows.append(describe(blocks))
                features.append(section_feature(blocks))
        ids = np.array(kept)
        print("October acoustic identity check", len(ids), flush=True)
        fields = [np.stack(f) for f in zip(*rows)]
        features = np.stack(features)
        centers = np.stack(centers)
        means = np.stack(means)
        five_windows = np.stack(five_windows)
    else:
        centers = model.vectors[ids]
    labels = ["support", "neighbor_replay", "ridge"]
    if args.windows:
        labels += ["fixed_section_ridge", "neural_gate", "frozen_gate", "uniform_ridge", "hybrid",
                   "five_window_support"]
    predictions = np.zeros((len(ids), len(labels)))
    for train, test in GroupKFold(5).split(ids, groups=groups[ids]):
        a, b = ids[train], ids[test]
        ref = centers[train]
        sim = centers[test] @ ref.T
        knn = PositiveKNN(ref @ ref.T, model.weights[a], model.counts[a],
                          model.config["k"], model.config["tau"])
        support, replay, *_ = knn.predict(sim, sim > .995)
        coef, intercept = fit_ridge(ref, np.log1p(model.counts[a]))
        predictions[test, :3] = np.column_stack((support, replay, centers[test] @ coef + intercept))
        if args.windows:
            y = np.log1p(model.counts[a])
            coef, bias = fit_ridge(features[train], y)
            predictions[test, 3] = features[test] @ coef + bias
            coef, bias = fit_ridge(means[train], y)
            predictions[test, 6] = means[test] @ coef + bias
            predictions[test, 7] = (predictions[test, 6] + replay) / 2
            for i in test:
                five_sim = five_windows[i] @ ref.T
                raw = knn.predict(five_sim, five_sim > .995)[0]
                predictions[i, 8] = np.average(raw, weights=[3, 4, 2, 1, 1])
            for column, learned in [(4, True), (5, False)]:
                network = net.train([v[train] for v in fields], y, learned)
                with net.torch.inference_mode():
                    guesses, _ = network(*net.tensors([v[test] for v in fields]))
                predictions[test, column] = guesses.numpy()
    verified, delta = [], []
    for j, i in enumerate(ids):
        signals = model.behavior[i]["signal_ids"]
        if len(signals) != 1:
            continue
        sid = signals[0]
        before = old.get(sid, {}).get("playCount")
        after = new.get(sid, {}).get("playCount")
        if before != model.counts[i] or after is None or after < before:
            continue
        verified.append(j)
        delta.append(after - before)
    outputs = predictions[verified]
    deltas = np.array(delta)
    print("paired songs, positive increases, total plays", len(delta), sum(deltas > 0), sum(delta))
    for label, scores in zip(labels, outputs.T):
        print(label, "rho", spearmanr(delta, scores).statistic,
              "plays in top 100", deltas[np.argsort(-scores)[:100]].sum())
    filename = "replay_delta_windows_20261129.npz" if args.windows else "replay_delta_20261129.npz"
    np.savez_compressed(Path(__file__).parent / "outputs" / filename, schemes=labels,
                        files=[model.rows[i]["文件"] for i in ids[verified]],
                        predictions=outputs, delta=deltas, groups=groups[ids[verified]])


if __name__ == "__main__":
    main()
