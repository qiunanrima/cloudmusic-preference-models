"""Artist-grouped out-of-fold replay ranking on previously unused query songs."""
import argparse
from pathlib import Path

import numpy as np
from window_replay import fit_ridge, section_feature
import learned_sections
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

from cache_liked_windows import CACHE, MODEL
from msclap_audio import adaptive_pool, unit_rows
from preference_knn import PositiveKNN, PreferenceModel, artist_groups


def compare_scores(path):
    """Paired resampling of artist components, preserving every song in a component."""
    with np.load(path) as data:
        pred, counts, groups = data["predictions"], data["counts"], data["groups"]
        files = data["files"]
    pairs = [(2, 0), (2, 1)]
    if pred.shape[1] >= 6:
        center_index = pred.shape[1]
        with np.load(path.with_name("replay_oof_center.npz")) as center:
            for values, field in [(files, "files"), (counts, "counts"), (groups, "groups")]:
                if not np.array_equal(values, center[field]):
                    raise ValueError(f"Unpaired center results: {field}")
            pred = np.column_stack((pred, center["predictions"][:, 2]))
        fresh_center = 9 if center_index >= 10 else center_index
        pairs = [(2, 3), (4, 3), (5, 3), (2, fresh_center), (5, fresh_center), (5, 2)]
        if center_index >= 7:
            pairs.extend([(6, fresh_center), (6, 3), (6, 5)])
        if center_index >= 8:
            pairs.extend([(7, 5), (7, 6), (7, fresh_center), (7, 3)])
        if center_index >= 9:
            pairs.append((7, 8))
    from scipy.stats import rankdata
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    def correlations(indices):
        ranks = rankdata(np.column_stack((counts[indices], pred[indices])), axis=0)
        ranks -= ranks.mean(axis=0)
        ranks /= np.linalg.norm(ranks, axis=0)
        return ranks[:, 0] @ ranks[:, 1:]
    rho = correlations(np.arange(len(counts)))
    rng = np.random.default_rng(284)
    samples = np.stack([correlations(np.concatenate([blocks[j] for j in
                        rng.integers(len(blocks), size=len(blocks))])) for _ in range(2000)])
    for model, baseline in pairs:
        print(model, baseline, rho[model] - rho[baseline],
              np.quantile(samples[:, model] - samples[:, baseline], [.025, .975]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", action="store_true")
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--pilot", type=int, help="Run a bounded smoke evaluation on cached songs")
    args = parser.parse_args()
    if args.compare:
        compare_scores(args.compare)
        return
    model = PreferenceModel(MODEL)
    names = np.array([r["文件"] for r in model.rows])
    old = Path(__file__).parent / "outputs/adaptive_chunk_scores.npz"
    with np.load(old) as data:
        used = np.isin(names, data["files"])
    use = np.isfinite(model.counts) & ~np.isin(model.recordings, model.recordings[used])
    ids = np.flatnonzero(use)
    if args.pilot:
        ids = np.array([i for i in ids if (CACHE / (names[i] + ".npz")).exists()][:args.pilot])
    groups = artist_groups(model.rows, model.recordings)[ids]
    vectors = model.vectors[ids]
    y = np.log1p(model.counts[ids])
    pooled = vectors
    windows = []
    if args.windows:
        means = []
        for name in names[ids]:
            with np.load(CACHE / (name + ".npz")) as data:
                blocks = data["windows"]
                windows.append(blocks)
                means.append(blocks.mean(axis=0))
        pooled = unit_rows(means)
        windows = np.stack(windows)
        vectors = windows[:, 7]
        sections = np.stack([section_feature(blocks) for blocks in windows])
        section_data = [np.stack(field) for field in zip(*(learned_sections.describe(b) for b in windows))]
    predictions = np.zeros((len(ids), 10 if args.windows else 3))
    for train, test in GroupKFold(5).split(vectors, y, groups):
        ref = vectors[train]
        knn = PositiveKNN(ref @ ref.T, model.weights[ids[train]], model.counts[ids[train]],
                          model.config["k"], model.config["tau"])
        similarities = vectors[test] @ ref.T
        support, replay, *_ = knn.predict(similarities, similarities > .995)
        predictions[test, 0] = support
        predictions[test, 1] = replay
        # Centering per training fold keeps the ridge intercept unpenalized.
        coef, intercept = fit_ridge(pooled[train], y[train])
        predictions[test, 2] = pooled[test] @ coef + intercept
        if args.windows:
            center_coef, center_bias = fit_ridge(vectors[train], y[train])
            predictions[test, 9] = vectors[test] @ center_coef + center_bias
            section_coef, section_bias = fit_ridge(sections[train], y[train])
            predictions[test, 5] = sections[test] @ section_coef + section_bias
            gate, learned_coef, bias = learned_sections.fit(*(v[train] for v in section_data), y[train])
            learned_x, _, _ = learned_sections.pool(*(v[test] for v in section_data), gate)
            predictions[test, 6] = learned_x @ learned_coef + bias
            import section_network as net
            for column, learn_weights in [(7, True), (8, False)]:
                network = net.train([v[train] for v in section_data], y[train], learn_weights)
                with net.torch.inference_mode():
                    guesses, _ = network(*net.tensors([v[test] for v in section_data]))
                predictions[test, column] = guesses.numpy()
            for i in test:
                five = windows[i, 1::3] @ ref.T
                raw = knn.predict(five, five > .995)[0]
                predictions[i, 3] = np.average(raw, weights=[3, 4, 2, 1, 1])
                block_scores = windows[i] @ coef + intercept
                predictions[i, 4] = adaptive_pool(windows[i], block_scores)[0]
    print(len(y), [round(float(spearmanr(y, col).statistic), 5) for col in predictions.T])
    tag = "windows" if args.windows else "center"
    if args.pilot:
        tag += "_pilot"
    np.savez_compressed(old.parent / f"replay_oof_{tag}.npz", predictions=predictions,
                        counts=model.counts[ids], files=names[ids], groups=groups)


if __name__ == "__main__":
    main()
