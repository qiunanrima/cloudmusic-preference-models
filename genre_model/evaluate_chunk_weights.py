"""Compare positional pooling on disjoint recordings with observed play counts."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from msclap_audio import adaptive_pool

from preference_knn import AudioEmbedder, PositiveKNN, PreferenceModel, ROOT, model_directory


WEIGHTS = {"center": [0, 0, 1, 0, 0], "uniform": [1]*5,
           "middle": [1, 2, 4, 2, 1], "early": [3, 4, 2, 1, 1],
           "late": [1, 1, 2, 4, 3], "interior": [1, 3, 2, 3, 1]}


def compare_holdout(path, model, refreshed_counts=None):
    """Paired bootstrap for the two planned comparisons on held-out recordings."""
    with np.load(path, allow_pickle=False) as data:
        start = int(data["selection_size"])
        scores = data["scores"][start:]
        counts = data["counts"][start:]
        files = data["files"][start:]
        schemes = list(data["schemes"])
    if refreshed_counts:
        records = json.loads(refreshed_counts.read_text(encoding="utf-8-sig"))["counts"]
        latest = []
        for filename in files:
            ids = model.behavior[model.by_name[filename]]["signal_ids"]
            observed = [records.get(sid, {}).get("playCount") for sid in ids]
            latest.append(max((n for n in observed if n is not None), default=np.nan))
        mask = np.isfinite(latest)
        counts, scores = np.asarray(latest)[mask], scores[mask]
    print("holdout", len(counts), {name: round(float(spearmanr(counts, scores[:, i]).statistic), 5)
                                   for i, name in enumerate(schemes)})
    from scipy.stats import rankdata
    rng = np.random.default_rng(731)
    indices = rng.integers(len(counts), size=(5000, len(counts)))
    def standardized_ranks(values):
        ranks = rankdata(values, axis=1)
        ranks -= ranks.mean(axis=1, keepdims=True)
        return ranks / np.linalg.norm(ranks, axis=1, keepdims=True)
    target = standardized_ranks(counts[indices])
    def correlations(scheme):
        ranks = standardized_ranks(scores[:, schemes.index(scheme)][indices])
        return np.sum(ranks * target, axis=1)
    adaptive = correlations("adaptive")
    for baseline in ("early", "uniform15"):
        delta = adaptive - correlations(baseline)
        print(baseline, "paired 95% interval", np.quantile(delta, [.025, .975]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, help="Score a query using a positional weighting")
    parser.add_argument("--weighting", choices=WEIGHTS, default="uniform")
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--compare", type=Path, help="Analyze saved adaptive evaluation scores")
    parser.add_argument("--refreshed-counts", type=Path, help="Evaluate against a new wiki count snapshot")
    args = parser.parse_args()
    model = PreferenceModel(model_directory(None))
    if args.compare:
        compare_holdout(args.compare, model, args.refreshed_counts)
        return
    if args.audio:
        audio = args.audio.resolve()
        blocks = AudioEmbedder().embed_file(audio, blocks=15 if args.adaptive else 5)
        name = audio.name if audio.parent == ROOT.resolve() else None
        supports = [model.predict_vector(v, filename=name)["raw_support"] for v in blocks]
        if args.adaptive:
            score, sections = adaptive_pool(blocks, np.array(supports), .85)
            print(json.dumps({"weighted_support": score, "sections": sections}, indent=2))
            return
        weights = WEIGHTS[args.weighting]
        print(json.dumps({"file": str(audio), "weights": weights,
                          "block_support": supports,
                          "weighted_support": np.average(supports, weights=weights)},
                         ensure_ascii=False, indent=2))
        return
    rng = np.random.default_rng(731)
    known = rng.permutation(np.flatnonzero(np.isfinite(model.counts)))
    _, first = np.unique(model.recordings[known], return_index=True)
    queries = known[np.sort(first)[:240]]
    ref = ~np.isin(model.recordings, model.recordings[queries])
    vectors = model.vectors[ref]
    knn = PositiveKNN(vectors @ vectors.T, model.weights[ref], model.counts[ref],
                      model.config["k"], model.config["tau"])
    encoder = AudioEmbedder()
    scores = []
    for i in queries:
        chunks = encoder.embed_file(ROOT / model.rows[i]["文件"], blocks=15 if args.adaptive else 5)
        sim = chunks @ vectors.T
        support = knn.predict(sim, sim > .995)[0]
        fixed = support[1::3] if args.adaptive else support
        row = [np.average(fixed, weights=w) for w in WEIGHTS.values()]
        if args.adaptive:
            row.extend([support.mean(), adaptive_pool(chunks, support, .85)[0]])
        scores.append(row)
        if len(scores) % 20 == 0:
            print(len(scores), flush=True)
    scores = np.array(scores)
    targets = model.counts[queries]
    schemes = list(WEIGHTS) + (["uniform15", "adaptive"] if args.adaptive else [])
    for split, part in [("selection", slice(0, 120)), ("holdout", slice(120, None))]:
        result = {key: spearmanr(scores[part, j], targets[part]).statistic
                  for j, key in enumerate(schemes)}
        print(json.dumps({split: result}))
    path = Path(__file__).parent / "outputs" / "chunk_weight_scores.npz"
    if args.adaptive:
        path = path.with_name("adaptive_chunk_scores.npz")
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, scores=scores, counts=targets, schemes=schemes,
                        files=[model.rows[i]["文件"] for i in queries], selection_size=120)


if __name__ == "__main__":
    main()
