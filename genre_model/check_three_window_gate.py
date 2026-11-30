"""Distill full diffusion means into three weighted representative scores."""
import argparse

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import roc_auc_score
import torch
from torch import nn

from check_temporal_diffusion_windows import load_windows
from check_three_section_components import OUT, outside_windows


def inputs(names, cache_labels, scores):
    features, selected = [], []
    for w, s in zip(outside_windows(names, cache_labels), scores, strict=True):
        x = w.astype(np.float64)
        sim = x @ x.T
        row, values = [], []
        for i in (0, 5, 10):
            block = sim[i:i+5, i:i+5]
            j = i + block.sum(axis=0).argmax()
            row.extend((block.mean(), sim[j].mean(), s[j]))
            values.append(s[j])
        features.append(row)
        selected.append(values)
    return tuple(torch.tensor(np.asarray(a), dtype=torch.float32) for a in (features, selected))


def main(playlist, compare_ranking=False):
    torch.set_num_threads(1)
    _, _, month, short, test, _ = load_windows(playlist, ("files", "RelativeDiff"))
    names = test["files"]
    scores = test["RelativeDiff"]
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as d:
        assert set(names).isdisjoint(d["files"])
        x, train_s = inputs(d["files"], d["new_like"], d["diffusion"])
        target = torch.tensor(d["diffusion"].mean(axis=1), dtype=torch.float32)
    z, test_s = inputs(names, np.ones(len(names), bool), scores)
    avg, scale = x.mean(0), x.std(0)
    assert torch.all(scale > 0)
    x, z = (x - avg) / scale, (z - avg) / scale
    full = scores.mean(axis=1)
    ref_top = set(np.lexsort((names, -full))[:50])

    def report(name, pred):
        top = np.lexsort((names, -pred))[:50]
        print(name, "MAE/rho/overlap", abs(pred-full).mean(), spearmanr(pred, full).statistic,
              len(ref_top.intersection(top)), "AUC/hits", [(roc_auc_score(y > 0, pred),
              int((y[top] > 0).sum())) for y in (month, short)], "Kendall", kendalltau(full, pred).statistic)

    report("equal", test_s.mean(1).numpy())
    runs = [("constant", 731), ("neural", 731), ("neural", 732), ("neural", 733)]
    if compare_ranking:
        runs.extend(("pairwise", seed) for seed in (731, 732, 733))
    for mode, seed in runs:
        torch.manual_seed(seed)
        if mode == "constant":
            gate = nn.Linear(1, 3, bias=False)
            nn.init.zeros_(gate.weight)
            a, b = torch.ones(len(x), 1), torch.ones(len(z), 1)
        else:
            gate = nn.Sequential(nn.Linear(x.shape[1], 8), nn.Tanh(), nn.Linear(8, 3))
            a, b = x, z
        optimizer = torch.optim.Adam(gate.parameters(), lr=.01)
        pairs = torch.Generator().manual_seed(731)
        target_scale = target.std()
        for _ in range(200):
            pred = (gate(a).softmax(1) * train_s).sum(1)
            if mode == "pairwise":
                left, right = torch.randint(len(target), (2, 8192), generator=pairs)
                direction = (target[left] - target[right]).sign()
                margin = direction * (pred[left] - pred[right]) / (.1 * target_scale)
                loss = nn.functional.softplus(-margin[direction != 0]).mean()
            else:
                loss = ((pred - target) / target_scale).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            report(f"{mode}-{seed}", (gate(b).softmax(1) * test_s).sum(1).numpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("playlist")
    parser.add_argument("--compare-ranking", action="store_true")
    args = parser.parse_args()
    main(args.playlist, args.compare_ranking)
