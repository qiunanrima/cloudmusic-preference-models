"""Compare window aggregation on frozen AR and diffusion using identical songs."""
import argparse

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from benchmark_window_rerank import scorer
from cache_liked_windows import CACHE
from export_128k_comparison import DIRS, OUT, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    suffix = "_full" if parser.parse_args().full else ""
    with np.load(OUT / f"outside_representative{suffix}_20261130.npz") as data:
        names, y, weights, diffusion = [data[k] for k in ("files", "new_like", "weights", "scores")]
    split = load(DIRS["ar_preference"] / "split.json")
    for branch, prefix in (("personal", ""), ("background", "background_")):
        for subset in ("train", "validation"):
            assert set(names).isdisjoint(split[branch][prefix + subset])
    torch.set_num_threads(2)
    compute = scorer("RelativeAR", torch.device("cpu"))
    ar = []
    for start in range(0, len(names), 32):
        windows = []
        for name, liked in zip(names[start:start+32], y[start:start+32]):
            if liked:
                with np.load(CACHE / (name + ".npz")) as d:
                    windows.append(d["windows"])
            else:
                windows.append(np.load(CACHE.parent / "outside_windows_20261130" / (name + ".npy")))
        x = np.concatenate(windows)
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
        ar.append(compute(x).reshape(len(windows), 15))
    ar = np.concatenate(ar)
    assert ar.shape == weights.shape == diffusion.shape
    report = ["# 歌单外排序中的 AR 与扩散分块对照", "",
              f"十月冻结模型在相同 {y.sum()} 首新增收藏与 {(~y).sum()} 首未观察到收藏的歌上打分。"
              "AR 用个人减背景的对数似然，扩散用背景减个人的去噪平方误差。"
              "两种模型共享每首歌的十五个音频窗口及其相似度权重；中央窗取第八窗。",
              "", "| 模型 | 聚合 | AUC | 相对本模型中央窗 | 差值 95% 区间 | 前十命中 |",
              "|---|---|---:|---:|---|---:|"]
    for model, scores in [("AR", ar), ("扩散", diffusion)]:
        central = scores[:, 7]
        for mode, v in [("中央窗", central), ("均分", scores.mean(axis=1)),
                        ("按同曲相似度加权", (scores*weights).sum(axis=1))]:
            auc = roc_auc_score(y, v)
            gain = auc - roc_auc_score(y, central)
            interval = "—"
            if mode != "中央窗":
                def credits(values):
                    d = values[y, None] - values[~y]
                    return (d > 0).astype(float) + .5*(d == 0)
                diff = credits(v) - credits(central)
                rng = np.random.default_rng(731)
                boot = []
                for _ in range(5000):
                    pos = rng.integers(diff.shape[0], size=diff.shape[0])
                    neg = rng.integers(diff.shape[1], size=diff.shape[1])
                    boot.append(diff[pos].mean(axis=0)[neg].mean())
                lo, hi = np.quantile(boot, [.025, .975])
                interval = f"[{lo:+.4f}, {hi:+.4f}]"
            hits = y[np.lexsort((names, -v))[:10]].sum()
            report.append(f"| {model} | {mode} | {auc:.4f} | {gain:+.4f} | {interval} | {hits} |")
    report += ["", "区间按新增收藏、未标记歌曲分别配对重采样 5,000 次计算。单月同一批候选反复评估，未调整歌手聚类。"
               "每行差值均相对于该模型的中央窗。", "",
               f"[逐窗结果](outputs/outside_ar_diffusion{suffix}_20261130.npz)"]
    np.savez_compressed(OUT / f"outside_ar_diffusion{suffix}_20261130.npz",
                        files=names, new_like=y, ar=ar, diffusion=diffusion, weights=weights)
    (OUT.parent / f"TEST_20261130_OUTSIDE_AR_DIFFUSION{suffix.upper()}.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
