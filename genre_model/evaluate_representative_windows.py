"""Pool frozen diffusion scores by within-song cosine similarity to other windows."""
import argparse

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from benchmark_window_rerank import scorer
from cache_liked_windows import CACHE
from export_128k_comparison import OUT, readrows


def similarity_weights(x):
    unit = x / np.linalg.norm(x, axis=2, keepdims=True)
    sim = unit @ unit.transpose(0, 2, 1)
    rep = (sim.sum(axis=2) - sim.diagonal(axis1=1, axis2=2)) / (x.shape[1]-1)
    w = np.exp((rep - rep.max(axis=1, keepdims=True)) / 0.1)
    return w / w.sum(axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    suffix = "_full" if args.full else ""
    rows = readrows(OUT / f"outside_likes{suffix}_20261130.csv")
    files = np.array([r["file"] for r in rows])
    y = np.array([r["new_like"] == "True" for r in rows])
    torch.set_num_threads(2)
    compute = scorer("RelativeDiff", torch.device("cpu"))
    weights, scores = [], []
    for start in range(0, len(rows), 32):
        batch = []
        for name, liked in zip(files[start:start+32], y[start:start+32]):
            if liked:
                with np.load(CACHE / (name + ".npz")) as data:
                    batch.append(data["windows"])
            else:
                batch.append(np.load(CACHE.parent / "outside_windows_20261130" / (name + ".npy")))
        x = np.stack(batch)
        weights.append(similarity_weights(x))
        scores.append(compute(np.concatenate(batch)).reshape(len(batch), -1))
    w, s = np.concatenate(weights), np.concatenate(scores)
    base = s.mean(axis=1)
    np.testing.assert_allclose(base, [float(r["mse_mean"]) for r in rows], atol=1e-5, rtol=0)
    weighted = (w*s).sum(axis=1)
    def pair_credit(v):
        d = v[y, None] - v[~y]
        return (d > 0).astype(float) + 0.5*(d == 0)
    delta = pair_credit(weighted) - pair_credit(base)
    rng = np.random.default_rng(731)
    boot = []
    for _ in range(5000):
        pos = rng.integers(delta.shape[0], size=delta.shape[0])
        neg = rng.integers(delta.shape[1], size=delta.shape[1])
        boot.append(delta[pos].mean(axis=0)[neg].mean())
    lo, hi = np.quantile(boot, [.025, .975])
    report = ["# 按同曲片段相似度加权的歌单外测试", "",
              f"{y.sum()} 首十一月新增收藏与 {(~y).sum()} 首未观察到收藏的歌，固定十月双扩散模型和十五个取窗位置。"
              "每窗对同曲其余十四窗取平均余弦，再用温度 0.1 的 softmax 得到每首歌自己的权重。"
              "温度为本轮预设值，未经本轮标签搜索。假设反复出现的声学特征更能代表歌曲，当前没有片段重听标签。",
              "", "| MSE 分数聚合 | AUC | 前十新增收藏 |","|---|---:|---:|"]
    for name, v in [("中央 7 秒", s[:,7]), ("十五窗均分", base), ("同曲相似度加权", weighted)]:
        rank = np.lexsort((files, -v))
        report.append(f"| {name} | {roc_auc_score(y, v):.4f} | {y[rank[:10]].sum()} |")
    report += ["", f"加权相对均分的 AUC 差值为 {delta.mean():+.4f}，按两类歌曲分别配对重采样 5,000 次的 95% 区间 [{lo:+.4f}, {hi:+.4f}]。"
               f"各曲最大单窗权重的中位数为 {np.median(w.max(axis=1)):.1%}。"
               "本月样本用于过往方案比较，区间未校正歌手聚类与多方案探索。",
               "", f"逐窗权重、扩散分数及标签存于 [结果文件](outputs/outside_representative{suffix}_20261130.npz)。"]
    np.savez_compressed(OUT / f"outside_representative{suffix}_20261130.npz",
                        files=files, new_like=y, weights=w, scores=s)
    (OUT.parent / f"TEST_20261130_OUTSIDE_REPRESENTATIVE{suffix.upper()}.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
