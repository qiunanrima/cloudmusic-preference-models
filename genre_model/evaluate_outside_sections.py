"""Apply the existing variable-length section rule to outside-playlist scores."""
import argparse

import numpy as np
from sklearn.metrics import roc_auc_score

from cache_liked_windows import CACHE
from export_128k_comparison import OUT
from msclap_audio import adaptive_pool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    suffix = "_full" if parser.parse_args().full else ""
    with np.load(OUT / f"outside_ar_diffusion{suffix}_20261130.npz") as d:
        names, labels, ar, diffusion = [d[k] for k in ("files", "new_like", "ar", "diffusion")]
    counts, window_weights = [], []
    for name, liked, scores in zip(names, labels, diffusion):
        if liked:
            with np.load(CACHE / (name + ".npz")) as data:
                x = data["windows"]
        else:
            x = np.load(CACHE.parent / "outside_windows_20261130" / (name + ".npy"))
        reference, sections = adaptive_pool(x, scores)
        counts.append(len(sections))
        w = np.zeros(len(x))
        for section in sections:
            start, stop = [round(section[k]*len(w)) for k in ("start_fraction", "end_fraction")]
            w[start:stop] = section["weight"] / (stop-start)
        np.testing.assert_allclose([w.sum(), w @ scores], [1, reference], atol=1e-7)
        window_weights.append(w)
    weights = np.stack(window_weights)
    single = np.asarray(counts) == 1
    if single.any():
        np.testing.assert_allclose(weights[single], 1 / weights.shape[1], atol=1e-7)
    report = ["# 歌单外测试中的自适应段长", "",
              f"{labels.sum()} 首新增收藏和 {(~labels).sum()} 首对照。每首固定采十五个 7 秒窗，"
              "沿时间把相邻余弦相似度至少 0.85 的采样格合并，段权重正比于格数平方根乘段内平均向量的范数。"
              "沿用此前固定公式；边界仅精确到采样格，尚无人工段落标签。",
              "", f"每曲实际分段数的最小值／中位数／最大值为 {min(counts)}／{np.median(counts):g}／{max(counts)}；"
              f"{sum(c<15 for c in counts)}/{len(names)} 首发生相邻格合并，其中 {single.sum()} 首合成一段。",
              "", "| 模型 | 十五窗均分 AUC | 自适应段 AUC | 差值 | 前十命中（均分→自适应） |",
              "|---|---:|---:|---:|---:|"]
    for model, s in [("扩散", diffusion), ("AR", ar)]:
        base, section = s.mean(axis=1), (weights*s).sum(axis=1)
        np.testing.assert_allclose(section[single], base[single], atol=1e-7, rtol=0)
        a, b = [roc_auc_score(labels, v) for v in (base, section)]
        hits = [labels[np.lexsort((names, -v))[:10]].sum() for v in (base, section)]
        report.append(f"| {model} | {a:.4f} | {b:.4f} | {b-a:+.4f} | {hits[0]} → {hits[1]} |")
    report += ["", "这是同一月份、同一批歌曲上的探索比较。未观察到收藏的候选也可能符合用户口味。",
               "", f"[逐曲分段数与逐窗权重](outputs/outside_sections{suffix}_20261130.npz)"]
    np.savez_compressed(OUT / f"outside_sections{suffix}_20261130.npz",
                        files=names, new_like=labels, section_counts=counts, weights=weights)
    (OUT.parent / f"TEST_20261130_OUTSIDE_SECTIONS{suffix.upper()}.md").write_text(
        "\n".join(report)+"\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
