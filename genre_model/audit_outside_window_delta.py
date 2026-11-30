"""Decompose the change in outside-playlist AUC into paired case-control comparisons."""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    suffix = "_full" if args.full else ""
    source = here / "outputs" / f"outside_likes{suffix}_20261130.csv"
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {r["new_like"] for r in rows} == {"True", "False"}
    y = np.array([r["new_like"] == "True" for r in rows])
    wins = []
    for key in ("mse_center", "mse_mean"):
        scores = np.array([float(r[key]) for r in rows])
        diff = scores[y, None] - scores[~y]
        credit = (diff > 0).astype(float) + .5 * (diff == 0)
        np.testing.assert_allclose(credit.mean(), roc_auc_score(y, scores))
        wins.append(credit)
    delta = wins[1] - wins[0]
    cases, controls = delta.shape
    by_case = delta.mean(axis=1)
    loo = (by_case.sum() - by_case) / (cases - 1)
    rng = np.random.default_rng(731)
    boot = []
    for _ in range(5000):
        pos = rng.integers(cases, size=cases)
        neg = rng.integers(controls, size=controls)
        boot.append(delta[pos].mean(axis=0)[neg].mean())
    lo, hi = np.quantile(boot, [.025, .975])
    report = ["# 十五窗对歌单外排序的逐曲影响", "",
              f"十月冻结模型，平方误差。以 {cases} 首新增收藏分别对比同一批 {controls} 首未观察到收藏的歌。每胜过一首计 1，同分计 0.5。",
              "", f"中央窗 AUC {wins[0].mean():.4f}，十五窗均分 {wins[1].mean():.4f}，配对差值 {delta.mean():+.4f}。"
              f"按两组分别有放回抽歌、两种打分共享抽样索引，5,000 次 bootstrap 的差值 95% 百分位区间为 [{lo:+.4f}, {hi:+.4f}]（种子 731）。",
              "", f"共 {delta.size} 对，其中 {int((delta>0).sum())} 对变好，{int((delta<0).sum())} 对变差，{int((delta==0).sum())} 对不变。"
              f"每次略去一首新增收藏，剩余歌曲的 AUC 差值范围为 [{loo.min():+.4f}, {loo.max():+.4f}]。",
              "", "| 新增收藏 | 中央窗胜过对照数 | 十五窗胜过对照数 | 增减 |",
              "|---|---:|---:|---:|"]
    titles = [r["file"] for r in rows if r["new_like"] == "True"]
    for i in np.argsort(-by_case, kind="stable"):
        report.append(f"| {titles[i]} | {wins[0][i].sum():g} | {wins[1][i].sum():g} | {delta[i].sum():+g} |")
    report += ["", "范围和区间仅描述本月样本，未按歌手聚类。这里统计新增收藏与对照的相对次序，同为新增收藏的歌之间互换名次不会影响 AUC。",
               "", f"[输入分数](outputs/{source.name})"]
    dest = here / f"TEST_20261130_OUTSIDE_WINDOW_DELTA{suffix.upper()}.md"
    dest.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
