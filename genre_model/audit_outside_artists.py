"""Stratify frozen outside-playlist predictions by credited artist overlap."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from export_128k_comparison import DIRS, OUT, load, readrows, writecsv
from preference_data import artists


def credits(filename):
    prefix, sep, _ = Path(filename).stem.partition(" - ")
    return artists(prefix) if sep else set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    suffix = "_full" if args.full else ""
    source = OUT / f"outside_likes{suffix}_20261130.csv"
    rows = readrows(source)
    personal = load(DIRS["conditional_diffusion"] / "split.json")
    background = load(DIRS["diffusion_background"] / "split.json")
    seen_files = set(personal["train"] + personal["validation"] +
                     background["background_train"] + background["background_validation"])
    seen_artists = set().union(*(credits(name) for name in seen_files))
    assert len({r["file"] for r in rows}) == len(rows)
    assert seen_files.isdisjoint(r["file"] for r in rows)
    for row in rows:
        names = credits(row["file"])
        overlap = sorted(names & seen_artists)
        row["artist_group"] = "unknown" if not names else "seen" if overlap else "unseen"
        row["overlapping_credits"] = ", ".join(overlap)
    dest = OUT / f"outside_artist_audit{suffix}_20261130.csv"
    writecsv(dest, rows)
    report = ["# 歌单外测试按歌手重合情况复核", "",
              f"输入为 {source.name}，共 {len(rows)} 首。固定十月双模型和现有逐曲分数，仅在每组内部比较。",
              f"参照两个模型训练和验证集的 {len(seen_files)} 个文件，其中 {sum(not credits(n) for n in seen_files)} 个无法从文件名前缀解析署名。任一署名重合即归入已见组。", "",
              "| 文件名署名 | 新收藏 | 未观察到收藏 | 中央窗 MSE AUC | 十五窗 MSE AUC | 差值 |",
              "|---|---:|---:|---:|---:|---:|"]
    for group, label in [("unseen", "均未见"), ("seen", "有重合"), ("unknown", "缺署名")]:
        subset = [r for r in rows if r["artist_group"] == group]
        y = np.array([r["new_like"] == "True" for r in subset], dtype=bool)
        values = "— | — | —"
        if y.any() and (~y).any():
            center, mean = [roc_auc_score(y, [float(r[key]) for r in subset])
                            for key in ("mse_center", "mse_mean")]
            values = f"{center:.4f} | {mean:.4f} | {mean-center:+.4f}"
        report.append(f"| {label} | {y.sum()} | {(~y).sum()} | {values} |")
    report += ["", "同一新增收藏样本按署名再拆分后，各组更小。别名、漏记的合作艺人及文件命名差异均可能影响分组。单月结果只用于描述本次排序。",
               "", f"[逐曲分组与匹配署名](outputs/{dest.name})"]
    path = OUT.parent / f"TEST_20261130_OUTSIDE_ARTISTS{suffix.upper()}.md"
    path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
