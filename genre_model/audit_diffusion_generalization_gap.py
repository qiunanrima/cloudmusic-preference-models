"""Measure in-sample retrieval advantage with both sides of the ranking held fixed in turn."""
import numpy as np
from sklearn.metrics import roc_auc_score

from export_128k_comparison import DIRS, OUT, load, readrows


def main():
    bg = DIRS["diffusion_background"]
    p = load(DIRS["conditional_diffusion"] / "split.json")
    b = load(bg / "split.json")
    score = {r["file"]: float(r["relative_denoising_gain"]) for r in readrows(bg / "relative_ranking.csv")}
    parts = ("train", "validation", "test")
    groups = [p[k] for k in parts] + [b["background_"+k] for k in parts]
    assert len(set().union(*groups)) == sum(map(len, groups))
    table = np.empty((3, 3))
    for i, positive in enumerate(groups[:3]):
        for j, background in enumerate(groups[3:]):
            names = positive + background
            table[i, j] = roc_auc_score(np.arange(len(names)) < len(positive), [score[n] for n in names])
    report = ["# 十月相对扩散模型的训练内外差距", "",
              "固定归档中央窗分数、个人与背景网络、四个时间步、每步 32 次配对噪声。每一格只替换用于评估的集合。"
              "行对应收藏，列对应未标记背景，各组按文件名互斥。", "",
              "| 收藏集合 | 训练背景 | 验证背景 | 测试背景 |", "|---|---:|---:|---:|"]
    for label, row, g in zip(("训练", "验证", "测试"), table, groups):
        report.append(f"| {label}（{len(g)} 首） | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    report += ["", "三列背景数量分别为 " + "、".join(str(len(g)) for g in groups[3:])+" 首。",
               "", f"训练对训练与测试对测试相差 {table[0,0]-table[2,2]:.4f} AUC。"
               f"固定测试背景，训练收藏比分到测试的收藏高 {table[0,2]-table[2,2]:.4f}；"
               f"固定测试收藏，使用训练背景比使用测试背景高 {table[2,0]-table[2,2]:.4f}。",
               "", "各划分的歌手与曲目构成有差异，不能把差距全部归因于记住录音。"
               "十一月独立新增收藏仅 15 首，反复比较多种方案使其适合探索；锁定方案后的新月份或盲听数据才能验证选择收益。"]
    doc = "\n".join(report)+"\n"
    (OUT.parent / "TEST_20261130_DIFFUSION_GENERALIZATION_GAP.md").write_text(doc,encoding="utf-8")
    print(doc)


if __name__ == "__main__":
    main()
