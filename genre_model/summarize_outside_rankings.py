"""Compare locked ranking methods on identical labeled tracks and list sizes."""
import argparse

import numpy as np
from sklearn.metrics import roc_auc_score

from export_128k_comparison import OUT, readrows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    suffix = "_full" if parser.parse_args().full else ""
    csv_rows = readrows(OUT/f"outside_likes{suffix}_20261130.csv")
    names = np.array([r["file"] for r in csv_rows])
    y = np.array([r["new_like"]=="True" for r in csv_rows])
    assert len(set(names)) == len(names)
    results = {}
    with np.load(OUT/f"outside_ar_diffusion{suffix}_20261130.npz") as model, np.load(
            OUT/f"outside_sections{suffix}_20261130.npz") as sections, np.load(
            OUT/f"outside_timestep_selection{suffix}_20261130.npz") as time:
        for data, field in ((model,"new_like"),(sections,"new_like"),(time,"labels")):
            np.testing.assert_array_equal(data["files"], names)
            np.testing.assert_array_equal(data[field], y)
        for label,key in (("扩散","diffusion"),("AR","ar")):
            s = model[key]
            results[label+"中央窗"] = s[:,7]
            results[label+"十五窗均分"] = s.mean(axis=1)
            results[label+"相似度加权"] = (s*model["weights"]).sum(axis=1)
            results[label+"自适应分段"] = (s*sections["weights"]).sum(axis=1)
        step = int(time["selected"])
        single = time["scores"][time["steps"].tolist().index(step)]
        results[f"扩散 t={step} 中央窗"] = single[:,7]
        results[f"扩散 t={step} 十五窗均分"] = single.mean(axis=1)
    np.testing.assert_allclose(results["扩散十五窗均分"], [float(r["mse_mean"]) for r in csv_rows], atol=1e-5,rtol=0)
    report = ["# 歌单外固定方案的同批排序对照", "",
              f"{y.sum()} 首新增收藏，{(~y).sum()} 首未观察到收藏。按各方案得分从高到低排列，同分按文件名排列。"
              "在原始候选上统计；按音频内容去重的结果另见去重复核。", "",
              "| 方案 | AUC | 前10命中 | 前50命中 | 前100命中 | 新增收藏中位名次 |",
              "|---|---:|---:|---:|---:|---:|"]
    for label, scores in results.items():
        assert np.isfinite(scores).all()
        ordered = y[np.lexsort((names,-scores))]
        hits = [str(int(ordered[:k].sum())) if k<=len(y) else "—" for k in (10,50,100)]
        median_rank = np.median(np.flatnonzero(ordered)+1)
        report.append(f"| {label} | {roc_auc_score(y,scores):.4f} | "+" | ".join(hits)+f" | {median_rank:g} |")
    report += ["", "随机排列时，前列新增收藏的期望数按名单长度乘案例占比计算。"
               + "、".join(f"前{k}为 {k*y.mean():.2f} 首" for k in (10,50,100) if k<=len(y))+"。",
               "各行共享同月的新增案例，多方案对照用于描述排序差异。"]
    path = OUT.parent/f"TEST_20261130_OUTSIDE_RANKINGS{suffix.upper()}.md"
    path.write_text("\n".join(report)+"\n",encoding="utf-8")
    print("\n".join(report))


if __name__=="__main__":
    main()
