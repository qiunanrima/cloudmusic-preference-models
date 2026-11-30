"""Transfer the validation-selected single diffusion step to October held-out tracks."""
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from benchmark_window_rerank import scorer
from export_128k_comparison import DIRS, OUT, load
from msclap_audio import default_vector_cache, read_vectors


def main():
    with np.load(OUT / "outside_timestep_selection_20261130.npz") as validation:
        step = int(validation["selected"])
        selected_on = set(validation["valid_files"])
    personal = load(DIRS["conditional_diffusion"] / "split.json")
    bg = load(DIRS["diffusion_background"] / "split.json")
    assert selected_on == set(personal["validation"] + bg["background_validation"])
    cases, controls = personal["test"], bg["background_test"]
    names = np.array(cases + controls)
    assert len(set(names)) == len(names)
    assert set(names).isdisjoint(selected_on | set(personal["train"] + bg["background_train"]))
    paths, embeddings = read_vectors(default_vector_cache())
    index = {Path(p).name: i for i, p in enumerate(paths)}
    x = embeddings[[index[n] for n in names]]
    torch.set_num_threads(2)
    compute = scorer("RelativeDiff", torch.device("cpu"))
    four = compute(x)
    single = compute(x, timesteps=(step,))
    y = np.arange(len(names)) < len(cases)
    report = ["# 扩散单步在十月留出集的检验", "",
              f"沿用十月验证集选出的 t={step}。固定十月双模型、归档中央窗、每步八次共享噪声，"
              f"共同排序 {len(cases)} 首留出收藏与 {len(controls)} 首留出未标记歌曲。"
              "已按文件名核实与训练、验证曲目无交集。本指标衡量对既有收藏的检索。",
              "", "| 打分 | 收藏检索 AUC | 前10收藏 | 前50收藏 | 前100收藏 |", "|---|---:|---:|---:|---:|"]
    orders = []
    comparisons = []
    for method, v in [("四步均分", four), (f"单步 t={step}", single)]:
        order = np.lexsort((names, -v))
        orders.append(order)
        auc = roc_auc_score(y, v)
        diff = v[y, None] - v[~y]
        credit = (diff > 0).astype(float) + .5*(diff == 0)
        np.testing.assert_allclose(credit.mean(), auc)
        comparisons.append(credit)
        report.append(f"| {method} | {auc:.4f} | {y[order[:10]].sum()} | {y[order[:50]].sum()} | {y[order[:100]].sum()} |")
    delta = comparisons[1] - comparisons[0]
    se = np.sqrt(delta.mean(axis=0).var(ddof=1)/len(controls) +
                 delta.mean(axis=1).var(ddof=1)/len(cases))
    overlap = len(set(orders[0][:100]) & set(orders[1][:100]))
    report += ["", f"单步减四步的 AUC 差值为 {delta.mean():+.4f}，配对 DeLong 正态近似 95% 区间为 "
               f"[{delta.mean()-1.96*se:+.4f}, {delta.mean()+1.96*se:+.4f}]。"
               f"两榜 Spearman 相关为 {spearmanr(four,single).statistic:.4f}，前 100 有 {overlap} 首相同。",
               "", "区间按曲目估计，未按歌手聚类。十一月的新增收藏回放另行评估。"]
    np.savez_compressed(OUT / "october_holdout_timestep_20261130.npz", files=names, favorite=y,
                        four=four, single=single, selected=step)
    (OUT.parent / "TEST_20261130_TIMESTEP_OCTOBER.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
