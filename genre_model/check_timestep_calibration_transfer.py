"""Fit October score calibration and freeze it for November twelve-window t15."""
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "outputs/outside_timestep_selection_full_20261130.npz"
REPORT = ROOT / "TEST_20261201_TIMESTEP_CALIBRATION_TRANSFER.md"
SHORTLIST = 100
TOP = 50


def fit_october(valid_scores, step_index):
    """Unweighted OLS and mean-offset fits; no labels or November inputs."""
    x = valid_scores[step_index]
    target = valid_scores.mean(axis=0)
    centered = x - x.mean()
    denominator = centered @ centered
    if denominator <= 0:
        raise ValueError("October t15 scores must have nonzero variance.")
    slope = float(centered @ (target - target.mean()) / denominator)
    intercept = float(target.mean() - slope * x.mean())
    offset = float((target - x).mean())
    assert np.isfinite([slope, intercept, offset]).all()
    return slope, intercept, offset


def ranking(names, scores):
    """Match the reference scripts: descending score, filename breaks ties."""
    return np.lexsort((names, -scores))


def error_metrics(prediction, target):
    error = prediction - target
    return float(np.abs(error).mean()), float(error.mean())


def main():
    with np.load(ARCHIVE, allow_pickle=False) as archive:
        steps = archive["steps"]
        assert steps.tolist() == [5, 15, 30, 50]
        assert int(archive["selected"]) == 15
        step_index = int(np.flatnonzero(steps == 15)[0])
        valid_scores = archive["valid_scores"].astype(np.float64)
        valid_names = archive["valid_files"]
        assert valid_scores.shape == (4, len(valid_names))
        assert np.isfinite(valid_scores).all()
        assert len(np.unique(valid_names)) == len(valid_names)

        # Freeze every coefficient before reading November scores or labels.
        slope, intercept, offset = fit_october(valid_scores, step_index)
        transforms = (
            ("未校准", 1.0, 0.0),
            ("仅均值偏差校正", 1.0, offset),
            ("线性校准", slope, intercept),
        )
        valid_labels = archive["valid_labels"]
        names, labels = archive["files"], archive["labels"]
        windows = archive["scores"].astype(np.float64).transpose(1, 0, 2)

    assert valid_labels.shape == (len(valid_names),)
    assert valid_labels.dtype.kind == labels.dtype.kind == "b"
    assert labels.shape == (len(names),)
    assert np.unique(labels).size == 2
    assert windows.shape == (len(names), 4, 15)
    assert len(names) >= SHORTLIST
    assert np.isfinite(windows).all()
    assert len(np.unique(names)) == len(names)
    assert set(valid_names).isdisjoint(names)

    # Same twelve midpoint positions as check_time_window_budget.py (zero based).
    indices = ((np.arange(12) + 0.5) * 15 / 12).astype(int)
    assert len(np.unique(indices)) == 12
    coarse = windows[:, step_index, indices].mean(axis=1)
    full = windows.mean(axis=(1, 2))
    exact = ranking(names, full)[:TOP]
    raw_order = ranking(names, coarse)
    raw_pool = raw_order[:SHORTLIST]
    raw_top = raw_pool[ranking(names[raw_pool], full[raw_pool])[:TOP]]
    raw_rho = float(spearmanr(full, coarse).statistic)
    raw_auc = float(roc_auc_score(labels, coarse))

    # Complete with raw cached components, never with calibrated pseudo-scores.
    selected = np.zeros((4, 15), dtype=bool)
    selected[step_index, indices] = True
    assert selected.sum() == 12
    remaining = windows[raw_pool][:, ~selected].sum(axis=1)
    np.testing.assert_allclose(
        (12 * coarse[raw_pool] + remaining) / 60,
        full[raw_pool], rtol=0, atol=1e-14,
    )

    results = []
    for name, a, b in transforms:
        score = a * coarse + b
        mae, signed = error_metrics(score, full)
        order = ranking(names, score)
        pool = order[:SHORTLIST]
        top = pool[ranking(names[pool], full[pool])[:TOP]]
        rho = float(spearmanr(full, score).statistic)
        auc = float(roc_auc_score(labels, score))
        recovered = int(np.isin(top, exact).sum())
        invariant = None
        if a > 0:
            np.testing.assert_array_equal(order, raw_order)
            np.testing.assert_array_equal(pool, raw_pool)
            np.testing.assert_array_equal(top, raw_top)
            # Detect floating-point tie creation even if name tie-breaks agree.
            np.testing.assert_array_equal(
                np.diff(score[order]) == 0, np.diff(coarse[raw_order]) == 0,
            )
            np.testing.assert_allclose([rho, auc], [raw_rho, raw_auc], rtol=0, atol=1e-14)
            invariant = True
        results.append({
            "name": name, "mae": mae, "signed": signed, "rho": rho,
            "auc": auc, "recovered": recovered, "invariant": invariant,
        })

    october_x = valid_scores[step_index]
    october_target = valid_scores.mean(axis=0)
    october_errors = [error_metrics(a * october_x + b, october_target)
                      for _, a, b in transforms]
    for _, signed in october_errors[1:]:
        np.testing.assert_allclose(signed, 0, rtol=0, atol=1e-14)

    raw_mae = results[0]["mae"]
    improvement = [(raw_mae - row["mae"]) / raw_mae * 100 for row in results[1:]]
    invariant_text = (
        f"通过：两种校正的斜率均为正，{len(names):,} 项完整排序（含并列关系）、前100入围集、"
        "完整分数重排后的前50均与未校准完全一致；Spearman 和行为 AUC 也相同。"
        if all(row["invariant"] for row in results)
        else "线性斜率不为正，未满足正斜率排序不变的适用条件；均值偏差基线已单独检查。"
    )
    full_auc = float(roc_auc_score(labels, full))
    full_top_likes = int(labels[exact].sum())
    report = [
        "# 十月 t15 分数校准迁移到十一月十二窗初筛", "",
        "## 数据与冻结规则", "",
        "仅只读使用 `outputs/outside_timestep_selection_full_20261130.npz`，"
        "参照 `select_diffusion_timestep.py` 和 `check_time_window_budget.py`；不重新推理或训练模型。", "",
        f"- 十月：`valid_scores` 为 4 × {len(valid_names)}，历史中央窗 "
        f"{int(valid_labels.sum())} 首收藏、{int((~valid_labels).sum())} 首未标记曲。"
        "仅以 x = t15、y = t5/t15/t30/t50 等权均分做全部样本等权最小二乘；"
        "标签只用于样本数描述，不参与拟合。",
        f"- 十一月：`scores` 为 4 × {len(names)} × 15，"
        f"{int(labels.sum())} 首新增收藏、{int((~labels).sum())} 首未标记对照。"
        "两期文件名唯一且无交集；归档此前已选定 t15，本轮不再选噪声步或调参。",
        "- 在十五格上按十二个等宽区间中点向下取整，使用一基窗口 "
        f"`{', '.join(map(str, indices + 1))}` 的 t15 均分作初筛分数 x。"
        "十月系数冻结后直接作用于该均分；评估目标是全部十五窗 × 四步的 60 项等权均分。",
        "", "## 十月拟合", "",
        f"- 线性校准：`x_cal = {slope:.12f} * x {intercept:+.12f}`。",
        f"- 仅均值偏差校正：`x_bias = x {offset:+.12f}`，斜率固定为 1。",
        "- 平均有符号误差定义为 `mean(预测分数 - 完整目标分数)`；负值表示低估。",
        "", "| 十月中央窗（拟合内） | MAE | 平均有符号误差 |",
        "|---|---:|---:|",
    ]
    report += [f"| {name} | {mae:.8f} | {signed:+.8f} |"
               for (name, _, _), (mae, signed) in zip(transforms, october_errors)]
    report += [
        "", "## 十一月冻结评估", "",
        "行为 AUC 在全部候选上区分归档新增收藏与未标记对照；分数越高排序越靠前。"
        "回收数的口径为：初筛前100入围，以完整60项均分重排取前50，"
        "再与全池完整分数前50求交；并列按文件名固定裁决，但不输出曲目明细。",
        "", "| 方案 | MAE | 平均有符号误差 | 与完整分数 Spearman | 重排回收完整前50 | 全池行为 AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    report += [
        f"| {r['name']} | {r['mae']:.8f} | {r['signed']:+.8f} | {r['rho']:.6f} | "
        f"{r['recovered']}/50 | {r['auc']:.6f} |" for r in results
    ]
    report += [
        f"| 完整十五窗四步（参考） | 0.00000000 | +0.00000000 | 1.000000 | 50/50 | {full_auc:.6f} |",
        "", f"均值偏差校正与线性校准相对未校准的 MAE 降幅分别为 {improvement[0]:.2f}%、"
        f"{improvement[1]:.2f}%（负值表示变差）。这是分数尺度校正，不能由误差改善推断排序改善。",
        "", f"正斜率检查：{invariant_text}", "",
        "已核对初筛原始12项与补算48项重组为完整60项均分。校准仅用于初筛尺度，"
        "补算时使用原始项；若用校准后的均分乘12再补算，会混入额外偏置。",
        "", "## 范围与局限", "",
        "- 这是归档分数回放。十月是历史中央窗，十一月是重新提取的十五窗；"
        "曲目来源、窗口聚合和行为任务均变化，不是同分布或全新前瞻验证。"
        "两期文件名无交集不保证歌手或录音内容完全独立。",
        "- 十月四步目标包含 t15 本身，存在共享分量；校准拟合的是分数映射，"
        "不是喜欢概率，也不是音频模型质量提升。最小二乘优化平方误差，并不保证迁移 MAE 最优。",
        f"- 十一月只有 {int(labels.sum())} 个新增收藏，其他候选是未标记对照而非明确不喜欢；"
        f"完整目标前50本身仅命中 {full_top_likes} 个新增收藏。"
        "回收完整榜与预测行为是不同目标，本轮未估计置信区间。",
        "- 该十一月池已参与过其他探索，本轮虽不使用其标签或目标拟合参数，"
        "仍不应视作从未查看的测试集；未测实际推理耗时，也未改动既有榜单或输出文件。",
        "", "## 复跑与检查", "",
        "使用指定的 genre 环境解释器执行 `python.exe -B check_timestep_calibration_transfer.py`。"
        "脚本只写本报告，输出聚合统计；断言覆盖字段形状、有限值、跨期文件名无交集、"
        "十月校正后均值误差为零、原始项补全一致，以及正斜率下排序和指标不变。",
        "", f"输入归档 SHA-256：`{hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()}`。",
    ]
    text = "\n".join(report) + "\n"
    REPORT.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
