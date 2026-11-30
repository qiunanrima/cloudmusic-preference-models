"""Fixed four-step window-selection replay; write aggregate Chinese results only."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "outputs/outside_timestep_selection_full_20261130.npz"
REPORT = ROOT / "TEST_20261201_TIMESTEP_CROSS_SELECTION.md"
STEPS = np.array([5, 15, 30, 50])
TOP_K = 4
N_BOOT = 5000
BOOT_SEED = 731
BOOT_BATCH = 128
METHODS = ("全十五窗四步均分（baseline）", "同四步选窗并评估（direct）", "留一时间步选窗（cross）")


def select_and_score(raw_scores):
    """Accept scores only: no labels, filenames, or held-out-step selection input."""
    raw = np.asarray(raw_scores)
    if raw.dtype.kind not in "fiu":
        raise ValueError("Scores must be real numeric values.")
    scores = raw.astype(np.float64, copy=False)
    if scores.ndim != 3 or scores.shape[0] != 4 or scores.shape[2] != 15 or not scores.shape[1]:
        raise ValueError("Expected nonempty scores with shape (4, songs, 15).")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite.")

    # Stable descending sort preserves ascending zero-based window index at ties.
    window_mean = scores.mean(axis=0)
    direct_pick = np.argsort(-window_mean, axis=1, kind="stable")[:, :TOP_K]
    baseline = window_mean.mean(axis=1)
    direct = np.take_along_axis(window_mean, direct_pick, axis=1).mean(axis=1)
    held_picks, held_scores = [], []
    for held in range(4):
        # Explicit exclusion, rather than subtraction of a total containing held.
        other_mean = scores[np.arange(4) != held].mean(axis=0)
        pick = np.argsort(-other_mean, axis=1, kind="stable")[:, :TOP_K]
        held_picks.append(pick)
        held_scores.append(np.take_along_axis(scores[held], pick, axis=1).mean(axis=1))
    cross = np.stack(held_scores).mean(axis=0)
    return np.stack((baseline, direct, cross)), np.stack((direct_pick, *held_picks))


def read_selection_inputs(archive):
    """Finish every score and selector before the caller reads evaluation labels."""
    steps = archive["steps"]
    if not np.array_equal(steps, STEPS):
        raise ValueError("Expected ordered steps [5, 15, 30, 50].")
    method_scores, selectors = select_and_score(archive["scores"])
    return method_scores, selectors


def ranking(names, scores):
    """Descending score, then ascending archive filename; never output names."""
    return np.lexsort((names, -scores))


def pair_credits(labels, scores):
    """Positive-control AUC contributions, including half credit for exact ties."""
    positive = scores[labels, None]
    control = scores[~labels][None, :]
    return (positive > control).astype(np.float64) + 0.5 * (positive == control)


def paired_bootstrap(labels, method_scores, n_boot=N_BOOT, batch_size=BOOT_BATCH, seed=BOOT_SEED):
    """Cross-minus-direct and cross-minus-baseline; same song draws for both."""
    credits = np.stack([pair_credits(labels, score) for score in method_scores])
    differences = np.stack((credits[2] - credits[1], credits[2] - credits[0]))
    _, n_positive, n_control = differences.shape
    if not n_positive or not n_control or n_boot < 1 or batch_size < 1:
        raise ValueError("Both label strata and positive bootstrap sizes are required.")
    # Two independent streams keep results unchanged when batch size changes.
    positive_seed, control_seed = np.random.SeedSequence(seed).spawn(2)
    positive_rng = np.random.default_rng(positive_seed)
    control_rng = np.random.default_rng(control_seed)
    all_positive = positive_rng.integers(n_positive, size=(n_boot, n_positive))
    flat_differences = differences.transpose(1, 0, 2).reshape(n_positive, -1)
    draws = np.empty((n_boot, 2), dtype=np.float64)
    for start in range(0, n_boot, batch_size):
        stop = min(start + batch_size, n_boot)
        count = stop - start
        controls = control_rng.integers(n_control, size=(count, n_control))
        weights = np.zeros((count, n_positive), dtype=np.float64)
        np.add.at(weights, (np.arange(count)[:, None], all_positive[start:stop]), 1.0 / n_positive)
        weighted = (weights @ flat_differences).reshape(count, 2, n_control)
        draws[start:stop] = np.take_along_axis(weighted, controls[:, None, :], axis=2).mean(axis=2)
    return differences.mean(axis=(1, 2)), np.quantile(draws, [0.025, 0.975], axis=0).T, draws


def overlap_rows(selectors):
    """Compute intersections per song first; retain only aggregate pair summaries."""
    rows = []
    for first in range(5):
        for second in range(first + 1, 5):
            counts = (selectors[first, :, :, None] == selectors[second, :, None, :]).any(axis=2).sum(axis=1)
            rows.append((first, second, float(counts.mean()),
                         float(np.mean(counts / (2 * TOP_K - counts))),
                         np.bincount(counts, minlength=TOP_K + 1)))
    return rows


def reference_scores(scores):
    """Small independent Python-loop reference, including explicit tie keys."""
    output = np.empty((3, scores.shape[1]))
    selectors = np.empty((5, scores.shape[1], TOP_K), dtype=int)
    for song in range(scores.shape[1]):
        means = [sum(float(scores[t, song, w]) for t in range(4)) / 4 for w in range(15)]
        direct = sorted(range(15), key=lambda w: (-means[w], w))[:TOP_K]
        selectors[0, song] = direct
        output[0, song] = sum(means) / 15
        output[1, song] = sum(means[w] for w in direct) / TOP_K
        held_values = []
        for held in range(4):
            other = [sum(float(scores[t, song, w]) for t in range(4) if t != held) / 3 for w in range(15)]
            chosen = sorted(range(15), key=lambda w: (-other[w], w))[:TOP_K]
            selectors[held + 1, song] = chosen
            held_values.append(sum(float(scores[held, song, w]) for w in chosen) / TOP_K)
        output[2, song] = sum(held_values) / 4
    return output, selectors


def run_self_tests():
    rng = np.random.default_rng(20261201)
    fixture = rng.integers(-4, 5, size=(4, 9, 15)).astype(np.float64)
    actual, selectors = select_and_score(fixture)
    expected, reference_pick = reference_scores(fixture)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(selectors, reference_pick)
    assert actual.shape == (3, 9) and selectors.shape == (5, 9, 4)

    # All ties: take the first four windows for every selector.
    equal_scores, equal_picks = select_and_score(np.full((4, 3, 15), 2.0))
    np.testing.assert_array_equal(equal_scores, np.full((3, 3), 2.0))
    np.testing.assert_array_equal(equal_picks, np.broadcast_to(np.arange(4), (5, 3, 4)))
    # Identical timesteps: cross and direct are the same top-four operator.
    identical = np.broadcast_to(rng.normal(size=(1, 7, 15)), (4, 7, 15))
    identical_scores, identical_picks = select_and_score(identical)
    np.testing.assert_allclose(identical_scores[1], identical_scores[2], rtol=0, atol=1e-14)
    for pick in identical_picks[1:]:
        np.testing.assert_array_equal(pick, identical_picks[0])
    # Window-constant scores: all three equal the four-step mean.
    constant = np.broadcast_to(np.arange(4.0)[:, None, None], (4, 2, 15))
    np.testing.assert_allclose(select_and_score(constant)[0], 1.5, rtol=0, atol=1e-14)
    for held in range(4):
        changed = fixture.copy()
        changed[held] = rng.normal(size=changed[held].shape) * 100
        _, changed_pick = select_and_score(changed)
        np.testing.assert_array_equal(changed_pick[held + 1], selectors[held + 1])

    class LabelGuard(dict):
        def __getitem__(self, key):
            if key not in ("steps", "scores"):
                raise AssertionError("Selection attempted to access labels or identities.")
            return super().__getitem__(key)

    # A forbidden label/name accessor proves the archive selection phase is blind.
    blind_scores, blind_picks = read_selection_inputs(LabelGuard(steps=STEPS, scores=fixture))
    np.testing.assert_array_equal(blind_scores, actual)
    np.testing.assert_array_equal(blind_picks, selectors)
    for invalid in (np.zeros((3, 2, 15)), np.zeros((4, 0, 15)),
                    np.zeros((4, 2, 14)), np.zeros((4, 15)),
                    np.full((4, 2, 15), np.nan), np.full((4, 2, 15), np.inf)):
        try:
            select_and_score(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid score input was accepted.")
    try:
        read_selection_inputs({"steps": STEPS[::-1], "scores": fixture})
    except ValueError:
        pass
    else:
        raise AssertionError("Unexpected timestep order was accepted.")
    tie_names = np.array(["c", "a", "b"])
    np.testing.assert_array_equal(ranking(tie_names, np.ones(3)), [1, 2, 0])

    labels = np.array([True, False, True, False, False, True, False, False, False])
    for score in actual:
        np.testing.assert_allclose(pair_credits(labels, score).mean(), roc_auc_score(labels, score), rtol=0, atol=1e-14)
    delta, _, draws = paired_bootstrap(labels, actual, n_boot=23, batch_size=7)
    _, _, alternate = paired_bootstrap(labels, actual, n_boot=23, batch_size=11)
    np.testing.assert_allclose(draws, alternate, rtol=0, atol=1e-14)
    p_seed, c_seed = np.random.SeedSequence(BOOT_SEED).spawn(2)
    p = np.random.default_rng(p_seed).integers(3, size=(23, 3))
    c = np.random.default_rng(c_seed).integers(6, size=(23, 6))
    credits = [pair_credits(labels, score) for score in actual]
    brute = np.array([[(credits[2] - credits[ref])[np.ix_(pp, cc)].mean()
                       for ref in (1, 0)] for pp, cc in zip(p, c)])
    np.testing.assert_allclose(draws, brute, rtol=0, atol=1e-14)
    np.testing.assert_allclose(delta, [roc_auc_score(labels, actual[2]) - roc_auc_score(labels, actual[i])
                                      for i in (1, 0)], rtol=0, atol=1e-14)
    same = np.stack([actual[0]] * 3)
    zero_delta, zero_ci, zero_draws = paired_bootstrap(labels, same, n_boot=23, batch_size=7)
    assert not np.any(zero_delta) and not np.any(zero_ci) and not np.any(zero_draws)
    tied = np.tile(np.array([0, 1, 1, 2, 3, 0, 2, 1, 3.0]), (3, 1))
    for score in tied:
        np.testing.assert_allclose(pair_credits(labels, score).mean(), roc_auc_score(labels, score), atol=1e-14)
    equal_overlap = overlap_rows(equal_picks)
    assert len(equal_overlap) == 10
    assert all(row[2] == 4 and row[3] == 1 and row[4][4] == 3 for row in equal_overlap)
    return "通过：循环参考、并列、等价特例、留出步隔离、标签/身份访问守卫、非法形状/有限值、AUC 与配对 bootstrap 参考、批大小不变性及重合度检查。"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run synthetic checks without writing files.")
    args = parser.parse_args()
    test_result = run_self_tests()
    if args.self_test:
        print(test_result)
        return

    with np.load(ARCHIVE, allow_pickle=False) as archive:
        method_scores, selectors = read_selection_inputs(archive)
        # Labels and identities are first accessed after scores/selectors are fixed.
        names, labels = archive["files"], archive["labels"]
    n_songs = method_scores.shape[1]
    assert names.shape == labels.shape == (n_songs,)
    assert names.dtype.kind in "US" and labels.dtype.kind == "b"
    assert len(np.unique(names)) == n_songs and n_songs >= 100
    assert int(labels.sum()) == 15 and int((~labels).sum()) > 0
    assert method_scores.shape == (3, n_songs) and selectors.shape == (5, n_songs, 4)
    assert np.isfinite(method_scores).all()
    assert ((selectors >= 0) & (selectors < 15)).all()
    assert (np.diff(np.sort(selectors, axis=2), axis=2) > 0).all()
    assert (method_scores[1] >= method_scores[0] - 1e-14).all()

    metrics = []
    for score in method_scores:
        order = ranking(names, score)
        auc = float(roc_auc_score(labels, score))
        np.testing.assert_allclose(auc, pair_credits(labels, score).mean(), rtol=0, atol=1e-14)
        metrics.append((auc, int(labels[order[:50]].sum()), int(labels[order[:100]].sum()),
                        float(spearmanr(method_scores[0], score).statistic)))
    delta, intervals, _ = paired_bootstrap(labels, method_scores)
    np.testing.assert_allclose(delta, [metrics[2][0] - metrics[i][0] for i in (1, 0)], rtol=0, atol=1e-14)
    overlaps = overlap_rows(selectors)
    assert all(int(row[4].sum()) == n_songs for row in overlaps)
    selector_names = ["direct"] + [f"排除 t={step}" for step in STEPS]

    report = [
        "# 四时间步交叉选窗固定实验（2026-12-01）", "",
        "## 数据与预先固定的口径", "",
        "只读使用 `outputs/outside_timestep_selection_full_20261130.npz`，以 `allow_pickle=False` 打开；不重新推理或训练。",
        f"`scores` 形状为 **4 × {n_songs} × 15**（时间步 × 歌曲 × 窗口），时间步顺序固定为 **5、15、30、50**。"
        f"`files`、`labels` 各有 {n_songs} 项，其中 **{int(labels.sum())} 首新增收藏、{int((~labels).sum())} 首未标记对照**。", "",
        "本轮仅比较指定的三种方案，top4、四步等权、bootstrap 次数和随机种子均预先固定；未调参，未依据标签选择窗口、步数或方案。"
        "不使用归档的 `selected`、十月 `valid_*` 字段。选窗函数只接受分数，全部选窗及歌曲分数计算完成后才读取标签和文件名。", "",
        "令 `s[t,i,w]` 为第 i 首歌在时间步 t、窗口 w 的归档分数，分数越高排序越靠前：", "",
        "1. **baseline**：`mean_w(mean_t(s[t,i,w]))`，全部十五窗、四步等权。",
        "2. **direct**：先按 `mean_t(s[t,i,w])` 选每首歌自己的最高四窗，再对这四窗的四步均分等权平均；选窗和评估共享同一四步。",
        "3. **cross**：对每个留出时间步 h，仅用其他三个时间步的均分选该歌最高四窗 `A[h,i]`，"
        "在 h 上计算 `mean_{w in A[h,i]} s[h,i,w]`，最后对四个留出步均分等权平均。每个留出步可选不同四窗；不取四集合的并集或交集重新评分。", "",
        "确定性并列规则：窗口按分数降序，完全同分时取较小窗口索引（稳定排序）；歌曲榜单按分数降序，同分按归档文件名升序。"
        "AUC 对正样本与对照同分计 0.5；Spearman 使用平均秩。文件名只在内存中裁决榜单并列，不影响选窗。", "",
        "## 全池新增收藏检索结果", "",
        "AUC 区分新增收藏与未标记对照；top50/100 命中是各自榜单中新增收藏的首数。Spearman 比较全池歌曲分数与 baseline；不是行为相关性。", "",
        "| 方案 | new-like AUC | top50 命中 | top100 命中 | 与 baseline 的 Spearman |",
        "|---|---:|---:|---:|---:|",
    ]
    report += [f"| {name} | {auc:.6f} | {hit50}/50 | {hit100}/100 | {rho:.6f} |"
               for name, (auc, hit50, hit100, rho) in zip(METHODS, metrics)]
    report += [
        "", "## 配对分层 bootstrap：cross 的 AUC 差值", "",
        f"固定 **{N_BOOT:,} 次**、主随机种子 **{BOOT_SEED}**。每次在新增收藏层和未标记对照层内分别按歌曲有放回抽样，"
        "各层样本数保持原数；三个方案共用同一组歌曲抽样及重复次数。窗口和时间步不作为独立样本重采样，选窗规则固定、不重新拟合。"
        "报告配对差值 bootstrap 分布的 2.5%/97.5% 百分位区间（逐项 95% CI，未作多重比较校正）。", "",
        "| 比较（正数表示 cross AUC 更高） | AUC 差值 | 95% CI |",
        "|---|---:|---:|",
    ]
    for comparison, value, (low, high) in zip(("cross − direct", "cross − baseline"), delta, intervals):
        report.append(f"| {comparison} | {value:+.6f} | [{low:+.6f}, {high:+.6f}] |")
    report += [
        "", f"高效实现：预计算三方案的 {int(labels.sum())} × {int((~labels).sum())} 正例—对照 AUC 贡献矩阵（胜出 1、同分 0.5）。"
        f"按 {BOOT_BATCH} 次一批，用正例抽样频数矩阵乘差值贡献矩阵，再按共同对照抽样求均值；"
        "无需重复排序或调用 5000 次 ROC AUC，也不构造所有重采样的三维成对矩阵。"
        "两类使用由主种子派生的独立随机流，结果不依赖批大小；合成测试逐次对照显式配对抽样。", "",
        "## 每首歌 top4 集合的选择器重合度", "",
        "五个选择器为 direct 和四个排除单步的选择器。对每一首歌、每一对选择器先计算集合交集，再对歌曲汇总；"
        "忽略四窗内部排序。baseline 使用全部十五窗，没有 top4 集合。下表不输出任何逐曲记录。", "",
        "交集占比为 `|A∩B|/4`；Jaccard 为 `|A∩B|/(8−|A∩B|)`，先逐歌计算再取均值。分布各列为对应交集大小的歌曲数。", "",
        "| 选择器 A | 选择器 B | 平均交集 /4 | 平均交集占比 | 平均 Jaccard | 交集0 | 交集1 | 交集2 | 交集3 | 交集4（集合相同） |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for first, second, mean_count, jaccard, counts in overlaps:
        report.append(f"| {selector_names[first]} | {selector_names[second]} | {mean_count:.4f} | "
                      f"{mean_count / TOP_K:.2%} | {jaccard:.4f} | " + " | ".join(map(str, counts)) + " |")
    direct_overlap = np.mean([row[2] for row in overlaps if row[0] == 0])
    cross_overlap = np.mean([row[2] for row in overlaps if row[0] != 0])
    report += [
        "", f"direct 与四个排除单步选择器的平均交集为 **{direct_overlap:.4f}/4**；"
        f"四个排除单步选择器之间六对的平均交集为 **{cross_overlap:.4f}/4**（所有歌曲等权，各选择器对等权）。", "",
        "## 解释与边界", "",
        f"cross 相对 direct 的 AUC 差为 {delta[0]:+.6f}，相对 baseline 为 {delta[1]:+.6f}。",
    ]
    for name, (low, high) in zip(("direct", "baseline"), intervals):
        if low <= 0 <= high:
            report.append(f"- 相对 {name} 的 95% 区间包含 0；本池未给出方向稳定的差异证据。")
        else:
            direction = "更高" if low > 0 else "更低"
            report.append(f"- 相对 {name} 的 95% 区间未含 0，方向为 cross {direction}；仅适用于本轮条件和抽样口径。")
    report += [
        "", "- cross 隔离的是某时间步对其自身选窗的直接参与。四步仍共享冻结的同一组个人/背景扩散模型、同一编码器、同曲窗口和归档噪声方案，"
        "时间步并非独立模型或独立观测；这不是独立验证集上的交叉验证，也不能消除共享模型或跨步相关性造成的选择偏差。",
        "- 三方案都在**同一个已用于其他探索的十一月候选池**上回放；本次虽然不看标签选窗、未调参，仍不是全新前瞻测试。"
        "只能比较这一个池的排序，不能据此宣称对新月份或新用户泛化。",
        "- **仅有 15 个正样本**，区间和榜单命中均可能不稳定；分层 bootstrap 将本池类数量视为固定，未覆盖训练、模型、月份或候选池变化的不确定性，"
        "也未按歌手或录音重复关系聚类。未标记对照不是明确不喜欢，分数和 AUC 均不是喜欢概率。",
        "- direct 有同一分数选高窗再评价的结构性抬升；分数抬升本身不代表行为 AUC 改善。cross 的 AUC、命中和重合度应分别解读。"
        "本轮没有速度实验；cross 复用相同四步十五窗缓存，不声称减少模型推理成本。", "",
        "## 验证与复跑", "", test_result, "",
        "实数据另检查字段维度、步序、文件名唯一、布尔标签、15 个正样本、有限分数、每个 top4 索引合法且唯一、"
        "direct 不低于全窗均分、贡献矩阵 AUC 与 sklearn 一致，以及 bootstrap 点差与 AUC 差一致。", "",
        "```powershell",
        "$env:PYTHONIOENCODING='utf-8'",
        "& 'C:/Users/QiuNan/.conda/envs/genre/python.exe' -B check_timestep_cross_selection.py",
        "# 仅运行内置合成测试，不写报告：",
        "& 'C:/Users/QiuNan/.conda/envs/genre/python.exe' -B check_timestep_cross_selection.py --self-test",
        "```", "",
        "脚本运行仅写本中文汇总报告；不另存分数、抽样、选择索引、逐曲记录或身份信息，不改动输入归档。",
        f"输入归档 SHA-256：`{hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()}`。",
    ]
    text = "\n".join(report) + "\n"
    REPORT.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
