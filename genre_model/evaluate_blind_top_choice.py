"""Aggregate-only top-choice follow-up on the existing private numeric LOSO input.

No audio, feedback, identities, per-song predictions, or new numeric artifacts
are read or exported. The original benchmark owns every logistic fitting step.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import warnings

import numpy as np

import benchmark_blind_pairwise_loso as benchmark
import verify_blind_pairwise_loso as verifier


METHODS = ("learned", "diffusion", "random")
COMPARISONS = ((0, 1), (0, 2), (1, 2))
EXPECTED_SONGS = 60
EXPECTED_PAIRS = 132


def load_numeric(path):
    with np.load(path, allow_pickle=False) as archive:
        return benchmark.validate_numeric_inputs(
            archive["song_group"], archive["clip_unit_vectors"],
            archive["pair_endpoints"], archive["frozen_relative_diffusion_scores"])


def maximal_mask(pair_endpoints, observations):
    """Close preferred->other edges transitively; cycles are not a strict order."""
    pairs = np.asarray(pair_endpoints)
    if (observations < 1 or pairs.ndim != 2 or pairs.shape[1] != 3
            or pairs.dtype.kind not in "iu"):
        raise benchmark.Invalid("invalid strict preference graph")
    if len(pairs) and (pairs[:, 0].min() < 0 or pairs[:, 0].max() >= observations
                       or pairs[:, 1:].min() < 0 or pairs[:, 1:].max() >= 3):
        raise benchmark.Invalid("invalid strict preference graph")
    closure = np.zeros((observations, 3, 3), dtype=bool)
    if len(pairs):
        closure[pairs[:, 0], pairs[:, 1], pairs[:, 2]] = True
    for intermediate in range(3):
        closure |= closure[:, :, intermediate, None] & closure[:, None, intermediate, :]
    if np.diagonal(closure, axis1=1, axis2=2).any():
        raise benchmark.Invalid("strict preference graph contains a cycle")
    # A maximal clip has no incoming strict preference edge, including closure.
    return ~closure.any(axis=1)


def top_distribution(scores):
    """Uniform only over exactly equal highest scores; no tolerance or softmax."""
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape[1] != 3 or not np.isfinite(scores).all():
        raise benchmark.Invalid("invalid top-choice scores")
    highest = scores == scores.max(axis=1, keepdims=True)
    return highest / highest.sum(axis=1, keepdims=True)


def paired_comparisons(values):
    """Resample whole songs, sharing bootstrap draws across all comparisons."""
    differences = np.stack([values[:, left] - values[:, right]
                            for left, right in COMPARISONS], axis=1)
    rng = np.random.default_rng(benchmark.CONFIG["bootstrap_seed"])
    replicates = benchmark.CONFIG["bootstrap_replicates"]
    draws = np.empty((replicates, len(COMPARISONS)))
    n = len(values)
    for start in range(0, replicates, 256):
        stop = min(start + 256, replicates)
        indices = rng.integers(0, n, size=(stop - start, n))
        draws[start:stop] = differences[indices].mean(axis=1)
    intervals = np.quantile(draws, [.025, .975], axis=0)
    return {
        f"{METHODS[left]}_minus_{METHODS[right]}": {
            "mean_difference": float(differences[:, column].mean()),
            "paired_bootstrap_95_interval": intervals[:, column].tolist(),
            "wins": int((differences[:, column] > 0).sum()),
            "ties": int((differences[:, column] == 0).sum()),
            "losses": int((differences[:, column] < 0).sum()),
        }
        for column, (left, right) in enumerate(COMPARISONS)
    }


def summarize_stratum(maxima, learned_distribution, diffusion_distribution):
    """Return only aggregates, including sharp unique-best identification bounds."""
    distributions = (learned_distribution, diffusion_distribution,
                     np.full(maxima.shape, 1. / 3))
    acceptable = np.stack([(distribution * maxima).sum(axis=1)
                           for distribution in distributions], axis=1)
    method_results = {}
    for column, (name, distribution) in enumerate(zip(METHODS, distributions)):
        probability = acceptable[:, column]
        lower = np.where(maxima, distribution, np.inf).min(axis=1)
        upper = np.where(maxima, distribution, -np.inf).max(axis=1)
        top_sizes = (distribution > 0).sum(axis=1)
        method_results[name] = {
            "mean_acceptable_probability": float(probability.mean()),
            "expected_acceptable_songs": float(probability.sum()),
            "certain_acceptable_songs": int((probability == 1).sum()),
            "certain_unacceptable_songs": int((probability == 0).sum()),
            "fractional_acceptable_songs": int(((probability > 0) & (probability < 1)).sum()),
            "unique_best_accuracy_identification_interval": [float(lower.mean()), float(upper.mean())],
        }
        if name != "random":
            method_results[name].update({
                "unique_score_top_songs": int((top_sizes == 1).sum()),
                "two_way_exact_score_top_ties": int((top_sizes == 2).sum()),
                "three_way_exact_score_top_ties": int((top_sizes == 3).sum()),
                "prediction_abstentions": 0,
            })
    paired_bounds = {}
    for left, right in COMPARISONS:
        delta = distributions[left] - distributions[right]
        # Both models must be compared against the SAME unknown best clip.
        paired_bounds[f"{METHODS[left]}_minus_{METHODS[right]}"] = [
            float(np.where(maxima, delta, np.inf).min(axis=1).mean()),
            float(np.where(maxima, delta, -np.inf).max(axis=1).mean()),
        ]
    return {
        "songs": int(len(maxima)),
        "methods": method_results,
        "acceptable_paired_comparisons": paired_comparisons(acceptable),
        "unique_best_paired_difference_identification_intervals": paired_bounds,
    }


def evaluate_scores(song_group, pair_endpoints, learned_scores, diffusion_scores):
    """One three-clip observation per source song; never split repeats as songs."""
    groups = np.asarray(song_group)
    if groups.ndim != 1 or len(np.unique(groups)) != len(groups) or not len(groups):
        raise benchmark.Invalid("top-choice evaluation requires one observation per source song")
    maxima = maximal_mask(pair_endpoints, len(groups))
    if (maxima.sum(axis=1) == 3).any():
        raise benchmark.Invalid("a source song has no strict preferences")
    learned = top_distribution(learned_scores)
    diffusion = top_distribution(diffusion_scores)
    if learned.shape != maxima.shape or diffusion.shape != maxima.shape:
        raise benchmark.Invalid("top-choice coverage differs")
    strata = {"all": summarize_stratum(maxima, learned, diffusion)}
    for size in (1, 2):
        mask = maxima.sum(axis=1) == size
        if mask.any():
            strata[f"maximal_{size}"] = summarize_stratum(maxima[mask], learned[mask], diffusion[mask])
    return {
        "songs": int(len(groups)),
        "strict_directed_preference_pairs": int(len(pair_endpoints)),
        "maximal_count_histogram": {str(size): int((maxima.sum(axis=1) == size).sum())
                                    for size in (1, 2)},
        "included_songs_without_strict_preferences": 0,
        "strata": strata,
    }


def run(numeric_input, pairwise_report):
    inputs = load_numeric(numeric_input)
    groups, clips, endpoints, diffusion = inputs
    if (len(groups) != EXPECTED_SONGS or len(endpoints) != EXPECTED_PAIRS
            or clips.shape != (EXPECTED_SONGS, 3, 1024)):
        raise benchmark.Invalid("numeric coverage differs from the existing blind benchmark")
    # This is the original implementation, including float32 differences,
    # sign augmentation, per-source weights, threading and sklearn settings.
    learned = benchmark.fit_leave_one_source_out(groups, clips, endpoints)
    _, values = benchmark.grouped_concordance(groups, endpoints, learned, diffusion)
    reproduction = benchmark.paired_summary(values)
    reproduction.update(observations=len(groups), strict_directed_preference_pairs=len(endpoints))
    verifier.verify_report(reproduction, pairwise_report)
    result = evaluate_scores(groups, endpoints, learned, diffusion)
    prior_text = Path(pairwise_report).read_text(encoding="utf-8")
    coverage = re.search(r"基线覆盖 (\d+) 首反馈歌曲，其中 (\d+) 首无严格偏好", prior_text)
    if not coverage or int(coverage[1]) - int(coverage[2]) != len(groups):
        raise benchmark.Invalid("prior public feedback coverage differs")
    result.update({
        "schema": "blind-loso-top-choice-v1",
        "numeric_sha256": hashlib.sha256(Path(numeric_input).read_bytes()).hexdigest(),
        "original_pairwise_reproduction": reproduction,
        "feedback_coverage_from_prior_public_report": {
            "feedback_songs": int(coverage[1]),
            "excluded_without_strict_preferences": int(coverage[2]),
            "not_recoverable_from_numeric_artifact_alone": True,
        },
        "protocol": {**benchmark.CONFIG, "solver": "lbfgs", "max_iter": 1000,
                     "score_ties": "uniform over exact score maximizers",
                     "acceptable": "undominated in the observed strict partial order"},
    })
    return result


def public_report(result):
    strata = result["strata"]
    labels = {"all": "全部", "maximal_1": "1 个极大元", "maximal_2": "2 个极大元"}
    names = {"learned": "LOSO 线性偏好 logistic", "diffusion": "固定 RelativeDiff", "random": "逐歌均匀随机"}
    prior = result["original_pairwise_reproduction"]
    coverage = result["feedback_coverage_from_prior_public_report"]
    lines = [
        "# 同一盲听 LOSO 数值样本的首选评估（2026-12-03）", "",
        "## 任务与覆盖", "",
        "本项是既有成对一致率基准尚未覆盖的首选后续分析，仅读取同一私有数值 NPZ，"
        "不重新编码、不重算扩散分数、不调参。全部统计按源歌曲平权。",
        f"同一批 **{result['songs']} 首**、{result['strict_directed_preference_pairs']} 个严格有向偏好对："
        f"**{result['maximal_count_histogram']['1']} 首有 1 个极大元，"
        f"{result['maximal_count_histogram']['2']} 首有 2 个极大元**；每首恰有 3 个片段、1 个观测。", "",
        "由 preferred→other 边取传递闭包并检查无环；没有任何其他片段严格优于它的片段构成极大集 M。"
        "这里的极大不是给不可比片段补造排序，也不把两个极大元认定为已证实等好。",
        "令 T 为模型原始分数精确等于最高分的片段集，q(j)=1/|T|（j∈T），其余为零。"
        "首选可接受概率为 |T∩M|/|T|；仅精确相等才并列，不使用容差、softmax 或取第一个。"
        "这是并列抽签的解析期望，不是校准后的喜欢概率。逐歌随机基线为 |M|/3，不能统一用 1/3。", "",
        "## 首选可接受结果", "",
        "表中计数为抽签下的期望可接受首数，可能为小数；括号内为歌曲平均概率。", "",
        "| 分组 | 歌曲数 | LOSO logistic | RelativeDiff | 逐歌随机 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, stratum in strata.items():
        cells = [f"{stratum['methods'][name]['expected_acceptable_songs']:.4f}"
                 f"（{stratum['methods'][name]['mean_acceptable_probability']:.4%}）" for name in METHODS]
        lines.append(f"| {labels[key]} | {stratum['songs']} | " + " | ".join(cells) + " |")
    lines += ["", "## 逐歌配对差值", "",
              "差值及区间均为百分点；胜／平／负比较的是同一歌曲的解析可接受概率，"
              "不额外抽签。随机基线保留每首自己的 |M|/3。",
              "各组内按歌曲有放回配对 bootstrap 10,000 次，seed=2026；同次抽样同时用于三种比较。"
              "区间是探索性重采样描述，未作多重比较校正，也未在每次 bootstrap 内重训重叠训练集的 LOSO 折。", "",
              "| 分组 | 比较（前者−后者） | 平均差（百分点） | 配对 bootstrap 95% 区间 | 胜／平／负 |",
              "| --- | --- | ---: | ---: | ---: |"]
    for key, stratum in strata.items():
        for left, right in COMPARISONS:
            comparison = stratum["acceptable_paired_comparisons"][f"{METHODS[left]}_minus_{METHODS[right]}"]
            low, high = comparison["paired_bootstrap_95_interval"]
            lines.append(f"| {labels[key]} | {names[METHODS[left]]}−{names[METHODS[right]]} | "
                         f"{100 * comparison['mean_difference']:+.4f} | [{100 * low:+.4f}, {100 * high:+.4f}] | "
                         f"{comparison['wins']}／{comparison['ties']}／{comparison['losses']} |")
    difference = strata["all"]["acceptable_paired_comparisons"]["learned_minus_diffusion"]
    low, high = difference["paired_bootstrap_95_interval"]
    lines += ["", ("学习模型与扩散的全样本差值区间包含零，不能据此确认学习模型优于扩散。"
                       if low <= 0 <= high else
                       "学习模型与扩散的全样本差值区间未跨零；仍是既有反馈上的探索性比较，需新盲测确认。"),
              "", "## 并列、弃权与分母", "",
              "| 分组 | 方法 | 唯一分数首选 | 两片段精确同分首选 | 三片段精确同分首选 | 预测弃权 | 概率为 1／介于 0 和 1／为 0 的首数 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for key, stratum in strata.items():
        for name in METHODS[:2]:
            method = stratum["methods"][name]
            lines.append(f"| {labels[key]} | {names[name]} | {method['unique_score_top_songs']} | "
                         f"{method['two_way_exact_score_top_ties']} | {method['three_way_exact_score_top_ties']} | "
                         f"{method['prediction_abstentions']} | {method['certain_acceptable_songs']}／"
                         f"{method['fractional_acceptable_songs']}／{method['certain_unacceptable_songs']} |")
    lines += ["", "模型对所有纳入歌曲都有有限分数，不设置信心阈值；精确分数并列按均匀抽签处理，不算弃权。"
              "两个极大元反映反馈未区分出唯一最优，也不算模型弃权。",
              f"此前公开成对报告记载 {coverage['feedback_songs']} 首反馈歌曲中 "
              f"{coverage['excluded_without_strict_preferences']} 首无严格偏好，未进入此 NPZ；"
              "这只是无信息／反馈弃权类的排除数，不能断言它们都是用户明确弃权。"
              "NPZ 本身无法恢复这部分反馈及排除原因的更细分类，也不对其补预测或将它们计为失败。"
              "因此首选结果的分母是 60，不能推广成全部 73 首的命中率。", "",
              "## 唯一真实最优只能部分识别", "",
              "“落入观测极大集”在此数据中可精确计算；但两个极大元之间的真实优劣未被严格偏序确定。"
              "若额外假设每首存在一个与严格偏序相容的唯一真实最优 b，则 b∈M，"
              "模型真实首选准确率的逐歌界限为 [min(j∈M) q(j), max(j∈M) q(j)]，再按歌曲平均。"
              "这些是尖锐识别界限，不是置信区间；每个极大元都可在某个线性扩展中排第一。"
              "随机选择的唯一最优准确率恒为 1/3，与极大集可接受率 |M|/3 是不同目标。", "",
              "| 分组 | LOSO logistic 唯一最优准确率界限 | RelativeDiff 唯一最优准确率界限 | 随机唯一最优准确率 | 学习−扩散配对差界限（百分点） |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for key, stratum in strata.items():
        intervals = [stratum["methods"][name]["unique_best_accuracy_identification_interval"] for name in METHODS]
        low, high = stratum["unique_best_paired_difference_identification_intervals"]["learned_minus_diffusion"]
        lines.append(f"| {labels[key]} | [{intervals[0][0]:.4%}, {intervals[0][1]:.4%}] | "
                     f"[{intervals[1][0]:.4%}, {intervals[1][1]:.4%}] | {intervals[2][0]:.4%} | "
                     f"[{100 * low:+.4f}, {100 * high:+.4f}] |")
    lines += ["", "配对识别界限逐歌对同一个潜在 b 计算 min／max(q学习(b)−q扩散(b))，"
              "再取平均；不能分别取两个模型准确率的端点相减，否则会让两者面对不同真值。"
              "不假设极大元间等概率，也不将“未被严格击败”宣称为“已证明最优”。"
              "全样本配对识别界限为正，仅说明在上述唯一最优假设下，这固定 60 首的所有相容补全均给出正差；"
              "它没有纳入抽样或训练不确定性，不构成总体优越性或统计显著性的结论。", "",
              "## 与原基准完全一致的拟合及复核", "",
              "直接调用 `benchmark_blind_pairwise_loso.fit_leave_one_source_out`，"
              "保持 float32 单位向量及分差、偏好对顺序、正反增强、每训练源歌曲总权重为 1、"
              "C=1、L2、无截距、lbfgs、max_iter=1000 和单线程限制。每折留出一首，以其余 59 首拟合；"
              "用线性分数给三片段排序，不增加校准或后处理。扩散沿用 NPZ 中既有分数，方向为越大越好。",
              f"复算原成对一致率：学习 {prior['pairwise_loso_mean_per_song_concordance']:.4%}，"
              f"扩散 {prior['relative_diffusion_mean_per_song_concordance']:.4%}；"
              f"配对差 {100 * prior['paired_difference']:+.4f} 个百分点，"
              f"胜／平／负 {prior['pairwise_wins']}／{prior['exact_ties']}／{prior['pairwise_losses']}。"
              "输出前使用既有验证器核对公开成对报告的覆盖、两种一致率及配对差。",
              "扩散检查点固定，但这些分数是在反馈后回顾性复算；学习模型虽按源歌曲留出，"
              "本次首选目标也是查看既有反馈后的后续分析，不是新收集的前瞻测试。"
              "原成对报告的跨组精确解码音频重复数为 0，本数值文件无法重新执行音频重复审计。"
              "结果仅涉及同曲三片段，不能推断新歌推荐收益或喜欢概率。", "",
              f"本地数值文件 SHA-256：`{result['numeric_sha256']}`。"
              "仅发布代码、合成测试和本汇总报告，不发布私有数值文件、逐歌分数、极大集或预测。", "",
              "## 复跑与测试", "",
              "合成回归测试覆盖三片段全部有向图的无环／极大元判定、精确与近似同分的区分、"
              "逐歌随机基线、配对抽样、共同潜在最优的尖锐界限、折内分数逐元素复现及留出反馈隔离，"
              "并检查 CLI 成功输出、私有异常抑制、报告覆盖校验与输入防覆盖。"
              "与原成对及回顾评估测试一起执行，命令如下。", "",
              "```powershell", "$env:PYTHONIOENCODING='utf-8'",
              "$py='C:/Users/QiuNan/.conda/envs/genre/python.exe'", "# 在本仓库 genre_model 目录执行",
              "& $py evaluate_blind_top_choice.py --numeric-input F:/CloudMusic/genre_model/outputs/blind_loso_numeric_private.npz --report-output TEST_20261203_BLIND_TOP_CHOICE.md",
              "& $py verify_blind_pairwise_loso.py F:/CloudMusic/genre_model/outputs/blind_loso_numeric_private.npz TEST_20261203_BLIND_PAIRWISE_LOSO.md",
              "& $py -m unittest test_evaluate_blind_top_choice test_benchmark_blind_pairwise_loso test_verify_blind_pairwise_loso test_retrospective_blind_fixed_diffusion -v",
              "```", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = benchmark.PublicParser(description=__doc__)
    parser.add_argument("--numeric-input", required=True, type=Path)
    parser.add_argument("--pairwise-report", type=Path,
                        default=Path(__file__).with_name("TEST_20261203_BLIND_PAIRWISE_LOSO.md"))
    parser.add_argument("--report-output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if (args.report_output.suffix.lower() != ".md"
                or args.report_output.resolve() in (args.numeric_input.resolve(), args.pairwise_report.resolve())):
            raise benchmark.Invalid("report output must be a separate Markdown file")
        with open(os.devnull, "w", encoding="utf-8") as silent, \
                redirect_stdout(silent), redirect_stderr(silent), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run(args.numeric_input, args.pairwise_report)
            report = public_report(result)
            args.report_output.write_text(report, encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception:
        print("error: top-choice evaluation failed; private details suppressed", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
