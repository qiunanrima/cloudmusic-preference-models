"""Fixed exploratory pairwise preference benchmark on received blind clips.

Private inputs are read only by this local aggregate-only CLI. The only data
artifact it writes is an anonymized numeric NPZ; the public report contains
aggregate metrics and no clip paths, source identities, or per-song scores.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import retrospective_blind_fixed_diffusion as retrospective


CONFIG = {
    "model": "L2 logistic regression",
    "C": 1.0,
    "fit_intercept": False,
    "pair_augmentation": "each directed preference and its sign-reversed pair",
    "training_weight": "each source song sums to 1 across all augmented pairs",
    "validation": "leave one source song out",
    "tuning": "none",
    "bootstrap_replicates": 10_000,
    "bootstrap_seed": 2026,
}
BASELINE_SCORING_JSON = {**retrospective.SCORE_CONFIG,
                         "timesteps": list(retrospective.SCORE_CONFIG["timesteps"])}


class Invalid(ValueError):
    """Validation failure; messages must not include private values."""


class PublicParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "error: invalid arguments; use --help\n")


def unit_rows(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise Invalid("invalid audio embeddings")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms < 1e-8).any():
        raise Invalid("invalid audio embeddings")
    return vectors / norms


def validate_numeric_inputs(song_group, clip_vectors, pair_endpoints, baseline_scores):
    song_group = np.asarray(song_group)
    clip_vectors = np.asarray(clip_vectors)
    pair_endpoints = np.asarray(pair_endpoints)
    baseline_scores = np.asarray(baseline_scores)
    n = len(song_group)
    if song_group.shape != (n,) or song_group.dtype.kind not in "iu" or n == 0:
        raise Invalid("invalid anonymized song groups")
    if (clip_vectors.ndim != 3 or clip_vectors.shape[:2] != (n, 3)
            or clip_vectors.dtype.kind not in "fiu" or not np.isfinite(clip_vectors).all()):
        raise Invalid("invalid anonymized clip vectors")
    if baseline_scores.shape != (n, 3) or baseline_scores.dtype.kind not in "fiu" \
            or not np.isfinite(baseline_scores).all():
        raise Invalid("invalid paired baseline scores")
    if (pair_endpoints.ndim != 2 or pair_endpoints.shape[1] != 3
            or pair_endpoints.dtype.kind not in "iu" or not len(pair_endpoints)):
        raise Invalid("invalid directed preference pairs")
    if (pair_endpoints[:, 0].min() < 0 or pair_endpoints[:, 0].max() >= n
            or pair_endpoints[:, 1:].min() < 0 or pair_endpoints[:, 1:].max() > 2
            or (pair_endpoints[:, 1] == pair_endpoints[:, 2]).any()):
        raise Invalid("invalid directed preference pairs")
    norms = np.linalg.norm(clip_vectors, axis=2)
    if not np.allclose(norms, 1., rtol=0., atol=1e-5):
        raise Invalid("clip vectors must have unit L2 norm")
    return song_group.astype(np.int64, copy=False), clip_vectors.astype(np.float32, copy=False), \
        pair_endpoints.astype(np.int64, copy=False), baseline_scores.astype(np.float64, copy=False)


def make_symmetric_training_data(song_group, clip_vectors, pair_endpoints, heldout_group):
    """Build sign-symmetric rows; every source song has total weight exactly 1.

    Passing ``None`` includes every source song, for the prospective full-data
    fit. An integer retains the original leave-one-source-song-out behavior.
    """
    selected = (pair_endpoints if heldout_group is None else
                pair_endpoints[song_group[pair_endpoints[:, 0]] != heldout_group])
    if not len(selected):
        raise Invalid("no training pairs remain")
    differences = np.stack([
        clip_vectors[song, preferred] - clip_vectors[song, other]
        for song, preferred, other in selected
    ])
    groups = song_group[selected[:, 0]]
    unique, counts = np.unique(groups, return_counts=True)
    pairs_per_group = dict(zip(unique.tolist(), counts.tolist()))
    row_weights = np.asarray([1. / (2 * pairs_per_group[group]) for group in groups], dtype=np.float64)
    x = np.concatenate((differences, -differences), axis=0)
    y = np.concatenate((np.ones(len(selected), dtype=np.int8),
                        np.zeros(len(selected), dtype=np.int8)))
    weights = np.concatenate((row_weights, row_weights))
    return x, y, weights, groups


def pair_concordance(scores, pairs):
    if not len(pairs):
        return None
    preferred = scores[pairs[:, 0]]
    other = scores[pairs[:, 1]]
    return float(np.mean((preferred > other) + .5 * (preferred == other)))


def grouped_concordance(song_group, pair_endpoints, model_scores, baseline_scores):
    by_group = defaultdict(lambda: [[], []])
    for song in range(len(song_group)):
        pairs = pair_endpoints[pair_endpoints[:, 0] == song]
        if not len(pairs):
            continue
        local_pairs = pairs[:, 1:]
        by_group[int(song_group[song])][0].append(pair_concordance(model_scores[song], local_pairs))
        by_group[int(song_group[song])][1].append(pair_concordance(baseline_scores[song], local_pairs))
    if not by_group:
        raise Invalid("no evaluable source songs")
    group_ids = np.asarray(sorted(by_group), dtype=np.int64)
    values = np.asarray([[np.mean(by_group[group][0]), np.mean(by_group[group][1])]
                         for group in group_ids], dtype=np.float64)
    return group_ids, values


def paired_summary(values):
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise Invalid("invalid paired song metrics")
    difference = values[:, 0] - values[:, 1]
    rng = np.random.default_rng(CONFIG["bootstrap_seed"])
    samples = np.empty(CONFIG["bootstrap_replicates"], dtype=np.float64)
    n = len(difference)
    for start in range(0, len(samples), 256):
        stop = min(start + 256, len(samples))
        samples[start:stop] = difference[rng.integers(0, n, size=(stop - start, n))].mean(axis=1)
    interval = np.quantile(samples, [.025, .975])
    return {
        "songs": int(n),
        "pairwise_loso_mean_per_song_concordance": float(values[:, 0].mean()),
        "relative_diffusion_mean_per_song_concordance": float(values[:, 1].mean()),
        "paired_difference": float(difference.mean()),
        "paired_difference_bootstrap_95_interval": interval.tolist(),
        "pairwise_wins": int(np.sum(difference > 0)),
        "exact_ties": int(np.sum(difference == 0)),
        "pairwise_losses": int(np.sum(difference < 0)),
        "bootstrap_replicates": CONFIG["bootstrap_replicates"],
        "bootstrap_seed": CONFIG["bootstrap_seed"],
        "bootstrap_unit": "source song",
    }


def fit_leave_one_source_out(song_group, clip_vectors, pair_endpoints):
    groups = np.unique(song_group)
    model_scores = np.full((len(song_group), 3), np.nan, dtype=np.float64)
    with threadpool_limits(limits=1):
        for heldout in groups:
            x, y, sample_weight, _ = make_symmetric_training_data(
                song_group, clip_vectors, pair_endpoints, heldout)
            model = LogisticRegression(C=1., fit_intercept=False, solver="lbfgs", max_iter=1000)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(x, y, sample_weight=sample_weight)
            mask = song_group == heldout
            model_scores[mask] = clip_vectors[mask] @ model.coef_[0]
    if not np.isfinite(model_scores).all():
        raise Invalid("leave-one-song-out scoring failed")
    return model_scores


def decoded_audio_fingerprint(path):
    """Hash exact decoded 44.1 kHz mono PCM, not a filename or container bytes."""
    import librosa

    wave, _ = librosa.load(str(path), sr=44100, mono=True)
    if wave.size == 0 or not np.isfinite(wave).all():
        raise Invalid("invalid received audio")
    pcm = np.ascontiguousarray(wave, dtype="<f4")
    digest = hashlib.sha256()
    digest.update(np.asarray([44100, len(pcm)], dtype="<i8").tobytes())
    digest.update(pcm.tobytes())
    return digest.digest()


def duplicate_summary(fingerprints_by_group):
    pairs, duplicated_fingerprints = set(), 0
    groups_with_duplicates = set()
    for groups in fingerprints_by_group.values():
        groups = sorted(groups)
        if len(groups) < 2:
            continue
        duplicated_fingerprints += 1
        groups_with_duplicates.update(groups)
        for i, left in enumerate(groups):
            for right in groups[i + 1:]:
                pairs.add((left, right))
    return {
        "audio_identical_duplicate_flag": bool(pairs),
        "duplicate_decoded_audio_fingerprints_across_groups": duplicated_fingerprints,
        "source_song_pairs_with_shared_identical_clip": len(pairs),
        "source_songs_in_cross_group_duplicate_pairs": len(groups_with_duplicates),
        "identity_check": "exact decoded 44.1 kHz mono float32 PCM SHA-256; metadata ignored",
    }


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _load_rows(private_root, baseline_path, encoder):
    feedback_files = retrospective.round_feedback_files(private_root)
    baseline = _read_json(baseline_path)
    metadata = baseline.get("metadata", {})
    if (metadata.get("schema") != "retrospective-blind-fixed-diffusion-v1"
            or metadata.get("model") != "RelativeDiff" or metadata.get("larger_is_better") is not True
            or metadata.get("scoring") != BASELINE_SCORING_JSON
            or metadata.get("frozen_predictions") is not False):
        raise Invalid("baseline report does not match the fixed retrospective protocol")
    baseline_rounds = baseline.get("rounds")
    if not isinstance(baseline_rounds, list) or len(baseline_rounds) != len(feedback_files):
        raise Invalid("baseline round coverage differs")

    group_for_source, observations, pair_endpoints = {}, [], []
    fingerprints_by_group = defaultdict(set)
    fingerprint_cache = {}
    skipped = defaultdict(int)
    for round_index, (feedback_path, old_round) in enumerate(zip(feedback_files, baseline_rounds, strict=True)):
        if old_round.get("status") == "excluded_retake_pending_manual_review":
            skipped["baseline_excluded_retake_rounds"] += 1
            continue
        round_dir = feedback_path.parent
        try:
            feedback = retrospective.song_entries(_read_json(feedback_path))
            manifest_path = retrospective.child_path(round_dir, "manifest.json")
            manifest = retrospective.song_entries(_read_json(manifest_path)) if manifest_path.is_file() else {}
            if not manifest and (round_dir / "private_key.json").is_file():
                private_key = _read_json(round_dir / "private_key.json")
                manifest = {".": {"source": private_key["source"]}}
        except Exception as exc:
            raise Invalid("feedback metadata differs from the baseline evaluation") from exc
        old_songs = old_round.get("songs")
        if not isinstance(old_songs, list) or len(old_songs) != len(feedback):
            raise Invalid("baseline song coverage differs")

        for row_index, ((song, row), old_song) in enumerate(zip(feedback.items(), old_songs, strict=True)):
            try:
                pairs = retrospective.preference_pairs(row)
            except Exception:
                skipped["invalid_preferences"] += 1
                continue
            if not pairs:
                skipped["no_strict_preferences"] += 1
                continue
            if old_song.get("score_vector") is None or not old_song.get("features_sha256"):
                skipped["no_paired_baseline_scores"] += 1
                continue
            try:
                folder, paths = retrospective.song_inputs(
                    round_dir, song, row, manifest.get(song, {}))
                source = retrospective.source_identity(folder, row, manifest.get(song, {}))
            except Exception as exc:
                raise Invalid("received clip mapping differs from the baseline evaluation") from exc
            if source is None:
                skipped["missing_source_identity"] += 1
                continue
            if any(not path.is_file() for path in paths.values()):
                raise Invalid("a clip scored by the baseline is no longer available")
            try:
                vectors = np.stack([encoder.embed_file(paths[label]) for label in retrospective.LABELS])
            except Exception as exc:
                raise Invalid("received clip encoding differs from the baseline evaluation") from exc
            if vectors.shape != (3, 1024) or not np.isfinite(vectors).all():
                raise Invalid("invalid received clip embedding")
            if retrospective.features_sha256(vectors) != old_song["features_sha256"]:
                raise Invalid("received clip embeddings do not match the baseline clips")
            scores = np.asarray(old_song["score_vector"], dtype=np.float64)
            if scores.shape != (3,) or not np.isfinite(scores).all():
                raise Invalid("invalid paired baseline scores")

            group = group_for_source.setdefault(source, len(group_for_source))
            observation_index = len(observations)
            observations.append((group, unit_rows(vectors), scores))
            for preferred, other in pairs:
                pair_endpoints.append((observation_index, retrospective.LABELS.index(preferred),
                                       retrospective.LABELS.index(other)))
            for path in paths.values():
                resolved = path.resolve()
                fingerprint = fingerprint_cache.get(resolved)
                if fingerprint is None:
                    fingerprint = decoded_audio_fingerprint(resolved)
                    fingerprint_cache[resolved] = fingerprint
                fingerprints_by_group[fingerprint].add(group)

    if not observations:
        raise Invalid("no eligible paired songs")
    song_group = np.asarray([row[0] for row in observations], dtype=np.int64)
    clip_vectors = np.stack([row[1] for row in observations]).astype(np.float32, copy=False)
    baseline_scores = np.stack([row[2] for row in observations]).astype(np.float64, copy=False)
    pair_endpoints = np.asarray(pair_endpoints, dtype=np.int64).reshape(-1, 3)
    inputs = validate_numeric_inputs(song_group, clip_vectors, pair_endpoints, baseline_scores)
    expected = baseline.get("coverage", {})
    unique_groups = len(np.unique(song_group))
    if (unique_groups != expected.get("unique_source_songs")
            or len(observations) != expected.get("observations_evaluated")
            or len(pair_endpoints) != expected.get("pairs_evaluated")):
        raise Invalid("eligible songs or preference pairs differ from the baseline aggregate")
    return inputs, duplicate_summary(fingerprints_by_group), dict(skipped), baseline


def compute_result(inputs, duplicates, skipped, baseline):
    song_group, clip_vectors, pair_endpoints, baseline_scores = inputs
    model_scores = fit_leave_one_source_out(song_group, clip_vectors, pair_endpoints)
    group_ids, per_group = grouped_concordance(
        song_group, pair_endpoints, model_scores, baseline_scores)
    summary = paired_summary(per_group)
    summary.update({
        "observations": int(len(song_group)),
        "baseline_feedback_songs": int(baseline["coverage"]["songs_in_considered_rounds"]),
        "baseline_scored_observations": int(baseline["coverage"]["songs_with_scores"]),
        "strict_directed_preference_pairs": int(len(pair_endpoints)),
        "training_source_groups_per_fold": int(len(np.unique(song_group)) - 1),
        "relative_diffusion": "pre-existing frozen RelativeDiff model; retrospectively rescored after feedback",
        "prediction_timing": "retrospective, not frozen before feedback",
        "protocol": dict(CONFIG),
        "duplicate_audio": duplicates,
        "coverage_exclusions": skipped,
        "baseline_schema": baseline["metadata"]["schema"],
    })
    return summary, model_scores, group_ids, per_group


def save_numeric(path, inputs):
    song_group, clip_vectors, pair_endpoints, baseline_scores = inputs
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, song_group=song_group, clip_unit_vectors=clip_vectors,
                        pair_endpoints=pair_endpoints, frozen_relative_diffusion_scores=baseline_scores)
    temporary.replace(path)


def public_report(summary):
    model = summary["pairwise_loso_mean_per_song_concordance"]
    baseline = summary["relative_diffusion_mean_per_song_concordance"]
    diff = summary["paired_difference"]
    low, high = summary["paired_difference_bootstrap_95_interval"]
    duplicate = summary["duplicate_audio"]
    duplicate_note = ("发现跨源歌曲、逐样本解码音频完全相同的片段；本基准按原定留一源歌曲协议保留并标记，"
                      "该重合可能造成跨折信息重叠。" if duplicate["audio_identical_duplicate_flag"]
                      else "未发现跨源歌曲、逐样本解码音频完全相同的片段。")
    return "\n".join([
        "# 固定探索性盲听片段偏好基准",
        "",
        "## 结果",
        "",
        f"基线覆盖 {summary['baseline_feedback_songs']} 首反馈歌曲，其中 {summary['coverage_exclusions'].get('no_strict_preferences', 0)} 首无严格偏好；"
        f"比较在同一批 **{summary['songs']} 首**可评歌曲上完成，共 {summary['observations']} 个观测、"
        f"{summary['strict_directed_preference_pairs']} 个严格有向偏好对。",
        "无序并列内部不构造比较；没有严格偏好的歌曲不进入一致率。模型分数相等按半分计。",
        "",
        "| 方法 | 按歌曲平权成对一致率 |",
        "| --- | ---: |",
        f"| Pairwise L2 logistic LOSO | {model:.4%} |",
        f"| 冻结 RelativeDiff 基线 | {baseline:.4%} |",
        "",
        f"配对差值（新模型−基线）：**{diff:+.4%}**；按歌曲配对 bootstrap 95% 区间 "
        f"[{low:+.4%}, {high:+.4%}]。新模型逐歌胜／平／负："
        f"{summary['pairwise_wins']}／{summary['exact_ties']}／{summary['pairwise_losses']}。",
        "该区间包含零；本次探索性样本不足以确认新模型优于基线。",
        "",
        "## 固定协议",
        "",
        "使用预先存在的 MS-CLAP 2023 音频塔对真实收到片段重新编码，并沿用盲听反馈的实际文件映射及覆盖项。"
        "每个片段向量作单位 L2 归一化；从严格偏好构造分差及其反向样本，训练无截距、L2 正则、C=1 的逻辑回归。"
        "每个训练源歌曲的所有增强样本权重和为 1；按源歌曲留一法评估，不调参。",
        "与既有固定 RelativeDiff 使用完全相同的歌曲、片段、严格偏好对和逐歌聚合。该扩散检查点固定，"
        "但分数是在反馈后回顾性复算，不是试听前冻结的预测。",
        "差值区间以源歌曲为单位有放回抽样 10,000 次，seed=2026；不把成对比较当作独立样本。",
        "",
        "## 音频重复检查与解释边界",
        "",
        duplicate_note,
        f"跨组完全重复的解码音频指纹：{duplicate['duplicate_decoded_audio_fingerprints_across_groups']}；"
        f"涉及的源歌曲对：{duplicate['source_song_pairs_with_shared_identical_clip']}。",
        "指纹要求相同的 44.1 kHz 单声道 float32 解码样本，不比较文件名或容器元数据；"
        "本项只报告精确相同，不代表近重复检查。",
        "这是同曲片段相对偏好的一次探索性测试，不代表新歌推荐收益或喜欢概率。"
        "若发现跨组重复，留一源歌曲并不能消除该音频重叠，结果需结合此标记解读。",
        "",
        "匿名数值输入留存在本机 `F:/CloudMusic/genre_model/outputs/blind_loso_numeric_private.npz`；"
        "不纳入公开仓库。",
        "",
    ])


def run(private_root, baseline_path, numeric_path, report_path, project_root):
    for directory in (project_root, project_root / "genre_model"):
        sys.path.insert(0, str(directory))
    from msclap_audio import AudioEmbedder

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    encoder = AudioEmbedder()
    inputs, duplicates, skipped, baseline = _load_rows(private_root, baseline_path, encoder)
    summary, _, _, _ = compute_result(inputs, duplicates, skipped, baseline)
    save_numeric(numeric_path, inputs)
    Path(report_path).write_text(public_report(summary), encoding="utf-8")
    return summary


def main(argv=None):
    parser = PublicParser(description="Run a fixed aggregate-only blind pairwise benchmark.")
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--private-root", required=True, type=Path)
    parser.add_argument("--baseline-report", required=True, type=Path)
    parser.add_argument("--numeric-output", required=True, type=Path)
    parser.add_argument("--report-output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        with open(os.devnull, "w", encoding="utf-8") as silent, \
                redirect_stdout(silent), redirect_stderr(silent), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            private_root = args.private_root.resolve()
            baseline_path = args.baseline_report.resolve()
            if not private_root.is_dir() or not baseline_path.is_relative_to(private_root):
                raise Invalid("baseline report must be inside the private root")
            summary = run(private_root, baseline_path, args.numeric_output,
                          args.report_output, args.project_root.resolve())
        print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception:
        print("error: blind pairwise evaluation failed; private details suppressed", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
