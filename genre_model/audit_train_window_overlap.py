"""Audit exact full-window overlap with frozen diffusion training memberships.

The real-data path emits aggregate counts and ranking metrics only.  The
synthetic self-test does not import or inspect any local data/model artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


HERE = Path(__file__).resolve().parent
WINDOW_SHAPE = (15, 1024)
EXPECTED_CANDIDATES = 1846
TOP_K = 50


def canonical_window_bytes(windows: np.ndarray) -> bytes:
    """Return C-ordered little-endian float32 bytes for the complete 15x1024 input."""
    values = np.asarray(windows)
    if values.shape != WINDOW_SHAPE or values.dtype.kind not in "fiu":
        raise ValueError("Expected one real numeric 15x1024 input")
    if not np.isfinite(values).all():
        raise ValueError("Window input contains non-finite values")
    with np.errstate(over="ignore", invalid="ignore"):
        canonical = np.asarray(values, dtype=np.dtype("<f4"), order="C")
    if not np.isfinite(canonical).all():
        raise ValueError("Window input cannot be represented as finite float32")
    return canonical.tobytes(order="C")


def input_digest(windows: np.ndarray) -> str:
    """SHA-256 of the canonical ordered bytes; filenames are never involved."""
    return hashlib.sha256(canonical_window_bytes(windows)).hexdigest()


def collect_member_digests(names, matcher):
    """Hash cache rows yielded by matched_windows and return aggregate coverage."""
    names = list(names)
    visited = set()
    digests = []
    for index, windows in matcher(names):
        if (not isinstance(index, (int, np.integer)) or isinstance(index, (bool, np.bool_))
                or index < 0 or index >= len(names) or index in visited):
            raise ValueError("Cache matcher returned an invalid or repeated member index")
        visited.add(int(index))
        digests.append(input_digest(windows))
    unique = len(set(digests))
    return {
        "requested_members": len(names),
        "cached_members": len(visited),
        "missing_members": len(names) - len(visited),
        "unique_cached_inputs": unique,
        "repeated_cached_input_rows": len(digests) - unique,
        "digests": digests,
    }


def exact_overlap_mask(candidate_digests, member_digests):
    """Mark every candidate row whose complete canonical input digest is a member."""
    reference = set(member_digests)
    return np.fromiter((value in reference for value in candidate_digests),
                       dtype=bool, count=len(candidate_digests))


def _validate_parts(split, part_names):
    parts = {}
    for key in part_names:
        values = split.get(key)
        if (not isinstance(values, list)
                or any(not isinstance(value, str) or not value or Path(value).name != value
                       for value in values)
                or len(values) != len(set(values))):
            raise ValueError("Invalid split membership")
        parts[key] = set(values)
    keys = list(parts)
    for left_idx, left in enumerate(keys):
        for right in keys[left_idx + 1:]:
            if parts[left] & parts[right]:
                raise ValueError("Split partitions overlap")
    return parts


def ranking_summary(names, labels, full15_scores, keep):
    """Return aggregate AUC and deterministic full15 top-50 hit count."""
    names = np.asarray(names)
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(full15_scores)
    keep = np.asarray(keep, dtype=bool)
    if (names.ndim != 1 or labels.shape != names.shape or keep.shape != names.shape
            or scores.shape != names.shape or not np.isfinite(scores).all()):
        raise ValueError("Invalid ranking metric inputs")
    selected_names, selected_labels, selected_scores = names[keep], labels[keep], scores[keep]
    count = len(selected_names)
    auc = (float(roc_auc_score(selected_labels, selected_scores))
           if np.unique(selected_labels).size == 2 else None)
    top50_hits = None
    if count >= TOP_K:
        order = np.lexsort((selected_names, -selected_scores))
        top50_hits = int(selected_labels[order[:TOP_K]].sum())
    return {
        "candidate_rows": count,
        "new_like_rows": int(selected_labels.sum()),
        "unmarked_rows": int((~selected_labels).sum()),
        "full15_diffusion_auc_vs_unmarked": auc,
        "full15_diffusion_top50_new_like_hits": top50_hits,
    }


def _synthetic_matcher(rows):
    def match(_names):
        yield from rows
    return match


def synthetic_checks():
    """Check canonicalization, order sensitivity, name independence, and filtering."""
    rng = np.random.default_rng(20261201)
    count = 80
    windows = rng.standard_normal((count, *WINDOW_SHAPE), dtype=np.float32)
    # Two distinct candidate rows deliberately carry identical full-window inputs.
    windows[7] = windows[6]
    labels = np.arange(count) < 40
    names = np.array([f"synthetic-candidate-{i:03d}.audio" for i in range(count)])
    score = np.arange(count, 0, -1, dtype=np.float32)

    native = windows[6]
    big_endian = native.astype(">f4")
    assert canonical_window_bytes(native) == canonical_window_bytes(big_endian)
    assert input_digest(native) == input_digest(big_endian)
    assert input_digest(native[::-1].copy()) != input_digest(native)
    changed = native.copy()
    changed[14, 1023] = np.nextafter(changed[14, 1023], np.float32(np.inf))
    assert input_digest(changed) != input_digest(native)

    # Membership labels are intentionally unrelated to candidate labels/names.
    unrelated_member_names = ["unrelated-training-name-a", "unrelated-training-name-b",
                              "unrelated-training-name-c"]
    source_rows = [(0, windows[1]), (1, windows[6]), (2, windows[70])]
    source = collect_member_digests(unrelated_member_names, _synthetic_matcher(source_rows))
    candidate_digests = [input_digest(row) for row in windows]
    matched = exact_overlap_mask(candidate_digests, source["digests"])
    np.testing.assert_array_equal(np.flatnonzero(matched), [1, 6, 7, 70])
    assert source["cached_members"] == 3 and source["missing_members"] == 0
    assert source["unique_cached_inputs"] == 3 and source["repeated_cached_input_rows"] == 0

    before = ranking_summary(names, labels, score, np.ones(count, dtype=bool))
    after = ranking_summary(names, labels, score, ~matched)
    assert before["candidate_rows"] == 80 and before["full15_diffusion_top50_new_like_hits"] == 40
    assert after["candidate_rows"] == 76 and after["full15_diffusion_top50_new_like_hits"] == 37
    np.testing.assert_allclose(before["full15_diffusion_auc_vs_unmarked"],
                               roc_auc_score(labels, score), rtol=0, atol=0)
    np.testing.assert_allclose(after["full15_diffusion_auc_vs_unmarked"],
                               roc_auc_score(labels[~matched], score[~matched]), rtol=0, atol=0)
    assert not exact_overlap_mask(candidate_digests, [input_digest(rng.standard_normal(
        WINDOW_SHAPE, dtype=np.float32))]).any()

    # Coverage and malformed inputs fail closed; no candidate names enter matching.
    try:
        input_digest(np.zeros((15, 1023), dtype=np.float32))
    except ValueError:
        pass
    else:
        raise AssertionError("Malformed synthetic shape was accepted")
    try:
        collect_member_digests(["one"], _synthetic_matcher([(0, windows[0]), (0, windows[1])]))
    except ValueError:
        pass
    else:
        raise AssertionError("Repeated synthetic cache index was accepted")
    assert "synthetic-candidate" not in json.dumps({"before": before, "after": after})
    return {"synthetic_checks": "passed"}


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _validate_training_artifacts(personal_dir, preprocess_id, expected_dimension):
    """Validate frozen split, metrics, model features, and KNN source membership."""
    import joblib
    import torch

    from preference_knn import PreferenceModel

    split = _load_json(personal_dir / "split.json")
    metrics = _load_json(personal_dir / "metrics.json")
    parts = _validate_parts(split, ("train", "validation", "test"))
    if (metrics.get("input_dimension", expected_dimension) != expected_dimension
            or metrics.get("train_favorites") != len(parts["train"])
            or metrics.get("validation_favorites") != len(parts["validation"])
            or metrics.get("test_favorites") != len(parts["test"])
            or metrics.get("preprocess_id") != preprocess_id):
        raise ValueError("Personal training metadata disagrees with the split or encoder")

    checkpoint = torch.load(personal_dir / "model.pt", map_location="cpu", weights_only=True)
    features = joblib.load(personal_dir / "features.joblib")
    mean, std = np.asarray(features["mean"]), np.asarray(features["std"])
    if (checkpoint.get("preprocess_id") != preprocess_id
            or not isinstance(checkpoint.get("steps"), int)
            or checkpoint["steps"] <= 0
            or mean.shape != (expected_dimension,) or std.shape != (expected_dimension,)
            or not np.isfinite(mean).all() or not np.isfinite(std).all()
            or np.any(std <= 0)):
        raise ValueError("Personal model or feature transform provenance is invalid")

    knn_dir = Path(metrics["knn_model_dir"]).expanduser().resolve()
    knn = PreferenceModel(knn_dir)
    knn_names = [row["文件"] for row in knn.rows]
    all_members = set().union(*parts.values())
    if (len(knn_names) != len(set(knn_names)) or set(knn_names) != all_members
            or knn.vectors.shape != (len(knn_names), expected_dimension)):
        raise ValueError("Personal split does not match its frozen central-vector source")
    return parts, metrics, checkpoint, knn


def _optional_background(background_dir, personal_dir, personal_parts, personal_steps,
                          preprocess_id):
    """Validate and return background train membership separately when present."""
    split_path = background_dir / "split.json"
    if not split_path.is_file():
        return None

    import torch

    split = _load_json(split_path)
    metrics = _load_json(background_dir / "metrics.json")
    parts = _validate_parts(split, ("background_train", "background_validation", "background_test"))
    if Path(split.get("personal_model", "")).expanduser().resolve() != personal_dir.resolve():
        raise ValueError("Background model does not reference the audited personal model")
    if (metrics.get("background_train") != len(parts["background_train"])
            or metrics.get("preprocess_id") != preprocess_id):
        raise ValueError("Background training metadata disagrees with its split or encoder")
    checkpoint = torch.load(background_dir / "model.pt", map_location="cpu", weights_only=True)
    if checkpoint.get("steps") != personal_steps:
        raise ValueError("Background and personal diffusion schedules differ")
    all_personal = set().union(*personal_parts.values())
    all_background = set().union(*parts.values())
    if all_personal & all_background:
        raise ValueError("Background membership overlaps known personal membership")
    return parts


def _member_cache_report(names, matcher):
    report = collect_member_digests(names, matcher)
    digests = report.pop("digests")
    report["cache_coverage_fraction"] = (
        report["cached_members"] / report["requested_members"]
        if report["requested_members"] else 1.0)
    return report, digests


def run_audit():
    """Load local artifacts, validate provenance, and return aggregate-only results."""
    from check_discovery_window_cohesion import outside_windows
    from check_holdout_cache_transfer import matched_windows
    from export_128k_comparison import DIRS, OUT
    from msclap_audio import DIM, PREPROCESS_ID
    from msclap_audio import default_vector_cache, read_vectors

    if DIM != WINDOW_SHAPE[1]:
        raise ValueError("Configured central embedding dimension is not 1024")
    personal_dir = DIRS["conditional_diffusion"].resolve()
    personal_parts, _personal_metrics, personal_checkpoint, _knn = _validate_training_artifacts(
        personal_dir, PREPROCESS_ID, DIM)

    paths, _central_vectors = read_vectors(default_vector_cache())
    library_names = [Path(path).name for path in paths]
    if len(library_names) != len(set(library_names)):
        raise ValueError("Central vector cache has repeated member keys")
    library_members = set(library_names)
    all_personal = set().union(*personal_parts.values())
    if not all_personal.issubset(library_members):
        raise ValueError("Personal split is not fully represented in the central vector cache")

    background_dir = DIRS["diffusion_background"].resolve()
    background_parts = _optional_background(
        background_dir, personal_dir, personal_parts,
        personal_checkpoint["steps"], PREPROCESS_ID)
    if background_parts is not None:
        all_background = set().union(*background_parts.values())
        if not all_background.issubset(library_members):
            raise ValueError("Background split is not fully represented in the central vector cache")

    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz", allow_pickle=False) as archive:
        names, labels, diffusion = (archive[key].copy()
                                    for key in ("files", "new_like", "diffusion"))
    if (names.shape != (EXPECTED_CANDIDATES,) or names.dtype.kind != "U"
            or labels.shape != (EXPECTED_CANDIDATES,)
            or not np.isin(labels, (False, True, 0, 1)).all()
            or diffusion.shape != (EXPECTED_CANDIDATES, 15)
            or not np.isfinite(diffusion).all()):
        raise ValueError("November candidate archive failed identity, size, or score checks")
    labels = labels.astype(bool, copy=False)
    if np.unique(labels).size != 2:
        raise ValueError("November candidate archive needs both new-like and unmarked rows")

    candidate_digests = []
    candidate_count = 0
    for windows in outside_windows(names, labels):
        candidate_digests.append(input_digest(windows))
        candidate_count += 1
    if candidate_count != EXPECTED_CANDIDATES:
        raise ValueError("November outside-window cache coverage is incomplete")

    personal_cache, personal_digests = _member_cache_report(
        sorted(personal_parts["train"]), matched_windows)
    personal_mask = exact_overlap_mask(candidate_digests, personal_digests)
    background_cache = None
    background_mask = np.zeros(EXPECTED_CANDIDATES, dtype=bool)
    if background_parts is not None:
        background_cache, background_digests = _member_cache_report(
            sorted(background_parts["background_train"]), matched_windows)
        background_mask = exact_overlap_mask(candidate_digests, background_digests)

    both = personal_mask & background_mask
    union = personal_mask | background_mask
    full15 = diffusion.mean(axis=1)
    all_rows = np.ones(EXPECTED_CANDIDATES, dtype=bool)
    results = {
        "before_exclusion": ranking_summary(names, labels, full15, all_rows),
        "after_personal_train_exclusion": ranking_summary(names, labels, full15, ~personal_mask),
        "after_all_available_train_exclusion": ranking_summary(names, labels, full15, ~union),
    }
    if background_parts is not None:
        results["after_background_train_exclusion"] = ranking_summary(
            names, labels, full15, ~background_mask)

    return {
        "audit": "exact complete-window digest overlap; aggregate output only",
        "candidate_archive_rows": EXPECTED_CANDIDATES,
        "candidate_window_cache_rows_validated": candidate_count,
        "candidate_window_shape": list(WINDOW_SHAPE),
        "candidate_labels": "new_like positives versus unmarked rows; unmarked is not confirmed dislike",
        "personal_training_provenance": {
            "status": "validated",
            "train_members": len(personal_parts["train"]),
            "source": "DIRS['conditional_diffusion']/split.json train",
            "later_window_cache_coverage": personal_cache,
            "candidate_rows_matching_personal_train": int(personal_mask.sum()),
        },
        "background_training_provenance": ({
            "status": "validated separately",
            "train_members": len(background_parts["background_train"]),
            "source": "DIRS['diffusion_background']/split.json background_train",
            "later_window_cache_coverage": background_cache,
            "candidate_rows_matching_background_train": int(background_mask.sum()),
        } if background_parts is not None else {"status": "not available; not merged with personal training"}),
        "match_counts": {
            "personal_train_candidate_rows": int(personal_mask.sum()),
            "background_train_candidate_rows": int(background_mask.sum()),
            "rows_matching_both_sources": int(both.sum()),
            "rows_removed_by_union": int(union.sum()),
        },
        "ranking_results": results,
        "comparison": {
            "score": "mean of the archived 15 diffusion window scores",
            "ranking": "score descending; filename ascending only for score ties",
            "auc": "new_like versus unmarked; not like-versus-dislike accuracy",
            "top50": "new_like rows among the first 50; null when fewer than 50 rows remain",
            "matching": "SHA-256 over complete C-ordered canonical little-endian float32 (15, 1024) bytes",
        },
        "interpretation": (
            "The frozen personal diffusion model was trained on central 1024-D vectors. "
            "It does not provide contemporaneous fifteen-window training inputs. "
            "This audit compares later cached fifteen-window representations for named training members; "
            "it is not an exact reconstruction of the model's historical training tensors."
        ),
        "limits": [
            "A no-match result applies only to training members whose later window caches were available.",
            "Even complete cache coverage cannot establish same-period fifteen-window training overlap: the frozen model used central vectors.",
            "The November unmarked pool may contain liked songs; its AUC is a retrieval proxy, not dislike accuracy.",
        ],
    }


def render_report(report):
    """Render an aggregate-only Chinese Markdown report."""
    personal = report["personal_training_provenance"]
    background = report["background_training_provenance"]
    counts = report["match_counts"]
    lines = [
        "# 冻结扩散训练成员与十一月十五窗输入的精确重合审计",
        "",
        "## 结果",
        "",
        f"- 十一月候选：{report['candidate_archive_rows']} 首；通过完整十五窗缓存校验：{report['candidate_window_cache_rows_validated']} 首。",
        f"- 个人扩散训练成员：{personal['train_members']} 首；后续十五窗缓存覆盖 {personal['later_window_cache_coverage']['cached_members']}/{personal['later_window_cache_coverage']['requested_members']}。",
        f"- 个人训练输入与候选重合：{counts['personal_train_candidate_rows']} 行。",
        f"- 背景扩散训练来源：{background['status']}。",
    ]
    if background["status"] == "validated separately":
        lines.append(
            f"- 背景训练成员：{background['train_members']} 首；后续十五窗缓存覆盖 "
            f"{background['later_window_cache_coverage']['cached_members']}/"
            f"{background['later_window_cache_coverage']['requested_members']}；"
            f"背景训练重合 {counts['background_train_candidate_rows']} 行。"
        )
    lines += [
        f"- 同时与个人、背景训练重合：{counts['rows_matching_both_sources']} 行；按可用训练来源合并排除：{counts['rows_removed_by_union']} 行。",
        "",
        "| 候选口径 | 候选数 | new_like | unmarked | Full15 扩散 AUC | Top-50 new_like 命中 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "before_exclusion": "排除前",
        "after_personal_train_exclusion": "仅排除个人训练重合",
        "after_background_train_exclusion": "仅排除背景训练重合",
        "after_all_available_train_exclusion": "排除所有可用训练重合",
    }
    for key in ("before_exclusion", "after_personal_train_exclusion",
                "after_background_train_exclusion", "after_all_available_train_exclusion"):
        if key not in report["ranking_results"]:
            continue
        row = report["ranking_results"][key]
        auc = "不可计算" if row["full15_diffusion_auc_vs_unmarked"] is None else f"{row['full15_diffusion_auc_vs_unmarked']:.6f}"
        hits = "候选不足 50 首" if row["full15_diffusion_top50_new_like_hits"] is None else str(row["full15_diffusion_top50_new_like_hits"])
        lines.append(f"| {labels[key]} | {row['candidate_rows']} | {row['new_like_rows']} | {row['unmarked_rows']} | {auc} | {hits} |")
    lines += [
        "",
        "## 方法与边界",
        "",
        "按 `DIRS['conditional_diffusion']/split.json` 的 `train` 成员读取后续缓存，使用 `matched_windows` 匹配；如背景模型及其划分可用，则独立审计 `DIRS['diffusion_background']/split.json` 的 `background_train`，不与个人训练成员混算。候选来自 1846 行十一月 `outside_ar_diffusion_full_20261130.npz`；通过 `outside_windows` 读取对应十五窗。每行以完整 `(15,1024)` 数组转换为 C 顺序 little-endian float32，再对字节计算 SHA-256。匹配及排除只依据该摘要，不依据文件名；文件名只用于评分完全相同时的排序规则。",
        "",
        "冻结的个人条件扩散实际使用中央 1024 维向量训练，并未保存同一时期的十五窗训练输入。这里比对的是训练成员后来缓存的十五窗表示，不能将它解释为历史训练张量的精确复原。没有命中也只表示已覆盖缓存的后续十五窗未与候选完整字节相同；覆盖不足时不能外推到缺失成员。",
        "",
        "AUC 将 `new_like` 与未标记候选比较；未标记不等于确认不喜欢。审计不输出文件名、原始向量或逐曲行。",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true",
                        help="run synthetic digest, coverage, and ranking checks only")
    parser.add_argument("--output", type=Path,
                        help="optional Markdown destination for aggregate-only real-data results")
    args = parser.parse_args(argv)
    if args.self_test:
        print(json.dumps(synthetic_checks(), ensure_ascii=False, allow_nan=False))
        return 0
    try:
        report = run_audit()
        text = render_report(report)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
        print(text)
    except Exception:
        parser.exit(1, "审计未完成：本地输入、来源校验、缓存覆盖或依赖检查失败；未输出原始数据。\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
