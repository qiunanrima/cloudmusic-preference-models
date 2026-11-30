"""Exact frozen clean-input overlap; real-data output contains aggregates only."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score


DIM = 1024
EXPECTED_ROWS, EXPECTED_POSITIVES = 1846, 15


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def matrix(values, dimension=DIM):
    values = np.asarray(values)
    if (values.ndim != 2 or values.shape[1] != dimension
            or values.dtype.kind != "f" or values.dtype.itemsize != 4
            or not np.isfinite(values).all()):
        raise ValueError("Expected a finite float32 input matrix")
    return values


def row_bytes(values):
    """Canonical bytes, retaining signed zero and every float32 bit."""
    values = np.asarray(matrix(values), dtype="<f4", order="C")
    return [row.tobytes(order="C") for row in values]


def fingerprint(keys):
    """Only whole-cohort fingerprints leave memory; no per-row hashes."""
    return {
        "rows": len(keys), "unique_inputs": len(set(keys)),
        "ordered_sha256": hashlib.sha256(b"".join(keys)).hexdigest(),
        "multiset_sha256": hashlib.sha256(b"".join(sorted(keys))).hexdigest(),
    }


def standardize(values, mean, std):
    values = matrix(values)
    mean, std = np.asarray(mean), np.asarray(std)
    for stat in (mean, std):
        if (stat.shape != (DIM,) or stat.dtype.kind != "f" or stat.dtype.itemsize != 4
                or not np.isfinite(stat).all()):
            raise ValueError("Invalid shared float32 features")
    if np.any(std <= 0):
        raise ValueError("Nonpositive feature scale")
    # Same expression and cast as both training entry points; no refitting.
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        return matrix(((values - mean) / std).astype(np.float32))


def unique_names(names):
    names = list(names)
    if (any(not isinstance(n, (str, np.str_)) or not n or n in (".", "..")
            or "/" in n or "\\" in n for n in names) or len(set(names)) != len(names)):
        raise ValueError("Invalid or ambiguous membership keys")
    return names


def partitions(split, names):
    result, seen = {}, set()
    for name in names:
        if not isinstance(split.get(name), list) or not split[name]:
            raise ValueError("Missing frozen split")
        result[name] = unique_names(split[name])
        if seen.intersection(result[name]):
            raise ValueError("Overlapping frozen partitions")
        seen.update(result[name])
    return result


def select_members(names, values, members):
    names, members = unique_names(names), unique_names(members)
    values = matrix(values)
    if len(names) != len(values):
        raise ValueError("Source keys and rows disagree")
    index = {name: i for i, name in enumerate(names)}
    if not set(members) <= index.keys():
        raise ValueError("Incomplete frozen member coverage")
    return values[[index[name] for name in members]]


def verify_archive(candidates, expected):
    if (not isinstance(expected, str) or len(expected) != 64
            or any(c not in "0123456789abcdef" for c in expected.lower())):
        raise ValueError("Missing recorded archive SHA-256")
    checked = 0
    for path in dict.fromkeys(Path(p).expanduser() for p in candidates):
        if path.is_file():
            checked += 1
            actual = file_sha256(path)
            if actual == expected.lower():
                return path, {"status": "verified", "expected_sha256": expected.lower(),
                              "actual_sha256": actual, "files_checked": checked}
    raise ValueError("No actual archive matches the recorded SHA-256")


def cohort_metrics(labels, scores, keep):
    selected = labels[keep]
    return {"rows": int(keep.sum()), "new_like": int(selected.sum()),
            "unmarked": int((~selected).sum()),
            "original_center_auc": (float(roc_auc_score(selected, scores[keep]))
                                    if scores is not None and np.unique(selected).size == 2
                                    else None)}


def compare_inputs(query, personal, background, labels, scores=None):
    """Match actual bytes, not keys, names, similarities, or just row hashes."""
    query, personal, background = map(row_bytes, (query, personal, background))
    labels = np.asarray(labels)
    if labels.shape != (len(query),) or labels.dtype.kind != "b":
        raise ValueError("Invalid candidate labels")
    if scores is not None:
        scores = np.asarray(scores)
        if scores.shape != labels.shape or not np.isfinite(scores).all():
            raise ValueError("Invalid original central scores")
    masks = {}
    for name, reference in (("personal_train", personal), ("background_train", background)):
        reference = set(reference)
        masks[name] = np.array([key in reference for key in query], dtype=bool)
    masks["union"] = masks["personal_train"] | masks["background_train"]
    masks["both"] = masks["personal_train"] & masks["background_train"]
    results = {}
    for name, mask in masks.items():
        results[name] = {
            "matched_candidate_rows": int(mask.sum()),
            "matched_unique_inputs": len({key for key, hit in zip(query, mask) if hit}),
            "removed_new_like": int(labels[mask].sum()),
            "removed_unmarked": int((~labels[mask]).sum()),
            "after_removal": cohort_metrics(labels, scores, ~mask),
        }
    return {"fingerprints": {"candidates": fingerprint(query),
                             "personal_train": fingerprint(personal),
                             "background_train": fingerprint(background)},
            "before_removal": cohort_metrics(labels, scores, np.ones(len(query), dtype=bool)),
            "removals": results}


def historical_controls(names, labels, old_names, old_labels, archive_names, archive_raw):
    """check_outside_archive_protocol control route, from the verified archive."""
    old_names = np.asarray(unique_names(old_names))
    old_labels = np.asarray(old_labels)
    if old_labels.shape != old_names.shape or old_labels.dtype.kind != "b":
        raise ValueError("Invalid historical labels")
    controls = set(old_names[~old_labels])
    if not set(names[~labels]) <= controls or set(names[labels]) & set(old_names):
        raise ValueError("Historical control coverage disagrees with the protocol")
    # read_vectors has already applied unit_rows. october_inputs applies no more.
    return select_members(archive_names, archive_raw, names[~labels])


def audit_stages(query, personal, background, mean, std, labels, scores=None):
    return {
        "pre_standard": compare_inputs(query, personal, background, labels, scores),
        "standardized_clean_float32": compare_inputs(
            standardize(query, mean, std), standardize(personal, mean, std),
            standardize(background, mean, std), labels, scores),
    }


def run_audit(vector_archive=None):
    # Real-data dependencies stay outside the synthetic path. No encoder/network run.
    import joblib
    from compare_diffusion_errors import november_inputs
    from export_128k_comparison import DIRS, OUT
    from msclap_audio import DIM as configured_dim, PREPROCESS_ID
    from msclap_audio import default_vector_cache, read_vectors, unit_rows
    from preference_knn import PreferenceModel

    if configured_dim != DIM:
        raise ValueError("Unexpected embedding dimension")
    personal_dir = DIRS["conditional_diffusion"].expanduser().resolve()
    background_dir = DIRS["diffusion_background"].expanduser().resolve()
    pm, bm = (read_json(directory / "metrics.json")
              for directory in (personal_dir, background_dir))
    ps, bs = (read_json(directory / "split.json")
              for directory in (personal_dir, background_dir))
    pp = partitions(ps, ("train", "validation", "test"))
    bp = partitions(bs, ("background_train", "background_validation", "background_test"))
    if (set().union(*map(set, pp.values())) & set().union(*map(set, bp.values()))
            or any(Path(record["personal_model"]).expanduser().resolve() != personal_dir
                   for record in (bs, bm))):
        raise ValueError("Background and personal provenance disagree")
    if any(m.get("preprocess_id") != PREPROCESS_ID for m in (pm, bm)):
        raise ValueError("Incompatible preprocessing")
    if pm.get("input_dimension", DIM) != DIM:
        raise ValueError("Incompatible personal input dimension")
    for key in pp:
        if pm.get(key + "_favorites") != len(pp[key]):
            raise ValueError("Personal split and metrics disagree")
    for key in bp:
        if bm.get(key) != len(bp[key]):
            raise ValueError("Background split and metrics disagree")
    knn_dir = Path(pm["knn_model_dir"]).expanduser().resolve()
    knn = PreferenceModel(knn_dir)
    knn_names = unique_names([row["文件"] for row in knn.rows])
    if set(knn_names) != set().union(*map(set, pp.values())):
        raise ValueError("KNN source does not cover the frozen personal split")
    features = joblib.load(personal_dir / "features.joblib")
    mean, std = features["mean"], features["std"]
    # Reproduce train_conditional_diffusion, including its extra unit_rows call.
    personal = select_members(knn_names, unit_rows(matrix(knn.vectors)), pp["train"])

    # The original background metrics record a cache path, but no hash. The frozen
    # KNN config is the existing recorded cache-hash anchor (same as the KNN audit).
    own_hash = bm.get("vector_cache_sha256")
    expected = own_hash if own_hash is not None else knn.config.get("cache_sha256")
    candidates = ([vector_archive] if vector_archive else [
        *[m["vector_cache"] for m in (bm, pm) if m.get("vector_cache")],
        default_vector_cache(), *sorted((OUT.parent / "cache").glob("library_msclap*.npz")),
    ])
    archive, identity = verify_archive(candidates, expected)
    identity["hash_anchor"] = ("background metrics.vector_cache_sha256" if own_hash is not None
                               else "frozen KNN config.cache_sha256")
    identity["background_training_hash_recorded"] = own_hash is not None
    paths, raw = read_vectors(archive)
    if file_sha256(archive) != identity["actual_sha256"]:
        raise ValueError("Archive changed while being read")
    archive_names = unique_names([Path(path).name for path in paths])
    raw = matrix(raw)  # read_vectors returns unit_rows(stored vectors), despite 'raw'.
    if len(raw) != len(archive_names):
        raise ValueError("Archive keys and input rows disagree")
    # Reproduce evaluate_diffusion_background: unit_rows(raw), then shared features.
    background = select_members(archive_names, unit_rows(raw), bp["background_train"])
    for members in (*pp.values(), *bp.values()):
        select_members(archive_names, raw, members)  # Full partition coverage, no guessing.

    names, labels, centers, original = november_inputs()
    names, labels = np.asarray(unique_names(names)), np.asarray(labels)
    centers = matrix(centers)  # Deliberately NO extra unit_rows on November inputs.
    if (len(names) != EXPECTED_ROWS or len(centers) != len(names)
            or labels.shape != names.shape or labels.dtype.kind != "b"
            or int(labels.sum()) != EXPECTED_POSITIVES):
        raise ValueError("November candidate coverage is incomplete")
    with np.load(OUT / "october_holdout_timestep_20261130.npz", allow_pickle=False) as old:
        old_names, old_labels = old["files"].copy(), old["favorite"].copy()
    if (old_names.tolist() != pp["test"] + bp["background_test"]
            or not np.array_equal(old_labels, np.isin(old_names, pp["test"]))):
        raise ValueError("Historical held-out identity disagrees with frozen splits")
    controls = historical_controls(names, labels, old_names, old_labels, archive_names, raw)
    artifacts = {f"{role}_{name}": file_sha256(directory / name)
                 for role, directory, filenames in (
                     ("personal", personal_dir, ("split.json", "metrics.json", "features.joblib")),
                     ("background", background_dir, ("split.json", "metrics.json")),
                     ("knn", knn_dir, ("config.json", "model.npz"))) for name in filenames}
    artifacts["november_csv"] = file_sha256(OUT / "outside_likes_full_20261130.csv")
    artifacts["october_holdout"] = file_sha256(OUT / "october_holdout_timestep_20261130.npz")
    return {
        "audit": "central-input exact duplicate audit; aggregate only",
        "canonical": "C-order little-endian float32; full 1024-D row bytes",
        "archive_identity": identity, "artifact_sha256": artifacts,
        "coverage": {"personal_train_requested": len(pp["train"]),
                     "personal_train_loaded": len(personal),
                     "background_train_requested": len(bp["background_train"]),
                     "background_train_loaded": len(background),
                     "archive_rows": len(raw), "november_centers_loaded": len(centers),
                     "historical_controls_requested": EXPECTED_ROWS - EXPECTED_POSITIVES,
                     "historical_controls_loaded": len(controls)},
        "november_actual_centers": audit_stages(
            centers, personal, background, mean, std, labels, original),
        "historical_archive_protocol": {
            "controls": audit_stages(controls, personal, background, mean, std,
                                      np.zeros(len(controls), dtype=bool)),
            "separately_reencoded_positives": {
                "expected_rows": EXPECTED_POSITIVES, "persisted_rows": 0,
                "status": "not persisted; unavailable; not substituted"},
            "full_protocol_auc": None,
            "auc_reason": "15 reencoded positive inputs and their per-row scores were not persisted",
        },
        "limits": [
            "No extra unit_rows on actual November centers or historical control inputs.",
            "Pre-standard means the representation after the training entry point's unit_rows.",
            "Standardized is float32 clean before diffusion noise; conditions/noise are not audited.",
            "Original November mse_center is background minus personal; higher ranks first.",
            "Removal AUC reuses original November central scores; no scoring or retraining.",
            "Historical controls are separate inputs; November scores/centers cannot replace missing positives.",
            "A KNN cache hash verifies archive identity, not independently the background training read; "
            "without a background-recorded hash that historical link remains conditional.",
            "Zero exact overlap does not exclude near duplicates or other leakage; unmarked is not dislike.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="synthetic tests only; no local artifacts")
    parser.add_argument("--vector-archive", type=Path, help="actual archive; recorded SHA-256 must match")
    parser.add_argument("--output", type=Path, help="new aggregate JSON file; refuses to overwrite")
    args = parser.parse_args(argv)
    if args.self_test:
        import unittest
        suite = unittest.defaultTestLoader.loadTestsFromName("test_audit_train_center_overlap")
        return 0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1
    try:
        if args.output and args.output.exists():
            raise ValueError("Output already exists")
        # Keep imported loaders' diagnostics and exception details out of public output.
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            report = run_audit(args.vector_archive)
        text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(text + "\n")
        print(text)
    except Exception:
        print("审计未完成：输入、归档指纹、成员覆盖、依赖或新输出路径校验失败；未输出私有明细。", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
