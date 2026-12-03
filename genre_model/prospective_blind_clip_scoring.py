"""Private freeze, score-only, and later feedback evaluation for blind ABC clips.

The freeze command reads only the anonymized numeric NPZ. Score inputs contain
only candidate/source IDs and unit clip vectors; feedback is accepted only by
the separate evaluation command after a prediction timestamp.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import warnings

import numpy as np
import sklearn

import benchmark_blind_pairwise_loso as benchmark


MODEL_SCHEMA = "prospective-blind-pairwise-model-v1"
PREDICTION_SCHEMA = "prospective-blind-abc-predictions-v1"
FEEDBACK_SCHEMA = "prospective-blind-abc-feedback-v1"
EVALUATION_SCHEMA = "prospective-blind-abc-feedback-evaluation-v1"
LABELS = ("A", "B", "C")
MODEL_CONFIG = {
    "model": "L2 logistic regression",
    "C": 1.0,
    "fit_intercept": False,
    "solver": "lbfgs",
    "max_iter": 1000,
    "pair_augmentation": "each directed preference and its sign-reversed pair",
    "training_weight": "each source song sums to 1 across all augmented pairs",
    "validation": "fit all eligible source songs; no held-out feedback is used",
    "tuning": "none",
    "threadpool_limit": 1,
}
IDENTITY_LIMITATION = (
    "The training NPZ has anonymous integer source groups but no source identity mapping. "
    "Exact unit-vector overlap with training clips and duplicate source IDs within this "
    "scoring batch are excluded. A different clip from a previously seen source cannot "
    "be identified from the available training artifact."
)


class Invalid(ValueError):
    """Validation failure with messages that never include private values."""


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def object_digest(value) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def parse_utc(value, label: str) -> datetime:
    if not isinstance(value, str):
        raise Invalid(f"invalid {label} timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise Invalid(f"invalid {label} timestamp") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise Invalid(f"invalid {label} timestamp")
    return parsed.astimezone(timezone.utc)


def _hash_array(digest, name: str, values, dtype: str) -> None:
    array = np.ascontiguousarray(values, dtype=dtype)
    digest.update(canonical_json({"name": name, "shape": list(array.shape), "dtype": dtype}))
    digest.update(b"\0")
    digest.update(array.tobytes(order="C"))


def training_digest(song_group, clip_vectors, pair_endpoints) -> str:
    digest = hashlib.sha256()
    digest.update(canonical_json({"schema": MODEL_SCHEMA, "model_config": MODEL_CONFIG}))
    digest.update(b"\0")
    _hash_array(digest, "song_group", song_group, "<i8")
    _hash_array(digest, "clip_unit_vectors", clip_vectors, "<f4")
    _hash_array(digest, "pair_endpoints", pair_endpoints, "<i8")
    return digest.hexdigest()


def _validate_training(song_group, clip_vectors, pair_endpoints):
    groups = np.asarray(song_group)
    clips = np.asarray(clip_vectors)
    pairs = np.asarray(pair_endpoints)
    n = len(groups)
    if (groups.shape != (n,) or groups.dtype.kind not in "iu" or n == 0
            or clips.ndim != 3 or clips.shape[:2] != (n, 3)
            or clips.dtype.kind not in "fiu" or not np.isfinite(clips).all()
            or pairs.ndim != 2 or pairs.shape[1] != 3 or pairs.dtype.kind not in "iu"
            or not len(pairs)):
        raise Invalid("invalid anonymized training arrays")
    if (pairs[:, 0].min() < 0 or pairs[:, 0].max() >= n
            or pairs[:, 1:].min() < 0 or pairs[:, 1:].max() > 2
            or (pairs[:, 1] == pairs[:, 2]).any()):
        raise Invalid("invalid directed preference pairs")
    clips = clips.astype(np.float32, copy=False)
    if not np.isfinite(clips).all() or not np.allclose(
            np.linalg.norm(clips, axis=2), 1., rtol=0., atol=1e-5):
        raise Invalid("training clip vectors must have unit L2 norm")
    groups = groups.astype(np.int64, copy=False)
    pairs = pairs.astype(np.int64, copy=False)
    unique_groups = np.unique(groups)
    counts = np.bincount(pairs[:, 0], minlength=n)
    if any(not counts[np.flatnonzero(groups == group)].sum() for group in unique_groups):
        raise Invalid("every source group must have a strict preference pair")
    return groups, clips, pairs


def load_training_archive(path: Path, require_benchmark_coverage: bool = True):
    try:
        with np.load(path, allow_pickle=False) as archive:
            groups, clips, pairs = _validate_training(
                archive["song_group"], archive["clip_unit_vectors"], archive["pair_endpoints"])
            baseline = np.asarray(archive["frozen_relative_diffusion_scores"])
    except Invalid:
        raise
    except Exception:
        raise Invalid("could not read the anonymized numeric archive") from None
    if (baseline.shape != (len(groups), 3) or baseline.dtype.kind not in "fiu"
            or not np.isfinite(baseline).all()):
        raise Invalid("invalid paired baseline scores in numeric archive")
    if require_benchmark_coverage and (
            len(groups) != 60 or len(np.unique(groups)) != 60 or len(pairs) != 132
            or clips.shape != (60, 3, 1024)):
        raise Invalid("numeric archive does not match the fixed 60-song benchmark coverage")
    return groups, clips, pairs


def _vector_fingerprint(vector) -> str:
    canonical = np.ascontiguousarray(vector, dtype="<f4")
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def fit_full_model(song_group, clip_vectors, pair_endpoints,
                   require_benchmark_coverage: bool = False) -> dict:
    groups, clips, pairs = _validate_training(song_group, clip_vectors, pair_endpoints)
    group_ids = np.unique(groups)
    if require_benchmark_coverage and (
            len(groups) != 60 or len(group_ids) != 60 or len(pairs) != 132
            or clips.shape != (60, 3, 1024)):
        raise Invalid("numeric archive does not match the fixed 60-song benchmark coverage")

    x, y, weights, pair_groups = benchmark.make_symmetric_training_data(
        groups, clips, pairs, heldout_group=None)
    for group in np.unique(pair_groups):
        group_mask = pair_groups == group
        if not np.isclose(weights[np.concatenate((group_mask, group_mask))].sum(), 1.):
            raise Invalid("training source-song weights do not sum to one")
    classifier = benchmark.LogisticRegression(
        C=1., fit_intercept=False, solver="lbfgs", max_iter=1000)
    with benchmark.threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        classifier.fit(x, y, sample_weight=weights)
    coefficient = np.asarray(classifier.coef_[0], dtype=np.float64)
    if coefficient.shape != (clips.shape[2],) or not np.isfinite(coefficient).all():
        raise Invalid("full-data logistic fit did not produce a finite coefficient")

    body = {
        "schema": MODEL_SCHEMA,
        "protocol": MODEL_CONFIG,
        "feature_dimension": int(clips.shape[2]),
        "training_coverage": {
            "observations": int(len(groups)),
            "source_groups": int(len(group_ids)),
            "strict_directed_preference_pairs": int(len(pairs)),
            "augmented_training_rows": int(len(y)),
        },
        "training_digest": training_digest(groups, clips, pairs),
        "training_clip_vector_fingerprints": sorted({
            _vector_fingerprint(row) for row in clips.reshape(-1, clips.shape[2])
        }),
        "coefficient": coefficient.tolist(),
        "software": {"scikit_learn": sklearn.__version__},
        "identity_limitation": IDENTITY_LIMITATION,
    }
    return {**body, "model_digest": object_digest(body)}


def fit_from_archive(path: Path, require_benchmark_coverage: bool = True) -> dict:
    groups, clips, pairs = load_training_archive(path, require_benchmark_coverage)
    return fit_full_model(groups, clips, pairs, require_benchmark_coverage)


def _validate_model(model: dict) -> dict:
    if not isinstance(model, dict) or model.get("schema") != MODEL_SCHEMA:
        raise Invalid("invalid frozen model")
    digest = model.get("model_digest")
    body = {key: value for key, value in model.items()
            if key not in ("model_digest", "created_at_utc")}
    if not isinstance(digest, str) or digest != object_digest(body):
        raise Invalid("frozen model digest mismatch")
    dimension = model.get("feature_dimension")
    coefficient = np.asarray(model.get("coefficient"), dtype=np.float64)
    fingerprints = model.get("training_clip_vector_fingerprints")
    if (not isinstance(dimension, int) or dimension < 1
            or coefficient.shape != (dimension,) or not np.isfinite(coefficient).all()
            or not isinstance(fingerprints, list)
            or any(not isinstance(item, str) or len(item) != 64 for item in fingerprints)):
        raise Invalid("invalid frozen model parameters")
    if ("created_at_utc" in model):
        parse_utc(model["created_at_utc"], "model creation")
    return model


def load_model(path: Path) -> dict:
    try:
        return _validate_model(json.loads(Path(path).read_text(encoding="utf-8")))
    except Invalid:
        raise
    except Exception:
        raise Invalid("could not read the frozen model") from None


def freeze_to_path(numeric_input: Path, model_output: Path,
                   require_benchmark_coverage: bool = True,
                   created_at_utc: str | None = None) -> dict:
    model = fit_from_archive(numeric_input, require_benchmark_coverage)
    model = {**model, "created_at_utc": created_at_utc or utc_now()}
    parse_utc(model["created_at_utc"], "model creation")
    write_immutable(model_output, model)
    return model


def _string_ids(values, name: str, n: int) -> list[str]:
    array = np.asarray(values)
    if array.shape != (n,) or array.dtype.kind != "U":
        raise Invalid(f"{name} must be a Unicode string array")
    result = [str(value) for value in array.tolist()]
    if any(not value or not value.strip() or "\x00" in value for value in result):
        raise Invalid(f"invalid {name}")
    if len(set(result)) != n:
        raise Invalid(f"duplicate {name}")
    return result


def score_input_digest(candidate_ids, source_ids, clip_vectors) -> str:
    clips = np.ascontiguousarray(clip_vectors, dtype="<f4")
    digest = hashlib.sha256()
    digest.update(canonical_json({"candidate_id": list(candidate_ids),
                                  "source_id": list(source_ids),
                                  "shape": list(clips.shape), "dtype": "<f4"}))
    digest.update(b"\0")
    digest.update(clips.tobytes(order="C"))
    return digest.hexdigest()


def load_score_input(path: Path, feature_dimension: int):
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != {"candidate_id", "source_id", "clip_unit_vectors"}:
                raise Invalid("score input must contain only candidate IDs, source IDs, and clip vectors")
            raw = np.asarray(archive["clip_unit_vectors"])
            if (raw.ndim != 3 or raw.shape[1:] != (3, feature_dimension)
                    or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all()):
                raise Invalid("invalid unlabeled ABC clip vectors")
            n = len(raw)
            if not n:
                raise Invalid("empty score input")
            candidate_ids = _string_ids(archive["candidate_id"], "candidate IDs", n)
            source_ids = _string_ids(archive["source_id"], "source IDs", n)
            clips = raw.astype(np.float32, copy=False)
    except Invalid:
        raise
    except Exception:
        raise Invalid("could not read the unlabeled score input") from None
    if not np.isfinite(clips).all() or not np.allclose(
            np.linalg.norm(clips, axis=2), 1., rtol=0., atol=1e-5):
        raise Invalid("ABC clip vectors must have unit L2 norm")
    return candidate_ids, source_ids, clips, score_input_digest(candidate_ids, source_ids, clips)


def predict(model: dict, candidate_ids, source_ids, clip_vectors,
            candidate_input_digest: str, generated_at_utc: str | None = None) -> dict:
    model = _validate_model(model)
    n = len(candidate_ids)
    if n < 1:
        raise Invalid("empty score input")
    candidates = _string_ids(np.asarray(candidate_ids, dtype="U"), "candidate IDs", n)
    sources = _string_ids(np.asarray(source_ids, dtype="U"), "source IDs", n)
    clips = np.asarray(clip_vectors, dtype=np.float32)
    dimension = model["feature_dimension"]
    if (clips.shape != (n, 3, dimension) or not np.isfinite(clips).all()
            or not np.allclose(np.linalg.norm(clips, axis=2), 1., rtol=0., atol=1e-5)):
        raise Invalid("invalid unit ABC clip vectors")
    if not isinstance(candidate_input_digest, str) or len(candidate_input_digest) != 64:
        raise Invalid("invalid candidate input digest")
    actual_input_digest = score_input_digest(candidates, sources, clips)
    if candidate_input_digest != actual_input_digest:
        raise Invalid("candidate input digest does not match IDs and vectors")

    training_fingerprints = set(model["training_clip_vector_fingerprints"])
    exclusions = defaultdict(set)
    owners = defaultdict(list)
    for row in range(n):
        for clip_index in range(3):
            fingerprint = _vector_fingerprint(clips[row, clip_index])
            if fingerprint in training_fingerprints:
                exclusions[row].add("exact_training_clip_vector_overlap")
            owners[fingerprint].append(row)
    for rows in owners.values():
        if len(rows) > 1:
            for row in set(rows):
                exclusions[row].add("exact_clip_overlap_within_scoring_batch")

    coefficient = np.asarray(model["coefficient"], dtype=np.float64)
    all_scores = clips @ coefficient
    scored, excluded = [], []
    for row, candidate_id in enumerate(candidates):
        if row in exclusions:
            excluded.append({"candidate_id": candidate_id,
                             "reasons": sorted(exclusions[row])})
        else:
            scored.append({"candidate_id": candidate_id,
                           "scores": {label: float(all_scores[row, index])
                                      for index, label in enumerate(LABELS)}})
    body = {
        "schema": PREDICTION_SCHEMA,
        "generated_at_utc": generated_at_utc or utc_now(),
        "model_digest": model["model_digest"],
        "training_digest": model["training_digest"],
        "candidate_input_digest": candidate_input_digest,
        "feature_dimension": dimension,
        "score_direction": "higher is preferred",
        "labels": list(LABELS),
        "overlap_policy": {
            "exact_training_clip_vector_overlap": "candidate excluded",
            "exact_within_batch_clip_overlap": "all affected candidates excluded",
            "source_id_within_batch": "must be unique",
            "identity_limitation": IDENTITY_LIMITATION,
        },
        "scored_candidates": scored,
        "excluded_candidates": excluded,
    }
    parse_utc(body["generated_at_utc"], "prediction generation")
    return {**body, "prediction_digest": object_digest(body)}


def _prediction_body(predictions: dict) -> dict:
    return {key: value for key, value in predictions.items() if key != "prediction_digest"}


def validate_predictions(predictions: dict) -> dict:
    if (not isinstance(predictions, dict)
            or predictions.get("schema") != PREDICTION_SCHEMA
            or predictions.get("prediction_digest") != object_digest(_prediction_body(predictions))):
        raise Invalid("prediction record digest mismatch")
    parse_utc(predictions.get("generated_at_utc"), "prediction generation")
    if not isinstance(predictions.get("scored_candidates"), list):
        raise Invalid("invalid prediction candidates")
    ids = []
    for row in predictions["scored_candidates"]:
        if not isinstance(row, dict) or set(row) != {"candidate_id", "scores"}:
            raise Invalid("invalid prediction candidate row")
        if (not isinstance(row["candidate_id"], str)
                or not isinstance(row["scores"], dict)
                or set(row["scores"]) != set(LABELS)):
            raise Invalid("invalid prediction candidate scores")
        values = [row["scores"][label] for label in LABELS]
        if any(not isinstance(value, (float, int)) or not math.isfinite(value) for value in values):
            raise Invalid("invalid prediction candidate scores")
        ids.append(row["candidate_id"])
    if len(set(ids)) != len(ids):
        raise Invalid("duplicate prediction candidate IDs")
    return predictions


def load_predictions(path: Path) -> dict:
    try:
        return validate_predictions(json.loads(Path(path).read_text(encoding="utf-8")))
    except Invalid:
        raise
    except Exception:
        raise Invalid("could not read timestamped predictions") from None


def score_input_file(model: dict, input_path: Path, generated_at_utc: str | None = None) -> dict:
    ids, sources, clips, input_digest = load_score_input(input_path, model["feature_dimension"])
    return predict(model, ids, sources, clips, input_digest, generated_at_utc)


def evaluate_feedback(predictions: dict, feedback: dict, evaluated_at_utc: str | None = None) -> dict:
    predictions = validate_predictions(predictions)
    if not isinstance(feedback, dict) or feedback.get("schema") != FEEDBACK_SCHEMA:
        raise Invalid("invalid feedback schema")
    if set(feedback) != {"schema", "collected_at_utc", "songs"}:
        raise Invalid("feedback must contain only its schema, timestamp, and tied picks")
    collected_at = parse_utc(feedback.get("collected_at_utc"), "feedback collection")
    predicted_at = parse_utc(predictions["generated_at_utc"], "prediction generation")
    if collected_at <= predicted_at:
        raise Invalid("feedback timestamp must follow the frozen prediction timestamp")
    rows = feedback.get("songs")
    if not isinstance(rows, list):
        raise Invalid("invalid feedback rows")

    prediction_rows = {row["candidate_id"]: row["scores"]
                       for row in predictions["scored_candidates"]}
    feedback_by_id = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"candidate_id", "tiers"}:
            raise Invalid("feedback rows must contain candidate IDs and pick tiers")
        candidate_id = row["candidate_id"]
        if not isinstance(candidate_id, str) or candidate_id in feedback_by_id:
            raise Invalid("invalid or duplicate feedback candidate ID")
        tiers = row["tiers"]
        if (not isinstance(tiers, list) or not tiers
                or any(not isinstance(tier, list) or not tier for tier in tiers)):
            raise Invalid("picks must be non-empty ordered tiers")
        flattened = list(itertools.chain.from_iterable(tiers))
        if (any(not isinstance(label, str) for label in flattened)
                or len(flattened) != 3 or set(flattened) != set(LABELS)
                or len(set(flattened)) != 3):
            raise Invalid("pick tiers must partition A, B, and C exactly once")
        feedback_by_id[candidate_id] = tiers
    if set(feedback_by_id) != set(prediction_rows):
        raise Invalid("feedback coverage must match all scored prediction candidates")

    song_scores, strict_pair_count, tied_pick_pair_count = [], 0, 0
    model_score_tied_pairs = 0
    songs_without_strict_picks = 0
    for candidate_id, tiers in feedback_by_id.items():
        scores = prediction_rows[candidate_id]
        for tier in tiers:
            tied_pick_pair_count += math.comb(len(tier), 2)
        comparisons = []
        for higher_index, higher in enumerate(tiers):
            for lower in tiers[higher_index + 1:]:
                for preferred in higher:
                    for other in lower:
                        strict_pair_count += 1
                        preferred_score, other_score = scores[preferred], scores[other]
                        model_score_tied_pairs += int(preferred_score == other_score)
                        comparisons.append(float(preferred_score > other_score)
                                           + .5 * float(preferred_score == other_score))
        if comparisons:
            song_scores.append(float(np.mean(comparisons)))
        else:
            songs_without_strict_picks += 1
    if not song_scores:
        raise Invalid("feedback contains no strict pick comparisons")

    evaluation_time = evaluated_at_utc or utc_now()
    if parse_utc(evaluation_time, "evaluation") < collected_at:
        raise Invalid("evaluation timestamp must follow feedback collection")
    feedback_digest = object_digest(feedback)
    return {
        "schema": EVALUATION_SCHEMA,
        "evaluated_at_utc": evaluation_time,
        "prediction_digest": predictions["prediction_digest"],
        "model_digest": predictions["model_digest"],
        "training_digest": predictions["training_digest"],
        "feedback_digest": feedback_digest,
        "feedback_collected_at_utc": feedback["collected_at_utc"],
        "scored_songs": int(len(prediction_rows)),
        "songs_with_strict_picks": int(len(song_scores)),
        "songs_without_strict_picks": int(songs_without_strict_picks),
        "strict_directed_preference_pairs": int(strict_pair_count),
        "tied_pick_pairs_excluded": int(tied_pick_pair_count),
        "model_score_tied_strict_pairs": int(model_score_tied_pairs),
        "mean_per_song_pairwise_concordance": float(np.mean(song_scores)),
        "aggregation": "each song contributes one mean; feedback-tied picks are not compared",
    }


def write_immutable(path: Path, value: dict) -> Path:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2,
                         allow_nan=False).encode("utf-8") + b"\n"
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise Invalid("immutable output already exists") from None
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        raise Invalid("could not write immutable output") from None
    return path


def _inside_repository(path: Path) -> bool:
    repo_root = Path(__file__).resolve().parents[1]
    resolved = Path(path).resolve()
    return resolved == repo_root or repo_root in resolved.parents


def _private_output(path: Path) -> None:
    if _inside_repository(path):
        raise Invalid("private artifacts must be stored outside the repository")


def _prediction_filename(predictions: dict) -> str:
    stamp = parse_utc(predictions["generated_at_utc"], "prediction generation")
    compact = stamp.strftime("%Y%m%dT%H%M%S%fZ")
    return f"predictions_{compact}_{predictions['prediction_digest'][:12]}.json"


def _read_feedback(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        raise Invalid("could not read feedback JSON") from None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze", help="fit all 60 groups and privately freeze the model")
    freeze.add_argument("--numeric-input", required=True, type=Path)
    freeze.add_argument("--model-output", type=Path)
    freeze.add_argument("--verify-model", type=Path,
                        help="re-fit and compare the model digest without writing")

    score = commands.add_parser("score", help="score unlabeled ABC vectors and save an immutable record")
    score.add_argument("--model", required=True, type=Path)
    score.add_argument("--vectors", required=True, type=Path)
    score.add_argument("--output-dir", required=True, type=Path)

    evaluate = commands.add_parser("evaluate", help="evaluate later tied-pick feedback")
    evaluate.add_argument("--predictions", required=True, type=Path)
    evaluate.add_argument("--feedback", required=True, type=Path)
    evaluate.add_argument("--output", type=Path,
                          help="optional immutable aggregate JSON result, stored outside the repository")

    args = parser.parse_args(argv)
    try:
        if args.command == "freeze":
            model = fit_from_archive(args.numeric_input, require_benchmark_coverage=True)
            if args.verify_model:
                verified = load_model(args.verify_model)
                if model["model_digest"] != verified["model_digest"]:
                    raise Invalid("deterministic model verification failed")
                result = {"verified": True, "model_digest": model["model_digest"],
                          "training_digest": model["training_digest"],
                          "training_coverage": model["training_coverage"]}
            else:
                if args.model_output is None:
                    raise Invalid("model output is required when creating a freeze")
                _private_output(args.model_output)
                artifact = {**model, "created_at_utc": utc_now()}
                write_immutable(args.model_output, artifact)
                result = {"frozen": True, "model_digest": model["model_digest"],
                          "training_digest": model["training_digest"],
                          "training_coverage": model["training_coverage"]}
        elif args.command == "score":
            _private_output(args.output_dir)
            model = load_model(args.model)
            predictions = score_input_file(model, args.vectors)
            output = write_immutable(args.output_dir / _prediction_filename(predictions), predictions)
            result = {"saved": True, "prediction_file": str(output),
                      "prediction_digest": predictions["prediction_digest"],
                      "scored_candidates": len(predictions["scored_candidates"]),
                      "excluded_candidates": len(predictions["excluded_candidates"])}
        else:
            predictions = load_predictions(args.predictions)
            feedback = _read_feedback(args.feedback)
            result = evaluate_feedback(predictions, feedback)
            if args.output:
                _private_output(args.output)
                write_immutable(args.output, result)
                result["saved_aggregate_result"] = str(args.output.resolve())
        print(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception:
        print("error: prospective blind clip scoring failed; private details suppressed", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
