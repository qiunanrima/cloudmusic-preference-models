"""Retrospectively score received blind clips; these are not frozen predictions.

Run with --project-root (the model/code project), --private-root (listening
rounds), and --output (a private JSON file beneath --private-root). No private
data or model code is opened at import time.

Only directories named listening_round or listening_round_* are evaluated,
and only when they contain feedback.json directly. Feedback may be a list of
song objects, a song-keyed object, or either under "songs", "items", or
"feedback". A song object has "song" (or "id"/"song_id"), "selected", a
JSON boolean "ranked", and/or "tiers" (best first, lists of tied labels).
Labels are A/B/C, optionally with .mp3. A mapping value may also be an
unordered list of selected labels. One song without an ID uses the round
directory itself.

SOURCE (also accepted as "source") must be an exact nonempty identity string
in the song object, the corresponding manifest.json song object, or the
song directory's SOURCE or SOURCE.txt file. It is used only in memory to
average repeated observations. Conflicting identities are excluded. A song
directory defaults to <round>/<song>, overridable with "directory". Its
received clips default to A.mp3, B.mp3, C.mp3. An optional "clips" mapping
maps these labels to actual received files, relative to the round directory;
values may be strings or objects with "file"/"path". All clip paths must
stay inside the round. SOURCE is never opened as an audio path.

Preferences come exclusively from feedback.json, never the manifest. Raw
identities, paths, and selections are omitted even from the private report.
Excluded retake rounds are not opened; --include-retakes is for use only
after manual review. Tests use synthetic files and model doubles only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


LABELS = ("A", "B", "C")
SCORE_CONFIG = {"repeats": 8, "seed": 2026, "timesteps": (5, 15, 30, 50),
                "absolute": False, "antithetic": False, "repeat_offset": 0}
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 2026


class Invalid(ValueError):
    """Validation failure; no private values belong in its message."""


class PublicParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "error: invalid arguments; use --help\n")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def file_sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def features_sha256(vectors):
    vectors = np.ascontiguousarray(vectors)
    header = json.dumps([vectors.dtype.str, list(vectors.shape)]).encode("ascii")
    return hashlib.sha256(header + b"\n" + vectors.tobytes()).hexdigest()


def label(value):
    if not isinstance(value, str):
        raise Invalid("invalid clip label")
    value = value.upper()
    if value.endswith(".MP3"):
        value = value[:-4]
    if value not in LABELS:
        raise Invalid("invalid clip label")
    return value


def labels(values):
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        raise Invalid("expected a list of clip labels")
    result = [label(value) for value in values]
    if len(set(result)) != len(result):
        raise Invalid("duplicate clip labels")
    return result


def preference_pairs(feedback):
    """Return only strict (preferred, other) pairs; never compare tied choices."""
    tiers = feedback.get("tiers")
    if tiers is not None and tiers != []:
        if not isinstance(tiers, list):
            raise Invalid("invalid preference tiers")
        groups = [labels(tier) for tier in tiers]
        if any(not group for group in groups):
            raise Invalid("empty preference tier")
    else:
        selected = labels(feedback.get("selected", []))
        ranked = feedback.get("ranked", False)
        if type(ranked) is not bool:
            raise Invalid("ranked must be a JSON boolean")
        groups = [[choice] for choice in selected] if ranked else [selected]
    listed = [choice for group in groups for choice in group]
    if len(set(listed)) != len(listed):
        raise Invalid("a clip occurs in multiple tiers")
    groups.append([choice for choice in LABELS if choice not in listed])
    return [(a, b) for index, group in enumerate(groups)
            for later in groups[index + 1:] for a in group for b in later]


def pair_correctness(scores, pairs):
    if not pairs:
        return None
    by_label = dict(zip(LABELS, scores))
    return float(np.mean([1. if by_label[a] > by_label[b] else
                          .5 if by_label[a] == by_label[b] else 0.
                          for a, b in pairs]))


def song_entries(payload):
    """Normalize the documented list/keyed schemas without guessing song IDs."""
    if isinstance(payload, dict):
        for container in ("songs", "items", "feedback"):
            if container in payload:
                payload = payload[container]
                break
    if isinstance(payload, dict) and any(
            key in payload for key in ("selected", "ranked", "tiers", "SOURCE", "source", "clips")):
        payload = [payload]
    if isinstance(payload, dict):
        items = list(payload.items())
    elif isinstance(payload, list):
        items = [(None, row) for row in payload]
    else:
        raise Invalid("invalid song container")
    result = {}
    for key, row in items:
        if isinstance(row, list) and key is not None:
            row = {"selected": row}
        if not isinstance(row, dict):
            raise Invalid("invalid song entry")
        named = row.get("song", row.get("id", row.get("song_id", key)))
        if named is None and len(items) == 1:
            named = "."
        if not isinstance(named, str) or not named or named in result:
            raise Invalid("missing or duplicate song ID")
        if key is not None and named != key:
            raise Invalid("conflicting song IDs")
        result[named] = row
    return result


def child_path(parent, value):
    if not isinstance(value, str) or not value:
        raise Invalid("invalid local path")
    parent = Path(parent).resolve()
    path = (parent / value).resolve()
    if not path.is_relative_to(parent):
        raise Invalid("path escapes its private directory")
    return path


def round_feedback_files(private_root):
    """Do not follow directory links or read feedback from other directories."""
    root = Path(private_root).resolve()
    if not root.is_dir():
        raise Invalid("private root must be a directory")
    found = []
    for directory, children, files in os.walk(root, followlinks=False):
        children[:] = sorted(name for name in children
                             if not (Path(directory) / name).is_symlink()
                             and (Path(directory) / name).resolve().is_relative_to(root))
        current = Path(directory)
        if ((current.name == "listening_round" or current.name.startswith("listening_round_"))
                and "feedback.json" in files):
            feedback = current / "feedback.json"
            if feedback.resolve().is_relative_to(current.resolve()):
                found.append(feedback)
    return sorted(found)


def song_inputs(round_dir, song, feedback, manifest):
    directory = feedback.get("directory", manifest.get("directory", song))
    folder = child_path(round_dir, directory)
    mapping = feedback.get("clips", manifest.get("clips"))
    if mapping is None:
        paths = {choice: child_path(folder, choice + ".mp3") for choice in LABELS}
    else:
        if not isinstance(mapping, dict):
            raise Invalid("invalid received clip mapping")
        paths = {}
        for choice, value in mapping.items():
            choice = label(choice)
            if choice in paths:
                raise Invalid("duplicate received clip mapping")
            if isinstance(value, dict):
                value = value.get("file", value.get("path"))
            paths[choice] = child_path(round_dir, value)
        if set(paths) != set(LABELS):
            raise Invalid("incomplete received clip mapping")
    if len(set(paths.values())) != 3:
        raise Invalid("received clips must be distinct files")
    for choice, filename in feedback.get("clip_overrides", {}).items():
        paths[label(choice)] = child_path(round_dir, filename)
    return folder, paths


def source_identity(folder, feedback, manifest):
    identities = []
    for row in (feedback, manifest):
        identities.extend(row[key] for key in ("SOURCE", "source") if key in row)
    for name in ("SOURCE", "SOURCE.txt"):
        path = child_path(folder, name)
        if path.is_file():
            identities.append(path.read_text(encoding="utf-8-sig").rstrip("\r\n"))
    if not identities:
        return None
    if any(not isinstance(value, str) or not value.strip() for value in identities):
        raise Invalid("invalid source identity")
    if len(set(identities)) != 1:
        raise Invalid("conflicting source identities")
    return identities[0]  # Exact identity, never a basename, hash, or inferred title.


def aggregate(by_source):
    # Resample independent SOURCE songs after averaging their repeated observations.
    values = np.array([np.mean(by_source[key]) for key in sorted(by_source)], dtype=float)
    interval = None
    if len(values):
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        samples = np.empty(BOOTSTRAP_REPLICATES)
        for start in range(0, BOOTSTRAP_REPLICATES, 256):
            stop = min(start + 256, BOOTSTRAP_REPLICATES)
            indices = rng.integers(0, len(values), size=(stop - start, len(values)))
            samples[start:stop] = values[indices].mean(axis=1)
        interval = np.quantile(samples, [.025, .975]).tolist()
    return {"mean_pair_correctness": float(values.mean()) if len(values) else None,
            "bootstrap_95_interval": interval, "random_baseline": .5,
            "songs": len(values), "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_unit": "SOURCE song",
            "aggregation": "mean pairs within observation, mean repeats within SOURCE, mean SOURCE songs"}


def load_runtime(project_root):
    # Only called in a real CLI run, after the caller supplies the project root.
    project_root = Path(project_root).resolve()
    if not project_root.is_dir():
        raise Invalid("project root must be a directory")
    for directory in (project_root, project_root / "genre_model"):
        sys.path.insert(0, str(directory))
    from benchmark_window_rerank import DIRS, scorer
    from msclap_audio import AudioEmbedder

    assets = {"personal_model": Path(DIRS["conditional_diffusion"]) / "model.pt",
              "background_model": Path(DIRS["diffusion_background"]) / "model.pt",
              "features": Path(DIRS["conditional_diffusion"]) / "features.joblib"}
    hashes = {name: file_sha256(path) for name, path in assets.items()}
    encoder = AudioEmbedder()
    compute = scorer("RelativeDiff", encoder.device)

    def synchronize():
        if str(encoder.device).startswith("cuda"):
            encoder.torch.cuda.synchronize(encoder.device)

    return encoder, compute, synchronize, assets, hashes


def evaluate(private_root, runtime, *, include_retakes=False):
    encoder, compute, synchronize, assets, hashes = runtime
    started = datetime.now(timezone.utc).isoformat()
    rounds, by_source = [], defaultdict(list)
    coverage, missing = Counter(), Counter()
    missing_clips = Counter({choice: 0 for choice in LABELS})
    total_score_seconds = 0.
    for round_number, feedback_path in enumerate(round_feedback_files(private_root), 1):
        round_dir = feedback_path.parent
        retake = (round_dir / "retake.json").exists()
        report = {"round_index": round_number, "retake_flag": retake,
                  "manual_review_required": retake, "songs": []}
        rounds.append(report)
        coverage["rounds_discovered"] += 1
        if retake and not include_retakes:
            report["status"] = "excluded_retake_pending_manual_review"
            coverage["rounds_excluded_retakes"] += 1
            continue
        coverage["rounds_considered"] += 1
        try:
            feedback = song_entries(read_json(feedback_path))
            manifest_path = child_path(round_dir, "manifest.json")
            manifest = song_entries(read_json(manifest_path)) if manifest_path.is_file() else {}
            if not manifest and (round_dir / "private_key.json").is_file():
                key = read_json(round_dir / "private_key.json")
                manifest = {".": {"source": key["source"]}}
        except (ValueError, OSError):
            report["status"] = "invalid_round_metadata"
            missing["invalid_round_metadata"] += 1
            continue
        report["status"] = "included_after_manual_review" if retake else "considered"
        for song_number, (song, row) in enumerate(feedback.items(), 1):
            coverage["songs_in_considered_rounds"] += 1
            result = {"song_index": song_number, "score_vector": None, "issues": []}
            report["songs"].append(result)

            def issue(reason):
                result["issues"].append(reason)
                missing[reason] += 1

            try:
                pairs = preference_pairs(row)
            except Invalid:
                pairs = None
                issue("invalid_feedback")
            if pairs is not None:
                if pairs:
                    coverage["songs_with_comparisons"] += 1
                else:
                    issue("no_comparisons")
            try:
                folder, paths = song_inputs(round_dir, song, row, manifest.get(song, {}))
            except (ValueError, OSError):
                issue("invalid_clip_mapping")
                continue
            absent = [choice for choice, path in paths.items() if not path.is_file()]
            if absent:
                issue("missing_clips")
                missing_clips.update(absent)
                result["missing_clip_labels"] = absent
                continue
            try:
                source = source_identity(folder, row, manifest.get(song, {}))
            except (ValueError, OSError):
                source = None
                issue("invalid_source_identity")
            if source is None and "invalid_source_identity" not in result["issues"]:
                issue("missing_source_identity")
            try:
                # Exactly three separate received-file embeddings, never source audio
                # or cached full-song windows. One score call per song, A/B/C order.
                vectors = np.stack([encoder.embed_file(paths[choice]) for choice in LABELS])
                if (vectors.ndim != 2 or vectors.shape[0] != 3 or vectors.shape[1] != 1024
                        or vectors.dtype.kind not in "fiu" or not np.isfinite(vectors).all()):
                    raise Invalid("invalid audio features")
                result["features_sha256"] = features_sha256(vectors)
            except Exception:
                issue("embedding_failed")
                continue
            try:
                synchronize()
                start = time.perf_counter()
                scores = np.asarray(compute(vectors, **SCORE_CONFIG))
                synchronize()
                elapsed = time.perf_counter() - start
                total_score_seconds += elapsed
                result["score_seconds"] = elapsed
                if (scores.shape != (3,) or scores.dtype.kind not in "fiu"
                        or not np.isfinite(scores).all()):
                    raise Invalid("invalid model scores")
                result["score_vector"] = scores.tolist()
            except Exception:
                issue("scoring_failed")
                continue
            coverage["songs_with_scores"] += 1
            if source is not None and pairs:
                correctness = pair_correctness(scores, pairs)
                by_source[source].append(correctness)
                coverage["observations_evaluated"] += 1
                coverage["pairs_evaluated"] += len(pairs)
    if any(file_sha256(path) != hashes[name] for name, path in assets.items()):
        raise Invalid("model assets changed during evaluation")
    coverage["unique_source_songs"] = len(by_source)
    coverage["repeated_source_observations"] = coverage["observations_evaluated"] - len(by_source)
    for name in ("rounds_discovered", "rounds_considered", "rounds_excluded_retakes",
                 "songs_in_considered_rounds", "songs_with_comparisons", "songs_with_scores",
                 "observations_evaluated", "pairs_evaluated"):
        coverage.setdefault(name, 0)
    denominator = coverage["songs_in_considered_rounds"]
    coverage["evaluation_fraction"] = coverage["observations_evaluated"] / denominator if denominator else None
    for name in ("invalid_round_metadata", "invalid_feedback", "no_comparisons", "invalid_clip_mapping",
                 "missing_clips", "missing_source_identity", "invalid_source_identity",
                 "embedding_failed", "scoring_failed"):
        missing.setdefault(name, 0)
    return {"metadata": {"schema": "retrospective-blind-fixed-diffusion-v1", "private": True,
                         "retrospective": True, "frozen_predictions": False,
                         "prediction_status": "Retrospective scoring after feedback, not frozen predictions.",
                         "model": "RelativeDiff", "larger_is_better": True,
                         "clip_order": list(LABELS), "scoring": dict(SCORE_CONFIG),
                         "asset_sha256": hashes, "device": str(encoder.device),
                         "score_seconds": total_score_seconds, "started_at": started,
                         "finished_at": datetime.now(timezone.utc).isoformat(),
                         "retakes_included_after_manual_review": include_retakes,
                         "coverage_denominator": "feedback song observations in parsed, considered rounds; retakes excluded by default"},
            "aggregate": aggregate(by_source), "coverage": dict(coverage),
            "missing": {**missing, "clips_by_label": dict(missing_clips)}, "rounds": rounds}


def main(argv=None):
    parser = PublicParser(description="Retrospectively evaluate received blind clips with fixed RelativeDiff.")
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--private-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path,
                        help="Private JSON report path beneath --private-root")
    parser.add_argument("--include-retakes", action="store_true",
                        help="Include retake rounds only after manual review")
    args = parser.parse_args(argv)
    try:
        # Silence upstream model/decoder diagnostics, including paths and metadata.
        with open(os.devnull, "w", encoding="utf-8") as silent, \
                redirect_stdout(silent), redirect_stderr(silent):
            private_root = args.private_root.resolve()
            output = args.output.resolve()
            if not private_root.is_dir() or not output.is_relative_to(private_root):
                raise Invalid("output must be private")
            if (output.suffix.lower() != ".json"
                    or output.name.lower() in ("feedback.json", "manifest.json", "retake.json")):
                raise Invalid("output must be a separate JSON report")
            runtime = load_runtime(args.project_root)
            report = evaluate(private_root, runtime, include_retakes=args.include_retakes)
            payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(payload, encoding="utf-8")
    except Exception:
        print("error: retrospective evaluation failed; private details suppressed", file=sys.stderr)
        return 1
    print(json.dumps({"aggregate": report["aggregate"], "coverage": report["coverage"],
                      "missing": report["missing"]}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
