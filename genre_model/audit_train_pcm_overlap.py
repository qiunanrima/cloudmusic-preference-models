"""Aggregate-only exact PCM overlap audit for the frozen central candidate subset."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import sys
import tempfile

import numpy as np
import soundfile as sf


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STAMP = "20261030_128k_liked_files_v1"
PERSONAL = ROOT / "models_archive/conditional_diffusion" / STAMP
BACKGROUND = ROOT / "models_archive/diffusion_background" / STAMP
OUT = HERE / "outputs"
FETCH = ROOT / "ncm-playback-dl/tmp/fetch_20261129.json"
FULL_POOL = OUT / "outside_likes_full_20261130.csv"
CENTRAL_CANDIDATES = BACKGROUND / "candidate_recommendations_heldout.csv"
EXPECTED_POOL, EXPECTED_LIKES, TOP_K, EXPECTED_TRAIN = 1846, 15, 50, 867
BLOCK_FRAMES = 65536


@dataclass(frozen=True)
class AudioIdentity:
    file_sha256: str
    pcm_sha256: str
    sample_rate: int
    channels: int
    frames: int

    @property
    def pcm_key(self):
        return self.sample_rate, self.channels, self.frames, self.pcm_sha256


def basename(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("invalid basename source")
    name = re.split(r"[\\/]", value.rstrip("\\/"))[-1]
    if not name or name in (".", ".."):
        raise ValueError("invalid basename source")
    return name


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def split_members(path, key):
    values = load_json(path).get(key)
    if (not isinstance(values, list) or len(values) != EXPECTED_TRAIN
            or any(not isinstance(v, str) or basename(v) != v for v in values)
            or len(set(values)) != EXPECTED_TRAIN):
        raise ValueError("invalid frozen training membership")
    return values


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stat_identity(path):
    stat = Path(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def decode_stable(path):
    """Hash file bytes separately; decode all native PCM in bounded float64 blocks."""
    path = Path(path)
    before_stat = stat_identity(path)
    before_hash = file_sha256(path)
    pcm = hashlib.sha256()
    frames_read = 0
    with sf.SoundFile(str(path), mode="r") as audio:
        sample_rate, channels, declared_frames = audio.samplerate, audio.channels, audio.frames
        if sample_rate <= 0 or channels <= 0 or declared_frames < 0:
            raise ValueError("invalid audio stream metadata")
        while True:
            block = audio.read(BLOCK_FRAMES, dtype="float64", always_2d=True)
            if block.size == 0:
                break
            if block.ndim != 2 or block.shape[1] != channels or not np.isfinite(block).all():
                raise ValueError("invalid decoded audio block")
            canonical = np.ascontiguousarray(block, dtype=np.dtype("<f8"))
            pcm.update(canonical.tobytes(order="C"))
            frames_read += canonical.shape[0]
    if frames_read <= 0:
        raise ValueError("decoded frame count changed")
    after_hash = file_sha256(path)
    if before_stat != stat_identity(path) or before_hash != after_hash:
        raise ValueError("audio file changed during decode")
    return AudioIdentity(before_hash, pcm.hexdigest(), sample_rate, channels, frames_read)


def library_index(root):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("original library root is not a directory")
    index = {}
    for path in root.iterdir():
        if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".mp3":
            continue
        index.setdefault(path.name, []).append(path)
    return index


def candidate_pool():
    rows = csv_rows(FULL_POOL)
    if len(rows) != EXPECTED_POOL:
        raise ValueError("full candidate pool size mismatch")
    seen, positives, controls = set(), [], []
    for row in rows:
        name = row.get("file")
        if not isinstance(name, str) or basename(name) != name or name in seen:
            raise ValueError("invalid full-pool identity")
        seen.add(name)
        raw_label = row.get("new_like")
        if raw_label not in ("True", "False", "true", "false", "1", "0"):
            raise ValueError("invalid full-pool label")
        try:
            score = float(row["mse_center"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid frozen central score") from exc
        if not math.isfinite(score):
            raise ValueError("invalid frozen central score")
        item = {"name": name, "score": score,
                "like": raw_label in ("True", "true", "1"), "top50": False}
        (positives if item["like"] else controls).append(item)
    if len(positives) != EXPECTED_LIKES or len(controls) != EXPECTED_POOL - EXPECTED_LIKES:
        raise ValueError("full-pool labels mismatch")
    top = sorted(positives + controls, key=lambda item: (-item["score"], item["name"]))[:TOP_K]
    for item in top:
        item["top50"] = True
    return positives + [item for item in top if not item["like"]]


def recorded_candidate_paths(path):
    result = {}
    for row in csv_rows(path):
        name, audio_path = row.get("file"), row.get("audio_path")
        if (not isinstance(name, str) or basename(name) != name
                or not isinstance(audio_path, str) or basename(audio_path) != name):
            continue
        result.setdefault(name, []).append(audio_path)
    return result


def fetch_paths(path):
    items = load_json(path).get("items")
    if not isinstance(items, dict):
        raise ValueError("invalid fetch log")
    result = {}
    for key, row in items.items():
        if not isinstance(row, dict) or row.get("ok") is not True:
            continue
        if row.get("id") is not None and str(row["id"]) != str(key):
            continue
        recorded = row.get("path")
        if isinstance(recorded, str) and recorded:
            try:
                result.setdefault(basename(recorded), []).append(recorded)
            except ValueError:
                continue
    return result


def load_audio(name, index, cache):
    paths = index.get(name, [])
    if not paths:
        return None, "missing"
    if len(paths) != 1:
        return None, "ambiguous"
    path = paths[0]
    key = str(path.resolve())
    if key not in cache:
        try:
            cache[key] = (decode_stable(path), None)
        except Exception:
            cache[key] = (None, "decode")
    return cache[key]


def prefix_key(path):
    before = stat_identity(path)
    with sf.SoundFile(path) as f:
        values = f.read(131072, dtype="float64", always_2d=True)
        key = f.samplerate, f.channels, hashlib.sha256(values.astype("<f8", copy=False).tobytes()).digest()
    if before != stat_identity(path):
        raise ValueError("unstable source")
    return key


def training_records(names, index, cache, prefixes):
    records, counts = [], {"requested": len(names), "screened": 0, "decoded": 0,
                           "prefix_excluded": 0, "missing": 0, "ambiguous": 0, "decode_errors": 0}
    for name in names:
        paths = index.get(name, [])
        if len(paths) != 1:
            counts["ambiguous" if paths else "missing"] += 1
            continue
        try:
            if prefix_key(paths[0]) not in prefixes:
                counts["prefix_excluded"] += 1
            else:
                records.append(decode_stable(paths[0]))
                counts["decoded"] += 1
            counts["screened"] += 1
        except (OSError, RuntimeError, ValueError):
            counts["decode_errors"] += 1
    return records, counts


def candidate_records(items, fetch, candidate_paths, index, cache):
    records, counts = [], {"expected": len(items), "decoded": 0, "source_missing": 0,
                           "source_ambiguous": 0, "library_missing": 0,
                           "library_ambiguous": 0, "decode_errors": 0}
    for item in items:
        name = item["name"]
        if item["like"]:
            sources = fetch.get(name, [])
        else:
            sources = candidate_paths.get(name, [])
        identity, error = None, None
        if not sources:
            error = "source_missing"
        elif len(sources) != 1:
            error = "source_ambiguous"
        else:
            identity, error = load_audio(name, {name: [Path(sources[0])] if Path(sources[0]).is_file() else []}, cache)
            if error == "missing":
                error = "library_missing"
            elif error == "ambiguous":
                error = "library_ambiguous"
            elif error == "decode":
                error = "decode_errors"
        if error:
            counts[error] += 1
        else:
            counts["decoded"] += 1
        records.append({**item, "identity": identity})
    return records, counts


def overlap_counts(candidates, personal, background, field):
    pset = {getattr(row, field) if field == "file_sha256" else row.pcm_key for row in personal}
    bset = {getattr(row, field) if field == "file_sha256" else row.pcm_key for row in background}
    masks = {"personal_train": [], "background_train": [], "union": [], "both": []}
    for row in candidates:
        identity = row["identity"]
        if identity is None:
            p = b = False
        else:
            value = getattr(identity, field) if field == "file_sha256" else identity.pcm_key
            p, b = value in pset, value in bset
        masks["personal_train"].append(p)
        masks["background_train"].append(b)
        masks["union"].append(p or b)
        masks["both"].append(p and b)
    return {group: {
        "all_targeted_rows": sum(mask),
        "new_likes": sum(hit and row["like"] for hit, row in zip(mask, candidates)),
        "fixed_top50": sum(hit and row["top50"] for hit, row in zip(mask, candidates)),
    } for group, mask in masks.items()}


def rank_summary(candidates, keep):
    rows = [row for row, yes in zip(candidates, keep) if yes]
    order = sorted(rows, key=lambda row: (-row["score"], row["name"]))
    ranks = {row["name"]: rank for rank, row in enumerate(order, 1)}
    positive_ranks = [ranks[row["name"]] for row in order if row["like"]]
    return {"targeted_rows": len(rows), "positive_rows": len(positive_ranks),
            "median_positive_rank": statistics.median(positive_ranks) if positive_ranks else None,
            "positive_hits_top10": sum(rank <= 10 for rank in positive_ranks),
            "positive_hits_top50": sum(rank <= 50 for rank in positive_ranks)}, ranks


def run_audit(library_root):
    personal_names = split_members(PERSONAL / "split.json", "train")
    background_names = split_members(BACKGROUND / "split.json", "background_train")
    if set(personal_names) & set(background_names):
        raise ValueError("training splits overlap")
    items = candidate_pool()
    central_paths, downloads = recorded_candidate_paths(CENTRAL_CANDIDATES), fetch_paths(FETCH)
    index, cache = library_index(library_root), {}
    candidates, ccounts = candidate_records(items, downloads, central_paths, index, cache)
    prefixes = {prefix_key(Path(path)) for path, (identity, err) in cache.items() if identity is not None}
    personal, pcounts = training_records(personal_names, index, cache, prefixes)
    background, bcounts = training_records(background_names, index, cache, prefixes)
    # PCM equality includes native rate, channels, and decoded frames.
    pcm = overlap_counts(candidates, personal, background, "pcm_key")
    byte_matches = overlap_counts(candidates, personal, background, "file_sha256")
    complete = (pcounts["screened"] == EXPECTED_TRAIN and bcounts["screened"] == EXPECTED_TRAIN
                and ccounts["decoded"] == len(items))
    rank_effects = {"status": "complete" if complete else "incomplete; ranks withheld"}
    if complete:
        before, before_ranks = rank_summary(candidates, [True] * len(candidates))
        # Recompute the per-row union mask without exposing any row identities.
        pset = {row.pcm_key for row in personal}
        bset = {row.pcm_key for row in background}
        removed = [row["identity"].pcm_key in pset or row["identity"].pcm_key in bset
                   for row in candidates]
        after, after_ranks = rank_summary(candidates, [not hit for hit in removed])
        # Preserve matching positives only; these are aggregate rank shifts, never emitted individually.
        shifts = [before_ranks[name] - after_ranks[name]
                  for name in after_ranks
                  if next(row["like"] for row in candidates if row["name"] == name)]
        rank_effects.update({"before_union_exclusion": before,
                             "after_union_exclusion": after,
                             "median_rank_improvement_for_retained_likes":
                                 statistics.median(shifts) if shifts else None})
    return {
        "audit": "exact original-MP3 byte and decoded-PCM identity; aggregate only",
        "pool": {"full_pool_denominator": EXPECTED_POOL, "new_likes_expected": EXPECTED_LIKES,
                 "frozen_central_top50_expected": TOP_K,
                 "targeted_subset_expected": len(items), "targeted_subset_decoded": ccounts["decoded"],
                 "candidate_errors": {k: v for k, v in ccounts.items() if k != "expected"}},
        "training_coverage": {"personal_train": pcounts, "background_train": bcounts},
        "pcm_identity_hits": pcm,
        "byte_identical_file_hits": byte_matches,
        "limited_subset_rank_effects": rank_effects,
        "identity": "SHA-256 of C-order little-endian float64 decoded samples; PCM equality also requires native sample rate, channel count, and frames read",
        "limits": ["No resampling, normalization, duration filtering, full-pool AUC, or rescoring.",
                   "Ranks use only 15 new likes plus the frozen central top-50 candidates and their original central scores.",
                   "Missing, ambiguous, unstable, or undecodable sources are counted, never treated as non-matches."],
    }


def synthetic_checks():
    """Small WAV fixtures validate content identity without touching local artifacts."""
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        samples = np.array([[-0.5], [0.25], [0.75], [0.0]], dtype=np.float64)
        pcm16, floating = root / "pcm16.wav", root / "float.wav"
        sf.write(pcm16, samples, 22050, subtype="PCM_16")
        sf.write(floating, samples, 22050, subtype="FLOAT")
        a, b = decode_stable(pcm16), decode_stable(floating)
        assert a.pcm_key == b.pcm_key and a.file_sha256 != b.file_sha256
        identical = root / "copy.wav"
        shutil.copyfile(pcm16, identical)
        c = decode_stable(identical)
        assert a.file_sha256 == c.file_sha256 and a.pcm_key == c.pcm_key
        rate = root / "rate.wav"
        sf.write(rate, samples, 44100, subtype="PCM_16")
        assert decode_stable(rate).pcm_sha256 == a.pcm_sha256
        assert decode_stable(rate).pcm_key != a.pcm_key
        length = root / "length.wav"
        sf.write(length, np.vstack([samples, [[0.125]]]), 22050, subtype="PCM_16")
        assert decode_stable(length).frames != a.frames
        stereo = root / "stereo.wav"
        sf.write(stereo, np.repeat(samples, 2, axis=1), 22050, subtype="PCM_16")
        assert decode_stable(stereo).channels != a.channels
        assert a.frames == 4 and a.sample_rate == 22050 and a.channels == 1
    return {"synthetic_checks": "passed"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library-root", type=Path,
                        help="original MP3 library root; basename lookup is exact")
    parser.add_argument("--output", type=Path, help="new aggregate JSON file; refuses overwrite")
    parser.add_argument("--self-test", action="store_true", help="run tiny synthetic audio fixtures only")
    args = parser.parse_args(argv)
    try:
        if args.self_test:
            report = synthetic_checks()
        else:
            if args.library_root is None:
                raise ValueError("library root is required")
            if args.output and args.output.exists():
                raise ValueError("output already exists")
            report = run_audit(args.library_root)
        text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(text + "\n")
        print(text)
        return 0
    except Exception:
        print("审计未完成：冻结输入、来源、覆盖或音频稳定性校验失败；未输出逐曲信息。", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
