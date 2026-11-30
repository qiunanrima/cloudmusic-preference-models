"""Aggregate-only exact PCM audit: frozen targeted subset, or all November rows."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
import statistics
import struct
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
PREFIX_FRAMES = 131072
PCM_ALGORITHM = "sha256-native-pcm-c-order-float64le-rate-channels-frames-v1"
CACHE_SCHEMA = 1


class UnstableAudioError(Exception):
    pass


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


def valid_identity(identity):
    return (isinstance(identity, AudioIdentity)
            and all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                    for value in (identity.file_sha256, identity.pcm_sha256))
            and all(type(value) is int and 0 < value <= limit for value, limit in (
                (identity.sample_rate, 2**31 - 1), (identity.channels, 2**31 - 1),
                (identity.frames, 2**63 - 1))))


class FingerprintCache:
    """Private local SQLite hints; callers verify current file bytes twice."""

    def __init__(self, path):
        path = Path(path).expanduser()
        for value in (str(path), str(path.resolve())):
            if value.replace("\\", "/").startswith("//") or value.lower().startswith("file:"):
                raise ValueError("fingerprint cache must be a local file")
        self.decoder_key = (sf.__version__, sf.__libsndfile_version__, PCM_ALGORITHM)
        if any(not isinstance(value, str) or not value.strip() for value in self.decoder_key):
            raise ValueError("decoder identity unavailable")
        self.counts = {"hits": 0, "misses": 0, "invalid_entries": 0, "writes": 0}
        self.connection = sqlite3.connect(str(path.resolve()))
        try:
            version = self.connection.execute("PRAGMA user_version").fetchone()[0]
            tables = self.connection.execute(
                "SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall()
            if version == 0 and not tables:
                self.connection.execute("""CREATE TABLE fingerprints (
                    file_sha256 TEXT NOT NULL,
                    soundfile_version TEXT NOT NULL,
                    libsndfile_version TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    pcm_sha256 TEXT NOT NULL,
                    sample_rate INTEGER NOT NULL,
                    channels INTEGER NOT NULL,
                    frames INTEGER NOT NULL,
                    PRIMARY KEY (file_sha256, soundfile_version, libsndfile_version, algorithm)
                )""")
                self.connection.execute(f"PRAGMA user_version = {CACHE_SCHEMA}")
                self.connection.commit()
            elif version != CACHE_SCHEMA or tables != [("fingerprints",)]:
                raise ValueError("unsupported fingerprint cache")
            columns = self.connection.execute("PRAGMA table_info(fingerprints)").fetchall()
            expected = ["file_sha256", "soundfile_version", "libsndfile_version", "algorithm",
                        "pcm_sha256", "sample_rate", "channels", "frames"]
            if ([row[1] for row in columns] != expected
                    or [row[5] for row in columns] != [1, 2, 3, 4, 0, 0, 0, 0]):
                raise ValueError("invalid fingerprint cache schema")
        except Exception:
            self.connection.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.connection.close()

    def get(self, verified_sha256):
        row = self.connection.execute(
            """SELECT pcm_sha256, sample_rate, channels, frames FROM fingerprints
               WHERE file_sha256=? AND soundfile_version=? AND libsndfile_version=?
                     AND algorithm=?""", (verified_sha256, *self.decoder_key)).fetchone()
        if row is not None:
            identity = AudioIdentity(verified_sha256, *row)
            if valid_identity(identity):
                self.counts["hits"] += 1
                return identity
            self.counts["invalid_entries"] += 1
        self.counts["misses"] += 1
        return None

    def put(self, identity):
        if not valid_identity(identity):
            raise ValueError("invalid fingerprint values")
        with self.connection:
            self.connection.execute(
                """INSERT INTO fingerprints VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (file_sha256, soundfile_version, libsndfile_version, algorithm)
                   DO UPDATE SET pcm_sha256=excluded.pcm_sha256,
                       sample_rate=excluded.sample_rate, channels=excluded.channels,
                       frames=excluded.frames""",
                (identity.file_sha256, *self.decoder_key, identity.pcm_sha256,
                 identity.sample_rate, identity.channels, identity.frames))
        self.counts["writes"] += 1


def basename(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("invalid recorded path")
    name = re.split(r"[\\/]", value.rstrip("\\/"))[-1]
    if not name or name in (".", ".."):
        raise ValueError("invalid recorded path")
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
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def decode_pcm(path, verified_sha256):
    """Hash all native PCM, without label, score, prefix, or duration filtering."""
    pcm, frames_read = hashlib.sha256(), 0
    with sf.SoundFile(str(path), mode="r") as audio:
        sample_rate, channels = audio.samplerate, audio.channels
        if sample_rate <= 0 or channels <= 0:
            raise ValueError("invalid native audio metadata")
        block_frames = max(1, min(BLOCK_FRAMES, (1024 * 1024) // (8 * channels)))
        while True:
            block = audio.read(block_frames, dtype="float64", always_2d=True)
            if block.shape[0] == 0:
                break
            if block.ndim != 2 or block.shape[1] != channels or not np.isfinite(block).all():
                raise ValueError("invalid decoded audio block")
            canonical = np.ascontiguousarray(block, dtype=np.dtype("<f8"))
            pcm.update(canonical.tobytes(order="C"))
            frames_read += canonical.shape[0]
    identity = AudioIdentity(verified_sha256, pcm.hexdigest(), sample_rate, channels, frames_read)
    if not valid_identity(identity):
        raise ValueError("invalid decoded fingerprint")
    return identity


def decode_stable(path, fingerprints=None):
    """Verify entire source bytes before AND after decoding or cache reuse."""
    path = Path(path)
    before_stat, before_hash = stat_identity(path), file_sha256(path)
    identity = fingerprints.get(before_hash) if fingerprints is not None else None
    cached = identity is not None
    failed = None
    if not cached:
        try:
            identity = decode_pcm(path, before_hash)
        except Exception as exc:
            failed = exc
    after_hash = file_sha256(path)
    if before_stat != stat_identity(path) or before_hash != after_hash:
        raise UnstableAudioError
    if failed is not None or not valid_identity(identity):
        raise ValueError("audio decode failed") from failed
    if fingerprints is not None and not cached:
        fingerprints.put(identity)
    return identity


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


def candidate_pool(all_candidates=False):
    rows = csv_rows(FULL_POOL)
    if len(rows) != EXPECTED_POOL:
        raise ValueError("full candidate pool size mismatch")
    seen, positives, controls = set(), [], []
    for row in rows:
        name = row.get("file")
        if not isinstance(name, str) or basename(name) != name or name in seen:
            raise ValueError("invalid full-pool identity")
        seen.add(name)
        label = row.get("new_like")
        if label not in ("True", "False", "true", "false", "1", "0"):
            raise ValueError("invalid candidate label")
        try:
            score = float(row["mse_center"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid frozen central score") from exc
        if not math.isfinite(score):
            raise ValueError("invalid frozen central score")
        item = {"name": name, "score": score, "like": label in ("True", "true", "1"),
                "top50": False}
        (positives if item["like"] else controls).append(item)
    if len(positives) != EXPECTED_LIKES or len(controls) != EXPECTED_POOL - EXPECTED_LIKES:
        raise ValueError("full-pool label counts mismatch")
    top50 = sorted(positives + controls,
                   key=lambda row: (-row["score"], row["name"]))[:TOP_K]
    for row in top50:
        row["top50"] = True
    if all_candidates:
        return positives + controls
    return positives + [row for row in top50 if not row["like"]]


def recorded_candidate_paths(path):
    result = {}
    for row in csv_rows(path):
        name, audio_path = row.get("file"), row.get("audio_path")
        if not isinstance(name, str) or basename(name) != name or not isinstance(audio_path, str):
            continue
        try:
            if basename(audio_path) == name:
                result.setdefault(name, set()).add(audio_path)
        except ValueError:
            continue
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
        source = row.get("path")
        if isinstance(source, str) and source:
            try:
                result.setdefault(basename(source), []).append(source)
            except ValueError:
                continue
    return result


def load_audio(name, index, cache=None, fingerprints=None):
    paths = index.get(name, [])
    if not paths:
        return None, "missing"
    if len(paths) != 1:
        return None, "ambiguous"
    try:
        identity = decode_stable(paths[0], fingerprints)
    except UnstableAudioError:
        return None, "unstable_files"
    except (OSError, RuntimeError, ValueError):
        return None, "decode_errors"
    if cache is not None:
        cache[str(paths[0].resolve())] = (identity, None)
    return identity, None


def prefix_key(path, expected_file_sha256=None):
    """Exact 131072-frame exclusion on verified source bytes, with bounded I/O."""
    before, before_hash = stat_identity(path), file_sha256(path)
    if expected_file_sha256 is not None and before_hash != expected_file_sha256:
        raise UnstableAudioError
    pcm = hashlib.sha256()
    with sf.SoundFile(path) as audio:
        rate, channels = audio.samplerate, audio.channels
        if rate <= 0 or channels <= 0:
            raise ValueError("invalid native metadata")
        remaining = PREFIX_FRAMES
        block_frames = max(1, min(BLOCK_FRAMES, (1024 * 1024) // (8 * channels)))
        while remaining:
            values = audio.read(min(remaining, block_frames), dtype="float64", always_2d=True)
            if values.shape[0] == 0:
                break
            if values.ndim != 2 or values.shape[1] != channels or not np.isfinite(values).all():
                raise ValueError("invalid audio prefix")
            pcm.update(np.ascontiguousarray(values, dtype="<f8").tobytes())
            remaining -= values.shape[0]
        if remaining == PREFIX_FRAMES:
            raise ValueError("empty audio prefix")
    after_hash = file_sha256(path)
    if before != stat_identity(path) or before_hash != after_hash:
        raise UnstableAudioError
    return rate, channels, pcm.digest()


def training_records(names, index, cache, prefixes, fingerprints=None):
    records, counts = [], {"requested": len(names), "screened": 0, "decoded": 0,
                          "prefix_excluded": 0, "missing": 0, "ambiguous": 0,
                          "decode_errors": 0, "unstable_files": 0}
    for name in names:
        paths = index.get(name, [])
        if len(paths) != 1:
            counts["ambiguous" if paths else "missing"] += 1
            continue
        try:
            if prefix_key(paths[0]) not in prefixes:
                counts["prefix_excluded"] += 1
            else:
                records.append(decode_stable(paths[0], fingerprints))
                counts["decoded"] += 1
            counts["screened"] += 1
        except UnstableAudioError:
            counts["unstable_files"] += 1
        except (OSError, RuntimeError, ValueError):
            counts["decode_errors"] += 1
    return records, counts


def candidate_records(items, fetch, candidate_paths, index, cache=None, fingerprints=None):
    counts = {"expected": len(items), "decoded": 0, "source_missing": 0,
              "source_ambiguous": 0, "library_missing": 0, "library_ambiguous": 0,
              "source_errors": 0, "decode_errors": 0, "unstable_files": 0}
    records = []
    for item in items:
        name = item["name"]
        sources = fetch.get(name, []) if item["like"] else candidate_paths.get(name, [])
        if not sources:
            identity, error = None, "source_missing"
        elif len(sources) != 1 or len(fetch.get(name, [])) > 1 or len(candidate_paths.get(name, [])) > 1:
            identity, error = None, "source_ambiguous"
        else:
            try:
                paths = list(index.get(name, []))
                recorded = set(sources) | set(fetch.get(name, [])) | set(candidate_paths.get(name, []))
                for text in recorded:
                    path = Path(text).expanduser()
                    if path.is_absolute() and path.is_file() and not path.is_symlink():
                        resolved = path.resolve()
                        if resolved.name != name or resolved.suffix.lower() != ".mp3":
                            raise ValueError("recorded source is not an exact MP3 basename")
                        if all(resolved != other.resolve() for other in paths):
                            paths.append(resolved)
                identity, error = load_audio(name, {name: paths}, cache, fingerprints)
            except Exception:
                identity, error = None, "source_errors"
            if error == "missing":
                error = "library_missing"
            elif error == "ambiguous":
                error = "library_ambiguous"
        if error:
            counts[error] += 1
        else:
            counts["decoded"] += 1
        records.append({**item, "identity": identity, "error": error})
    return records, counts


def overlap_masks(candidates, personal, background, file_bytes=False):
    identity_key = (lambda row: row.file_sha256) if file_bytes else (lambda row: row.pcm_key)
    pset, bset = {identity_key(row) for row in personal}, {identity_key(row) for row in background}
    masks = {key: [] for key in ("personal_train", "background_train", "union", "both")}
    for row in candidates:
        identity = row["identity"]
        value = identity_key(identity) if identity is not None else None
        p, b = value in pset, value in bset
        masks["personal_train"].append(p)
        masks["background_train"].append(b)
        masks["union"].append(p or b)
        masks["both"].append(p and b)
    return masks


def overlap_counts(candidates, masks):
    return {group: {"targeted_rows": sum(mask),
                    "new_likes": sum(hit and row["like"] for hit, row in zip(mask, candidates)),
                    "fixed_top50": sum(hit and row["top50"] for hit, row in zip(mask, candidates))}
            for group, mask in masks.items()}


def internal_duplicates(candidates):
    """Count groups/excess rows only; do not select representatives or remove rows."""
    identities = [row["identity"] for row in candidates if row["identity"] is not None]
    result = {"checked_candidate_rows": len(identities)}
    for field, label in (("file_sha256", "file_bytes"), ("pcm_key", "pcm")):
        sizes = Counter(getattr(identity, field) for identity in identities)
        result[label] = {
            "unique_identities": len(sizes),
            "duplicate_groups": sum(size > 1 for size in sizes.values()),
            "rows_in_duplicate_groups": sum(size for size in sizes.values() if size > 1),
            "rows_beyond_first": sum(size - 1 for size in sizes.values()),
        }
    result["candidate_internal_rows_removed"] = 0
    return result


def row_counts(rows):
    positives = sum(row["like"] for row in rows)
    return {"candidate_rows": len(rows), "new_like_rows": positives,
            "unmarked_rows": len(rows) - positives,
            "frozen_top50_rows": sum(row["top50"] for row in rows)}


def central_summary(rows):
    """Frozen central score ranks, with half credit for tied positive-negative pairs."""
    order = sorted(rows, key=lambda row: (-row["score"], row["name"]))
    counts = row_counts(rows)
    positives, negatives = counts["new_like_rows"], counts["unmarked_rows"]
    blocks = {}
    for row in rows:
        if not math.isfinite(row["score"]):
            raise ValueError("non-finite reporting score")
        block = blocks.setdefault(row["score"], [0, 0])
        block[0 if row["like"] else 1] += 1
    lower_negatives, concordant = 0, 0.0
    for score in sorted(blocks):
        pos, neg = blocks[score]
        concordant += pos * (lower_negatives + neg / 2)
        lower_negatives += neg
    return {**counts,
            "original_center_auc_vs_unmarked": (
                concordant / (positives * negatives) if positives and negatives else None),
            "original_center_top50_new_like_hits": (
                sum(row["like"] for row in order[:TOP_K]) if len(rows) >= TOP_K else None)}


def full_pool_metrics(candidates, personal, background, pcounts, bcounts, ccounts):
    checked = [row for row in candidates if row["identity"] is not None]
    unchecked = [row for row in candidates if row["identity"] is None]
    masks = overlap_masks(checked, personal, background)
    complete = {"personal_train": pcounts["screened"] == pcounts["requested"],
                "background_train": bcounts["screened"] == bcounts["requested"]}
    complete["union"] = all(complete.values())
    removals = {}
    for group in ("personal_train", "background_train", "union"):
        removed = [row for row, hit in zip(checked, masks[group]) if hit]
        retained = [row for row, hit in zip(checked, masks[group]) if not hit]
        summary = central_summary(retained)
        removals[group] = {
            "training_sources_complete": complete[group],
            "conditional_on_checked_training_sources": not complete[group],
            "cross_train_removed": row_counts(removed),
            "checked_candidates_after_removal": summary,
            "full_pool_after_removal": summary if not unchecked else None,
        }
    return {
        "candidate_sources_complete": not unchecked,
        "training_sources_complete": complete["union"],
        "full_pool_before_removal": central_summary(candidates),
        "checked_candidates_before_removal": central_summary(checked),
        "unchecked_candidates": {
            **row_counts(unchecked),
            "reasons": {key: value for key, value in ccounts.items()
                        if key not in ("expected", "decoded")},
        },
        "after_checked_train_removal": removals,
        "candidate_internal_rows_removed": 0,
        "interpretation": (
            "November new_like versus unmarked; central scores unchanged. "
            "After-removal metrics exclude unchecked candidates. Full-pool after metrics "
            "are null unless every candidate is checked; missing training sources make "
            "the corresponding exclusion conditional on checked training sources. "
            "Candidate-internal duplicates remain in all ranking denominators. "
            "Top-50 hits are null below 50 rows; AUC is null without both classes."
        ),
    }


def rank_summary(candidates, keep):
    rows = [row for row, include in zip(candidates, keep) if include]
    order = sorted(rows, key=lambda row: (-row["score"], row["name"]))
    ranks = {row["name"]: rank for rank, row in enumerate(order, 1)}
    positives = [ranks[row["name"]] for row in order if row["like"]]
    return {"targeted_rows": len(rows), "positive_rows": len(positives),
            "median_positive_rank": statistics.median(positives) if positives else None,
            "positive_hits_top10": sum(rank <= 10 for rank in positives),
            "positive_hits_top50": sum(rank <= TOP_K for rank in positives)}, ranks


def append_wav_comment(source, target, comment):
    data = bytearray(Path(source).read_bytes())
    text = comment.encode("ascii") + b"\0"
    payload = b"INFOICMT" + struct.pack("<I", len(text)) + text
    if len(text) % 2:
        payload += b"\0"
    data.extend(b"LIST" + struct.pack("<I", len(payload)) + payload)
    struct.pack_into("<I", data, 4, len(data) - 8)
    Path(target).write_bytes(data)


def run_audit(library_root, all_candidates=False, cache_path=None):
    personal_names = split_members(PERSONAL / "split.json", "train")
    background_names = split_members(BACKGROUND / "split.json", "background_train")
    if set(personal_names) & set(background_names):
        raise ValueError("training splits overlap")
    items = candidate_pool(all_candidates)
    index = library_index(library_root)
    decoded_sources = {}
    with (FingerprintCache(cache_path) if cache_path is not None else nullcontext()) as fingerprints:
        candidates, ccounts = candidate_records(
            items, fetch_paths(FETCH), recorded_candidate_paths(CENTRAL_CANDIDATES),
            index, decoded_sources, fingerprints)
        prefixes = {prefix_key(Path(path), identity.file_sha256)
                    for path, (identity, _error) in decoded_sources.items() if identity is not None}
        personal, pcounts = training_records(personal_names, index, decoded_sources, prefixes, fingerprints)
        background, bcounts = training_records(background_names, index, decoded_sources, prefixes, fingerprints)
        cache_counts = dict(fingerprints.counts) if fingerprints is not None else None
    pcm_masks = overlap_masks(candidates, personal, background)
    pcm = overlap_counts(candidates, pcm_masks)
    byte_matches = overlap_counts(candidates, overlap_masks(candidates, personal, background, True))
    complete = (pcounts["screened"] == EXPECTED_TRAIN and bcounts["screened"] == EXPECTED_TRAIN
                and ccounts["decoded"] == len(items))
    ranks = {"scope": "targeted subset only; no replacement from the unaudited pool",
             "status": "complete" if complete else "conditional on successfully checked training sources",
             "training_complete": pcounts["screened"] == EXPECTED_TRAIN and bcounts["screened"] == EXPECTED_TRAIN}
    if not all_candidates and ccounts["decoded"] == len(items):
        before, before_ranks = rank_summary(candidates, [True] * len(candidates))
        ranks["before_exclusion"] = before
        ranks["after_exclusion"] = {}
        for side in ("personal_train", "background_train", "union"):
            after, after_ranks = rank_summary(candidates, [not hit for hit in pcm_masks[side]])
            shifts = [before_ranks[row["name"]] - after_ranks[row["name"]]
                      for row in candidates if row["like"] and row["name"] in after_ranks]
            ranks["after_exclusion"][side] = {
                **after, "median_rank_improvement_for_retained_likes":
                    statistics.median(shifts) if shifts else None}
    else:
        ranks["status"] = "targeted candidate sources incomplete; ranks withheld"
    report = {
        "audit": "exact original-MP3 file and decoded-PCM overlap; aggregate only",
        "pool": {"full_pool_denominator": EXPECTED_POOL, "new_likes_expected": EXPECTED_LIKES,
                 "full_pool_unmarked": EXPECTED_POOL - EXPECTED_LIKES,
                 "frozen_central_top50_expected": TOP_K,
                 "positives_also_in_fixed_top50": sum(row["like"] and row["top50"] for row in items),
                 "targeted_subset_expected": len(items), "unaudited_pool_rows": EXPECTED_POOL - len(items),
                 "targeted_subset_decoded": ccounts["decoded"],
                 "candidate_errors": {key: value for key, value in ccounts.items()
                                      if key != "expected"}},
        "targeted_coverage": {name: {
            "expected": sum(bool(row[field]) for row in candidates),
            "decoded": sum(bool(row[field]) and row["identity"] is not None for row in candidates),
            "errors": {key: sum(bool(row[field]) and row["error"] == key for row in candidates)
                       for key in ccounts if key not in ("expected", "decoded")}}
            for name, field in (("new_likes", "like"), ("fixed_top50", "top50"))},
        "status": "complete" if complete else "partial; hits are observed lower bounds",
        "training_coverage": {"personal_train": pcounts, "background_train": bcounts},
        "pcm_identity_hits": pcm, "byte_identical_file_hits": byte_matches,
        "candidate_internal_duplicates": internal_duplicates(candidates),
        "limited_subset_rank_effects": ranks,
        "identity": "PCM SHA-256 over C-order little-endian float64; equality also requires native sample rate, channels, and frames read",
        "decoder": {"soundfile": sf.__version__, "libsndfile": sf.__libsndfile_version__},
        "limits": ["No resampling, normalization, duration exclusion, rescoring, or full-pool AUC.",
                   "Ranks are restricted to the 15 positives plus fixed central Top-50 subset.",
                    "Missing, ambiguous, unstable, or undecodable sources are counted, never treated as non-matches."],
    }
    if all_candidates:
        report["pool"]["all_candidates_expected"] = report["pool"].pop("targeted_subset_expected")
        report["pool"]["all_candidates_decoded"] = report["pool"].pop("targeted_subset_decoded")
        for section in ("pcm_identity_hits", "byte_identical_file_hits"):
            for counts in report[section].values():
                counts["all_candidate_rows"] = counts.pop("targeted_rows")
        del report["limited_subset_rank_effects"]
        report["full_pool_central_metrics"] = full_pool_metrics(
            candidates, personal, background, pcounts, bcounts, ccounts)
        report["limits"] = [
            "No resampling, normalization, duration exclusion, or rescoring.",
            "All November candidates requested; labels and central scores do not select identity matches or removals.",
            "Missing, ambiguous, unstable, or undecodable candidates are separate from training coverage.",
            "Missing training sources make exclusion conditional on checked sources.",
            "Current PCM identity cannot reconstruct historical training bytes or rule out alternate encodings of the same recording.",
        ]
    if cache_counts is not None:
        report["fingerprint_cache"] = {"enabled": True, **cache_counts}
    return report


def synthetic_checks():
    """Tiny fixtures test metadata-only changes, PCM identity, and aggregate ranks."""
    with tempfile.TemporaryDirectory(prefix=".pcm-fixtures-", dir=HERE) as temp:
        root = Path(temp)
        samples = np.array([[-0.5], [0.25], [0.75], [0.0]], dtype=np.float64)
        pcm16, floating = root / "pcm16.wav", root / "float.wav"
        sf.write(pcm16, samples, 22050, subtype="PCM_16")
        sf.write(floating, samples, 22050, subtype="FLOAT")
        original, alternate = decode_stable(pcm16), decode_stable(floating)
        assert original.pcm_key == alternate.pcm_key
        assert original.file_sha256 != alternate.file_sha256
        tagged = root / "tagged.wav"
        append_wav_comment(pcm16, tagged, "synthetic metadata")
        tagged_id = decode_stable(tagged)
        assert tagged_id.pcm_key == original.pcm_key
        assert tagged_id.file_sha256 != original.file_sha256
        identical = root / "copy.wav"
        shutil.copyfile(pcm16, identical)
        copied = decode_stable(identical)
        assert copied.file_sha256 == original.file_sha256 and copied.pcm_key == original.pcm_key
        rate = root / "rate.wav"
        sf.write(rate, samples, 44100, subtype="PCM_16")
        assert decode_stable(rate).pcm_sha256 == original.pcm_sha256
        assert decode_stable(rate).pcm_key != original.pcm_key
        length = root / "length.wav"
        sf.write(length, np.vstack([samples, [[0.125]]]), 22050, subtype="PCM_16")
        assert decode_stable(length).frames != original.frames
        stereo = root / "stereo.wav"
        sf.write(stereo, np.repeat(samples, 2, axis=1), 22050, subtype="PCM_16")
        assert decode_stable(stereo).channels != original.channels
        database = root / "fingerprints.sqlite"
        with FingerprintCache(database) as fingerprints:
            assert decode_stable(pcm16, fingerprints) == original
            assert decode_stable(identical, fingerprints) == original
            assert fingerprints.counts["hits"] == 1 and fingerprints.counts["writes"] == 1
        with FingerprintCache(database) as fingerprints:
            assert decode_stable(pcm16, fingerprints) == original
            sf.write(identical, -samples, 22050, subtype="PCM_16")
            assert decode_stable(identical, fingerprints).pcm_key != original.pcm_key
            assert fingerprints.counts["hits"] == 1 and fingerprints.counts["misses"] == 1
        rows = [{"name": f"synthetic-{i}", "like": i % 2 == 0, "score": float(4 - i),
                 "top50": True, "identity": identity}
                for i, identity in enumerate((original, alternate, copied, None))]
        duplicates = internal_duplicates(rows)
        assert duplicates["file_bytes"]["rows_beyond_first"] == 1
        assert duplicates["pcm"]["duplicate_groups"] == 1
        assert duplicates["pcm"]["rows_beyond_first"] == 2
        coverage = {"requested": 2, "screened": 1}
        metrics = full_pool_metrics(rows, [alternate], [], coverage, coverage,
                                    {"expected": 4, "decoded": 3, "source_missing": 1})
        union = metrics["after_checked_train_removal"]["union"]
        assert union["cross_train_removed"]["candidate_rows"] == 3
        assert union["conditional_on_checked_training_sources"]
        assert union["full_pool_after_removal"] is None
        assert metrics["unchecked_candidates"]["candidate_rows"] == 1
        assert central_summary(rows)["original_center_auc_vs_unmarked"] == 0.75
    other = AudioIdentity("b", "other", 22050, 1, 4)
    unmatched = AudioIdentity("c", "third", 22050, 1, 4)
    candidates = [
        {"name": "matched-like", "score": 1.0, "like": True, "top50": False,
         "identity": original},
        {"name": "matched-top", "score": 3.0, "like": False, "top50": True,
         "identity": other},
        {"name": "like", "score": 2.0, "like": True, "top50": False,
         "identity": unmatched},
    ]
    counts = overlap_counts(candidates, overlap_masks(candidates, [original, other], [other]))
    assert counts["personal_train"]["targeted_rows"] == 2
    assert counts["background_train"]["targeted_rows"] == 1
    assert counts["union"]["targeted_rows"] == 2 and counts["both"]["targeted_rows"] == 1
    before, before_ranks = rank_summary(candidates, [True] * 3)
    after, after_ranks = rank_summary(candidates, [False, False, True])
    assert before["positive_rows"] == 2 and after["positive_rows"] == 1
    assert before_ranks["like"] == 2 and after_ranks["like"] == 1
    return {"synthetic_checks": "passed"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library-root", type=Path,
                        help="original MP3 library root; basename lookup is exact")
    parser.add_argument("--output", type=Path, help="new aggregate JSON file; refuses overwrite")
    parser.add_argument("--all", dest="all_candidates", action="store_true",
                        help="audit all 1846 November candidates; default retains the targeted subset")
    parser.add_argument("--cache", type=Path,
                        help="optional private local SQLite fingerprint cache; full bytes verified on reuse")
    parser.add_argument("--self-test", action="store_true", help="synthetic fixtures only")
    args = parser.parse_args(argv)
    try:
        if args.output and args.output.exists():
            raise ValueError("output already exists")
        if args.self_test:
            report = synthetic_checks()
        else:
            if args.library_root is None:
                raise ValueError("library root is required")
            report = run_audit(args.library_root, all_candidates=args.all_candidates,
                               cache_path=args.cache)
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
