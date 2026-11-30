"""Create one local fixed3 MAE fit; record and evaluate future verified audio."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack


HERE = Path(__file__).resolve().parent
LOCK = HERE / "outputs/prospective_fixed3_weights_20261201.private.json"
SCHEMA = "prospective-fixed3-weights-v1"
CUTOFF = datetime.fromisoformat("2026-12-02T00:00:00+08:00")
FIXED = [2, 7, 12]  # Zero based, on the original fifteen-window grid.
TRAIN_ROWS = 1846


class Invalid(ValueError):
    """Only constant, public-safe messages belong in this exception."""


class PublicParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "error: invalid command arguments; use --help\n")


def now():
    return datetime.now(timezone.utc)


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def is_sha(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def exact_key(value):
    if not isinstance(value, str) or not value or value != value.strip() or "\x00" in value:
        raise Invalid("invalid exact key")
    return value  # No basename extraction, case folding, or Unicode normalization.


def date(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise Invalid("timestamps require an explicit timezone")
    return stamp


def finite_array(value, shape):
    value = np.asarray(value)
    if value.shape != shape or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
        raise Invalid("invalid shape or non-finite numeric input")
    return value


def array_sha(value):
    """Bind dtype, shape, and actual C-order bytes, before scoring casts."""
    value = np.ascontiguousarray(value)
    return digest(json_bytes([value.dtype.str, list(value.shape)]) + b"\n" + value.tobytes())


def input_sha(value):
    value = finite_array(value, (15, 1024))
    if not np.allclose(np.linalg.norm(value.astype(np.float64), axis=1), 1,
                       rtol=0, atol=1e-5):
        raise Invalid("expected unit audio embeddings")
    return array_sha(value)


def weights_array(value):
    weights = finite_array(value, (3,)).astype(np.float64)
    if (weights < 0).any() or (weights > 1).any() or abs(weights.sum() - 1) > 1e-12:
        raise Invalid("invalid simplex weights")
    return weights


def metrics(scores, weights):
    scores = finite_array(scores, (len(scores), 15)).astype(np.float64)
    if not len(scores):
        raise Invalid("empty score pool")
    weights = weights_array(weights)
    with np.errstate(over="raise", invalid="raise"):
        target, selected = scores.mean(axis=1), scores[:, FIXED]
        equal = selected.mean(axis=1)
        fitted = equal if np.array_equal(weights, np.full(3, 1 / 3)) else selected @ weights
        values = [float(np.abs(equal - target).mean()), float(np.abs(fitted - target).mean())]
    if not np.isfinite(values).all():
        raise Invalid("non-finite MAE")
    return {"equal_mae": values[0], "fitted_mae": values[1],
            "fitted_minus_equal_mae": values[1] - values[0]}


def fit_weights(scores):
    """One global simplex LP: minimize sum(t), -t <= Xw-y <= t."""
    scores = finite_array(scores, (len(scores), 15)).astype(np.float64)
    if not len(scores):
        raise Invalid("empty training pool")
    x, y = scores[:, FIXED], scores.mean(axis=1)
    finite_array(y, (len(scores),))
    n = len(y)
    slack = -eye(n, format="csr")
    constraints = vstack([hstack([csr_matrix(x), slack]),
                          hstack([csr_matrix(-x), slack])], format="csr")
    equality = csr_matrix(([1., 1., 1.], ([0, 0, 0], [0, 1, 2])), shape=(1, n + 3))
    result = linprog(np.r_[np.zeros(3), np.full(n, 1 / n)], A_ub=constraints,
                     b_ub=np.r_[y, -y], A_eq=equality, b_eq=[1.],
                     bounds=[(0, 1)] * 3 + [(0, None)] * n, method="highs")
    if not result.success or not np.isfinite(result.x).all():
        raise Invalid("MAE linear program failed")
    weights = result.x[:3]
    if weights.min() < -1e-9 or abs(weights.sum() - 1) > 1e-9:
        raise Invalid("MAE linear program returned invalid weights")
    weights = weights_array(np.maximum(weights, 0) / np.maximum(weights, 0).sum())
    report = metrics(scores, weights)
    if report["fitted_mae"] > report["equal_mae"] + 1e-9:
        raise Invalid("MAE linear program is worse than the feasible baseline")
    return weights


def load_training():
    # Heavy/local imports are restricted to real runs, never import/help/tests.
    from check_discovery_window_cohesion import OUT, outside_windows

    archive = OUT / "outside_ar_diffusion_full_20261130.npz"
    archive_sha = file_sha(archive)
    with np.load(archive, allow_pickle=False) as data:
        keys, labels, scores = (data[k] for k in ("files", "new_like", "diffusion"))
    if keys.shape != (TRAIN_ROWS,) or keys.dtype.kind != "U":
        raise Invalid("expected the original 1846 exact candidate keys")
    labels = finite_array(labels, (TRAIN_ROWS,)) if labels.dtype.kind != "b" else labels
    if labels.shape != (TRAIN_ROWS,) or not np.isin(labels, [0, 1]).all():
        raise Invalid("invalid cache-routing labels")
    scores = finite_array(scores, (TRAIN_ROWS, 15))
    names = [exact_key(k) for k in keys.tolist()]
    if len(set(names)) != TRAIN_ROWS:
        raise Invalid("repeated training keys")
    order = np.argsort(keys, kind="stable")
    keys, labels, scores = keys[order], labels[order], scores[order]
    hashes = [input_sha(x) for x in outside_windows(keys, labels)]
    if len(hashes) != TRAIN_ROWS or file_sha(archive) != archive_sha:
        raise Invalid("training archive changed or input count differs")
    return keys.tolist(), scores, hashes, archive_sha


def scorer_identity(device):
    """Hash the assets actually used by the existing RelativeDiff/audio loaders."""
    import torch
    from huggingface_hub import hf_hub_download
    import msclap_audio as audio
    from export_128k_comparison import DIRS

    audio._audio_import_compat()
    import msclap

    assets = {"features": DIRS["conditional_diffusion"] / "features.joblib",
              "personal_model": DIRS["conditional_diffusion"] / "model.pt",
              "background_model": DIRS["diffusion_background"] / "model.pt",
              "personal_metadata": DIRS["conditional_diffusion"] / "metrics.json",
              "background_metadata": DIRS["diffusion_background"] / "metrics.json",
              "audio_checkpoint": Path(hf_hub_download(
                  "microsoft/msclap", "CLAP_weights_2023.pth", local_files_only=True)),
              "audio_config": Path(msclap.__file__).parent / "configs/config_2023.yml"}
    hashes = {key: file_sha(path) for key, path in assets.items()}
    checkpoints = [torch.load(assets[k], map_location="cpu", weights_only=True)
                   for k in ("personal_model", "background_model")]
    metadata = [json.loads(assets[k].read_text(encoding="utf-8-sig"))
                for k in ("personal_metadata", "background_metadata")]
    steps = checkpoints[0]["steps"]
    if (type(steps) is not int or steps <= 50 or audio.DIM != 1024
            or any(c["steps"] != steps or m["preprocess_id"] != audio.PREPROCESS_ID
                   or c.get("preprocess_id", audio.PREPROCESS_ID) != audio.PREPROCESS_ID
                   for c, m in zip(checkpoints, metadata, strict=True))):
        raise Invalid("model schedule or preprocessing mismatch")
    bitrate = (os.environ.get("MSCLAP_TRANSCODE_BITRATE") or
               audio._current_cache_settings().get("transcode_bitrate_kbps"))
    bitrate = int(bitrate) if bitrate else None
    if bitrate is not None and bitrate <= 0:
        raise Invalid("invalid transcode bitrate")
    if bitrate:
        executable = shutil.which("ffmpeg")
        if not executable:
            raise Invalid("transcoding requires ffmpeg")
        hashes["ffmpeg"] = file_sha(executable)
    sources = ("prospective_fixed3_weights.py", "benchmark_window_rerank.py", "msclap_audio.py",
               "train_conditional_diffusion.py", "preference_knn.py", "export_128k_comparison.py")
    hashes.update({name: file_sha(HERE / name) for name in sources})
    if any(file_sha(path) != hashes[key] for key, path in assets.items()):
        raise Invalid("scorer assets changed during inspection")
    config = {"model": "RelativeDiff", "timesteps": [5, 15, 30, 50], "repeats": 8,
              "seed": 2026, "absolute": False, "antithetic": False, "repeat_offset": 0,
              "batch_size": 256, "noise_schedule_steps": steps, "device": device,
              "torch_threads": 4, "preprocess_id": audio.PREPROCESS_ID,
              "transcode_bitrate_kbps": bitrate, "sample_rate": 44100, "mono": True,
              "window_seconds": 7, "short_audio": "repeat", "peak_scaling": False,
              "grid": "block_offsets:15 equal-duration midpoints; clip after short repeat",
              "blocks": 15, "fixed_indices": FIXED, "embedding": "float32 unit rows"}
    packages = {p: version(p) for p in ("numpy", "scipy", "torch", "joblib", "librosa",
                                      "soundfile", "msclap", "torchlibrosa", "soxr")}
    hardware = {"torch_cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
                "cudnn": torch.backends.cudnn.version() if device == "cuda" else None}
    return {"asset_sha256": hashes, "config": config, "packages": packages, "hardware": hardware}


def public_freeze(data, sha):
    training = data["training"]
    return {"freeze_sha256": sha, "frozen_at": data["frozen_at"], "cutoff": data["cutoff"],
            "source_rows": len(training["keys"]), "fit_rows": training["fit_rows"],
            "duplicate_inputs_excluded": len(training["keys"]) - training["fit_rows"],
            "training_sha256": training["sha256"], "scorer_sha256": digest(json_bytes(data["scorer"])),
            "asset_sha256": data["scorer"]["asset_sha256"], "config": data["scorer"]["config"],
            "weights": data["weights"], "training_mae": training["mae"]}


def freeze(lock=LOCK, device="cuda"):
    lock = Path(lock)
    if lock.exists():
        raise Invalid("freeze already exists; create-only")
    if now() >= CUTOFF:
        raise Invalid("freeze must be created before the December 2 cutoff")
    identity = scorer_identity(device)
    keys, scores, hashes, archive_sha = load_training()
    # Hash all 1846 rows; fit one row per exact input, first sorted key wins.
    keep, seen = [], set()
    for i, sha in enumerate(hashes):
        if sha not in seen:
            keep.append(i)
            seen.add(sha)
    weights = fit_weights(scores[keep])
    training = {"keys": keys, "input_sha256": hashes, "fit_rows": len(keep),
                "sha256": {"archive": archive_sha, "keys": digest(json_bytes(keys)),
                           "scores": array_sha(scores), "inputs": digest(json_bytes(hashes))},
                "mae": metrics(scores[keep], weights)}
    if scorer_identity(device) != identity:
        raise Invalid("scorer assets or configuration changed")
    stamp = now()
    if stamp >= CUTOFF:
        raise Invalid("freeze crossed the December 2 cutoff")
    data = {"schema": SCHEMA, "frozen_at": stamp.isoformat(), "cutoff": CUTOFF.isoformat(),
            "scorer": identity, "training": training, "weights": weights.tolist()}
    payload = json_bytes(data) + b"\n"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("xb") as stream:
        stream.write(payload)
    return public_freeze(data, digest(payload))


def read_freeze(lock, expected):
    payload = Path(lock).read_bytes()
    if not is_sha(expected) or digest(payload) != expected:
        raise Invalid("freeze disagrees with the supplied public SHA256")
    data = json.loads(payload)
    if (data["schema"] != SCHEMA or data["cutoff"] != CUTOFF.isoformat()
            or date(data["frozen_at"]) >= CUTOFF):
        raise Invalid("invalid freeze protocol or date")
    weights_array(data["weights"])
    training = data["training"]
    keys, hashes = training["keys"], training["input_sha256"]
    if (len(keys) != TRAIN_ROWS or keys != sorted(set(exact_key(k) for k in keys))
            or len(hashes) != TRAIN_ROWS or not all(is_sha(h) for h in hashes)
            or training["fit_rows"] != len(set(hashes))
            or training["sha256"]["keys"] != digest(json_bytes(keys))
            or training["sha256"]["inputs"] != digest(json_bytes(hashes))):
        raise Invalid("invalid frozen training identities")
    return data


def validate_entries(entries, data, end):
    keys, paths, hashes = set(data["training"]["keys"]), set(), set()
    lower = max(CUTOFF, date(data["frozen_at"]))
    if end <= lower:
        raise Invalid("future audio requires a time after the cutoff and freeze")
    for entry in entries:
        if set(entry) != {"key", "path", "observed_at", "audio_sha256"}:
            raise Invalid("invalid audio manifest fields")
        key, sha = exact_key(entry["key"]), entry["audio_sha256"]
        if key in keys:
            raise Invalid("repeated key or key present in training")
        if not is_sha(sha) or sha in hashes:
            raise Invalid("invalid or repeated audio SHA256")
        if not lower < date(entry["observed_at"]) <= end:
            raise Invalid("audio observation must follow freeze and cutoff, and precede evaluation")
        path = Path(entry["path"])
        if not path.is_absolute() or path.resolve() in paths or not path.is_file():
            raise Invalid("audio requires a unique existing absolute local path")
        if file_sha(path) != sha:
            raise Invalid("audio bytes disagree with the observation SHA256")
        keys.add(key)
        paths.add(path.resolve())
        hashes.add(sha)


def manifest_entries(payload):
    return [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]


def record(audio, key, manifest, expected, lock=LOCK):
    data = read_freeze(lock, expected)
    audio, manifest = Path(audio).resolve(), Path(manifest)
    original = manifest.read_bytes() if manifest.exists() else b""
    entries = manifest_entries(original)
    sha = file_sha(audio)
    stamp = now()
    entry = {"key": exact_key(key), "path": str(audio), "observed_at": stamp.isoformat(),
             "audio_sha256": sha}
    validate_entries([*entries, entry], data, stamp)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    # Single-writer append, checking the prefix again before writing.
    with manifest.open("a+b") as stream:
        stream.seek(0)
        if stream.read() != original:
            raise Invalid("manifest changed during recording")
        stream.write((b"\n" if original and not original.endswith(b"\n") else b"")
                     + json_bytes(entry) + b"\n")
    return {"freeze_sha256": expected, "recorded_rows": len(entries) + 1,
            "manifest_sha256": file_sha(manifest)}


def live_scorer(device):
    import torch
    from benchmark_window_rerank import scorer
    from msclap_audio import AudioEmbedder

    torch.set_num_threads(4)
    return AudioEmbedder(device=device), scorer("RelativeDiff", torch.device(device))


def evaluate(manifest, expected, lock=LOCK, device="cuda"):
    data = read_freeze(lock, expected)  # Mandatory public hash, before scoring/loading audio.
    payload = Path(manifest).read_bytes()
    entries = manifest_entries(payload)
    if not entries:
        raise Invalid("empty future manifest")
    validate_entries(entries, data, now())
    if scorer_identity(device) != data["scorer"]:
        raise Invalid("scorer assets or configuration differ from freeze")
    encoder, compute = live_scorer(device)
    if scorer_identity(device) != data["scorer"]:
        raise Invalid("scorer assets changed while loading")
    config = data["scorer"]["config"]
    scores, hashes = [], []
    seen = set(data["training"]["input_sha256"])
    for entry in sorted(entries, key=lambda e: e["key"]):
        source = Path(entry["path"])
        # Decode an immutable verified copy, closing the hash/decode race.
        with tempfile.TemporaryDirectory(prefix="fixed3_audio_", dir=Path(manifest).resolve().parent) as folder:
            snapshot = Path(folder) / ("audio" + source.suffix)
            shutil.copyfile(source, snapshot)
            if file_sha(snapshot) != entry["audio_sha256"]:
                raise Invalid("audio changed before decoding")
            x = encoder.embed_file(snapshot, blocks=15)
            sha = input_sha(x)
            if sha in seen:
                raise Invalid("audio inputs repeat training or another evaluation row")
            seen.add(sha)
            hashes.append(sha)
            values = compute(x, repeats=config["repeats"], seed=config["seed"],
                             timesteps=tuple(config["timesteps"]), absolute=config["absolute"],
                             antithetic=config["antithetic"], repeat_offset=config["repeat_offset"])
            scores.append(finite_array(values, (15,)))
        if file_sha(source) != entry["audio_sha256"]:
            raise Invalid("source audio changed during evaluation")
    if scorer_identity(device) != data["scorer"] or Path(manifest).read_bytes() != payload:
        raise Invalid("scorer or manifest changed during evaluation")
    scores = np.stack(scores)
    return {"freeze_sha256": expected, "manifest_sha256": digest(payload), "rows": len(scores),
            "inputs_sha256": digest(json_bytes(hashes)), "scores_sha256": array_sha(scores),
            "weights": data["weights"], "evaluation_mae": metrics(scores, data["weights"])}


def main(argv=None):
    parser = PublicParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("freeze", "record", "evaluate"):
        p = sub.add_parser(command)
        p.add_argument("--freeze-file", type=Path, default=LOCK, help="Private local freeze; never publish it")
        if command != "record":
            p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        if command != "freeze":
            p.add_argument("--expected-freeze-sha256", required=True, help="Previously published freeze SHA256")
            p.add_argument("--manifest", type=Path, required=True, help="Private local audio JSONL")
        if command == "record":
            p.add_argument("audio", type=Path)
            p.add_argument("--key", required=True)
    args = parser.parse_args(argv)
    try:
        # Upstream decoder/model diagnostics can contain private paths.
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            if args.command == "freeze":
                report = freeze(args.freeze_file, args.device)
            elif args.command == "record":
                report = record(args.audio, args.key, args.manifest,
                                args.expected_freeze_sha256, args.freeze_file)
            else:
                report = evaluate(args.manifest, args.expected_freeze_sha256,
                                  args.freeze_file, args.device)
        print(json_bytes(report).decode("utf-8"))
        return 0
    except Exception as exc:
        message = str(exc) if isinstance(exc, Invalid) else "local input or scorer failure; no result produced"
        print("error: " + message, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
