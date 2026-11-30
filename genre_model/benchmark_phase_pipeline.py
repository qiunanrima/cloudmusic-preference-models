"""Aggregate warm CUDA costs for fixed3, audio-selected phase, and full15."""
import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch


MODES = ("fixed3", "adaptive_phase", "full15")
FIXED = np.array([2, 7, 12])
ROUNDS = 3
ATOL = 1e-6


def stamp():
    torch.cuda.synchronize()
    return perf_counter()


def choose_files(directory, seed):
    if not directory.is_dir():
        raise ValueError("Expected an MP3 directory")
    paths = sorted((p for p in directory.rglob("*")
                    if p.suffix.lower() == ".mp3" and p.is_file()),
                   key=lambda p: (p.relative_to(directory).as_posix().casefold(),
                                  p.relative_to(directory).as_posix()))
    if len(paths) < 3:
        raise ValueError("At least three MP3 files are required")
    return random.Random(seed).sample(paths, 3)


@contextmanager
def encoder_stages(encoder):
    """Time native boundaries; restore both wrappers even on failure (serial only)."""
    import librosa

    elapsed = {"decoded": 0., "load": 0.}

    def instrument(key, original):
        def call(*args, **kwargs):
            start = stamp()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed[key] += stamp() - start
        return call

    with patch.object(librosa, "load", instrument("load", librosa.load)), \
            patch.object(encoder, "_embed_file_decoded",
                         instrument("decoded", encoder._embed_file_decoded)):
        yield elapsed


def tail(x, mode, compute, select_audio_phase):
    start = stamp()
    indices = (FIXED if mode == "fixed3" else
               np.array([0, 5, 10]) + select_audio_phase(x)[0]
               if mode == "adaptive_phase" else np.arange(15))
    selected = x if len(x) == len(indices) else x[indices]
    packed = stamp()
    values = compute(selected)  # Keep RelativeDiff defaults, including its noise seed.
    score = float(values.mean())
    end = stamp()
    return (indices, values, score), {"wall_s": end - start,
                                     "select_s": packed - start,
                                     "diffusion_s": end - packed}


def pipeline(encoder, path, mode, elapsed, compute, select_audio_phase):
    elapsed.update(decoded=0., load=0.)
    start = stamp()
    x = encoder.embed_file(path, blocks=15,
                          block_indices=FIXED if mode == "fixed3" else None)
    encoded = stamp()
    result, times = tail(x, mode, compute, select_audio_phase)
    end = stamp()
    embed = elapsed["decoded"] - elapsed["load"]
    # The outer remainder includes optional ffmpeg and its temporary-file work.
    return result, dict(times, wall_s=end - start, embed_s=embed,
                        decode_transcode_s=encoded - start - embed)


def verify(result, reference, summary):
    indices, values, score = result
    expected = reference[indices]
    error = max(float(np.max(np.abs(values - expected))),
                abs(score - float(expected.mean())))
    equal = (np.isfinite(values).all() and np.isfinite(expected).all()
             and np.isfinite(score)
             and np.allclose(values, expected, rtol=0, atol=ATOL)
             and np.isclose(score, expected.mean(), rtol=0, atol=ATOL))
    summary["checks"] += 1
    summary["passed"] = bool(summary["passed"] and equal)
    previous = summary["max_abs_score_error"]
    summary["max_abs_score_error"] = (max(previous, error)
                                      if previous is not None and np.isfinite(error) else None)


def benchmark(directory, seed):
    paths = choose_files(directory, seed)
    # Lazy imports keep CLI help independent of model/cache initialization.
    from benchmark_window_rerank import scorer
    from check_audio_phase_selection import select_audio_phase
    from msclap_audio import AudioEmbedder

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(4)
    encoder = AudioEmbedder(device="cuda")
    compute = scorer("RelativeDiff", torch.device("cuda"))
    samples = {lane: {m: [] for m in MODES} for lane in ("file", "cache_hit")}
    equality = {lane: {m: {"checks": 0, "passed": True, "max_abs_score_error": 0.}
                       for m in MODES} for lane in samples}
    with encoder_stages(encoder) as elapsed:
        for path in paths:  # Never batch songs or overlap CPU/GPU work.
            resident = encoder.embed_file(path, blocks=15)
            reference = compute(resident)
            # Warm every encoder/scorer shape and both complete paths per file.
            for mode in MODES:
                result, _ = pipeline(encoder, path, mode, elapsed, compute, select_audio_phase)
                verify(result, reference, equality["file"][mode])
                result, _ = tail(resident, mode, compute, select_audio_phase)
                verify(result, reference, equality["cache_hit"][mode])
            for rotation in range(ROUNDS):
                order = MODES[rotation:] + MODES[:rotation]
                for mode in order:
                    result, times = pipeline(encoder, path, mode, elapsed, compute,
                                             select_audio_phase)
                    samples["file"][mode].append(times)
                    verify(result, reference, equality["file"][mode])
                for mode in order:
                    # CPU numpy vectors are already resident; no np.load/disk cache read.
                    result, times = tail(resident, mode, compute, select_audio_phase)
                    samples["cache_hit"][mode].append(times)
                    verify(result, reference, equality["cache_hit"][mode])
    medians = {lane: {m: {k: float(np.median([r[k] for r in rows]))
                          for k in rows[0]} for m, rows in modes.items()}
               for lane, modes in samples.items()}
    return {"seed": seed, "files": 3, "rounds": ROUNDS, "samples_per_mode": 9,
            "cuda_device": torch.cuda.get_device_name(),
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cache_hit_disk_loading": "excluded; already-resident CPU numpy vectors",
            "median_seconds": medians, "score_equality_atol": ATOL,
            "score_equality_rtol": 0, "score_equality": equality}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=2026,
                        help="MP3 sampling seed; does not change RelativeDiff's seed")
    args = parser.parse_args(argv)
    try:
        # Suppress dependency progress, warnings and exceptions containing song paths.
        with open(os.devnull, "w") as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
            report = benchmark(args.directory, args.seed)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    except Exception as exc:
        print(f"Benchmark failed ({type(exc).__name__}); file details suppressed.",
              file=sys.stderr)
        return 1
    return int(not all(s["passed"] for modes in report["score_equality"].values()
                       for s in modes.values()))


if __name__ == "__main__":
    raise SystemExit(main())
