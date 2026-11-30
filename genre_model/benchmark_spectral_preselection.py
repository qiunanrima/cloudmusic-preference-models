"""Measure raw-file latency and score fidelity when choosing windows before CLAP."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from benchmark_window_rerank import scorer
from evaluate_chroma_boundaries import profile
from msclap_audio import AudioEmbedder


def main(paths):
    encoder = AudioEmbedder(device="cuda")
    compute = scorer("RelativeDiff", torch.device("cuda"))
    for path in paths:
        modes = ("full", "fixed", "spectral")
        references, timings = {}, {m: [] for m in modes}
        for repeat in range(-1, 3):
            for mode in modes[repeat:] + modes[:repeat]:
                torch.cuda.synchronize()
                start = perf_counter()
                idx = None
                if mode == "spectral":
                    features = profile(path)
                    idx = [i + (f @ f.T).sum(axis=0).argmax()
                           for i, f in zip((0, 5, 10), np.split(features, 3))]
                elif mode == "fixed":
                    idx = [2, 7, 12]
                x, offsets, _ = encoder.embed_file(path, blocks=15, block_indices=idx, return_offsets=True)
                scores = compute(x)
                torch.cuda.synchronize()
                elapsed = perf_counter() - start
                ref = references.setdefault(mode, (scores, offsets, idx))
                np.testing.assert_allclose(scores, ref[0], atol=1e-6, rtol=0)
                if repeat >= 0:
                    timings[mode].append(elapsed)
        full, starts, _ = references["full"]
        for mode, (scores, offsets, idx) in references.items():
            if idx is not None:
                np.testing.assert_array_equal(offsets, starts[idx])
            print(path.name, mode, "indices / seconds / abs mean error / same-window max discrepancy",
                  idx, np.round(timings[mode], 3), abs(scores.mean()-full.mean()),
                  np.max(abs(scores-full[idx])) if idx is not None else 0, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="+", type=Path)
    main(parser.parse_args().audio)
