"""Compare warm, file-to-score latency for two diffusion settings."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from benchmark_window_rerank import scorer
from msclap_audio import AudioEmbedder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="+", type=Path)
    parser.add_argument("--window-budget", action="store_true", help="Compare three and fifteen windows at four diffusion steps")
    args = parser.parse_args()
    paths = args.audio
    encoder = AudioEmbedder(device="cuda")
    compute = scorer("RelativeDiff", torch.device("cuda"))
    four, single = (5, 15, 30, 50), (15,)
    if args.window_budget:
        for count in (3, 15):
            compute(encoder.embed_file(paths[0], blocks=count))
        for path in paths:
            timings = {3: [], 15: []}
            references = {}
            for count in (3, 15, 15, 3) * 2:
                torch.cuda.synchronize()
                start = perf_counter()
                x = encoder.embed_file(path, blocks=count)
                scores = compute(x)
                song_score = scores.mean()
                torch.cuda.synchronize()
                timings[count].append(perf_counter()-start)
                first_x, first_score = references.setdefault(count, (x, song_score))
                np.testing.assert_allclose(x, first_x, atol=1e-6, rtol=0)
                np.testing.assert_allclose(song_score, first_score, atol=1e-6, rtol=0)
            three = references[3][0]
            selected = references[15][0][[2,7,12]]
            print(path.name, "matched window cosines", (three*selected).sum(axis=1),
                  "max score discrepancy", np.max(np.abs(compute(three)-compute(selected))), flush=True)
            for count, times in timings.items():
                print(count, "seconds", times, "median", median(times), flush=True)
        return
    first = encoder.embed_file(paths[0])[None]
    for steps in (four, single):
        compute(first, timesteps=steps)
    for path in paths:
        observations = {four: [], single: []}
        refs = {}
        for steps in (four, single, single, four) * 2:
            torch.cuda.synchronize()
            start = perf_counter()
            x = encoder.embed_file(path)[None]
            torch.cuda.synchronize()
            encoded = perf_counter()
            score = compute(x, timesteps=steps).item()
            torch.cuda.synchronize()
            end = perf_counter()
            np.testing.assert_allclose(score, refs.setdefault(steps, score), atol=1e-6, rtol=0)
            observations[steps].append((encoded-start, end-encoded, end-start))
        for steps, values in observations.items():
            print(path.name, steps, "median encode/score/total",
                  [round(median(c), 4) for c in zip(*values)],
                  "total range", [round(f([v[2] for v in values]), 4) for f in (min, max)], flush=True)


if __name__ == "__main__":
    main()
