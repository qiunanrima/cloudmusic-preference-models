"""Paired file-to-ranking timing with a shared, freshly measured encoder stage."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from benchmark_variable_window_budget import layout, scorer
from msclap_audio import AudioEmbedder


def main(paths):
    assert len(paths) >= 2 and len(paths) % 2 == 0
    names = np.array([p.name for p in paths])
    assert len(set(names)) == len(paths)
    torch.set_num_threads(4)
    encoder = AudioEmbedder(device="cuda")
    compute = scorer("RelativeDiff", torch.device("cuda"))
    modes = ["full", "four", "adaptive"]
    totals = {m: [] for m in modes}
    expected = {}
    for round_id in range(-1, 3):
        torch.cuda.synchronize()
        start = perf_counter()
        x = np.stack([encoder.embed_file(path, blocks=15) for path in paths])
        torch.cuda.synchronize()
        encoded = perf_counter() - start
        for mode in modes[round_id:] + modes[:round_id]:
            start = perf_counter()
            owner, win, weight = layout(x, names, mode)
            per_win = compute(x[owner, win])
            scores = np.bincount(owner, weights=per_win*weight)
            ranking = np.lexsort((names, -scores))
            torch.cuda.synchronize()
            tail = perf_counter() - start
            np.testing.assert_allclose(scores, expected.setdefault(mode, scores), atol=1e-6, rtol=0)
            if round_id >= 0:
                totals[mode].append((encoded, tail, encoded + tail))
                print(round_id, mode, "windows / encode / score+rank / total",
                      len(win), encoded, tail, encoded+tail, "order", ranking.tolist(), flush=True)
    print("medians", {k: np.median(v, axis=0).tolist() for k, v in totals.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="+", type=Path)
    main(parser.parse_args().audio)
