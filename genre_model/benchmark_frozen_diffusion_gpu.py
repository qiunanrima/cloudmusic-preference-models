"""Time both frozen diffusion rankings on cached center windows."""
import hashlib
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch

from benchmark_window_rerank import scorer
from cache_liked_windows import CACHE
from prospective_outside import LOCK


def main():
    raw = LOCK.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "b1f854e5bd42c75c52f3e2bed84ea1f83d7659c5b0c45d19312168d884dc392d"
    rows = json.loads(raw)["songs"]
    names = np.array([r[0] for r in rows])
    folder = CACHE.parent / "outside_windows_20261130"
    x = np.stack([np.load(folder / (name + ".npy"))[7] for name in names])
    steps = (5, 15, 30, 50)
    times = {steps: [], (15,): []}
    refs = {key: np.array([r[col] for r in rows]) for col, key in enumerate(times, 1)}
    torch.set_num_threads(4)
    compute = scorer("RelativeDiff", torch.device("cuda"))
    print(torch.cuda.get_device_name(), x.shape, flush=True)
    for key in times:
        compute(x, timesteps=key)
    for key in (steps, (15,), (15,), steps) * 2:
        torch.cuda.synchronize()
        start = perf_counter()
        scores = compute(x, timesteps=key)
        order = np.lexsort((names, -scores))
        torch.cuda.synchronize()
        times[key].append(perf_counter() - start)
        ref = refs[key]
        np.testing.assert_allclose(scores, ref, rtol=0, atol=2e-5)
        np.testing.assert_array_equal(order[:50], np.lexsort((names, -ref))[:50])
        print(key, times[key][-1], "max abs error", np.abs(scores-ref).max(), flush=True)
    print("median seconds", {str(key): median(values) for key, values in times.items()})


if __name__ == "__main__":
    main()
