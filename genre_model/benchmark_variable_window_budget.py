"""Time selection, live diffusion scoring and ranking from resident window vectors."""
import time

import numpy as np
import torch

from benchmark_window_rerank import OUT, scorer
from check_discovery_window_cohesion import outside_windows


def layout(x, names, mode):
    n = len(x)
    if mode == "full":
        return np.repeat(np.arange(n), 15), np.tile(np.arange(15), n), np.full(n*15, 1/15)
    v = x.astype(np.float64)
    sim = v @ v.transpose(0, 2, 1)
    layouts = {}
    for count in ((4,) if mode == "four" else (3, 5)):
        reps, sizes, coverage = [], [], np.zeros(n)
        for span in np.array_split(np.arange(15), count):
            mass = sim[:, span[:, None], span].sum(axis=1)
            best = mass.argmax(axis=1)
            reps.append(span[best])
            sizes.append(len(span))
            coverage += mass[np.arange(n), best]
        layouts[count] = np.column_stack(reps), np.array(sizes)/15, coverage
    counts = np.full(n, 4 if mode == "four" else 3)
    if mode == "adaptive":
        gain = layouts[5][2] - layouts[3][2]
        counts[np.lexsort((names, -gain))[:n//2]] = 5
    owners, windows, weights = [], [], []
    for count, (reps, sizes, _) in layouts.items():
        ids = np.flatnonzero(counts == count)
        owners.extend(np.repeat(ids, count))
        windows.extend(reps[ids].ravel())
        weights.extend(np.tile(sizes, len(ids)))
    return np.array(owners), np.array(windows), np.array(weights)


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda")
    with np.load(OUT / "archive_windows_20261130.npz") as d:
        names, archived = d["files"], d["RelativeDiff"]
    x = np.stack(list(outside_windows(names, np.ones(len(names), bool))))
    compute = scorer("RelativeDiff", device)
    modes = ["full", "four", "adaptive"]
    timings = {m: [] for m in modes}
    for mode in modes:
        owner, win, _ = layout(x, names, mode)
        compute(x[owner, win])
    for rotation in range(3):
        for mode in modes[rotation:] + modes[:rotation]:
            torch.cuda.synchronize()
            start = time.perf_counter()
            owner, win, weight = layout(x, names, mode)
            selected = x[owner, win]
            packed = time.perf_counter()
            values = compute(selected)
            result = np.bincount(owner, weights=weight*values, minlength=len(x))
            top = np.lexsort((names, -result))[:50]
            torch.cuda.synchronize()
            end = time.perf_counter()
            timings[mode].append([packed-start, end-start])
            assert len(win) == len(names) * (15 if mode == "full" else 4)
            np.testing.assert_allclose(np.bincount(owner, weights=weight), 1)
            expected = np.bincount(owner, weights=weight*archived[owner, win])
            np.testing.assert_allclose(result, expected, atol=.0002, rtol=.0002)
            print(mode, "layout/total seconds", timings[mode][-1], "archived top50 overlap",
                  len(set(top) & set(np.lexsort((names, -expected))[:50])), flush=True)
    print(torch.cuda.get_device_name(), {m: np.median(t, axis=0).tolist() for m, t in timings.items()})


if __name__ == "__main__":
    main()
