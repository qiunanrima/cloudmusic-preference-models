"""Historical collection retrieval under the same 25+25 discovery rule."""
import numpy as np
import torch

from benchmark_window_rerank import scorer
from check_holdout_cache_transfer import matched_windows
from check_interleaved_discovery import interleave
from compare_diffusion_errors import october_inputs
from evaluate_representative_windows import similarity_weights
from export_128k_comparison import DIRS, OUT, load


def main():
    files, liked, _, _ = october_inputs()
    split = load(DIRS["ar_preference"] / "split.json")
    seen = set()
    for branch, prefix in (("personal", ""), ("background", "background_")):
        for part in ("train", "validation"):
            seen.update(split[branch][prefix + part])
    keep = ~np.isin(files, list(seen))
    files, liked = files[keep], liked[keep]
    indices, windows = zip(*matched_windows(files))
    names, y = files[list(indices)], liked[list(indices)]
    assert len(names) == len(set(names)) and set(names).isdisjoint(seen)
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as data:
        print("AR excluded, matched, favorites, shared November files", (~keep).sum(),
              len(names), y.sum(), len(set(names) & set(data["files"])), flush=True)
    torch.set_num_threads(4)
    x = np.stack(windows)
    diffusion = scorer("RelativeDiff", torch.device("cuda"))
    ar = scorer("RelativeAR", torch.device("cuda"))
    pooled = []
    for batch in np.array_split(x, 8):
        scores = ar(batch.reshape(-1, 1024)).reshape(-1, 15)
        pooled.extend((scores * similarity_weights(batch)).sum(axis=1))
    ar_order = np.lexsort((names, -np.array(pooled)))
    for steps in ((5, 15, 30, 50), (15,)):
        order = np.lexsort((names, -diffusion(x[:, 7], timesteps=steps)))
        for label, ranking in (("diffusion", order), ("AR", ar_order),
                               ("diffusion first", interleave(order, ar_order)),
                               ("AR first", interleave(ar_order, order))):
            print(steps, label, "hits@10/20/50/100", [int(y[ranking[:k]].sum())
                  for k in (10, 20, 50, 100)])


if __name__ == "__main__":
    main()
