"""Apply the outside-candidate three-section rules unchanged to replay holdouts."""
import argparse

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from check_temporal_diffusion_windows import load_windows
from check_three_section_components import OUT, component_windows, outside_windows


def main(playlist):
    _, _, month, short, data, _ = load_windows(playlist, ("files", "RelativeDiff", "RelativeAR"))
    names = data["files"]
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as outside:
        assert set(names).isdisjoint(outside["files"])
    fixed, fixed_reps, _, reps, lengths = component_windows(outside_windows(names, np.ones(len(names), bool)))
    print("songs / replayed-month / replayed-short", len(names), sum(month > 0), sum(short > 0))
    for model in ("RelativeDiff", "RelativeAR"):
        w = data[model]
        full = w.mean(axis=1)
        for label, s in (("full", full), ("mid", np.take_along_axis(w, fixed, axis=1).mean(axis=1)),
                         ("rep", np.take_along_axis(w, fixed_reps, axis=1).mean(axis=1)),
                         ("adaptive", np.average(np.take_along_axis(w, reps, axis=1), axis=1, weights=lengths))):
            top = np.lexsort((names, -s))[:50]
            overlap = len(set(top) & set(np.lexsort((names, -full))[:50]))
            print(model, label, "rho / overlap", spearmanr(full, s).statistic, overlap,
                  "month-short AUC / hits", [(roc_auc_score(y > 0, s), int(sum(y[top] > 0)))
                                             for y in (month, short)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("playlist")
    main(parser.parse_args().playlist)
