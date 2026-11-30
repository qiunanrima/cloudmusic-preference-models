"""Describe where archived diffusion and AR scores peak within a recording."""
import numpy as np

from export_128k_comparison import OUT


def main():
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as data:
        count = len(set(data["files"]))
        for model in ("diffusion", "ar"):
            scores = data[model]
            assert scores.shape == (count, 15) and np.isfinite(scores).all()
            peaks = scores.argmax(axis=1)
            histogram = np.bincount(peaks, minlength=15)
            print(model, "windows", histogram.tolist())
            print("thirds", histogram.reshape(3, 5).sum(axis=1).tolist())
            # Compare the same recording at the two positions equidistant from the ends.
            delta = scores[:, 13] - scores[:, 1]
            print("window 14 vs 2 wins/ties/losses",
                  (delta > 0).sum(), (delta == 0).sum(), (delta < 0).sum())


if __name__ == "__main__":
    main()
