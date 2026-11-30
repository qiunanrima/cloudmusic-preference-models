"""Exact comparison of four ways of spacing three random window samples."""
from itertools import combinations, product

import numpy as np

from check_stratified_window_null import OUT, expected_auc


def main():
    designs = {
        "any": list(combinations(range(15), 3)),
        "neighbors": [(i, i+1, i+2) for i in range(13)],
        "stratified": list(product(range(5), range(5, 10), range(10, 15))),
        "systematic": [(i, i+5, i+10) for i in range(5)],
    }
    for filename, keys in (("outside_ar_diffusion_full_20261130.npz", ("diffusion", "ar")),
                           ("archive_windows_20261130.npz", ("RelativeDiff", "RelativeAR"))):
        with np.load(OUT / filename) as archive:
            labels = archive["new_like"] if "new_like" in archive else archive["delta"] > 0
            for key in keys:
                w = archive[key].astype(np.float64)
                target = w.mean(axis=1)
                for name, combos in designs.items():
                    idx = np.asarray(combos)
                    s = w[:, idx].mean(axis=2)
                    if name != "neighbors":
                        np.testing.assert_allclose(s.mean(axis=1), target, atol=1e-12, rtol=0)
                    # Check exact MSE against within-song variance plus squared sampling bias.
                    mse = np.square(s-target[:, None]).mean()
                    np.testing.assert_allclose(mse, s.var(axis=1).mean() + np.square(s.mean(axis=1)-target).mean())
                    print(key, name, "MAE / expected AUC", abs(s-target[:, None]).mean(),
                          expected_auc(s, labels))


if __name__ == "__main__":
    main()
