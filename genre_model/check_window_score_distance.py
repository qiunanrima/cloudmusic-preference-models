"""Within each recording and window lag, compare acoustic and model-score distances."""
import numpy as np
from scipy.stats import rankdata

from cache_liked_windows import CACHE
from export_128k_comparison import OUT


def main():
    with np.load(OUT / "outside_ar_diffusion_full_20261130.npz") as data:
        names, added = data["files"], data["new_like"]
        models = {k: data[k] for k in ("diffusion", "ar")}
    cosine = []
    for name, liked in zip(names, added):
        if liked:
            with np.load(CACHE / (name + ".npz")) as data:
                x = data["windows"]
        else:
            x = np.load(CACHE.parent / "outside_windows_20261130" / (name + ".npy"))
        assert x.shape == (15, 1024)
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1., atol=1e-5)
        cosine.append(x @ x.T)
    cosine = np.stack(cosine)
    for lag in (1, 5, 10):
        distance = 1 - np.diagonal(cosine, offset=lag, axis1=1, axis2=2)
        for model, scores in models.items():
            gaps = np.abs(scores[:, lag:] - scores[:, :-lag])
            ranks = [rankdata(v, axis=1) for v in (distance, gaps)]
            a, b = [r-r.mean(axis=1, keepdims=True) for r in ranks]
            denom = np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
            keep = denom > 0
            rho = (a[keep]*b[keep]).sum(axis=1)/denom[keep]
            print(lag, model, "usable", keep.sum(), "rho q25/50/75", np.quantile(rho,[.25,.5,.75]),
                  "positive fraction", (rho>0).mean())


if __name__ == "__main__":
    main()
