"""Control regression training size while retaining the target's artist group."""
import argparse

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from check_temporal_diffusion_windows import load_windows


def predict(x, z, target, pool, held, remove_self):
    # Fit centered ridge on standardized columns using per-training-set moments.
    a, b = x[pool], target[pool]
    n = len(pool) - int(remove_self)
    sums = np.broadcast_to(a.sum(axis=0), (len(held), x.shape[1]))
    products = a.T @ a
    cross = a.T @ b
    total = b.sum()
    if remove_self:
        assert np.isin(held, pool).all()
        row = x[held]
        sums = sums - row
        products = products - row[:, :, None] * row[:, None, :]
        cross = cross - row * target[held, None]
        total = total - target[held]
    else:
        assert not np.isin(held, pool).any()
    avg = sums / n
    gram = products - sums[:, :, None] * avg[:, None, :]
    variance = gram.diagonal(axis1=1, axis2=2) / n
    assert (variance > 0).all()
    gram += variance[:, :, None] * np.eye(x.shape[1])
    rhs = cross - avg * np.asarray(total)[..., None]
    coef = np.linalg.solve(gram, rhs[..., None])[..., 0]
    return total / n + ((z[held] - avg) * coef).sum(axis=1)


def metrics(scores, positive):
    top = scores >= np.sort(scores)[-50]
    assert top.sum() == 50
    return np.array([roc_auc_score(positive, scores), positive[top].sum()])


def main(playlist):
    x, z, prev, y, data, groups = load_windows(playlist, ("RelativeDiff",))
    np.testing.assert_array_equal(x[:, 2], data["RelativeDiff"].max(axis=1))
    target = np.log1p(prev)
    rng = np.random.default_rng(731)
    n = len(y)
    # Axis 0 is actual group exclusion followed by 200 size-matched controls.
    scores = np.full((201, 2, n), np.nan)
    for group in np.unique(groups):
        held = np.flatnonzero(groups == group)
        others = np.flatnonzero(groups != group)
        keep = len(others) - len(held) + 1
        assert keep >= 0
        for rep in range(len(scores) if len(held) > 1 else 2):
            if rep == 0:
                pool = others
            else:
                pool = np.r_[held, rng.choice(others, keep, replace=False)]
            assert len(pool) - int(rep > 0) == n - len(held)
            for j, width in enumerate((2, 3)):
                pred = predict(x[:, :width], z[:, :width], target, pool, held, rep > 0)
                scores[rep, j, held] = pred
                if rep < 2:
                    use = pool[pool != held[0]]
                    reference = make_pipeline(StandardScaler(), Ridge(alpha=1)).fit(x[use, :width], target[use])
                    np.testing.assert_allclose(pred[0], reference.predict(z[held[:1], :width])[0], atol=1e-10)
        if len(held) == 1:
            scores[2:, :, held[0]] = scores[1, :, held[0]]
    assert np.isfinite(scores).all()
    results = np.array([[metrics(s, y > 0) for s in pair] for pair in scores])
    gain = results[:, 1] - results[:, 0]
    for name, values in (("behavior", results[:, 0]), ("peak", results[:, 1]), ("gain", gain)):
        print(name, "artist AUC/hits", values[0], "control 2.5/50/97.5 percentiles",
              np.quantile(values[1:], [.025, .5, .975], axis=0))
    print("control gain <= observed AUC gain", sum(gain[1:, 0] <= gain[0, 0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("playlist")
    main(parser.parse_args().playlist)
