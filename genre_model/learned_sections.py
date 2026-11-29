"""Learn section weights from training songs only, jointly with a ridge replay predictor."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from msclap_audio import adaptive_pool
from window_replay import fit_ridge


def describe(blocks):
    _, sections = adaptive_pool(blocks, np.zeros(len(blocks)))
    vectors = np.zeros_like(blocks)
    descriptors = np.zeros((len(blocks), 4), dtype=np.float32)
    prior = np.full(len(blocks), -np.inf)
    for i, s in enumerate(sections):
        lo, hi = [round(len(blocks) * s[k]) for k in ("start_fraction", "end_fraction")]
        v = blocks[lo:hi].mean(axis=0)
        midpoint = (lo + hi) / len(blocks) - 1
        vectors[i] = v
        descriptors[i] = (midpoint, midpoint**2, np.log(hi-lo), 1 - v @ blocks.mean(axis=0))
        prior[i] = np.log(s["weight"])
    return vectors, descriptors, prior


def pool(vectors, descriptors, prior, gate):
    weights = softmax(prior + descriptors @ gate, axis=-1)
    pooled = np.einsum("ns,nsd->nd", weights, vectors)
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    return pooled / norms, weights, norms


def fit(vectors, descriptors, prior, y):
    def objective(gate):
        x, weights, norms = pool(vectors, descriptors, prior, gate)
        coef, bias = fit_ridge(x, y)
        pred = x @ coef
        residual = pred + bias - y
        loss = (residual @ residual + coef @ coef) / len(y) + .01 * (gate @ gate)
        # Differentiate normalized weighted embeddings at the optimal ridge coefficients.
        projections = (vectors @ coef - np.einsum("nsd,nd->ns", vectors, x) * pred[:, None])
        gradient = np.einsum("n,ns,nsk->k", 2 * residual / norms[:, 0],
                             weights * projections, descriptors) / len(y)
        return loss, gradient + .02 * gate
    result = minimize(objective, np.zeros(descriptors.shape[-1]), jac=True,
                      method="L-BFGS-B", bounds=[(-3, 3)] * descriptors.shape[-1])
    if not result.success:
        raise ValueError(result.message)
    x, _, _ = pool(vectors, descriptors, prior, result.x)
    coef, bias = fit_ridge(x, y)
    return result.x, coef, bias
