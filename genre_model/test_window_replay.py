import unittest

import numpy as np
from sklearn.linear_model import Ridge

from msclap_audio import unit_rows
from window_replay import fit_ridge, section_feature


class ReplayTest(unittest.TestCase):
    def test_fit_matches_primal_ridge_including_intercept(self):
        rng = np.random.default_rng(9)
        for n in [5, 50]:
            x = unit_rows(rng.normal(size=(n, 20)))
            target = rng.normal(3, 1, n)
            query = unit_rows(rng.normal(size=(7, 20)))
            coef, bias = fit_ridge(x, target)
            expected = Ridge(alpha=1).fit(x, target).predict(query)
            np.testing.assert_allclose(query @ coef + bias, expected, atol=2e-6)

    def test_section_embedding_weights_and_normalization(self):
        blocks = np.array([[1., 0.]] * 4 + [[0., 1.]])
        expected = np.array([2., 1.]) / np.sqrt(5)
        np.testing.assert_allclose(section_feature(blocks), expected, atol=1e-6)
