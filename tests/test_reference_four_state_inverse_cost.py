from __future__ import annotations

import numpy as np

from hsp_carla.reference_four_state_controller import FEATURE_ORDER
from hsp_carla.reference_four_state_inverse_cost import (
    fit_pairwise_cost,
    pairwise_logistic_loss_and_gradient,
    ranking_metrics,
)


def test_pairwise_gradient_matches_finite_difference() -> None:
    rng = np.random.default_rng(123)
    differences = rng.normal(size=(40, len(FEATURE_ORDER)))
    logits = rng.normal(scale=0.1, size=len(FEATURE_ORDER))
    loss, gradient, weights = pairwise_logistic_loss_and_gradient(logits, differences)
    assert np.isfinite(loss)
    np.testing.assert_allclose(np.sum(weights), 1.0)
    numerical = np.empty_like(logits)
    step = 1.0e-6
    for index in range(logits.size):
        plus = logits.copy()
        minus = logits.copy()
        plus[index] += step
        minus[index] -= step
        loss_plus = pairwise_logistic_loss_and_gradient(plus, differences)[0]
        loss_minus = pairwise_logistic_loss_and_gradient(minus, differences)[0]
        numerical[index] = (loss_plus - loss_minus) / (2.0 * step)
    np.testing.assert_allclose(gradient, numerical, rtol=2.0e-5, atol=2.0e-7)


def test_synthetic_identifiable_cost_is_recovered_directionally() -> None:
    rng = np.random.default_rng(77)
    true_weights = np.array([0.30, 0.05, 0.24, 0.06, 0.18, 0.09, 0.08])
    differences = rng.normal(scale=0.15, size=(4000, len(FEATURE_ORDER)))
    # Orient each candidate difference by the generating cost.  The individual
    # feature signs remain mixed, while every retained pair says that the
    # alternative has greater generating cost than the expert.
    signs = np.sign(differences @ true_weights)
    signs[signs == 0.0] = 1.0
    differences *= signs[:, None]
    fit = fit_pairwise_cost(differences, regularization=1.0e-5)
    cosine = float(fit.weights @ true_weights / (np.linalg.norm(fit.weights) * np.linalg.norm(true_weights)))
    assert fit.success
    assert cosine > 0.90
    assert ranking_metrics(differences, fit.weights)["pairwise_accuracy"] > 0.75


def test_loss_is_numerically_stable_for_large_margins() -> None:
    differences = np.vstack(
        [
            np.full((10, len(FEATURE_ORDER)), 1.0e6),
            np.full((10, len(FEATURE_ORDER)), -1.0e6),
        ]
    )
    loss, gradient, weights = pairwise_logistic_loss_and_gradient(
        np.zeros(len(FEATURE_ORDER)), differences
    )
    assert np.isfinite(loss)
    assert np.isfinite(gradient).all()
    assert np.isfinite(weights).all()
