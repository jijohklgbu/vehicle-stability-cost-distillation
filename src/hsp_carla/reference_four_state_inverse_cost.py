"""Pairwise inverse-cost fitting for the four-state dual-input study.

This module performs a deliberately narrow, auditable operation: it fits a
nonnegative simplex weight vector to expert-versus-counterfactual feature
differences.  It does not claim unique reward recovery.  Synthetic recovery,
trajectory-separated evaluation, and multiple initializations are expected at
the calling layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .reference_four_state_controller import (
    FEATURE_ORDER,
    FourStateCostScales,
    joint_feature_rows,
)
from .reference_four_state_vehicle_model import ReferenceFourStateParameters


@dataclass(frozen=True)
class PairwiseCostFit:
    weights: np.ndarray
    loss: float
    success: bool
    iterations: int
    initialization_seed: int
    gradient_norm: float


def trajectory_features(
    params: ReferenceFourStateParameters,
    states: np.ndarray,
    inputs: np.ndarray,
    speeds_mps: np.ndarray,
    scales: FourStateCostScales | None = None,
) -> np.ndarray:
    """Return mean normalized squared features for one complete trajectory."""

    scales = scales or FourStateCostScales()
    x = np.asarray(states, dtype=float)
    u = np.asarray(inputs, dtype=float)
    speeds = np.asarray(speeds_mps, dtype=float).reshape(-1)
    if x.ndim != 2 or x.shape[1] != 4:
        raise ValueError("states must have shape (T, 4)")
    if u.shape != (x.shape[0], 2):
        raise ValueError("inputs must have shape (T, 2)")
    if speeds.size != x.shape[0]:
        raise ValueError("speeds_mps must have one value per trajectory sample")
    if not np.isfinite(x).all() or not np.isfinite(u).all() or not np.isfinite(speeds).all():
        raise ValueError("Trajectory arrays must be finite")
    feature_samples = np.empty((x.shape[0], len(FEATURE_ORDER)), dtype=float)
    for index, speed in enumerate(speeds):
        rows = joint_feature_rows(params, float(speed), scales)
        joint = np.concatenate([x[index], u[index]])
        feature_samples[index] = (rows @ joint) ** 2
    return np.mean(feature_samples, axis=0)


def pairwise_logistic_loss_and_gradient(
    logits: np.ndarray,
    feature_differences: np.ndarray,
    *,
    temperature: float = 8.0,
    regularization: float = 1.0e-3,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Stable logistic ranking loss for DeltaPhi = Phi_alt - Phi_expert."""

    z = np.asarray(logits, dtype=float).reshape(-1)
    differences = np.asarray(feature_differences, dtype=float)
    if differences.ndim != 2 or differences.shape[1] != z.size:
        raise ValueError("feature_differences and logits have incompatible shapes")
    if differences.shape[0] == 0 or not np.isfinite(differences).all():
        raise ValueError("At least one finite feature difference is required")
    if temperature <= 0.0 or regularization < 0.0:
        raise ValueError("temperature must be positive and regularization nonnegative")

    shifted = z - np.max(z)
    weights = np.exp(shifted)
    weights /= np.sum(weights)
    margins = differences @ weights
    data_loss = float(np.mean(np.logaddexp(0.0, -temperature * margins)))
    uniform = np.full(z.size, 1.0 / z.size)
    penalty = float(regularization * np.sum((weights - uniform) ** 2))
    coefficients = -temperature * expit(-temperature * margins)
    grad_weights = np.mean(coefficients[:, None] * differences, axis=0)
    grad_weights += 2.0 * regularization * (weights - uniform)
    grad_logits = weights * (grad_weights - float(grad_weights @ weights))
    return data_loss + penalty, grad_logits, weights


def fit_pairwise_cost(
    feature_differences: np.ndarray,
    *,
    temperature: float = 8.0,
    regularization: float = 1.0e-3,
    initialization_seeds: Sequence[int] = (11, 29, 47, 83, 131),
    max_iterations: int = 1000,
) -> PairwiseCostFit:
    differences = np.asarray(feature_differences, dtype=float)
    if differences.ndim != 2 or differences.shape[1] != len(FEATURE_ORDER):
        raise ValueError(
            f"feature_differences must have shape (N, {len(FEATURE_ORDER)})"
        )
    best: PairwiseCostFit | None = None
    for seed in initialization_seeds:
        rng = np.random.default_rng(int(seed))
        initial = rng.normal(0.0, 0.2, size=len(FEATURE_ORDER))

        def objective(logits: np.ndarray) -> tuple[float, np.ndarray]:
            loss, gradient, _ = pairwise_logistic_loss_and_gradient(
                logits,
                differences,
                temperature=temperature,
                regularization=regularization,
            )
            return loss, gradient

        result = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(max_iterations), "ftol": 1.0e-12, "gtol": 1.0e-9},
        )
        loss, gradient, weights = pairwise_logistic_loss_and_gradient(
            result.x,
            differences,
            temperature=temperature,
            regularization=regularization,
        )
        candidate = PairwiseCostFit(
            weights=weights,
            loss=float(loss),
            success=bool(result.success),
            iterations=int(result.nit),
            initialization_seed=int(seed),
            gradient_norm=float(np.linalg.norm(gradient)),
        )
        if best is None or candidate.loss < best.loss:
            best = candidate
    assert best is not None
    return best


def ranking_metrics(feature_differences: np.ndarray, weights: Sequence[float]) -> dict:
    differences = np.asarray(feature_differences, dtype=float)
    vector = np.asarray(weights, dtype=float).reshape(-1)
    if differences.ndim != 2 or differences.shape[1] != vector.size:
        raise ValueError("feature differences and weights have incompatible shapes")
    margins = differences @ vector
    return {
        "count": int(margins.size),
        "pairwise_accuracy": float(np.mean(margins > 0.0)),
        "tie_rate": float(np.mean(np.isclose(margins, 0.0, atol=1.0e-12))),
        "mean_margin": float(np.mean(margins)),
        "median_margin": float(np.median(margins)),
        "p05_margin": float(np.quantile(margins, 0.05)),
    }
