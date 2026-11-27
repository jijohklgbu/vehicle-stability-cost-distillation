"""Inverse optimal control for observed, fixed-speed, nominal feedback."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space, solve_continuous_lyapunov
from scipy.optimize import minimize

from .reference_four_state_controller import (
    FEATURE_ORDER,
    FourStateCostScales,
    joint_feature_rows,
)
from .reference_four_state_vehicle_model import (
    ReferenceFourStateParameters,
    state_input_matrices,
)


@dataclass(frozen=True)
class StationarityFit:
    weights: np.ndarray
    singular_values: np.ndarray
    rank: int
    condition: float
    residual_rms: float


def state_input_scales(scales: FourStateCostScales) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.array([scales.sideslip_rad, scales.yaw_rate_rad_s, scales.roll_rad,
                  scales.roll_rate_rad_s]),
        np.array([scales.steering_rad, scales.anti_roll_moment_nm]),
    )


def stationarity_system(
    params: ReferenceFourStateParameters,
    speed: float,
    states: np.ndarray,
    actions: np.ndarray,
    scales: FourStateCostScales,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return D, d and the state condition number, with D w + d = 0.

    Estimate the normalized gain from observed state/action pairs. For each
    cost basis evaluate the observed policy via its Lyapunov equation.
    Linearity in the cost matrix gives a linear stationarity residual.
    """
    scales.validate()
    sx, su = state_input_scales(scales)
    x, u = np.asarray(states) / sx, np.asarray(actions) / su
    if x.ndim != 2 or x.shape[1] != 4 or u.shape != (len(x), 2):
        raise ValueError("Expected paired (samples, 4) states and (samples, 2) actions")
    if not np.isfinite(x).all() or not np.isfinite(u).all():
        raise ValueError("Demonstrations must be finite")
    gain_t, _, rank, singular = np.linalg.lstsq(x, -u, rcond=None)
    if rank != 4:
        raise ValueError("Demonstrations do not identify a full-state gain")
    k = gain_t.T
    a, b = state_input_matrices(params, speed)
    a = a * sx[None, :] / sx[:, None]
    b = b * su[None, :] / sx[:, None]
    closed = a - b @ k
    if np.max(np.linalg.eigvals(closed).real) >= 0.0:
        raise ValueError("The estimated feedback is not Hurwitz for the analysis model")
    closed_map = np.vstack((np.eye(4), -k))
    features = joint_feature_rows(params, speed, scales) * np.r_[sx, su]

    def residual(cost: np.ndarray) -> np.ndarray:
        p = solve_continuous_lyapunov(closed.T, -(closed_map.T @ cost @ closed_map))
        return (b.T @ p + cost[4:, :4] - cost[4:, 4:] @ k).ravel()

    design = np.column_stack([residual(np.outer(row, row)) for row in features])
    floor = np.diag([1e-6] * 4 + [1e-4] * 2)
    return design, residual(floor), float(singular[0] / singular[-1])


def fit_stationarity(design: np.ndarray, offset: np.ndarray) -> StationarityFit:
    """Fit on the simplex and audit identifiability on its tangent space."""
    count = len(FEATURE_ORDER)
    design, offset = np.asarray(design), np.asarray(offset)
    if design.ndim != 2 or design.shape[1] != count or offset.shape != (len(design),):
        raise ValueError("Expected an (equations, features) design and matching offset")
    tangent = null_space(np.ones((1, count)))
    uniform = np.full(count, 1.0 / count)
    reduced = design @ tangent
    z, _, rank, singular = np.linalg.lstsq(reduced, -offset - design @ uniform, rcond=None)
    if rank != count - 1:
        raise ValueError(f"Simplex tangent has rank {rank}, expected {count - 1}")
    weights = uniform + tangent @ z
    if np.any(weights < 0.0):
        scaled_design, scaled_offset = design / singular[0], offset / singular[0]

        def objective(candidate: np.ndarray) -> tuple[float, np.ndarray]:
            error = scaled_design @ candidate + scaled_offset
            return float(0.5 * (error @ error)), scaled_design.T @ error

        solution = minimize(
            objective,
            uniform,
            jac=True,
            method="SLSQP",
            bounds=[(0, 1)] * count,
            constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1,
                          "jac": lambda w: np.ones_like(w)}],
            options={"ftol": 1e-14, "maxiter": 1000},
        )
        if not solution.success:
            raise RuntimeError(f"Simplex fit failed: {solution.message}")
        weights = solution.x
    error = design @ weights + offset
    return StationarityFit(weights, singular, int(rank), float(singular[0] / singular[-1]),
                           float(np.sqrt(np.mean(error**2))))
