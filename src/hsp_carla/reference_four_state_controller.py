"""MIMO control design for the source-derived four-state vehicle model.

The module is deliberately versioned and independent of the released legacy
steering-only controller.  It implements a two-input quadratic cost, the
generalized continuous-time Riccati equation, and a two-output observer for

    x = [beta, r, phi, p]^T,     u = [delta, M_phi]^T,
    y = [r, p]^T.

The feedback convention is ``u = -K x_hat``.  This file provides design and
audit primitives only; it does not claim that a CARLA active-suspension
actuator has been validated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

import numpy as np
from scipy.linalg import eigvals, solve_continuous_are

from .reference_four_state_vehicle_model import (
    ReferenceFourStateParameters,
    measured_output_matrix,
    state_input_matrices,
)


FEATURE_ORDER = (
    "sideslip",
    "yaw_rate",
    "roll_angle",
    "roll_rate",
    "lateral_acceleration",
    "steering_effort",
    "anti_roll_moment_effort",
)


@dataclass(frozen=True)
class FourStateCostScales:
    """Positive normalization scales used by the quadratic feature cost."""

    sideslip_rad: float = np.deg2rad(8.0)
    yaw_rate_rad_s: float = 0.60
    roll_rad: float = np.deg2rad(8.0)
    roll_rate_rad_s: float = 0.80
    lateral_acceleration_mps2: float = 6.0
    steering_rad: float = 0.50
    anti_roll_moment_nm: float = 4000.0

    def validate(self) -> None:
        values = np.asarray(
            [
                self.sideslip_rad,
                self.yaw_rate_rad_s,
                self.roll_rad,
                self.roll_rate_rad_s,
                self.lateral_acceleration_mps2,
                self.steering_rad,
                self.anti_roll_moment_nm,
            ],
            dtype=float,
        )
        if not np.isfinite(values).all() or np.any(values <= 0.0):
            raise ValueError("All four-state cost scales must be finite and positive")


@dataclass(frozen=True)
class FourStateCostWeights:
    """Nonnegative feature weights; normalization is explicit and auditable."""

    sideslip: float = 0.18
    yaw_rate: float = 0.12
    roll_angle: float = 0.22
    roll_rate: float = 0.08
    lateral_acceleration: float = 0.20
    steering_effort: float = 0.10
    anti_roll_moment_effort: float = 0.10

    def as_array(self, *, normalize: bool = True) -> np.ndarray:
        values = np.asarray(
            [
                self.sideslip,
                self.yaw_rate,
                self.roll_angle,
                self.roll_rate,
                self.lateral_acceleration,
                self.steering_effort,
                self.anti_roll_moment_effort,
            ],
            dtype=float,
        )
        if not np.isfinite(values).all() or np.any(values < 0.0):
            raise ValueError("Cost weights must be finite and nonnegative")
        total = float(np.sum(values))
        if total <= 0.0:
            raise ValueError("At least one cost weight must be positive")
        return values / total if normalize else values

    @classmethod
    def from_array(cls, values: Sequence[float]) -> "FourStateCostWeights":
        array = np.asarray(values, dtype=float).reshape(-1)
        if array.size != len(FEATURE_ORDER):
            raise ValueError(f"Expected {len(FEATURE_ORDER)} weights, received {array.size}")
        return cls(**dict(zip(FEATURE_ORDER, array.tolist())))


@dataclass(frozen=True)
class FourStateControllerNode:
    speed_mps: float
    a: np.ndarray
    b: np.ndarray
    q: np.ndarray
    n: np.ndarray
    r: np.ndarray
    p: np.ndarray
    k: np.ndarray
    observer_riccati: np.ndarray
    l: np.ndarray
    controller_poles: np.ndarray
    observer_poles: np.ndarray
    care_residual_norm: float
    observer_residual_norm: float
    joint_cost_min_eigenvalue: float


def lateral_acceleration_map(
    params: ReferenceFourStateParameters, speed_mps: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Return c_a, d_a such that a_y = c_a x + d_a u.

    For beta = v_y/v_x and locally constant v_x,
    a_y = dot(v_y) + v_x r = v_x dot(beta) + v_x r.
    """

    vx = float(speed_mps)
    a, b = state_input_matrices(params, vx)
    c_a = vx * a[0, :].copy()
    c_a[1] += vx
    d_a = vx * b[0, :].copy()
    return c_a, d_a


def joint_feature_rows(
    params: ReferenceFourStateParameters,
    speed_mps: float,
    scales: FourStateCostScales,
) -> np.ndarray:
    """Return seven normalized feature rows over the joint vector [x; u]."""

    scales.validate()
    rows = np.zeros((len(FEATURE_ORDER), 6), dtype=float)
    rows[0, 0] = 1.0 / scales.sideslip_rad
    rows[1, 1] = 1.0 / scales.yaw_rate_rad_s
    rows[2, 2] = 1.0 / scales.roll_rad
    rows[3, 3] = 1.0 / scales.roll_rate_rad_s
    c_a, d_a = lateral_acceleration_map(params, speed_mps)
    rows[4, :4] = c_a / scales.lateral_acceleration_mps2
    rows[4, 4:] = d_a / scales.lateral_acceleration_mps2
    rows[5, 4] = 1.0 / scales.steering_rad
    rows[6, 5] = 1.0 / scales.anti_roll_moment_nm
    return rows


def joint_quadratic_cost(
    params: ReferenceFourStateParameters,
    speed_mps: float,
    weights: FourStateCostWeights,
    scales: FourStateCostScales | None = None,
    *,
    state_floor: float = 1.0e-6,
    input_floor: float = 1.0e-4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map normalized squared features to the full [Q N; N^T R] block."""

    if state_floor <= 0.0 or input_floor <= 0.0:
        raise ValueError("Quadratic regularization floors must be positive")
    scales = scales or FourStateCostScales()
    rows = joint_feature_rows(params, speed_mps, scales)
    weight_array = weights.as_array()
    joint = rows.T @ np.diag(weight_array) @ rows

    state_scales = np.asarray(
        [
            scales.sideslip_rad,
            scales.yaw_rate_rad_s,
            scales.roll_rad,
            scales.roll_rate_rad_s,
        ]
    )
    input_scales = np.asarray([scales.steering_rad, scales.anti_roll_moment_nm])
    joint[:4, :4] += state_floor * np.diag(1.0 / state_scales**2)
    joint[4:, 4:] += input_floor * np.diag(1.0 / input_scales**2)
    joint = 0.5 * (joint + joint.T)
    return joint[:4, :4], joint[:4, 4:], joint[4:, 4:], joint


def _observer_covariances(
    scales: FourStateCostScales,
) -> Tuple[np.ndarray, np.ndarray]:
    process_sigma = np.asarray(
        [
            0.08 * scales.sideslip_rad,
            0.08 * scales.yaw_rate_rad_s,
            0.08 * scales.roll_rad,
            0.08 * scales.roll_rate_rad_s,
        ]
    )
    measurement_sigma = np.asarray(
        [0.02 * scales.yaw_rate_rad_s, 0.02 * scales.roll_rate_rad_s]
    )
    return np.diag(process_sigma**2), np.diag(measurement_sigma**2)


def design_controller_node(
    params: ReferenceFourStateParameters,
    speed_mps: float,
    weights: FourStateCostWeights,
    scales: FourStateCostScales | None = None,
) -> FourStateControllerNode:
    """Solve the generalized CARE and dual observer CARE at one speed node."""

    scales = scales or FourStateCostScales()
    a, b = state_input_matrices(params, speed_mps)
    c = measured_output_matrix()
    q, n, r, joint = joint_quadratic_cost(params, speed_mps, weights, scales)
    r_inv = np.linalg.inv(r)
    a_bar = a - b @ r_inv @ n.T
    q_bar = 0.5 * (q - n @ r_inv @ n.T + (q - n @ r_inv @ n.T).T)
    q_bar_eigs = np.linalg.eigvalsh(q_bar)
    if float(np.min(q_bar_eigs)) < -1.0e-8:
        raise ValueError("The Schur-complement state cost is not positive semidefinite")
    p = solve_continuous_are(a_bar, b, q_bar, r)
    k = r_inv @ (b.T @ p + n.T)

    w, v = _observer_covariances(scales)
    observer_riccati = solve_continuous_are(a.T, c.T, w, v)
    l = observer_riccati @ c.T @ np.linalg.inv(v)

    controller_matrix = a - b @ k
    observer_matrix = a - l @ c
    care_residual = (
        a.T @ p
        + p @ a
        + q
        - (p @ b + n) @ r_inv @ (b.T @ p + n.T)
    )
    observer_residual = (
        a @ observer_riccati
        + observer_riccati @ a.T
        - observer_riccati @ c.T @ np.linalg.inv(v) @ c @ observer_riccati
        + w
    )
    return FourStateControllerNode(
        speed_mps=float(speed_mps),
        a=a,
        b=b,
        q=q,
        n=n,
        r=r,
        p=p,
        k=k,
        observer_riccati=observer_riccati,
        l=l,
        controller_poles=eigvals(controller_matrix),
        observer_poles=eigvals(observer_matrix),
        care_residual_norm=float(np.linalg.norm(care_residual, ord="fro")),
        observer_residual_norm=float(np.linalg.norm(observer_residual, ord="fro")),
        joint_cost_min_eigenvalue=float(np.min(np.linalg.eigvalsh(joint))),
    )


class FourStateGainSchedule:
    """Piecewise-linear schedule of independently audited local designs."""

    def __init__(self, nodes: Iterable[FourStateControllerNode]):
        ordered = tuple(sorted(nodes, key=lambda node: node.speed_mps))
        if len(ordered) < 2:
            raise ValueError("At least two speed nodes are required")
        speeds = np.asarray([node.speed_mps for node in ordered], dtype=float)
        if not np.all(np.diff(speeds) > 0.0):
            raise ValueError("Controller-node speeds must be unique and increasing")
        self.nodes = ordered
        self.speeds_mps = speeds

    def _interval(self, speed_mps: float) -> Tuple[int, int, float]:
        value = float(np.clip(speed_mps, self.speeds_mps[0], self.speeds_mps[-1]))
        upper = int(np.searchsorted(self.speeds_mps, value, side="right"))
        if upper == 0:
            return 0, 0, 0.0
        if upper >= len(self.nodes):
            last = len(self.nodes) - 1
            return last, last, 0.0
        lower = upper - 1
        span = self.speeds_mps[upper] - self.speeds_mps[lower]
        return lower, upper, float((value - self.speeds_mps[lower]) / span)

    def matrices(self, speed_mps: float) -> Tuple[np.ndarray, np.ndarray]:
        lower, upper, alpha = self._interval(speed_mps)
        if lower == upper:
            return self.nodes[lower].k.copy(), self.nodes[lower].l.copy()
        k = (1.0 - alpha) * self.nodes[lower].k + alpha * self.nodes[upper].k
        l = (1.0 - alpha) * self.nodes[lower].l + alpha * self.nodes[upper].l
        return k, l


def design_gain_schedule(
    params: ReferenceFourStateParameters,
    speeds_mps: Sequence[float],
    weights: FourStateCostWeights | None = None,
    scales: FourStateCostScales | None = None,
) -> FourStateGainSchedule:
    weights = weights or FourStateCostWeights()
    scales = scales or FourStateCostScales()
    return FourStateGainSchedule(
        design_controller_node(params, speed, weights, scales) for speed in speeds_mps
    )


def audit_gain_schedule(schedule: FourStateGainSchedule) -> dict:
    rows = []
    for node in schedule.nodes:
        rows.append(
            {
                "speed_mps": node.speed_mps,
                "k": node.k.tolist(),
                "l": node.l.tolist(),
                "controller_spectral_abscissa": float(
                    np.max(np.real(node.controller_poles))
                ),
                "observer_spectral_abscissa": float(np.max(np.real(node.observer_poles))),
                "care_residual_norm": node.care_residual_norm,
                "observer_residual_norm": node.observer_residual_norm,
                "joint_cost_min_eigenvalue": node.joint_cost_min_eigenvalue,
            }
        )
    passed = all(
        row["controller_spectral_abscissa"] < 0.0
        and row["observer_spectral_abscissa"] < 0.0
        and row["care_residual_norm"] < 1.0e-6
        and row["observer_residual_norm"] < 1.0e-6
        and row["joint_cost_min_eigenvalue"] > 0.0
        for row in rows
    )
    return {
        "model_id": "viadero2023_four_state_dual_input_v1",
        "controller_id": "mimo_gcare_observer_v1",
        "state_order": ["beta", "r", "phi", "p"],
        "input_order": ["delta", "M_phi"],
        "measurement_order": ["r", "p"],
        "feedback_convention": "u=-K*x_hat",
        "rows": rows,
        "status": "PASS_LOCAL_CONTROLLER_AUDIT" if passed else "FAIL_LOCAL_CONTROLLER_AUDIT",
    }
