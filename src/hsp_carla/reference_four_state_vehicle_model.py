"""Four-state dual-input lateral-yaw-roll vehicle model.

This module implements the physical-state subset of the model reported in
Viadero-Monasterio et al., IEEE T-ITS, 2023,
doi:10.1109/TITS.2023.3321415.  The source paper augments these four physical
states with heading and look-ahead lateral errors.  This phase deliberately
keeps only x=[beta, r, phi, phi_dot] and retains both source inputs
u=[delta, M_phi].  It is therefore a traceable four-state reduction, not a
claim that the complete six-state path-tracking model has been reproduced.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, Tuple

import numpy as np


STATE_ORDER = ("beta_rad", "yaw_rate_rad_s", "roll_rad", "roll_rate_rad_s")
INPUT_ORDER = ("steering_rad", "anti_roll_moment_nm")
OUTPUT_ORDER = ("yaw_rate_rad_s", "roll_rate_rad_s")
STATE_DIM = 4
INPUT_DIM = 2
OUTPUT_DIM = 2


@dataclass(frozen=True)
class ReferenceFourStateParameters:
    mass_kg: float = 650.0
    yaw_inertia_kgm2: float = 1110.9
    roll_inertia_kgm2: float = 520.0
    front_axle_m: float = 1.42
    rear_axle_m: float = 0.85
    front_half_track_m: float = 0.78
    rear_half_track_m: float = 0.75
    cg_to_roll_center_m: float = 0.35
    roll_stiffness_nm_rad: float = 31752.0
    roll_damping_nms_rad: float = 7025.4
    front_cornering_stiffness_n_rad: float = 30000.0
    rear_cornering_stiffness_n_rad: float = 25000.0
    gravity_mps2: float = 9.81
    minimum_speed_mps: float = 5.0
    maximum_speed_mps: float = 30.0

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "ReferenceFourStateParameters":
        allowed = set(asdict(cls()).keys())
        unknown = sorted(set(cfg) - allowed)
        if unknown:
            raise ValueError(f"Unknown four-state vehicle parameters: {unknown}")
        return cls(**{key: float(value) for key, value in cfg.items()})

    @property
    def equivalent_roll_inertia_kgm2(self) -> float:
        return self.roll_inertia_kgm2 + self.mass_kg * self.cg_to_roll_center_m**2

    @property
    def wheelbase_m(self) -> float:
        return self.front_axle_m + self.rear_axle_m

    def validate(self) -> None:
        positive = {
            key: value
            for key, value in asdict(self).items()
            if key not in {"minimum_speed_mps", "maximum_speed_mps"}
        }
        nonpositive = sorted(key for key, value in positive.items() if value <= 0.0)
        if nonpositive:
            raise ValueError(f"Parameters must be positive: {nonpositive}")
        if self.minimum_speed_mps <= 0.0 or self.maximum_speed_mps <= self.minimum_speed_mps:
            raise ValueError("The declared speed interval is invalid")


def source_parameters() -> ReferenceFourStateParameters:
    """Return the Table-I parameters used by the cited source model."""
    return ReferenceFourStateParameters()


def _checked_speed(
    params: ReferenceFourStateParameters, speed_mps: float, *, clamp: bool
) -> float:
    value = abs(float(speed_mps))
    if clamp:
        return float(np.clip(value, params.minimum_speed_mps, params.maximum_speed_mps))
    if not params.minimum_speed_mps <= value <= params.maximum_speed_mps:
        raise ValueError(
            f"speed_mps={value:g} lies outside the declared "
            f"[{params.minimum_speed_mps:g}, {params.maximum_speed_mps:g}] m/s interval"
        )
    return value


def state_input_matrices(
    params: ReferenceFourStateParameters,
    speed_mps: float,
    *,
    clamp_speed: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return A(v_x), B(v_x) for x=[beta,r,phi,phi_dot], u=[delta,M_phi]."""
    params.validate()
    vx = _checked_speed(params, speed_mps, clamp=clamp_speed)
    mass = params.mass_kg
    ix = params.roll_inertia_kgm2
    iz = params.yaw_inertia_kgm2
    ieq = params.equivalent_roll_inertia_kgm2
    lf = params.front_axle_m
    lr = params.rear_axle_m
    hcr = params.cg_to_roll_center_m
    kphi = params.roll_stiffness_nm_rad
    cphi = params.roll_damping_nms_rad
    cf = params.front_cornering_stiffness_n_rad
    cr = params.rear_cornering_stiffness_n_rad
    gravity = params.gravity_mps2

    a11 = -ieq * (cf + cr) / (ix * mass * vx)
    a12 = -(1.0 + ieq * (lf * cf - lr * cr) / (ix * mass * vx**2))
    a13 = hcr * (mass * gravity * hcr - kphi) / (ix * vx)
    a14 = -hcr * cphi / (ix * vx)
    a21 = -(lf * cf - lr * cr) / iz
    a22 = -(lf**2 * cf + lr**2 * cr) / (iz * vx)
    a41 = -(cf + cr) * hcr / ix
    a42 = -(lf * cf - lr * cr) * hcr / (ix * vx)
    a43 = (mass * gravity * hcr - kphi) / ix
    a44 = -cphi / ix

    a = np.array(
        [
            [a11, a12, a13, a14],
            [a21, a22, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [a41, a42, a43, a44],
        ],
        dtype=float,
    )
    b = np.array(
        [
            [ieq * cf / (ix * mass * vx), 0.0],
            [lf * cf / iz, 0.0],
            [0.0, 0.0],
            [cf * hcr / ix, 1.0 / ix],
        ],
        dtype=float,
    )
    return a, b


def measured_output_matrix() -> np.ndarray:
    """Reduced source measurement y=[r, phi_dot]."""
    return np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=float)


def performance_output_matrix(speed_mps: float) -> np.ndarray:
    """Reduced source performance output z=[v_x*r, phi, phi_dot]."""
    vx = float(speed_mps)
    if vx <= 0.0:
        raise ValueError("speed_mps must be positive")
    return np.array(
        [[0.0, vx, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=float,
    )


def anti_roll_force_distribution(
    params: ReferenceFourStateParameters, anti_roll_moment_nm: float
) -> Dict[str, float]:
    """Map M_phi to idealized suspension forces using the source allocation."""
    params.validate()
    moment = float(anti_roll_moment_nm)
    wheelbase = params.wheelbase_m
    front_left = moment * params.rear_axle_m / (
        2.0 * params.front_half_track_m * wheelbase
    )
    rear_left = moment * params.front_axle_m / (
        2.0 * params.rear_half_track_m * wheelbase
    )
    return {
        "front_left_n": front_left,
        "front_right_n": -front_left,
        "rear_left_n": rear_left,
        "rear_right_n": -rear_left,
    }


def controllability_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    blocks = [b]
    for power in range(1, a.shape[0]):
        blocks.append(np.linalg.matrix_power(a, power) @ b)
    return np.concatenate(blocks, axis=1)


def observability_matrix(a: np.ndarray, c: np.ndarray) -> np.ndarray:
    blocks = [c]
    for power in range(1, a.shape[0]):
        blocks.append(c @ np.linalg.matrix_power(a, power))
    return np.concatenate(blocks, axis=0)


def audit_speed_grid(
    params: ReferenceFourStateParameters,
    speeds_mps: Iterable[float],
) -> Dict[str, Any]:
    c = measured_output_matrix()
    rows = []
    for speed in speeds_mps:
        a, b = state_input_matrices(params, float(speed))
        rows.append(
            {
                "speed_mps": float(speed),
                "a": a.tolist(),
                "b": b.tolist(),
                "finite": bool(np.isfinite(a).all() and np.isfinite(b).all()),
                "controllability_rank": int(np.linalg.matrix_rank(controllability_matrix(a, b))),
                "observability_rank": int(np.linalg.matrix_rank(observability_matrix(a, c))),
                "open_loop_spectral_abscissa": float(np.max(np.real(np.linalg.eigvals(a)))),
            }
        )
    return {
        "model_id": "viadero2023_four_state_dual_input_v1",
        "source_doi": "10.1109/TITS.2023.3321415",
        "state_order": list(STATE_ORDER),
        "input_order": list(INPUT_ORDER),
        "output_order": list(OUTPUT_ORDER),
        "parameters": asdict(params),
        "rows": rows,
    }

