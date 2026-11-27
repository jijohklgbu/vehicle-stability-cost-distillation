"""Reproducible offline experiments for the four-state dual-input model.

The simulator is intentionally separate from CARLA.  It evaluates the exact
linear source-derived plant, observer-based scheduled feedback, actuator limits,
and a sampled predictive safety projection.  Results from this module are
model-level evidence only.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from time import perf_counter
from typing import Callable, Sequence

import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.optimize import minimize

from .reference_four_state_controller import (
    FourStateCostScales,
    FourStateCostWeights,
    FourStateGainSchedule,
    design_gain_schedule,
    joint_quadratic_cost,
)
from .reference_four_state_vehicle_model import (
    ReferenceFourStateParameters,
    measured_output_matrix,
    state_input_matrices,
)


STATE_LIMITS = np.asarray([np.deg2rad(8.0), 0.60, np.deg2rad(8.0), 0.80])


@dataclass(frozen=True)
class ActuatorLimits:
    steering_rad: float = 0.50
    anti_roll_moment_nm: float = 4000.0
    steering_rate_rad_s: float = 1.50
    anti_roll_moment_rate_nm_s: float = 20000.0


@dataclass(frozen=True)
class OfflineScenario:
    name: str
    duration_s: float
    speed_start_mps: float
    speed_end_mps: float
    initial_state: tuple[float, float, float, float]
    lateral_force_n: float = 0.0
    force_start_s: float = 1.0
    force_end_s: float = 2.0
    yaw_lever_m: float = 0.35
    roll_lever_m: float = 0.35
    mass_scale: float = 1.0
    cg_height_scale: float = 1.0
    front_stiffness_scale: float = 1.0
    rear_stiffness_scale: float = 1.0
    measurement_noise_scale: float = 1.0

    def speed(self, time_s: float) -> float:
        fraction = np.clip(float(time_s) / self.duration_s, 0.0, 1.0)
        return float(self.speed_start_mps + fraction * (self.speed_end_mps - self.speed_start_mps))


@dataclass
class OfflineRun:
    method: str
    scenario: str
    seed: int
    time_s: np.ndarray
    speed_mps: np.ndarray
    states: np.ndarray
    estimates: np.ndarray
    inputs: np.ndarray
    nominal_inputs: np.ndarray
    intervention: np.ndarray
    actuator_limited: np.ndarray
    slack: np.ndarray
    compute_s: np.ndarray


def scenario_plant_parameters(
    nominal: ReferenceFourStateParameters, scenario: OfflineScenario
) -> ReferenceFourStateParameters:
    return replace(
        nominal,
        mass_kg=nominal.mass_kg * scenario.mass_scale,
        cg_to_roll_center_m=nominal.cg_to_roll_center_m * scenario.cg_height_scale,
        front_cornering_stiffness_n_rad=(
            nominal.front_cornering_stiffness_n_rad * scenario.front_stiffness_scale
        ),
        rear_cornering_stiffness_n_rad=(
            nominal.rear_cornering_stiffness_n_rad * scenario.rear_stiffness_scale
        ),
    )


def scenario_disturbance(
    scenario: OfflineScenario,
    params: ReferenceFourStateParameters,
    time_s: float,
    speed_mps: float,
) -> np.ndarray:
    if not scenario.force_start_s <= time_s <= scenario.force_end_s:
        return np.zeros(4)
    force = scenario.lateral_force_n
    return np.asarray(
        [
            force / (params.mass_kg * speed_mps),
            force * scenario.yaw_lever_m / params.yaw_inertia_kgm2,
            0.0,
            force * scenario.roll_lever_m / params.roll_inertia_kgm2,
        ],
        dtype=float,
    )


def _actuator_bounds(
    previous: np.ndarray, limits: ActuatorLimits, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    absolute = np.asarray([limits.steering_rad, limits.anti_roll_moment_nm])
    rate = np.asarray(
        [limits.steering_rate_rad_s, limits.anti_roll_moment_rate_nm_s]
    )
    lower = np.maximum(-absolute, previous - rate * dt)
    upper = np.minimum(absolute, previous + rate * dt)
    return lower, upper


def _project_box_rate(
    nominal: np.ndarray, previous: np.ndarray, limits: ActuatorLimits, dt: float
) -> np.ndarray:
    lower, upper = _actuator_bounds(previous, limits, dt)
    return np.clip(np.asarray(nominal, dtype=float), lower, upper)


def predictive_safety_projection(
    nominal: np.ndarray,
    state_estimate: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    disturbance: np.ndarray,
    previous: np.ndarray,
    limits: ActuatorLimits,
    dt: float,
    *,
    prediction_horizon_s: float = 0.12,
    state_limits: np.ndarray = STATE_LIMITS,
) -> tuple[np.ndarray, float, bool]:
    """Project a two-input command onto normalized sampled safety halfspaces.

    A second-order constant-input prediction is used so that steering and
    anti-roll moment can affect the roll-angle row despite its relative degree.
    Positive returned slack means that the normalized safety halfspaces were
    hard-infeasible within the actuator box.
    """

    x = np.asarray(state_estimate, dtype=float).reshape(4)
    u_nom = np.asarray(nominal, dtype=float).reshape(2)
    d = np.asarray(disturbance, dtype=float).reshape(4)
    bounds = np.asarray(state_limits, dtype=float).reshape(4)
    if np.any(bounds <= 0.0):
        raise ValueError("state_limits must be positive")
    lower, upper = _actuator_bounds(np.asarray(previous, dtype=float), limits, dt)
    u_box = np.clip(u_nom, lower, upper)
    horizon = float(prediction_horizon_s)
    base_rate = a @ x + d
    base = x + horizon * base_rate + 0.5 * horizon**2 * (a @ base_rate)
    gain = horizon * b + 0.5 * horizon**2 * (a @ b)

    h_safety = np.vstack([gain / bounds[:, None], -gain / bounds[:, None]])
    b_safety = np.concatenate(
        [(bounds - base) / bounds, (bounds + base) / bounds]
    )
    h_box = np.asarray([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    b_box = np.asarray([upper[0], -lower[0], upper[1], -lower[1]])
    h_all = np.vstack([h_safety, h_box])
    b_all = np.concatenate([b_safety, b_box])
    tolerance = 1.0e-10

    def feasible(candidate: np.ndarray) -> bool:
        return bool(np.all(h_all @ candidate <= b_all + tolerance))

    weight = np.diag(
        [1.0 / limits.steering_rad**2, 1.0 / limits.anti_roll_moment_nm**2]
    )
    weight_inv = np.linalg.inv(weight)
    candidates: list[np.ndarray] = []
    if feasible(u_box):
        candidates.append(u_box)
    for row, rhs in zip(h_all, b_all):
        denominator = float(row @ weight_inv @ row)
        if denominator <= 1.0e-16:
            continue
        projected = u_nom - weight_inv @ row * ((row @ u_nom - rhs) / denominator)
        if feasible(projected):
            candidates.append(projected)
    for first in range(h_all.shape[0]):
        for second in range(first + 1, h_all.shape[0]):
            matrix = np.vstack([h_all[first], h_all[second]])
            if abs(float(np.linalg.det(matrix))) <= 1.0e-14:
                continue
            intersection = np.linalg.solve(
                matrix, np.asarray([b_all[first], b_all[second]])
            )
            if feasible(intersection):
                candidates.append(intersection)
    if candidates:
        costs = [float((candidate - u_nom) @ weight @ (candidate - u_nom)) for candidate in candidates]
        selected = candidates[int(np.argmin(costs))]
        return selected, 0.0, bool(np.linalg.norm(selected - u_nom) > 1.0e-9)

    # Hard safety is infeasible: minimize the maximum normalized violation
    # inside the non-relaxable actuator rectangle, then break ties by distance.
    def objective(vector: np.ndarray) -> float:
        delta = vector[:2] - u_nom
        return float(vector[2] + 1.0e-8 * delta @ weight @ delta)

    constraints = []
    for row, rhs in zip(h_safety, b_safety):
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda vector, row=row, rhs=rhs: vector[2] - (row @ vector[:2] - rhs),
            }
        )
    result = minimize(
        objective,
        np.asarray([u_box[0], u_box[1], max(0.0, np.max(h_safety @ u_box - b_safety))]),
        method="SLSQP",
        bounds=[(lower[0], upper[0]), (lower[1], upper[1]), (0.0, None)],
        constraints=constraints,
        options={"ftol": 1.0e-12, "maxiter": 200},
    )
    if not result.success:
        selected = u_box
        slack = float(max(0.0, np.max(h_safety @ selected - b_safety)))
    else:
        selected = result.x[:2]
        slack = float(max(0.0, result.x[2]))
    return selected, slack, True


@lru_cache(maxsize=4096)
def steering_only_gain(
    params: ReferenceFourStateParameters,
    speed_mps: float,
    weights: FourStateCostWeights,
    scales: FourStateCostScales,
) -> np.ndarray:
    a, b = state_input_matrices(params, speed_mps)
    q, n, r, _ = joint_quadratic_cost(params, speed_mps, weights, scales)
    b_steer = b[:, :1]
    n_steer = n[:, :1]
    r_steer = r[:1, :1]
    r_inv = np.linalg.inv(r_steer)
    a_bar = a - b_steer @ r_inv @ n_steer.T
    q_bar = q - n_steer @ r_inv @ n_steer.T
    p = solve_continuous_are(a_bar, b_steer, q_bar, r_steer)
    return r_inv @ (b_steer.T @ p + n_steer.T)


def _rk4_step(
    state: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    control: np.ndarray,
    disturbance: np.ndarray,
    dt: float,
) -> np.ndarray:
    def derivative(value: np.ndarray) -> np.ndarray:
        return a @ value + b @ control + disturbance

    k1 = derivative(state)
    k2 = derivative(state + 0.5 * dt * k1)
    k3 = derivative(state + 0.5 * dt * k2)
    k4 = derivative(state + dt * k3)
    return state + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def rollout_open_loop_controls(
    scenario: OfflineScenario,
    params: ReferenceFourStateParameters,
    controls: np.ndarray,
    *,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate one complete trajectory under a precomputed control sequence."""

    commands = np.asarray(controls, dtype=float)
    if commands.ndim != 2 or commands.shape[1] != 2:
        raise ValueError("controls must have shape (T, 2)")
    plant_params = scenario_plant_parameters(params, scenario)
    states = np.zeros((commands.shape[0], 4), dtype=float)
    speeds = np.empty(commands.shape[0], dtype=float)
    states[0] = np.asarray(scenario.initial_state, dtype=float)
    for index in range(commands.shape[0]):
        time_value = index * dt
        speeds[index] = scenario.speed(time_value)
        if index == commands.shape[0] - 1:
            continue
        a, b = state_input_matrices(plant_params, speeds[index])
        disturbance = scenario_disturbance(
            scenario, plant_params, time_value, speeds[index]
        )
        states[index + 1] = _rk4_step(
            states[index], a, b, commands[index], disturbance, dt
        )
    return states, speeds


def simulate_offline_run(
    scenario: OfflineScenario,
    schedule: FourStateGainSchedule,
    nominal_params: ReferenceFourStateParameters,
    *,
    method: str,
    seed: int,
    dt: float = 0.01,
    use_observer: bool = True,
    use_safety_filter: bool = True,
    steering_only: bool = False,
    limits: ActuatorLimits | None = None,
    disturbance_override: Callable[[float, float], np.ndarray] | None = None,
) -> OfflineRun:
    limits = limits or ActuatorLimits()
    plant_params = scenario_plant_parameters(nominal_params, scenario)
    steps = int(round(scenario.duration_s / dt)) + 1
    time_s = np.arange(steps, dtype=float) * dt
    speed = np.asarray([scenario.speed(value) for value in time_s])
    states = np.zeros((steps, 4), dtype=float)
    estimates = np.zeros((steps, 4), dtype=float)
    inputs = np.zeros((steps, 2), dtype=float)
    nominal_inputs = np.zeros((steps, 2), dtype=float)
    intervention = np.zeros(steps, dtype=bool)
    actuator_limited = np.zeros(steps, dtype=bool)
    slack = np.zeros(steps, dtype=float)
    compute_s = np.zeros(steps, dtype=float)
    states[0] = np.asarray(scenario.initial_state, dtype=float)
    estimates[0, 1] = states[0, 1]
    estimates[0, 3] = states[0, 3]
    rng = np.random.default_rng(int(seed))
    c = measured_output_matrix()
    noise_sigma = scenario.measurement_noise_scale * np.asarray([0.002, 0.004])
    scales = FourStateCostScales()
    default_weights = FourStateCostWeights()

    for index in range(steps - 1):
        tic = perf_counter()
        vx = speed[index]
        a_nom, b_nom = state_input_matrices(nominal_params, vx)
        a_plant, b_plant = state_input_matrices(plant_params, vx)
        disturbance = (
            disturbance_override(time_s[index], vx)
            if disturbance_override is not None
            else scenario_disturbance(scenario, plant_params, time_s[index], vx)
        )
        k, l = schedule.matrices(vx)
        control_state = estimates[index] if use_observer else states[index]
        nominal = -k @ control_state
        if steering_only:
            k_steer = steering_only_gain(
                nominal_params, vx, default_weights, scales
            )
            nominal = np.asarray([float((-k_steer @ control_state).item()), 0.0])
        nominal_inputs[index] = nominal
        previous = inputs[index - 1] if index > 0 else np.zeros(2)
        box_limited = _project_box_rate(nominal, previous, limits, dt)
        actuator_limited[index] = bool(
            np.linalg.norm(box_limited - nominal) > 1.0e-9
        )
        if use_safety_filter:
            applied, current_slack, changed = predictive_safety_projection(
                nominal,
                control_state,
                a_nom,
                b_nom,
                # The deployed safety layer does not receive the evaluator's
                # true disturbance.  Unmeasured force enters only the plant.
                np.zeros(4),
                previous,
                limits,
                dt,
            )
            slack[index] = current_slack
            intervention[index] = bool(
                changed and np.linalg.norm(applied - box_limited) > 1.0e-9
            )
        else:
            applied = box_limited
            intervention[index] = False
        if steering_only:
            applied[1] = 0.0
        inputs[index] = applied

        measurement = c @ states[index] + rng.normal(0.0, noise_sigma)
        estimate_derivative = (
            a_nom @ estimates[index]
            + b_nom @ applied
            + l @ (measurement - c @ estimates[index])
        )
        estimates[index + 1] = estimates[index] + dt * estimate_derivative
        states[index + 1] = _rk4_step(
            states[index], a_plant, b_plant, applied, disturbance, dt
        )
        compute_s[index] = perf_counter() - tic

    inputs[-1] = inputs[-2]
    nominal_inputs[-1] = nominal_inputs[-2]
    intervention[-1] = intervention[-2]
    actuator_limited[-1] = actuator_limited[-2]
    slack[-1] = slack[-2]
    compute_s[-1] = compute_s[-2]
    return OfflineRun(
        method=method,
        scenario=scenario.name,
        seed=int(seed),
        time_s=time_s,
        speed_mps=speed,
        states=states,
        estimates=estimates,
        inputs=inputs,
        nominal_inputs=nominal_inputs,
        intervention=intervention,
        actuator_limited=actuator_limited,
        slack=slack,
        compute_s=compute_s,
    )


def summarize_offline_run(run: OfflineRun) -> dict:
    normalized = np.abs(run.states) / STATE_LIMITS[None, :]
    margin = 1.0 - np.max(normalized, axis=1)
    estimation_error = run.states - run.estimates
    return {
        "method": run.method,
        "scenario": run.scenario,
        "seed": run.seed,
        "samples": int(run.time_s.size),
        "duration_s": float(run.time_s[-1]),
        "mean_speed_mps": float(np.mean(run.speed_mps)),
        "beta_rms_rad": float(np.sqrt(np.mean(run.states[:, 0] ** 2))),
        "yaw_rate_rms_rad_s": float(np.sqrt(np.mean(run.states[:, 1] ** 2))),
        "roll_rms_rad": float(np.sqrt(np.mean(run.states[:, 2] ** 2))),
        "roll_rate_rms_rad_s": float(np.sqrt(np.mean(run.states[:, 3] ** 2))),
        "max_abs_beta_rad": float(np.max(np.abs(run.states[:, 0]))),
        "max_abs_yaw_rate_rad_s": float(np.max(np.abs(run.states[:, 1]))),
        "max_abs_roll_rad": float(np.max(np.abs(run.states[:, 2]))),
        "max_abs_roll_rate_rad_s": float(np.max(np.abs(run.states[:, 3]))),
        "minimum_normalized_margin": float(np.min(margin)),
        "violation_samples": int(np.sum(margin < 0.0)),
        "steering_rms_rad": float(np.sqrt(np.mean(run.inputs[:, 0] ** 2))),
        "moment_rms_nm": float(np.sqrt(np.mean(run.inputs[:, 1] ** 2))),
        "steering_tv_rad": float(np.sum(np.abs(np.diff(run.inputs[:, 0])))),
        "moment_tv_nm": float(np.sum(np.abs(np.diff(run.inputs[:, 1])))),
        "intervention_samples": int(np.sum(run.intervention)),
        "actuator_limited_samples": int(np.sum(run.actuator_limited)),
        "positive_slack_samples": int(np.sum(run.slack > 1.0e-10)),
        "maximum_slack": float(np.max(run.slack)),
        "estimation_rmse": float(np.sqrt(np.mean(estimation_error**2))),
        "compute_p50_ms": float(1000.0 * np.quantile(run.compute_s, 0.50)),
        "compute_p95_ms": float(1000.0 * np.quantile(run.compute_s, 0.95)),
        "compute_p99_ms": float(1000.0 * np.quantile(run.compute_s, 0.99)),
        "finite": bool(
            np.isfinite(run.states).all()
            and np.isfinite(run.estimates).all()
            and np.isfinite(run.inputs).all()
        ),
    }


def default_offline_scenarios() -> Sequence[OfflineScenario]:
    return (
        OfflineScenario(
            "initial_yaw_roll",
            6.0,
            15.0,
            15.0,
            (0.04, 0.20, 0.05, 0.10),
        ),
        OfflineScenario(
            "crosswind_pulse",
            6.0,
            20.0,
            20.0,
            (0.0, 0.0, 0.0, 0.0),
            lateral_force_n=1300.0,
        ),
        OfflineScenario(
            "reduced_cornering_stiffness",
            6.0,
            22.0,
            22.0,
            (0.03, 0.12, 0.04, 0.0),
            front_stiffness_scale=0.65,
            rear_stiffness_scale=0.65,
        ),
        OfflineScenario(
            "mass_cg_mismatch",
            6.0,
            18.0,
            18.0,
            (0.03, 0.15, 0.05, 0.05),
            mass_scale=1.20,
            cg_height_scale=1.15,
        ),
        OfflineScenario(
            "speed_ramp_crosswind",
            8.0,
            8.0,
            28.0,
            (0.02, 0.08, 0.03, 0.0),
            lateral_force_n=1000.0,
            force_start_s=3.0,
            force_end_s=5.0,
        ),
        OfflineScenario(
            "near_boundary_initial_state",
            6.0,
            25.0,
            25.0,
            (0.105, 0.44, 0.105, 0.45),
            measurement_noise_scale=1.5,
        ),
    )


def schedule_for_weights(
    params: ReferenceFourStateParameters,
    weights: FourStateCostWeights,
) -> FourStateGainSchedule:
    return design_gain_schedule(
        params, [5.0, 10.0, 15.0, 20.0, 25.0, 30.0], weights
    )
