from __future__ import annotations

import numpy as np

from hsp_carla.reference_four_state_controller import FourStateCostWeights
from hsp_carla.reference_four_state_offline import (
    ActuatorLimits,
    OfflineScenario,
    predictive_safety_projection,
    schedule_for_weights,
    simulate_offline_run,
    summarize_offline_run,
)
from hsp_carla.reference_four_state_vehicle_model import (
    source_parameters,
    state_input_matrices,
)


def test_predictive_filter_respects_actuator_box_and_rate() -> None:
    params = source_parameters()
    a, b = state_input_matrices(params, 20.0)
    limits = ActuatorLimits()
    control, slack, changed = predictive_safety_projection(
        np.array([1.0, 10000.0]),
        np.array([0.11, 0.45, 0.11, 0.40]),
        a,
        b,
        np.zeros(4),
        np.zeros(2),
        limits,
        0.01,
    )
    assert abs(control[0]) <= limits.steering_rate_rad_s * 0.01 + 1.0e-12
    assert abs(control[1]) <= limits.anti_roll_moment_rate_nm_s * 0.01 + 1.0e-12
    assert slack >= 0.0
    assert changed


def test_short_output_feedback_run_is_finite() -> None:
    params = source_parameters()
    schedule = schedule_for_weights(params, FourStateCostWeights())
    scenario = OfflineScenario(
        "unit_smoke", 0.5, 20.0, 20.0, (0.02, 0.1, 0.03, 0.0)
    )
    run = simulate_offline_run(
        scenario,
        schedule,
        params,
        method="complete",
        seed=5,
    )
    summary = summarize_offline_run(run)
    assert summary["finite"]
    assert summary["samples"] == 51
    assert np.max(np.abs(run.inputs[:, 0])) <= 0.5 + 1.0e-12
    assert np.max(np.abs(run.inputs[:, 1])) <= 4000.0 + 1.0e-9
