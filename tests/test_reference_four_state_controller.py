from __future__ import annotations

import numpy as np

from hsp_carla.reference_four_state_controller import (
    FourStateCostScales,
    FourStateCostWeights,
    audit_gain_schedule,
    design_controller_node,
    design_gain_schedule,
    joint_feature_rows,
    joint_quadratic_cost,
    lateral_acceleration_map,
)
from hsp_carla.reference_four_state_vehicle_model import source_parameters


def test_joint_feature_cost_matches_direct_squared_features() -> None:
    params = source_parameters()
    scales = FourStateCostScales()
    weights = FourStateCostWeights()
    speed = 20.0
    rows = joint_feature_rows(params, speed, scales)
    q, n, r, joint = joint_quadratic_cost(params, speed, weights, scales)
    z = np.array([0.01, 0.08, 0.02, -0.05, 0.03, 600.0])
    direct = float(np.sum(weights.as_array() * (rows @ z) ** 2))
    floor = float(z @ joint @ z - direct)
    assert floor > 0.0
    reconstructed = np.block([[q, n], [n.T, r]])
    np.testing.assert_allclose(joint, reconstructed, rtol=0.0, atol=1.0e-13)


def test_lateral_acceleration_joint_map_is_consistent() -> None:
    params = source_parameters()
    speed = 15.0
    c_a, d_a = lateral_acceleration_map(params, speed)
    from hsp_carla.reference_four_state_vehicle_model import state_input_matrices

    a, b = state_input_matrices(params, speed)
    x = np.array([0.01, 0.1, 0.02, -0.03])
    u = np.array([0.02, 500.0])
    xdot = a @ x + b @ u
    expected = speed * (xdot[0] + x[1])
    np.testing.assert_allclose(
        c_a @ x + d_a @ u, expected, rtol=1.0e-12, atol=1.0e-12
    )


def test_local_mimo_controller_and_observer_are_stable() -> None:
    node = design_controller_node(
        source_parameters(), 20.0, FourStateCostWeights(), FourStateCostScales()
    )
    assert node.k.shape == (2, 4)
    assert node.l.shape == (4, 2)
    assert np.max(np.real(node.controller_poles)) < 0.0
    assert np.max(np.real(node.observer_poles)) < 0.0
    assert node.care_residual_norm < 1.0e-6
    assert node.observer_residual_norm < 1.0e-6
    assert node.joint_cost_min_eigenvalue > 0.0


def test_six_node_schedule_passes_local_audit_and_interpolates() -> None:
    schedule = design_gain_schedule(
        source_parameters(),
        [5.0, 10.0, 15.0, 20.0, 25.0, 30.0],
    )
    audit = audit_gain_schedule(schedule)
    assert audit["status"] == "PASS_LOCAL_CONTROLLER_AUDIT"
    k_low, l_low = schedule.matrices(20.0)
    k_high, l_high = schedule.matrices(25.0)
    k_mid, l_mid = schedule.matrices(22.5)
    np.testing.assert_allclose(k_mid, 0.5 * (k_low + k_high))
    np.testing.assert_allclose(l_mid, 0.5 * (l_low + l_high))


def test_weight_scaling_is_normalized() -> None:
    base = FourStateCostWeights().as_array()
    scaled = FourStateCostWeights.from_array(7.0 * base).as_array()
    np.testing.assert_allclose(base, scaled)
