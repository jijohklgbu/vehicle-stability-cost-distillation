from __future__ import annotations

import numpy as np
import pytest

from hsp_carla.reference_four_state_vehicle_model import (
    INPUT_DIM,
    OUTPUT_DIM,
    STATE_DIM,
    anti_roll_force_distribution,
    audit_speed_grid,
    measured_output_matrix,
    performance_output_matrix,
    source_parameters,
    state_input_matrices,
)


def test_declared_shapes_and_source_parameters() -> None:
    params = source_parameters()
    a, b = state_input_matrices(params, 20.0)
    assert (STATE_DIM, INPUT_DIM, OUTPUT_DIM) == (4, 2, 2)
    assert a.shape == (4, 4)
    assert b.shape == (4, 2)
    assert measured_output_matrix().shape == (2, 4)
    assert performance_output_matrix(20.0).shape == (3, 4)
    assert params.equivalent_roll_inertia_kgm2 == pytest.approx(599.625)


def test_second_input_is_pure_anti_roll_moment_channel() -> None:
    params = source_parameters()
    _, b = state_input_matrices(params, 15.0)
    np.testing.assert_allclose(b[:, 1], [0.0, 0.0, 0.0, 1.0 / params.roll_inertia_kgm2])


def test_source_coefficient_identities() -> None:
    params = source_parameters()
    speed = 20.0
    a, b = state_input_matrices(params, speed)
    ieq = params.equivalent_roll_inertia_kgm2
    cf = params.front_cornering_stiffness_n_rad
    cr = params.rear_cornering_stiffness_n_rad
    expected_a11 = -ieq * (cf + cr) / (
        params.roll_inertia_kgm2 * params.mass_kg * speed
    )
    expected_b00 = ieq * cf / (
        params.roll_inertia_kgm2 * params.mass_kg * speed
    )
    assert a[0, 0] == pytest.approx(expected_a11)
    assert b[0, 0] == pytest.approx(expected_b00)
    assert a[2, 3] == 1.0
    # Independent 20-m/s regression values transcribed from the source-derived
    # coefficient equations.  This guards every nonzero A/B entry, not only
    # matrix shape or rank.
    expected_a = np.array(
        [
            [-4.878605769230769, -1.0946893028846154, -0.993469110576923, -0.23643173076923077],
            [-19.218651543793317, -3.535624268611036, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [-37.01923076923077, -0.7185096153846153, -56.76966346153846, -13.510384615384615],
        ]
    )
    expected_b = np.array(
        [
            [2.6610576923076925, 0.0],
            [38.34728598433702, 0.0],
            [0.0, 0.0],
            [20.192307692307693, 0.0019230769230769232],
        ]
    )
    np.testing.assert_allclose(a, expected_a, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(b, expected_b, rtol=1e-12, atol=1e-12)


def test_force_distribution_is_antisymmetric_per_axle() -> None:
    forces = anti_roll_force_distribution(source_parameters(), 2400.0)
    assert forces["front_left_n"] == pytest.approx(-forces["front_right_n"])
    assert forces["rear_left_n"] == pytest.approx(-forces["rear_right_n"])


def test_declared_speed_interval_is_enforced() -> None:
    params = source_parameters()
    with pytest.raises(ValueError):
        state_input_matrices(params, 4.99)
    with pytest.raises(ValueError):
        state_input_matrices(params, 30.01)
    a, b = state_input_matrices(params, 35.0, clamp_speed=True)
    a_ref, b_ref = state_input_matrices(params, 30.0)
    np.testing.assert_allclose(a, a_ref)
    np.testing.assert_allclose(b, b_ref)


def test_grid_is_finite_controllable_and_observable() -> None:
    audit = audit_speed_grid(source_parameters(), [5.0, 10.0, 15.0, 20.0, 25.0, 30.0])
    assert len(audit["rows"]) == 6
    assert all(row["finite"] for row in audit["rows"])
    assert all(row["controllability_rank"] == 4 for row in audit["rows"])
    assert all(row["observability_rank"] == 4 for row in audit["rows"])
