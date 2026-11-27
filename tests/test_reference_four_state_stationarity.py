import numpy as np
import pytest

from hsp_carla.reference_four_state_controller import (
    FourStateCostScales,
    FourStateCostWeights,
    design_controller_node,
)
from hsp_carla.reference_four_state_stationarity import (
    fit_stationarity,
    state_input_scales,
    stationarity_system,
)
from hsp_carla.reference_four_state_vehicle_model import source_parameters


def test_seven_weights_recovered_from_state_action_samples():
    params, scales = source_parameters(), FourStateCostScales()
    truth = FourStateCostWeights(0.09, 0.09, 0.40, 0.16, 0.11, 0.07, 0.08)
    sx, _ = state_input_scales(scales)
    states = np.random.default_rng(43).uniform(-0.05, 0.05, (24, 4)) * sx
    designs, offsets = [], []
    for speed in (7.5, 22.5):
        gain = design_controller_node(params, speed, truth, scales).k
        design, offset, _ = stationarity_system(params, speed, states, -states @ gain.T, scales)
        designs.append(design)
        offsets.append(offset)
    fit = fit_stationarity(np.vstack(designs), np.concatenate(offsets))
    assert fit.rank == 6
    assert fit.residual_rms < 1e-9
    np.testing.assert_allclose(fit.weights, truth.as_array(), rtol=0, atol=1e-9)


def test_recovery_rejects_unexcited_demonstrations_and_cost_directions():
    with pytest.raises(ValueError, match="full-state gain"):
        stationarity_system(
            source_parameters(), 15, np.zeros((16, 4)), np.zeros((16, 2)), FourStateCostScales()
        )
    with pytest.raises(ValueError, match="Simplex tangent"):
        fit_stationarity(np.ones((8, 7)), np.zeros(8))
