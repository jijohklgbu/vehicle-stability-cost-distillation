"""Reproduce known-cost recovery from fixed-speed vehicle demonstrations."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hsp_carla.reference_four_state_controller import (  # noqa: E402
    FEATURE_ORDER,
    FourStateCostScales,
    FourStateCostWeights,
    design_controller_node,
)
from hsp_carla.reference_four_state_inverse_cost import ranking_metrics  # noqa: E402
from hsp_carla.reference_four_state_stationarity import (  # noqa: E402
    fit_stationarity,
    state_input_scales,
    stationarity_system,
)
from hsp_carla.reference_four_state_vehicle_model import source_parameters  # noqa: E402


TRAIN_SPEEDS = (5, 15, 30)
TEST_SPEEDS = (10, 20, 25)
PROFILES = {
    "designed": FourStateCostWeights(),
    "roll_oriented": FourStateCostWeights(0.09, 0.09, 0.40, 0.16, 0.11, 0.07, 0.08),
    "effort_oriented": FourStateCostWeights(0.09, 0.09, 0.12, 0.10, 0.10, 0.24, 0.26),
    "yaw_oriented": FourStateCostWeights(0.22, 0.33, 0.09, 0.08, 0.13, 0.07, 0.08),
}
DT = 0.01
STEPS = 120
EPISODES = 12
NOISE_TRIALS = 20
BASE_SEED = 20261120


def expert_demos(params, teacher, speeds, scales, seed):
    """Keep teacher design inputs on the data-generation side only."""
    sx, su = state_input_scales(scales)
    rng = np.random.default_rng(seed)
    data = {}
    for speed in speeds:
        node = design_controller_node(params, speed, teacher, scales)
        step = expm(DT * (node.a - node.b @ node.k))
        x = np.empty((EPISODES, STEPS, 4))
        x[:, 0, :] = rng.uniform(-0.10, 0.10, (EPISODES, 4)) * sx
        for tick in range(1, STEPS):
            x[:, tick, :] = x[:, tick - 1, :] @ step.T
        u = -x @ node.k.T
        if np.max(np.abs(u / su)) >= 1.0:
            raise RuntimeError("Nominal input left the declared magnitude envelope")
        data[speed] = (x, u)
    return data


def estimate(params, demos, scales, *, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    blocks, offsets, conditions = [], [], []
    for speed, (states, actions) in demos.items():
        x, u = states.reshape(-1, 4), actions.reshape(-1, 2)
        if noise:
            x = x + rng.standard_normal(x.shape) * noise * np.sqrt(np.mean(x**2, axis=0))
            u = u + rng.standard_normal(u.shape) * noise * np.sqrt(np.mean(u**2, axis=0))
        block, offset, condition = stationarity_system(params, speed, x, u, scales)
        blocks.append(block)
        offsets.append(offset)
        conditions.append(condition)
    return fit_stationarity(np.vstack(blocks), np.concatenate(offsets)), conditions


def evaluate(params, test_data, scales, fit, truth):
    weights = fit.weights
    recovered = FourStateCostWeights.from_array(weights)
    errors = {}
    for speed, (x, u) in test_data.items():
        k = design_controller_node(params, speed, recovered, scales).k
        difference = (-x @ k.T) - u
        errors[str(speed)] = (
            np.linalg.norm(difference.reshape(-1, 2), axis=0)
            / np.linalg.norm(u.reshape(-1, 2), axis=0)
        ).tolist()
    return {
        "weights": weights.tolist(),
        "weight_l1": float(np.abs(weights - truth).sum()),
        "cosine": float((weights @ truth) / (np.linalg.norm(weights) * np.linalg.norm(truth))),
        "tangent_rank": fit.rank,
        "tangent_singular_values": fit.singular_values.tolist(),
        "tangent_condition": fit.condition,
        "stationarity_residual_rms": fit.residual_rms,
        "heldout_action_relative_rms_by_speed": errors,
        "heldout_max_action_relative_rms": float(np.max(list(errors.values()))),
    }


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    params, scales = source_parameters(), FourStateCostScales()
    mismatched = replace(
        params,
        front_cornering_stiffness_n_rad=params.front_cornering_stiffness_n_rad * 0.95,
        rear_cornering_stiffness_n_rad=params.rear_cornering_stiffness_n_rad * 0.95,
    )
    protocol = {
        "feature_order": FEATURE_ORDER,
        "training_speeds_mps": TRAIN_SPEEDS,
        "heldout_speeds_mps": TEST_SPEEDS,
        "single_speed_ablation_mps": 15,
        "base_training_seed": BASE_SEED,
        "base_heldout_seed": BASE_SEED + 100,
        "noise_trials_per_profile_and_level": NOISE_TRIALS,
        "noise_fraction_of_training_channel_rms": [0.001, 0.005],
        "analysis_cornering_stiffness_ratio_in_mismatch": 0.95,
        "episodes_per_profile_speed": EPISODES,
        "samples_per_episode": STEPS,
        "sample_period_s": DT,
        "acceptance": {"nominal_l1_max": 1e-8, "nominal_action_relative_rms_max": 1e-8,
                       "noise_0.001_l1_p95_max": 0.10, "noise_0.001_action_rms_p95_max": 0.10},
        "scope": "Known dynamics, exact continuous fixed-speed expert, nominal full-state input logs. "
                 "No rate limiter, safety projection, or actuator transfer in the recovery benchmark.",
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    raw, results = {}, {}
    for index, (name, teacher) in enumerate(PROFILES.items()):
        train = expert_demos(params, teacher, TRAIN_SPEEDS, scales, BASE_SEED + index)
        test = expert_demos(params, teacher, TEST_SPEEDS, scales, BASE_SEED + 100 + index)
        for split, demonstrations in (("train", train), ("test", test)):
            for speed, (x, u) in demonstrations.items():
                raw[f"{name}_{split}_{speed}_x"] = x
                raw[f"{name}_{split}_{speed}_u"] = u
        pooled, conditions = estimate(params, train, scales)
        single, _ = estimate(params, {15: train[15]}, scales)
        different_model, _ = estimate(mismatched, train, scales)
        truth = teacher.as_array()
        record = {
            "evaluator_only_weights": truth.tolist(),
            "training_state_conditions": conditions,
            "clean_pooled": evaluate(params, test, scales, pooled, truth),
            "clean_single_speed": evaluate(params, test, scales, single, truth),
            "cornering_stiffness_mismatch": evaluate(params, test, scales, different_model, truth),
            "noise": {},
        }
        for level in protocol["noise_fraction_of_training_channel_rms"]:
            trials = []
            for trial in range(NOISE_TRIALS):
                noise_seed = BASE_SEED + 1000 + 100 * index + trial
                fit, _ = estimate(params, train, scales, noise=level, seed=noise_seed)
                score = evaluate(params, test, scales, fit, truth)
                score["seed"] = noise_seed
                trials.append(score)
            record["noise"][str(level)] = {
                "trials": trials,
                **{
                    f"{metric}_quantiles_05_50_95": np.quantile(
                        [trial[metric] for trial in trials], [0.05, 0.50, 0.95]
                    ).tolist()
                    for metric in ("weight_l1", "heldout_max_action_relative_rms")
                },
            }
        results[name] = record
    np.savez_compressed(args.output / "demonstrations.npz", **raw)
    original = ROOT / "reports/reference_four_state_inverse_cost_v1_20261112/inverse_cost_dataset.npz"
    recovered = results["designed"]["clean_pooled"]["weights"]
    with np.load(original, allow_pickle=False) as archive:
        archived = {
            name: ranking_metrics(archive["test"], weights)
            for name, weights in {
                "stationarity": recovered,
                "pairwise": archive["learned_weights"],
                "uniform": np.full(len(FEATURE_ORDER), 1.0 / len(FEATURE_ORDER)),
                "teacher": archive["designed_weights"],
            }.items()
        }
    thresholds = protocol["acceptance"]
    gates = {
        "nominal": all(
            item["clean_pooled"]["tangent_rank"] == len(FEATURE_ORDER) - 1
            and item["clean_pooled"]["weight_l1"] <= thresholds["nominal_l1_max"]
            and item["clean_pooled"]["heldout_max_action_relative_rms"]
            <= thresholds["nominal_action_relative_rms_max"]
            for item in results.values()
        ),
        "small_noise": all(
            item["noise"]["0.001"]["weight_l1_quantiles_05_50_95"][2]
            <= thresholds["noise_0.001_l1_p95_max"]
            and item["noise"]["0.001"]["heldout_max_action_relative_rms_quantiles_05_50_95"][2]
            <= thresholds["noise_0.001_action_rms_p95_max"]
            for item in results.values()
        ),
    }
    sources = [Path(__file__), ROOT / "src/hsp_carla/reference_four_state_stationarity.py",
               ROOT / "src/hsp_carla/reference_four_state_controller.py",
               ROOT / "src/hsp_carla/reference_four_state_vehicle_model.py"]
    report = {
        "gates": gates,
        "protocol": protocol,
        "profiles": results,
        "archived_candidate_ranking": archived,
        "sha256": {path.name: sha256(path) for path in [*sources, original]},
    }
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output), "gates": gates}), flush=True)
    return 0 if all(gates.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
