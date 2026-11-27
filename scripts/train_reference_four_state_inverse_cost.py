from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from hsp_carla.reference_four_state_controller import (
    FEATURE_ORDER,
    FourStateCostScales,
    FourStateCostWeights,
)
from hsp_carla.reference_four_state_inverse_cost import (
    fit_pairwise_cost,
    ranking_metrics,
    trajectory_features,
)
from hsp_carla.reference_four_state_offline import (
    ActuatorLimits,
    OfflineScenario,
    rollout_open_loop_controls,
    schedule_for_weights,
    simulate_offline_run,
)
from hsp_carla.reference_four_state_vehicle_model import source_parameters


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and fit a trajectory-separated four-state inverse-cost dataset."
    )
    parser.add_argument("--episodes", type=int, default=180)
    parser.add_argument("--bootstrap", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "reference_four_state_inverse_cost_v1",
    )
    return parser.parse_args()


def limit_sequence(raw: np.ndarray, dt: float, limits: ActuatorLimits) -> np.ndarray:
    result = np.zeros_like(raw, dtype=float)
    absolute = np.asarray([limits.steering_rad, limits.anti_roll_moment_nm])
    rate = np.asarray(
        [limits.steering_rate_rad_s, limits.anti_roll_moment_rate_nm_s]
    )
    previous = np.zeros(2)
    for index, command in enumerate(raw):
        lower = np.maximum(-absolute, previous - rate * dt)
        upper = np.minimum(absolute, previous + rate * dt)
        result[index] = np.clip(command, lower, upper)
        previous = result[index]
    return result


def candidate_sequences(
    expert: np.ndarray, dt: float, rng: np.random.Generator
) -> list[tuple[str, np.ndarray]]:
    time_s = np.arange(expert.shape[0]) * dt
    alternatives: list[tuple[str, np.ndarray]] = []
    variants = {
        "steering_scale_low": expert * np.asarray([0.65, 1.0]),
        "steering_scale_high": expert * np.asarray([1.35, 1.0]),
        "moment_scale_low": expert * np.asarray([1.0, 0.55]),
        "moment_scale_high": expert * np.asarray([1.0, 1.45]),
        "steering_bias": expert + np.asarray([rng.choice([-0.018, 0.018]), 0.0]),
        "moment_bias": expert + np.asarray([0.0, rng.choice([-450.0, 450.0])]),
        "joint_delay": np.vstack([np.zeros((3, 2)), expert[:-3]]),
        "steering_sinusoid": expert
        + np.column_stack([0.025 * np.sin(2.0 * np.pi * 0.7 * time_s), np.zeros_like(time_s)]),
        "moment_sinusoid": expert
        + np.column_stack([np.zeros_like(time_s), 550.0 * np.sin(2.0 * np.pi * 0.9 * time_s)]),
    }
    limits = ActuatorLimits()
    for name, raw in variants.items():
        alternatives.append((name, limit_sequence(raw, dt, limits)))
    return alternatives


def make_scenario(index: int, rng: np.random.Generator) -> OfflineScenario:
    speed = float(rng.uniform(6.0, 29.0))
    duration = float(rng.uniform(2.5, 4.0))
    initial = (
        float(rng.uniform(-0.075, 0.075)),
        float(rng.uniform(-0.30, 0.30)),
        float(rng.uniform(-0.075, 0.075)),
        float(rng.uniform(-0.30, 0.30)),
    )
    force = float(rng.uniform(-1400.0, 1400.0))
    start = float(rng.uniform(0.4, max(0.5, duration - 1.2)))
    return OfflineScenario(
        name=f"ioc_episode_{index:04d}",
        duration_s=duration,
        speed_start_mps=speed,
        speed_end_mps=float(np.clip(speed + rng.uniform(-4.0, 4.0), 5.0, 30.0)),
        initial_state=initial,
        lateral_force_n=force,
        force_start_s=start,
        force_end_s=min(duration, start + float(rng.uniform(0.35, 0.9))),
        mass_scale=float(rng.uniform(0.95, 1.10)),
        cg_height_scale=float(rng.uniform(0.95, 1.08)),
        front_stiffness_scale=float(rng.uniform(0.80, 1.10)),
        rear_stiffness_scale=float(rng.uniform(0.80, 1.10)),
        measurement_noise_scale=0.0,
    )


def split_name(episode_index: int) -> str:
    remainder = episode_index % 10
    if remainder <= 1:
        return "test"
    if remainder <= 3:
        return "validation"
    return "train"


def main() -> int:
    args = parse_args()
    if args.episodes < 30 or args.bootstrap < 0 or args.dt <= 0.0:
        raise ValueError("episodes must be >=30, bootstrap nonnegative, and dt positive")
    args.output.mkdir(parents=True, exist_ok=False)
    params = source_parameters()
    scales = FourStateCostScales()
    designed = FourStateCostWeights()
    designed_vector = designed.as_array()
    expert_schedule = schedule_for_weights(params, designed)
    rng = np.random.default_rng(args.seed)
    differences: dict[str, list[np.ndarray]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    manifest_rows: list[dict] = []

    for episode_index in range(args.episodes):
        scenario = make_scenario(episode_index, rng)
        split = split_name(episode_index)
        expert_run = simulate_offline_run(
            scenario,
            expert_schedule,
            params,
            method="privileged_designed_cost_expert",
            seed=args.seed + episode_index,
            dt=args.dt,
            use_observer=False,
            use_safety_filter=False,
        )
        expert_features = trajectory_features(
            params,
            expert_run.states,
            expert_run.inputs,
            expert_run.speed_mps,
            scales,
        )
        for candidate_name, controls in candidate_sequences(expert_run.inputs, args.dt, rng):
            states, speeds = rollout_open_loop_controls(
                scenario, params, controls, dt=args.dt
            )
            alternative_features = trajectory_features(
                params, states, controls, speeds, scales
            )
            delta = alternative_features - expert_features
            differences[split].append(delta)
            manifest_rows.append(
                {
                    "episode_id": episode_index,
                    "scenario": scenario.name,
                    "split": split,
                    "candidate": candidate_name,
                    "speed_start_mps": scenario.speed_start_mps,
                    "speed_end_mps": scenario.speed_end_mps,
                    "duration_s": scenario.duration_s,
                    "designed_margin": float(delta @ designed_vector),
                }
            )

    arrays = {name: np.asarray(rows, dtype=float) for name, rows in differences.items()}
    fit = fit_pairwise_cost(arrays["train"])
    learned = fit.weights
    uniform = np.full(len(FEATURE_ORDER), 1.0 / len(FEATURE_ORDER))
    random_rng = np.random.default_rng(args.seed + 9001)
    random_weights = random_rng.dirichlet(np.ones(len(FEATURE_ORDER)), size=20)
    random_test_accuracy = [
        ranking_metrics(arrays["test"], vector)["pairwise_accuracy"]
        for vector in random_weights
    ]
    singular_values = np.linalg.svd(arrays["train"], compute_uv=False)
    condition_number = float(
        singular_values[0] / singular_values[-1]
        if singular_values[-1] > 0.0
        else np.inf
    )
    correlation = np.corrcoef(arrays["train"], rowvar=False)

    bootstrap_weights = []
    bootstrap_rng = np.random.default_rng(args.seed + 12345)
    for bootstrap_index in range(args.bootstrap):
        indices = bootstrap_rng.integers(0, arrays["train"].shape[0], arrays["train"].shape[0])
        replicate = fit_pairwise_cost(
            arrays["train"][indices],
            initialization_seeds=(args.seed + bootstrap_index,),
            max_iterations=500,
        )
        bootstrap_weights.append(replicate.weights)
    bootstrap_array = np.asarray(bootstrap_weights, dtype=float)
    if bootstrap_array.size:
        bootstrap_ci = np.quantile(bootstrap_array, [0.025, 0.975], axis=0)
    else:
        bootstrap_ci = np.full((2, len(FEATURE_ORDER)), np.nan)

    cosine = float(
        learned @ designed_vector
        / (np.linalg.norm(learned) * np.linalg.norm(designed_vector))
    )
    report = {
        "schema_version": "1.0.0",
        "model_id": "viadero2023_four_state_dual_input_v1",
        "dataset_scope": "computational full-state expert and model counterfactuals only",
        "episodes": args.episodes,
        "candidate_count_per_episode": 9,
        "split_pair_counts": {name: int(value.shape[0]) for name, value in arrays.items()},
        "feature_order": list(FEATURE_ORDER),
        "designed_weights_evaluator_only": designed_vector.tolist(),
        "learned_weights": learned.tolist(),
        "weight_cosine_similarity": cosine,
        "fit": {
            "loss": fit.loss,
            "success": fit.success,
            "iterations": fit.iterations,
            "initialization_seed": fit.initialization_seed,
            "gradient_norm": fit.gradient_norm,
        },
        "metrics": {
            split: {
                "learned": ranking_metrics(values, learned),
                "designed": ranking_metrics(values, designed_vector),
                "uniform": ranking_metrics(values, uniform),
            }
            for split, values in arrays.items()
        },
        "random_test_pairwise_accuracy": {
            "mean": float(np.mean(random_test_accuracy)),
            "minimum": float(np.min(random_test_accuracy)),
            "maximum": float(np.max(random_test_accuracy)),
        },
        "identifiability": {
            "singular_values": singular_values.tolist(),
            "effective_rank_default_tolerance": int(np.linalg.matrix_rank(arrays["train"])),
            "condition_number": condition_number,
            "feature_difference_correlation": correlation.tolist(),
            "bootstrap_replicates": args.bootstrap,
            "bootstrap_weight_ci95": bootstrap_ci.T.tolist(),
        },
        "evidence_boundary": (
            "The designed weights are used only for evaluator diagnostics. The learned "
            "weights are fitted from the declared expert-versus-counterfactual assumption; "
            "no claim of unique latent-cost recovery is made."
        ),
    }
    np.savez_compressed(
        args.output / "inverse_cost_dataset.npz",
        train=arrays["train"],
        validation=arrays["validation"],
        test=arrays["test"],
        designed_weights=designed_vector,
        learned_weights=learned,
        random_weights=random_weights,
        bootstrap_weights=bootstrap_array,
    )
    (args.output / "inverse_cost_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output / "episode_manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(
        json.dumps(
            {
                "status": "PASS_TRAINING_EXECUTION" if fit.success else "FAIL_TRAINING_EXECUTION",
                "output": str(args.output),
                "learned_weights": learned.tolist(),
                "test_accuracy": report["metrics"]["test"]["learned"]["pairwise_accuracy"],
                "cosine": cosine,
            },
            ensure_ascii=True,
        )
    )
    return 0 if fit.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
