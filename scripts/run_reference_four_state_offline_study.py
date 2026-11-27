from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hsp_carla.reference_four_state_controller import FourStateCostWeights
from hsp_carla.reference_four_state_offline import (
    OfflineScenario,
    default_offline_scenarios,
    schedule_for_weights,
    simulate_offline_run,
    summarize_offline_run,
)
from hsp_carla.reference_four_state_vehicle_model import source_parameters


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the paired four-state dual-input offline study."
    )
    parser.add_argument(
        "--inverse-report",
        type=Path,
        default=ROOT
        / "reports"
        / "reference_four_state_inverse_cost_v1_20261112"
        / "inverse_cost_report.json",
    )
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "reference_four_state_offline_study_v1",
    )
    return parser.parse_args()


def paired_variant(base: OfflineScenario, seed: int) -> OfflineScenario:
    rng = np.random.default_rng(91000 + int(seed) + sum(ord(c) for c in base.name))
    initial = np.asarray(base.initial_state, dtype=float)
    initial += rng.normal(0.0, [0.002, 0.008, 0.002, 0.008])
    force_scale = float(max(0.0, 1.0 + rng.normal(0.0, 0.06)))
    return replace(
        base,
        initial_state=tuple(initial.tolist()),
        lateral_force_n=base.lateral_force_n * force_scale,
        mass_scale=base.mass_scale * float(1.0 + rng.normal(0.0, 0.015)),
        cg_height_scale=base.cg_height_scale * float(1.0 + rng.normal(0.0, 0.01)),
        front_stiffness_scale=base.front_stiffness_scale
        * float(1.0 + rng.normal(0.0, 0.025)),
        rear_stiffness_scale=base.rear_stiffness_scale
        * float(1.0 + rng.normal(0.0, 0.025)),
    )


def bootstrap_interval(values: np.ndarray, replicates: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.empty(replicates, dtype=float)
    for index in range(replicates):
        sample = rng.integers(0, values.size, values.size)
        means[index] = float(np.mean(values[sample]))
    return tuple(np.quantile(means, [0.025, 0.975]).tolist())


def sign_flip_pvalue(values: np.ndarray, replicates: int, seed: int) -> float:
    observed = abs(float(np.mean(values)))
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(replicates):
        signs = rng.choice([-1.0, 1.0], size=values.size)
        exceed += abs(float(np.mean(values * signs))) >= observed
    return float((exceed + 1) / (replicates + 1))


def holm_adjust(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues), dtype=float)
    running = 0.0
    count = len(pvalues)
    for rank, index in enumerate(order):
        value = min(1.0, (count - rank) * pvalues[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows: list[dict]) -> list[dict]:
    metrics = [
        "beta_rms_rad",
        "yaw_rate_rms_rad_s",
        "roll_rms_rad",
        "roll_rate_rms_rad_s",
        "minimum_normalized_margin",
        "violation_samples",
        "steering_rms_rad",
        "moment_rms_nm",
        "intervention_samples",
        "actuator_limited_samples",
        "positive_slack_samples",
        "compute_p95_ms",
    ]
    methods = sorted({row["method"] for row in rows})
    result = []
    for method in methods:
        selected = [row for row in rows if row["method"] == method]
        output = {"method": method, "runs": len(selected)}
        for metric in metrics:
            values = np.asarray([float(row[metric]) for row in selected])
            output[f"{metric}_mean"] = float(np.mean(values))
            output[f"{metric}_median"] = float(np.median(values))
        result.append(output)
    return result


def make_figures(output: Path, rows: list[dict], representative: dict[str, object]) -> None:
    figure_dir = output / "figures"
    figure_dir.mkdir()
    methods = sorted({row["method"] for row in rows})
    labels = [method.replace("_", "\n") for method in methods]
    roll = [np.mean([r["roll_rms_rad"] for r in rows if r["method"] == method]) for method in methods]
    margin = [
        np.mean([r["minimum_normalized_margin"] for r in rows if r["method"] == method])
        for method in methods
    ]
    moment = [np.mean([r["moment_rms_nm"] for r in rows if r["method"] == method]) for method in methods]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.3), constrained_layout=True)
    axes[0].bar(range(len(methods)), np.rad2deg(roll), color="#4472C4")
    axes[0].set_ylabel("Roll RMS (deg)")
    axes[1].bar(range(len(methods)), margin, color="#70AD47")
    axes[1].set_ylabel("Minimum normalized margin")
    axes[2].bar(range(len(methods)), moment, color="#ED7D31")
    axes[2].set_ylabel("Anti-roll moment RMS (N m)")
    for axis in axes:
        axis.set_xticks(range(len(methods)), labels, rotation=45, ha="right", fontsize=7)
        axis.grid(axis="y", alpha=0.25)
    fig.savefig(figure_dir / "offline_method_comparison.pdf")
    plt.close(fig)

    selected_methods = [
        "steering_only_observer",
        "learned_dual_no_safety",
        "learned_dual_safety",
        "privileged_designed_full_state",
    ]
    fig, axes = plt.subplots(3, 1, figsize=(7.1, 6.5), sharex=True, constrained_layout=True)
    for method in selected_methods:
        run = representative[method]
        axes[0].plot(run.time_s, np.rad2deg(run.states[:, 2]), label=method.replace("_", " "))
        axes[1].plot(run.time_s, run.inputs[:, 0], label=method.replace("_", " "))
        axes[2].plot(run.time_s, run.inputs[:, 1], label=method.replace("_", " "))
    axes[0].set_ylabel("Roll angle (deg)")
    axes[1].set_ylabel("Steering (rad)")
    axes[2].set_ylabel("Moment (N m)")
    axes[2].set_xlabel("Time (s)")
    axes[0].legend(ncol=2, fontsize=7)
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.savefig(figure_dir / "near_boundary_time_series.pdf")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    if args.seeds < 2 or args.dt <= 0.0 or args.bootstrap < 100:
        raise ValueError("seeds must be >=2, dt positive, and bootstrap >=100")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "traces").mkdir()
    inverse_report = json.loads(args.inverse_report.read_text(encoding="utf-8"))
    learned_vector = np.asarray(inverse_report["learned_weights"], dtype=float)
    params = source_parameters()
    designed = FourStateCostWeights()
    learned = FourStateCostWeights.from_array(learned_vector)
    uniform = FourStateCostWeights.from_array(np.ones(7))
    random_vector = np.random.default_rng(4107).dirichlet(np.ones(7))
    random_cost = FourStateCostWeights.from_array(random_vector)
    schedules = {
        "designed": schedule_for_weights(params, designed),
        "learned": schedule_for_weights(params, learned),
        "uniform": schedule_for_weights(params, uniform),
        "random": schedule_for_weights(params, random_cost),
    }
    methods = {
        "steering_only_observer": (schedules["designed"], True, False, True),
        "uniform_dual_observer": (schedules["uniform"], True, False, False),
        "random_dual_observer": (schedules["random"], True, False, False),
        "designed_dual_observer": (schedules["designed"], True, False, False),
        "learned_dual_no_safety": (schedules["learned"], True, False, False),
        "learned_dual_safety": (schedules["learned"], True, True, False),
        "privileged_designed_full_state": (schedules["designed"], False, False, False),
    }
    rows: list[dict] = []
    representative: dict[str, object] = {}
    scenarios = list(default_offline_scenarios())
    for scenario_index, base in enumerate(scenarios):
        for seed in range(args.seeds):
            scenario = paired_variant(base, seed)
            for method_index, (method, settings) in enumerate(methods.items()):
                schedule, use_observer, use_safety, steering_only = settings
                run = simulate_offline_run(
                    scenario,
                    schedule,
                    params,
                    method=method,
                    seed=700000 + scenario_index * 1000 + seed,
                    dt=args.dt,
                    use_observer=use_observer,
                    use_safety_filter=use_safety,
                    steering_only=steering_only,
                )
                summary = summarize_offline_run(run)
                summary["pair_id"] = f"{base.name}__{seed:03d}"
                summary["model_id"] = "viadero2023_four_state_dual_input_v1"
                rows.append(summary)
                if base.name == "near_boundary_initial_state" and seed == 0:
                    representative[method] = run
                    np.savez_compressed(
                        args.output / "traces" / f"{method}.npz",
                        time_s=run.time_s,
                        speed_mps=run.speed_mps,
                        states=run.states,
                        estimates=run.estimates,
                        inputs=run.inputs,
                        nominal_inputs=run.nominal_inputs,
                        intervention=run.intervention,
                        actuator_limited=run.actuator_limited,
                        slack=run.slack,
                    )
    write_csv(args.output / "run_summary.csv", rows)
    aggregate_rows = aggregate(rows)
    write_csv(args.output / "method_aggregates.csv", aggregate_rows)

    primary_metrics = [
        "roll_rms_rad",
        "minimum_normalized_margin",
        "steering_rms_rad",
        "moment_rms_nm",
    ]
    complete = "learned_dual_safety"
    baselines = [method for method in methods if method != complete]
    comparisons = []
    raw_pvalues = []
    for metric_index, metric in enumerate(primary_metrics):
        complete_map = {
            row["pair_id"]: float(row[metric])
            for row in rows
            if row["method"] == complete
        }
        for baseline_index, baseline in enumerate(baselines):
            baseline_map = {
                row["pair_id"]: float(row[metric])
                for row in rows
                if row["method"] == baseline
            }
            pair_ids = sorted(set(complete_map) & set(baseline_map))
            differences = np.asarray(
                [complete_map[pair] - baseline_map[pair] for pair in pair_ids]
            )
            ci_low, ci_high = bootstrap_interval(
                differences,
                args.bootstrap,
                8000 + 100 * metric_index + baseline_index,
            )
            pvalue = sign_flip_pvalue(
                differences,
                args.bootstrap,
                9000 + 100 * metric_index + baseline_index,
            )
            raw_pvalues.append(pvalue)
            comparisons.append(
                {
                    "metric": metric,
                    "complete": complete,
                    "baseline": baseline,
                    "pairs": len(pair_ids),
                    "mean_difference": float(np.mean(differences)),
                    "median_difference": float(np.median(differences)),
                    "ci95": [ci_low, ci_high],
                    "sign_flip_p_raw": pvalue,
                }
            )
    adjusted = holm_adjust(raw_pvalues)
    for comparison, value in zip(comparisons, adjusted):
        comparison["holm_adjusted_p"] = value
    statistics = {
        "statistical_unit": "paired scenario-seed run",
        "bootstrap_replicates": args.bootstrap,
        "multiplicity_family": "four primary metrics by six baselines",
        "comparisons": comparisons,
    }
    (args.output / "paired_statistics.json").write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    make_figures(args.output, rows, representative)
    configuration = {
        "schema_version": "1.0.0",
        "model_id": "viadero2023_four_state_dual_input_v1",
        "dt_s": args.dt,
        "seeds_per_scenario": args.seeds,
        "scenario_count": len(scenarios),
        "method_count": len(methods),
        "expected_runs": len(scenarios) * args.seeds * len(methods),
        "methods": list(methods),
        "learned_weights": learned_vector.tolist(),
        "designed_weights": designed.as_array().tolist(),
        "uniform_weights": uniform.as_array().tolist(),
        "random_weights_seed_4107": random_vector.tolist(),
        "evidence_boundary": (
            "linear source-derived plant only; no CARLA or physical active-suspension claim"
        ),
    }
    (args.output / "study_config.json").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    finite = all(bool(row["finite"]) for row in rows)
    completed = len(rows)
    status = (
        "PASS_OFFLINE_STUDY_EXECUTION"
        if finite and completed == configuration["expected_runs"]
        else "FAIL_OFFLINE_STUDY_EXECUTION"
    )
    report = {
        "status": status,
        "completed_runs": completed,
        "expected_runs": configuration["expected_runs"],
        "all_finite": finite,
        "aggregates": aggregate_rows,
        "claim_boundary": (
            "Execution success and paired model-level outcomes do not establish CARLA "
            "actuator validity, global stability, or unique inverse-cost recovery."
        ),
    }
    (args.output / "study_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": status, "runs": completed, "output": str(args.output)}))
    return 0 if status.startswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
