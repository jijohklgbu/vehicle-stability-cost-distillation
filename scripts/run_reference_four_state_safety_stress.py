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
    STATE_LIMITS,
    OfflineScenario,
    schedule_for_weights,
    simulate_offline_run,
    summarize_offline_run,
)
from hsp_carla.reference_four_state_vehicle_model import source_parameters


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run paired near-boundary safety-filter stress tests."
    )
    parser.add_argument(
        "--inverse-report",
        type=Path,
        default=ROOT
        / "reports"
        / "reference_four_state_inverse_cost_v1_20261112"
        / "inverse_cost_report.json",
    )
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "reference_four_state_safety_stress_v1",
    )
    return parser.parse_args()


def scenarios() -> tuple[OfflineScenario, ...]:
    return (
        OfflineScenario(
            "beta_yaw_boundary",
            6.0,
            25.0,
            25.0,
            (0.130, 0.55, 0.085, 0.25),
            lateral_force_n=1200.0,
            force_start_s=0.20,
            force_end_s=1.20,
        ),
        OfflineScenario(
            "roll_boundary",
            6.0,
            22.0,
            22.0,
            (0.080, 0.35, 0.130, 0.65),
            lateral_force_n=900.0,
            force_start_s=0.25,
            force_end_s=1.30,
        ),
        OfflineScenario(
            "low_stiffness_boundary",
            6.0,
            25.0,
            25.0,
            (0.115, 0.48, 0.120, 0.55),
            lateral_force_n=1500.0,
            force_start_s=0.20,
            force_end_s=1.40,
            front_stiffness_scale=0.55,
            rear_stiffness_scale=0.55,
        ),
        OfflineScenario(
            "mass_cg_boundary",
            6.0,
            23.0,
            23.0,
            (0.110, 0.46, 0.125, 0.60),
            lateral_force_n=1300.0,
            force_start_s=0.20,
            force_end_s=1.30,
            mass_scale=1.20,
            cg_height_scale=1.15,
        ),
    )


def paired_variant(base: OfflineScenario, seed: int) -> OfflineScenario:
    rng = np.random.default_rng(52000 + seed + sum(ord(char) for char in base.name))
    initial = np.asarray(base.initial_state) + rng.normal(0.0, [0.0015, 0.006, 0.0015, 0.006])
    initial = np.clip(initial, -0.97 * STATE_LIMITS, 0.97 * STATE_LIMITS)
    return replace(
        base,
        initial_state=tuple(initial.tolist()),
        lateral_force_n=base.lateral_force_n * float(1.0 + rng.normal(0.0, 0.04)),
        front_stiffness_scale=base.front_stiffness_scale * float(1.0 + rng.normal(0.0, 0.015)),
        rear_stiffness_scale=base.rear_stiffness_scale * float(1.0 + rng.normal(0.0, 0.015)),
    )


def main() -> int:
    args = parse_args()
    if args.seeds < 2 or args.dt <= 0.0:
        raise ValueError("seeds must be >=2 and dt positive")
    args.output.mkdir(parents=True, exist_ok=False)
    report = json.loads(args.inverse_report.read_text(encoding="utf-8"))
    weights = FourStateCostWeights.from_array(report["learned_weights"])
    params = source_parameters()
    schedule = schedule_for_weights(params, weights)
    rows = []
    for scenario_index, base in enumerate(scenarios()):
        for seed in range(args.seeds):
            variant = paired_variant(base, seed)
            for use_filter in (False, True):
                method = "learned_with_safety" if use_filter else "learned_without_safety"
                run = simulate_offline_run(
                    variant,
                    schedule,
                    params,
                    method=method,
                    seed=880000 + 1000 * scenario_index + seed,
                    dt=args.dt,
                    use_observer=True,
                    use_safety_filter=use_filter,
                )
                summary = summarize_offline_run(run)
                summary["pair_id"] = f"{base.name}__{seed:03d}"
                rows.append(summary)
    with (args.output / "run_summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metrics = [
        "minimum_normalized_margin",
        "violation_samples",
        "roll_rms_rad",
        "steering_rms_rad",
        "moment_rms_nm",
    ]
    comparisons = {}
    for metric in metrics:
        with_filter = {
            row["pair_id"]: float(row[metric])
            for row in rows
            if row["method"] == "learned_with_safety"
        }
        without_filter = {
            row["pair_id"]: float(row[metric])
            for row in rows
            if row["method"] == "learned_without_safety"
        }
        pair_ids = sorted(set(with_filter) & set(without_filter))
        differences = np.asarray(
            [with_filter[pair] - without_filter[pair] for pair in pair_ids]
        )
        rng = np.random.default_rng(47000 + metrics.index(metric))
        bootstrap = np.asarray(
            [
                np.mean(differences[rng.integers(0, differences.size, differences.size)])
                for _ in range(10000)
            ]
        )
        comparisons[metric] = {
            "pairs": len(pair_ids),
            "mean_difference_with_minus_without": float(np.mean(differences)),
            "median_difference_with_minus_without": float(np.median(differences)),
            "ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            "identical_pair_fraction": float(np.mean(np.isclose(differences, 0.0, atol=1.0e-12))),
        }
    filtered = [row for row in rows if row["method"] == "learned_with_safety"]
    unfiltered = [row for row in rows if row["method"] == "learned_without_safety"]
    summary_report = {
        "schema_version": "1.0.0",
        "status": "PASS_SAFETY_STRESS_EXECUTION",
        "pairs": len(filtered),
        "scenario_count": len(scenarios()),
        "seeds_per_scenario": args.seeds,
        "filtered_intervention_samples": int(sum(row["intervention_samples"] for row in filtered)),
        "filtered_positive_slack_samples": int(sum(row["positive_slack_samples"] for row in filtered)),
        "filtered_violation_samples": int(sum(row["violation_samples"] for row in filtered)),
        "unfiltered_violation_samples": int(sum(row["violation_samples"] for row in unfiltered)),
        "comparisons": comparisons,
        "claim_boundary": (
            "The stress suite starts inside but near the declared state limits. A completed "
            "test is not evidence of safety benefit unless paired true-state outcomes improve."
        ),
    }
    (args.output / "stress_report.json").write_text(
        json.dumps(summary_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    labels = ["Without safety", "With safety"]
    violations = [
        summary_report["unfiltered_violation_samples"],
        summary_report["filtered_violation_samples"],
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), constrained_layout=True)
    axes[0].bar(labels, violations, color=["#A5A5A5", "#4472C4"])
    axes[0].set_ylabel("True-state violation samples")
    intervention_by_scenario = []
    names = []
    for base in scenarios():
        names.append(base.name.replace("_boundary", "").replace("_", "\n"))
        intervention_by_scenario.append(
            sum(
                row["intervention_samples"]
                for row in filtered
                if row["scenario"] == base.name
            )
        )
    axes[1].bar(names, intervention_by_scenario, color="#70AD47")
    axes[1].set_ylabel("Safety intervention samples")
    if max(intervention_by_scenario, default=0) == 0:
        axes[1].set_ylim(0.0, 1.0)
        axes[1].text(
            0.5,
            0.55,
            "Zero interventions\nin all 200 paired runs",
            transform=axes[1].transAxes,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    axes[1].tick_params(axis="x", labelsize=7)
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    fig.savefig(args.output / "safety_stress_summary.pdf")
    plt.close(fig)
    print(json.dumps({"status": summary_report["status"], "pairs": len(filtered), "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
