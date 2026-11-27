"""Compare observer controllers on the archived four-state scenario design."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hsp_carla.reference_four_state_controller import FourStateCostWeights  # noqa: E402
from hsp_carla.reference_four_state_offline import (  # noqa: E402
    default_offline_scenarios,
    schedule_for_weights,
    simulate_offline_run,
    summarize_offline_run,
)
from hsp_carla.reference_four_state_vehicle_model import source_parameters  # noqa: E402
from run_reference_four_state_offline_study import paired_variant  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    recovery_bytes = args.recovery_report.read_bytes()
    recovered = json.loads(recovery_bytes)["profiles"]["designed"]
    noisy = recovered["noise"]["0.005"]["trials"][0]
    profiles = {
        "designed": recovered["evaluator_only_weights"],
        "stationarity": recovered["clean_pooled"]["weights"],
        "stationarity_noisy": noisy["weights"],
    }
    params = source_parameters()
    schedules = {
        name: schedule_for_weights(params, FourStateCostWeights.from_array(weights))
        for name, weights in profiles.items()
    }
    metrics = ["roll_rms_rad", "minimum_normalized_margin",
               "steering_rms_rad", "moment_rms_nm"]
    rows = []
    differences = {name: [] for name in profiles if name != "designed"}
    for scenario_index, base in enumerate(default_offline_scenarios()):
        for seed in range(20):
            scenario = paired_variant(base, seed)
            pair = {}
            for name, schedule in schedules.items():
                run = simulate_offline_run(
                    scenario, schedule, params, method=name, seed=700000 + scenario_index * 1000 + seed,
                    dt=0.01, use_observer=True, use_safety_filter=False, steering_only=False,
                )
                summary = summarize_offline_run(run)
                pair[name] = np.array([summary[key] for key in metrics])
                rows.append({
                    "pair_id": f"{base.name}__{seed:03d}", "method": name,
                    **{key: summary[key] for key in metrics},
                })
            for name in differences:
                differences[name].append(pair[name] - pair["designed"])
    with (args.output / "run_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "recovery_report_sha256": hashlib.sha256(recovery_bytes).hexdigest(),
        "noise_level": 0.005,
        "noise_seed": noisy["seed"],
        "runs": len(rows),
        "pairs_per_comparison": 120,
        "method_means": {
            name: {key: float(np.mean([row[key] for row in rows if row["method"] == name]))
                   for key in metrics}
            for name in profiles
        },
        "mean_difference_from_designed": {
            name: dict(zip(metrics, np.mean(values, axis=0).tolist()))
            for name, values in differences.items()
        },
        "max_absolute_difference_from_designed": {
            name: dict(zip(metrics, np.max(np.abs(values), axis=0).tolist()))
            for name, values in differences.items()
        },
    }
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
