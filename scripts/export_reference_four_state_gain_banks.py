from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hsp_carla.reference_four_state_controller import (
    FourStateCostWeights,
    audit_gain_schedule,
    design_gain_schedule,
)
from hsp_carla.reference_four_state_vehicle_model import source_parameters


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export audited dual-input gain banks.")
    parser.add_argument(
        "--inverse-report",
        type=Path,
        default=ROOT
        / "reports"
        / "reference_four_state_inverse_cost_v1_20261112"
        / "inverse_cost_report.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "reference_four_state_gain_banks_v1",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    inverse = json.loads(args.inverse_report.read_text(encoding="utf-8"))
    profiles = {
        "designed": FourStateCostWeights(),
        "uniform": FourStateCostWeights.from_array(np.ones(7)),
        "learned": FourStateCostWeights.from_array(inverse["learned_weights"]),
    }
    speeds = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    output = {
        "schema_version": "1.0.0",
        "model_id": "viadero2023_four_state_dual_input_v1",
        "speed_nodes_mps": speeds,
        "feedback_convention": "u=-K*x_hat",
        "profiles": {},
    }
    passed = True
    for name, weights in profiles.items():
        schedule = design_gain_schedule(source_parameters(), speeds, weights)
        audit = audit_gain_schedule(schedule)
        passed = passed and audit["status"].startswith("PASS")
        output["profiles"][name] = {
            "weights": weights.as_array().tolist(),
            "audit": audit,
            "nodes": [
                {
                    "speed_mps": node.speed_mps,
                    "a": node.a.tolist(),
                    "b": node.b.tolist(),
                    "q": node.q.tolist(),
                    "n": node.n.tolist(),
                    "r": node.r.tolist(),
                    "p": node.p.tolist(),
                    "k": node.k.tolist(),
                    "l": node.l.tolist(),
                }
                for node in schedule.nodes
            ],
        }
    output["status"] = "PASS_GAIN_BANK_EXPORT" if passed else "FAIL_GAIN_BANK_EXPORT"
    output["scope"] = (
        "local-node matrices and gains; cross-scheduled common-Lyapunov evidence is separate"
    )
    (args.output / "gain_banks.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": output["status"], "output": str(args.output)}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
