from __future__ import annotations

import argparse
import json
from pathlib import Path

from hsp_carla.reference_four_state_controller import (
    FourStateCostScales,
    FourStateCostWeights,
    audit_gain_schedule,
    design_gain_schedule,
)
from hsp_carla.reference_four_state_vehicle_model import source_parameters


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit the four-state dual-input MIMO controller and observer."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "reference_four_state_controller_v1",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    speeds = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    weights = FourStateCostWeights()
    scales = FourStateCostScales()
    schedule = design_gain_schedule(source_parameters(), speeds, weights, scales)
    audit = audit_gain_schedule(schedule)
    audit["schema_version"] = "1.0.0"
    audit["scope"] = (
        "local continuous-time MIMO CARE and observer audit only; no arbitrary-"
        "scheduling, actuator, CARLA, or safety guarantee"
    )
    audit["feature_order"] = [
        "sideslip",
        "yaw_rate",
        "roll_angle",
        "roll_rate",
        "lateral_acceleration",
        "steering_effort",
        "anti_roll_moment_effort",
    ]
    audit["normalized_design_weights"] = weights.as_array().tolist()
    audit["normalization_scales"] = {
        "sideslip_rad": scales.sideslip_rad,
        "yaw_rate_rad_s": scales.yaw_rate_rad_s,
        "roll_rad": scales.roll_rad,
        "roll_rate_rad_s": scales.roll_rate_rad_s,
        "lateral_acceleration_mps2": scales.lateral_acceleration_mps2,
        "steering_rad": scales.steering_rad,
        "anti_roll_moment_nm": scales.anti_roll_moment_nm,
    }
    (args.output / "controller_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": audit["status"], "output": str(args.output)}))
    return 0 if audit["status"].startswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
