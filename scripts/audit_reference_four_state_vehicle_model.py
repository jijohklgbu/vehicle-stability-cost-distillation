from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict

from hsp_carla.reference_four_state_vehicle_model import (
    ReferenceFourStateParameters,
    audit_speed_grid,
)


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit the source-derived four-state dual-input vehicle model."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "reference_four_state_dual_input_v1.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "reference_four_state_dual_input_v1",
    )
    return parser.parse_args()


def write_csv(path: Path, audit: Dict[str, Any]) -> None:
    fields = [
        "speed_mps",
        "finite",
        "controllability_rank",
        "observability_rank",
        "open_loop_spectral_abscissa",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in audit["rows"]:
            writer.writerow({key: row[key] for key in fields})


def main() -> int:
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    params = ReferenceFourStateParameters.from_config(cfg["parameters"])
    audit = audit_speed_grid(params, cfg["audit_speeds_mps"])
    audit["schema_version"] = "1.0.0"
    audit["scope"] = (
        "matrix-level verification only; no controller training, CARLA actuation, "
        "or performance claim"
    )
    audit["status"] = (
        "PASS_MATRIX_IMPLEMENTATION"
        if all(
            row["finite"]
            and row["controllability_rank"] == 4
            and row["observability_rank"] == 4
            for row in audit["rows"]
        )
        else "FAIL_MATRIX_IMPLEMENTATION"
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "model_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(args.output / "speed_grid_audit.csv", audit)
    # Windows consoles may still use a legacy code page; keep the machine-readable
    # completion line ASCII-safe even when the workspace path contains CJK text.
    print(json.dumps({"status": audit["status"], "output": str(args.output)}, ensure_ascii=True))
    return 0 if audit["status"].startswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())

