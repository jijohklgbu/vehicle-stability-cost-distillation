from __future__ import annotations

import argparse
import json
from pathlib import Path

import cvxpy as cp
import numpy as np

from hsp_carla.reference_four_state_controller import (
    FourStateCostWeights,
    design_gain_schedule,
)
from hsp_carla.reference_four_state_vehicle_model import (
    measured_output_matrix,
    source_parameters,
)


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search for common quadratic certificates over plant-gain cross pairs."
    )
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
        default=ROOT / "reports" / "reference_four_state_common_lyapunov_v1",
    )
    return parser.parse_args()


def augmented_cross_matrices(schedule) -> list[np.ndarray]:
    c = measured_output_matrix()
    matrices = []
    for plant in schedule.nodes:
        for controller in schedule.nodes:
            top = np.hstack([plant.a, -plant.b @ controller.k])
            bottom = np.hstack(
                [
                    controller.l @ c,
                    controller.a
                    - controller.b @ controller.k
                    - controller.l @ c,
                ]
            )
            matrices.append(np.vstack([top, bottom]))
    return matrices


def solve_common_certificate(matrices: list[np.ndarray]) -> dict:
    dimension = matrices[0].shape[0]
    p = cp.Variable((dimension, dimension), symmetric=True)
    alpha = cp.Variable(nonneg=True)
    identity = np.eye(dimension)
    constraints = [p >> 1.0e-8 * identity, cp.trace(p) == 1.0]
    for matrix in matrices:
        constraints.append(matrix.T @ p + p @ matrix + alpha * identity << 0.0)
    problem = cp.Problem(cp.Maximize(alpha), constraints)
    try:
        problem.solve(
            solver="CLARABEL",
            tol_gap_abs=1.0e-9,
            tol_feas=1.0e-9,
            tol_gap_rel=1.0e-9,
            max_iter=500,
        )
    except Exception as error:
        return {
            "solver": "CLARABEL",
            "status": "SOLVER_ERROR",
            "error": str(error),
            "certificate_pass": False,
        }
    result = {
        "solver": "CLARABEL",
        "solver_status": str(problem.status),
        "objective_alpha": None if alpha.value is None else float(alpha.value),
        "certificate_pass": False,
    }
    if p.value is None or alpha.value is None:
        return result
    p_value = 0.5 * (p.value + p.value.T)
    max_lmi_eigenvalue = max(
        float(np.max(np.linalg.eigvalsh(matrix.T @ p_value + p_value @ matrix)))
        for matrix in matrices
    )
    minimum_p_eigenvalue = float(np.min(np.linalg.eigvalsh(p_value)))
    result.update(
        {
            "minimum_p_eigenvalue": minimum_p_eigenvalue,
            "maximum_lmi_eigenvalue": max_lmi_eigenvalue,
            "p": p_value.tolist(),
            "certificate_pass": bool(
                problem.status in {"optimal", "optimal_inaccurate"}
                and alpha.value > 1.0e-8
                and minimum_p_eigenvalue > 0.0
                and max_lmi_eigenvalue < -1.0e-8
            ),
        }
    )
    return result


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    inverse_report = json.loads(args.inverse_report.read_text(encoding="utf-8"))
    profiles = {
        "designed": FourStateCostWeights(),
        "uniform": FourStateCostWeights.from_array(np.ones(7)),
        "learned": FourStateCostWeights.from_array(inverse_report["learned_weights"]),
    }
    speeds = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    reports = {}
    for name, weights in profiles.items():
        schedule = design_gain_schedule(source_parameters(), speeds, weights)
        matrices = augmented_cross_matrices(schedule)
        cross_spectral = np.asarray(
            [np.max(np.real(np.linalg.eigvals(matrix))) for matrix in matrices]
        )
        certificate = solve_common_certificate(matrices)
        reports[name] = {
            "cross_pair_count": len(matrices),
            "unstable_cross_pairs": int(np.sum(cross_spectral >= 0.0)),
            "worst_cross_pair_spectral_abscissa": float(np.max(cross_spectral)),
            "common_quadratic": certificate,
        }
    passed = all(report["common_quadratic"]["certificate_pass"] for report in reports.values())
    output = {
        "schema_version": "1.0.0",
        "model_id": "viadero2023_four_state_dual_input_v1",
        "augmented_state": "[plant state; observer state]",
        "speed_nodes_mps": speeds,
        "profiles": reports,
        "status": "PASS_COMMON_QUADRATIC_AUDIT" if passed else "NO_COMMON_CERTIFICATE_FOR_ALL_PROFILES",
        "scope": (
            "Common quadratic search over 36 frozen plant-gain cross pairs per profile. "
            "It excludes actuator saturation, the safety projection, disturbances, "
            "sampling, and CARLA."
        ),
    }
    (args.output / "common_lyapunov_report.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": output["status"], "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
