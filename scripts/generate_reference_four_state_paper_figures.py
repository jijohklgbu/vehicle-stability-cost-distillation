from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate vector figures for the revised paper.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "reference_four_state_paper_figures_20261112",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    inverse_dir = ROOT / "reports" / "reference_four_state_inverse_cost_v1_20261112"
    offline_dir = ROOT / "reports" / "reference_four_state_offline_study_v1_20261112"
    lyapunov_dir = ROOT / "reports" / "reference_four_state_common_lyapunov_v1_20261112"
    torque_dir = ROOT / "reports" / "carla_body_roll_torque_probe_v1_attempt2_20261112"

    inverse = json.loads((inverse_dir / "inverse_cost_report.json").read_text(encoding="utf-8"))
    labels = [r"$\beta$", r"$r$", r"$\phi$", r"$p$", r"$a_y$", r"$\delta$", r"$M_\phi$"]
    designed = np.asarray(inverse["designed_weights_evaluator_only"])
    learned = np.asarray(inverse["learned_weights"])
    ci = np.asarray(inverse["identifiability"]["bootstrap_weight_ci95"])
    x = np.arange(len(labels))
    width = 0.37
    fig, axis = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)
    axis.bar(x - width / 2, designed, width, label="Evaluator-only designed", color="#A5A5A5")
    axis.bar(x + width / 2, learned, width, label="Recovered", color="#4472C4")
    lower = np.maximum(0.0, learned - ci[:, 0])
    upper = np.maximum(0.0, ci[:, 1] - learned)
    axis.errorbar(x + width / 2, learned, yerr=np.vstack([lower, upper]), fmt="none", color="black", capsize=2)
    axis.set_xticks(x, labels)
    axis.set_ylabel("Normalized weight")
    axis.set_ylim(0.0, 1.08)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(fontsize=8)
    fig.savefig(args.output / "inverse_cost_weights.pdf")
    plt.close(fig)

    correlation = np.asarray(inverse["identifiability"]["feature_difference_correlation"])
    singular_values = np.asarray(inverse["identifiability"]["singular_values"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    image = axes[0].imshow(correlation, vmin=-1.0, vmax=1.0, cmap="coolwarm")
    axes[0].set_xticks(x, labels)
    axes[0].set_yticks(x, labels)
    axes[0].set_title("Feature-difference correlation")
    fig.colorbar(image, ax=axes[0], fraction=0.046)
    axes[1].semilogy(np.arange(1, singular_values.size + 1), singular_values, "o-", color="#4472C4")
    axes[1].set_xlabel("Singular-value index")
    axes[1].set_ylabel("Singular value")
    axes[1].set_title("Training design spectrum")
    axes[1].grid(alpha=0.25)
    fig.savefig(args.output / "inverse_cost_identifiability.pdf")
    plt.close(fig)

    with (offline_dir / "method_aggregates.csv").open(encoding="utf-8-sig") as stream:
        aggregates = list(csv.DictReader(stream))
    methods = [row["method"] for row in aggregates]
    roll_deg = np.rad2deg([float(row["roll_rms_rad_mean"]) for row in aggregates])
    beta_deg = np.rad2deg([float(row["beta_rms_rad_mean"]) for row in aggregates])
    moment = [float(row["moment_rms_nm_mean"]) for row in aggregates]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2), constrained_layout=True)
    for axis, values, ylabel, color in zip(
        axes,
        [beta_deg, roll_deg, moment],
        ["Sideslip RMS (deg)", "Roll RMS (deg)", "Moment RMS (N m)"],
        ["#5B9BD5", "#70AD47", "#ED7D31"],
    ):
        axis.bar(np.arange(len(methods)), values, color=color)
        axis.set_xticks(np.arange(len(methods)), [name.replace("_", "\n") for name in methods], rotation=45, ha="right", fontsize=6)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25)
    fig.savefig(args.output / "offline_model_comparison.pdf")
    plt.close(fig)

    lyapunov = json.loads((lyapunov_dir / "common_lyapunov_report.json").read_text(encoding="utf-8"))
    profile_names = list(lyapunov["profiles"])
    unstable = [lyapunov["profiles"][name]["unstable_cross_pairs"] for name in profile_names]
    worst = [lyapunov["profiles"][name]["worst_cross_pair_spectral_abscissa"] for name in profile_names]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), constrained_layout=True)
    axes[0].bar(profile_names, unstable, color="#C00000")
    axes[0].set_ylabel("Unstable augmented cross pairs")
    axes[1].bar(profile_names, worst, color="#ED7D31")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_ylabel(r"Worst $\max \Re\{\lambda\}$ (s$^{-1}$)")
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    fig.savefig(args.output / "cross_pair_diagnostics.pdf")
    plt.close(fig)

    with (torque_dir / "cycle_log.csv").open(encoding="utf-8-sig") as stream:
        cycle_rows = list(csv.DictReader(stream))
    selected_sequences = {0, 2, 4, 1, 3, 5}
    fig, axis = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)
    for sequence in sorted(selected_sequences):
        selected = [row for row in cycle_rows if int(row["sequence"]) == sequence]
        command = float(selected[0]["command_nm"])
        axis.plot(
            [float(row["time_s"]) for row in selected],
            [float(row["roll_change_deg"]) for row in selected],
            label=f"command {command:.0f}",
        )
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("CARLA roll change (deg)")
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=7)
    fig.savefig(args.output / "carla_body_torque_probe.pdf")
    plt.close(fig)

    report = {
        "status": "PASS_FIGURE_GENERATION",
        "files": sorted(path.name for path in args.output.glob("*.pdf")),
        "sources": {
            "inverse_cost": str(inverse_dir),
            "offline_study": str(offline_dir),
            "common_lyapunov": str(lyapunov_dir),
            "carla_torque_probe": str(torque_dir),
        },
    }
    (args.output / "figure_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
