# Vehicle Stability Cost Distillation

This repository accompanies *Auditable Safety-Aware Cost Distillation for Four-State Dual-Input Vehicle Stability Control* by Chengyu Huang, Zecheng Yuan, and Nallappan Gunasekaran. It contains experiment code, the four-state model configuration, tests, and archived numerical outputs.

## Setup

Use Python 3.12 and run the commands from the repository root in a virtual environment.

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m pytest -q
```

On Linux or macOS, set `PYTHONPATH` with `export PYTHONPATH=src`. The archived runs used NumPy 2.5.0, SciPy 1.18.1, Matplotlib 3.11.0, CVXPY 1.9.3, and CLARABEL 0.11.1. Platform and solver differences can change floating-point residuals and timing.

## Reproduce the experiments

Choose fresh output paths on each invocation. The scripts below use the bundled archived pairwise result when that is the input to a published experiment.

```powershell
python scripts/audit_reference_four_state_vehicle_model.py --output reproduced/model
python scripts/audit_reference_four_state_controller.py --output reproduced/controller
python scripts/train_reference_four_state_inverse_cost.py --output reproduced/pairwise
python scripts/export_reference_four_state_gain_banks.py --output reproduced/gain-banks
python scripts/audit_reference_four_state_common_lyapunov.py --output reproduced/common-lyapunov
python scripts/run_reference_four_state_offline_study.py --output reproduced/offline
python scripts/run_reference_four_state_safety_stress.py --output reproduced/safety-stress
python scripts/run_reference_four_state_stationarity.py --output reproduced/stationarity
python scripts/replay_reference_four_state_stationarity.py --recovery-report reproduced/stationarity/report.json --output reproduced/stationarity-replay
python scripts/generate_reference_four_state_paper_figures.py --output reproduced/figures
```

| Experiment | Archived evidence under `reports/` |
| --- | --- |
| Four-state model, local controllers, and gain banks | `reference_four_state_dual_input_v1`, `reference_four_state_controller_v1_20261112`, `reference_four_state_gain_banks_v1_20261112` |
| Original pairwise inverse-cost fit | `reference_four_state_inverse_cost_v1_20261112` |
| Fixed-speed recovery and its 360-run observer-controller replay | `reference_four_state_stationarity_20261120`, `reference_four_state_stationarity_replay_20261120` |
| Scheduling certificate search and 840-run model-level study | `reference_four_state_common_lyapunov_v1_20261112`, `reference_four_state_offline_study_v1_20261112` |
| 200-pair safety stress test | `reference_four_state_safety_stress_v1_20261112` |
| 18-pulse CARLA actuator-admission probe | `carla_body_roll_torque_probe_v1_attempt2_20261112` |

The fixed-speed recovery script also reads the archived pairwise NPZ to evaluate the candidate-ranking comparison. Its report records hashes for the experiment source and that input. The replay report records the hash of the recovery report used to synthesize its controllers.

## CARLA admission probe

To rerun the probe, install the CARLA Python API version 0.9.16 and start a dedicated matching server in Town06. The default endpoint is localhost on port 2000.

```powershell
python scripts/probe_carla_body_roll_torque.py --output reproduced/carla-torque
```

The paper's recorded probe exited with code 2 and status `FAIL_BODY_TORQUE_PROXY_ADMISSION` after collecting the pulse responses. The archived study reports this failed admission alongside the numerical model experiments. The local stability and safety results describe the tested model and operating conditions.

## Citation and rights

When citing these experiments, use the companion manuscript title and authors above, along with the repository revision used in your work. No software license has been specified.
