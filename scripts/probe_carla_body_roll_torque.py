from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import carla
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Admission probe for a CARLA external body-roll-torque proxy."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--dt", type=float, default=0.025)
    parser.add_argument("--settle", type=float, default=2.0)
    parser.add_argument("--pulse", type=float, default=1.0)
    parser.add_argument("--recovery", type=float, default=1.5)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--amplitudes", type=float, nargs="+", default=[2000.0, 5000.0, 10000.0])
    parser.add_argument("--blueprint", default="vehicle.tesla.model3")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "carla_body_roll_torque_probe_v1",
    )
    return parser.parse_args()


def dot(vector: carla.Vector3D, direction: carla.Vector3D) -> float:
    return float(vector.x * direction.x + vector.y * direction.y + vector.z * direction.z)


def main() -> int:
    args = parse_args()
    if args.dt <= 0.0 or args.settle < 0.0 or args.pulse <= 0.0 or args.recovery <= 0.0:
        raise ValueError("Timing arguments are invalid")
    if args.repetitions < 1 or any(value <= 0.0 for value in args.amplitudes):
        raise ValueError("At least one positive amplitude and repetition are required")
    args.output.mkdir(parents=True, exist_ok=False)
    client = carla.Client(args.host, args.port)
    client.set_timeout(args.timeout)
    world = client.get_world()
    original_settings = world.get_settings()
    vehicle = None
    rows: list[dict] = []
    pulse_summaries: list[dict] = []
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = args.dt
        world.apply_settings(settings)
        blueprint_library = world.get_blueprint_library()
        blueprint = blueprint_library.find(args.blueprint)
        spawn_points = world.get_map().get_spawn_points()
        if not spawn_points:
            raise RuntimeError("The current CARLA map has no spawn points")
        for spawn_index, transform in enumerate(spawn_points):
            vehicle = world.try_spawn_actor(blueprint, transform)
            if vehicle is not None:
                selected_spawn = spawn_index
                break
        if vehicle is None:
            raise RuntimeError("No collision-free vehicle spawn point was available")
        # Service brake holds the vehicle longitudinally while leaving the
        # sprung body and suspension free.  A hand brake made the first
        # admission attempt effectively unresponsive and is therefore not used.
        vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=False))
        vehicle.set_simulate_physics(False)
        world.tick()
        vehicle.set_simulate_physics(True)
        world.tick()
        for _ in range(int(round(args.settle / args.dt))):
            world.tick()

        sequence_index = 0
        commands = []
        for repetition in range(args.repetitions):
            for amplitude in args.amplitudes:
                for sign in (1.0, -1.0):
                    commands.append((repetition, sign * float(amplitude)))

        for repetition, command_nm in commands:
            baseline_roll_deg = float(vehicle.get_transform().rotation.roll)
            pulse_rows = []
            total_steps = int(round((args.pulse + args.recovery) / args.dt))
            pulse_steps = int(round(args.pulse / args.dt))
            for local_step in range(total_steps):
                active_command = command_nm if local_step < pulse_steps else 0.0
                forward = vehicle.get_transform().get_forward_vector()
                torque = carla.Vector3D(
                    x=forward.x * active_command,
                    y=forward.y * active_command,
                    z=forward.z * active_command,
                )
                if active_command != 0.0:
                    vehicle.add_torque(torque)
                frame = world.tick()
                transform = vehicle.get_transform()
                angular_velocity = vehicle.get_angular_velocity()
                forward_after = transform.get_forward_vector()
                record = {
                    "sequence": sequence_index,
                    "repetition": repetition,
                    "command_nm": command_nm,
                    "time_s": local_step * args.dt,
                    "frame": int(frame),
                    "active_command_nm": active_command,
                    "roll_deg": float(transform.rotation.roll),
                    "roll_change_deg": float(transform.rotation.roll - baseline_roll_deg),
                    "roll_rate_deg_s": dot(angular_velocity, forward_after),
                }
                rows.append(record)
                pulse_rows.append(record)
            active = pulse_rows[:pulse_steps]
            changes = np.asarray([row["roll_change_deg"] for row in active])
            signed_peak = float(changes[np.argmax(np.abs(changes))])
            pulse_summaries.append(
                {
                    "sequence": sequence_index,
                    "repetition": repetition,
                    "command_nm": command_nm,
                    "signed_peak_roll_change_deg": signed_peak,
                    "peak_abs_roll_change_deg": abs(signed_peak),
                    "sign_consistent": bool(signed_peak * command_nm > 0.0),
                }
            )
            sequence_index += 1

        with (args.output / "cycle_log.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with (args.output / "pulse_summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(pulse_summaries[0]))
            writer.writeheader()
            writer.writerows(pulse_summaries)

        positive = [row for row in pulse_summaries if row["command_nm"] > 0.0]
        negative = [row for row in pulse_summaries if row["command_nm"] < 0.0]
        sign_rate = float(np.mean([row["sign_consistent"] for row in pulse_summaries]))
        amplitude_groups = {}
        for amplitude in args.amplitudes:
            selected = [
                row["peak_abs_roll_change_deg"]
                for row in pulse_summaries
                if math.isclose(abs(row["command_nm"]), amplitude)
            ]
            amplitude_groups[str(amplitude)] = {
                "mean_peak_abs_roll_change_deg": float(np.mean(selected)),
                "std_peak_abs_roll_change_deg": float(np.std(selected, ddof=1)),
                "count": len(selected),
            }
        means = [
            amplitude_groups[str(value)]["mean_peak_abs_roll_change_deg"]
            for value in args.amplitudes
        ]
        monotone = bool(np.all(np.diff(means) > 0.0))
        passed = sign_rate >= 0.95 and monotone
        report = {
            "schema_version": "1.0.0",
            "status": "PASS_BODY_TORQUE_PROXY_ADMISSION" if passed else "FAIL_BODY_TORQUE_PROXY_ADMISSION",
            "client_version": client.get_client_version(),
            "server_version": client.get_server_version(),
            "map": world.get_map().name,
            "blueprint": args.blueprint,
            "spawn_index": selected_spawn,
            "dt_s": args.dt,
            "pulse_s": args.pulse,
            "recovery_s": args.recovery,
            "repetitions": args.repetitions,
            "amplitudes_nm": args.amplitudes,
            "pulse_count": len(pulse_summaries),
            "sign_consistency_rate": sign_rate,
            "positive_command_count": len(positive),
            "negative_command_count": len(negative),
            "monotone_mean_peak_response": monotone,
            "amplitude_groups": amplitude_groups,
            "evidence_boundary": (
                "CARLA add_torque applies an external body torque about the vehicle's "
                "instantaneous forward axis. The API exposes no wheel-resolved suspension "
                "force or applied-torque sensor. Passing this probe admits an equivalent "
                "body-roll-torque proxy only, not a validated active-suspension actuator."
            ),
        }
        (args.output / "probe_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps({"status": report["status"], "output": str(args.output)}))
        return 0 if passed else 2
    finally:
        if vehicle is not None and vehicle.is_alive:
            vehicle.destroy()
        world.apply_settings(original_settings)


if __name__ == "__main__":
    raise SystemExit(main())
