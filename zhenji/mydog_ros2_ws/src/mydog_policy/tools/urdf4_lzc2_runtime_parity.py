# Copyright (c) 2026-2027 zh
"""
内容：
    将同一 MuJoCo 状态同时输入参考适配器与独立部署运行器，比较逐帧控制结果。

用法：
    /path/to/gym/unitree-rl/bin/python zhenji/mydog_ros2_ws/src/mydog_policy/tools/urdf4_lzc2_runtime_parity.py \
        --gym-root /path/to/gym --bundle /path/to/bundle --model /path/to/student.pt \
        --contract /path/to/model_contract.json --output /tmp/runtime_parity.json
"""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns


def snapshot(sim, sensors_type):
    gyro, body_velocity, gravity = sim.truth()
    w, x, y, z = sim.d.qpos[3:7]
    velocity_world = sim.d.xmat[sim.trunk].reshape(3, 3) @ body_velocity
    foot_velocity = sim.controller._handoff_foot_motion()[0].numpy()[0]
    return sensors_type(sim.d.qpos[:2].copy(), [x, y, z, w], velocity_world, gyro, gravity,
                        sim.d.qpos[sim.qa], sim.d.qvel[sim.va], sim.contacts.copy(), foot_velocity, sim.load.copy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gym-root", required=True, type=Path)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--segment-s", type=float, default=6.)
    parser.add_argument("--terrain", choices=("flat", "wave", "random", "slope"), default="flat")
    args = parser.parse_args()
    if args.segment_s < 2.:
        parser.error("Use at least two seconds per segment")
    sys.path[:0] = [str(args.gym_root / "unitree_rl_gym"), str(args.gym_root / "mujoko/urdf4_amp"),
                    str(Path(__file__).resolve().parents[1])]
    import sim2sim_transition as bridge  # 参考比较入口依赖现有训练环境。

    import numpy as np
    from mydog_policy.urdf4_lzc2_policy import ShadowPolicy, ShadowReplay, inference_percentiles
    from mydog_policy.urdf4_lzc2_runtime import TransitionRuntime, TransitionSensors

    bridge.torch.set_num_threads(1)
    bundle = json.loads((args.bundle / "contract.json").read_text(encoding="utf-8"))
    source_path = Path(bundle["torchscript"])
    if bridge.sha(source_path) != bundle["torchscript_sha256"]:
        raise ValueError("Reference TorchScript differs from the MuJoCo bundle contract")
    actor = bridge.torch.jit.load(str(source_path), map_location="cpu").eval()
    sim = bridge.TransitionSim(args.bundle, actor)
    rough = args.terrain != "flat"
    sim.c["terrain_kind"] = "rough" if rough else "flat"
    mixed = bundle["mixed_terrain"]
    sim.reset(seed=1, noise=0., offset=mixed["origins_xy"][mixed["names"].index(args.terrain)])
    policy = ShadowPolicy(args.model, args.contract)
    if (policy.model_sha256 != bundle["torchscript_sha256"]
            or policy.contract["checkpoint_sha256"] != bundle["checkpoint_sha256"]):
        raise ValueError("Deployment model differs from the selected MuJoCo bundle")
    controller = TransitionRuntime(policy.contract, snapshot(sim, TransitionSensors), rough=rough)
    targets = ShadowReplay(policy.contract)
    commands = bridge.OMNI if not rough else [*bridge.OMNI[:4], bridge.OMNI[-1]]
    sim.start(commands[0])
    sim.step()  # 参考入口空历史时先执行零动作的物理预步。
    started = perf_counter_ns()
    public = controller.observe(snapshot(sim, TransitionSensors), commands[0], sim.action)
    initial_ms = (perf_counter_ns() - started) * 1.e-6
    steps = round(args.segment_s / float(sim.policy_dt))
    errors = np.zeros(3, dtype=np.float64)
    timings = []
    lateral_ticks, drag_ticks, handoff_ticks = 0, 0, 0
    for index, command in enumerate(commands, start=1):
        sim.start(command)
        for _ in range(steps):
            with bridge.torch.inference_mode():
                reference_action = actor(sim.public)[0].numpy()
            action = policy.infer(public)
            target = targets.target(action)
            observation_error = float((public - sim.public).abs().max())
            action_error = float(np.abs(action - reference_action).max())
            sim.step(reference_action)
            target_error = float(np.abs(target - sim.target).max())
            errors = np.maximum(errors, (observation_error, action_error, target_error))
            sensor_state = snapshot(sim, TransitionSensors)
            started = perf_counter_ns()
            public = controller.observe(sensor_state, command, sim.action)
            timings.append((perf_counter_ns() - started) * 1.e-6)
            lateral_ticks += int(controller.lateral_tracking.active.item())
            drag_ticks += int(controller.drag_recovery.remaining.item() > 0)
            handoff_ticks += int(controller.handoff_ready.item())
            if sim.fallen() or sim.d.qpos[2] - sim.ground_height(sim.d.qpos[:2]) < sim.c["min_base_height_m"]:
                raise RuntimeError(f"MuJoCo fell during runtime comparison segment {index}")
        print(f"Compared segment {index}/{len(commands)}: {command}", flush=True)
    errors[0] = max(errors[0], float((public - sim.public).abs().max()))
    if max(errors) > 2.e-5:
        raise ValueError(f"Runtime parity failed, max errors: {errors.tolist()}")
    report = dict(mode="offline_runtime_parity", terrain=args.terrain, seed=1, frames=len(timings), segments=len(commands),
                  simulation_falls=0, model_sha256=policy.model_sha256, abs_tolerance=2.e-5,
                  public_max_abs_error=errors[0], action_max_abs_error=errors[1], joint_target_max_abs_error_rad=errors[2],
                  lateral_active_ticks=lateral_ticks, drag_recovery_active_ticks=drag_ticks, handoff_ready_ticks=handoff_ticks,
                  controller_first_ms=initial_ms, controller_ms=inference_percentiles(timings), torch_threads=1)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print("Runtime parity passed", flush=True)


if __name__ == "__main__":
    main()
