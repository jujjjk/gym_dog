# Copyright (c) 2026-2027 zh
"""
内容：
    录制 MuJoCo 平地全向序列的原始观测和真实控制上下文，并执行部署端逐帧对照。

用法：
    /path/to/gym/unitree-rl/bin/python zhenji/mydog_ros2_ws/src/mydog_policy/tools/urdf4_lzc2_parity.py \
        --gym-root /path/to/gym --bundle /path/to/bundle --capture /tmp/omni.npz --report /tmp/parity.json
"""

import argparse
import json
from pathlib import Path
import sys


def record_tick(sim, bridge, trace):
    c = sim.controller
    heading = bridge.wrap(c.public_heading_target - bridge.yaw_from_quat(c.root_states[:, 3:7]))
    trace["gyro"].append(c.base_ang_vel[0].numpy().copy())
    trace["gravity"].append(c.projected_gravity[0].numpy().copy())
    trace["shaped_command"].append(c.commands[0].numpy().copy())
    trace["joint_position"].append(sim.d.qpos[sim.qa])
    trace["joint_velocity"].append(sim.d.qvel[sim.va])
    trace["previous_action"].append(sim.action.copy())
    trace["phase"].append([c.motion_phase.item()])
    trace["yaw_rate_error_mean"].append([c.yaw_mean.mean().item()])
    trace["heading_error"].append([heading.item()])
    trace["gait_enable"].append([float(c.gait_enabled.item())])
    trace["extras"].append(bridge.torch.cat((c.transition_goal, c.external_commands, c.measured_planar_velocity,
                                            c._transition_amplitude()[:, None]), dim=1)[0].numpy().copy())
    trace["user_command"].append(c.target_commands[0].numpy().copy())
    trace["public"].append(sim.public[0].numpy().copy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gym-root", required=True, type=Path)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--model", type=Path, help="Compare with an installed copy of the same TorchScript model")
    parser.add_argument("--contract", type=Path, help="Validate the deployment copy of the model contract")
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--segment-s", type=float, default=6.)
    args = parser.parse_args()
    if args.capture.suffix != ".npz" or args.segment_s < 2.:
        parser.error("Use an .npz capture and at least two seconds per segment")
    sys.path[:0] = [str(args.gym_root / "unitree_rl_gym"), str(args.gym_root / "mujoko/urdf4_amp"),
                    str(Path(__file__).resolve().parents[1])]
    import sim2sim_transition as bridge  # 此入口仅用于能运行 Gym/MuJoCo 的训练机。

    import numpy as np
    from mydog_policy.urdf4_lzc2_policy import CAPTURE_FIELDS, CAPTURE_SCHEMA, replay

    bridge.torch.set_num_threads(1)
    bundle_contract = args.bundle / "contract.json"
    meta = json.loads(bundle_contract.read_text(encoding="utf-8"))
    source_export = Path(meta["torchscript"])
    if bridge.sha(source_export) != meta["torchscript_sha256"]:
        raise ValueError("Reference TorchScript differs from the MuJoCo bundle contract")
    source_actor = bridge.torch.jit.load(str(source_export), map_location="cpu").eval()
    trace = {name: [] for name in CAPTURE_FIELDS}

    def act(public):
        action = source_actor(public)
        trace["action"].append(action[0].numpy().copy())
        return action

    sim = bridge.TransitionSim(args.bundle, act)
    sim.c["terrain_kind"] = "flat"
    offset = meta["mixed_terrain"]["origins_xy"][0]
    sim.reset(seed=1, noise=0., offset=offset)
    sim.start(bridge.OMNI[0])
    sim.step()  # 与原入口一致，空历史的初始物理步使用零动作。
    steps = round(args.segment_s / float(sim.policy_dt))
    for index, command in enumerate(bridge.OMNI, start=1):
        sim.start(command)
        for _ in range(steps):
            record_tick(sim, bridge, trace)
            sim.step()
            trace["target"].append(sim.target.copy())
            if sim.fallen() or sim.d.qpos[2] - sim.ground_height(sim.d.qpos[:2]) < sim.c["min_base_height_m"]:
                raise RuntimeError(f"MuJoCo fell while recording segment {index}")
        print(f"Recorded segment {index}/{len(bridge.OMNI)}: {command}", flush=True)
    with args.capture.open("xb") as handle:
        np.savez_compressed(handle, schema=CAPTURE_SCHEMA, model_sha256=meta["torchscript_sha256"],
                            checkpoint_sha256=meta["checkpoint_sha256"],
                            **{name: np.asarray(values, dtype=np.float32) for name, values in trace.items()})
    report = replay(args.model or source_export, args.contract or bundle_contract, args.capture)
    report.update(source="MuJoCo flat nominal controller", seed=1, segment_duration_s=args.segment_s,
                  sim_falls=0, capture_sha256=bridge.sha(args.capture), model_checkpoint_sha256=meta["checkpoint_sha256"])
    with args.report.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print("Replay parity passed", flush=True)


if __name__ == "__main__":
    main()
