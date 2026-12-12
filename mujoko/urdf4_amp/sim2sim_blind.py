# Copyright (c) 2026-2027 zh
"""
内容：
    用 URDF4 纯本体 ONNX 闭环驱动 MuJoCo，记录各段的运动、对角支撑及执行器负荷。

用法：
    python mujoko/urdf4_amp/sim2sim_blind.py --bundle artifacts/urdf4_blind_4900 --output /tmp/urdf4_omni --segment-s 6
    python mujoko/urdf4_amp/sim2sim_blind.py --bundle artifacts/urdf4_blind_4900 --output /tmp/urdf4_rise --suite rise --disturbed
    python mujoko/urdf4_amp/sim2sim_blind.py --bundle artifacts/urdf4_blind_4900 --output /tmp/urdf4_rough --suite extended --terrain all
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from sim2sim import ROOT, StudentSim, prepare_scene


URDF = ROOT / "unitree_rl_gym/resources/robots/urdf4/urdf/urdf4_rs01.urdf"
STAND = (0., 0., 0.)
TERRAINS = ("flat", "wave", "random", "slope")


def commands_for(suite):
    if suite in ("smoke", "rise"):
        return [STAND, (.18, 0., 0.), STAND]
    if suite == "extended":
        return [(.5, 0., 0.), (.8, 0., 0.), (-.5, 0., 0.), (0., .35, 0.),
                (0., -.35, 0.), (0., 0., 1.), (0., 0., -1.), STAND]
    from sim2sim_transition import OMNI
    return OMNI


def prepare(bundle, output, terrain):
    contract = json.loads((bundle / "model_contract.json").read_text())
    feet = ["FL", "FR", "RL", "RR"]
    joints = [f"{leg}_{name}_joint" for leg in feet for name in ("hip", "thigh", "calf")]
    if (contract["schema"] != "urdf4_blind_v1" or contract["foot_order"] != feet
            or contract["joint_order"] != joints or contract["actuator"]["control_dt_s"] != .02):
        raise ValueError("Expected URDF4 blind v1 and FL/FR/RL/RR foot ordering")
    model = (bundle / "student.onnx").read_bytes()
    if hashlib.sha256(model).hexdigest() != contract["onnx"]["sha256"]:
        raise ValueError("ONNX weights differ from the supplied contract")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    actor = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    obs, = actor.get_inputs()
    action, = actor.get_outputs()
    if (obs.name, obs.shape, action.name, action.shape) != ("public_obs", [1, 900], "action", [1, 12]):
        raise ValueError("Expected public_obs[1,900] -> action[1,12]")

    init = contract["training_settings"]["init_state"]
    x, y, z, w = init["rot"]
    contract.update(urdf=str(URDF), initial_root=init["pos"] + [w, x, y, z],
                    physics_dt_s=contract["actuator"]["control_dt_s"] / contract["control"]["decimation"])
    output.mkdir(parents=True, exist_ok=False)
    (output / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    scene = prepare_scene(output)
    if abs(float(scene.body_mass.sum()) - 13.25) > 1.e-6:
        raise ValueError("Expected 13.25 kg in the URDF4 blind training scene")
    if terrain != "flat":
        from sim2sim_transition import prepare_rough_scene
        prepare_rough_scene(output / "scene.xml", contract["rough_ground"], mixed=contract["mixed_terrain"])
    return actor


class BlindSim(StudentSim):
    """只有在推理时写入一次本体历史。物理真值仅用于导出评价指标。"""

    def observe(self):
        # 父类 reset/step 每次刷新一次传感器。指令变更时不额外推进历史。
        self.gyro, self.velocity, self.gravity = self.truth()

    def ground_height(self, xy):
        if not self.m.nhfield:
            return 0.
        point = np.array([xy[0], xy[1], .5])
        distance = self.mj.mj_rayHfield(self.m, self.d, self.ground, point, np.array([0., 0., -1.]))
        if distance < 0.:
            raise ValueError("Trajectory left the sampled terrain")
        return .5 - distance

    def initialize(self, terrain, rise, disturbed, seed):
        self.rng = np.random.default_rng(seed)
        self.disturbed = disturbed
        training = self.c["training_settings"]
        self.imu = training["imu"]
        self.encoder = training["joint_sensor"]
        self.min_height = training["rewards"]["min_base_height_m"]
        self.zero_offset = np.zeros(12, dtype=np.float32)
        self.gyro_bias = np.zeros(3, dtype=np.float32)
        self.hold_probability = 0.
        if disturbed:
            dr = training["domain_rand"]
            offset = self.encoder["zero_offset_rad"]
            bias = self.imu["gyro_bias_rad_s"]
            self.zero_offset[:] = self.rng.uniform(-offset, offset, 12)
            self.gyro_bias[:] = self.rng.uniform(-bias, bias, 3)
            self.hold_probability = self.rng.uniform(*dr["hold_probability"])
            self.delay_steps = int(self.rng.integers(1, 3)) * self.decimation // self.response_every
            self.kp *= self.rng.uniform(*dr["stiffness_scale_range"], size=12)
            self.kd *= self.rng.uniform(*dr["damping_scale_range"], size=12)
            # PhysX 使用两表面摩擦的平均值，MuJoCo 取较大者，故所有表面设置同一有效值。
            surface = self.rng.uniform(*dr["friction_range"])
            self.m.geom_friction[:, 0] = .5 * (surface + training["terrain"]["static_friction"])
        self.reset(seed=seed, noise=0.)
        mixed = self.c["mixed_terrain"]
        self.d.qpos[:2] = mixed["origins_xy"][mixed["names"].index(terrain)]
        if rise:
            q = training["init_state"]["low_pose"]
            self.d.qpos[self.qa] = q
            self.d.qpos[2] = training["init_state"]["low_height"]
            self.target[:] = self.response[:] = self.delay[:] = q
        self.d.qpos[2] += self.ground_height(self.d.qpos[:2])
        self.mj.mj_forward(self.m, self.d)
        self.refresh_contacts()
        self.observe()
        self.history = np.zeros((20, 45), dtype=np.float32)
        self.held = False

    def public_observation(self):
        gyro = self.gyro + self.gyro_bias
        gravity = self.gravity.copy()
        q = self.d.qpos[self.qa].astype(np.float32) + self.zero_offset
        dq = self.d.qvel[self.va].astype(np.float32)
        if self.disturbed:
            gyro += self.rng.normal(0., self.imu["gyro_noise_std_rad_s"], 3)
            gravity += self.rng.normal(0., self.imu["gravity_noise_std"], 3)
            q += self.encoder["position_noise_rad"] * self.rng.uniform(-1., 1., 12)
            dq += self.encoder["velocity_noise_rad_s"] * self.rng.uniform(-1., 1., 12)
        frame = np.concatenate((gyro * .25, gravity, self.command * [2., 2., .25],
                                q - self.default, dq * .05, self.action))
        self.history[1:] = self.history[:-1].copy()
        self.history[0] = frame
        if self.stale:
            self.history[:] = self.history[0]
            self.stale = False
        limit = self.c["normalization"]["clip_observations"]
        return self.history.reshape(1, 900).clip(-limit, limit)

    def advance(self):
        public = self.public_observation()
        self.held = self.policy_tick > 0 and not self.held and self.rng.random() < self.hold_probability
        if self.held:
            return self._step_physics(None)
        output, = self.policy.run(["action"], {"public_obs": public})
        if not np.isfinite(output).all():
            raise ValueError("Non-finite ONNX action")
        return super().step(output[0])


def support_metrics(contact, foot_xy, dt):
    count = contact.sum(axis=1)
    diagonal_a = (count == 2) & contact[:, 0] & contact[:, 3]
    diagonal_b = (count == 2) & contact[:, 1] & contact[:, 2]
    diagonal = diagonal_a | diagonal_b
    sequence = diagonal_a[diagonal]
    illegal = (count < 2) | ((count == 2) & ~diagonal)
    # 每只脚以本段当前这次触地位置为锚点，累计其持续承重时足心的最大水平偏移。
    index = np.arange(len(contact))[:, None]
    start = np.maximum.accumulate(np.where(contact, 0, index + 1), axis=0)
    anchors = foot_xy[np.minimum(start, len(contact) - 1), np.arange(4)]
    slip = np.linalg.norm(foot_xy - anchors, axis=-1) * contact
    return dict(diagonal_fraction=float(diagonal.mean()), diagonal_alternations=int(np.count_nonzero(np.diff(sequence))),
                diagonal_a_s=float(diagonal_a.sum() * dt), diagonal_b_s=float(diagonal_b.sum() * dt),
                flight_s=float((count == 0).sum() * dt), illegal_support_s=float(illegal.sum() * dt),
                all_feet_down_fraction=float((count == 4).mean()), stance_slip_peak_m=float(slip.max()))


def segment(sim, command, ticks):
    sim.command[:] = command
    dt = float(sim.policy_dt)
    origin_xy = sim.d.qpos[:2].copy()
    yaw = sim.yaw()
    rows = []
    fell = False
    for _ in range(ticks):
        # 训练侧同量级的侧向扰动，每 5 秒施力 0.1 秒。
        pushing = sim.disturbed and 50 <= sim.policy_tick % 250 < 55
        sim.d.xfrc_applied[sim.trunk, 1] = 12. if pushing else 0.
        torque = sim.advance()
        gx, gy, gz = sim.gravity
        tilt = np.degrees([np.arctan2(-gy, -gz), np.arcsin(np.clip(gx, -1., 1.))])
        height = sim.d.qpos[2] - sim.ground_height(sim.d.qpos[:2])
        fell = bool(sim.trunk_contact or height < sim.min_height or gz > -.6)
        power = torque[:, 1] * sim.substep_dq
        rows.append(dict(twist=np.r_[sim.velocity[:2], sim.gyro[2]], roll_pitch_deg=tilt, height_m=height,
                         contact=sim.contacts.copy(), foot_xy=sim.d.xpos[sim.feet, :2], hold=sim.held,
                         qpos=sim.d.qpos.copy(), action=sim.action.copy(), target=sim.target.copy(),
                         torque_nm=torque, motor_abs_power_w=np.abs(power).sum(axis=1),
                         motor_positive_power_w=np.maximum(power, 0.).sum(axis=1)))
        if fell:
            break
    trace = {name: np.array([row[name] for row in rows]) for name in rows[0]}
    final = trace["twist"][-round(1. / dt):].mean(axis=0)
    torque_nm = np.abs(trace["torque_nm"])
    raw, motor, applied = torque_nm.max(axis=(0, 1, 3))
    result = dict(command=command, seconds=len(rows) * dt, fell=fell, held_ticks=int(trace["hold"].sum()),
                  actual_twist_last_second=final.tolist(), error_last_second=(final - command).tolist(),
                  peak_roll_pitch_deg=np.abs(trace["roll_pitch_deg"]).max(axis=0).tolist(),
                  roll_pitch_ptp_deg=np.ptp(trace["roll_pitch_deg"], axis=0).tolist(),
                  height_ptp_m=float(np.ptp(trace["height_m"])), height_end_m=float(trace["height_m"][-1]),
                  raw_peak_nm=float(raw), motor_peak_nm=float(motor), applied_peak_nm=float(applied),
                  motor_rms_nm=np.sqrt(np.mean(torque_nm[:, :, 1] ** 2, axis=(0, 1))).tolist(),
                  saturation_fraction=float((torque_nm[:, :, 0] > sim.c["actuator"]["peak_torque_limit_nm"]).mean()),
                  motor_abs_power_peak_w=float(trace["motor_abs_power_w"].max()),
                  motor_effort_peak_nm2=float(np.sum(torque_nm[:, :, 1] ** 2, axis=-1).max()),
                  motor_positive_power_peak_w=float(trace["motor_positive_power_w"].max()),
                  motor_positive_work_j=float(trace["motor_positive_power_w"].sum() * sim.dt))
    if command[2] == 0. and np.linalg.norm(command[:2]) > 0.:
        # 指令切换瞬间的机身航向定义本段目标直线，测量实际世界轨迹相对它的横向距离。
        heading = yaw + np.arctan2(command[1], command[0])
        cross = (trace["qpos"][:, :2] - origin_xy) @ [-np.sin(heading), np.cos(heading)]
        result.update(cross_peak_m=float(np.abs(cross).max()), cross_end_m=float(cross[-1]))
    result.update(support_metrics(trace["contact"], trace["foot_xy"], dt))
    return result, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--segment-s", default=6., type=float)
    parser.add_argument("--terrain", choices=(*TERRAINS, "all"), default="flat")
    parser.add_argument("--suite", choices=("omni", "extended", "rise", "smoke"), default="omni")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--disturbed", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.segment_s) or args.segment_s < .02:
        parser.error("Each segment requires at least 20 ms")
    commands = commands_for(args.suite)
    actor = prepare(args.bundle, args.output, args.terrain)
    report = dict(suite=args.suite, seed=args.seed, disturbed=args.disturbed, segment_s=args.segment_s, terrains={})
    terrains = TERRAINS if args.terrain == "all" else [args.terrain]
    for terrain in terrains:
        sim = BlindSim(args.output, policy=actor)
        sim.initialize(terrain, args.suite == "rise", args.disturbed, args.seed)
        cases = []
        traces = []
        for command in commands:
            result, trace = segment(sim, command, round(args.segment_s / float(sim.policy_dt)))
            cases.append(result)
            traces.append(trace)
            print(terrain, json.dumps(result, allow_nan=False), flush=True)
            if result["fell"]:
                break
        report["terrains"][terrain] = dict(
            cases=cases, completed_all=len(cases) == len(commands) and not cases[-1]["fell"],
            mass_kg=float(sim.m.body_mass.sum()), delay_ms=1000 * sim.delay_steps * sim.response_every * sim.dt,
            hold_probability=sim.hold_probability, friction=float(sim.m.geom_friction[sim.ground, 0]),
            kp=sim.kp.tolist(), kd=sim.kd.tolist(), zero_offset_rad=sim.zero_offset.tolist(),
            gyro_bias_rad_s=sim.gyro_bias.tolist())
        np.savez_compressed(args.output / f"{terrain}.npz",
                            **{name: np.concatenate([trace[name] for trace in traces]) for name in traces[0]})
    (args.output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
