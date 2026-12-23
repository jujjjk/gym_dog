#!/usr/bin/env python3
"""Real-ID 同步版 MuJoCo 步态优雅度、速度追踪、急停制动与连续方向偏移验收脚本。

支持：
  1. 直接输入 checkpoint (.pt) 或已导出 bundle 目录
  2. 三套固定动力学环境（每次变更质量/惯性/质心均调用 mj_setConst 重新计算派生常量）：
     - legacy       : 旧仿真契约 (delay=40ms, tc=31.9ms, gain=0.928, fric=0.156, kd=1.0, mass=13.25kg)
     - real_id      : 2026-12-17 真机拟合 (delay=25ms, tc=5.0ms, gain=1.00, fric=0.05, kd=0.72, mass=12.25kg)
     - real_id_rand : Real-ID 全域随机扰动（默认 3 种子平均）
  3. 完整速度追踪误差、0.50->0.0 急停滑行距离与回稳时间、全套优雅度/落地指标
  4. 可选 --v3-config <json> 接入 DirectionCorrector，用于对比「裸策略 vs 旧V3 vs 新标定V3」
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "mujoko/urdf4_amp", ROOT / "unitree_rl_gym", ROOT / "rsl_rl"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sim2sim import StudentSim, prepare_scene
from sim2sim_blind import URDF, support_metrics
from check_blind_gait import timing
from legged_gym.algorithms.urdf4_direction_corrector import DirectionCorrector, DirectionCorrectorConfig

FEET = ["FL", "FR", "RL", "RR"]

SEGMENTS = [
    ("walk_018", (0.18, 0.0, 0.0), 4.0),
    ("walk_030", (0.30, 0.0, 0.0), 5.0),
    ("walk_050", (0.50, 0.0, 0.0), 4.0),
    ("walk_080", (0.80, 0.0, 0.0), 4.0),
    ("back_030", (-0.30, 0.0, 0.0), 4.0),
    ("left_025", (0.0, 0.25, 0.0), 4.0),
    ("right_025", (0.0, -0.25, 0.0), 4.0),
    ("turn_080", (0.0, 0.0, 0.80), 4.0),
]

CONT_FWD_SCHEDULE = [
    (0.18, 0.0, 0.0, 3.0),
    (0.50, 0.0, 0.0, 3.0),
    (0.80, 0.0, 0.0, 3.0),
    (0.50, 0.0, 0.0, 3.0),
    (0.25, 0.0, 0.0, 3.0),
]


def load_or_export_bundle(source: Path, tmp_root: Path):
    source = source.resolve()
    if source.is_dir() and (source / "student.onnx").exists() and (source / "model_contract.json").exists():
        return source.parent.name + "/" + source.name, source
    if not source.is_file() or source.suffix != ".pt":
        raise ValueError(f"Unsupported input: {source}")

    run_dir = source.parent
    settings = json.loads((run_dir / "settings.json").read_text())
    cfg = settings["env"]
    train = settings["train"]
    ckpt = torch.load(source, map_location="cpu")

    exp_name = train["runner"]["experiment_name"]
    if exp_name == "urdf4_rough_slope_himloco":
        from legged_gym.algorithms.him_ppo import HIMActorCritic
        policy = HIMActorCritic(
            cfg["env"]["num_observations"],
            cfg["env"]["num_privileged_obs"],
            12,
            **train["policy"],
        )
    else:
        from rsl_rl.modules import ActorCritic
        policy = ActorCritic(
            cfg["env"]["num_observations"],
            cfg["env"]["num_privileged_obs"],
            12,
            **train["policy"],
        )
        if not (exp_name.startswith("urdf4_graceful") or exp_name.startswith("urdf4_rough_slope")):
            from legged_gym.algorithms.urdf4_blind import BlindStudent
            policy.actor = BlindStudent(policy.actor)
    policy.load_state_dict(ckpt["policy"])
    policy.actor.eval()

    out_bundle = tmp_root / f"bundle_{run_dir.name}_{source.stem}"
    out_bundle.mkdir(parents=True, exist_ok=True)
    onnx_path = out_bundle / "student.onnx"
    dummy = torch.zeros(1, 900, dtype=torch.float32)
    torch.onnx.export(
        policy.actor, dummy, str(onnx_path), opset_version=17,
        input_names=["public_obs"], output_names=["action"], do_constant_folding=True,
    )
    identity = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    contract = dict(
        schema="urdf4_blind_v1",
        model_id=f"{run_dir.name}_{source.stem}_{identity[:10]}",
        dt=0.02,
        frame_size=45,
        history_length=20,
        public_size=900,
        action_clip=cfg["normalization"]["clip_actions"],
        joint_order=cfg["rs01_actuator"]["runtime_dof_order"],
        default_joint_angles=cfg["init_state"]["default_joint_angles"],
        foot_order=FEET,
        control=cfg["control"],
        actuator=cfg["rs01_actuator"],
        normalization=cfg["normalization"],
        training_settings=cfg,
        mixed_terrain=cfg["mixed_terrain"],
        rough_ground=cfg["rough"],
        urdf_sha256=hashlib.sha256(URDF.read_bytes()).hexdigest(),
        onnx=dict(file="student.onnx", sha256=identity),
    )
    (out_bundle / "model_contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    return f"{run_dir.name}/{source.stem}", out_bundle


class RealIdEvalSim(StudentSim):
    """修复 mj_setConst、kp/kd 累乘、硬编码延迟并支持可选 V3 方向修正的 MuJoCo 评测仿真器。"""

    def __init__(self, scene_dir: Path, actor: ort.InferenceSession, v3_cfg=None, v3_exact_bias: bool = False):
        super().__init__(scene_dir, policy=actor)
        self.radius = float(self.c["training_settings"]["gait"]["foot_radius_m"])
        self.base_kp = self.kp.copy()
        self.base_kd = self.kd.copy()
        self.base_body_mass = self.m.body_mass.copy()
        self.base_body_inertia = self.m.body_inertia.copy()
        self.base_body_ipos = self.m.body_ipos.copy()
        self.base_geom_friction = self.m.geom_friction.copy()
        self.v3 = DirectionCorrector(v3_cfg) if v3_cfg is not None else None
        self.v3_exact_bias = v3_exact_bias
        self.user_command = np.zeros(3, dtype=np.float32)

        self.reset(seed=1, noise=0.0)
        R0 = self.d.xmat[self.trunk].reshape(3, 3)
        p0 = self.d.xpos[self.trunk]
        feet0 = (self.d.xpos[self.feet] - p0) @ R0
        self.hip_ref_x = feet0[:, 0].copy()
        self.reset_state_vars()

    def reset_state_vars(self):
        self.rng = np.random.default_rng(1)
        self.env_mode = "real_id"
        self.disturbed = False
        self.zero_offset = np.zeros(12, dtype=np.float32)
        self.gyro_bias = np.zeros(3, dtype=np.float32)
        self.hold_probability = 0.0
        self.held = False
        self.response_gain = np.ones(12, dtype=np.float32)
        self.alpha_vec = np.full(12, self.alpha, dtype=np.float32)
        self.coulomb_vec = np.full(12, float(self.c["actuator"]["coulomb_friction_nm"]), dtype=np.float32)
        self.delay_steps_int = int(self.delay_steps)

    def observe(self):
        self.gyro, self.velocity, self.gravity = self.truth()

    def setup_env(self, mode: str, seed: int = 1):
        self.env_mode = mode
        self.rng = np.random.default_rng(seed)
        self.m.body_mass[:] = self.base_body_mass
        self.m.body_inertia[:] = self.base_body_inertia
        self.m.body_ipos[:] = self.base_body_ipos
        self.m.geom_friction[:] = self.base_geom_friction
        self.kp = self.base_kp.copy()
        self.kd = self.base_kd.copy()
        self.zero_offset = np.zeros(12, dtype=np.float32)
        self.gyro_bias = np.zeros(3, dtype=np.float32)
        self.hold_probability = 0.0
        self.disturbed = (mode == "real_id_rand")
        training = self.c["training_settings"]
        self.imu_cfg = training["imu"]
        self.enc_cfg = training["joint_sensor"]
        self.min_height = float(training["rewards"]["min_base_height_m"])

        resp_dt = float(self.c["actuator"]["response_update_dt_s"])
        if mode == "legacy":
            delay_s, tc_s, gain, fric = 0.040, 0.0319, 0.928, 0.156
            self.delay_steps_int = int(round(delay_s / resp_dt))
            self.response_gain = np.full(12, gain, dtype=np.float32)
            self.alpha_vec = np.full(12, 1.0 - np.exp(-resp_dt / tc_s), dtype=np.float32)
            self.coulomb_vec = np.full(12, fric, dtype=np.float32)
            self.m.geom_friction[:, 0] = 0.8
        elif mode == "real_id":
            delay_s, tc_s, gain, fric = 0.025, 0.005, 1.00, 0.05
            self.delay_steps_int = int(round(delay_s / resp_dt))
            self.response_gain = np.full(12, gain, dtype=np.float32)
            self.alpha_vec = np.full(12, 1.0 - np.exp(-resp_dt / tc_s), dtype=np.float32)
            self.coulomb_vec = np.full(12, fric, dtype=np.float32)
            self.kd = self.base_kd * 0.72
            new_trunk_mass = max(1.0, float(self.base_body_mass[self.trunk]) - 1.0)
            ratio = new_trunk_mass / float(self.base_body_mass[self.trunk])
            self.m.body_mass[self.trunk] = new_trunk_mass
            self.m.body_inertia[self.trunk] = self.base_body_inertia[self.trunk] * ratio
            self.m.geom_friction[:, 0] = 0.75
        elif mode == "real_id_rand":
            self.delay_steps_int = int(self.rng.integers(3, 7))
            tc_vec = 0.006 * self.rng.uniform(0.5, 1.8, size=12)
            self.alpha_vec = (1.0 - np.exp(-resp_dt / tc_vec)).astype(np.float32)
            self.response_gain = self.rng.uniform(0.96, 1.04, size=12).astype(np.float32)
            self.coulomb_vec = (0.06 * self.rng.uniform(0.5, 2.0, size=12)).astype(np.float32)
            self.kp = self.base_kp * self.rng.uniform(0.85, 1.15, size=12)
            self.kd = self.base_kd * self.rng.uniform(0.65, 1.15, size=12)
            new_trunk_mass = max(1.0, float(self.base_body_mass[self.trunk]) + float(self.rng.uniform(-1.6, 1.0)))
            ratio = new_trunk_mass / float(self.base_body_mass[self.trunk])
            self.m.body_mass[self.trunk] = new_trunk_mass
            self.m.body_inertia[self.trunk] = self.base_body_inertia[self.trunk] * ratio
            self.m.body_ipos[self.trunk] = self.base_body_ipos[self.trunk] + self.rng.uniform(-1.0, 1.0, 3) * np.array([0.025, 0.020, 0.015])
            self.m.geom_friction[:, 0] = float(self.rng.uniform(0.35, 1.15))
            self.zero_offset = self.rng.uniform(-0.045, 0.045, size=12).astype(np.float32)
            self.gyro_bias = self.rng.uniform(-0.011, 0.011, size=3).astype(np.float32)
            self.hold_probability = float(self.rng.uniform(0.0, 0.015))
        else:
            raise ValueError(f"Unknown env mode: {mode}")

        # 关键修复：修改质量/转动惯量/质心后必须重算 MuJoCo 派生动力学常量
        self.mj.mj_setConst(self.m, self.d)
        assert abs(float(self.m.body_subtreemass[0]) - float(self.m.body_mass.sum())) < 1e-4

        self.delay_steps = self.delay_steps_int
        self.reset(seed=seed, noise=0.0)
        self.mj.mj_forward(self.m, self.d)
        self.refresh_contacts()
        self.observe()
        self.history = np.zeros((20, 45), dtype=np.float32)
        self.stale = True
        self.held = False
        if self.v3 is not None:
            bias_z = float(self.gyro_bias[2]) if self.v3_exact_bias else 0.0
            self.v3.reset(gyro_z_bias=bias_z)

    def set_user_command(self, cmd):
        self.user_command = np.asarray(cmd, dtype=np.float32)
        self.command[:] = self.user_command

    def public_observation(self):
        gyro = self.gyro + self.gyro_bias
        gravity = self.gravity.copy()
        q = self.d.qpos[self.qa].astype(np.float32) + self.zero_offset
        dq = self.d.qvel[self.va].astype(np.float32)
        if self.disturbed:
            gyro += self.rng.normal(0.0, self.imu_cfg["gyro_noise_std_rad_s"], 3)
            gravity += self.rng.normal(0.0, self.imu_cfg["gravity_noise_std"], 3)
            q += self.enc_cfg["position_noise_rad"] * self.rng.uniform(-1.0, 1.0, 12)
            dq += self.enc_cfg["velocity_noise_rad_s"] * self.rng.uniform(-1.0, 1.0, 12)
        if self.v3 is not None:
            eff_cmd = self.v3.step(self.user_command, dt=float(self.policy_dt), gyro_xyz=gyro, gravity_xyz=gravity)
            self.command[:] = eff_cmd.astype(np.float32)
        else:
            self.command[:] = self.user_command
        frame = np.concatenate((gyro * 0.25, gravity, self.command * [2.0, 2.0, 0.25],
                                q - self.default, dq * 0.05, self.action)).astype(np.float32)
        self.history[1:] = self.history[:-1].copy()
        self.history[0] = frame
        if self.stale:
            self.history[:] = self.history[0]
            self.stale = False
        limit = float(self.c["normalization"]["clip_observations"])
        return self.history.reshape(1, 900).clip(-limit, limit)

    def _step_physics(self, torque_limit):
        samples = []
        act = self.c["actuator"]
        limit = float(act["peak_torque_limit_nm"]) if torque_limit is None else float(torque_limit)
        smooth = float(act["friction_smoothing_rad_s"])
        no_load_speed = act.get("no_load_speed_rad_s")
        stall_torque = float(act.get("stall_torque_nm", limit)) if no_load_speed is not None else None
        for substep in range(self.decimation):
            if self.response_tick % self.response_every == 0:
                self.delay = np.roll(self.delay, 1, axis=0)
                self.delay[0] = self.target
                equilibrium = self.default + self.response_gain * (self.delay[self.delay_steps_int] - self.default)
                self.response += self.alpha_vec * (equilibrium - self.response)
            self.response_tick += 1
            q_now = self.d.qpos[self.qa].astype(np.float32)
            dq_now = self.d.qvel[self.va].astype(np.float32)
            self.raw = self.kp * (self.response - q_now) - self.kd * dq_now
            if no_load_speed is not None:
                w_nl = float(no_load_speed)
                emf_pos = stall_torque * np.clip(1.0 - np.maximum(dq_now, 0.0) / w_nl, 0.0, 1.0)
                emf_neg = stall_torque * np.clip(1.0 - np.maximum(-dq_now, 0.0) / w_nl, 0.0, 1.0)
                hi = np.minimum(limit, emf_pos)
                lo = -np.minimum(limit, emf_neg)
                self.motor = np.clip(self.raw, lo, hi)
            else:
                self.motor = np.clip(self.raw, -limit, limit)
            self.applied = self.motor - self.coulomb_vec * np.tanh(dq_now / smooth)
            self.d.qfrc_applied[:] = 0.0
            self.d.qfrc_applied[self.va] = self.applied
            samples.append(np.stack((self.raw, self.motor, self.applied)))
            self.mj.mj_step(self.m, self.d)
            self.refresh_contacts()
            self._sub_xyz.append(self.d.xpos[self.feet].copy())
            self._sub_contact.append(self.contacts.copy())
            self._sub_loads.append(self.load.copy())
            R = self.d.xmat[self.trunk].reshape(3, 3)
            p = self.d.xpos[self.trunk]
            self._sub_feet_body.append((self.d.xpos[self.feet] - p) @ R)
        self.mj.mj_forward(self.m, self.d)
        self.policy_tick += 1
        self.observe()
        return np.asarray(samples)

    def advance(self):
        public = self.public_observation()
        self.held = self.policy_tick > 0 and not self.held and self.rng.random() < self.hold_probability
        if self.held:
            return self._step_physics(None)
        output, = self.policy.run(["action"], {"public_obs": public})
        if not np.isfinite(output).all():
            raise ValueError("Non-finite ONNX action")
        return super().step(output[0])


def compute_elegance_metrics(xyz, contact, loads, feet_body, q_log, root_log, gyro_log, tilt_log, tau_log, cmd, dt_sub, radius, hip_ref_x):
    T = len(xyz)
    heights_mm = np.maximum(0.0, (xyz[:, :, 2] - radius) * 1000.0)
    vz = np.gradient(xyz[:, :, 2], dt_sub, axis=0)

    leg_peaks = [[] for _ in range(4)]
    impacts, td_vz, hover_ms_list = [], [], []
    td_events = []
    win_impact = max(1, int(round(0.02 / dt_sub)))
    for f in range(4):
        edges = np.diff(contact[:, f].astype(int))
        starts = np.flatnonzero(edges == -1) + 1
        ends = np.flatnonzero(edges == 1) + 1
        ends = ends[int(not contact[0, f]):]
        starts = starts[:len(ends)]
        valid_ends = []
        for s, e in zip(starts, ends):
            if (e - s) * dt_sub < 0.06:
                continue
            valid_ends.append(e)
            seg_h = heights_mm[s:e, f]
            leg_peaks[f].append(float(seg_h.max()))
            impacts.append(float(loads[e:min(T, e + win_impact), f].max()))
            pre_idx = max(s, e - 2)
            td_vz.append(float(max(0.0, -vz[pre_idx:e + 1, f].min())))
            peak_rel = int(np.argmax(seg_h))
            desc_h = seg_h[peak_rel:]
            desc_vz = vz[s + peak_rel:e, f]
            hover = (desc_h < 25.0) & (desc_vz > -0.18)
            hover_ms_list.append(float(hover.sum() * dt_sub * 1000.0))
        td_events.append(np.asarray(valid_ends, dtype=int))

    leg_peak_means = [float(np.mean(p)) if p else 0.0 for p in leg_peaks]
    diag_p50, diag_p95, diag_miss = timing(td_events, T, dt_sub)
    sup = support_metrics(contact, xyz[:, :, :2], dt_sub)

    hip_q = q_log[:, [0, 3, 6, 9]]
    calf_q = q_log[:, [2, 5, 8, 11]]
    calf_amp = float(np.mean(np.percentile(calf_q, 95, axis=0) - np.percentile(calf_q, 5, axis=0)))
    hip_std = float(np.std(hip_q))
    hip_max_deg = float(np.degrees(np.max(np.abs(hip_q))))

    front_z = feet_body[:, [0, 1], 2]
    rear_z = feet_body[:, [2, 3], 2]
    front_c = contact[:, [0, 1]]
    rear_c = contact[:, [2, 3]]
    fz_m = float(front_z[front_c].mean()) if front_c.any() else float(front_z.mean())
    rz_m = float(rear_z[rear_c].mean()) if rear_c.any() else float(rear_z.mean())
    front_rear_z_diff_mm = float((fz_m - rz_m) * 1000.0)
    foot_x_rel_mm = ((feet_body[:, :, 0] - hip_ref_x[None, :]).mean(axis=0) * 1000.0).tolist()

    roll_deg = tilt_log[:, 0]
    pitch_deg = tilt_log[:, 1]
    pitch_p2p = float(np.percentile(pitch_deg, 98) - np.percentile(pitch_deg, 2))
    gyro_rms = np.sqrt(np.mean(gyro_log ** 2, axis=0)).tolist()

    return dict(
        lift_mean_mm=float(np.mean(leg_peak_means)),
        lift_min_leg_mm=float(np.min(leg_peak_means)),
        lift_per_leg_mm=[round(x, 1) for x in leg_peak_means],
        calf_amp_rad=round(calf_amp, 3),
        hip_std_rad=round(hip_std, 4),
        hip_max_deg=round(hip_max_deg, 1),
        front_rear_z_diff_mm=round(front_rear_z_diff_mm, 1),
        foot_x_center_mm=[round(x, 1) for x in foot_x_rel_mm],
        roll_std_deg=round(float(np.std(roll_deg)), 2),
        pitch_std_deg=round(float(np.std(pitch_deg)), 2),
        pitch_p2p_deg=round(pitch_p2p, 2),
        base_h_mean_m=round(float(np.mean(root_log[:, 2])), 4),
        base_h_std_mm=round(float(np.std(root_log[:, 2]) * 1000.0), 1),
        gyro_rms=[round(x, 3) for x in gyro_rms],
        diag_td_p50_ms=round(diag_p50, 1) if diag_p50 is not None else None,
        diag_td_p95_ms=round(diag_p95, 1) if diag_p95 is not None else None,
        diag_miss=int(diag_miss),
        impact_p95_n=round(float(np.percentile(impacts, 95)), 1) if impacts else None,
        td_vz_p90_m_s=round(float(np.percentile(td_vz, 90)), 3) if td_vz else None,
        hover_ms_mean=round(float(np.mean(hover_ms_list)), 1) if hover_ms_list else None,
        diag_frac=round(float(sup["diagonal_fraction"]), 3),
        slip_mm=round(float(sup["stance_slip_peak_m"] * 1000.0), 1),
        tau_peak_nm=round(float(np.max(np.abs(tau_log))), 2),
    )


def run_segment(sim: RealIdEvalSim, cmd, duration_s: float, settle_s: float = 0.8):
    ticks = int(round(duration_s / float(sim.policy_dt)))
    settle_ticks = int(round(settle_s / float(sim.policy_dt)))
    sim.set_user_command(cmd)
    sim._sub_xyz, sim._sub_contact, sim._sub_loads, sim._sub_feet_body = [], [], [], []
    q_log, root_log, gyro_log, tilt_log, tau_log, vel_log = [], [], [], [], [], []
    fell = False
    origin_xy = sim.d.qpos[:2].copy()
    yaw0 = float(sim.yaw())

    for _ in range(ticks):
        pushing = sim.disturbed and (50 <= sim.policy_tick % 250 < 55)
        sim.d.xfrc_applied[sim.trunk, 1] = 12.0 if pushing else 0.0
        tau = sim.advance()
        gx, gy, gz = sim.gravity
        tilt = np.degrees([np.arctan2(-gy, -gz), np.arcsin(np.clip(gx, -1.0, 1.0))])
        q_log.append(sim.d.qpos[sim.qa].copy())
        root_log.append(sim.d.qpos[:3].copy())
        gyro_log.append(sim.gyro.copy())
        tilt_log.append(tilt)
        tau_log.append(tau[:, 1, :])
        vel_log.append(np.r_[sim.velocity[:2], sim.gyro[2]])
        if float(sim.d.qpos[2]) < sim.min_height or gz > -0.6:
            fell = True
            break

    if fell or len(q_log) <= settle_ticks + 10:
        return dict(fell=True, cmd=list(cmd))

    sub_start = settle_ticks * sim.decimation
    m = compute_elegance_metrics(
        np.asarray(sim._sub_xyz)[sub_start:],
        np.asarray(sim._sub_contact)[sub_start:],
        np.asarray(sim._sub_loads)[sub_start:],
        np.asarray(sim._sub_feet_body)[sub_start:],
        np.asarray(q_log)[settle_ticks:],
        np.asarray(root_log)[settle_ticks:],
        np.asarray(gyro_log)[settle_ticks:],
        np.asarray(tilt_log)[settle_ticks:],
        np.asarray(tau_log)[settle_ticks:],
        cmd, float(sim.dt), sim.radius, sim.hip_ref_x,
    )
    vel_arr = np.asarray(vel_log)[settle_ticks:]
    v_mean = vel_arr.mean(axis=0)
    m["vx_mean"] = round(float(v_mean[0]), 4)
    m["vy_mean"] = round(float(v_mean[1]), 4)
    m["wz_mean"] = round(float(v_mean[2]), 4)

    c0, s0 = np.cos(yaw0), np.sin(yaw0)
    R0 = np.array([[c0, s0], [-s0, c0]])
    rel_xy = (np.asarray(root_log)[:, :2] - origin_xy) @ R0.T
    speed_xy = np.hypot(cmd[0], cmd[1])
    if speed_xy > 0.01:
        ux, uy = cmd[0] / speed_xy, cmd[1] / speed_xy
        cross = -uy * rel_xy[:, 0] + ux * rel_xy[:, 1]
        m["max_drift_cm"] = round(float(np.max(np.abs(cross)) * 100.0), 2)
        m["end_drift_cm"] = round(float(cross[-1] * 100.0), 2)
        along_v = ux * v_mean[0] + uy * v_mean[1]
        m["vel_rel_err_pct"] = round(float((along_v - speed_xy) / speed_xy * 100.0), 2)
        m["ortho_vel_m_s"] = round(float(np.mean(-uy * vel_arr[:, 0] + ux * vel_arr[:, 1])), 4)
        m["yaw_err_rad_s"] = round(float(v_mean[2] - cmd[2]), 4)
    else:
        m["max_drift_cm"] = 0.0
        m["end_drift_cm"] = 0.0
        m["vel_rel_err_pct"] = round(float((v_mean[2] - cmd[2]) / abs(cmd[2]) * 100.0), 2) if abs(cmd[2]) > 0.05 else 0.0
        m["ortho_vel_m_s"] = 0.0
        m["yaw_err_rad_s"] = round(float(v_mean[2] - cmd[2]), 4)
    dyaw = float(sim.yaw()) - yaw0
    m["heading_end_deg"] = round(float(np.degrees(np.arctan2(np.sin(dyaw), np.cos(dyaw)))), 2)
    m["fell"] = False
    return m


def run_brake_test(sim: RealIdEvalSim):
    """0.50 m/s 走 2.5 s -> 突然发 0 速 1.5 s，测刹车残余滑行距离与回稳耗时。"""
    sim._sub_xyz, sim._sub_contact, sim._sub_loads, sim._sub_feet_body = [], [], [], []
    sim.set_user_command((0.50, 0.0, 0.0))
    for _ in range(int(round(2.5 / float(sim.policy_dt)))):
        sim.d.xfrc_applied[sim.trunk, 1] = 0.0
        sim.advance()
        if float(sim.d.qpos[2]) < sim.min_height or sim.gravity[2] > -0.6:
            return dict(fell=True)
    brake_xy = sim.d.qpos[:2].copy()
    sim.set_user_command((0.0, 0.0, 0.0))
    settle_s = 1.5
    max_slide = 0.0
    settled = False
    for t in range(int(round(1.5 / float(sim.policy_dt)))):
        sim.advance()
        if float(sim.d.qpos[2]) < sim.min_height or sim.gravity[2] > -0.6:
            return dict(fell=True)
        dist = float(np.linalg.norm(sim.d.qpos[:2] - brake_xy))
        max_slide = max(max_slide, dist)
        spd = float(np.hypot(sim.velocity[0], sim.velocity[1]))
        if not settled and spd < 0.03:
            settle_s = (t + 1) * float(sim.policy_dt)
            settled = True
    return dict(
        fell=False,
        brake_slide_cm=round(max_slide * 100.0, 2),
        brake_settle_s=round(settle_s, 2),
        end_speed_m_s=round(float(np.hypot(sim.velocity[0], sim.velocity[1])), 3),
    )


def run_continuous_fwd(sim: RealIdEvalSim):
    origin_xy = sim.d.qpos[:2].copy()
    yaw0 = float(sim.yaw())
    c0, s0 = np.cos(yaw0), np.sin(yaw0)
    R0 = np.array([[c0, s0], [-s0, c0]])
    sim._sub_xyz, sim._sub_contact, sim._sub_loads, sim._sub_feet_body = [], [], [], []
    xs, ys, fell = [], [], False
    for vx, vy, wz, dur in CONT_FWD_SCHEDULE:
        sim.set_user_command((vx, vy, wz))
        ticks = int(round(dur / float(sim.policy_dt)))
        for _ in range(ticks):
            pushing = sim.disturbed and (50 <= sim.policy_tick % 250 < 55)
            sim.d.xfrc_applied[sim.trunk, 1] = 12.0 if pushing else 0.0
            sim.advance()
            rel = R0 @ (sim.d.qpos[:2] - origin_xy)
            xs.append(float(rel[0]))
            ys.append(float(rel[1]))
            if float(sim.d.qpos[2]) < sim.min_height or sim.gravity[2] > -0.6:
                fell = True
                break
        if fell:
            break
    dyaw = float(sim.yaw()) - yaw0
    return dict(
        fell=fell,
        dist_m=round(xs[-1], 2) if xs else 0.0,
        max_lat_cm=round(float(np.max(np.abs(ys)) * 100.0), 2) if ys else 999.0,
        end_lat_cm=round(float(ys[-1] * 100.0), 2) if ys else 999.0,
        heading_end_deg=round(float(np.degrees(np.arctan2(np.sin(dyaw), np.cos(dyaw)))), 2),
    )


def evaluate_bundle(bundle_dir: Path, env_modes, rand_seeds, tmp_root: Path, v3_cfg=None, v3_exact_bias=False):
    contract = json.loads((bundle_dir / "model_contract.json").read_text())
    init = contract["training_settings"]["init_state"]
    x, y, z, w = init["rot"]
    contract.update(
        urdf=str(URDF),
        initial_root=init["pos"] + [w, x, y, z],
        physics_dt_s=contract["actuator"]["control_dt_s"] / contract["control"]["decimation"],
    )
    scene_dir = tmp_root / f"scene_{bundle_dir.name}"
    scene_dir.mkdir(parents=True, exist_ok=True)
    (scene_dir / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    prepare_scene(scene_dir)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    actor = ort.InferenceSession((bundle_dir / "student.onnx").read_bytes(), opts, providers=["CPUExecutionProvider"])
    sim = RealIdEvalSim(scene_dir, actor, v3_cfg=v3_cfg, v3_exact_bias=v3_exact_bias)

    report = {}
    for mode in env_modes:
        seeds = rand_seeds if mode == "real_id_rand" else [1]
        seed_runs = []
        for s in seeds:
            seg_out = {}
            for seg_name, cmd, dur in SEGMENTS:
                sim.setup_env(mode, seed=s)
                seg_out[seg_name] = run_segment(sim, cmd, dur)
            sim.setup_env(mode, seed=s)
            cont = run_continuous_fwd(sim)
            sim.setup_env(mode, seed=s)
            brk = run_brake_test(sim)
            seed_runs.append(dict(seed=s, segments=seg_out, cont_fwd_15s=cont, brake_050=brk))
        report[mode] = summarize_mode(seed_runs)
    return report


def summarize_mode(seed_runs):
    summary = {"seeds": len(seed_runs), "falls": 0, "segments": {}, "cont_fwd_15s": {}, "brake_050": {}}
    for sr in seed_runs:
        summary["falls"] += (
            sum(1 for v in sr["segments"].values() if v.get("fell"))
            + int(sr["cont_fwd_15s"]["fell"])
            + int(sr["brake_050"]["fell"])
        )

    for seg_name, _, _ in SEGMENTS:
        vals = [sr["segments"][seg_name] for sr in seed_runs if not sr["segments"][seg_name].get("fell")]
        if not vals:
            summary["segments"][seg_name] = {"fell": True}
            continue
        agg = {"fell": False}
        for key in (
            "vx_mean", "vy_mean", "wz_mean", "vel_rel_err_pct", "yaw_err_rad_s",
            "lift_mean_mm", "lift_min_leg_mm", "calf_amp_rad", "hip_std_rad", "hip_max_deg",
            "front_rear_z_diff_mm", "roll_std_deg", "pitch_std_deg", "pitch_p2p_deg",
            "base_h_mean_m", "base_h_std_mm", "diag_td_p50_ms", "diag_td_p95_ms",
            "impact_p95_n", "td_vz_p90_m_s", "hover_ms_mean", "diag_frac", "slip_mm",
            "tau_peak_nm", "max_drift_cm", "heading_end_deg", "ortho_vel_m_s",
        ):
            nums = [v[key] for v in vals if v.get(key) is not None]
            agg[key] = round(float(np.mean(nums)), 3) if nums else None
        agg["gyro_rms"] = [round(float(np.mean([v["gyro_rms"][i] for v in vals])), 3) for i in range(3)]
        agg["lift_per_leg_mm"] = [round(float(np.mean([v["lift_per_leg_mm"][i] for v in vals])), 1) for i in range(4)]
        summary["segments"][seg_name] = agg

    cvals = [sr["cont_fwd_15s"] for sr in seed_runs if not sr["cont_fwd_15s"]["fell"]]
    summary["cont_fwd_15s"] = (
        dict(
            fell=False,
            dist_m=round(float(np.mean([v["dist_m"] for v in cvals])), 2),
            max_lat_cm=round(float(np.mean([v["max_lat_cm"] for v in cvals])), 2),
            heading_end_deg=round(float(np.mean([abs(v["heading_end_deg"]) for v in cvals])), 2),
        )
        if cvals else dict(fell=True)
    )

    bvals = [sr["brake_050"] for sr in seed_runs if not sr["brake_050"]["fell"]]
    summary["brake_050"] = (
        dict(
            fell=False,
            brake_slide_cm=round(float(np.mean([v["brake_slide_cm"] for v in bvals])), 2),
            brake_settle_s=round(float(np.mean([v["brake_settle_s"] for v in bvals])), 2),
        )
        if bvals else dict(fell=True)
    )
    return summary


def print_table(all_results):
    print("\n================ REAL-ID ELEGANCE, SPEED & DIRECTION SCORECARD ================")
    for label, res in all_results.items():
        print(f"\n>>> Model: {label}")
        hdr = (
            f"{'Env':13} {'Fall':>4} | {'Vx030':>6} {'Vx080':>6} {'BrkCm':>5} | "
            f"{'030Lift':>7} {'080Lift':>7} {'Calf':>5} {'HipStd':>6} | "
            f"{'PitP2P':>6} {'RolStd':>6} {'FRz':>5} | {'Dg50':>5} {'Imp95':>6} | {'Fwd15':>6} {'LatDr':>6}"
        )
        print(hdr)
        print("-" * len(hdr))
        for mode, m in res.items():
            s03 = m["segments"].get("walk_030", {})
            s08 = m["segments"].get("walk_080", {})
            sl = m["segments"].get("left_025", {})
            sr = m["segments"].get("right_025", {})
            cf = m["cont_fwd_15s"]
            bk = m["brake_050"]
            lat_vals = [x for x in (sl.get("max_drift_cm"), sr.get("max_drift_cm")) if x is not None]
            lat_dr = float(np.mean(lat_vals)) if lat_vals else 999.0
            def fmt(v, f=".1f"):
                return f"{v:{f}}" if v is not None else "  N/A"
            print(
                f"{mode:13} {m['falls']:4d} | "
                f"{fmt(s03.get('vx_mean'), '.3f'):>6} {fmt(s08.get('vx_mean'), '.3f'):>6} {fmt(bk.get('brake_slide_cm'), '.1f'):>5} | "
                f"{fmt(s03.get('lift_mean_mm')):>7} {fmt(s08.get('lift_mean_mm')):>7} "
                f"{fmt(s03.get('calf_amp_rad'), '.3f'):>5} {fmt(s03.get('hip_std_rad'), '.4f'):>6} | "
                f"{fmt(s03.get('pitch_p2p_deg'), '.2f'):>6} {fmt(s03.get('roll_std_deg'), '.2f'):>6} {fmt(s03.get('front_rear_z_diff_mm')):>5} | "
                f"{fmt(s03.get('diag_td_p50_ms')):>5} {fmt(s03.get('impact_p95_n')):>6} | "
                f"{fmt(cf.get('max_lat_cm'), '.1f'):>6} {lat_dr:6.1f}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True, help="Checkpoint .pt or bundle dirs")
    parser.add_argument("--envs", nargs="+", default=["legacy", "real_id", "real_id_rand"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--v3-config", type=Path, default=None, help="Optional DirectionCorrector JSON config")
    parser.add_argument("--v3-exact-bias", action="store_true", help="Pass true gyro Z bias to V3 (simulates boot calibration)")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    v3_cfg = DirectionCorrectorConfig.from_json(args.v3_config) if args.v3_config else None
    tmp_root = Path(tempfile.mkdtemp(prefix="eval_real_id_"))
    try:
        all_results = {}
        for inp in args.inputs:
            label, bdir = load_or_export_bundle(Path(inp), tmp_root)
            all_results[label] = evaluate_bundle(bdir, args.envs, args.seeds, tmp_root, v3_cfg=v3_cfg, v3_exact_bias=args.v3_exact_bias)
        print_table(all_results)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(all_results, indent=2) + "\n")
            print(f"\nSaved full JSON report to {args.output}")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
