# Copyright (c) 2026-2027 zh
"""
内容：
    在 Isaac Gym 的八个平地环境中同时回放纯本体 ONNX。每档站立一秒，起步两秒后统计六秒。

用法：
    PYTHONPATH=unitree_rl_gym:rsl_rl python tools/urdf4_amp/check_blind_gym.py --bundle artifacts/urdf4_blind_4900 --output /tmp/gym4900.json
"""

import argparse
import json
from pathlib import Path
import sys

import isaacgym
import numpy as np
import onnxruntime as ort
import torch

import legged_gym.envs
from legged_gym.envs.base.contact_state import update_contact_mask
from legged_gym.envs.urdf4.blind_config import BlindCfg, BlindPPO
from legged_gym.envs.urdf4.blind_env import BlindRobot
from legged_gym.envs.urdf4.amp_cts_env import yaw_from_quat
from legged_gym.envs.urdf4.path_tracking import wrap
from legged_gym.utils import get_args, task_registry


COMMANDS = ((.18, 0, 0), (.25, 0, 0), (.5, 0, 0), (.8, 0, 0), (-.3, 0, 0), (0, .2, 0), (0, -.2, 0), (0, 0, .6))


class FlatReplay(BlindRobot):
    def _get_env_origins(self):
        super()._get_env_origins()
        self.env_origins[:] = self.env_origins[0].clone()
        self.terrain_family.zero_()
        self.rough_env.zero_()

    def _init_buffers(self):
        super()._init_buffers()
        self.ordered_feet = self.feet_indices[[self.foot_legs.index(leg) for leg in ('FL', 'FR', 'RL', 'RR')]]
        self.sample_mask = torch.zeros_like(self.foot_contact_mask)
        self.samples = []

    def _compute_torques(self, actions):
        applied = super()._compute_torques(actions)
        # 用同一接触判据独立采集每个物理子步，保持策略原有的 50 Hz 反馈与接触历史。
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.sample_mask = update_contact_mask(
            self.contact_forces[:, self.ordered_feet, 2], self.sample_mask,
            self.foot_contact_enter_force_n, self.foot_contact_release_force_n)
        xyz = self.rigid_body_states[:, self.ordered_feet, :3]
        torque = torch.stack((self.raw_pd_torques, self.motor_torques, applied), 1)
        power = (self.motor_torques * self.dof_vel).abs().sum(1)
        self.samples.append((xyz, self.sample_mask, torque, power))
        return applied


def make_env():
    sys.argv = [sys.argv[0], '--sim_device', 'cpu', '--rl_device', 'cpu', '--pipeline', 'cpu', '--headless']
    args = get_args()
    args.task = 'urdf4_blind_flat'
    args.num_envs = len(COMMANDS)
    cfg = BlindCfg()
    cfg.seed = 1
    cfg.env.test = True
    cfg.init_state.low_probability = 0.
    cfg.terrain.static_friction = cfg.terrain.dynamic_friction = .8
    dr = cfg.domain_rand
    dr.randomize_base_mass = dr.randomize_base_com = dr.randomize_link_mass = False
    dr.randomize_armature = dr.randomize_friction = False
    cfg.noise.add_noise = cfg.push.enabled = False
    task_registry.register(args.task, FlatReplay, cfg, BlindPPO())
    env, _ = task_registry.make_env(args.task, args=args, env_cfg=cfg)
    return env


def timing(events, count, dt):
    # 对角组按左前配右后、右前配左后，去掉窗口首尾各四分之一秒。
    errors = [np.min(np.abs(events[k] - i)) * dt * 1000 for j, k in ((0, 3), (1, 2))
              for i in events[j] if .25 < i * dt < count * dt - .25]
    return errors


def measure(xyz, contact, torque, power, dt, radius, cap):
    fl, fr, rl, rr = contact.T
    illegal = ~((fl & rr) | (fr & rl))
    pair = (fl & rr) & ~fr & ~rl
    diagonal = pair | ((fr & rl) & ~fl & ~rr)
    raw, motor, applied = np.abs(torque).max(axis=(0, 2)).astype(float).round(3).tolist()
    rms = np.sqrt(np.mean(torque[:, 1] ** 2, axis=0))
    result = dict(bad=round(100 * illegal.mean(), 3), raw_peak_nm=raw, motor_peak_nm=motor, applied_peak_nm=applied,
                  flight_s=float((~contact.any(axis=1)).sum() * dt), diagonal_fraction=float(diagonal.mean()),
                  diagonal_alternations=int(np.count_nonzero(np.diff(pair[diagonal]))),
                  motor_rms_nm=rms.astype(float).round(3).tolist(), motor_abs_power_peak_w=round(float(power.max()), 2),
                  saturation_fraction=round(float(np.mean(np.abs(torque[:, 0]) > cap)), 6))
    ups, downs, counts = [], [], []
    for mask in contact.T:
        edges = np.diff(mask.astype(int))
        up = np.flatnonzero(edges == -1) + 1
        down = np.flatnonzero(edges == 1) + 1
        # 只收集完整离地到落地的摆动，排除不足 60 ms 的接触抖动。
        counts.append(len(down))
        down = down[int(not mask[0]):]
        up = up[:len(down)]
        keep = down - up >= round(.06 / dt)
        ups.append(up[keep])
        downs.append(down[keep])
    result['contacts'] = counts
    result['swings'] = [len(x) for x in ups]
    if min(result['swings']) < 2:
        return dict(result, status='insufficient_swings')
    heights = (xyz[:, :, 2] - radius) * 1000
    peaks = [np.median([heights[a:b, j].max() for a, b in zip(ups[j], downs[j])]) for j in range(4)]
    stride = np.concatenate([np.linalg.norm(np.diff(xyz[d, j, :2], axis=0), axis=1) for j, d in enumerate(downs)])
    period = np.concatenate([np.diff(d) for d in downs])
    lift = timing(ups, len(contact), dt)
    land = timing(downs, len(contact), dt)
    if not lift or not land:
        return dict(result, status='insufficient_swings')
    up, up_p95 = np.percentile(lift, (50, 95)).round(2).tolist()
    down, down_p95 = np.percentile(land, (50, 95)).round(2).tolist()
    return dict(result, status='ok', peaks=np.asarray(peaks, dtype=float).round(1).tolist(), stride=round(1000 * np.median(stride), 1),
                hz=round(1 / (dt * np.median(period)), 2), up=up, up_p95=up_p95, down=down, down_p95=down_p95)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    ort_options = ort.SessionOptions()
    ort_options.intra_op_num_threads = ort_options.inter_op_num_threads = 1
    policy = ort.InferenceSession(str(options.bundle / 'student.onnx'), ort_options, providers=['CPUExecutionProvider'])
    env = make_env()
    env.set_command_override(torch.zeros(env.num_envs, 3))
    obs, _ = env.reset()
    twists, positions, tilt = [], [], []
    failures = torch.zeros(env.num_envs, dtype=torch.bool)
    for tick in range(round(9 / env.dt)):
        if tick == round(1 / env.dt):
            env.set_command_override(torch.tensor(COMMANDS))
            obs[:, 6:9] = env.commands[:, :3] * env.commands_scale
        if tick == round(3 / env.dt):
            env.samples.clear()
            origin = env.root_states[:, :2].clone()
            yaw = yaw_from_quat(env.root_states[:, 3:7])
        action = np.concatenate([policy.run(['action'], {'public_obs': row[None]})[0] for row in obs.numpy()])
        obs, _, _, done, _ = env.step(torch.from_numpy(action))
        failures |= done.bool()
        if tick >= round(3 / env.dt):
            positions.append(env.root_states[:, :2].clone())
            gx, gy, gz = env.projected_gravity.unbind(1)
            tilt.append(torch.stack((torch.atan2(-gy, -gz), torch.asin(gx.clamp(-1., 1.))), dim=1))
            twists.append(torch.cat((env.base_lin_vel[:, :2], env.base_ang_vel[:, 2:3]), dim=1))
    displacement = torch.stack(positions) - origin
    heading_error = torch.rad2deg(wrap(yaw_from_quat(env.root_states[:, 3:7]) - yaw))
    angles = np.ptp(np.degrees(torch.stack(tilt).numpy()), axis=0)
    twists = torch.stack(twists).double().numpy()
    velocities = twists.mean(0)
    feet, contacts, torques, power = [torch.stack(values, dim=1).numpy() for values in zip(*env.samples)]
    report = []
    for i, command in enumerate(COMMANDS):
        result = dict(cmd=command, fell=bool(failures[i]))
        if result['fell']:
            result['status'] = 'reset'
        else:
            result['vel'] = velocities[i].round(4).tolist()
            result['roll_pitch_ptp_deg'] = angles[i].tolist()
            result['yaw_rate_rms_error_rad_s'] = float(np.sqrt(np.mean((twists[:, i, 2] - command[2]) ** 2)))
            if command[2] == 0. and any(command[:2]):
                heading = float(yaw[i]) + np.arctan2(command[1], command[0])
                cross = displacement[:, i].numpy() @ [-np.sin(heading), np.cos(heading)]
                result.update(cross_peak_m=float(np.abs(cross).max()), cross_end_m=float(cross[-1]),
                              heading_end_deg=float(heading_error[i]))
            result.update(measure(feet[i], contacts[i], torques[i], power[i], env.physics_dt,
                                  env.cfg.gait.foot_radius_m, env.cfg.rs01_actuator.peak_torque_limit_nm))
        print(json.dumps(result, allow_nan=False), flush=True)
        report.append(result)
    summary = dict(bundle=str(options.bundle), seed=env.cfg.seed, terrain='flat', policy_hz=round(1 / env.dt),
                   sample_hz=round(1 / env.physics_dt), foot_order=['FL', 'FR', 'RL', 'RR'], cases=report)
    options.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
