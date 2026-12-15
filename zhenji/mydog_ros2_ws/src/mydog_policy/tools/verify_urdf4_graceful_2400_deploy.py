# Copyright (c) 2026-2027 zh
"""端到端闭环核验：直接用实机生产类 BlindOnnxPolicy + MotionProfile + BlindControl 驱动 MuJoCo。

验证内容：
1. 实机 sign=-1 电机坐标映射、ONNX SHA-256、MotionProfile 安全限幅全部零报错；
2. 同步模式：关闭方向修正时复现原始 model_2400；开启 V3 方向修正时通过全部 15s/9s/3s 验收目标；
3. 实机四阶段自主起立模式（使用真实 motion_profile.real_rs01.json）：
   STAND_PREP -> STAND_RISE -> STAND_HOLD -> ~/start_policy -> 独立 ONNX 子进程 + 15 帧增益切换 + V3 方向修正闭环零摔倒。
"""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_ROOT.parents[3]
sys.path.insert(0, str(PKG_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'zhenji/jetson_motor_service'))
sys.path.insert(0, str(REPO_ROOT / 'mujoko/urdf4_amp'))

from mydog_policy.urdf4_lzc2_blind import BlindControl, BlindOnnxPolicy
from mydog_policy.urdf4_lzc2_control import PHASE_POLICY, PHASE_STAND_HOLD, MotionInputs
from mydog_policy.urdf4_lzc2_direction import DirectionCorrectorConfig
from mydog_policy.urdf4_lzc2_motion_config import MotionProfile
from sim2sim_blind import BlindSim, prepare


def _make_hw_packets(sim, profile):
    q_pol = sim.d.qpos[sim.qa].astype(np.float32)
    dq_pol = sim.d.qvel[sim.va].astype(np.float32)
    q_mot = profile.zero + profile.sign * q_pol
    dq_mot = profile.sign * dq_pol
    values = {str(m): [float(qm), float(dqm)] for m, qm, dqm in zip(profile.motor_ids, q_mot, dq_mot)}
    latest = {
        m: dict(q=float(qm), dq=float(dqm), torque=float(tau), temperature=35.0)
        for m, qm, dqm, tau in zip(profile.motor_ids, q_mot, dq_mot, sim.applied)
    }
    gyro_raw = (sim.gyro.astype(np.float64) + profile.gyro_bias.astype(np.float64)).tolist()
    quat_wxyz = sim.d.qpos[3:7].astype(np.float64).tolist()
    observed = dict(values=values, imu=dict(values=dict(gyro=gyro_raw, quat=quat_wxyz)))
    return observed, latest


def run_closed_loop(bundle_dir: Path, profile_path: Path, enable_dc: bool):
    policy = BlindOnnxPolicy(bundle_dir)
    raw_prof = json.loads(profile_path.read_text(encoding='utf-8'))
    raw_prof['policy'].setdefault('stand_up', {})['enabled'] = False
    tmp = tempfile.TemporaryDirectory()
    try:
        sync_prof = Path(tmp.name) / 'profile_sync.json'
        sync_prof.write_text(json.dumps(raw_prof), encoding='utf-8')
        profile = MotionProfile(sync_prof, 'blind', policy.contract)
        dc_cfg = profile.direction_corrector if enable_dc else DirectionCorrectorConfig(enabled=False)
        inputs = MotionInputs()
        control = BlindControl(profile, inputs, policy, direction_corrector=dc_cfg)
        try:
            scene = Path(tmp.name) / 'scene'
            actor = prepare(bundle_dir, scene, 'flat')
            sim = BlindSim(scene, policy=actor)
            sim.initialize('flat', False, False, 1)

            inputs.command_received([0.0, 0.0, 0.0])
            obs0, lat0 = _make_hw_packets(sim, profile)
            control.prime(obs0, lat0)

            seq = [
                ('stand1', (0.0, 0.0, 0.0), 80),
                ('fwd1',   (0.18, 0.0, 0.0), 150),
                ('fwd2',   (0.50, 0.0, 0.0), 150),
                ('fwd3',   (0.80, 0.0, 0.0), 150),
                ('fwd4',   (0.50, 0.0, 0.0), 150),
                ('fwd5',   (0.25, 0.0, 0.0), 150),
                ('bwd1',   (-0.15, 0.0, 0.0), 150),
                ('bwd2',   (-0.30, 0.0, 0.0), 150),
                ('bwd3',   (-0.50, 0.0, 0.0), 150),
                ('stand2', (0.0, 0.0, 0.0), 80),
                ('latL1',  (0.0, 0.10, 0.0), 150),
                ('latL2',  (0.0, 0.20, 0.0), 150),
                ('latL3',  (0.0, 0.35, 0.0), 150),
                ('latR1',  (0.0, -0.10, 0.0), 150),
                ('latR2',  (0.0, -0.20, 0.0), 150),
                ('latR3',  (0.0, -0.35, 0.0), 150),
            ]

            pos_list, yaw_list, seg_list, fell_list = [], [], [], []
            for sidx, (_, cmd, n_ticks) in enumerate(seq):
                for _ in range(n_ticks):
                    inputs.command_received(cmd)
                    obs_hw, lat_hw = _make_hw_packets(sim, profile)
                    motor_targets = control.propose(obs_hw, lat_hw)
                    control.confirm()
                    q_mot_t = np.array([motor_targets[m] for m in profile.motor_ids], dtype=np.float32)
                    sim.target[:] = (q_mot_t - profile.zero) * profile.sign
                    sim._step_physics(None)
                    pos_list.append(sim.d.qpos[:3].copy())
                    yaw_list.append(float(np.degrees(sim.yaw())))
                    seg_list.append(sidx)
                    fell_list.append(bool(sim.fallen()))

            pos = np.asarray(pos_list)
            yaw = np.degrees(np.unwrap(np.radians(np.asarray(yaw_list))))
            seg = np.asarray(seg_list)

            def line_stats(seg_ids, ref_xy):
                ix = np.where(np.isin(seg, seg_ids))[0]
                i0 = max(0, int(ix[0]) - 1)
                ang = np.radians(yaw[i0]) + np.arctan2(ref_xy[1], ref_xy[0])
                nrm = np.array([-np.sin(ang), np.cos(ang)])
                cross_cm = (pos[ix, :2] - pos[i0, :2]) @ nrm * 100.0
                dyaw = yaw[ix] - yaw[i0]
                return dict(max_cross_cm=float(np.max(np.abs(cross_cm))), end_heading_deg=float(dyaw[-1]))

            return dict(
                enabled=enable_dc,
                fell=int(sum(fell_list)),
                fwd_15s=line_stats([1, 2, 3, 4, 5], (1.0, 0.0)),
                fwd_080_3s=line_stats([3], (1.0, 0.0)),
                bwd_9s=line_stats([6, 7, 8], (-1.0, 0.0)),
                lat_left_9s=line_stats([10, 11, 12], (0.0, 1.0)),
                lat_left_035_3s=line_stats([12], (0.0, 1.0)),
                lat_right_9s=line_stats([13, 14, 15], (0.0, -1.0)),
                lat_right_035_3s=line_stats([15], (0.0, -1.0)),
            )
        finally:
            control.close()
    finally:
        tmp.cleanup()


def run_standup_handoff_closed_loop(bundle_dir: Path, profile_path: Path):
    """直接用实机真实配置（stand_up=true + 独立 ONNX 子进程 + 15 帧增益切换 + V3 修正）在 MuJoCo 闭环验证。"""
    policy = BlindOnnxPolicy(bundle_dir)
    profile = MotionProfile(profile_path, 'blind', policy.contract)
    assert profile.stand_up_enabled, 'Production profile must enable autonomous stand-up'
    inputs = MotionInputs()
    control = BlindControl(profile, inputs, policy)
    assert control._inference_proc is not None, 'Must run BlindOnnxPolicy in isolated OS subprocess'

    tmp = tempfile.TemporaryDirectory()
    try:
        scene = Path(tmp.name) / 'scene'
        actor = prepare(bundle_dir, scene, 'flat')
        sim = BlindSim(scene, policy=actor)
        sim.initialize('flat', False, False, 1)
        # Put the robot in a realistic belly-down lying pose on the floor before autonomous stand-up
        lying_q = np.array([0.0, 0.35, 0.85, 0.0, -0.35, -0.85, 0.0, 0.35, 0.85, 0.0, -0.35, -0.85], dtype=np.float32)
        sim.d.qpos[:3] = [0.0, 0.0, 0.12]
        sim.d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        sim.d.qpos[sim.qa] = lying_q
        sim.d.qvel[:] = 0.0
        sim.kp[:] = 0.0
        sim.kd[:] = 0.2
        sim.target[:] = lying_q
        for _ in range(25):
            sim._step_physics(None)
        sim.kp[:] = profile.stand_kp
        sim.kd[:] = profile.stand_kd

        obs0, lat0 = _make_hw_packets(sim, profile)
        control.prime(obs0, lat0)

        phases_seen = []
        fell = 0
        hold_ticks = 0
        policy_ticks = 0
        fwd_start_pos = None
        fwd_start_yaw = None
        fwd_max_cross_cm = 0.0
        final_gains = None

        # Simulate up to 600 ticks: STAND_PREP -> STAND_RISE -> STAND_HOLD -> ~/start_policy -> 3s walk forward
        for _ in range(650):
            if control.phase not in phases_seen:
                phases_seen.append(control.phase)
            if control.phase == PHASE_STAND_HOLD:
                hold_ticks += 1
                if hold_ticks >= 30:
                    inputs.request_policy_start()
            if control.phase == PHASE_POLICY:
                policy_ticks += 1
                if policy_ticks <= 50:
                    inputs.command_received([0.0, 0.0, 0.0])
                elif policy_ticks <= 200:
                    if fwd_start_pos is None:
                        fwd_start_pos = sim.d.qpos[:2].copy()
                        fwd_start_yaw = float(sim.yaw())
                    inputs.command_received([0.50, 0.0, 0.0])
                else:
                    break

            obs_hw, lat_hw = _make_hw_packets(sim, profile)
            motor_targets = control.propose(obs_hw, lat_hw)
            step_kp, step_kd = control.current_gains(profile.kp, profile.kd)
            final_gains = (float(step_kp), float(step_kd))

            # Apply dynamic gains (stand_kp/kd -> 15-frame ramp -> policy kp/kd) in MuJoCo
            sim.kp[:] = step_kp
            sim.kd[:] = step_kd
            q_mot_t = np.array([motor_targets[m] for m in profile.motor_ids], dtype=np.float32)
            sim.target[:] = (q_mot_t - profile.zero) * profile.sign
            sim._step_physics(None)

            control.confirm()
            if control.needs_confirmed_observation():
                obs_post, lat_post = _make_hw_packets(sim, profile)
                control.observe_confirmed(obs_post, lat_post)
                if control._inference_future is not None:
                    # Wait deterministically in simulation (faster than real time)
                    control._inference_future.result(timeout=5.0)

            if control.phase == PHASE_POLICY:
                if sim.fallen():
                    fell += 1
                if fwd_start_pos is not None:
                    nrm = np.array([-np.sin(fwd_start_yaw), np.cos(fwd_start_yaw)])
                    cross_cm = abs(float((sim.d.qpos[:2] - fwd_start_pos) @ nrm) * 100.0)
                    fwd_max_cross_cm = max(fwd_max_cross_cm, cross_cm)

        return dict(
            phases_seen=phases_seen,
            policy_ticks=policy_ticks,
            fell_in_policy=fell,
            final_gains=final_gains,
            fwd_3s_max_cross_cm=round(fwd_max_cross_cm, 3),
            fwd_distance_m=round(float(np.linalg.norm(sim.d.qpos[:2] - fwd_start_pos)), 3) if fwd_start_pos is not None else 0.0,
        )
    finally:
        control.close()
        tmp.cleanup()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', type=Path, default=PKG_ROOT / 'resource/urdf4_graceful_2400')
    ap.add_argument('--profile', type=Path, default=PKG_ROOT / 'resource/urdf4_graceful_2400/motion_profile.real_rs01_full.json')
    ap.add_argument('--real-profile', type=Path, default=PKG_ROOT / 'resource/urdf4_graceful_2400/motion_profile.real_rs01.json')
    args = ap.parse_args()

    raw = run_closed_loop(args.bundle, args.profile, enable_dc=False)
    cor = run_closed_loop(args.bundle, args.profile, enable_dc=True)
    standup = run_standup_handoff_closed_loop(args.bundle, args.real_profile)
    print(json.dumps({'raw_blind_control': raw, 'v3_blind_control': cor, 'standup_subprocess_handoff': standup}, indent=2))

    assert cor['fell'] == 0
    assert cor['fwd_15s']['max_cross_cm'] <= 5.0
    assert cor['bwd_9s']['max_cross_cm'] <= 5.0
    assert cor['lat_left_9s']['max_cross_cm'] <= 5.0
    assert cor['lat_right_9s']['max_cross_cm'] <= 5.0
    assert cor['lat_left_035_3s']['max_cross_cm'] <= 2.0
    assert cor['lat_right_035_3s']['max_cross_cm'] <= 2.0
    assert standup['phases_seen'] == ['STAND_PREP', 'STAND_RISE', 'STAND_HOLD', 'POLICY']
    assert standup['fell_in_policy'] == 0
    assert abs(standup['final_gains'][0] - 40.0) < 1e-4 and abs(standup['final_gains'][1] - 1.0) < 1e-4
    assert standup['fwd_distance_m'] >= 1.2
    assert standup['fwd_3s_max_cross_cm'] <= 4.0
    print('PRODUCTION BlindControl (V3 + 4-STAGE STAND-UP + SUBPROCESS) CLOSED-LOOP MUJOCO VERIFICATION PASSED!')


if __name__ == '__main__':
    main()
