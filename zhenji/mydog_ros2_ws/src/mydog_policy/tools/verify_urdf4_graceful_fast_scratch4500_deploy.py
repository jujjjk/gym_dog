# Copyright (c) 2026-2027 zh
"""端到端生产代码闭环核验（Scratch 4500 + Real-ID + RS01 反电动势 + 2.0 m/s 专属 V3 + STAND_HOLD 静态零偏标定 + 真 50 Hz 异步节拍 + 安全回零）。"""

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import onnxruntime as ort

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_ROOT.parents[3]
for p in (PKG_ROOT, REPO_ROOT / 'zhenji/jetson_motor_service', REPO_ROOT / 'mujoko/urdf4_amp', REPO_ROOT / 'tools/urdf4_amp'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from mydog_policy.urdf4_lzc2_blind import BlindControl, BlindOnnxPolicy
from mydog_policy.urdf4_lzc2_control import PHASE_POLICY, PHASE_STAND_HOLD, MotionInputs
from mydog_policy.urdf4_lzc2_direction import DirectionCorrectorConfig
from mydog_policy.urdf4_lzc2_motion_config import MotionProfile
from mydog_policy.urdf4_lzc2_return_zero import PHASE_RETURN_DONE
from sim2sim import prepare_scene
from sim2sim_blind import URDF
from eval_real_id_gait import RealIdEvalSim


def _make_hw_packets(sim, profile, extra_gyro_bias=(0.0, 0.0, 0.0)):
    q_pol = sim.d.qpos[sim.qa].astype(np.float32)
    dq_pol = sim.d.qvel[sim.va].astype(np.float32)
    q_mot = profile.zero + profile.sign * q_pol
    dq_mot = profile.sign * dq_pol
    values = {str(m): [float(qm), float(dqm)] for m, qm, dqm in zip(profile.motor_ids, q_mot, dq_mot)}
    latest = {
        m: dict(q=float(qm), dq=float(dqm), torque=float(tau), temperature=35.0)
        for m, qm, dqm, tau in zip(profile.motor_ids, q_mot, dq_mot, sim.applied)
    }
    gyro_raw = (
        sim.gyro.astype(np.float64)
        + profile.gyro_bias.astype(np.float64)
        + np.asarray(extra_gyro_bias, dtype=np.float64)
    ).tolist()
    quat_wxyz = sim.d.qpos[3:7].astype(np.float64).tolist()
    observed = dict(values=values, imu=dict(values=dict(gyro=gyro_raw, quat=quat_wxyz)))
    return observed, latest


def _make_real_id_sim(bundle_dir: Path, tmp_dir: Path):
    contract = json.loads((bundle_dir / 'model_contract.json').read_text(encoding='utf-8'))
    init = contract['training_settings']['init_state']
    x, y, z, w = init['rot']
    contract.update(
        urdf=str(URDF),
        initial_root=init['pos'] + [w, x, y, z],
        physics_dt_s=contract['actuator']['control_dt_s'] / contract['control']['decimation'],
    )
    scene_dir = tmp_dir / 'scene'
    scene_dir.mkdir(parents=True, exist_ok=True)
    (scene_dir / 'contract.json').write_text(json.dumps(contract, indent=2) + '\n', encoding='utf-8')
    prepare_scene(scene_dir)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    actor = ort.InferenceSession((bundle_dir / 'student.onnx').read_bytes(), opts, providers=['CPUExecutionProvider'])
    sim = RealIdEvalSim(scene_dir, actor, v3_cfg=None)
    sim.setup_env('real_id', seed=1)
    return sim


def _apply_control_step(sim, profile, control, obs_hw, lat_hw, extra_gyro_bias=(0.0, 0.0, 0.0), wait_async=True):
    motor_targets = control.propose(obs_hw, lat_hw)
    kp, kd = control.current_gains(profile.kp, profile.kd)
    q_mot_t = np.array([motor_targets[m] for m in profile.motor_ids], dtype=np.float32)
    sim.kp[:] = float(kp)
    sim.kd[:] = float(kd) * 0.72
    sim.target[:] = (q_mot_t - profile.zero) * profile.sign
    sim._sub_xyz, sim._sub_contact, sim._sub_loads, sim._sub_feet_body = [], [], [], []
    tau = sim._step_physics(None)
    control.confirm()
    if control.needs_confirmed_observation():
        obs_post, lat_post = _make_hw_packets(sim, profile, extra_gyro_bias=extra_gyro_bias)
        control.observe_confirmed(obs_post, lat_post)
        if wait_async and control._inference_future is not None:
            control._inference_future.result(timeout=5.0)
    return tau


def run_sync_direction_check(bundle_dir: Path, profile_path: Path, enable_dc: bool):
    policy = BlindOnnxPolicy(bundle_dir)
    raw_prof = json.loads(profile_path.read_text(encoding='utf-8'))
    raw_prof['policy'].setdefault('stand_up', {})['enabled'] = False
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        sync_prof = tmp_p / 'profile_sync.json'
        sync_prof.write_text(json.dumps(raw_prof), encoding='utf-8')
        profile = MotionProfile(sync_prof, 'blind', policy.contract)
        dc_cfg = profile.direction_corrector if enable_dc else DirectionCorrectorConfig(enabled=False)
        inputs = MotionInputs()
        control = BlindControl(profile, inputs, policy, direction_corrector=dc_cfg)
        try:
            sim = _make_real_id_sim(bundle_dir, tmp_p)
            inputs.command_received([0.0, 0.0, 0.0])
            obs0, lat0 = _make_hw_packets(sim, profile)
            control.prime(obs0, lat0)

            fwd_sched = [
                (0.20, 0.0, 0.0, 125),
                (0.80, 0.0, 0.0, 125),
                (1.50, 0.0, 0.0, 125),
                (2.00, 0.0, 0.0, 150),
                (1.00, 0.0, 0.0, 125),
                (0.30, 0.0, 0.0, 100),
            ]
            origin_xy = sim.d.qpos[:2].copy()
            yaw0 = float(sim.yaw())
            c0, s0 = np.cos(yaw0), np.sin(yaw0)
            R0 = np.array([[c0, s0], [-s0, c0]])
            max_fwd_lat = 0.0
            vx_200 = []
            for vx, vy, wz, ticks in fwd_sched:
                for k in range(ticks):
                    inputs.command_received([vx, vy, wz])
                    obs, lat = _make_hw_packets(sim, profile)
                    _apply_control_step(sim, profile, control, obs, lat, wait_async=False)
                    assert float(sim.d.qpos[2]) >= 0.14 and sim.gravity[2] <= -0.55, f'Fell during fwd @ {vx}!'
                    rel = R0 @ (sim.d.qpos[:2] - origin_xy)
                    max_fwd_lat = max(max_fwd_lat, abs(float(rel[1])) * 100.0)
                    if vx == 2.00 and k >= 40:
                        vx_200.append(float(sim.velocity[0]))
            fwd_dist = float((R0 @ (sim.d.qpos[:2] - origin_xy))[0])
            fwd_hd = float(np.degrees(np.arctan2(np.sin(sim.yaw() - yaw0), np.cos(sim.yaw() - yaw0))))

            lat_drifts = {}
            for tag, vy in [('left_040', 0.40), ('right_040', -0.40)]:
                sim.setup_env('real_id', seed=1)
                inputs.command_received([0.0, 0.0, 0.0])
                obs0, lat0 = _make_hw_packets(sim, profile)
                control.prime(obs0, lat0)
                ox, oy = sim.d.qpos[:2].copy()
                yw = float(sim.yaw())
                c, s = np.cos(yw), np.sin(yw)
                R = np.array([[c, s], [-s, c]])
                max_dx = 0.0
                vys = []
                for t in range(200):
                    inputs.command_received([0.0, vy, 0.0])
                    obs, lat = _make_hw_packets(sim, profile)
                    _apply_control_step(sim, profile, control, obs, lat, wait_async=False)
                    assert float(sim.d.qpos[2]) >= 0.14 and sim.gravity[2] <= -0.55, f'Fell during {tag}!'
                    rel = R @ (sim.d.qpos[:2] - np.array([ox, oy]))
                    max_dx = max(max_dx, abs(float(rel[0])) * 100.0)
                    if t >= 40:
                        vys.append(float(sim.velocity[1]))
                lat_drifts[tag] = (round(max_dx, 2), round(float(np.mean(vys)), 3))

            return dict(
                enable_dc=enable_dc,
                fwd15_dist_m=round(fwd_dist, 2),
                fwd15_vx200_mean=round(float(np.mean(vx_200)), 3),
                fwd15_max_lat_cm=round(max_fwd_lat, 2),
                fwd15_heading_deg=round(fwd_hd, 2),
                left_040_drift_cm_vy=lat_drifts['left_040'],
                right_040_drift_cm_vy=lat_drifts['right_040'],
            )
        finally:
            control.close()


def run_full_lifecycle_with_bias_cal(bundle_dir: Path, profile_path: Path, injected_gz_bias: float = 0.011):
    """注入未知 +0.011 rad/s 陀螺仪 Z 零偏，验证自主起立 -> STAND_HOLD 零偏标定 -> 1.50 m/s 行走 -> 安全回零。"""
    policy = BlindOnnxPolicy(bundle_dir)
    profile = MotionProfile(profile_path, 'blind', policy.contract)
    assert profile.stand_up_enabled, 'Production profile must enable autonomous stand-up'
    inputs = MotionInputs()
    control = BlindControl(profile, inputs, policy, direction_corrector=profile.direction_corrector)
    assert control._inference_proc is not None, 'Must run BlindOnnxPolicy in isolated OS subprocess'
    extra_bias = (0.0, 0.0, injected_gz_bias)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            sim = _make_real_id_sim(bundle_dir, Path(tmp))
            lying_q = np.array([0.0, 0.35, 0.85, 0.0, -0.35, -0.85, 0.0, 0.35, 0.85, 0.0, -0.35, -0.85], dtype=np.float32)
            sim.d.qpos[:3] = [0.0, 0.0, 0.12]
            sim.d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            sim.d.qpos[sim.qa] = lying_q
            sim.d.qvel[:] = 0.0
            sim.kp[:] = 0.0
            sim.kd[:] = 0.2
            sim.target[:] = lying_q
            sim._sub_xyz, sim._sub_contact, sim._sub_loads, sim._sub_feet_body = [], [], [], []
            for _ in range(25):
                sim._step_physics(None)

            inputs.command_received([0.0, 0.0, 0.0])
            obs0, lat0 = _make_hw_packets(sim, profile, extra_gyro_bias=extra_bias)
            control.prime(obs0, lat0)

            phases_seen = []
            hold_ticks = 0
            for _ in range(500):
                inputs.command_received([0.0, 0.0, 0.0])
                obs, lat = _make_hw_packets(sim, profile, extra_gyro_bias=extra_bias)
                _apply_control_step(sim, profile, control, obs, lat, extra_gyro_bias=extra_bias, wait_async=True)
                if not phases_seen or phases_seen[-1] != control.phase:
                    phases_seen.append(control.phase)
                if control.phase == PHASE_STAND_HOLD:
                    hold_ticks += 1
                    if hold_ticks >= 35:
                        break
            assert control.phase == PHASE_STAND_HOLD
            stand_h = float(sim.d.qpos[2])

            inputs.request_policy_start()
            walk_yaw0 = float(sim.yaw())
            walk_xy0 = sim.d.qpos[:2].copy()
            c0, s0 = np.cos(walk_yaw0), np.sin(walk_yaw0)
            R0 = np.array([[c0, s0], [-s0, c0]])
            max_walk_tau = 0.0
            max_walk_dq = 0.0
            max_walk_lat_cm = 0.0
            vx_150 = []
            # 0.4s stand -> 1.2s ramp -> 3.0s @ 1.50 m/s -> 0.8s decel -> 0.6s settle
            for t in range(300):
                if t < 20:
                    cmd_vx = 0.0
                elif t < 80:
                    cmd_vx = 1.50 * (t - 20) / 60.0
                elif t < 230:
                    cmd_vx = 1.50
                elif t < 270:
                    cmd_vx = 1.50 * (270 - t) / 40.0
                else:
                    cmd_vx = 0.0
                inputs.command_received([cmd_vx, 0.0, 0.0])
                obs, lat = _make_hw_packets(sim, profile, extra_gyro_bias=extra_bias)
                tau = _apply_control_step(sim, profile, control, obs, lat, extra_gyro_bias=extra_bias, wait_async=True)
                max_walk_tau = max(max_walk_tau, float(np.max(np.abs(tau[:, 1, :]))))
                max_walk_dq = max(max_walk_dq, float(np.max(np.abs(sim.d.qvel[sim.va]))))
                if not phases_seen or phases_seen[-1] != control.phase:
                    phases_seen.append(control.phase)
                assert float(sim.d.qpos[2]) >= 0.14 and sim.gravity[2] <= -0.55, 'Fell during async high-speed walk!'
                rel = R0 @ (sim.d.qpos[:2] - walk_xy0)
                max_walk_lat_cm = max(max_walk_lat_cm, abs(float(rel[1])) * 100.0)
                if 110 <= t < 230:
                    vx_150.append(float(sim.velocity[0]))
            assert control.phase == PHASE_POLICY
            walk_hd = float(np.degrees(np.arctan2(np.sin(sim.yaw() - walk_yaw0), np.cos(sim.yaw() - walk_yaw0))))

            inputs.request_return_to_zero()
            for _ in range(600):
                inputs.command_received([0.0, 0.0, 0.0])
                obs, lat = _make_hw_packets(sim, profile, extra_gyro_bias=extra_bias)
                _apply_control_step(sim, profile, control, obs, lat, extra_gyro_bias=extra_bias, wait_async=True)
                if not phases_seen or phases_seen[-1] != control.phase:
                    phases_seen.append(control.phase)
                if control.phase == PHASE_RETURN_DONE:
                    break
            assert control.phase == PHASE_RETURN_DONE
            return dict(
                phases=phases_seen,
                injected_gz_bias=injected_gz_bias,
                calibrated_gz_bias=round(float(control.calibrated_gyro_z_bias), 5),
                bias_err=round(abs(float(control.calibrated_gyro_z_bias) - injected_gz_bias), 5),
                stand_h_m=round(stand_h, 3),
                walk_vx150_mean=round(float(np.mean(vx_150)), 3),
                walk_lat_cm=round(max_walk_lat_cm, 2),
                walk_heading_deg=round(walk_hd, 2),
                max_walk_tau_nm=round(max_walk_tau, 2),
                max_walk_dq_rad_s=round(max_walk_dq, 2),
                end_max_q_rad=round(float(np.max(np.abs(sim.d.qpos[sim.qa]))), 4),
                end_h_m=round(float(sim.d.qpos[2]), 3),
            )
    finally:
        control.close()


def run_realtime_50hz_pacing_check(bundle_dir: Path, profile_path: Path, n_ticks: int = 150):
    """真 50 Hz (20 ms) 实时节拍非阻塞异步压力测试（1.20 m/s 行走）。"""
    policy = BlindOnnxPolicy(bundle_dir)
    profile = MotionProfile(profile_path, 'blind', policy.contract)
    inputs = MotionInputs()
    control = BlindControl(profile, inputs, policy, direction_corrector=profile.direction_corrector)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            sim = _make_real_id_sim(bundle_dir, Path(tmp))
            inputs.command_received([0.0, 0.0, 0.0])
            obs0, lat0 = _make_hw_packets(sim, profile)
            control.prime(obs0, lat0)
            control.phase = PHASE_STAND_HOLD
            control.hold_steps = control.hold_required_steps
            inputs.request_policy_start()
            _apply_control_step(sim, profile, control, obs0, lat0, wait_async=False)
            assert control.phase == PHASE_POLICY

            next_t = time.monotonic()
            for _ in range(5):
                next_t += 0.02
                inputs.command_received([0.40, 0.0, 0.0])
                obs, lat = _make_hw_packets(sim, profile)
                _apply_control_step(sim, profile, control, obs, lat, wait_async=False)
                rem = next_t - time.monotonic()
                if rem > 0:
                    time.sleep(rem)

            propose_ms = []
            delayed_ticks = 0
            max_hold_streak = 0
            for k in range(n_ticks):
                next_t += 0.02
                cmd_vx = min(1.20, 0.40 + 0.80 * (k / 40.0))
                inputs.command_received([cmd_vx, 0.0, 0.0])
                obs, lat = _make_hw_packets(sim, profile)
                t0 = time.perf_counter()
                motor_targets = control.propose(obs, lat)
                t1 = time.perf_counter()
                propose_ms.append((t1 - t0) * 1000.0)
                kp, kd = control.current_gains(profile.kp, profile.kd)
                q_mot_t = np.array([motor_targets[m] for m in profile.motor_ids], dtype=np.float32)
                sim.kp[:] = float(kp)
                sim.kd[:] = float(kd) * 0.72
                sim.target[:] = (q_mot_t - profile.zero) * profile.sign
                sim._sub_xyz, sim._sub_contact, sim._sub_loads, sim._sub_feet_body = [], [], [], []
                sim._step_physics(None)
                control.confirm()
                if control._inference_hold_steps > 0:
                    delayed_ticks += 1
                    max_hold_streak = max(max_hold_streak, control._inference_hold_steps)
                if control.needs_confirmed_observation():
                    obs_post, lat_post = _make_hw_packets(sim, profile)
                    control.observe_confirmed(obs_post, lat_post)
                assert float(sim.d.qpos[2]) >= 0.14 and sim.gravity[2] <= -0.55, 'Fell during 50Hz real-time test!'
                rem = next_t - time.monotonic()
                if rem > 0:
                    time.sleep(rem)

            dummy_obs = np.zeros((1, 900), dtype=np.float32)
            rtt_ms = []
            for _ in range(100):
                ta = time.perf_counter()
                fut = control._inference_proc.submit_infer(dummy_obs)
                fut.result(timeout=1.0)
                tb = time.perf_counter()
                rtt_ms.append((tb - ta) * 1000.0)

            return dict(
                ticks=n_ticks,
                delayed_ticks=delayed_ticks,
                max_hold_streak=max_hold_streak,
                propose_p50_ms=round(float(np.percentile(propose_ms, 50)), 3),
                propose_p99_ms=round(float(np.percentile(propose_ms, 99)), 3),
                subproc_rtt_p50_ms=round(float(np.percentile(rtt_ms, 50)), 3),
                subproc_rtt_p95_ms=round(float(np.percentile(rtt_ms, 95)), 3),
                subproc_rtt_p99_ms=round(float(np.percentile(rtt_ms, 99)), 3),
                subproc_rtt_max_ms=round(float(np.max(rtt_ms)), 3),
                end_vx_m_s=round(float(sim.velocity[0]), 3),
            )
    finally:
        control.close()


def main():
    parser = argparse.ArgumentParser()
    default_bundle = PKG_ROOT / 'resource/urdf4_graceful_fast_scratch4500'
    parser.add_argument('--bundle', type=Path, default=default_bundle)
    parser.add_argument('--profile', type=Path, default=default_bundle / 'motion_profile.real_rs01.json')
    parser.add_argument('--full-profile', type=Path, default=default_bundle / 'motion_profile.real_rs01_full.json')
    args = parser.parse_args()

    print('=== 1. Sync Production Closed-Loop (Bare vs Recalibrated Scratch4500 V3, up to 2.0 m/s) ===')
    bare = run_sync_direction_check(args.bundle, args.full_profile, enable_dc=False)
    print('  BARE  :', json.dumps(bare))
    with_v3 = run_sync_direction_check(args.bundle, args.full_profile, enable_dc=True)
    print('  NEW_V3:', json.dumps(with_v3))
    assert with_v3['fwd15_vx200_mean'] >= 1.85, f'2.0 m/s tracking too low: {with_v3}'
    assert with_v3['fwd15_max_lat_cm'] <= 12.0, f'15m high-speed lat drift too high: {with_v3}'
    assert abs(with_v3['fwd15_heading_deg']) <= 1.5, f'Heading drift too high: {with_v3}'
    assert with_v3['left_040_drift_cm_vy'][0] <= 3.5 and with_v3['right_040_drift_cm_vy'][0] <= 3.5

    print('=== 2. Full Lifecycle + Unknown +0.011 rad/s Gyro-Z Bias Auto-Calibration (up to 1.50 m/s) ===')
    life = run_full_lifecycle_with_bias_cal(args.bundle, args.profile, injected_gz_bias=0.011)
    print('  LIFECYCLE:', json.dumps(life))
    assert life['bias_err'] <= 0.0015, f'Gyro-Z bias calibration error too high: {life}'
    assert abs(life['walk_heading_deg']) <= 1.5, f'Heading drifted under bias: {life}'
    assert life['walk_vx150_mean'] >= 1.35, f'Async high-speed walk velocity too low: {life}'
    assert life['max_walk_dq_rad_s'] < 25.0, f'Peak joint speed too close to limit: {life}'
    assert life['end_max_q_rad'] <= 0.05, f'Return-to-zero did not converge: {life}'

    print('=== 3. True 50 Hz Wall-Clock Non-Blocking Async Real-Time Pacing (1.20 m/s) ===')
    rt = run_realtime_50hz_pacing_check(args.bundle, args.profile, n_ticks=150)
    print('  REALTIME_50HZ:', json.dumps(rt))
    assert rt['delayed_ticks'] == 0, f'Async delayed ticks observed at 50 Hz: {rt}'
    assert rt['subproc_rtt_p99_ms'] < 10.0, f'Subprocess RTT P99 too high: {rt}'
    assert rt['end_vx_m_s'] >= 1.05, f'Robot did not track 1.2 m/s during 50 Hz test: {rt}'
    print('ALL SCRATCH4500 DEPLOYMENT, BIAS-CAL & 50HZ REAL-TIME CHECKS PASSED!')


if __name__ == '__main__':
    main()
