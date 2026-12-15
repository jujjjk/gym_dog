# Copyright (c) 2026-2027 zh
"""连续轨迹双仿真（Gym / MuJoCo）方向与步态保持评测脚本。

用法：
    python tools/urdf4_amp/eval_continuous_direction.py --engine mj  --bundle <bundle> --out <dir> [--config <json>] [--disable] [--stress]
    python tools/urdf4_amp/eval_continuous_direction.py --engine gym --bundle <bundle> --out <dir> [--config <json>] [--disable] [--stress]
"""

import argparse
import json
from pathlib import Path
import sys
import tempfile

# Import isaacgym FIRST if --engine gym!
if '--engine' in sys.argv:
    idx = sys.argv.index('--engine')
    if idx + 1 < len(sys.argv) and sys.argv[idx + 1] == 'gym':
        import isaacgym  # noqa: F401

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'unitree_rl_gym'))
sys.path.insert(0, str(ROOT / 'rsl_rl'))
sys.path.insert(0, str(ROOT / 'mujoko/urdf4_amp'))

from legged_gym.algorithms.urdf4_direction_corrector import DirectionCorrector, DirectionCorrectorConfig


def _make_runner(engine: str, bundle: Path, disturbed: bool = False, seed: int = 1):
    contract = json.loads((bundle / 'model_contract.json').read_text())
    radius = float(contract['training_settings']['gait']['foot_radius_m'])
    if engine == 'mj':
        from sim2sim_blind import BlindSim, prepare
        tmp = tempfile.TemporaryDirectory()
        path = Path(tmp.name) / 'scene'
        actor = prepare(bundle, path, 'flat')
        sim = BlindSim(path, policy=actor)
        for _ in range(2):
            sim.initialize('flat', disturbed, disturbed, seed)

        def tick(cmd_in):
            sim.command[:] = cmd_in
            sim.advance()
            gyro_meas = (sim.gyro + sim.gyro_bias).astype(np.float64)
            grav_meas = sim.gravity.astype(np.float64).copy()
            if disturbed:
                gyro_meas += sim.rng.normal(0., sim.imu['gyro_noise_std_rad_s'], 3)
                grav_meas += sim.rng.normal(0., sim.imu['gravity_noise_std'], 3)
            q = sim.d.qpos[[4, 5, 6, 3]]
            return dict(
                pos=sim.d.qpos[:3].copy(),
                quat=q.copy(),
                vel=sim.velocity[:2].copy(),
                gyro_meas=gyro_meas,
                grav_meas=grav_meas,
                clearance=(sim.d.xpos[sim.feet, 2] - radius) * 1000.0,
                contact=sim.contacts.copy(),
                load=sim.load.copy(),
                done=bool(sim.fallen()),
            )
        def reset_sim():
            for _ in range(2):
                sim.initialize('flat', disturbed, disturbed, seed)
        return tick, reset_sim, tmp
    else:
        import torch
        import onnxruntime as ort
        import legged_gym.envs  # noqa: F401
        from legged_gym.envs.urdf4.blind_config import GracefulCfg, GracefulPPO
        from legged_gym.envs.urdf4.blind_env import BlindRobot, GracefulRobot
        from legged_gym.utils import get_args, task_registry

        saved_argv = sys.argv[:]
        sys.argv = [sys.argv[0], '--sim_device', 'cpu', '--rl_device', 'cpu', '--pipeline', 'cpu']
        a = get_args()
        sys.argv = saved_argv
        a.task = 'urdf4_graceful_eval_cont'
        a.headless = True
        a.num_envs = 1
        cfg = GracefulCfg()
        cfg.seed = seed
        cfg.env.test = True
        cfg.env.episode_length_s = 240.0
        cfg.init_state.low_probability = 0.0
        cfg.terrain.static_friction = cfg.terrain.dynamic_friction = 0.8
        dr = cfg.domain_rand
        dr.randomize_base_mass = dr.randomize_base_com = dr.randomize_link_mass = dr.randomize_armature = dr.randomize_friction = False
        cfg.noise.add_noise = cfg.push.enabled = False

        class FlatRobot(GracefulRobot):
            _get_env_origins = BlindRobot._get_env_origins

        task_registry.register(a.task, FlatRobot, cfg, GracefulPPO())
        e, _ = task_registry.make_env(a.task, args=a, env_cfg=cfg)
        e.render = lambda: None
        ids = [e.foot_legs.index(leg) for leg in contract['foot_order']]
        feet = e.feet_indices[ids]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        actor = ort.InferenceSession(str(bundle / 'student.onnx'), opts, providers=['CPUExecutionProvider'])
        state = {}
        for _ in range(2):
            e.set_command_override(torch.zeros(1, 3))
            state['obs'], _ = e.reset()

        def tick(cmd_in):
            e.set_command_override(torch.tensor([list(cmd_in)], dtype=torch.float32))
            state['obs'][:, 6:9] = e.commands[:, :3] * e.commands_scale
            public = state['obs'].numpy().copy()
            act = actor.run(None, {'public_obs': public})[0]
            state['obs'], _, _, done, _ = e.step(torch.from_numpy(act))
            r = e.root_states[0]
            return dict(
                pos=r[:3].numpy().copy(),
                quat=r[3:7].numpy().copy(),
                vel=e.base_lin_vel[0, :2].numpy().copy(),
                gyro_meas=e.base_ang_vel[0].numpy().astype(np.float64).copy(),
                grav_meas=e.projected_gravity[0].numpy().astype(np.float64).copy(),
                clearance=(e.feet_pos[0, ids, 2].numpy() - radius) * 1000.0,
                contact=e.get_foot_contact_mask()[0, ids].numpy().copy(),
                load=e.contact_forces[0, feet, 2].numpy().copy(),
                done=bool(done[0].item()),
            )
        def reset_sim():
            for _ in range(2):
                e.set_command_override(torch.zeros(1, 3))
                state['obs'], _ = e.reset()
        return tick, reset_sim, None


def _run_sequence(tick, seq_spec, corrector: DirectionCorrector):
    """Run [(cmd, n_ticks), ...], feeding measured 3-axis IMU gyro & gravity into corrector."""
    corrector.reset()
    last_gyro = np.zeros(3, dtype=np.float64)
    last_grav = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    frames = []
    for part, (cmd, n_ticks) in enumerate(seq_spec, 1):
        for _ in range(n_ticks):
            cmd_out = corrector.step(cmd, dt=0.02, gyro_xyz=last_gyro, gravity_xyz=last_grav)
            r = tick(cmd_out)
            last_gyro = r['gyro_meas']
            last_grav = r['grav_meas']
            r['segment'] = part
            r['user_cmd'] = np.asarray(cmd, dtype=np.float64)
            r['eff_cmd'] = cmd_out.copy()
            frames.append(r)
    data = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
    x, y, z, w = data['quat'].T
    roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = np.degrees(np.arcsin((2 * (w * y - z * x)).clip(-1.0, 1.0)))
    yaw = np.degrees(np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))
    data['rpy'] = np.stack((roll, pitch, yaw), axis=1)
    return data


def _continuous_line_stats(data, seg_ids, ref_dir_xy):
    """Compute continuous cross-track drift and heading change across a contiguous group of segments."""
    ix = np.where(np.isin(data['segment'], seg_ids))[0]
    i0 = max(0, int(ix[0]) - 1)
    yaw0 = np.radians(data['rpy'][i0, 2])
    ang = yaw0 + np.arctan2(ref_dir_xy[1], ref_dir_xy[0])
    normal = np.array([-np.sin(ang), np.cos(ang)])
    along = np.array([np.cos(ang), np.sin(ang)])
    dxy = data['pos'][ix, :2] - data['pos'][i0, :2]
    cross_cm = dxy @ normal * 100.0
    along_cm = dxy @ along * 100.0
    dyaw = data['rpy'][ix, 2] - data['rpy'][i0, 2]
    return dict(
        max_cross_cm=float(np.max(np.abs(cross_cm))),
        end_cross_cm=float(cross_cm[-1]),
        travel_cm=float(along_cm[-1]),
        max_heading_deg=float(np.max(np.abs(dyaw))),
        end_heading_deg=float(dyaw[-1]),
    )


def _gait_metrics(data):
    """Evaluate gait quality across moving & standing segments."""
    segs = sorted(set(data['segment'].tolist()))
    peaks_all, bounces, rolls, pitches, syncs, supports, loads = [], [], [], [], [], [], []
    fast_metrics = {}
    stand_rolls, stand_pitches, stand_drifts = [], [], []
    for s in segs:
        ix = np.where(data['segment'] == s)[0]
        c = data['user_cmd'][ix[0]]
        if np.linalg.norm(c) < 1e-4:
            a = ix[-40:]
            stand_rolls.append(float(np.ptp(data['rpy'][a, 0])))
            stand_pitches.append(float(np.ptp(data['rpy'][a, 1])))
            stand_drifts.append(float(np.linalg.norm(data['pos'][a[-1], :2] - data['pos'][a[0], :2]) * 100.0))
            continue
        a = ix[-100:] if len(ix) >= 120 else ix[-min(len(ix), 60):]
        p = data['clearance'][a]
        win = [p[k:k + 30].max(0) for k in range(0, max(1, len(a) - 29), 10)]
        h = np.median(win, axis=0)
        peaks_all.append(h)
        bounces.append(float(np.ptp(data['pos'][a, 2]) * 1000.0))
        rolls.append(float(np.ptp(data['rpy'][a, 0])))
        pitches.append(float(np.ptp(data['rpy'][a, 1])))
        f = data['contact'][a].astype(bool)
        supports.append(float(((f[:, 0] & f[:, 3]) | (f[:, 1] & f[:, 2])).mean()))
        syncs.append(float(((f[:, 0] != f[:, 3]).mean() + (f[:, 1] != f[:, 2]).mean()) / 2.0))
        # Touchdown landing loads
        td = f[1:] & ~f[:-1]
        if td.any():
            loads.append(data['load'][a][1:][td])
        if abs(c[0] - 0.80) < 1e-3 and abs(c[1]) < 1e-3:
            fast_metrics = dict(
                fast_vx=float(data['vel'][a, 0].mean()),
                fast_peak_mm=float(np.mean(h)),
                fast_bounce_mm=bounces[-1],
                fast_roll_deg=rolls[-1],
                fast_pitch_deg=pitches[-1],
            )
    all_loads = np.concatenate(loads) if loads else np.array([0.0])
    peaks_arr = np.asarray(peaks_all)
    return dict(
        fail=int(data['done'].sum()),
        mean_peak_mm=float(peaks_arr.mean()),
        min_peak_mm=float(peaks_arr.min(axis=1).mean()),
        spread_mm=float(np.ptp(peaks_arr, axis=1).mean()),
        bounce_mm=float(np.mean(bounces)),
        roll_ptp_deg=float(np.mean(rolls)),
        pitch_ptp_deg=float(np.mean(pitches)),
        diagonal_support=float(np.mean(supports)),
        pair_sync_err=float(np.mean(syncs)),
        landing_force_p95_n=float(np.percentile(all_loads, 95)),
        stand_roll_ptp_deg=float(np.mean(stand_rolls)) if stand_rolls else 0.0,
        stand_pitch_ptp_deg=float(np.mean(stand_pitches)) if stand_pitches else 0.0,
        stand_drift_cm=float(np.mean(stand_drifts)) if stand_drifts else 0.0,
        **fast_metrics,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', choices=('mj', 'gym'), required=True)
    ap.add_argument('--bundle', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--config', type=Path, default=None)
    ap.add_argument('--disable', action='store_true')
    ap.add_argument('--stress', action='store_true')
    ap.add_argument('--disturbed', action='store_true')
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()

    transitions = lambda: [(0.0, 0.0, 0.0), (0.18, 0.0, 0.0), (0.5, 0.0, 0.0), (0.8, 0.0, 0.0), (0.5, 0.0, 0.0), (0.25, 0.0, 0.0), (-0.15, 0.0, 0.0), (-0.3, 0.0, 0.0), (-0.5, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.2, 0.0), (0.0, 0.35, 0.0), (0.0, -0.1, 0.0), (0.0, -0.2, 0.0), (0.0, -0.35, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.4), (0.0, 0.0, 0.6), (0.0, 0.0, 1.0), (0.0, 0.0, -0.4), (0.0, 0.0, -0.6), (0.0, 0.0, -1.0), (0.0, 0.0, 0.0), (0.15, 0.08, 0.0), (0.15, -0.08, 0.0), (-0.15, 0.08, 0.0), (-0.15, -0.08, 0.0), (0.2, 0.0, 0.3), (0.2, 0.0, -0.3), (0.0, 0.0, 0.0)]
    cfg = DirectionCorrectorConfig.from_json(args.config) if args.config else DirectionCorrectorConfig()
    if args.disable:
        cfg.enabled = False
    corrector = DirectionCorrector(cfg)

    args.out.mkdir(parents=True, exist_ok=True)
    tick, reset_sim, tmp = _make_runner(args.engine, args.bundle, disturbed=args.disturbed, seed=args.seed)
    try:
        seq31 = [(c, 150 if any(c) else 80) for c in transitions()]
        d31 = _run_sequence(tick, seq31, corrector)
        report = dict(
            engine=args.engine,
            enabled=cfg.enabled,
            disturbed=args.disturbed,
            seed=args.seed,
            continuous=dict(
                fwd_15s=_continuous_line_stats(d31, [2, 3, 4, 5, 6], (1.0, 0.0)),
                fwd_080_3s=_continuous_line_stats(d31, [4], (1.0, 0.0)),
                bwd_9s=_continuous_line_stats(d31, [7, 8, 9], (-1.0, 0.0)),
                lat_left_9s=_continuous_line_stats(d31, [11, 12, 13], (0.0, 1.0)),
                lat_left_035_3s=_continuous_line_stats(d31, [13], (0.0, 1.0)),
                lat_right_9s=_continuous_line_stats(d31, [14, 15, 16], (0.0, -1.0)),
                lat_right_035_3s=_continuous_line_stats(d31, [16], (0.0, -1.0)),
                diag_pp=_continuous_line_stats(d31, [25], (0.15, 0.08)),
                diag_pm=_continuous_line_stats(d31, [26], (0.15, -0.08)),
                diag_mp=_continuous_line_stats(d31, [27], (-0.15, 0.08)),
                diag_mm=_continuous_line_stats(d31, [28], (-0.15, -0.08)),
            ),
            gait=_gait_metrics(d31),
        )
        if args.stress:
            reset_sim()
            seq_30f = [((0.0, 0.0, 0.0), 80), ((0.50, 0.0, 0.0), 1500)]
            d30f = _run_sequence(tick, seq_30f, corrector)
            reset_sim()
            seq_sw = [((0.0, 0.0, 0.0), 80)] + [((0.0, 0.25, 0.0), 100), ((0.0, -0.25, 0.0), 100)] * 4
            dsw = _run_sequence(tick, seq_sw, corrector)
            # For L/R switching, measure longitudinal X drift from entry frame!
            ix_sw = np.where(dsw['segment'] >= 2)[0]
            i0_sw = max(0, int(ix_sw[0]) - 1)
            yaw0_sw = np.radians(dsw['rpy'][i0_sw, 2])
            dxy_sw = dsw['pos'][ix_sw, :2] - dsw['pos'][i0_sw, :2]
            x_drift_cm = (dxy_sw[:, 0] * np.cos(yaw0_sw) + dxy_sw[:, 1] * np.sin(yaw0_sw)) * 100.0
            dyaw_sw = dsw['rpy'][ix_sw, 2] - dsw['rpy'][i0_sw, 2]
            report['stress'] = dict(
                fwd_30s_050=_continuous_line_stats(d30f, [2], (1.0, 0.0)),
                fwd_30s_fail=int(d30f['done'].sum()),
                lr_switch_16s=dict(
                    max_long_drift_cm=float(np.max(np.abs(x_drift_cm))),
                    end_long_drift_cm=float(x_drift_cm[-1]),
                    max_heading_deg=float(np.max(np.abs(dyaw_sw))),
                    fail=int(dsw['done'].sum()),
                ),
            )
    finally:
        if tmp is not None:
            tmp.cleanup()

    tag = 'raw' if args.disable else 'corrected'
    if args.disturbed:
        tag += f'_dist_s{args.seed}'
    out_file = args.out / f'{args.engine}_{tag}.json'
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(f"Saved {out_file}")


if __name__ == '__main__':
    main()
