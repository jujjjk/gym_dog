# Copyright (c) 2026-2027 zh
"""
内容：
    Run9 真实窄楼梯验收。分别测试裸策略和纯 IMU 航向保持，足心或机身越界即失败。

用法：
    python tools/urdf4_amp/eval_run9_stairs.py logs/run8_selection_20261223/mirror_5500 --output /tmp/run9.json
    python tools/urdf4_amp/eval_run9_stairs.py logs/run8_selection_20261223/mirror_5500 --routes both --starts .8 --speeds .4 --output /tmp/run9_pair.json
"""

import argparse
from itertools import product
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

from eval_rough_slope_mujoco import ROOT, _ground_z_for_scenario, _make_sim_for_scenario, prepare_eval_scene

sys.path.insert(0, str(ROOT / 'zhenji/mydog_ros2_ws/src/mydog_policy/mydog_policy'))
from urdf4_lzc2_direction import DirectionCorrector, DirectionCorrectorConfig


def scenario_for(args, route, start):
    # 单独下楼从平台中点出发。单独上楼在顶层平台留出充分的恢复距离。
    landing = {'up': 3., 'down': 2 * start, 'both': args.landing}[route]
    return dict(name='run9', kind='box_stairs', x_start=start, n_up=args.steps, step_h=args.height,
                tread=args.tread, mu=args.friction, landing_m=landing, start_on_landing=route == 'down')


def trial(args, route, start, speed, mode, scene, actor, tmp):
    sc = scenario_for(args, route, start)
    half = args.width / 2
    sim = _make_sim_for_scenario(scene, actor, sc, tmp, half_width=half)
    if mode == 'hold':
        zeros = (0.,) * len(DirectionCorrectorConfig.vx_knots)
        sim.v3 = DirectionCorrector(DirectionCorrectorConfig(dvy_from_vx=zeros, dwz_from_vx=zeros, vx_limits=(-.55, max(1.05, speed))))
        sim.v3.reset(gyro_z_bias=0.)

    first_down = start + args.steps * args.tread + sc['landing_m']
    last = (start if route == 'up' else first_down) + (args.steps - 1) * args.tread
    distance = last - sim.d.qpos[0]
    dt = float(sim.policy_dt)
    warmup = round(.6 / dt)
    limit = math.ceil((1.5 * (distance + .6) / speed + 3.) / dt)
    recovery = 0
    max_body = max_foot = max_yaw = 0.
    roll = []
    status = 'timeout'
    sim.set_user_command((0., 0., 0.))
    for tick in range(-warmup, limit):
        if tick == 0:
            sim.set_user_command((speed, 0., 0.))
        sim._sub_xyz, sim._sub_contact, sim._sub_loads, sim._sub_feet_body, sim._sub_riser_contact = [], [], [], [], []
        sim.advance()
        x, y, z = sim.d.qpos[:3]
        feet = sim.d.xpos[sim.feet]
        max_body = max(max_body, abs(float(y)))
        max_foot = max(max_foot, float(np.abs(np.asarray(sim._sub_xyz)[:, :, 1]).max()),
                       float(np.abs(feet[:, 1]).max()))
        max_yaw = max(max_yaw, abs(math.degrees(sim.yaw())))
        if max(max_body, max_foot) > half:
            status = 'edge'
            break
        if sim.trunk_contact or -sim.gravity[2] < .55 or z - _ground_z_for_scenario(sc, x, y, half_width=half) < .115:
            status = 'fall'
            break
        if route != 'up' and first_down <= x <= last:
            rot = sim.d.xmat[sim.trunk].reshape(3, 3)
            roll.append(math.degrees(math.atan2(rot[2, 1], rot[2, 2])))
        # 四足持续越过末阶，末段继续向前并保持支撑，避免把腾空跨线算成功。
        recovery = recovery + 1 if feet[:, 0].min() > last else 0
        if recovery * dt >= 1. and x > last + .5 and sim.contacts.any():
            status = 'ok'
            break
    return dict(route=route, mode=mode, start_m=start, speed_m_s=speed, status=status,
                passed=status == 'ok', foot_out=max_foot > half, max_foot_y_m=max_foot,
                max_body_y_m=max_body, peak_yaw_deg=max_yaw, end_yaw_deg=math.degrees(sim.yaw()),
                down_roll_sd_deg=float(np.std(roll)) if len(roll) >= 2 else None,
                down_samples=len(roll), recovery_s=recovery * dt, elapsed_s=(tick + 1) * dt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--routes', nargs='+', choices=('up', 'down', 'both'), default=['up', 'down', 'both'])
    parser.add_argument('--starts', nargs='+', type=float, default=[x / 100 for x in range(68, 93, 4)])
    parser.add_argument('--speeds', nargs='+', type=float, default=[.35, .4, .5])
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--height', type=float, default=.16)
    parser.add_argument('--tread', type=float, default=.30)
    parser.add_argument('--width', type=float, default=1.2)
    parser.add_argument('--landing', type=float, default=1.6)
    parser.add_argument('--friction', type=float, default=.85)
    args = parser.parse_args()
    if min(args.steps, args.height, args.tread, args.width, args.landing, args.friction, *args.starts, *args.speeds) <= 0:
        parser.error('Dimensions, step count, speeds, starts and friction must be positive')
    rows = []
    with tempfile.TemporaryDirectory(prefix='eval_run9_') as folder:
        tmp = Path(folder)
        label, scene, actor = prepare_eval_scene(args.source, tmp)
        for route, start, speed, mode in product(args.routes, args.starts, args.speeds, ('bare', 'hold')):
            result = trial(args, route, start, speed, mode, scene, actor, tmp)
            print(json.dumps(result, allow_nan=False), flush=True)
            rows.append(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(model=label, settings=vars(args), trials=rows)
    args.output.write_text(json.dumps(report, default=str, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
