# Copyright (c) 2026-2027 zh
"""
内容：
    在 MuJoCo 平地闭环中以 400 Hz 测量足底净空、对角时差及接触，按 50 Hz 发送速度指令。
    默认各档独立起步，前 1 秒站立、2 秒加速、6 秒统计。连续模式保留切换瞬态。

用法：
    python mujoko/urdf4_amp/check_blind_gait.py --bundle artifacts/urdf4_blind_4900 --output /tmp/gait.json
    python mujoko/urdf4_amp/check_blind_gait.py --bundle artifacts/urdf4_blind_4900 --output /tmp/switch.json --transitions
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from sim2sim_blind import BlindSim, STAND, commands_for, prepare, segment, support_metrics


COMMANDS = [(.18, 0., 0.), (.25, 0., 0.), (.50, 0., 0.), (.80, 0., 0.),
            (-.30, 0., 0.), (0., .20, 0.), (0., -.20, 0.), (0., 0., .60)]


def transitions():
    """复现 play_blind_4900.py 的 31 段指令。"""
    omni = commands_for('omni')
    return ([STAND] + omni[:2] + [(.8, 0., 0.), (.5, 0., 0.)] + omni[2:5] + [(-.5, 0., 0.), STAND]
            + omni[5:7] + [(0., .35, 0.)] + omni[7:9] + [(0., -.35, 0.), STAND]
            + omni[9:11] + [(0., 0., 1.)] + omni[11:13] + [(0., 0., -1.), STAND] + omni[13:])


class GaitSim(BlindSim):
    """只在当前实例拦截物理步，并沿用仿真器原有的 3 N / 1.5 N 接触滞回。"""

    def __init__(self, scene, actor):
        super().__init__(scene, policy=actor)
        self.radius = self.c['training_settings']['gait']['foot_radius_m']
        self.step_physics = self.mj.mj_step
        self.mj = SimpleNamespace(**vars(self.mj))
        self.mj.mj_step = self.sample_step

    def sample_step(self, model, data):
        self.step_physics(model, data)
        self.refresh_contacts()
        self.xyz.append(data.xpos[self.feet].copy())
        self.contact.append(self.contacts.copy())
        self.loads.append(self.load.copy())
        # 平地球足底点的切向速度，扣除足心因球面滚动引起的位移。
        velocity = np.empty(6)
        for foot in self.feet[self.contacts]:
            self.mj.mj_objectVelocity(model, data, self.mj.mjtObj.mjOBJ_XBODY, foot, velocity, 0)
            self.slip.append(np.hypot(velocity[3] - self.radius * velocity[1],
                                      velocity[4] + self.radius * velocity[0]))

    def measure(self, cmd, ticks):
        self.xyz, self.contact, self.slip, self.loads = [], [], [], []
        yaw = self.yaw()
        result, trace = segment(self, cmd, ticks)
        xyz, contact = np.asarray(self.xyz), np.asarray(self.contact)
        result.update(support_metrics(contact, xyz[:, :, :2], self.dt))
        result.update(swing_metrics(contact, xyz, np.asarray(self.loads), self.radius, self.dt))
        velocity = trace['twist'].mean(0)
        over = np.abs(trace['torque_nm'][:, :, 0]) > self.c['actuator']['peak_torque_limit_nm']
        result.update(cmd=result.pop('command'), vel=velocity.tolist(), error=(velocity - cmd).tolist(),
                      bad=100. * result['illegal_support_s'] / (len(contact) * self.dt),
                      slip=1000. * result['stance_slip_peak_m'],
                      contact_speed_p95_m_s=percentile(self.slip, 95),
                      raw_over_limit_s=float(over.any(axis=2).sum() * self.dt),
                      yaw_rate_rms_error_rad_s=float(np.sqrt(np.mean((trace['twist'][:, 2] - cmd[2]) ** 2))))
        if np.linalg.norm(cmd[:2]) > 0.:
            if cmd[2] == 0.:
                delta = self.yaw() - yaw
                result['heading_end_deg'] = float(np.degrees(np.arctan2(np.sin(delta), np.cos(delta))))
            normal = np.array([-cmd[1], cmd[0]]) / np.linalg.norm(cmd[:2])
            result['cross_velocity_rms_m_s'] = float(np.sqrt(np.mean((trace['twist'][:, :2] @ normal) ** 2)))
        return result


def percentile(values, q):
    """无完整摆动的节段不定义分位数，输出 JSON null，以区别于完美同步的零时差。"""
    return float(np.percentile(values, q)) if len(values) else None


def timing(events, samples, dt):
    # 保持 4900 基线口径。前腿事件匹配后腿最近事件，掐掉首尾 250 ms 的不完整周期。
    # 双向检查缺失事件，超过基准 0.5 s 周期的四分之一仍未跟随即记一次。
    delays, missing = [], 0
    edge = round(.25 / dt)
    for front, rear in ((0, 3), (1, 2)):
        for source, target in ((front, rear), (rear, front)):
            for t in events[source]:
                if edge < t < samples - edge:
                    if not len(events[target]):
                        missing += 1
                        continue
                    ms = float(np.abs(events[target] - t).min()) * dt * 1000.
                    missing += int(ms > 125.)
                    if source == front:
                        delays.append(ms)
    return percentile(delays, 50), percentile(delays, 95), missing


def swing_metrics(contact, xyz, loads, radius, dt):
    impacts, speeds = [], []
    window = round(.02 / dt)
    up, down, peaks, short, flicker = [], [], [], [], []
    durations, distances, periods, low = [], [], [], []
    heights = (xyz[:, :, 2] - radius) * 1000.
    for foot in range(4):
        edges = np.diff(contact[:, foot].astype(int))
        start = np.flatnonzero(edges == -1) + 1
        end = np.flatnonzero(edges == 1) + 1
        # 仅统计完整离地并已落脚的摆动，首尾跨窗口的不成对事件不参与计算。
        end = end[int(not contact[0, foot]):]
        start = start[:len(end)]
        span = end - start
        keep = span >= round(.06 / dt)
        # 不足一帧的失去接触单列，避免把接触力瞬变记成走了一步。
        brief = span < round(.02 / dt)
        flicker.append(int(brief.sum()))
        short.append(int((~keep & ~brief).sum()))
        a, b = start[keep], end[keep]
        up.append(a)
        down.append(b)
        # 对完整摆动，测量接触前的下降速度和接触后首个 20 ms 的单足法向载荷峰值。
        for t in b[b + window <= len(contact)]:
            impacts.append(loads[t:t + window, foot].max())
            speeds.append((xyz[t - 2, foot, 2] - xyz[t - 1, foot, 2]) / dt)
        peaks.append(percentile([heights[u:v, foot].max() for u, v in zip(a, b)], 50))
        durations.extend((b - a) * dt * 1000.)
        periods.extend(np.diff(b) * dt)
        distances.extend(np.linalg.norm(np.diff(xyz[b, foot, :2], axis=0), axis=1) * 1000.)
        for u, v in zip(a, b):
            margin = (v - u) // 4
            low.extend(heights[u + margin:v - margin, foot] < 5.)
    lift, lift95, missing_up = timing(up, len(contact), dt)
    land, land95, missing_down = timing(down, len(contact), dt)
    return dict(peaks=peaks, spread_mm=max(peaks) - min(peaks) if all(len(a) for a in up) else None,
                up=lift, down=land, up_p95=lift95, down_p95=land95,
                unmatched_liftoffs=missing_up, unmatched_touchdowns=missing_down,
                swing_counts=[len(a) for a in up], short_swing_counts=short, contact_gaps_lt20ms=flicker,
                swing_ms=percentile(durations, 50), landing_force_p95_n=percentile(impacts, 95),
                landing_speed_p95_m_s=percentile(speeds, 95),
                low=float(np.mean(low) * 100.) if low else None,
                stride=percentile(distances, 50), hz=1. / float(np.median(periods)) if periods else None)


def evaluate(sim, continuous):
    commands = transitions() if continuous else COMMANDS
    report = dict(model_id=sim.c['model_id'], foot_order=sim.c['foot_order'], transitions=continuous,
                  seed=1, mass_kg=float(sim.m.body_mass.sum()), physics_dt_s=sim.dt,
                  policy_dt_s=float(sim.policy_dt), cases=[])
    sim.initialize('flat', False, False, 1)
    for i, cmd in enumerate(commands):
        if continuous:
            result = sim.measure(cmd, 150 if any(cmd) else 80)
        else:
            if i:
                sim.initialize('flat', False, False, 1)
            for part, request, ticks in [('stand', STAND, 50), ('start', cmd, 100), ('steady', cmd, 300)]:
                result = sim.measure(request, ticks)
                result['part'] = part
                if result['fell']:
                    break
        result['status'] = 'fall' if result['fell'] else 'ok'
        # 去掉首尾不完整事件后，仍需存在可配对的离地、落地和冲击样本。
        insufficient = min(result['swing_counts']) < 2 or None in (result['up'], result['down'], result['landing_force_p95_n'])
        if any(cmd) and not result['fell'] and insufficient:
            result['status'] = 'insufficient_swings'
        report['cases'].append(result)
        print('Case', i, 'command', cmd, 'velocity', np.round(result['vel'], 3),
              'clearance_mm', result['peaks'], 'fell', result['fell'], flush=True)
        if continuous and result['fell']:
            break
    report['completed'] = all(c['status'] == 'ok' for c in report['cases'])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--transitions', action='store_true')
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        scene = Path(temp) / 'flat'
        policy = prepare(args.bundle, scene, 'flat')
        report = evaluate(GaitSim(scene, policy), args.transitions)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
