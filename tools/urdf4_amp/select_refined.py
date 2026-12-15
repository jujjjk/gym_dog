# Copyright (c) 2026-2027 zh
"""
内容：
    逐个导出协调策略，比较平地双仿真八档与 MuJoCo 连续 31 段。结果仅用于仿真筛选。
    默认从 3700 权重重建基线，复现旧版站立相位时用 --baseline-bundle 指定历史导出目录。
    省略 --iterations 时评测目录下全部 model_*.pt，summary.json 中 null 表示无合格模型。

用法：
    PYTHONPATH=unitree_rl_gym:rsl_rl python tools/urdf4_amp/select_refined.py \
        --run logs/urdf4_line_20261213 --iterations 3900 4000 --output /tmp/compare3700
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from legged_gym.algorithms.urdf4_blind import BlindStudent, CoordinatedStudent, DirectionalStudent, ROOT
from legged_gym.algorithms.urdf4_blind_export import export_student
from legged_gym.algorithms.urdf4_style import StyleStudent
from rsl_rl.modules import ActorCritic


BASELINE = ROOT / 'logs/urdf4_line_20261213/model_3700.pt'


def export(checkpoint, directory):
    config = json.loads((checkpoint.parent / 'settings.json').read_text())
    state = torch.load(checkpoint, map_location='cpu')
    policy = ActorCritic(900, 93, 12, **config['train']['policy'])
    runner = config['train']['runner']
    if runner['experiment_name'] in ('urdf4_directional', 'urdf4_style'):
        policy.actor = DirectionalStudent(BlindStudent(policy.actor), runner['blend'])
    else:
        policy.actor = CoordinatedStudent(BlindStudent(policy.actor))
    if runner['experiment_name'] == 'urdf4_style':
        policy.actor = StyleStudent(policy.actor)
    policy.load_state_dict(state['policy'])
    bundle = directory / 'bundle'
    samples = torch.randn(32, 900, generator=torch.Generator().manual_seed(1))
    samples[0].zero_()
    export_student(policy.actor, config['env'], bundle, samples, state['iteration'])
    return bundle


def evaluate(bundle, directory):
    # 独立进程保证 PhysX 和 MuJoCo 以各自要求的顺序加载依赖，每个候选重新初始化。
    reports = {}
    for name, script in [('gym', 'tools/urdf4_amp/check_blind_gym.py'),
                         ('mj', 'mujoko/urdf4_amp/check_blind_gait.py'),
                         ('seq', 'mujoko/urdf4_amp/check_blind_gait.py')]:
        target = directory / f'{name}.json'
        cmd = [sys.executable, script, '--bundle', str(bundle), '--output', str(target)]
        if name == 'seq':
            cmd.append('--transitions')
        with (directory / f'{name}.log').open('w') as log:
            subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        reports[name] = json.loads(target.read_text())['cases']
    return reports


def summarize(reports):
    steady = reports['gym'] + reports['mj']
    straight = [c for c in steady if c['cmd'][2] == 0.]
    lateral = [c for c in straight if c['cmd'][1] != 0.]
    forward = [c for c in straight if c['cmd'][0] > 0.]
    fast = [c for c in forward if c['cmd'][0] == .8]
    seq = [c for c in reports['seq'] if c['cmd'][2] == 0. and any(c['cmd'])]
    return dict(mean_cross_cm=100 * np.mean([c['cross_peak_m'] for c in straight]),
                mean_heading_deg=np.mean([abs(c['heading_end_deg']) for c in straight]),
                worst_lateral_cm=100 * max(c['cross_peak_m'] for c in lateral),
                worst_forward_cm=100 * max(c['cross_peak_m'] for c in forward),
                sequence_cross_cm=100 * np.mean([c['cross_peak_m'] for c in seq]),
                fast_speed_m_s=np.mean([c['vel'][0] for c in fast]),
                fast_stride_mm=np.mean([c['stride'] for c in fast]),
                min_forward_peak_mm=min(min(c['peaks']) for c in forward),
                mean_touchdown_ms=np.mean([c['down'] for c in steady]),
                mean_tilt_range_deg=np.mean([max(c['roll_pitch_ptp_deg']) for c in steady]),
                mean_impact_p95_n=np.mean([c['landing_force_p95_n'] for c in reports['mj']]),
                mean_illegal_pct=np.mean([c['bad'] for c in steady]))


def assess(candidate, reference):
    # 守住每档的速度、抬腿和步态底线后再比较方向。阈值为本轮仿真筛选尺度。
    failures = []
    for name, cases in candidate.items():
        for i, c in enumerate(cases):
            if c['status'] != 'ok':
                failures.append(f"{name}[{i}] {c['status']}")
    if failures:
        return dict(reasons=failures, metrics={})

    for name, cases in candidate.items():
        base = reference[name]
        assert [c['cmd'] for c in cases] == [c['cmd'] for c in base]
        for i, (c, ref) in enumerate(zip(cases, base)):
            issues = []
            # 连续回放的第零段含初始放置离地，后续停车仍检查飞行与停稳。
            if (name != 'seq' or i > 0) and c['flight_s'] > 0.:
                issues.append('flight')
            if c['saturation_fraction'] > .01:
                issues.append('saturation')
            if name == 'seq':
                err = np.abs(np.subtract(c['actual_twist_last_second'], c['cmd']))
                prev = np.abs(np.subtract(ref['actual_twist_last_second'], ref['cmd']))
                if np.any(err > prev + [.03, .03, .10]):
                    issues.append('transition tracking')
            if any(c['cmd']):
                if c['diagonal_fraction'] < .5 or c['diagonal_alternations'] < .75 * ref['diagonal_alternations']:
                    issues.append('diagonal gait')
                if c['bad'] > ref['bad'] + 2.:
                    issues.append('illegal support')
            if name != 'seq':
                err = np.abs(np.subtract(c['vel'], c['cmd']))
                prev = np.abs(np.subtract(ref['vel'], ref['cmd']))
                if np.any(err > prev + [.02, .02, .06]):
                    issues.append('speed')
                if c['cmd'][0] > 0. and c['stride'] < .95 * ref['stride']:
                    issues.append('stride')
                if min(c['peaks']) < min(ref['peaks']) - 2. or np.mean(c['peaks']) < np.mean(ref['peaks']) - 2.:
                    issues.append('clearance')
                if max(c['down_p95'], c['up_p95']) > 60.:
                    issues.append('synchrony')
                if max(c['roll_pitch_ptp_deg']) > max(ref['roll_pitch_ptp_deg']) + 1.:
                    issues.append('body tilt')
                if c['yaw_rate_rms_error_rad_s'] > .4:
                    issues.append('yaw oscillation')
                if name == 'mj' and c['landing_force_p95_n'] > ref['landing_force_p95_n'] * 1.15:
                    issues.append('impact')
                if c['cmd'][2] == 0.:
                    if c['cross_peak_m'] > ref['cross_peak_m'] + .05:
                        issues.append('line drift')
                    if abs(c['heading_end_deg']) > abs(ref['heading_end_deg']) + 4.:
                        issues.append('heading drift')
            if issues:
                failures.append(f"{name}[{i}] " + ', '.join(issues))

    metrics, baseline = summarize(candidate), summarize(reference)
    for key in ('mean_cross_cm', 'mean_heading_deg', 'worst_lateral_cm'):
        if metrics[key] >= baseline[key]:
            failures.append(key)
    if metrics['sequence_cross_cm'] > baseline['sequence_cross_cm'] + 1.:
        failures.append('sequence_cross_cm')
    return dict(reasons=failures, metrics=metrics)


def select(rows):
    passed = [row for row in rows if not row['reasons']]
    if not passed:
        return None
    # 先比较方向，再以协调性和冲击小者优先。量纲分别为厘米、度、毫秒和牛顿。
    keys = ('mean_cross_cm', 'mean_heading_deg', 'mean_touchdown_ms', 'mean_impact_p95_n')
    return min(passed, key=lambda row: tuple(row['metrics'][k] for k in keys))['iteration']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--iterations', nargs='+', type=int)
    parser.add_argument('--baseline-bundle', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    iterations = args.iterations
    if iterations is None:
        iterations = sorted(int(p.stem.split('_')[1]) for p in args.run.glob('model_*.pt'))
    if not iterations or len(set(iterations)) != len(iterations):
        parser.error('Specify at least one checkpoint with unique iterations')
    out = args.output.resolve()
    out.mkdir(parents=True)
    baseline = out / 'baseline'
    baseline.mkdir()
    bundle = args.baseline_bundle.resolve() if args.baseline_bundle else export(BASELINE, baseline)
    reference = evaluate(bundle, baseline)
    assert all(c['status'] == 'ok' for cases in reference.values() for c in cases)
    rows = []
    for k in iterations:
        directory = out / str(k)
        directory.mkdir()
        path = export(args.run / f'model_{k}.pt', directory)
        result = assess(evaluate(path, directory), reference)
        rows.append(dict(iteration=k, **result))
        print('Evaluated', k, 'reasons', result['reasons'], flush=True)
    summary = dict(run=str(args.run.resolve()), baseline_bundle=str(bundle), baseline=summarize(reference),
                   selected_iteration=select(rows), candidates=rows)
    (out / 'summary.json').write_text(json.dumps(summary, allow_nan=False, indent=2) + '\n')
    print('Selected iteration', summary['selected_iteration'], flush=True)


if __name__ == '__main__':
    main()
