# Copyright (c) 2026-2027 zh
"""
内容：
    单独运行一组 Mirror 5500 精修验证，至少 600 秒实际更新，核对继承、权重和导出。

用法：
    PYTHONPATH=unitree_rl_gym:rsl_rl python unitree_rl_gym/tests/urdf4/run9_training.py hold logs/run9_check_hold
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=('hold', 'control'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    out = args.output.resolve()
    subprocess.run([sys.executable, '-u', 'tools/urdf4_amp/train_blind.py', '--run9', args.arm,
                    '--output', str(out), '--max_iterations', '2', '--minimum-seconds', '600',
                    '--seed', '1', '--num_envs', '2048', '--sim_device', 'cuda:0',
                    '--rl_device', 'cuda:0', '--pipeline', 'gpu'], cwd=root, check=True)
    settings = json.loads((out / 'settings.json').read_text())
    source = torch.load(settings['resume'], map_location='cpu')
    rows = [json.loads(line) for line in (out / 'metrics.jsonl').read_text().splitlines()]
    assert rows[0]['iteration'] == source['iteration'] + 1 == 5501
    assert rows[-1]['update_seconds'] >= 600
    assert rows[0]['level'] == source['command_level'] == 1.
    assert rows[-1]['anchor_fraction'] > 0.
    assert any(row['anchor_loss'] > 0. for row in rows)
    assert all(sum(row['terrain_groups'][group]['outcomes']['success'] for row in rows) > 0
               for group in ('stairs_up', 'stairs_down', 'stairs_pair'))
    for row in rows:
        if args.arm == 'hold':
            assert .35 < row['run9']['hold'] < .65 and row['run9']['correction'] > 0.
        else:
            assert row['run9']['hold'] == row['run9']['correction'] == 0.
        coef = .30
        assert row['symmetry_coef'] == coef and row['symmetry_loss'] > 0.
        assert row['symmetry_weighted'] == coef * row['symmetry_loss']
    first = torch.load(out / 'model_5501.pt', map_location='cpu')
    assert first['optimizer']['param_groups'][0]['lr'] == .00015
    for key, state in source['optimizer']['state'].items():
        assert first['optimizer']['state'][key]['step'] == state['step'] + 20
    torch.testing.assert_close(first['policy']['std'], source['policy']['std'], rtol=0., atol=.01)
    final = torch.load(out / f"model_{rows[-1]['iteration']}.pt", map_location='cpu')
    for name in ('actor.0.weight', 'critic.0.weight'):
        assert (first['policy'][name] - source['policy'][name]).abs().max() < .01
        assert not torch.equal(final['policy'][name], source['policy'][name])
    assert all(torch.isfinite(value).all() for value in final['policy'].values())
    assert (out / 'bundle/student.onnx').is_file()
    print('Run9 validation passed', args.arm, len(rows))


if __name__ == '__main__':
    main()
