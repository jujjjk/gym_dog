# Copyright (c) 2026-2027 zh
"""
内容：
    检查 4900 冻结、四地形 CPU 32 或 GPU 2048 环境 2 轮 PPO 更新和导出。仅用于冒烟，不替代训练验证。

用法：
    增加 --validate 时执行至少 600 秒训练验证，检查保存、超时、分项合计及导出。
    PYTHONPATH=unitree_rl_gym:rsl_rl python unitree_rl_gym/tests/urdf4/smoke_coordinated.py /tmp/coord_smoke
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch


def main():
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--resume-blind', type=Path)
    parser.add_argument('--directional', action='store_true')
    parser.add_argument('--validate', action='store_true')
    args = parser.parse_args()
    resume = []
    start = 0
    if args.resume_blind:
        path = args.resume_blind.resolve()
        resume = ['--resume-blind', str(path)]
        checkpoint = torch.load(path, map_location='cpu')
        start = checkpoint['iteration']
    elif args.directional:
        checkpoint = torch.load(root / 'logs/urdf4_line_20261213/model_3700.pt', map_location='cpu')
        start = checkpoint['iteration']
    output = args.output.resolve()
    device = 'cuda:0' if args.gpu else 'cpu'
    result = subprocess.run([sys.executable, 'tools/urdf4_amp/train_blind.py',
                    '--directional' if args.directional else '--coordinated', '--output', str(output), *resume,
                    '--num_envs', '2048' if args.gpu else '32', '--max_iterations', '2',
                    '--minimum-seconds', '600' if args.validate else '0', '--seed', '1', '--sim_device', device,
                    '--rl_device', device, '--pipeline', 'gpu' if args.gpu else 'cpu'],
                    cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(result.stdout)
    result.check_returncode()
    assert 'simulation will miss interactions' not in result.stdout and 'invalid parameter' not in result.stdout
    source = torch.load(root / 'artifacts/urdf4_blind_4900/model_4900.pt', map_location='cpu')['policy']
    rows = [json.loads(line) for line in (output / 'metrics.jsonl').read_text().splitlines()]
    end = rows[-1]['iteration']
    assert (output / f'model_{start + 1}.pt').is_file()
    assert not list(output.glob('*.pt.tmp'))
    assert [row['iteration'] for row in rows] == list(range(start + 1, end + 1))
    assert all(abs(sum(row['reward_terms'].values()) - row['reward']) < 1.e-5 for row in rows)
    assert all(row['timeouts_per_step'] + row['early_resets_per_step'] == row['resets_per_step'] for row in rows)
    if args.validate:
        assert rows[-1]['update_seconds'] >= 600.
        assert any(row['timeouts_per_step'] > 0. for row in rows)
    else:
        assert end == start + 2
    saved = torch.load(output / f'model_{end}.pt', map_location='cpu')
    updated = saved['policy']
    settings = json.loads((output / 'settings.json').read_text())
    lr = settings['train']['algorithm']['learning_rate']
    assert all(group['lr'] == lr for group in saved['optimizer']['param_groups'])
    for key, value in source.items():
        if key.startswith('actor.'):
            assert torch.equal(value, updated['actor.baseline.' + key[6:]])
    assert updated['actor.residual.4.weight'].abs().max() > 0.
    if args.directional:
        anchor = torch.load(root / 'logs/urdf4_line_20261213/model_3700.pt', map_location='cpu')['policy']
        guide = torch.load(root / 'logs/urdf4_line_20261213/model_2100.pt', map_location='cpu')['policy']
        for key, value in anchor.items():
            if key.startswith('actor.residual.'):
                assert torch.equal(updated[key.replace('residual', 'anchor')], value)
                assert torch.equal(updated[key.replace('residual', 'guide')], guide[key])
    if args.resume_blind or args.directional:
        assert torch.equal(updated['actor.table'], checkpoint['policy']['actor.table'])
        assert torch.equal(updated['actor.fast'], checkpoint['policy']['actor.fast'])
        assert not torch.equal(updated['actor.residual.4.weight'], checkpoint['policy']['actor.residual.4.weight'])
    assert all(row['level'] == 1. for row in rows)
    assert 0. < sum(row['hold_fraction'] for row in rows) / len(rows) < .05
    contract = json.loads((output / 'bundle/model_contract.json').read_text())
    assert contract['onnx']['input']['shape'] == [1, 900] and contract['onnx']['output']['shape'] == [1, 12]
    print('Coordinated validation passed' if args.validate else 'Coordinated smoke passed')


if __name__ == '__main__':
    main()
