# Copyright (c) 2026-2027 zh
"""验证分方向微调至少 600 秒，检查冻结源、参数更新和导出。步态表现另用双仿真对照。

用法：
    PYTHONPATH=unitree_rl_gym:rsl_rl python unitree_rl_gym/tests/urdf4/run_style_training.py \
        --style-source logs/refined3700_20261213_020744_iM6L7a/train/model_4000.pt \
        --output logs/style_validation --minimum-seconds 600 --num_envs 2048
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--style-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--minimum-seconds', type=float, default=600.)
    parser.add_argument('--num_envs', type=int, default=2048)
    args = parser.parse_args()
    if not args.minimum_seconds >= 600 or args.num_envs < 1:
        parser.error('Require at least 600 update seconds and a positive environment count')
    source = args.style_source.resolve()
    output = args.output.resolve()
    subprocess.run([sys.executable, '-u', 'tools/urdf4_amp/train_blind.py', '--style-source', str(source),
                    '--output', str(output), '--max_iterations', '2', '--minimum-seconds', str(args.minimum_seconds),
                    '--seed', '1', '--num_envs', str(args.num_envs), '--sim_device', 'cuda:0',
                    '--rl_device', 'cuda:0', '--pipeline', 'gpu'], cwd=Path(__file__).resolve().parents[3], check=True)
    rows = [json.loads(line) for line in (output / 'metrics.jsonl').read_text().splitlines()]
    original = torch.load(source, map_location='cpu')
    assert rows[0]['iteration'] == original['iteration'] + 1
    assert rows[-1]['update_seconds'] >= args.minimum_seconds
    final = torch.load(output / f"model_{rows[-1]['iteration']}.pt", map_location='cpu')['policy']
    for key, value in original['policy'].items():
        if key.startswith('actor.'):
            assert torch.equal(final['actor.source.' + key[6:]], value), key
    weights = final['actor.residual.0.weight'].reshape(4, -1)
    assert torch.isfinite(weights).all() and (weights.abs().sum(1) > 0).all()
    assert (output / 'bundle/student.onnx').is_file()
    print('Style training validation passed')


if __name__ == '__main__':
    main()
