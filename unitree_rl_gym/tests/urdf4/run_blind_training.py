# Copyright (c) 2026-2027 zh
"""验证四地形、种子 1、CPU 32 个环境、实际更新至少 600 秒及 ONNX 导出。

用法：
    python unitree_rl_gym/tests/urdf4/run_blind_training.py logs/verification
"""

from pathlib import Path
import json
import subprocess
import sys


def main():
    output = Path(sys.argv[1]).resolve()
    root = Path(__file__).resolve().parents[3]
    subprocess.run([sys.executable, str(root / 'tools/urdf4_amp/train_blind.py'),
                    '--output', str(output), '--max_iterations', '1', '--minimum-seconds', '600',
                    '--seed', '1', '--num_envs', '32', '--sim_device', 'cpu', '--pipeline', 'cpu',
                    '--rl_device', 'cpu'], cwd=root, check=True)
    rows = [json.loads(line) for line in (output / 'metrics.jsonl').read_text().splitlines()]
    assert rows[-1]['update_seconds'] >= 600
    assert .005 < sum(row['hold_fraction'] for row in rows) / len(rows) < .04
    assert (output / 'bundle/student.onnx').is_file()


if __name__ == '__main__':
    main()
