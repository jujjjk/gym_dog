# Copyright (c) 2026-2027 zh
"""训练 URDF4 纯本体控制器。

用法：
    python tools/urdf4_amp/train_blind.py --output logs/blind --num_envs 2048 --max_iterations 5000
"""

import argparse
from pathlib import Path
import sys

import isaacgym
import legged_gym.envs
from legged_gym.algorithms.urdf4_blind_runner import train_blind
from legged_gym.envs.urdf4.blind_config import BlindCfg, BlindPPO
from legged_gym.envs.urdf4.blind_env import BlindRobot
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.helpers import class_to_dict


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--minimum-seconds', type=float, default=0.)
    parser.add_argument('--resume-blind', type=Path)
    options, remaining = parser.parse_known_args()
    sys.argv = sys.argv[:1] + remaining
    args = get_args()
    args.task, args.headless = 'urdf4_blind', True
    if args.max_iterations is None or args.max_iterations < 1 or options.minimum_seconds < 0:
        parser.error('Specify a positive --max_iterations and nonnegative --minimum-seconds')
    task_registry.register(args.task, BlindRobot, BlindCfg(), BlindPPO())
    cfg, train = task_registry.get_cfgs(args.task)
    env, _ = task_registry.make_env(args.task, args=args, env_cfg=cfg)
    train_blind(env, class_to_dict(cfg), class_to_dict(train), options.output,
                args.max_iterations, options.minimum_seconds, options.resume_blind)


if __name__ == '__main__':
    main()
