# Copyright (c) 2026-2027 zh
"""训练 URDF4 纯本体控制器。

用法：
    PYTHONPATH=unitree_rl_gym:rsl_rl python tools/urdf4_amp/train_blind.py --coordinated --output logs/coord --num_envs 2048 --max_iterations 5000
"""

import argparse
from pathlib import Path
import sys

import isaacgym
import legged_gym.envs
from legged_gym.algorithms.urdf4_blind_runner import train_blind
from legged_gym.envs.urdf4.blind_config import (
    BlindCfg, BlindPPO, CoordinatedCfg, CoordinatedPPO, DirectionalPPO,
    GracefulCfg, GracefulPPO, GracefulDirectionalCfg, GracefulDirectionalPPO,
)
from legged_gym.envs.urdf4.blind_env import (
    BlindRobot, CoordinatedRobot, GracefulRobot, GracefulDirectionalRobot,
)
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.helpers import class_to_dict


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--minimum-seconds', type=float, default=0.)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--style-source', type=Path, help='Fine-tune a frozen directional checkpoint')
    mode.add_argument('--directional', action='store_true', help='Refine lateral feedback from 3700 and 2100')
    mode.add_argument('--coordinated', action='store_true', help='Fine-tune the calibrated 4900 gait')
    mode.add_argument('--graceful', action='store_true', help='Train pure-MLP Go2-style graceful high-clearance gait')
    mode.add_argument('--graceful-directional', action='store_true', help='Gait-locked directional fine-tuning from graceful checkpoint')
    parser.add_argument('--source-checkpoint', type=Path, help='Source checkpoint for --graceful-directional')
    parser.add_argument('--resume-blind', type=Path)
    options, remaining = parser.parse_known_args()
    sys.argv = sys.argv[:1] + remaining
    args = get_args()
    args.task, args.headless = 'urdf4_blind', True
    if args.max_iterations is None or args.max_iterations < 1 or options.minimum_seconds < 0:
        parser.error('Specify a positive --max_iterations and nonnegative --minimum-seconds')
    if options.style_source:
        args.task = 'urdf4_style'
        ppo = CoordinatedPPO()
        ppo.runner.experiment_name = args.task
        ppo.runner.style_source = str(options.style_source.resolve())
        task_registry.register(args.task, CoordinatedRobot, CoordinatedCfg(), ppo)
    elif options.directional:
        args.task = 'urdf4_directional'
        task_registry.register(args.task, CoordinatedRobot, CoordinatedCfg(), DirectionalPPO())
    elif options.coordinated:
        args.task = 'urdf4_coordinated'
        task_registry.register(args.task, CoordinatedRobot, CoordinatedCfg(), CoordinatedPPO())
    elif options.graceful:
        args.task = 'urdf4_graceful'
        task_registry.register(args.task, GracefulRobot, GracefulCfg(), GracefulPPO())
    elif options.graceful_directional:
        args.task = 'urdf4_graceful_dir'
        ppo = GracefulDirectionalPPO()
        if options.source_checkpoint:
            ppo.runner.source_checkpoint = str(options.source_checkpoint.resolve())
        task_registry.register(args.task, GracefulDirectionalRobot, GracefulDirectionalCfg(), ppo)
    else:
        task_registry.register(args.task, BlindRobot, BlindCfg(), BlindPPO())
    cfg, train = task_registry.get_cfgs(args.task)
    env, _ = task_registry.make_env(args.task, args=args, env_cfg=cfg)
    train_blind(env, class_to_dict(cfg), class_to_dict(train), options.output,
                args.max_iterations, options.minimum_seconds, options.resume_blind)


if __name__ == '__main__':
    main()
