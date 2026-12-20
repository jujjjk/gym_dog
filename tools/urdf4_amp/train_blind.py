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
    GracefulRealIdCfg, GracefulRealIdPPO, GracefulRealIdWarm2400PPO,
    GracefulFastRealIdCfg, GracefulFastRealIdPPO, GracefulFastRealIdWarm800PPO,
)
from legged_gym.envs.urdf4.blind_env import (
    BlindRobot, CoordinatedRobot, GracefulRobot, GracefulDirectionalRobot,
    GracefulRealIdRobot, GracefulFastRealIdRobot,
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
    mode.add_argument('--graceful-real-id', action='store_true', help='Train pure-MLP Go2-style graceful gait aligned to 2026-12-17 real RS01 dual-SPI SysID')
    mode.add_argument('--graceful-fast-real-id', action='store_true', help='Train 2.0 m/s fast graceful gait with RS01 back-EMF envelope & anti-splay under real SysID')
    mode.add_argument('--graceful-fast-real-id-warm800', action='store_true', help='Warm-start 2.0 m/s fast graceful gait from Warm 800 under real SysID + back-EMF')
    mode.add_argument('--graceful-real-id-warm2400', action='store_true', help='Warm-start pure-MLP from model_2400 under 2026-12-17 real RS01 dual-SPI SysID')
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
    elif options.graceful_real_id:
        args.task = 'urdf4_graceful_real_id'
        task_registry.register(args.task, GracefulRealIdRobot, GracefulRealIdCfg(), GracefulRealIdPPO())
    elif options.graceful_fast_real_id:
        args.task = 'urdf4_graceful_fast_real_id'
        task_registry.register(args.task, GracefulFastRealIdRobot, GracefulFastRealIdCfg(), GracefulFastRealIdPPO())
    elif options.graceful_fast_real_id_warm800:
        args.task = 'urdf4_graceful_fast_real_id_warm800'
        ppo = GracefulFastRealIdWarm800PPO()
        if options.source_checkpoint:
            ppo.runner.source_checkpoint = str(options.source_checkpoint.resolve())
        task_registry.register(args.task, GracefulFastRealIdRobot, GracefulFastRealIdCfg(), ppo)
    elif options.graceful_real_id_warm2400:
        args.task = 'urdf4_graceful_real_id_warm2400'
        ppo = GracefulRealIdWarm2400PPO()
        if options.source_checkpoint:
            ppo.runner.source_checkpoint = str(options.source_checkpoint.resolve())
        task_registry.register(args.task, GracefulRealIdRobot, GracefulRealIdCfg(), ppo)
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
