# Copyright (c) 2026-2027 zh
"""复用 RSL-RL 非对称 PPO，记录分项奖励及实际训练时长。"""

import json
import time

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic

from .urdf4_blind import BlindStudent
from .urdf4_blind_export import export_student


def train_blind(env, cfg, train, output, iterations, seconds, resume):
    output.mkdir(parents=True, exist_ok=False)
    policy = ActorCritic(env.num_obs, env.num_privileged_obs, env.num_actions, **train['policy'])
    policy.actor = BlindStudent(policy.actor)
    policy.std.requires_grad_(False)
    algo = PPO(policy, device=env.device, **train['algorithm'])
    steps = train['runner']['num_steps_per_env']
    algo.init_storage(env.num_envs, steps, [env.num_obs], [env.num_privileged_obs], [env.num_actions])
    iteration = 0
    if resume:
        state = torch.load(resume, map_location=env.device)
        policy.load_state_dict(state['policy'])
        algo.optimizer.load_state_dict(state['optimizer'])
        algo.learning_rate = algo.optimizer.param_groups[0]['lr']
        iteration = state['iteration']
        env.command_level = state['command_level']
    settings = dict(env=cfg, train=train, iterations=iterations, seconds=seconds, resume=str(resume))
    (output / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')
    obs, critic = env.reset()
    reward_totals = torch.zeros(len(env.reward_names), device=env.device)
    assert obs.shape == (env.num_envs, 900) and critic.shape == (env.num_envs, 93)
    initial = policy.actor.residual[-1].weight.detach().clone()
    elapsed = 0.
    stop = iteration + iterations
    with (output / 'metrics.jsonl').open('x') as log:
        while iteration < stop or elapsed < seconds:
            start = time.monotonic()
            totals = torch.zeros(7, device=env.device)
            reward_totals.zero_()
            with torch.no_grad():
                for _ in range(steps):
                    action = algo.act(obs, critic)
                    obs, critic, reward, done, info = env.step(action)
                    algo.process_env_step(reward, done, info)
                    reward_totals += env.reward_components
                    totals += torch.stack((reward.mean(), done.float().sum(), env.held.float().mean(),
                                          env.peak_power.mean(), env.motor_torques.abs().amax(),
                                          env.velocity_drift[:, :2].norm(dim=1).mean(),
                                          env.velocity_drift[:, 2].abs().mean()))
                algo.compute_returns(critic)
            value, surrogate = algo.update()
            iteration += 1
            elapsed += time.monotonic() - start
            metrics = dict(zip(('reward', 'resets_per_step', 'hold_fraction', 'power_w', 'mean_step_peak_nm',
                                'cycle_linear_error', 'cycle_yaw_error'), (totals / steps).tolist()))
            metrics['reward_terms'] = dict(zip(env.reward_names, (reward_totals / steps).tolist()))
            metrics.update(iteration=iteration, update_seconds=elapsed, level=env.command_level,
                           value_loss=value, surrogate_loss=surrogate)
            print(json.dumps(metrics, allow_nan=False), file=log, flush=True)
            if iteration % train['runner']['save_interval'] == 0 or (iteration >= stop and elapsed >= seconds):
                checkpoint = output / f'model_{iteration}.pt'
                torch.save(dict(policy=policy.state_dict(), optimizer=algo.optimizer.state_dict(),
                                iteration=iteration, command_level=env.command_level), checkpoint)
                print('Saved', checkpoint, flush=True)
    assert not torch.equal(initial, policy.actor.residual[-1].weight)
    export_student(policy.actor, cfg, output / 'bundle', obs[:64], iteration)
    print('Training complete', iteration, elapsed, flush=True)
