# Copyright (c) 2026-2027 zh
"""复用 RSL-RL 非对称 PPO，记录分项奖励及实际训练时长。"""

from copy import deepcopy
from pathlib import Path
import json
import time

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic

from .urdf4_blind import BlindStudent, CoordinatedStudent, DirectionalStudent, ROOT
from .urdf4_blind_export import export_student
from .urdf4_style import StyleStudent


def train_blind(env, cfg, train, output, iterations, seconds, resume):
    output.mkdir(parents=True, exist_ok=False)
    policy = ActorCritic(env.num_obs, env.num_privileged_obs, env.num_actions, **train['policy'])
    runner = train['runner']
    exp_name = runner['experiment_name']
    is_graceful_dir = exp_name == 'urdf4_graceful_dir'
    is_graceful_warm = exp_name in ('urdf4_graceful_real_id_warm2400', 'urdf4_graceful_fast_real_id_warm800')
    is_graceful = exp_name.startswith('urdf4_graceful')
    anchor_actor = None
    if is_graceful_dir:
        source_path = Path(runner['source_checkpoint'])
        if not source_path.is_absolute():
            source_path = ROOT / source_path
        src_state = torch.load(source_path, map_location='cpu')
        policy.load_state_dict(src_state['policy'])
        anchor_actor = deepcopy(policy.actor).to(env.device).eval().requires_grad_(False)
        env.has_anchor = True
        env.command_level = 1.0
        with torch.no_grad():
            policy.std.fill_(train['policy']['init_noise_std'])
    elif is_graceful_warm:
        if not resume:
            source_path = Path(runner['source_checkpoint'])
            if not source_path.is_absolute():
                source_path = ROOT / source_path
            src_state = torch.load(source_path, map_location='cpu')
            policy.load_state_dict(src_state['policy'])
            env.command_level = float(runner.get('warm_initial_level', 1.0))
            with torch.no_grad():
                policy.std.fill_(train['policy']['init_noise_std'])
    elif is_graceful:
        if not resume:
            with torch.no_grad():
                policy.actor[-1].weight.mul_(0.01)
                policy.actor[-1].bias.zero_()
    else:
        policy.actor = BlindStudent(policy.actor)
        policy.std.requires_grad_(False)
    iteration = 0
    if runner['experiment_name'] == 'urdf4_directional' and resume:
        previous = json.loads((resume.parent / 'settings.json').read_text())
        runner['blend'] = previous['train']['runner']['blend']
    if runner['experiment_name'] == 'urdf4_style':
        source = Path(runner['style_source'])
        previous = json.loads(((resume if resume else source).parent / 'settings.json').read_text())
        runner['blend'] = previous['train']['runner']['blend']
        policy.actor = DirectionalStudent(policy.actor, runner['blend'])
        if not resume:
            state = torch.load(source, map_location='cpu')
            policy.load_state_dict(state['policy'])
            iteration = state['iteration']
            env.command_level = state['command_level']
        policy.actor = StyleStudent(policy.actor)
    elif runner['experiment_name'] == 'urdf4_directional':
        policy.actor = DirectionalStudent(policy.actor, runner['blend'])
        if not resume:
            state = torch.load(ROOT / runner['anchor'], map_location='cpu')
            guide = torch.load(ROOT / runner['guide'], map_location='cpu')['policy']
            params = state['policy']
            for name in policy.actor.residual.state_dict():
                params['actor.anchor.' + name] = params['actor.residual.' + name]
                params['actor.guide.' + name] = guide['actor.residual.' + name]
            policy.load_state_dict(params)
            iteration = state['iteration']
            env.command_level = state['command_level']
    elif runner['experiment_name'] == 'urdf4_coordinated':
        source = Path(__file__).resolve().parents[3] / 'artifacts/urdf4_blind_4900/model_4900.pt'
        policy.load_state_dict(torch.load(source, map_location='cpu')['policy'])
        policy.actor = CoordinatedStudent(policy.actor)
        policy.std.fill_(train['policy']['init_noise_std'])
    algo = PPO(policy, device=env.device, **train['algorithm'])
    steps = train['runner']['num_steps_per_env']
    algo.init_storage(env.num_envs, steps, [env.num_obs], [env.num_privileged_obs], [env.num_actions])
    if resume:
        state = torch.load(resume, map_location=env.device)
        policy.load_state_dict(state['policy'])
        algo.optimizer.load_state_dict(state['optimizer'])
        # 固定学习率微调沿用 Adam 动量，按当前配置更新步长。
        if train['algorithm']['schedule'] == 'fixed':
            for group in algo.optimizer.param_groups:
                group['lr'] = train['algorithm']['learning_rate']
        algo.learning_rate = algo.optimizer.param_groups[0]['lr']
        iteration = state['iteration']
        env.command_level = state['command_level']
    settings = dict(env=cfg, train=train, iterations=iterations, seconds=seconds, resume=str(resume))
    (output / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')
    obs, critic = env.reset()
    reward_totals = torch.zeros(len(env.reward_names), device=env.device)
    assert obs.shape == (env.num_envs, 900) and critic.shape == (env.num_envs, 93)
    tracked_param = policy.actor[-1].weight if is_graceful else policy.actor.residual[-1].weight
    initial = tracked_param.detach().clone()
    elapsed = 0.
    first = iteration + 1
    stop = iteration + iterations
    warmup_iters = int(runner.get('critic_warmup_iters', 0)) if ((is_graceful_dir or is_graceful_warm) and not resume) else 0
    if warmup_iters >= iterations:
        warmup_iters = 0
    warmup_end = iteration + warmup_iters
    base_lr = float(train['algorithm']['learning_rate'])
    base_schedule = train['algorithm']['schedule']
    min_std = float(runner.get('min_std', 0.05))
    max_std = float(runner.get('max_std', 1.0))
    if warmup_iters > 0:
        policy.actor.requires_grad_(False)
        policy.std.requires_grad_(False)
        algo.schedule = 'fixed'
        algo.learning_rate = float(runner.get('critic_warmup_lr', 3.0e-4))
        for group in algo.optimizer.param_groups:
            group['lr'] = algo.learning_rate
    with (output / 'metrics.jsonl').open('x') as log:
        while iteration < stop or elapsed < seconds:
            if warmup_iters > 0 and iteration == warmup_end:
                policy.actor.requires_grad_(True)
                policy.std.requires_grad_(True)
                algo.schedule = base_schedule
                algo.learning_rate = base_lr
                for group in algo.optimizer.param_groups:
                    group['lr'] = base_lr
                print(f'Critic warmup finished at iter {iteration}; unfreezing actor at lr={base_lr}', flush=True)
            start = time.monotonic()
            totals = torch.zeros(10, device=env.device)
            reward_totals.zero_()
            anchor_rms_sum = 0.
            with torch.no_grad():
                for _ in range(steps):
                    if anchor_actor is not None:
                        env.anchor_action = anchor_actor(obs)
                        anchor_rms_sum += float((policy.actor(obs) - env.anchor_action).square().mean().sqrt().item())
                    action = algo.act(obs, critic)
                    obs, critic, reward, done, info = env.step(action)
                    algo.process_env_step(reward, done, info)
                    reward_totals += env.reward_components
                    totals += torch.stack((reward.mean(), done.float().sum(), env.held.float().mean(),
                                          env.peak_power.mean(), env.motor_torques.abs().amax(),
                                          env.velocity_drift[:, :2].norm(dim=1).mean(),
                                          env.velocity_drift[:, 2].abs().mean(),
                                          env.time_out_buf.float().sum(),
                                          (done.bool() & ~env.time_out_buf).float().sum(),
                                          env.reward_term_values['termination'].mean()))
                algo.compute_returns(critic)
            value, surrogate = algo.update()
            if is_graceful:
                with torch.no_grad():
                    policy.std.clamp_(min_std, max_std)
            iteration += 1
            elapsed += time.monotonic() - start
            metrics = dict(zip(('reward', 'resets_per_step', 'hold_fraction', 'power_w', 'mean_step_peak_nm',
                                'cycle_linear_error', 'cycle_yaw_error', 'timeouts_per_step',
                                'early_resets_per_step', 'termination'), (totals / steps).tolist()))
            metrics['reward_terms'] = dict(zip(env.reward_names, (reward_totals / steps).tolist()))
            metrics['reward_terms']['termination'] = metrics.pop('termination')
            metrics.update(iteration=iteration, update_seconds=elapsed, level=env.command_level,
                           value_loss=value, surrogate_loss=surrogate)
            if is_graceful and hasattr(env, 'clearance'):
                moving_mask = env._moving()
                if moving_mask.any():
                    peaks_mm = env.clearance[moving_mask].amax(dim=1) * 1000.
                    metrics['mean_peak_mm'] = float(peaks_mm.mean().item())
                    metrics['min_peak_mm'] = float(peaks_mm.amin(dim=1).mean().item())
                metrics['std_mean'] = float(policy.std.mean().item())
                if anchor_actor is not None:
                    metrics['anchor_rms'] = anchor_rms_sum / steps
            print(json.dumps(metrics, allow_nan=False), file=log, flush=True)
            if iteration == first or iteration % train['runner']['save_interval'] == 0 or (iteration >= stop and elapsed >= seconds):
                checkpoint = output / f'model_{iteration}.pt'
                pending = checkpoint.with_suffix('.pt.tmp')
                torch.save(dict(policy=policy.state_dict(), optimizer=algo.optimizer.state_dict(),
                                iteration=iteration, command_level=env.command_level), pending)
                pending.replace(checkpoint)
                print('Saved', checkpoint, flush=True)
    assert not torch.equal(initial, tracked_param)
    export_student(policy.actor, cfg, output / 'bundle', obs[:64], iteration)
    print('Training complete', iteration, elapsed, flush=True)
