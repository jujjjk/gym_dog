# Copyright (c) 2026-2027 zh
"""复用 RSL-RL 非对称 PPO，记录分项奖励及实际训练时长。"""

from copy import deepcopy
from pathlib import Path
import json
import time

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic

from .run8_ppo import Run8PPO, symmetry_weight
from .run9_ppo import Run9PPO
from .him_ppo import HIMActorCritic, HIMPPO
from .urdf4_blind import BlindStudent, CoordinatedStudent, DirectionalStudent, ROOT
from .urdf4_blind_export import export_student
from .urdf4_style import StyleStudent


def train_blind(env, cfg, train, output, iterations, seconds, resume):
    output.mkdir(parents=True, exist_ok=False)
    runner = train['runner']
    exp_name = runner['experiment_name']
    is_run9 = exp_name.startswith('urdf4_rough_slope_run9_')
    is_run8 = exp_name.startswith('urdf4_rough_slope_run8_')
    mirror = exp_name == 'urdf4_rough_slope_run8_mirror'
    is_himloco = exp_name == 'urdf4_rough_slope_himloco'
    is_rough_slope_warm = exp_name == 'urdf4_rough_slope_mlp_warm4500'
    is_graceful_dir = exp_name == 'urdf4_graceful_dir'
    is_graceful_warm = exp_name in ('urdf4_graceful_real_id_warm2400', 'urdf4_graceful_fast_real_id_warm800')
    is_graceful = exp_name.startswith('urdf4_graceful') or exp_name.startswith('urdf4_rough_slope')
    if is_himloco:
        policy = HIMActorCritic(env.num_obs, env.num_privileged_obs, env.num_actions, **train['policy'])
    else:
        policy = ActorCritic(env.num_obs, env.num_privileged_obs, env.num_actions, **train['policy'])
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
    elif is_rough_slope_warm:
        source_path = Path(runner['source_checkpoint'])
        if not source_path.is_absolute():
            source_path = ROOT / source_path
        src_state = torch.load(source_path, map_location='cpu')
        actor_sd = {k[len('actor.'):]: v for k, v in src_state['policy'].items() if k.startswith('actor.')}
        scales = cfg['rewards']['scales']
        if float(scales.get('flat_4500_anchor', 0.0)) > 0.0 or float(scales.get('flat_a3600_ac_anchor', 0.0)) > 0.0:
            anchor_actor = deepcopy(policy.actor)
            anchor_actor.load_state_dict(actor_sd, strict=True)
            anchor_actor = anchor_actor.to(env.device).eval().requires_grad_(False)
            env.has_anchor = True
        if not resume:
            policy.actor.load_state_dict(actor_sd, strict=True)
            env.command_level = float(runner.get('warm_initial_level', 0.55))
            with torch.no_grad():
                policy.std.fill_(train['policy']['init_noise_std'])
            print(f'Loaded warm-start pure-MLP actor from {source_path} (anchor={env.has_anchor}, new {env.num_privileged_obs}-dim Critic initialized fresh).', flush=True)
        else:
            print(f'Resuming weights from {resume} (anchor={env.has_anchor}).', flush=True)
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
    elif is_himloco:
        anchor_ckpt = runner.get('anchor_checkpoint')
        if anchor_ckpt:
            source_path = Path(anchor_ckpt)
            if not source_path.is_absolute():
                source_path = ROOT / source_path
            src_state = torch.load(source_path, map_location='cpu')
            actor_sd = {k[len('actor.'):]: v for k, v in src_state['policy'].items() if k.startswith('actor.')}
            ref_ac = ActorCritic(env.num_obs, 93, env.num_actions, actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128], activation='elu')
            ref_ac.actor.load_state_dict(actor_sd, strict=True)
            anchor_actor = ref_ac.actor.to(env.device).eval().requires_grad_(False)
            env.has_anchor = True
            print(f'Loaded flat-only A3600 AC anchor for HIMLoco from {source_path}.', flush=True)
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
    if is_run9:
        algo = Run9PPO(policy, device=env.device, source_checkpoint=runner['source_checkpoint'],
                       anchor_coef=runner['anchor_coef'], symmetry_coef=runner['symmetry_coef'], **train['algorithm'])
    else:
        algorithm = HIMPPO if is_himloco else Run8PPO if is_run8 else PPO
        algo = algorithm(policy, device=env.device, **train['algorithm'])
    steps = train['runner']['num_steps_per_env']
    algo.init_storage(env.num_envs, steps, [env.num_obs], [env.num_privileged_obs], [env.num_actions])
    if resume:
        state = torch.load(resume, map_location=env.device)
        policy.load_state_dict(state['policy'])
        algo.optimizer.load_state_dict(state['optimizer'])
        if is_himloco and 'him_optimizer' in state:
            algo.him_optimizer.load_state_dict(state['him_optimizer'])
        # 固定学习率微调沿用 Adam 动量，按当前配置更新步长。
        if train['algorithm']['schedule'] == 'fixed':
            for group in algo.optimizer.param_groups:
                group['lr'] = train['algorithm']['learning_rate']
        algo.learning_rate = algo.optimizer.param_groups[0]['lr']
        iteration = state['iteration']
        env.command_level = state['command_level']
    if is_run8 or is_run9:
        print(f'Restored {resume} at iteration {iteration}, lr={algo.learning_rate}, std={policy.std.mean().item():.6f}', flush=True)
    settings = dict(env=cfg, train=train, iterations=iterations, seconds=seconds, resume=str(resume))
    (output / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')
    if is_run9:
        env.run9_iteration = iteration + 1 - 5500
    obs, critic = env.reset()
    reward_totals = torch.zeros(len(env.reward_names), device=env.device)
    assert obs.shape == (env.num_envs, 900) and critic.shape == (env.num_envs, env.num_privileged_obs)
    tracked_param = (
        policy.actor.mlp[-1].weight if is_himloco
        else (policy.actor[-1].weight if is_graceful else policy.actor.residual[-1].weight)
    )
    initial = tracked_param.detach().clone()
    elapsed = 0.
    first = iteration + 1
    stop = iteration + iterations
    warmup_iters = int(runner.get('critic_warmup_iters', 0)) if ((is_graceful_dir or is_graceful_warm or is_rough_slope_warm) and not resume) else 0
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
            if is_run9:
                env.run9_iteration = iteration + 1 - 5500
            start = time.monotonic()
            totals = torch.zeros(10, device=env.device)
            reward_totals.zero_()
            anchor_rms_sum = 0.
            with torch.no_grad():
                for _ in range(steps):
                    if anchor_actor is not None:
                        env.anchor_action = anchor_actor(obs)
                        diff = policy.actor(obs) - env.anchor_action
                        if hasattr(env, 'current_terrain_col'):
                            flat_m = env.current_terrain_col <= 1
                            if flat_m.any():
                                anchor_rms_sum += float(diff[flat_m].square().mean().sqrt().item())
                        else:
                            anchor_rms_sum += float(diff.square().mean().sqrt().item())
                    action = algo.act(obs, critic, env.run9_flat_mask()) if is_run9 else algo.act(obs, critic)
                    obs, critic, reward, done, info = env.step(action)
                    if is_himloco:
                        algo.record_next_frame(obs, done)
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
            if is_run8:
                # 以 A3300 为时间原点，中断后继续原有对称权重进度。
                extra = iteration + 1 - runner['base_iteration']
                algo.symmetry_coef = symmetry_weight(extra) if mirror else 0.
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
            if is_run8 or is_run9:
                metrics.update(symmetry_coef=algo.symmetry_coef, symmetry_loss=algo.last_symmetry_loss,
                               symmetry_weighted=algo.symmetry_coef * algo.last_symmetry_loss)
            if is_run8:
                metrics['direction'] = env.run8_direction_metrics()
            if is_run9:
                metrics.update(anchor_loss=algo.last_anchor_loss, anchor_fraction=algo.last_anchor_fraction,
                               anchor_weighted=algo.anchor_coef * algo.last_anchor_loss, run9=env.run9_metrics())
            if is_graceful and hasattr(env, 'clearance'):
                moving_mask = env._moving()
                if moving_mask.any():
                    peaks_mm = env.clearance[moving_mask].amax(dim=1) * 1000.
                    metrics['mean_peak_mm'] = float(peaks_mm.mean().item())
                    metrics['min_peak_mm'] = float(peaks_mm.amin(dim=1).mean().item())
                metrics['std_mean'] = float(policy.std.mean().item())
                if hasattr(env, 'terrain_levels'):
                    metrics['terrain_level_mean'] = float(env.terrain_levels.float().mean().item())
                    metrics['terrain_level_max'] = int(env.terrain_levels.max().item())
                if hasattr(env, 'terrain_group_metrics'):
                    metrics['terrain_groups'] = env.terrain_group_metrics()
                if hasattr(env, 'flat_posture_metrics'):
                    metrics['flat_posture'] = env.flat_posture_metrics()
                if is_himloco:
                    metrics['him_vel_loss'] = float(algo.last_vel_loss)
                    metrics['him_swap_loss'] = float(algo.last_swap_loss)
                if anchor_actor is not None:
                    metrics['anchor_rms'] = anchor_rms_sum / steps
            print(json.dumps(metrics, allow_nan=False), file=log, flush=True)
            if iteration == first or iteration % train['runner']['save_interval'] == 0 or (iteration >= stop and elapsed >= seconds):
                checkpoint = output / f'model_{iteration}.pt'
                pending = checkpoint.with_suffix('.pt.tmp')
                ckpt = dict(policy=policy.state_dict(), optimizer=algo.optimizer.state_dict(),
                            iteration=iteration, command_level=env.command_level)
                if is_himloco:
                    ckpt['him_optimizer'] = algo.him_optimizer.state_dict()
                torch.save(ckpt, pending)
                pending.replace(checkpoint)
                print('Saved', checkpoint, flush=True)
    assert not torch.equal(initial, tracked_param)
    export_student(policy.actor, cfg, output / 'bundle', obs[:64], iteration)
    print('Training complete', iteration, elapsed, flush=True)
