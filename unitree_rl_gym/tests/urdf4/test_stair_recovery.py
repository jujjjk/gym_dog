# Copyright (c) 2026-2027 zh
"""检查楼梯出生、奖励和接触时序，无训练更新。
用法：PYTHONPATH=unitree_rl_gym:rsl_rl python unitree_rl_gym/tests/urdf4/test_stair_recovery.py
"""
import isaacgym
import torch
import legged_gym.envs
from legged_gym.envs.urdf4.rough_slope_env import RoughSlopeCfg, RoughSlopeRobot, RoughSlopeWarm4500PPO
from legged_gym.utils import get_args, task_registry


def main():
    args = get_args()
    args.task = 'stair_recovery_test'
    args.headless = True
    args.num_envs = 300
    cfg = RoughSlopeCfg()
    cfg.seed = 1
    cfg.init_state.low_probability = 0.
    cfg.rough_slope_terrain.mid_stair_fraction = 1.
    task_registry.register(args.task, RoughSlopeRobot, cfg, RoughSlopeWarm4500PPO())
    e, _ = task_registry.make_env(args.task, args=args, env_cfg=cfg)
    ids = torch.arange(e.num_envs, device=e.device)
    e.terrain_levels[:] = ids // 10 % 10
    e._refresh_spawn_origins(ids)
    e.reset_idx(ids)
    mid = e.mid_stair.clone()
    print('Mid count', mid.sum(), e.terrain_levels[mid].unique())
    assert mid.sum() == 90
    initial = e.last_stance_gz.clone()
    height = .04 + .12 * e.terrain_levels[mid].float() / 9.
    assert torch.allclose(initial[mid].amax(1) - initial[mid].amin(1), height, atol=1e-5)
    assert e.stair_active[mid].all()
    obs, critic, reward, done, _ = e.step(torch.zeros_like(e.actions))
    assert obs.shape == (300, 900) and critic.shape == (300, 217)
    gz = e.ground_height_at(e.feet_pos[:, :, :2])
    print('Spawn error', (gz[mid] - initial[mid]).abs().max(), 'resets', done[mid].sum())
    assert torch.allclose(gz[mid], initial[mid], atol=1e-5)
    assert not done[mid].any()
    for _ in range(49):
        obs, critic, reward, done, _ = e.step(torch.zeros_like(e.actions))
        assert all(torch.isfinite(x).all() for x in (obs, critic, reward))
    e.current_terrain_col[:3] = 0
    e.stair_active[:3] = False
    e.rough_env[:3] = False
    e.commands[:3, :3] = 0.
    e.commands[:3, 0] = e.commands.new_tensor([.30, .80, 1.50])
    assert torch.allclose(e._target_base_height()[:3], e.commands.new_tensor([.2783, .2722, .2637]), atol=.0001)
    assert torch.allclose(e._desired_peak_clearance()[:3], e.commands.new_tensor([.0614, .0804, .107]))
    e.last_stance_gz[7] = 0.
    e.best_stance[7] = 0.
    e.episode_max_gz[7] = 0.
    e.last_stance_gz[7, :2] = .16
    e._record_stair_progress()
    assert e.episode_max_gz[7] == 0.
    e.last_stance_gz[7] = .16
    e._record_stair_progress()
    assert e.episode_max_gz[7] == .16
    e.last_stance_gz[7] = 0.
    e._record_stair_progress()
    e.last_stance_gz[7] = .16
    e._record_stair_progress()
    assert not e.step_gain[7].any()
    e.stumble_timer[7] = .4
    e.recovery_peak[7] = 0.
    e.stumble_z0[7] = e.feet_pos[7, :, 2] - .10
    e.hit_xy[7] = e.feet_pos[7, :, :2]
    e.foot_contact_mask[7] = False
    mask = torch.zeros_like(e.foot_contact_mask)
    e._update_recovery(mask, mask)
    assert (e.recovery_gain[7] > 0.).all()
    e._update_recovery(mask, mask)
    assert not e.recovery_gain[7].any()
    e.stumble_gz0[7] = 0.
    e.foot_contact_mask[7] = True
    e._update_recovery(mask, e.foot_contact_mask)
    assert not e.stumble_timer[7].any()
    assert (e.recovery_gain[7] == 1.).all()
    e.current_terrain_col[7:10] = e.terrain_types[7:10]
    e.current_terrain_level[7:10] = 9
    e.last_stance_gz[7:10] = 0.
    e.commands[7:10, :3] = 0.
    e.commands[7:10, 0] = .35
    hit = mask.clone()
    hit[7:10, 0] = True
    e._update_stair_mode(mask, hit)
    assert torch.allclose(e._desired_peak_clearance()[7:10], e.commands.new_tensor([.20, .20, .11]))
    e.last_stance_gz[7, 0] = .16
    for _ in range(39):
        e._update_stair_mode(mask, mask)
    assert e.stair_active[7:10].all()
    e._update_stair_mode(mask, mask)
    assert e.stair_active[7] and not e.stair_active[8:10].any()
    e.last_stance_gz[7] = .16
    for _ in range(39):
        e._update_stair_mode(mask, mask)
    assert e.stair_active[7]
    e._update_stair_mode(mask, mask)
    assert e._is_flat_surface()[7]
    assert abs(e._target_base_height()[7] - .27772) < .0001
    print('Stair checks passed')


if __name__ == '__main__':
    main()
