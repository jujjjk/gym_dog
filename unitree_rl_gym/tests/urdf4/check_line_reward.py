# Copyright (c) 2026-2027 zh
"""
内容：
    验证协调训练的直线奖励方向、转向隔离和落地前速度。
用法：
    PYTHONPATH=unitree_rl_gym:rsl_rl python unitree_rl_gym/tests/urdf4/check_line_reward.py
"""
import isaacgym
import torch
from types import SimpleNamespace

from legged_gym.algorithms.urdf4_blind import BlindStudent, DirectionalStudent
from legged_gym.envs.urdf4.blind_config import CoordinatedCfg, DirectionalPPO
from legged_gym.envs.urdf4.blind_env import CoordinatedRobot
from legged_gym.envs.urdf4.path_tracking import rotate_xy
from legged_gym.envs.urdf4.gait_clock import CycleMean


def main():
    cmd = torch.tensor([[.5, 0., 0.], [-.3, 0., 0.], [0., .2, 0.], [0., -.2, 0.], [.3, .2, 0.]])
    n = len(cmd)
    yaw = torch.linspace(-3., 3., n)
    state = torch.zeros(n, 13)
    state[:, 5], state[:, 6] = (yaw / 2).sin(), (yaw / 2).cos()
    env = SimpleNamespace(cfg=CoordinatedCfg(), commands=cmd, line_origin=torch.zeros(n, 2),
                          line_heading=yaw, root_states=state, line_motion=CycleMean(n, 3, 25, 'cpu'))
    env.episode_length_buf = torch.full((n,), 25)
    env.command_resample_steps = 200
    env.dt = .02
    displacement = cmd[:, :2] * env.cfg.gait.period_s
    normal = torch.stack((-cmd[:, 1], cmd[:, 0]), 1) / cmd[:, :2].norm(dim=1, keepdim=True)

    def score(cross=0., drift=0., heading=0., turn=0., progress=1., combined=False):
        env.line_motion.reset(torch.arange(n))
        state[:, :2] = rotate_xy(yaw, displacement + cross * normal)
        state[:, 5], state[:, 6] = ((yaw + heading) / 2).sin(), ((yaw + heading) / 2).cos()
        env.last_line_pose = torch.zeros(n, 3)
        env.last_line_pose[:, :2] = (1. - progress) * displacement + (cross - drift) * normal
        env.last_line_pose[:, 2] = heading - turn
        period = env.cfg.gait.period_s
        env.velocity_drift = torch.zeros_like(cmd)
        velocity = (progress * displacement + drift * normal) / period
        env.velocity_drift[:, :2] = cmd[:, :2] - rotate_xy(-torch.full((n,), heading), velocity)
        env.velocity_drift[:, 2] = -turn / period
        CoordinatedRobot._update_line_tracking(env)
        line = CoordinatedRobot._reward_line_tracking(env)
        if combined:
            scales = env.cfg.rewards.scales
            return (line * scales.line_tracking
                    + scales.cycle_lin_vel * CoordinatedRobot._reward_cycle_lin_vel(env)
                    + scales.cycle_ang_vel * CoordinatedRobot._reward_cycle_ang_vel(env)
                    + scales.tracking_lin_vel * torch.exp(-env.velocity_drift[:, :2].square().sum(1) / env.cfg.rewards.tracking_sigma)
                    + scales.tracking_ang_vel * torch.exp(-env.velocity_drift[:, 2].square() / env.cfg.rewards.yaw_tracking_sigma))
        return line

    assert torch.allclose(score(), torch.ones(n))
    assert (score(.05, -.02) > score(.05)).all()
    assert (score(.05) > score(.05, .02)).all()
    # 离线较远时，向左右两侧回正的进展都能得到反馈。
    for sign in (-1., 1.):
        recovery = score(sign * .20, -sign * .02, sign * .20, -sign * .05)
        stalled = score(sign * .20, 0., sign * .20, 0.)
        assert (recovery > stalled + .10).all()
        assert (score(sign * .20, -sign * .02, combined=True) > score(sign * .20, combined=True)).all()
        assert (score(heading=sign * .20, turn=-sign * .05, combined=True) > score(heading=sign * .20, combined=True)).all()
    assert (score(progress=0.) < 1.e-5).all()
    assert (score(heading=.08, turn=-.04) > score(heading=.08, turn=.04)).all()
    along = score(heading=.20, combined=True)
    drift = displacement.norm(dim=1, keepdim=True) * torch.sin(torch.tensor(.20))
    turned = score(heading=.20, drift=drift, progress=torch.cos(torch.tensor(.20)), combined=True)
    assert (along > turned).all()
    env.episode_length_buf.fill_(201)
    score(progress=1. / 25)
    assert env.cycle_error.abs().max() < 1.e-5
    env.episode_length_buf.fill_(25)
    cmd[:, 2] = .6
    assert (score() == 0.).all()
    assert torch.equal(env.cycle_error, env.velocity_drift)
    cmd.zero_()
    assert torch.allclose(score() * env.cfg.rewards.scales.line_tracking, torch.full((n,), .4))
    env.feet_vel = torch.zeros(n, 4, 3)
    env.feet_pos = torch.zeros_like(env.feet_vel)
    env.prev_down_speed = torch.zeros(n, 4)
    env.prev_foot_contact = torch.zeros(n, 4, dtype=torch.bool)
    contact = torch.zeros_like(env.prev_foot_contact)
    env.get_foot_contact_mask = lambda: contact
    env.ground_height_at = lambda xy: torch.zeros(n, 4)
    env._moving = lambda: torch.ones(n, dtype=torch.bool)
    env.feet_vel[:, 0, 2] = -.95
    landing = CoordinatedRobot._reward_soft_landing
    landing(env)
    env.feet_vel.zero_()
    contact[:, 0] = True
    assert torch.allclose(landing(env), torch.full((n,), .64))
    assert (landing(env) == 0.).all()
    actor = BlindStudent(torch.nn.Sequential(torch.nn.Linear(900, 12)))
    samples = torch.zeros(3, 20, 45)
    samples[0, :6, 33:45] = actor.reference[19, 25]
    samples[1, :6, 33:45] = actor.reference[1, 7]
    samples[1, 0, 6:9] = actor.commands[1] / actor.command_units
    samples[2, :6, 33:45] = actor.reference[19, 12]
    _, gait, phase, _ = actor._step(samples.flatten(1))
    assert gait.tolist() == [19, 1, 19] and phase.tolist() == [0, 7, 0]
    directional = DirectionalStudent(actor, DirectionalPPO.runner.blend)
    public = torch.zeros(7, 900)
    public[:, 6:9] = torch.tensor([[.36, 0., 0.], [1.6, 0., 0.], [-.6, 0., 0.], [0., 0., .15],
                                   [0., 0., 0.], [0., .4, 0.], [0., -.4, 0.]])
    with torch.no_grad():
        before = directional(public)
        directional.residual[-1].bias.fill_(1.)
        change = (directional(public) - before).abs()
    assert torch.count_nonzero(change[:5]) == 0
    assert (change[5:].amax(1) > 0.).all() and change.max() <= .055
    print('Line tracking, touchdown, stand phase and directional isolation checks passed')


if __name__ == '__main__':
    main()
