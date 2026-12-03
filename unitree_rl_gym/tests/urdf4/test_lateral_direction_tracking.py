# Copyright (c) 2026-2027 zh
"""验证纯横移的纵向减速、固定参考线、方向旋转和重置。"""

import isaacgym
import torch

from legged_gym.envs.urdf4.amp_transition_env import LateralDirectionTracking


def test_lateral_tracks_the_entry_line_when_speed_and_sign_change():
    xy = torch.tensor([[0., 0.], [1., 2.]])
    tracker = LateralDirectionTracking(xy, longitudinal_brake_accel_m_s2=.9,
                                       position_gain=1.2, velocity_damping=.2, correction_limit_m_s=.08)
    target = torch.tensor([[0., .2, 0.], [.3, .2, 0.]])
    start = torch.tensor([[-.3, 0., 0.], [-.3, 0., 0.]])
    external = torch.tensor([[-.1, .15, 0.], [.1, .15, 0.]])
    lateral = tracker.ramp(target, start, torch.tensor([.5, .5]), external)
    assert lateral.tolist() == [True, False]
    torch.testing.assert_close(external, torch.tensor([[0., .15, 0.], [.1, .15, 0.]]))

    heading = torch.tensor([torch.pi/2, 0.])
    velocity = torch.zeros_like(xy)
    commands = torch.tensor([[0., .15, .05], [.1, .15, -.05]])
    tracker.update(lateral, xy, heading, heading, velocity, external, commands)
    # 相反方向的侧移仍应收回到进入横移时的原线。
    target[0, 1] = -.2
    lateral = tracker.ramp(target, external.clone(), torch.ones(2), external)
    changed_xy = xy + torch.tensor([[1., -.2], [0., 0.]])
    measured = tracker.update(lateral, changed_xy, heading, heading, velocity, external, commands)
    torch.testing.assert_close(measured, torch.tensor([[.08, .15], [.1, .15]]))
    tracker.reset(torch.tensor([0]))
    measured = tracker.update(lateral, changed_xy, heading, heading, velocity, external, commands)
    torch.testing.assert_close(measured, commands[:, :2])
