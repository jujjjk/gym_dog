# Copyright (c) 2026-2027 zh
"""验证后脚有载拖滑检测、恢复窗口和重置行为。"""

import isaacgym
import torch

from legged_gym.envs.urdf4.amp_transition_env import LoadedSwingRecovery


def test_recovery_requires_loaded_rear_slip_and_distance():
    gate = LoadedSwingRecovery(torch.zeros(1), ('FL', 'FR', 'RL', 'RR'), .02,
                               min_foot_speed_m_s=.08, min_normal_force_n=3.,
                               dwell_s=.06, hold_s=.10, forward_cap_m_s=.34, min_drag_distance_m=.018)
    active = torch.ones(1, dtype=torch.bool)
    contact = torch.ones(1, 4, dtype=torch.bool)
    stance = contact.clone()
    speed = torch.zeros(1, 4, 2)
    load = torch.full((1, 4), 10.)
    speed[0, 0, 0] = .40
    stance[0, 0] = False
    for _ in range(12):
        assert not gate.update(active, contact, stance, speed, load).item()

    stance[0, 2] = False
    speed[0, 2, 0] = .15
    for _ in range(5):
        assert not gate.update(active, contact, stance, speed, load).item()
    assert gate.update(active, contact, stance, speed, load).item()

    speed.zero_()
    for _ in range(4):
        assert gate.update(active, contact, stance, speed, load).item()
    assert not gate.update(active, contact, stance, speed, load).item()

    speed[0, 2, 0] = .35
    for _ in range(3):
        gate.update(active, contact, stance, speed, load)
    gate.reset(torch.tensor([0]))
    assert not gate.update(active, contact, stance, speed, load).item()

    load[0, 2] = 2.9
    for _ in range(12):
        assert not gate.update(active, contact, stance, speed, load).item()
