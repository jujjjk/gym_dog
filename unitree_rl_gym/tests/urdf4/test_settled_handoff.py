# Copyright (c) 2026-2027 zh
"""验证已经踩稳的旧支撑腿不会代替刚落地的对角腿放行。"""

import isaacgym
import torch

from legged_gym.envs.urdf4.amp_transition_env import SettledDiagonalSupport


def test_handoff_requires_recent_and_settled_diagonal():
    gate = SettledDiagonalSupport(torch.zeros(1), ('FL', 'FR', 'RL', 'RR'), .02,
                                  max_foot_speed_m_s=.08, min_normal_force_n=3.,
                                  dwell_s=.04, recent_touchdown_s=.16)
    motion = torch.zeros(1, 4, 2)
    load = torch.full((1, 4), 10.)
    eligible = torch.tensor([True])
    old = torch.tensor([[True, False, False, True]])
    partial = torch.tensor([[True, True, False, True]])
    both = torch.ones((1, 4), dtype=torch.bool)
    for _ in range(12):
        gate.update(old, motion, load, ~eligible)
    assert not gate.update(partial, motion, load, eligible).item()
    motion[0, 2, 0] = .12
    assert not gate.update(both, motion, load, eligible).item()
    motion.zero_()
    assert not gate.update(both, motion, load, eligible).item()
    assert gate.update(both, motion, load, eligible).item()
    gate.reset(torch.tensor([0]))
    assert not gate.update(both, motion, load, eligible).item()
