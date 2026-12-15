# Copyright (c) 2026-2027 zh
"""检查零增量、按轴隔离梯度、回中和动作上限。

用法：
    PYTHONPATH=unitree_rl_gym:rsl_rl python -m unittest discover -s unitree_rl_gym/tests/urdf4 -p test_style_student.py
"""

import unittest

import torch
from torch import nn

from legged_gym.algorithms.urdf4_blind import BlindStudent, CoordinatedStudent
from legged_gym.algorithms.urdf4_style import StyleStudent


class StyleTest(unittest.TestCase):
    def test_directional_gradients(self):
        source = CoordinatedStudent(BlindStudent(nn.Sequential(nn.Linear(900, 12))))
        actor = StyleStudent(source)
        self.assertFalse(any(p.requires_grad for p in source.parameters()))
        obs = torch.randn(8, 900, generator=torch.Generator().manual_seed(1))
        obs[:, 6:9] = torch.tensor([[.36, 0, 0], [-.30, 0, 0], [0, -.20, 0], [0, 0, .10],
                                    [.80, .30, -.20], [0, 0, 0], [.01, 0, 0], [0, 0, -.01]])
        previous = source(obs)
        output = actor(obs)
        self.assertTrue(torch.equal(output, previous))
        for i in range(4):
            grad, = torch.autograd.grad(output[i].sum(), actor.residual[-1].bias, retain_graph=True)
            active = grad.reshape(4, 12).abs().sum(1).nonzero().flatten().tolist()
            self.assertEqual(active, [i])
        nn.init.constant_(actor.residual[-1].bias, 10.)
        delta = actor(obs) - previous
        self.assertLessEqual(delta.abs().max().item(), .025001)
        self.assertGreater(delta[4].abs().max().item(), .024)
        self.assertTrue(torch.equal(delta[5:], torch.zeros_like(delta[5:])))
