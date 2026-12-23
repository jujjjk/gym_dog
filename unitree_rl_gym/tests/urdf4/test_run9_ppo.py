# Copyright (c) 2026-2027 zh
"""
内容：
    CPU 验证 Run9 平地掩码的时序、打乱和锚定梯度。

用法：
    PYTHONPATH=unitree_rl_gym:rsl_rl python -m unittest discover -s unitree_rl_gym/tests/urdf4 -p test_run9_ppo.py
"""

import tempfile
import unittest
from pathlib import Path

import torch
from rsl_rl.modules import ActorCritic

from legged_gym.algorithms.run9_ppo import Run9PPO


class Run9PPOTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        policy = ActorCritic(900, 217, 12, actor_hidden_dims=[8], critic_hidden_dims=[8])
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'model_5500.pt'
            torch.save({'policy': policy.state_dict()}, source)
            self.algo = Run9PPO(policy, source_checkpoint=source, anchor_coef=.05, symmetry_coef=0.,
                                num_mini_batches=3, num_learning_epochs=2)
        self.algo.init_storage(4, 3, [900], [217], [12])
        with torch.no_grad():
            policy.actor[-1].bias.add_(1.)

    def test_shuffle(self):
        a = self.algo
        with torch.no_grad():
            for tick in range(3):
                obs, critic = torch.zeros(4, 900), torch.zeros(4, 217)
                obs[:, 0] = critic[:, 0] = torch.arange(4) + tick * 4
                mask = obs[:, 0] % 3 == 1
                a.act(obs, critic, mask)
                obs.zero_()
                critic.zero_()
                mask.zero_()
                a.process_env_step(torch.ones(4), torch.zeros(4), {})
        order = []
        for obs, critic, *_ in a.storage.mini_batch_generator(3, 2):
            order.extend(obs[:, 0].tolist())
            torch.testing.assert_close(obs[:, 0], critic[:, 0])
            torch.testing.assert_close(a.flat_mask.flatten()[a.storage.batch_indices], obs[:, 0] % 3 == 1)
        self.assertEqual(sorted(order), sorted(list(range(12)) * 2))
        self.assertNotEqual(order[:12], list(range(12)))

    def test_gradient(self):
        a = self.algo
        a.flat_mask.zero_()
        a.flat_mask[0, 1] = True
        a.storage.batch_indices = torch.tensor([4, 6, 1, 9])
        obs = torch.randn(4, 900)
        mean = a.actor_critic.actor(obs)
        mean.retain_grad()
        a._anchor_total = torch.zeros(())
        a._symmetry_total = torch.zeros(())
        loss = a.auxiliary_loss(obs, mean)
        self.assertAlmostEqual(loss.item(), .05, places=6)
        loss.backward()
        self.assertTrue(all(not p.requires_grad for p in a.reference.parameters()))
        self.assertGreater(mean.grad[2].norm().item(), 0.)
        self.assertEqual(mean.grad[[0, 1, 3]].norm().item(), 0.)
        a.flat_mask.zero_()
        self.assertEqual(a.auxiliary_loss(obs, mean).item(), 0.)
