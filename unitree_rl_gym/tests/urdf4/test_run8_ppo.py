# Copyright (c) 2026-2027 zh
"""
内容：
    用本机 URDF 正运动学和策略梯度核对 run8 镜像约束。

用法：
    PYTHONPATH=unitree_rl_gym:rsl_rl python -m unittest discover -s unitree_rl_gym/tests/urdf4 -p test_run8_ppo.py
"""

from pathlib import Path
import unittest
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn

from legged_gym.algorithms.run8_ppo import Run8PPO, mirror_actions, mirror_observations, symmetry_weight


def foot_position(robot, leg, angles):
    position, rotation = np.zeros(3), np.eye(3)
    for name, angle in zip(('hip_joint', 'thigh_joint', 'calf_joint', 'foot_fixed'), (*angles, 0.)):
        joint = robot.find(f"joint[@name='{leg}_{name}']")
        origin = joint.find('origin')
        position += rotation @ np.fromstring(origin.attrib['xyz'], sep=' ')
        rotation = rotation @ Rotation.from_euler('xyz', np.fromstring(origin.attrib['rpy'], sep=' ')).as_matrix()
        if joint.attrib['type'] == 'revolute':
            axis = np.fromstring(joint.find('axis').attrib['xyz'], sep=' ')
            rotation = rotation @ Rotation.from_rotvec(axis * angle).as_matrix()
    return position


class Run8MirrorTest(unittest.TestCase):
    def test_urdf(self):
        robot = ElementTree.parse(Path(__file__).resolve().parents[2] / 'resources/robots/urdf4/urdf/urdf4_rs01.urdf')
        angles = torch.linspace(-1.4, 1.8, 12).reshape(4, 3)
        mirrored = mirror_actions(angles)
        legs = ['FL', 'FR', 'RL', 'RR']
        for i, leg in enumerate(legs):
            original = foot_position(robot, legs[i ^ 1], angles[i ^ 1].numpy())
            actual = foot_position(robot, leg, mirrored[i].numpy())
            np.testing.assert_allclose(actual, original * [1, -1, 1], atol=2e-6)

    def test_history(self):
        obs = torch.arange(1., 1801.).reshape(2, 900)
        frames = obs.view(2, 20, 45)
        mirrored = mirror_observations(obs).view_as(frames)
        signs = torch.tensor([-1, 1, -1, 1, -1, 1, 1, -1, -1])
        self.assertTrue(torch.equal(mirrored[..., :9], frames[..., :9] * signs))
        joints = frames[..., 9:].reshape(2, 20, 3, 4, 3)
        self.assertTrue(torch.equal(mirrored[..., 9:].reshape_as(joints), -joints[..., [1, 0, 3, 2], :]))
        self.assertTrue(torch.equal(mirror_observations(mirrored.reshape_as(obs)), obs))

    def test_gradient(self):
        policy = nn.Module()
        policy.actor = nn.Linear(900, 12)
        algo = Run8PPO(policy)
        obs = torch.ones(3, 900)
        mean = policy.actor(obs)
        mean.retain_grad()
        algo._symmetry_total = torch.zeros(())
        algo.symmetry_coef = 0.
        self.assertFalse(algo.auxiliary_loss(obs, mean).requires_grad)
        algo.symmetry_coef = .3
        loss = algo.auxiliary_loss(obs, mean)
        loss.backward()
        self.assertIsNone(mean.grad)
        self.assertGreater(policy.actor.weight.grad.norm().item(), 0.)
        self.assertAlmostEqual(loss.item(), .15 * algo._symmetry_total.item(), places=6)

    def test_schedule(self):
        self.assertEqual([symmetry_weight(i) for i in [0, 200, 600, 2500]], [0., .1, .3, .3])
