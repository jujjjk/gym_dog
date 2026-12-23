# Copyright (c) 2026-2027 zh
"""URDF4 纯本体策略的左右镜像一致性约束。"""

import torch
from rsl_rl.algorithms import PPO


def symmetry_weight(extra_iterations):
    """从 A3300 后的新增轮次计算，续训沿用同一进度。"""
    return min(.30, extra_iterations * .0005)


def mirror_actions(actions):
    """左右换腿，URDF4 的髋、大腿和小腿均需反号。"""
    return -actions.reshape(-1, 2, 2, 3).flip(2).reshape_as(actions)


def mirror_observations(observations):
    """逐帧镜像角速度、重力、指令和三组关节量，保持历史顺序。"""
    frames = observations.reshape(-1, 20, 45)
    mirrored = torch.empty_like(frames)
    mirrored[..., :9] = -frames[..., :9]
    mirrored[..., 1:6:2] = frames[..., 1:6:2]
    mirrored[..., 6] = frames[..., 6]
    mirrored[..., 9:] = mirror_actions(frames[..., 9:])
    return mirrored.reshape_as(observations)


class Run8PPO(PPO):
    """仅在镜像观测分支求导，对照组同样记录原始均方误差。"""

    def auxiliary_loss(self, observations, action_mean):
        with torch.set_grad_enabled(self.symmetry_coef > 0):
            prediction = self.actor_critic.actor(mirror_observations(observations))
            target = mirror_actions(action_mean.detach())
            mse = (prediction - target).square().mean()
        self._symmetry_total += mse.detach()
        return self.symmetry_coef * mse

    def update(self):
        self._symmetry_total = torch.zeros((), device=self.device)
        losses = super().update()
        self.last_symmetry_loss = self._symmetry_total.item() / (self.num_mini_batches * self.num_learning_epochs)
        return losses
