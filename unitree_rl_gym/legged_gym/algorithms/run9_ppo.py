# Copyright (c) 2026-2027 zh
"""长楼梯微调阶段使用冻结的 Mirror 5500 约束稳定平地上的策略均值。"""

from copy import deepcopy

import torch

from .run8_ppo import Run8PPO


class Run9PPO(Run8PPO):
    def __init__(self, actor_critic, *, source_checkpoint, anchor_coef, symmetry_coef, **kwargs):
        super().__init__(actor_critic, **kwargs)
        # 续训时也只使用原始 5500 作参考，冻结网络不进入策略优化器和导出图。
        source = torch.load(source_checkpoint, map_location='cpu')['policy']
        self.reference = deepcopy(actor_critic.actor).eval().requires_grad_(False)
        self.reference.load_state_dict({k[6:]: v for k, v in source.items() if k.startswith('actor.')})
        self.anchor_coef = anchor_coef
        self.symmetry_coef = symmetry_coef

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        super().init_storage(num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape)
        self.flat_mask = torch.empty(num_transitions_per_env, num_envs, device=self.device, dtype=torch.bool)

    def act(self, obs, critic_obs, flat_mask):
        # 在环境推进前保存这一拍，避开重置时原地改写的观测和地形。
        self.flat_mask[self.storage.step].copy_(flat_mask)
        return super().act(obs.clone(), critic_obs.clone())

    def auxiliary_loss(self, observations, action_mean):
        mirror = super().auxiliary_loss(observations, action_mean)
        mask = self.flat_mask.flatten()[self.storage.batch_indices]
        with torch.no_grad():
            reference = self.reference(observations)
        errors = (action_mean - reference).square().mean(dim=1)
        total = (errors * mask).sum()
        self._anchor_total += total.detach()
        return mirror + self.anchor_coef * total / mask.sum().clamp_min(1)

    def update(self):
        self._anchor_total = torch.zeros((), device=self.device)
        losses = super().update()
        count = self.flat_mask.sum()
        self.last_anchor_fraction = count.item() / self.flat_mask.numel()
        self.last_anchor_loss = self._anchor_total.item() / (count.clamp_min(1).item() * self.num_learning_epochs)
        return losses
