# Copyright (c) 2026-2027 zh
"""HIMLoco (Hybrid Internal Model) Actor-Critic + PPO for blind rough-terrain/slope locomotion.

架构要点（严格保持 urdf4_blind_v1 导出契约 [1, 900] -> [1, 12]）：
1. HIMEncoder：输入 20 帧历史本体观测 [B, 900]，输出：
   - vel_hat [B, 3]：预测机身三轴线速度（由特权观测 privileged_obs[:, 45:48] 监督）；
   - z_hat   [B, 16]：L2 归一化地形/打滑/动力学隐变量（由下一帧本体观测对比学习 InfoNCE / Swap-Loss 监督）。
2. HIMActor：将当前帧 obs[:, :45] 与 (vel_hat, z_hat) 拼接成 64 维送入 [512, 256, 128] -> 12 MLP。
   训练期对 (vel_hat, z_hat) detach 避免 PPO 梯度污染表征学习（OpenRobotLab HIMLoco 标准稳定做法）；
   导出 ONNX 时 detach 为恒等操作，单文件 student.onnx 直接完成 [1, 900] -> [1, 12]，Jetson 部署零改动！
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal

from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic


def _mlp(in_dim, hidden_dims, out_dim, activation=nn.ELU):
    layers = []
    d = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(d, h))
        layers.append(activation())
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class HIMEncoder(nn.Module):
    def __init__(self, obs_dim=900, hidden_dims=(256, 128), vel_dim=3, latent_dim=16):
        super().__init__()
        self.vel_dim = vel_dim
        self.latent_dim = latent_dim
        self.net = _mlp(obs_dim, hidden_dims, vel_dim + latent_dim)

    def forward(self, obs_history):
        out = self.net(obs_history)
        vel = out[:, :self.vel_dim]
        z = F.normalize(out[:, self.vel_dim:], dim=-1, eps=1e-6)
        return vel, z


class HIMActor(nn.Module):
    """Single nn.Module mapping [B, 900] -> [B, 12]; exports directly via export_student()."""

    def __init__(self, obs_dim=900, frame_dim=45, num_actions=12,
                 encoder_hidden_dims=(256, 128), actor_hidden_dims=(512, 256, 128),
                 vel_dim=3, latent_dim=16):
        super().__init__()
        self.frame_dim = frame_dim
        self.encoder = HIMEncoder(obs_dim, encoder_hidden_dims, vel_dim, latent_dim)
        self.mlp = _mlp(frame_dim + vel_dim + latent_dim, actor_hidden_dims, num_actions)
        with torch.no_grad():
            self.mlp[-1].weight.mul_(0.01)
            self.mlp[-1].bias.zero_()

    def forward(self, obs_history):
        vel, z = self.encoder(obs_history)
        if self.training:
            vel = vel.detach()
            z = z.detach()
        curr = obs_history[:, :self.frame_dim]
        return self.mlp(torch.cat((curr, vel, z), dim=-1))


class HIMTargetEncoder(nn.Module):
    """Training-only next-observation target projector for contrastive HIM representation learning."""

    def __init__(self, frame_dim=45, latent_dim=16):
        super().__init__()
        self.net = _mlp(frame_dim, (128, 64), latent_dim)

    def forward(self, next_frame):
        return F.normalize(self.net(next_frame), dim=-1, eps=1e-6)


class HIMActorCritic(ActorCritic):
    """Drop-in ActorCritic replacement for rsl_rl PPO using HIMActor + asymmetric privileged Critic."""

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        actor_hidden_dims=(512, 256, 128),
        critic_hidden_dims=(512, 256, 128),
        encoder_hidden_dims=(256, 128),
        latent_dim=16,
        activation='elu',
        init_noise_std=0.65,
        **kwargs,
    ):
        super().__init__(
            num_actor_obs=num_actor_obs,
            num_critic_obs=num_critic_obs,
            num_actions=num_actions,
            actor_hidden_dims=list(actor_hidden_dims),
            critic_hidden_dims=list(critic_hidden_dims),
            activation=activation,
            init_noise_std=init_noise_std,
        )
        self.actor = HIMActor(
            obs_dim=num_actor_obs,
            frame_dim=45,
            num_actions=num_actions,
            encoder_hidden_dims=tuple(encoder_hidden_dims),
            actor_hidden_dims=tuple(actor_hidden_dims),
            vel_dim=3,
            latent_dim=int(latent_dim),
        )
        self.target_encoder = HIMTargetEncoder(frame_dim=45, latent_dim=int(latent_dim))
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None

    def update_distribution(self, observations):
        mean = self.actor(observations)
        self.distribution = Normal(mean, mean * 0.0 + self.std)

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()

    def act_inference(self, observations):
        return self.actor(observations)


class HIMPPO(PPO):
    """PPO + HIMLoco estimator update (velocity MSE + symmetric InfoNCE contrastive next-frame loss)."""

    def __init__(
        self,
        actor_critic: HIMActorCritic,
        *,
        him_learning_rate=1e-3,
        vel_loss_coef=1.0,
        swap_loss_coef=1.0,
        him_temperature=0.1,
        **kwargs,
    ):
        super().__init__(actor_critic, **kwargs)
        # Separate optimizer for HIM encoder + target projector so representation learning never
        # interferes with PPO adaptive KL lr schedule.
        ppo_params = list(self.actor_critic.actor.mlp.parameters()) + list(self.actor_critic.critic.parameters()) + [self.actor_critic.std]
        self.optimizer = optim.Adam(ppo_params, lr=self.learning_rate)
        him_params = list(self.actor_critic.actor.encoder.parameters()) + list(self.actor_critic.target_encoder.parameters())
        self.him_optimizer = optim.Adam(him_params, lr=float(him_learning_rate))
        self.vel_loss_coef = float(vel_loss_coef)
        self.swap_loss_coef = float(swap_loss_coef)
        self.him_temperature = float(him_temperature)
        self._next_frames = None
        self._valid_next = None
        self._step_ptr = 0
        self.last_vel_loss = 0.0
        self.last_swap_loss = 0.0

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        super().init_storage(num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape)
        self._next_frames = torch.zeros(num_transitions_per_env, num_envs, 45, device=self.device)
        self._valid_next = torch.zeros(num_transitions_per_env, num_envs, dtype=torch.bool, device=self.device)
        self._step_ptr = 0

    def record_next_frame(self, next_obs, dones):
        if self._step_ptr < self._next_frames.shape[0]:
            self._next_frames[self._step_ptr].copy_(next_obs[:, :45])
            self._valid_next[self._step_ptr].copy_(~dones.bool())
            self._step_ptr += 1

    def update(self):
        # 1. Update HIM encoder (velocity prediction + symmetric InfoNCE contrastive next-frame loss)
        obs_flat = self.storage.observations.flatten(0, 1)
        crit_flat = self.storage.privileged_observations.flatten(0, 1)
        next_flat = self._next_frames.flatten(0, 1)
        valid_flat = self._valid_next.flatten(0, 1)
        vel_gt_flat = crit_flat[:, 45:48]  # scaled base linear velocity (base_vel * 2.0)

        n_samples = obs_flat.shape[0]
        batch_size = max(256, min(2048, n_samples // max(1, self.num_mini_batches)))
        vel_losses = []
        swap_losses = []
        self.actor_critic.actor.encoder.train()
        self.actor_critic.target_encoder.train()
        for _ in range(min(3, self.num_learning_epochs)):
            perm = torch.randperm(n_samples, device=self.device)
            for start in range(0, n_samples, batch_size):
                idx = perm[start:start + batch_size]
                if idx.numel() < 32:
                    continue
                vel_hat, z_t = self.actor_critic.actor.encoder(obs_flat[idx])
                vel_loss = F.mse_loss(vel_hat, vel_gt_flat[idx])

                # Contrastive next-state loss on non-terminal transitions
                v_mask = valid_flat[idx]
                if v_mask.sum() >= 32:
                    z_src = z_t[v_mask]
                    z_tgt = self.actor_critic.target_encoder(next_flat[idx][v_mask])
                    # Subsample to <= 512 for O(B^2) cosine similarity speed
                    if z_src.shape[0] > 512:
                        z_src = z_src[:512]
                        z_tgt = z_tgt[:512]
                    logits = (z_src @ z_tgt.T) / self.him_temperature
                    labels = torch.arange(logits.shape[0], device=self.device)
                    swap_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
                else:
                    swap_loss = torch.zeros((), device=self.device)

                loss = self.vel_loss_coef * vel_loss + self.swap_loss_coef * swap_loss
                self.him_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor_critic.actor.encoder.parameters())
                    + list(self.actor_critic.target_encoder.parameters()),
                    self.max_grad_norm,
                )
                self.him_optimizer.step()
                vel_losses.append(float(vel_loss.item()))
                swap_losses.append(float(swap_loss.item()))

        self.last_vel_loss = sum(vel_losses) / max(1, len(vel_losses))
        self.last_swap_loss = sum(swap_losses) / max(1, len(swap_losses))
        self._step_ptr = 0

        # 2. Standard PPO actor-critic update (with encoder outputs detached in HIMActor.forward)
        return super().update()
