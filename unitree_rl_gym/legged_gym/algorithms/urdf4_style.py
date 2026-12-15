# Copyright (c) 2026-2027 zh
"""冻结分方向策略，用四组独立线性反馈微调前进、后退、横移和转向。"""

import torch
from torch import nn


class StyleStudent(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.source = source.requires_grad_(False)
        # 每组占十二行，组间不共享可学习参数。
        self.residual = nn.Sequential(nn.Linear(900, 48))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, public_obs):
        command = public_obs[:, 6:9] * self.source.baseline.command_units
        vx, vy, wz = command.split(1, dim=1)
        # 单轴在典型慢档达到满权重，复合指令按占比分配同一份动作预算。
        weights = torch.cat((vx.relu() / .18, (-vx).relu() / .15, vy.abs() / .10, wz.abs() / .40), dim=1)
        weights = weights / weights.sum(1, keepdim=True).clamp(min=1.)
        moving = (vx.square() + vy.square() >= .05 ** 2) | (wz.abs() >= .10)
        delta = torch.tanh(self.residual(public_obs).reshape(-1, 4, 12))
        correction = (weights.unsqueeze(2) * delta).sum(1)
        return (self.source(public_obs) + .025 * moving.float() * correction).clamp(-2.4, 2.4)
