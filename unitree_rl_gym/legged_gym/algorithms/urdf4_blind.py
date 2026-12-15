# Copyright (c) 2026-2027 zh
"""从历史动作识别对角步态进度，PPO 用本体反馈学习全向动作修正。"""

from pathlib import Path
from copy import deepcopy

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / 'zhenji/mydog_ros2_ws/src/mydog_policy'


def gait_bank():
    """只取历史演示的指令和动作。每条指令用末段三个完整周期的均值消除瞬时噪声。"""
    with np.load(PACKAGE / 'test/data/urdf4_lzc2_flat_omni.npz') as demo:
        commands = torch.from_numpy(demo['user_command'][::300].copy())
        actions = torch.from_numpy(demo['action'].reshape(20, 300, 12))
    periods = (25, 23, 26, 25, 26, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 24, 25, 25, 24, 25)
    history, next_action = [], []
    for row, period in zip(actions, periods):
        cycle = row[-3 * period:].reshape(3, period, 12).mean(0)
        indices = torch.arange(26) % period
        history.append(torch.stack([cycle[(indices - lag) % period] for lag in range(1, 7)], dim=1))
        next_action.append(cycle[indices])
    reference = torch.stack(history)
    actions = torch.stack(next_action)
    # 同一轴上的两个速度按六帧相似度对齐，提取改变步幅的方向。
    slopes = torch.zeros_like(actions)
    for slow, fast in ((0, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)):
        alignment = torch.cdist(reference[fast].flatten(1), reference[slow].flatten(1)).argmin(1)
        span = (commands[fast] - commands[slow]).abs().sum()
        slopes[fast] = (actions[fast] - actions[slow, alignment]) / span
    return commands, reference, actions, slopes


class BlindStudent(nn.Module):
    """所有参考动作随网络导出，推理只读 20 帧传感器、命令和动作历史。"""

    def __init__(self, residual):
        super().__init__()
        self.residual = residual
        nn.init.zeros_(residual[-1].weight)
        nn.init.zeros_(residual[-1].bias)
        commands, history, actions, slopes = gait_bank()
        self.register_buffer('commands', commands)
        self.register_buffer('reference', history)
        self.register_buffer('actions', actions)
        self.register_buffer('slopes', slopes)
        self.register_buffer('command_units', torch.tensor([.5, .5, 4.]))
        self.register_buffer('distance_scale', torch.tensor([2., 3., 1.]))

    def _step(self, public_obs):
        frames = public_obs.reshape(-1, 20, 45)
        command = frames[:, 0, 6:9] * self.command_units
        delta = (command[:, None, :] - self.commands) * self.distance_scale
        # 手柄回中时沿用训练起步阈值，单轴指令只选同轴同向的步态。
        moving = (command[:, :2].square().sum(1) >= .05 ** 2) | (command[:, 2].abs() >= .10)
        single = (command != 0.).long().sum(1) == 1
        same = (torch.sign(command[:, None, :]) == torch.sign(self.commands)).all(2)
        distance = delta.square().sum(-1) + (single[:, None] & ~same).float() * 100.
        closest = distance[:, :-1].argmin(1)
        gait = torch.where(moving, closest, torch.full_like(closest, 19))
        last = frames[:, :6, 33:45]
        error = self.reference[gait] - last[:, None, :, :]
        phase = error.square().sum((2, 3)).argmin(1)
        # 站立没有摆动相位，固定参考帧以消除不同推理后端的近似并列选择。
        phase = torch.where(moving, phase, torch.zeros_like(phase))
        index = gait * 26 + phase
        prior = self.actions.flatten(0, 1)[index]
        extra = ((command - self.commands[gait]) * self.commands[gait].sign()).sum(1, keepdim=True)
        stride = (self.slopes.flatten(0, 1)[index] * extra.clamp(min=0.)).clamp(-.45, .45)
        residual = .65 * torch.tanh(self.residual(public_obs))
        return (prior + stride + residual).clamp(-2.4, 2.4), gait, phase, command

    def forward(self, public_obs):
        return self._step(public_obs)[0]


class CoordinatedStudent(nn.Module):
    """冻结 4900 的步态和反馈，补齐对称与慢档相位轨迹修正，并训练本体协调/轻柔落脚残差。"""

    def __init__(self, baseline):
        super().__init__()
        self.baseline = baseline.requires_grad_(False)
        self.residual = nn.Sequential(nn.Linear(900, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 12))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        # 行顺序为慢前、中前、快前、高速前、倒走、左移、右移、左转。
        offsets = torch.from_numpy(np.load(ROOT / 'unitree_rl_gym/resources/robots/urdf4/swing_offsets.npy'))
        table = torch.zeros_like(baseline.actions)
        table[[0, 2, 1, 4, 6, 8, 10]] = offsets[[0, 1, 2, 4, 5, 6, 7]]
        # 补齐右转(gait 12)：左转(gait 10)左右腿互换并取反，按六帧参考对齐相位，保证左右转向对称。
        perm = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
        mirror_ref10 = (-baseline.reference[10][:, :, perm]).flatten(1)
        align12 = torch.cdist(baseline.reference[12].flatten(1), mirror_ref10).argmin(1)
        table[12] = (-offsets[7][:, perm])[align12]
        # 补齐倒走/横移/转向慢档(3,5,7,9,11)：按六帧参考对齐到对应快档并按速度比缩放，消除切档台阶。
        for slow, fast in ((3, 4), (5, 6), (7, 8), (9, 10), (11, 12)):
            align = torch.cdist(baseline.reference[slow].flatten(1), baseline.reference[fast].flatten(1)).argmin(1)
            scale = baseline.commands[slow].abs().sum() / baseline.commands[fast].abs().sum().clamp(min=1e-6)
            table[slow] = table[fast, align] * scale
        self.register_buffer('table', table)
        self.register_buffer('fast', offsets[3])

    def _feedback(self, public_obs, command):
        return self.residual(public_obs)

    def forward(self, public_obs):
        action, gait, phase, command = self.baseline._step(public_obs)
        offset = self.table.flatten(0, 1)[gait * 26 + phase]
        # 0.5 和 0.8 共用 23 拍动作库。切档时仍按已确认动作找相位，不引入外部时钟。
        ratio = ((command[:, :1] - .5) / .3).clamp(0., 1.)
        forward = (gait == 1).unsqueeze(1)
        correction = torch.where(forward, (1. - ratio) * offset + ratio * self.fast[phase], offset)
        # 横移、倒退和转向在极限档温和衰减至 0.5（保留基础抬腿，不归零），避免过激并保留残差学习空间。
        beyond = (command.abs() - self.baseline.commands[gait].abs()).clamp(min=0.)
        fade = (1. - .5 * (beyond[:, 0:1] / .20 + beyond[:, 1:2] / .15 + beyond[:, 2:3] / .40)).clamp(min=.5)
        correction = torch.where(forward, correction, correction * fade)
        return (action + correction + .22 * torch.tanh(self._feedback(public_obs, command))).clamp(-2.4, 2.4)


class DirectionalStudent(CoordinatedStudent):
    """保留已校准的前进反馈，通过横移指令控制可训练增量。"""

    def __init__(self, baseline, cfg):
        super().__init__(baseline)
        self.anchor = deepcopy(self.residual).requires_grad_(False)
        self.guide = deepcopy(self.residual).requires_grad_(False)
        self.cfg = cfg

    def _feedback(self, public_obs, command):
        vx, vy, wz = command.split(1, dim=1)
        fast = ((vx - .5) / .3).clamp(0., 1.)
        side = (vy.abs() / .2).clamp(max=1.)
        turn = (wz.abs() / .6).clamp(max=1.)
        weight = self.cfg['forward'] * (1. - fast) + self.cfg['fast'] * fast
        weight = weight * (1. - turn) + self.cfg['turn'] * turn
        weight = weight * (1. - side) + self.cfg['side'] * side
        weight = weight * ((vx.abs() + vy.abs()) / .05 + wz.abs() / .10).clamp(max=1.)
        anchor = self.anchor(public_obs)
        prior = anchor * (1. - weight) + self.guide(public_obs) * weight
        delta = torch.tanh(self.residual(public_obs) - anchor)
        feedback = prior + self.cfg['gain'] * side * delta
        # 右移时随着指令幅度逐渐增加原始反馈占比，限制航向漂移。
        right = (-vy / .2).clamp(0., 1.) * self.cfg['right_anchor']
        return feedback * (1. - right) + anchor * right
