# Copyright (c) 2026-2027 zh
"""训练用批量航向保持，仅使用策略可见的惯导数据，不使用真实姿态或位置。"""

import math
import torch


class HeadingHold:
    def __init__(self, commands, dt, cfg):
        self.dt, self.cfg = dt, cfg
        self.alpha = 1. - math.exp(-dt / .06)
        self.error, self.integral, self.delta, self.kp, self.max_delta = commands.new_zeros(5, len(commands))
        self.max_delta.fill_(.16)
        self.enabled, self.moving = self.error.new_zeros((2, len(commands)), dtype=torch.bool)

    def reset(self, ids):
        self.enabled[ids] = torch.rand(len(ids), device=ids.device) < self.cfg.probability
        self.kp[ids] = self.kp.new_empty(len(ids)).uniform_(*self.cfg.kp)
        bounds = getattr(self.cfg, 'max_delta', (.16, .16))
        self.max_delta[ids] = self.max_delta.new_empty(len(ids)).uniform_(*bounds)
        self.error[ids] = self.integral[ids] = self.delta[ids] = 0.
        self.moving[ids] = False

    def step(self, cmd, gyro, gravity):
        gy, gz = gravity[:, 1], gravity[:, 2]
        rate = -(gyro[:, 1] * gy + gyro[:, 2] * gz) / (gy.square() + gz.square()).clamp_min(.25)
        active = self.enabled & (cmd[:, 2] == 0.) & (cmd[:, :2].norm(dim=1) > .05)
        err = self.error - rate * self.dt
        self.error = torch.atan2(err.sin(), err.cos()) * (active & self.moving)
        self.moving = active
        pd = self.kp * self.error - .06 * rate
        integrate = ((pd + self.integral).abs() < self.max_delta) | (self.error * self.integral < 0.)
        self.integral = (self.integral + .5 * self.dt * self.error * integrate).clamp(-.07, .07) * active
        self.delta = torch.lerp(self.delta, (pd + self.integral).clamp(-self.max_delta, self.max_delta), self.alpha) * active
        return cmd[:, 2] + self.delta
