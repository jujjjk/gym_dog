# Copyright (c) 2026-2027 zh
"""A3300 精修环境，按脚下地形分配指令并记录分段方向误差。"""

import torch

from .amp_cts_env import yaw_from_quat
from .blind_env import GracefulFastRealIdRobot
from .rough_slope_env import RoughSlopeCfg, RoughSlopeRobot


class Run8Cfg(RoughSlopeCfg):
    class commands(RoughSlopeCfg.commands):
        # 每行依次为直行、横移、转向、复合、站立。碎石沿用原采样。
        flat_mix = [.30, .20, .10, .25, .15]
        slope_mix = [.40, .20, .05, .25, .10]
        stair_mix = [.50, .05, .05, .35, .05]

    class rough_slope_terrain(RoughSlopeCfg.rough_slope_terrain):
        high_stair_fraction = .70

    class rewards(RoughSlopeCfg.rewards):
        yaw_tracking_sigma = .10
        flat_orientation = -10.
        asphalt_orientation = -9.

        class scales(RoughSlopeCfg.rewards.scales):
            tracking_ang_vel = 1.65
            line_tracking = .85


class Run8Robot(RoughSlopeRobot):
    def _get_env_origins(self):
        super()._get_env_origins()
        terrain = self.cfg.rough_slope_terrain
        if terrain.curriculum_enabled and not self.cfg.env.test:
            ids = (self.terrain_types >= 7).nonzero().flatten()
            # 十级中低区间 0..4，中高区间 5..9，保留低台阶起步样本。
            high = torch.rand(len(ids), device=self.device) < terrain.high_stair_fraction
            levels = torch.randint(5, (len(ids),), device=self.device) + high.long() * 5
            self.terrain_levels[ids] = levels
            self.current_terrain_level[ids] = levels
            self._refresh_spawn_origins(ids)

    def _init_buffers(self):
        super()._init_buffers()
        cfg = self.cfg.commands
        self.command_cdf = self.commands.new_tensor([cfg.flat_mix, cfg.slope_mix, cfg.stair_mix]).cumsum(1)
        self.direction_totals = self.commands.new_zeros(2, 4)

    def _resample_commands(self, env_ids):
        if not len(env_ids):
            return
        if self.command_override is not None:
            GracefulFastRealIdRobot._resample_commands(self, env_ids)
            return

        # 重置过程中 current_terrain_col 尚未刷新，按出生后的机身位置取列。
        _, col = self._cell_coords_from_xy(self.root_states[env_ids, :2])
        GracefulFastRealIdRobot._resample_commands(self, env_ids[col == 3])
        ids = env_ids[col != 3]
        col = col[col != 3]
        n = len(ids)
        cfg = self.cfg.commands
        stair = col >= 7
        group = (col >= 4).long() + stair.long()
        kind = (torch.rand(n, 1, device=self.device) >= self.command_cdf[group, :4]).sum(1)
        straight, lateral, turn, mixed = (kind == i for i in range(4))

        vx, vy, wz = [self._uniform((n,), self.command_ranges[key])
                      for key in ('lin_vel_x', 'lin_vel_y', 'ang_vel_yaw')]
        replay = torch.rand(n, device=self.device) < cfg.axis_replay_probability
        ix = torch.randint(len(self.forward_speeds), (n,), device=self.device)
        iy = torch.randint(len(self.lateral_speeds), (n,), device=self.device)
        vx = torch.where(straight & replay & (vx > 0), self.forward_speeds[ix], vx)
        vy = torch.where(lateral & replay, torch.copysign(self.lateral_speeds[iy], vy), vy)
        vx = torch.where(stair, self._uniform((n,), [.35, .85]), vx)
        vy = torch.where(stair, vy * torch.where(mixed, .12, .25) / self.command_ranges['lin_vel_y'][1], vy)
        wz = torch.where(stair, wz * torch.where(mixed, .30, .80) / self.command_ranges['ang_vel_yaw'][1], wz)
        # 纯轴动作严格置零其他两轴，复合样本中仍保留无转向斜走。
        diagonal = torch.rand(n, device=self.device) < cfg.diagonal_fraction
        axes = torch.stack((straight | mixed, lateral | mixed, turn | (mixed & ~diagonal)), dim=1)
        cmd = torch.stack((vx, vy, wz), dim=1)
        minimum = cmd.new_tensor([cfg.min_planar_speed_m_s, cfg.min_planar_speed_m_s, cfg.min_yaw_speed_rad_s])
        cmd = torch.where(mixed[:, None], cmd, torch.copysign(torch.maximum(cmd.abs(), minimum), cmd))
        self.commands[ids, :3] = cmd * axes
        self.line_origin[ids] = self.root_states[ids, :2]
        self.line_heading[ids] = yaw_from_quat(self.root_states[ids, 3:7])
        self.velocity_error.reset(ids)
        self.velocity_drift[ids] = 0.
        self.line_motion.reset(ids)
        self.last_line_pose[ids] = 0.

    def _reward_orientation(self):
        cfg = self.cfg.rewards
        col = self.current_terrain_col
        scale = torch.where(col < 2, cfg.flat_orientation,
                            torch.where(col == 2, cfg.asphalt_orientation, cfg.scales.orientation))
        return super()._reward_orientation() * (scale / cfg.scales.orientation)

    def _update_line_tracking(self):
        super()._update_line_tracking()
        # 在换档或重置前，取入段航向坐标系中的逐拍位移和整段净偏移。
        vx, vy, wz = self.commands[:, :3].unbind(1)
        forward = (vx > 0) & (vy == 0) & (wz == 0)
        lateral = (vy != 0) & (vx == 0) & (wz == 0)
        speed = torch.stack((vx, vy), dim=1).norm(dim=1)
        line = (speed > 0) & (wz == 0)
        x, y, yaw = self.last_line_pose.unbind(1)
        cross = (vx * y - vy * x) / speed.clamp_min(1.e-4)
        velocity = self.line_motion.window[:, self.line_motion.head, :2] / self.dt
        values = torch.stack((velocity[:, 1], velocity[:, 0], yaw, cross), dim=1).abs()
        masks = torch.stack((forward, lateral, line, line), dim=1)
        self.direction_totals[0] += (values * masks).sum(0)
        self.direction_totals[1] += masks.sum(0)

    def run8_direction_metrics(self):
        """按指令类别统计本轮平均绝对误差，同时输出有效采样数。"""
        names = ('forward_vy_m_s', 'lateral_vx_m_s', 'heading_rad', 'cross_track_m')
        sums, counts = self.direction_totals
        means = (sums / counts.clamp_min(1)).tolist()
        samples = counts.long().tolist()
        self.direction_totals.zero_()
        return dict(zip(names, means), samples=dict(zip(names, samples)))
