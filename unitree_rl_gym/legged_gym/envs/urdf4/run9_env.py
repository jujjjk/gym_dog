# Copyright (c) 2026-2027 zh
"""长梯精修环境。路线和课程使用世界坐标，策略只接收本体历史和修正后的指令。"""

import numpy as np
import torch

from .amp_cts_env import yaw_from_quat
from .disturbances import quat_rotate_inverse
from .run8_env import Run8Cfg, Run8Robot
from .run9_heading import HeadingHold
from .run9_terrain import Run9Terrain, Run9TerrainCfg


class Run9Cfg(Run8Cfg):
    rough_slope_terrain = Run9TerrainCfg

    class heading:
        probability = 0.
        kp = [1.6, 2.4]
        max_delta = [.14, .20]

    class gait(Run8Cfg.gait):
        max_peak_stairs_m = .215

    class rewards(Run8Cfg.rewards):
        flat_orientation = -12.5
        downhill_roll = -11.
        downhill_rate = -.38
        downhill_landing = -2.5
        slope_sigma = .10


def crossed_steps(x, first, tread, count):
    return torch.minimum(((x - first) / tread).floor().add(1).clamp_min(0.), count)


def route_budget(distance, speed, combined):
    # 包含起步缓冲、过末阶和恢复，慢速长梯按距离延长。
    return torch.maximum(30. + 15. * combined, 2.5 + 1.3 * distance / speed.clamp_min(.2))


class Run9Robot(Run9Terrain, Run8Robot):
    def _terrain_friction(self, mu_eff):
        col = np.resize(self.cfg.rough_slope_terrain.allocation, self.num_envs)
        mu_eff[col == 0] = np.random.uniform(.55, 1.35, (col == 0).sum())
        mu_eff[col >= 7] = np.random.uniform(.35, 1.5, (col >= 7).sum())

    def _init_buffers(self):
        super()._init_buffers()
        self.on_route = self.terrain_types >= 7
        self.descending = torch.zeros_like(self.on_route)
        self.heading = HeadingHold(self.commands, self.dt, self.cfg.heading)
        self.policy_wz, self.peak_side, self.steps_crossed, self.recovery, self.quiet = self.commands.new_zeros(5, self.num_envs)
        self.deadline = torch.zeros_like(self.episode_length_buf)
        self.outcomes = self.commands.new_zeros(3, 6)

    def _initial_heading(self, env_ids):
        # 起始偏角随可用横向空间收缩，指令射线指向出口内。
        angle = torch.atan2(.5 * self.route_width - .27, (self.route_end - self.env_origins[:, 0]).clamp_min(.1))
        jitter = self._uniform((len(env_ids),), [-1., 1.]) * angle[env_ids].clamp_max(.35)
        return torch.where(self.on_route[env_ids], jitter, super()._initial_heading(env_ids))

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        self.heading.reset(env_ids)
        self.peak_side[env_ids] = self.steps_crossed[env_ids] = self.recovery[env_ids] = self.quiet[env_ids] = 0.
        self.descending[env_ids] = False

    def _commands_due(self):
        start = self.low_start & (self.episode_length_buf == self.command_resample_steps)
        return super()._commands_due() & (~self.on_route | start)

    def _line_elapsed_ticks(self):
        elapsed = self.episode_length_buf - self.low_start.long() * self.command_resample_steps
        return torch.where(self.on_route, elapsed.clamp_min(1), super()._line_elapsed_ticks())

    def _resample_commands(self, env_ids):
        super()._resample_commands(env_ids)
        col = self.terrain_types[env_ids]
        self.deadline[env_ids] = ((20 + 5 * ((col == 4) | (col == 5)).long()) / self.dt).round().long()
        ids = env_ids[col >= 7]
        if self.command_override is None:
            n = len(ids)
            central = torch.rand(n, device=self.device) < .75
            self.commands[ids, 0] = torch.where(central, self._uniform((n,), [.30, .60]), self._uniform((n,), [.20, .85]))
            self.commands[ids, 1:3] = 0.
        distance = self.route_end[ids] - self.env_origins[ids, 0] + .45
        budget = route_budget(distance, self.commands[ids, 0], self.terrain_types[ids] == 8)
        self.deadline[ids] = (budget / self.dt).ceil().long() + self.low_start[ids].long() * self.command_resample_steps

    def _stair_zone(self, row, col):
        x = self.root_states[:, 0]
        first_end = self.route_first + (self.route_n - 1) * self.route_tread
        first = (x >= self.route_first - .45) & (x <= first_end + .35)
        second = (x >= self.route_second - .45) & (x <= self.route_end + .35)
        self.descending = self.on_route & torch.where(self.route_sign > 0, second, first)
        return self.on_route & (first | second)

    def _stair_clearance(self):
        up = (self.route_h + .045).clamp(.085, self.cfg.gait.max_peak_stairs_m)
        down = .075 + .035 * ((self.route_h - .025) / .135).clamp(0., 1.)
        return torch.where(self.descending, down, up)

    def _post_physics_step_callback(self):
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self._refresh_feet()
        super()._post_physics_step_callback()
        self.quiet = (self.quiet + self.dt) * (self.push_force_tensor[:, 0].norm(dim=1) < .5)

    def _episode_timeout(self):
        return torch.zeros_like(self.time_out_buf)

    def check_termination(self):
        super().check_termination()
        x, y = self.root_states[:, 0], self.root_states[:, 1]
        last = self.feet_pos[:, :, 0].amin(1)
        side = torch.maximum((y - self.route_y).abs(), (self.feet_pos[:, :, 1] - self.route_y[:, None]).abs().amax(1))
        self.peak_side = torch.maximum(self.peak_side, side)
        cfg = self.cfg.rough_slope_terrain
        regular_edge = (x > cfg.num_rows * cfg.sub_length_m + cfg.border_m - .5) | (y > self.lane_origin - .5)
        edge = torch.where(self.on_route, (side > .5 * self.route_width) | (x < self.route_first - 3.5), regular_edge)
        steps = sum(crossed_steps(last, start, self.route_tread, self.route_n) for start in (self.route_first, self.route_second))
        self.steps_crossed = torch.maximum(self.steps_crossed, steps)
        self.recovery = (self.recovery + self.dt) * (last > self.route_end) * self.on_route
        supported = self.get_foot_contact_mask().any(1)
        self.finished = (self.recovery >= 1.) & (x > self.route_end + .5) & supported & ~edge & ~self.reset_buf
        self.time_out_buf[:] = ((self.episode_length_buf >= self.deadline) | self.finished) & ~edge & ~self.reset_buf
        self.reset_buf |= edge | self.time_out_buf
        done = self.reset_buf & self.on_route
        kinds = self.terrain_types[:, None] == self.terrain_types.new_tensor([7, 8, 9])
        timeout = done & self.time_out_buf & ~self.finished
        fall = done & ~self.time_out_buf & ~edge
        data = torch.stack((done, self.finished, edge & done, timeout, fall, self.steps_crossed * done), 1)
        self.outcomes += (kinds.float().T @ data)

    def _update_terrain_curriculum(self, env_ids):
        if not self.cfg.rough_slope_terrain.curriculum_enabled or self.cfg.env.test:
            return
        super()._update_terrain_curriculum(env_ids[~self.on_route[env_ids]])
        ids = env_ids[self.on_route[env_ids] & (self.episode_steps[env_ids] >= 2)]
        # 早期学会持续推进，逐步过渡到完整通过且保持方向。
        fraction = min(1., self.run9_iteration / 1500.)
        total = self.route_n[ids] * (1 + (self.terrain_types[ids] == 8).long())
        progress = self.steps_crossed[ids]
        clean = self.peak_side[ids] < (.5 * self.route_width[ids]).clamp_max(1.2 - .7 * fraction)
        passed = self.finished[ids] if fraction == 1. else progress >= 2.8 + fraction * (total - 2.8)
        promote = passed & clean & self.time_out_buf[ids]
        demote = (progress < 2.) | (~self.time_out_buf[ids] & (progress < .5 * total))
        level = self.terrain_levels[ids] + promote.long() - demote.long()
        self.terrain_levels[ids] = torch.where(level >= self.terrain_num_rows, torch.randint_like(level, 5, 10), level.clamp_min(0))
        self._refresh_spawn_origins(ids)

    def compute_observations(self):
        super().compute_observations()
        frame = self.obs_history[:, 0]
        self.policy_wz = self.heading.step(self.commands, frame[:, :3] * 4., frame[:, 3:6])
        frame[:, 8] = self.policy_wz * self.commands_scale[2]
        self.privileged_obs_buf[:, 8] = frame[:, 8]

    def _reward_tracking_ang_vel(self):
        return torch.exp(-(self.policy_wz - self.base_ang_vel[:, 2]).square() / self.cfg.rewards.yaw_tracking_sigma)

    def _reward_tracking_lin_vel(self):
        cfg = self.cfg.rewards
        col = self.current_terrain_col
        sigma = torch.where((col == 4) | (col == 5), cfg.slope_sigma, cfg.tracking_sigma)
        return torch.exp(-(self.commands[:, :2] - self.base_lin_vel[:, :2]).square().sum(1) / sigma)

    def _reward_orientation(self):
        cfg = self.cfg.rewards
        roll = quat_rotate_inverse(self.root_states[:, 3:7], self.local_terrain_normal)[:, 1]
        return super()._reward_orientation() + self.descending * roll.square() * (cfg.downhill_roll / cfg.scales.orientation - 1.)

    def _reward_ang_vel_xy(self):
        cfg = self.cfg.rewards
        return super()._reward_ang_vel_xy() + self.descending * self.base_ang_vel[:, 0].square() * (cfg.downhill_rate / cfg.scales.ang_vel_xy - 1.)

    def _reward_soft_landing(self):
        cfg = self.cfg.rewards
        return super()._reward_soft_landing() * torch.where(self.descending, cfg.downhill_landing / cfg.scales.soft_landing, 1.)

    def run9_flat_mask(self):
        return (self.current_terrain_col <= 1) & (self.quiet >= .5) & (self.projected_gravity[:, 2] < -.98) & (self.base_ang_vel[:, :2].norm(dim=1) < 1.)

    def terrain_group_metrics(self):
        groups = super().terrain_group_metrics()
        for i, name in enumerate(('stairs_up', 'stairs_pair', 'stairs_down')):
            m = self.terrain_types == 7 + i
            count = m.sum()
            groups[name] = dict(n=int(count), lvl=float(self.terrain_levels[m].sum() / count.clamp_min(1)), steps=float(self.steps_crossed[m].sum() / count.clamp_min(1)),
                                outcomes=dict(zip(('total', 'success', 'edge', 'timeout', 'fall', 'steps'), self.outcomes[i].tolist())))
        self.outcomes.zero_()
        return groups

    def run9_metrics(self):
        yaw = yaw_from_quat(self.root_states[:, 3:7])
        direction = torch.stack((yaw.cos(), yaw.sin()), 1)
        normal = self.local_terrain_normal
        dz = -(direction * normal[:, :2]).sum(1) / normal[:, 2].clamp_min(.1)
        speed = self.root_states[:, 7:10]
        horizontal = (speed[:, :2] * direction).sum(1)
        tangent = (horizontal + dz * speed[:, 2]) / (1. + dz.square()).sqrt()
        mask = ((self.current_terrain_col == 4) | (self.current_terrain_col == 5)) & (self.commands[:, 0] > .2)
        values = torch.stack((self.commands[:, 0], self.base_lin_vel[:, 0], horizontal, tangent), 1)
        means = (values * mask[:, None]).sum(0) / mask.sum().clamp_min(1)
        return dict(direction=self.run8_direction_metrics(), hold=float(self.heading.enabled.float().mean()),
                    correction=float(self.heading.delta.abs().mean()), slope_n=int(mask.sum()),
                    slope=dict(zip(('cmd', 'body', 'horizontal', 'tangent'), means.tolist())))
