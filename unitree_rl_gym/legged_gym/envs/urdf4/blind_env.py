# Copyright (c) 2026-2027 zh
"""纯本体学生使用原生反馈，地形、足端接触和真值速度仅用于训练。"""

import torch
from isaacgym import gymtorch

from .amp_mixed_terrain import MixedTerrainRobot
from .amp_rough_env import Urdf4AMPRoughRobot
from .urdf4_omni_env import Urdf4OmniRobot
from .amp_cts_env import yaw_from_quat
from .path_tracking import rotate_xy, wrap


class BlindRobot(Urdf4OmniRobot):
    _create_ground_plane = MixedTerrainRobot._create_ground_plane
    _get_env_origins = MixedTerrainRobot._get_env_origins
    ground_height_at = Urdf4AMPRoughRobot.ground_height_at

    def _init_buffers(self):
        self.low_start = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.held = torch.zeros_like(self.low_start)
        self.hold_probability = torch.zeros(self.num_envs, device=self.device)
        self.peak_power = torch.zeros_like(self.hold_probability)
        self.peak_effort = torch.zeros_like(self.hold_probability)
        super()._init_buffers()
        self.line_origin = self.root_states[:, :2].clone()
        self.line_heading = torch.zeros_like(self.hold_probability)
        self.low_pose = self.dof_pos.new_tensor(self.cfg.init_state.low_pose)

    def _randomize_episode(self, env_ids):
        super()._randomize_episode(env_ids)
        self.held[env_ids] = False
        if not self.cfg.env.test:
            # 每个机器人共用一条通信时钟，5 ms 响应步对应 4 或 8 个延迟槽。
            ticks = torch.randint(1, 3, (len(env_ids), 1), device=self.device)
            self.delay_steps[env_ids] = ticks * 4
            self.hold_probability[env_ids] = self._uniform((len(env_ids),), self.cfg.domain_rand.hold_probability)

    def _reset_dofs(self, env_ids):
        init = self.cfg.init_state
        low = torch.rand(len(env_ids), device=self.device) < init.low_probability
        self.low_start[env_ids] = low
        q = torch.where(low[:, None], self.low_pose, self.default_dof_pos)
        if not self.cfg.env.test:
            q = q + torch.empty_like(q).uniform_(-init.reset_dof_position_noise_rad, init.reset_dof_position_noise_rad)
        self.dof_pos[env_ids] = q
        self.dof_vel[env_ids] = 0.
        self.position_target[env_ids] = q
        self.response_target[env_ids] = q
        self.delay_buffer[:, env_ids] = q
        self.target_rate[env_ids] = 0.
        self.raw_pd_torques[env_ids] = 0.
        self.motor_torques[env_ids] = 0.
        ids = env_ids.int()
        self.gym.set_dof_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.dof_state), gymtorch.unwrap_tensor(ids), len(ids))

    def _reset_root_states(self, env_ids):
        low_ids = env_ids[self.low_start[env_ids]]
        self.env_origins[env_ids, 2] = self.ground_height_at(self.env_origins[env_ids, :2])
        self.env_origins[low_ids, 2] += self.cfg.init_state.low_height - self.cfg.init_state.pos[2]
        super()._reset_root_states(env_ids)

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        self.commands[env_ids[self.low_start[env_ids]], :3] = 0.

    def _resample_commands(self, env_ids):
        cfg = self.cfg.commands
        if self.command_override is not None:
            self.commands[env_ids, :3] = self.command_override[env_ids]
        else:
            # 非零指令和停车分开抽样，小指令映射到可辨识的起步区间。
            n = len(env_ids)
            axis = torch.randint(0, 3, (n,), device=self.device)
            single = torch.rand(n, device=self.device) < cfg.single_axis_probability
            frontier = torch.rand(n, device=self.device) < cfg.frontier_probability
            level = torch.where(frontier, 1., self.command_level)
            ranges = self.command_ranges
            cmd = torch.stack([self._uniform((n,), ranges[name]) for name in
                               ('lin_vel_x', 'lin_vel_y', 'ang_vel_yaw')], dim=1)
            cmd *= level[:, None]
            one_axis = torch.nn.functional.one_hot(axis, 3).bool()
            cmd *= one_axis | ~single[:, None]
            minimum = cmd.new_tensor([cfg.min_planar_speed_m_s, cfg.min_planar_speed_m_s, cfg.min_yaw_speed_rad_s])
            cmd = torch.where(one_axis & (cmd.abs() < minimum), torch.copysign(minimum, cmd), cmd)
            stop = torch.rand(n, device=self.device) < cfg.stand_probability
            self.commands[env_ids, :3] = cmd * (~stop[:, None])
        self.line_origin[env_ids] = self.root_states[env_ids, :2]
        self.line_heading[env_ids] = yaw_from_quat(self.root_states[env_ids, 3:7])

    def _advance_target(self, actions):
        # 丢拍时原地保持已发送目标、限幅器内部速度以及确认动作，物理与传感器继续推进。
        held = (torch.rand_like(self.hold_probability) < self.hold_probability) & ~self.held
        self.held = held & (self.episode_length_buf > 0)
        prev_action, prev_target, prev_rate = self.actions, self.position_target, self.target_rate
        super()._advance_target(actions)
        mask = self.held[:, None]
        self.actions = torch.where(mask, prev_action, self.actions)
        self.position_target = torch.where(mask, prev_target, self.position_target)
        self.target_rate = torch.where(mask, prev_rate, self.target_rate)
        self.peak_power.zero_()
        self.peak_effort.zero_()

    def _compute_torques(self, actions):
        torque = super()._compute_torques(actions)
        power = (self.motor_torques * self.dof_vel).abs().sum(dim=1)
        self.peak_power = torch.maximum(self.peak_power, power)
        self.peak_effort = torch.maximum(self.peak_effort, self.motor_torques.square().sum(dim=1))
        return torque

    def _frame(self, gyro, gravity, joint_position, joint_velocity, yaw_error_mean):
        return torch.cat((gyro * .25, gravity, self.commands[:, :3] * self.commands_scale,
                          joint_position - self.default_dof_pos, joint_velocity * .05, self.actions), dim=1)

    def check_termination(self):
        trunk = self.contact_forces[:, self.termination_contact_indices].norm(dim=-1).amax(dim=1)
        self.ground_z = self.ground_height_at(self.root_states[:, :2])
        self.height = self.root_states[:, 2] - self.ground_z
        self.time_out_buf[:] = self.episode_length_buf >= self.max_episode_length
        outside = ((self.root_states[:, 0] < -19.5) | (self.root_states[:, 0] > 59.5)
                   | (self.root_states[:, 1].abs() > 19.5))
        self.reset_buf = (self.time_out_buf | outside | (trunk > 1.) | (self.projected_gravity[:, 2] > -.6)
                          | (self.height < self.cfg.rewards.min_base_height_m))

    def _prepare_reward_function(self):
        super()._prepare_reward_function()
        self.reward_components = torch.zeros(len(self.reward_names), device=self.device)
        self.reward_functions = [self._record_term(index, fn) for index, fn in enumerate(self.reward_functions)]

    def _record_term(self, index, fn):
        scale = self.reward_scales[self.reward_names[index]]

        def measured():
            raw = fn()
            self.reward_components[index] = raw.mean() * scale
            return raw

        return measured

    def _reward_base_height(self):
        return (self.height - self.cfg.rewards.base_height_target).square()

    def _reward_electrical_load(self):
        # 机械功率与力矩平方和只作为电源负荷的代理，静止时也计入维持力矩。
        return (self.peak_power / 120.).square() + self.peak_effort / (12. * 6. ** 2)

    def _reward_line_tracking(self):
        # 世界坐标只用于训练评价，惩罚直线运动相对于入段航向的累积漂移。
        xy = rotate_xy(-self.line_heading, self.root_states[:, :2] - self.line_origin)
        command = self.commands[:, :2]
        normal = torch.stack((-command[:, 1], command[:, 0]), dim=1)
        cross = (xy * normal).sum(1) / command.norm(dim=1).clamp(min=.01)
        heading = wrap(yaw_from_quat(self.root_states[:, 3:7]) - self.line_heading)
        return torch.exp(-(cross / .10).square() - (heading / .15).square()) * (self.commands[:, 2] == 0)

    def _reward_diagonal_support(self):
        support = self.get_foot_contact_mask()
        fl, fr, rl, rr = (support[:, self.foot_legs.index(leg)] for leg in ('FL', 'FR', 'RL', 'RR'))
        count = support.sum(1)
        pair = (fl & rr) | (fr & rl)
        # 支撑交接允许短时三足或四足着地，惩罚腾空、单足和同侧或同端双足。
        score = (pair & (count == 2)).float() - (~pair).float()
        return torch.where(self._moving(), score, (count == 4).float())
