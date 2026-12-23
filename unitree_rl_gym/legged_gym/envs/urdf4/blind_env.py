# Copyright (c) 2026-2027 zh
"""纯本体学生使用原生反馈，地形、足端接触和真值速度仅用于训练。"""

import math

import torch
from isaacgym import gymtorch

from .amp_mixed_terrain import MixedTerrainRobot
from .amp_rough_env import Urdf4AMPRoughRobot
from .urdf4_omni_env import Urdf4OmniRobot
from .amp_cts_env import yaw_from_quat
from .path_tracking import rotate_xy, wrap
from .blind_config import BlindCfg
from .disturbances import quat_rotate_inverse
from .gait_clock import CycleMean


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


class CoordinatedRobot(BlindRobot):
    """只在有效对角支撑中评价摆动腿，真值净空不流入历史观测。"""

    def _get_env_origins(self):
        super()._get_env_origins()
        # 2048 个环境分成四条 32×16 网格，避免同一出生点耗尽 GPU 碰撞对容量。
        families = len(self.cfg.mixed_terrain.origins_xy)
        count = math.ceil(self.num_envs / families)
        columns = math.ceil(math.sqrt(2 * count))
        rows = math.ceil(count / columns)
        cell = torch.arange(self.num_envs, device=self.device) // families
        self.env_origins[:, 0] += ((cell % columns + .5) / columns - .5) * 19.2
        self.env_origins[:, 1] += ((cell // columns + .5) / rows - .5) * 7.2
        self.env_origins[:, 2] = self.ground_height_at(self.env_origins[:, :2])

    def _init_buffers(self):
        super()._init_buffers()
        self.forward_speeds = self.dof_pos.new_tensor(self.cfg.commands.forward_speeds)
        self.lateral_speeds = self.dof_pos.new_tensor(self.cfg.commands.lateral_speeds)
        self.paired_ids = [self.foot_legs.index(leg) for leg in ('FL', 'RR', 'FR', 'RL')]
        self.clearance = self.dof_pos.new_zeros(self.num_envs, self.cfg.gait.peak_window, 4)
        self.split_pair = torch.zeros(self.num_envs, 2, device=self.device, dtype=torch.bool)
        self.line_motion = CycleMean(self.num_envs, 3, round(self.cfg.gait.period_s / self.dt), self.device)
        self.last_line_pose = self.dof_pos.new_zeros(self.num_envs, 3)
        self.prev_down_speed = self.dof_pos.new_zeros(self.num_envs, 4)
        self.prev_foot_contact = torch.ones(self.num_envs, 4, device=self.device, dtype=torch.bool)

    def _resample_commands(self, env_ids):
        super()._resample_commands(env_ids)
        # 只重采纯前进和纯横移的速度大小，保留方向、复合指令与停车比例。
        if self.command_override is None:
            cmd = self.commands[env_ids, :3]
            forward = (cmd[:, 0] > 0.) & (cmd[:, 1] == 0.) & (cmd[:, 2] == 0.)
            replay = torch.rand(len(env_ids), device=self.device) < self.cfg.commands.axis_replay_probability
            choice = torch.randint(len(self.forward_speeds), (len(env_ids),), device=self.device)
            self.commands[env_ids, 0] = torch.where(forward & replay, self.forward_speeds[choice], cmd[:, 0])
            lateral = (cmd[:, 0] == 0.) & (cmd[:, 1] != 0.) & (cmd[:, 2] == 0.)
            choice = torch.randint(len(self.lateral_speeds), (len(env_ids),), device=self.device)
            vy = torch.copysign(self.lateral_speeds[choice], cmd[:, 1])
            self.commands[env_ids, 1] = torch.where(lateral & replay, vy, cmd[:, 1])
            # 复合指令中保留纯斜走；过小的平移分量不单独作为起步指令。
            diagonal = (cmd[:, :2] != 0.).all(1) & (cmd[:, :2].norm(dim=1) >= self.cfg.commands.min_planar_speed_m_s)
            straight = torch.rand(len(env_ids), device=self.device) < self.cfg.commands.diagonal_fraction
            self.commands[env_ids[diagonal & straight], 2] = 0.
        self.velocity_error.reset(env_ids)
        self.velocity_drift[env_ids] = 0.
        self.line_motion.reset(env_ids)
        self.last_line_pose[env_ids] = 0.

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        # 触地和抬腿历史跨越换档，仅在重置机器人的时候清空。
        self.clearance[env_ids] = 0.
        self.split_pair[env_ids] = False
        self.prev_foot_contact[env_ids] = True
        self.prev_down_speed[env_ids] = 0.

    def _post_physics_step_callback(self):
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self._refresh_feet()
        self._update_motion_state()
        self._update_line_tracking()

    def compute_observations(self):
        # 刚执行完的动作按旧指令评分，下一拍观测使用新指令。重置项已单独采样。
        due = self._commands_due()
        self._resample_commands(due.nonzero().flatten())
        super().compute_observations()

    def _commands_due(self):
        return (self.episode_length_buf > 0) & (self.episode_length_buf % self.command_resample_steps == 0)

    def _line_elapsed_ticks(self):
        return (self.episode_length_buf - 1) % self.command_resample_steps + 1

    def _update_line_tracking(self):
        # 入段坐标内逐拍累计真实位移，未满一个周期时只外推已有的位移。
        cfg = self.cfg.rewards
        command = self.commands[:, :2]
        speed = command.norm(dim=1)
        direction = command / speed.clamp(min=1.e-4)[:, None]
        normal = torch.stack((-direction[:, 1], direction[:, 0]), dim=1)
        heading = wrap(yaw_from_quat(self.root_states[:, 3:7]) - self.line_heading)
        xy = rotate_xy(-self.line_heading, self.root_states[:, :2] - self.line_origin)
        pose = torch.cat((xy, heading[:, None]), dim=1)
        delta = pose - self.last_line_pose
        delta[:, 2] = wrap(delta[:, 2])
        self.last_line_pose = pose
        self.line_motion.push(delta)
        motion = self.line_motion.window.sum(dim=1)
        offset = (xy * normal).sum(1)
        drift = (motion[:, :2] * normal).sum(1)
        cross = offset + drift
        predicted = wrap(heading + motion[:, 2])
        error = (cross / cfg.line_tolerance_m).square() + (predicted / cfg.heading_tolerance_rad).square()
        distance = speed * self.cfg.gait.period_s
        progress = ((motion[:, :2] * direction).sum(1) / distance.clamp(min=1.e-4)).clamp(0., 1.)
        # 累积偏差较大时，向目标线回正的一个周期也能得到反馈。
        lateral = (offset * cfg.correction_fraction).clamp(-cfg.cross_correction_m, cfg.cross_correction_m)
        yaw = (heading * cfg.correction_fraction).clamp(-cfg.yaw_correction_rad, cfg.yaw_correction_rad)
        # 在入段系对比整段位移与目标。换档后的首周期只计算已执行拍数，保持周期均值尺度。
        translating = (speed > 0.) & (self.commands[:, 2] == 0.)
        ticks = self._line_elapsed_ticks()
        fraction = (ticks * self.dt / self.cfg.gait.period_s).clamp(max=1.)
        travel = command * self.cfg.gait.period_s - normal * lateral[:, None]
        target = torch.cat((travel, -yaw[:, None]), dim=1)
        line_error = (target * fraction[:, None] - motion) / self.cfg.gait.period_s
        self.cycle_error = torch.where(translating[:, None], line_error, self.velocity_drift)
        correction = ((drift + lateral) / cfg.cross_correction_m).square()
        correction += ((motion[:, 2] + yaw) / cfg.yaw_correction_rad).square()
        straight = progress * (.70 / (1. + error) + .30 / (1. + correction))
        stand = torch.exp(-(heading / .15).square()) * (BlindCfg.rewards.scales.line_tracking / cfg.scales.line_tracking)
        self.line_score = torch.where(speed > 0., straight, stand) * (self.commands[:, 2] == 0.)

    def _reward_line_tracking(self):
        return self.line_score

    def _reward_cycle_lin_vel(self):
        return torch.exp(-self.cycle_error[:, :2].norm(dim=1) / self.cfg.rewards.cycle_lin_vel_sigma_m_s)

    def _reward_cycle_ang_vel(self):
        return torch.exp(-self.cycle_error[:, 2].abs() / self.cfg.rewards.cycle_yaw_rate_sigma_rad_s)

    def _reward_diagonal_support(self):
        score = super()._reward_diagonal_support()
        gait = self.cfg.gait
        feet = self.feet_pos[:, self.paired_ids]
        ground = self.ground_height_at(feet[:, :, :2])
        height = (feet[:, :, 2] - ground - gait.foot_radius_m).clamp(min=0.)
        moving = self._moving()
        self.clearance = self.clearance.roll(1, dims=1)
        self.clearance[:, 0] = height
        self.clearance[:, 0] *= moving[:, None]
        desired = gait.walking_peak_m + gait.forward_peak_gain * self.commands[:, 0].clamp(min=0.)
        desired += self.rough_env * gait.rough_extra_m
        peak_error = (self.clearance.amax(1) - desired[:, None]) / gait.peak_tolerance_m
        # 避免三只脚的高分掩盖拖地的第四只脚，远离目标时也保留反馈。
        foot_score = 1. / (1. + peak_error.square())
        peak = .5 * (foot_score.mean(1) + foot_score.amin(1))
        gap = (height[:, ::2] - height[:, 1::2]).abs()
        pair_error = (gap - gait.pair_deadband_m).clamp(min=0.) / gait.pair_tolerance_m
        sync = torch.exp(-pair_error.square().sum(1))
        # 支撑切换给一拍宽限，同组一脚已着地、另一脚仍在摆动超过一拍才计错位。
        contact = self.get_foot_contact_mask()[:, self.paired_ids]
        split = (contact[:, ::2] != contact[:, 1::2]) & moving[:, None]
        late = (split & self.split_pair).any(1)
        self.split_pair = split
        quality = torch.where(moving & (score > 0.), .50 + .35 * peak + .15 * sync, score)
        return quality - .1 * late.float()

    def _reward_soft_landing(self):
        # 惩罚触地瞬间及贴地减速区的向下砸地速度，引导摆动腿落脚轻柔。
        gait = self.cfg.gait
        contact = self.get_foot_contact_mask()
        touchdown = contact & ~self.prev_foot_contact
        self.prev_foot_contact = contact.clone()
        ground = self.ground_height_at(self.feet_pos[:, :, :2])
        height = (self.feet_pos[:, :, 2] - ground - gait.foot_radius_m).clamp(min=0.)
        near_ground = (~contact) & (height < gait.soft_landing_height_m)
        # 接触求解后足端可能已停止下降，补看接触前一拍。
        down = (-self.feet_vel[:, :, 2]).clamp(min=0.)
        speed = torch.where(touchdown, torch.maximum(self.prev_down_speed, down), down)
        self.prev_down_speed = down
        excess = (speed - gait.soft_landing_vel_m_s).clamp(0., 1.)
        impact = excess.square() * (touchdown.float() + .25 * near_ground.float())
        return impact.sum(dim=1) * self._moving().float()


class GracefulRobot(CoordinatedRobot):
    """无外部时钟、无旧动作库束缚的 Go2 风格高折腿舒展步态训练环境。"""

    def _init_buffers(self):
        super()._init_buffers()
        self.graceful_air_time = torch.zeros(self.num_envs, 4, device=self.device)
        self.graceful_last_contact = torch.ones(self.num_envs, 4, dtype=torch.bool, device=self.device)
        hip_x = {'FL': .215, 'FR': .215, 'RL': -.215, 'RR': -.215}
        self.foot_hip_x = self.dof_pos.new_tensor([hip_x[leg] for leg in self.foot_legs])
        self.calf_dof_ids = [self.dof_names.index(f'{leg}_calf_joint') for leg in self.foot_legs]
        self.calf_sign = torch.sign(self.default_dof_pos[0, self.calf_dof_ids])
        self.foot_x_rel_hip = torch.zeros(self.num_envs, 4, device=self.device)
        self.foot_x_mean = CycleMean(self.num_envs, 4, round(self.cfg.gait.period_s / self.dt), self.device)

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        self.graceful_air_time[env_ids] = 0.
        self.graceful_last_contact[env_ids] = True
        self.foot_x_rel_hip[env_ids] = 0.
        self.foot_x_mean.reset(env_ids)

    def _resample_commands(self, env_ids):
        BlindRobot._resample_commands(self, env_ids)
        if len(env_ids) and self.command_override is None:
            cmd = self.commands[env_ids, :3]
            if self.command_level >= .99:
                forward = (cmd[:, 0] > 0.) & (cmd[:, 1] == 0.) & (cmd[:, 2] == 0.)
                replay = torch.rand(len(env_ids), device=self.device) < self.cfg.commands.axis_replay_probability
                choice = torch.randint(len(self.forward_speeds), (len(env_ids),), device=self.device)
                self.commands[env_ids, 0] = torch.where(forward & replay, self.forward_speeds[choice], cmd[:, 0])
                lateral = (cmd[:, 0] == 0.) & (cmd[:, 1] != 0.) & (cmd[:, 2] == 0.)
                choice = torch.randint(len(self.lateral_speeds), (len(env_ids),), device=self.device)
                vy = torch.copysign(self.lateral_speeds[choice], cmd[:, 1])
                self.commands[env_ids, 1] = torch.where(lateral & replay, vy, cmd[:, 1])
            diagonal = (cmd[:, :2] != 0.).all(1) & (cmd[:, :2].norm(dim=1) >= self.cfg.commands.min_planar_speed_m_s)
            straight = torch.rand(len(env_ids), device=self.device) < self.cfg.commands.diagonal_fraction
            self.commands[env_ids[diagonal & straight], 2] = 0.
        self.velocity_error.reset(env_ids)
        self.velocity_drift[env_ids] = 0.
        self.line_motion.reset(env_ids)
        self.last_line_pose[env_ids] = 0.

    def _compute_foot_x_rel_hip(self):
        rel = self.feet_pos - self.root_states[:, None, :3]
        quat = self.root_states[:, None, 3:7].expand(-1, 4, -1)
        feet_body = quat_rotate_inverse(quat, rel)
        return feet_body[:, :, 0] - self.foot_hip_x[None, :]

    def _foot_clearance(self, paired=False):
        # 机身相对有效净空：扣除机身高于目标值的虚高（封死踩高跷白嫖净空），
        # 同时受世界离地净空上界约束（封死压低机身贴地蹭走白嫖），平地与斜坡均无偏置。
        trunk_ground = self.ground_height_at(self.root_states[:, :2])
        trunk_height = self.root_states[:, 2] - trunk_ground
        excess_base_h = (trunk_height - self.cfg.rewards.base_height_target).clamp(min=0.)
        feet = self.feet_pos[:, self.paired_ids] if paired else self.feet_pos
        ground = self.ground_height_at(feet[:, :, :2])
        world_clr = (feet[:, :, 2] - ground - self.cfg.gait.foot_radius_m).clamp(min=0.)
        return (world_clr - excess_base_h[:, None]).clamp(min=0.)

    def _desired_peak_clearance(self):
        gait = self.cfg.gait
        speed = (self.commands[:, :2].norm(dim=1) + .30 * self.commands[:, 2].abs()).clamp(0., 1.0)
        desired = gait.walking_peak_m + gait.forward_peak_gain * speed + self.rough_env * gait.rough_extra_m
        return desired.clamp(max=gait.max_peak_m)

    def _post_physics_step_callback(self):
        super()._post_physics_step_callback()
        height_paired = self._foot_clearance(paired=True)
        self.clearance = self.clearance.roll(1, dims=1)
        self.clearance[:, 0] = height_paired * self._moving()[:, None].float()
        self.foot_x_rel_hip = self._compute_foot_x_rel_hip()
        self.foot_x_mean.push(self.foot_x_rel_hip)

    def _reward_diagonal_support(self):
        # 纯对角支撑 + 同对角前后腿等高同步 + 惩罚错拍着地
        score = BlindRobot._reward_diagonal_support(self)
        gait = self.cfg.gait
        height = self._foot_clearance(paired=True)
        moving = self._moving()
        gap = (height[:, ::2] - height[:, 1::2]).abs()
        pair_error = (gap - gait.pair_deadband_m).clamp(min=0.) / gait.pair_tolerance_m
        sync = torch.exp(-pair_error.square().sum(1))
        contact = self.get_foot_contact_mask()[:, self.paired_ids]
        split = (contact[:, ::2] != contact[:, 1::2]) & moving[:, None]
        late = (split & self.split_pair).any(1)
        self.split_pair = split
        quality = torch.where(moving & (score > 0.), .65 + .35 * sync, score)
        return quality - .12 * late.float()

    def _reward_feet_clearance(self):
        # 摆动相中段高折腿净空奖励：按水平摆速加权，不干扰起落瞬间，贴地蹭走得 0 分
        contact = self.get_foot_contact_mask()
        height = self._foot_clearance(paired=False)
        v_xy = self.feet_vel[:, :, :2].norm(dim=2)
        swing_w = (~contact).float() * torch.tanh(v_xy / .25)
        desired = self._desired_peak_clearance()
        h_score = 1. / (1. + ((height - desired[:, None]) / self.cfg.gait.peak_tolerance_m).square())
        lifted = (height / .020).clamp(0., 1.)
        return .5 * (h_score * lifted * swing_w).sum(dim=1) * self._moving().float()

    def _reward_swing_peak_balance(self):
        # 单腿滚动峰值净空 + 四腿最弱项约束，彻底杜绝后腿偷懒少抬
        peaks = self.clearance.amax(dim=1)
        desired = self._desired_peak_clearance()
        err = (peaks - desired[:, None]) / self.cfg.gait.peak_tolerance_m
        foot_score = 1. / (1. + err.square())
        lifted = (peaks / .025).clamp(0., 1.)
        per_leg = foot_score * lifted
        return (.5 * per_leg.mean(dim=1) + .5 * per_leg.amin(dim=1)) * self._moving().float()

    def _reward_feet_air_time(self):
        # 速度自适应摆动时长：慢走轻盈自然（0.23s），快走舒展利落（0.20s），禁止慢镜头悬空
        contact = self.get_foot_contact_mask()
        contact_filt = contact | self.graceful_last_contact
        self.graceful_last_contact = contact.clone()
        first_contact = (self.graceful_air_time > 0.) & contact_filt
        self.graceful_air_time += self.dt
        moving = self._moving()
        g = self.cfg.gait
        speed_norm = (self.commands[:, :2].norm(dim=1) + .35 * self.commands[:, 2].abs()).clamp(0., 1.)
        t_target = (g.air_time_slow_s - (g.air_time_slow_s - g.air_time_fast_s) * speed_norm).clamp(
            g.air_time_fast_s, g.air_time_slow_s
        )
        good_step = torch.exp(-((self.graceful_air_time - t_target[:, None]) / g.air_time_sigma_s).square())
        micro_hop = (self.graceful_air_time < .08).float() * .25
        touchdown = ((good_step - micro_hop) * first_contact.float()).sum(dim=1)
        hang_pen = (self.graceful_air_time - g.max_air_time_s).clamp(min=0.).sum(dim=1) * 2.0
        self.graceful_air_time *= (~contact_filt).float() * moving[:, None].float()
        return (touchdown - hang_pen) * moving.float()

    def _reward_hip_deviation(self):
        # 直行时锁死髋关节外展保持双腿平行利落，横移/原地大转向时按需放松
        hip_error = (self.dof_pos[:, self.hip_dof_ids] - self.default_dof_pos[:, self.hip_dof_ids]).square().sum(dim=1)
        lateral_need = ((self.commands[:, 1].abs() / .35) + .35 * (self.commands[:, 2].abs() / 1.0)).clamp(0., 1.)
        return hip_error * (1. - lateral_need)

    def _reward_foot_x_center(self):
        # 周期均值居中（根治前腿前劈、后腿后甩 A 字劈叉）+ 摆动超程惩罚（封死后腿驴踢），不压抑对称大步幅
        mean_err = self.foot_x_mean.mean()
        g = self.cfg.gait
        max_reach = (
            g.foot_x_base_reach_m
            + g.foot_x_vel_reach_s * self.commands[:, 0].abs()
            + g.foot_x_yaw_reach_m_per_rad * self.commands[:, 2].abs()
        )
        excess = (self.foot_x_rel_hip.abs() - max_reach[:, None]).clamp(min=0.)
        swing_boost = 1. + (~self.get_foot_contact_mask()).float()
        return mean_err.square().sum(dim=1) + (excess.square() * swing_boost).sum(dim=1)

    def _reward_swing_knee_fold(self):
        # 摆动相屈膝折腿引导：抬腿高度必须对应真实小腿折叠角，封死直腿后踹/外撇白嫖净空
        contact = self.get_foot_contact_mask()
        height = self._foot_clearance(paired=False)
        calf_fold = (self.default_dof_pos[:, self.calf_dof_ids] - self.dof_pos[:, self.calf_dof_ids]) * self.calf_sign
        required_fold = (height / self.cfg.gait.swing_knee_fold_ratio).clamp(max=.60)
        shortfall = (required_fold - calf_fold).clamp(min=0.)
        return (shortfall.square() * (~contact).float()).sum(dim=1) * self._moving().float()


class GracefulDirectionalRobot(GracefulRobot):
    """锁定 2400 步态锚点，重点强化横移/倒退/斜走全向零漂移与偏航精度。"""

    def _init_buffers(self):
        super()._init_buffers()
        self.backward_speeds = self.dof_pos.new_tensor(self.cfg.commands.backward_speeds)
        self.single_axis_probs = self.dof_pos.new_tensor(self.cfg.commands.single_axis_weights)
        self.diagonal_speeds = self.dof_pos.new_tensor(self.cfg.commands.diagonal_speeds)
        self.anchor_action = torch.zeros_like(self.actions)
        self.has_anchor = False

    def _resample_commands(self, env_ids):
        if len(env_ids) == 0:
            return
        cfg = self.cfg.commands
        if self.command_override is not None:
            self.commands[env_ids, :3] = self.command_override[env_ids]
        else:
            n = len(env_ids)
            axis = torch.multinomial(self.single_axis_probs, n, replacement=True)
            single = torch.rand(n, device=self.device) < cfg.single_axis_probability
            ranges = self.command_ranges
            cmd = torch.stack([self._uniform((n,), ranges[name]) for name in
                               ('lin_vel_x', 'lin_vel_y', 'ang_vel_yaw')], dim=1)
            one_axis = torch.nn.functional.one_hot(axis, 3).bool()
            cmd *= one_axis | ~single[:, None]
            minimum = cmd.new_tensor([cfg.min_planar_speed_m_s, cfg.min_planar_speed_m_s, cfg.min_yaw_speed_rad_s])
            cmd = torch.where(one_axis & (cmd.abs() < minimum), torch.copysign(minimum, cmd), cmd)
            stop = torch.rand(n, device=self.device) < cfg.stand_probability
            cmd = cmd * (~stop[:, None])

            # 精确复现前进、后退、横移与纯斜走评测档位，并保持左右/前后对称抽样
            replay = torch.rand(n, device=self.device) < cfg.axis_replay_probability
            forward = (cmd[:, 0] > 0.) & (cmd[:, 1] == 0.) & (cmd[:, 2] == 0.)
            choice = torch.randint(len(self.forward_speeds), (n,), device=self.device)
            cmd[:, 0] = torch.where(forward & replay, self.forward_speeds[choice], cmd[:, 0])

            backward = (cmd[:, 0] < 0.) & (cmd[:, 1] == 0.) & (cmd[:, 2] == 0.)
            choice = torch.randint(len(self.backward_speeds), (n,), device=self.device)
            cmd[:, 0] = torch.where(backward & replay, -self.backward_speeds[choice], cmd[:, 0])

            lateral = (cmd[:, 0] == 0.) & (cmd[:, 1] != 0.) & (cmd[:, 2] == 0.)
            choice = torch.randint(len(self.lateral_speeds), (n,), device=self.device)
            vy = torch.copysign(self.lateral_speeds[choice], cmd[:, 1])
            cmd[:, 1] = torch.where(lateral & replay, vy, cmd[:, 1])

            diagonal = (cmd[:, :2] != 0.).all(1) & (cmd[:, :2].norm(dim=1) >= cfg.min_planar_speed_m_s)
            straight = torch.rand(n, device=self.device) < cfg.diagonal_fraction
            diag_mask = diagonal & straight
            cmd[:, 2] = torch.where(diag_mask, torch.zeros_like(cmd[:, 2]), cmd[:, 2])
            diag_replay = diag_mask & (torch.rand(n, device=self.device) < cfg.diagonal_replay_probability)
            dchoice = torch.randint(len(self.diagonal_speeds), (n,), device=self.device)
            dspec = self.diagonal_speeds[dchoice]
            cmd[:, 0] = torch.where(diag_replay, torch.copysign(dspec[:, 0], cmd[:, 0]), cmd[:, 0])
            cmd[:, 1] = torch.where(diag_replay, torch.copysign(dspec[:, 1], cmd[:, 1]), cmd[:, 1])
            self.commands[env_ids, :3] = cmd

        self.line_origin[env_ids] = self.root_states[env_ids, :2]
        self.line_heading[env_ids] = yaw_from_quat(self.root_states[env_ids, 3:7])
        self.velocity_error.reset(env_ids)
        self.velocity_drift[env_ids] = 0.
        self.line_motion.reset(env_ids)
        self.last_line_pose[env_ids] = 0.

    def _reward_ortho_drift(self):
        # 直接抑制直线运动（尤其横移/斜走）的非指令正交周期速度、累计横偏和累计航向漂移
        cfg = self.cfg.rewards
        command = self.commands[:, :2]
        speed = command.norm(dim=1)
        translating = (speed > .01) & (self.commands[:, 2] == 0.)
        direction = command / speed.clamp(min=1.e-4)[:, None]
        normal = torch.stack((-direction[:, 1], direction[:, 0]), dim=1)
        ortho_vel = (self.velocity_drift[:, :2] * normal).sum(dim=1)
        xy = rotate_xy(-self.line_heading, self.root_states[:, :2] - self.line_origin)
        cross_pos = (xy * normal).sum(dim=1)
        heading = wrap(yaw_from_quat(self.root_states[:, 3:7]) - self.line_heading)
        vel_pen = (ortho_vel / cfg.ortho_vel_sigma_m_s).clamp(-3., 3.).square()
        pos_pen = (cross_pos / cfg.ortho_pos_sigma_m).clamp(-3., 3.).square()
        hdg_pen = (heading / cfg.ortho_heading_sigma_rad).clamp(-3., 3.).square()
        lat_boost = torch.where(self.commands[:, 1].abs() > .01, 1.5, 1.0)
        return (vel_pen + pos_pen + .7 * hdg_pen) * lat_boost * translating.float()

    def _reward_gait_anchor(self):
        # 锚定 model_2400 动作：前进与静止更紧（守住 0.87cm 直行与 6.3mm 起伏），横移/倒退/斜走留足细调余量
        if not self.has_anchor:
            return torch.zeros(self.num_envs, device=self.device)
        delta_sq = (self.actions - self.anchor_action).square().sum(dim=1)
        pure_forward_or_stand = (
            ((self.commands[:, 0] > 0.) & (self.commands[:, 1] == 0.) & (self.commands[:, 2] == 0.))
            | ~self._moving()
        )
        weight = torch.where(pure_forward_or_stand, self.cfg.rewards.gait_anchor_forward_weight, 1.0)
        return delta_sq * weight


class GracefulRealIdRobot(GracefulRobot):
    """真机 50 us 双 SPI 系统辨识对齐环境：保持同机共用通信时钟，但按配置的 delay_step_offset 抽样（15-30 ms），
    不再被 BlindRobot 的旧通信 4/8 槽（20/40 ms）硬编码覆盖。
    """

    def _randomize_episode(self, env_ids):
        super()._randomize_episode(env_ids)
        if not self.cfg.env.test and self.cfg.domain_rand.randomize_rs01_actuator:
            offsets = self.cfg.domain_rand.rs01_delay_step_offset_range
            lo = max(0, self.nominal_delay_steps + int(offsets[0]))
            hi = min(self.delay_buffer.shape[0] - 1, self.nominal_delay_steps + int(offsets[1]))
            shared_delay = torch.randint(lo, hi + 1, (len(env_ids), 1), device=self.device)
            self.delay_steps[env_ids] = shared_delay
        else:
            self.delay_steps[env_ids] = self.nominal_delay_steps


class GracefulFastRealIdRobot(GracefulRealIdRobot):
    """2.0 m/s 高速优雅小跑（低速贴地轻盈去外八，高速自适应提频 + 飞跃小跑 + 真反电动势约束）。"""

    def _init_buffers(self):
        super()._init_buffers()
        self.hip_by_foot_ids = [self.dof_names.index(f'{leg}_hip_joint') for leg in self.foot_legs]

    def _desired_peak_clearance(self):
        gait = self.cfg.gait
        vmax = float(getattr(gait, 'clearance_speed_max', 1.8))
        speed = (self.commands[:, :2].norm(dim=1) + .30 * self.commands[:, 2].abs()).clamp(0., vmax)
        desired = gait.walking_peak_m + gait.forward_peak_gain * speed + self.rough_env * gait.rough_extra_m
        return desired.clamp(max=gait.max_peak_m)

    def _reward_feet_air_time(self):
        # 速度自适应步频（2.2 -> 3.2 Hz）：低速轻盈不拖沓，高速自然提频跑满 2.0 m/s
        contact = self.get_foot_contact_mask()
        contact_filt = contact | self.graceful_last_contact
        self.graceful_last_contact = contact.clone()
        first_contact = (self.graceful_air_time > 0.) & contact_filt
        self.graceful_air_time += self.dt
        moving = self._moving()
        g = self.cfg.gait
        vmax = float(getattr(g, 'air_time_speed_max', 2.0))
        speed_norm = ((self.commands[:, :2].norm(dim=1) + .35 * self.commands[:, 2].abs()) / vmax).clamp(0., 1.)
        t_target = (g.air_time_slow_s - (g.air_time_slow_s - g.air_time_fast_s) * speed_norm).clamp(
            g.air_time_fast_s, g.air_time_slow_s
        )
        good_step = torch.exp(-((self.graceful_air_time - t_target[:, None]) / g.air_time_sigma_s).square())
        micro_hop = (self.graceful_air_time < .07).float() * .25
        touchdown = ((good_step - micro_hop) * first_contact.float()).sum(dim=1)
        hang_pen = (self.graceful_air_time - g.max_air_time_s).clamp(min=0.).sum(dim=1) * 2.0
        self.graceful_air_time *= (~contact_filt).float() * moving[:, None].float()
        return (touchdown - hang_pen) * moving.float()

    def _reward_diagonal_support(self):
        # 低速（<1.1 m/s）严守贴地对角小跑；高速（1.1-2.0 m/s）平滑放开 4 脚短腾空（Flying Trot），
        # 同时始终严厉惩罚同侧顺拐（Pace）、前后双脚蹦（Bound）和单脚失衡。
        support = self.get_foot_contact_mask()
        fl, fr, rl, rr = (support[:, self.foot_legs.index(leg)] for leg in ('FL', 'FR', 'RL', 'RR'))
        count = support.sum(1)
        pair = (fl & rr) | (fr & rl)
        g = self.cfg.gait
        speed = self.commands[:, :2].norm(dim=1)
        flight_allow = ((speed - g.flight_allow_speed_start) / max(1e-3, g.flight_allow_speed_full - g.flight_allow_speed_start)).clamp(0., 1.)
        flight_penalty = torch.where(count == 0, -(1. - flight_allow), torch.full_like(flight_allow, -1.0))
        base_score = torch.where(pair & (count == 2), torch.ones_like(flight_allow), torch.where(pair, torch.zeros_like(flight_allow), flight_penalty))
        moving = self._moving()
        score = torch.where(moving, base_score, (count == 4).float())

        height = self._foot_clearance(paired=True)
        gap = (height[:, ::2] - height[:, 1::2]).abs()
        pair_error = (gap - g.pair_deadband_m).clamp(min=0.) / g.pair_tolerance_m
        sync = torch.exp(-pair_error.square().sum(1))
        contact = support[:, self.paired_ids]
        split = (contact[:, ::2] != contact[:, 1::2]) & moving[:, None]
        late = (split & self.split_pair).any(1)
        self.split_pair = split
        quality = torch.where(moving & (score > 0.), .65 + .35 * sync, score)
        return quality - .12 * late.float()

    def _reward_hip_deviation(self):
        # 去外八：纯髋外展角度惩罚（摆动相 1.6x 温和加权，移除高量级角速度项避免扼杀起步），横移/原地大转向时平滑放松
        hip_pos_err = (self.dof_pos[:, self.hip_by_foot_ids] - self.default_dof_pos[:, self.hip_by_foot_ids]).square()
        swing_weight = 1.0 + 0.6 * (~self.get_foot_contact_mask()).float()
        total_err = (hip_pos_err * swing_weight).sum(dim=1)
        lateral_need = ((self.commands[:, 1].abs() / .45) + .35 * (self.commands[:, 2].abs() / 1.4)).clamp(0., 1.)
        return total_err * (1. - lateral_need)

    def _reward_feet_contact_forces(self):
        # 低速守住 85 N 轻柔触地，高速（2.0 m/s）放宽至 115 N 支撑爆发力
        speed_frac = (self.commands[:, :2].norm(dim=1) / 2.0).clamp(0., 1.)
        max_f = self.cfg.rewards.max_contact_force + (
            float(getattr(self.cfg.rewards, 'max_contact_force_fast', 115.0)) - self.cfg.rewards.max_contact_force
        ) * speed_frac
        forces = torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1)
        return (forces - max_f[:, None]).clamp(min=0.).sum(dim=1)

    def _reward_soft_landing(self):
        # 随速度平滑放宽触地垂速阈值（0.20 -> 0.45 m/s），既保留低速轻盈又不压制高速冲刺
        gait = self.cfg.gait
        contact = self.get_foot_contact_mask()
        touchdown = contact & ~self.prev_foot_contact
        self.prev_foot_contact = contact.clone()
        ground = self.ground_height_at(self.feet_pos[:, :, :2])
        height = (self.feet_pos[:, :, 2] - ground - gait.foot_radius_m).clamp(min=0.)
        near_ground = (~contact) & (height < gait.soft_landing_height_m)
        down = (-self.feet_vel[:, :, 2]).clamp(min=0.)
        speed_z = torch.where(touchdown, torch.maximum(self.prev_down_speed, down), down)
        self.prev_down_speed = down
        vel_frac = (self.commands[:, :2].norm(dim=1) / 2.0).clamp(0., 1.)
        vel_tol = gait.soft_landing_vel_m_s + (
            float(getattr(gait, 'soft_landing_vel_fast_m_s', .45)) - gait.soft_landing_vel_m_s
        ) * vel_frac
        excess = (speed_z - vel_tol[:, None]).clamp(0., 1.)
        impact = excess.square() * (touchdown.float() + .25 * near_ground.float())
        return impact.sum(dim=1) * self._moving().float()
