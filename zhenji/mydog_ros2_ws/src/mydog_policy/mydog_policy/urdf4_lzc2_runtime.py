# Copyright (c) 2026-2027 zh
"""将对时传感数据接到 URDF4 路径控制、步态时钟和公开观测。"""

from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import torch

from .urdf4_lzc2_formulas import (
    CycleMean, LEG_PHASE_OFFSETS, PathGains, TransitionFormulas, TransitionPathController,
    rotate_xy, wrap, yaw_from_quat,
)


class TransitionSensors(NamedTuple):
    """同一参考时刻的已校准数据，按策略关节顺序和 FL、FR、RL、RR 足序。"""

    position_xy: np.ndarray
    quaternion_xyzw: np.ndarray
    velocity_world: np.ndarray
    gyro: np.ndarray
    gravity: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    contacts: np.ndarray
    foot_velocity_xy: np.ndarray
    foot_load: np.ndarray


SENSOR_SHAPES = ((2,), (4,), (3,), (3,), (3,), (12,), (12,), (4,), (4, 2), (4,))


class TransitionRuntime(TransitionFormulas):
    """单台机器人已确认前一动作的名义过渡控制和 1029 维观测。"""

    _handoff_scheduled_stance = TransitionFormulas._scheduled_stance

    def __init__(self, contract, sensors, *, rough=False):
        self.device, self.num_envs, self.dt = "cpu", 1, contract["dt"]
        self.cfg = SimpleNamespace(commands=SimpleNamespace(fast_ramp_s=contract["fast_ramp_s"]),
                                   transition_control=contract["transition_control"])
        self.foot_legs = contract["foot_order"]
        self.obs_scales = SimpleNamespace(**contract["normalization"]["obs_scales"])
        self.observation_limit = contract["normalization"]["clip_observations"]
        self.action_limit = contract["normalization"]["clip_actions"]
        self.commands_scale = torch.tensor([2., 2., .25])
        self.default_dof_pos = torch.tensor([[contract["default_joint_angles"][name] for name in contract["joint_order"]]])
        self.commands = torch.zeros(1, 3)
        self.target_commands = torch.zeros_like(self.commands)
        self.previous_target = torch.zeros_like(self.commands)
        self.command_start = torch.zeros_like(self.commands)
        self.external_commands = torch.zeros_like(self.commands)
        self.root_states = torch.zeros(1, 13)
        self.obs_history = torch.zeros(1, 20, 51)
        self.stale = True
        self.yaw_mean = CycleMean(1, 1, 25, self.device)
        self.command_elapsed = torch.zeros(1)
        self.episode_steps = torch.zeros(1)
        self.motion_phase = torch.zeros(1)
        self.motion_frequency = torch.full((1,), 2.)
        self.phase_was_active = torch.zeros(1, dtype=torch.bool)
        self.cold_start = torch.ones(1, dtype=torch.bool)
        self.gait_enabled = torch.zeros_like(self.cold_start)
        self.heading_target = torch.zeros(1)
        self.heading_error = torch.zeros(1)
        self.public_heading_target = torch.zeros(1)
        self.path_public_offset = torch.zeros(1)
        self.nominal_mask = torch.ones_like(self.cold_start)
        self.yaw_drift = torch.zeros(1)
        self.recovery_left = torch.zeros(1)
        self.imu = SimpleNamespace(gyro_bias=torch.zeros(1, 3))
        self.reference_id = torch.zeros(1, dtype=torch.long)
        clock = contract["phase_clock"]
        self.reference_commands = torch.tensor(clock["commands"])
        self.reference_phase_offsets = torch.tensor(clock["offsets"])
        self.reference_frequencies = torch.tensor(clock["frequencies_hz"])
        self.reference_duties = torch.tensor(contract["reference_duties"])
        self.reference_touchdowns = torch.tensor(contract["reference_touchdown_phases"])
        count = len(self.reference_commands)
        if (self.reference_duties.shape != (count,) or self.reference_touchdowns.shape != (count, 2)
                or self.reference_phase_offsets.shape != (count,) or self.reference_frequencies.shape != (count,)):
            raise ValueError("Reference phase and stance arrays must match the command table")
        self.leg_offsets = torch.tensor([LEG_PHASE_OFFSETS[leg] for leg in self.foot_legs])
        self.path = TransitionPathController(
            1, self.dt, self.device, gains=PathGains(**contract["direction_gains"]),
            speed_enabled=contract["speed_feedback_enabled"], speed_settings=contract["speed_feedback"],
            rough_mask=torch.tensor([rough]), rough_cfg=SimpleNamespace(**contract["rough_ground"]),
        )
        self._init_transition_control()
        self.reset_start_pose(sensors)

    def reset_start_pose(self, sensors):
        """将尚未开始推理的运行时锚定到首次真实观测。"""
        self._read_state(sensors)
        xy, yaw, _ = self._localized_pose()
        self.path.reset_ids(torch.arange(1, device=self.device), xy, yaw)

    def _reference_touchdown_phases(self):
        return self.reference_touchdowns

    def _read_state(self, sensors):
        fields = [torch.as_tensor(value, device=self.device) for value in sensors]
        if tuple(value.shape for value in fields) != SENSOR_SHAPES or fields[7].dtype != torch.bool:
            raise ValueError("Invalid URDF4 sensor shapes or contact flags")
        if not torch.isfinite(torch.cat([value.flatten().float() for value in fields])).all():
            raise ValueError("URDF4 sensors contain NaN or Inf")
        xy, quat, velocity, gyro, gravity, q, dq, contacts, foot_vel, load = fields
        if not .999 <= float(quat.norm()) <= 1.001:
            raise ValueError("URDF4 orientation must be a unit quaternion in xyzw order")
        self.root_states[0, :2] = xy
        self.root_states[0, 3:7] = quat
        self.root_states[0, 7:10] = velocity
        # 名义过渡只使用机身速度的范数判定稳定，世界坐标中的范数保持一致。
        self.base_lin_vel = self.root_states[:, 7:10]
        self.base_ang_vel = gyro.float().reshape(1, 3)
        self.projected_gravity = gravity.float().reshape(1, 3)
        self.contacts = contacts.reshape(1, 4)
        self.foot_velocity_xy = foot_vel.float().reshape(1, 4, 2)
        self.foot_load = load.float().reshape(1, 4)
        return q.float().reshape(1, 12), dq.float().reshape(1, 12)

    def _localized_pose(self):
        yaw = yaw_from_quat(self.root_states[:, 3:7])
        xy, velocity = self.root_states[:, :2], self.root_states[:, 7:9]
        self.measured_planar_velocity = rotate_xy(-yaw, velocity)
        return xy, yaw, velocity

    def get_foot_contact_mask(self):
        return self.contacts

    def _handoff_foot_motion(self):
        return self.foot_velocity_xy, self.foot_load

    def _clock_phase(self):
        return self.motion_phase

    @torch.inference_mode()
    def observe(self, sensors, command, previous_action):
        """推进一个控制周期，使用上一帧已确认的裁剪策略动作。"""
        command = torch.as_tensor(command, dtype=torch.float32, device=self.device)
        previous = torch.as_tensor(previous_action, dtype=torch.float32, device=self.device)
        if (command.shape != (3,) or previous.shape != (12,) or not torch.isfinite(command).all()
                or not torch.isfinite(previous).all() or (previous.abs() > self.action_limit).any()):
            raise ValueError("Expected a finite velocity command and the previous clipped policy action")
        q, dq = self._read_state(sensors)
        self.actions = previous.reshape(1, 12)
        self.target_commands[0] = command
        self._update_transition_command()
        self.episode_steps += 1
        self.yaw_mean.push(self.commands[:, 2:3] - self.base_ang_vel[:, 2:3])
        frame = self._frame(self.base_ang_vel, self.projected_gravity, q, dq, self.yaw_mean.mean())
        heading = wrap(self.public_heading_target - yaw_from_quat(self.root_states[:, 3:7]))
        frame = torch.cat((frame, heading.sin()[:, None], heading.cos()[:, None] - 1, self.gait_enabled.float()[:, None]), 1)
        self.obs_history = torch.roll(self.obs_history, 1, 1)
        self.obs_history[:, 0] = frame
        if self.stale:
            self.obs_history[:] = frame[:, None]
            self.stale = False
        public = torch.cat((self.obs_history.flatten(1), self.transition_goal, self.external_commands,
                            self.measured_planar_velocity, self._transition_amplitude()[:, None]), 1)
        return public.clamp(-self.observation_limit, self.observation_limit)
