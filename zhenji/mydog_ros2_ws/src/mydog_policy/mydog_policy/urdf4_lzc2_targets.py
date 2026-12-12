# Copyright (c) 2026-2027 zh
"""按 URDF4 关节顺序计算限速、限加速度的位置目标。"""

import numpy as np


JOINT_ORDER = tuple(f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR") for joint in ("hip", "thigh", "calf"))


class JointTargets:
    def __init__(self, contract):
        self.action_limit = contract["normalization"]["clip_actions"]
        self.default = np.array([contract["default_joint_angles"][name] for name in JOINT_ORDER], dtype=np.float32)
        joints = [name.split("_")[1] for name in JOINT_ORDER]
        actuator = contract["actuator"]
        self.action_scale = np.array([contract["control"]["action_scale_by_joint"][joint] for joint in joints], dtype=np.float32)
        self.rate_limit = np.array([actuator["target_rate_limit_rad_s"][joint] for joint in joints], dtype=np.float32)
        self.dt = np.float32(actuator["control_dt_s"])
        self.accel_step = np.array([actuator["target_acceleration_limit_rad_s2"][joint] for joint in joints], dtype=np.float32) * self.dt
        self.joint_target = self.default.copy()
        self.joint_rate = np.zeros_like(self.joint_target)

    def preview_target(self, raw_action):
        clipped = np.clip(raw_action, -self.action_limit, self.action_limit)
        desired = self.default + self.action_scale * clipped
        error = desired - self.joint_target
        want = np.clip(error / self.dt, -self.rate_limit, self.rate_limit)
        delta = np.clip(want - self.joint_rate, -self.accel_step, self.accel_step)
        rate = np.clip(self.joint_rate + delta, -self.rate_limit, self.rate_limit)
        next_target = self.joint_target + self.dt * rate
        crossed = error * (desired - next_target) <= 0.
        return np.where(crossed, desired, next_target), np.where(crossed, np.float32(0.), rate)
