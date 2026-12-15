# Copyright (c) 2026-2027 zh
"""冻结步态策略外围指令层方向与航向修正模块（纯本体：仅依赖用户指令与机身 IMU gyro + gravity）。

特性：
- 不修改底层步态策略（如 model_2400）任何权重、观测维度或 ONNX 图。
- enabled=False 时位级还原原始用户指令，零开销、零副作用。
- 第一阶段：左右/前后独立标定的连续分段线性前馈，抵消横移后退、右移欠速与机身侧滑。
- 第二阶段：三轴 IMU 世界航向速率精确投影 yaw_dot = (-wy*gy - wz*gz)/(gy^2 + gz^2)（彻底消除
  3D 滚转-俯仰圆锥耦合积分漂移）+ 相对航向 PI 闭环，同向变速保持同一参考航向，
  主动转向或停车时平滑释放并刷新参考航向。
"""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class DirectionCorrectorConfig:
    enabled: bool = True
    # --- 第一阶段：连续插值前馈表（由 Gym/MuJoCo 折中全速度扫描与闭环验证标定） ---
    vy_knots: Tuple[float, ...] = (-0.35, -0.20, -0.10, 0.0, 0.10, 0.20, 0.35)
    dvx_from_vy: Tuple[float, ...] = (0.0235, 0.0145, 0.0095, 0.0, 0.0095, 0.0138, 0.0080)
    dvy_from_vy: Tuple[float, ...] = (-0.0480, -0.0235, -0.0070, 0.0, -0.0040, 0.0025, 0.0210)
    dwz_from_vy: Tuple[float, ...] = (-0.0025, -0.0010, -0.0050, 0.0, -0.0140, -0.0085, -0.0165)

    vx_knots: Tuple[float, ...] = (-0.50, -0.30, -0.15, 0.0, 0.18, 0.25, 0.50, 0.65, 0.80, 1.00)
    dvy_from_vx: Tuple[float, ...] = (-0.0250, -0.0090, -0.0048, 0.0, -0.0032, -0.0015, -0.0022, -0.0010, 0.0005, -0.0020)
    dwz_from_vx: Tuple[float, ...] = (-0.0185, -0.0235, -0.0170, 0.0, 0.0078, 0.0074, -0.0020, -0.0015, 0.0004, -0.0004)
    dvx_from_vx: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    turn_fade_wz_rad_s: float = 0.25

    # --- 第二阶段：纯本体三轴 IMU 相对航向保持 ---
    heading_hold_enabled: bool = True
    kp_yaw: float = 2.00
    ki_yaw: float = 0.50
    kd_yaw: float = 0.06
    yaw_int_limit_rad_s: float = 0.07
    max_hold_wz_rad_s: float = 0.16
    stand_planar_thresh_m_s: float = 0.03
    turn_wz_thresh_rad_s: float = 0.05
    post_turn_settle_s: float = 0.16
    stand_decay_tau_s: float = 0.04

    bias_adapt_enabled: bool = False
    bias_stand_wait_s: float = 1.20
    bias_max_gyro_rad_s: float = 0.03
    bias_ema_alpha: float = 0.015
    bias_limit_rad_s: float = 0.03

    # --- 指令补偿安全限幅与平滑 ---
    delta_filter_tau_s: float = 0.06
    max_delta_vx: float = 0.04
    max_delta_vy: float = 0.06
    max_delta_wz: float = 0.18
    vx_limits: Tuple[float, float] = (-0.55, 1.05)
    vy_limits: Tuple[float, float] = (-0.42, 0.42)
    wz_limits: Tuple[float, float] = (-1.05, 1.05)

    def to_json(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False) + '\n')

    @classmethod
    def from_json(cls, path: Path) -> 'DirectionCorrectorConfig':
        raw = json.loads(Path(path).read_text())
        for k in ('vy_knots', 'dvx_from_vy', 'dvy_from_vy', 'dwz_from_vy',
                  'vx_knots', 'dvy_from_vx', 'dwz_from_vx', 'dvx_from_vx',
                  'vx_limits', 'vy_limits', 'wz_limits'):
            if k in raw:
                raw[k] = tuple(raw[k])
        return cls(**raw)


class DirectionCorrector:
    """冻结步态执行器外围指令修正器。"""

    def __init__(self, cfg: Optional[DirectionCorrectorConfig] = None):
        self.cfg = cfg if cfg is not None else DirectionCorrectorConfig()
        self.reset()

    def reset(self, gyro_z_bias: float = 0.0) -> None:
        self.yaw_est: float = 0.0
        self.yaw_ref: float = 0.0
        self.yaw_int: float = 0.0
        self.gyro_z_bias: float = float(gyro_z_bias)
        self.stand_elapsed_s: float = 0.0
        self.turn_cooldown_s: float = 0.0
        self.was_translating: bool = False
        self.smooth_delta: np.ndarray = np.zeros(3, dtype=np.float64)
        self.hold_wz: float = 0.0

    def _feedforward(self, vx: float, vy: float, wz: float) -> Tuple[float, float, float]:
        c = self.cfg
        speed_xy = math.hypot(vx, vy)
        if speed_xy < c.stand_planar_thresh_m_s:
            return 0.0, 0.0, 0.0
        turn_fade = max(0.0, 1.0 - abs(wz) / max(c.turn_fade_wz_rad_s, 1e-6))
        dvx = float(np.interp(vy, c.vy_knots, c.dvx_from_vy)) + float(np.interp(vx, c.vx_knots, c.dvx_from_vx))
        dvy = float(np.interp(vy, c.vy_knots, c.dvy_from_vy)) + float(np.interp(vx, c.vx_knots, c.dvy_from_vx))
        dwz = float(np.interp(vy, c.vy_knots, c.dwz_from_vy)) + float(np.interp(vx, c.vx_knots, c.dwz_from_vx))
        return dvx * turn_fade, dvy * turn_fade, dwz * turn_fade

    def step(
        self,
        user_cmd: Sequence[float],
        gyro_z: float = 0.0,
        dt: float = 0.02,
        gyro_xyz: Optional[Sequence[float]] = None,
        gravity_xyz: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        raw = np.asarray(user_cmd, dtype=np.float64).reshape(3)
        c = self.cfg
        if not c.enabled:
            return raw.copy()

        vx, vy, wz = float(raw[0]), float(raw[1]), float(raw[2])
        speed_xy = math.hypot(vx, vy)
        is_turning = abs(wz) >= c.turn_wz_thresh_rad_s
        is_standing = (speed_xy < c.stand_planar_thresh_m_s) and (not is_turning)

        if gyro_xyz is not None:
            wy = float(gyro_xyz[1])
            gz_raw = float(gyro_xyz[2])
        else:
            wy = 0.0
            gz_raw = float(gyro_z)

        if is_standing:
            self.stand_elapsed_s += dt
            if c.bias_adapt_enabled and self.stand_elapsed_s >= c.bias_stand_wait_s and abs(gz_raw) < c.bias_max_gyro_rad_s:
                self.gyro_z_bias += c.bias_ema_alpha * (gz_raw - self.gyro_z_bias)
                self.gyro_z_bias = float(np.clip(self.gyro_z_bias, -c.bias_limit_rad_s, c.bias_limit_rad_s))
        else:
            self.stand_elapsed_s = 0.0

        wz_meas = gz_raw - self.gyro_z_bias
        if gravity_xyz is not None:
            gy_g = float(gravity_xyz[1])
            gz_g = float(gravity_xyz[2])
            denom = max(gy_g * gy_g + gz_g * gz_g, 0.25)
            yaw_dot = (-wy * gy_g - wz_meas * gz_g) / denom
        else:
            yaw_dot = wz_meas

        self.yaw_est = _wrap_pi(self.yaw_est + yaw_dot * dt)

        if is_turning:
            self.yaw_ref = self.yaw_est
            self.yaw_int = 0.0
            self.turn_cooldown_s = c.post_turn_settle_s
            self.hold_wz = 0.0
            self.was_translating = False
        elif is_standing:
            self.yaw_ref = self.yaw_est
            self.yaw_int = 0.0
            self.turn_cooldown_s = max(0.0, self.turn_cooldown_s - dt)
            decay = math.exp(-dt / max(c.stand_decay_tau_s, 1e-4))
            self.hold_wz *= decay
            self.was_translating = False
        else:
            if self.turn_cooldown_s > 0.0:
                self.turn_cooldown_s = max(0.0, self.turn_cooldown_s - dt)
                self.yaw_ref = self.yaw_est
                self.yaw_int = 0.0
                self.hold_wz = 0.0
            else:
                if not self.was_translating:
                    self.yaw_ref = self.yaw_est
                    self.yaw_int = 0.0
                if c.heading_hold_enabled:
                    err = _wrap_pi(self.yaw_ref - self.yaw_est)
                    p_term = c.kp_yaw * err
                    d_term = -c.kd_yaw * yaw_dot
                    unsat = p_term + self.yaw_int + d_term
                    if abs(unsat) < c.max_hold_wz_rad_s or (err * self.yaw_int < 0.0):
                        self.yaw_int = float(np.clip(self.yaw_int + c.ki_yaw * err * dt,
                                                     -c.yaw_int_limit_rad_s, c.yaw_int_limit_rad_s))
                    self.hold_wz = float(np.clip(p_term + self.yaw_int + d_term,
                                                 -c.max_hold_wz_rad_s, c.max_hold_wz_rad_s))
                else:
                    self.hold_wz = 0.0
            self.was_translating = True

        dvx_ff, dvy_ff, dwz_ff = self._feedforward(vx, vy, wz)
        target_delta = np.array([
            np.clip(dvx_ff, -c.max_delta_vx, c.max_delta_vx),
            np.clip(dvy_ff, -c.max_delta_vy, c.max_delta_vy),
            np.clip(dwz_ff + self.hold_wz, -c.max_delta_wz, c.max_delta_wz),
        ], dtype=np.float64)

        if c.delta_filter_tau_s > 1e-6:
            alpha = 1.0 - math.exp(-dt / c.delta_filter_tau_s)
            self.smooth_delta += alpha * (target_delta - self.smooth_delta)
        else:
            self.smooth_delta = target_delta

        if is_standing:
            self.smooth_delta[0] *= math.exp(-dt / max(c.stand_decay_tau_s, 1e-4))
            self.smooth_delta[1] *= math.exp(-dt / max(c.stand_decay_tau_s, 1e-4))

        out = np.array([
            np.clip(vx + self.smooth_delta[0], c.vx_limits[0], c.vx_limits[1]),
            np.clip(vy + self.smooth_delta[1], c.vy_limits[0], c.vy_limits[1]),
            np.clip(wz + self.smooth_delta[2], c.wz_limits[0], c.wz_limits[1]),
        ], dtype=np.float64)
        return out
