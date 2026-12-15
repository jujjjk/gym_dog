# Copyright (c) 2026-2027 zh
"""URDF4 实机纯本体指令层方向与航向修正模块（事务化 preview/commit，匹配双板确认语义）。

特性：
- 纯 numpy/math 实现，无训练框架依赖，可直接部署至 Jetson ROS2 实时控制环。
- 不修改底层步态策略（如冻结 model_2400 ONNX）任何权重、观测维度或关节限速器。
- 支持双板确认事务语义：propose() 调用 preview() 不修改已提交状态（多次重试幂等），
  仅在双板确认 confirm() 时调用 commit() 推进航向积分与滤波状态。
- enabled=False 时位级原样透传用户指令。
"""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

import numpy as np


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


_TUPLE_FIELDS = (
    'vy_knots', 'dvx_from_vy', 'dvy_from_vy', 'dwz_from_vy',
    'vx_knots', 'dvy_from_vx', 'dwz_from_vx', 'dvx_from_vx',
    'vx_limits', 'vy_limits', 'wz_limits',
)


@dataclass
class DirectionCorrectorConfig:
    enabled: bool = True
    # --- 第一阶段：连续插值前馈表（model_2400 Gym/MuJoCo 折中全速度扫描 + V3 闭环标定） ---
    vy_knots: Tuple[float, ...] = (-0.35, -0.20, -0.10, 0.0, 0.10, 0.20, 0.35)
    dvx_from_vy: Tuple[float, ...] = (0.0235, 0.0145, 0.0095, 0.0, 0.0095, 0.0138, 0.0080)
    dvy_from_vy: Tuple[float, ...] = (-0.0480, -0.0235, -0.0070, 0.0, -0.0040, 0.0025, 0.0210)
    dwz_from_vy: Tuple[float, ...] = (-0.0025, -0.0010, -0.0050, 0.0, -0.0140, -0.0085, -0.0165)

    vx_knots: Tuple[float, ...] = (-0.50, -0.30, -0.15, 0.0, 0.18, 0.25, 0.50, 0.65, 0.80, 1.00)
    dvy_from_vx: Tuple[float, ...] = (-0.0250, -0.0090, -0.0048, 0.0, -0.0032, -0.0015, -0.0022, -0.0010, 0.0005, -0.0020)
    dwz_from_vx: Tuple[float, ...] = (-0.0185, -0.0235, -0.0170, 0.0, 0.0078, 0.0074, -0.0020, -0.0015, 0.0004, -0.0004)
    dvx_from_vx: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    turn_fade_wz_rad_s: float = 0.25

    # --- 第二阶段：纯本体三轴 IMU 世界航向速率精确投影 + 相对航向 PI 闭环 ---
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

    # 实机模式建议由 profile.imu_gyro_bias_rad_s 提供静态标定零偏，默认关闭在线自适应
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

    def __post_init__(self) -> None:
        if len(self.vy_knots) < 2 or any(self.vy_knots[i] >= self.vy_knots[i + 1] for i in range(len(self.vy_knots) - 1)):
            raise ValueError('vy_knots must be strictly increasing with at least 2 points')
        if len(self.vx_knots) < 2 or any(self.vx_knots[i] >= self.vx_knots[i + 1] for i in range(len(self.vx_knots) - 1)):
            raise ValueError('vx_knots must be strictly increasing with at least 2 points')
        for k in ('dvx_from_vy', 'dvy_from_vy', 'dwz_from_vy'):
            if len(getattr(self, k)) != len(self.vy_knots):
                raise ValueError(f'{k} length must match vy_knots')
        for k in ('dvy_from_vx', 'dwz_from_vx', 'dvx_from_vx'):
            if len(getattr(self, k)) != len(self.vx_knots):
                raise ValueError(f'{k} length must match vx_knots')
        if not (0.0 <= self.max_delta_vx <= 0.15 and 0.0 <= self.max_delta_vy <= 0.15 and 0.0 <= self.max_delta_wz <= 0.40):
            raise ValueError('Direction corrector delta bounds exceed safe limits')

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> 'DirectionCorrectorConfig':
        if not isinstance(raw, dict):
            raise ValueError('direction_corrector configuration must be a JSON object')
        valid = set(cls.__dataclass_fields__.keys())
        unknown = set(raw.keys()) - valid
        if unknown:
            raise ValueError(f'Unknown direction_corrector parameters: {sorted(unknown)}')
        parsed = dict(raw)
        for k in _TUPLE_FIELDS:
            if k in parsed:
                parsed[k] = tuple(float(v) for v in parsed[k])
        return cls(**parsed)

    @classmethod
    def from_json(cls, path: Path) -> 'DirectionCorrectorConfig':
        return cls.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))


class _CorrectorState(NamedTuple):
    yaw_est: float
    yaw_ref: float
    yaw_int: float
    gyro_z_bias: float
    stand_elapsed_s: float
    turn_cooldown_s: float
    was_translating: bool
    smooth_delta: np.ndarray
    hold_wz: float


class DirectionCorrector:
    """支持事务化 preview/commit 的冻结步态外围指令修正器。"""

    def __init__(self, cfg: Optional[DirectionCorrectorConfig] = None):
        self.cfg = cfg if cfg is not None else DirectionCorrectorConfig()
        self.reset()

    def reset(self, gyro_z_bias: float = 0.0) -> None:
        self.state = _CorrectorState(
            yaw_est=0.0,
            yaw_ref=0.0,
            yaw_int=0.0,
            gyro_z_bias=float(gyro_z_bias),
            stand_elapsed_s=0.0,
            turn_cooldown_s=0.0,
            was_translating=False,
            smooth_delta=np.zeros(3, dtype=np.float64),
            hold_wz=0.0,
        )

    @property
    def yaw_est(self) -> float:
        return self.state.yaw_est

    @property
    def yaw_ref(self) -> float:
        return self.state.yaw_ref

    @property
    def hold_wz(self) -> float:
        return self.state.hold_wz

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

    def preview(
        self,
        user_cmd: Sequence[float],
        gyro_z: float = 0.0,
        dt: float = 0.02,
        gyro_xyz: Optional[Sequence[float]] = None,
        gravity_xyz: Optional[Sequence[float]] = None,
    ) -> Tuple[np.ndarray, _CorrectorState]:
        """纯函数预计算修正指令与候选状态；不修改已提交状态，可安全重入。"""
        raw = np.asarray(user_cmd, dtype=np.float64).reshape(3)
        c = self.cfg
        s = self.state
        if not c.enabled:
            return raw.astype(np.float32), s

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

        stand_elapsed = s.stand_elapsed_s + dt if is_standing else 0.0
        gyro_z_bias = s.gyro_z_bias
        if (is_standing and c.bias_adapt_enabled and stand_elapsed >= c.bias_stand_wait_s
                and abs(gz_raw) < c.bias_max_gyro_rad_s):
            gyro_z_bias = float(np.clip(
                gyro_z_bias + c.bias_ema_alpha * (gz_raw - gyro_z_bias),
                -c.bias_limit_rad_s, c.bias_limit_rad_s,
            ))

        wz_meas = gz_raw - gyro_z_bias
        if gravity_xyz is not None:
            gy_g = float(gravity_xyz[1])
            gz_g = float(gravity_xyz[2])
            denom = max(gy_g * gy_g + gz_g * gz_g, 0.25)
            # gravity = -rotation[2] = (sin(pitch), -cos(pitch)*sin(roll), -cos(pitch)*cos(roll))
            yaw_dot = (-wy * gy_g - wz_meas * gz_g) / denom
        else:
            yaw_dot = wz_meas

        yaw_est = _wrap_pi(s.yaw_est + yaw_dot * dt)
        yaw_ref = s.yaw_ref
        yaw_int = s.yaw_int
        turn_cooldown = s.turn_cooldown_s
        hold_wz = s.hold_wz
        was_translating = s.was_translating

        if is_turning:
            yaw_ref = yaw_est
            yaw_int = 0.0
            turn_cooldown = c.post_turn_settle_s
            hold_wz = 0.0
            was_translating = False
        elif is_standing:
            yaw_ref = yaw_est
            yaw_int = 0.0
            turn_cooldown = max(0.0, turn_cooldown - dt)
            hold_wz = hold_wz * math.exp(-dt / max(c.stand_decay_tau_s, 1e-4))
            was_translating = False
        else:
            if turn_cooldown > 0.0:
                turn_cooldown = max(0.0, turn_cooldown - dt)
                yaw_ref = yaw_est
                yaw_int = 0.0
                hold_wz = 0.0
            else:
                if not was_translating:
                    yaw_ref = yaw_est
                    yaw_int = 0.0
                if c.heading_hold_enabled:
                    err = _wrap_pi(yaw_ref - yaw_est)
                    p_term = c.kp_yaw * err
                    d_term = -c.kd_yaw * yaw_dot
                    unsat = p_term + yaw_int + d_term
                    if abs(unsat) < c.max_hold_wz_rad_s or (err * yaw_int < 0.0):
                        yaw_int = float(np.clip(
                            yaw_int + c.ki_yaw * err * dt,
                            -c.yaw_int_limit_rad_s, c.yaw_int_limit_rad_s,
                        ))
                    hold_wz = float(np.clip(p_term + yaw_int + d_term, -c.max_hold_wz_rad_s, c.max_hold_wz_rad_s))
                else:
                    hold_wz = 0.0
            was_translating = True

        dvx_ff, dvy_ff, dwz_ff = self._feedforward(vx, vy, wz)
        target_delta = np.array([
            np.clip(dvx_ff, -c.max_delta_vx, c.max_delta_vx),
            np.clip(dvy_ff, -c.max_delta_vy, c.max_delta_vy),
            np.clip(dwz_ff + hold_wz, -c.max_delta_wz, c.max_delta_wz),
        ], dtype=np.float64)

        smooth_delta = s.smooth_delta.copy()
        if c.delta_filter_tau_s > 1e-6:
            alpha = 1.0 - math.exp(-dt / c.delta_filter_tau_s)
            smooth_delta += alpha * (target_delta - smooth_delta)
        else:
            smooth_delta = target_delta

        if is_standing:
            decay = math.exp(-dt / max(c.stand_decay_tau_s, 1e-4))
            smooth_delta[0] *= decay
            smooth_delta[1] *= decay

        out = np.array([
            np.clip(vx + smooth_delta[0], c.vx_limits[0], c.vx_limits[1]),
            np.clip(vy + smooth_delta[1], c.vy_limits[0], c.vy_limits[1]),
            np.clip(wz + smooth_delta[2], c.wz_limits[0], c.wz_limits[1]),
        ], dtype=np.float32)

        next_state = _CorrectorState(
            yaw_est=yaw_est,
            yaw_ref=yaw_ref,
            yaw_int=yaw_int,
            gyro_z_bias=gyro_z_bias,
            stand_elapsed_s=stand_elapsed,
            turn_cooldown_s=turn_cooldown,
            was_translating=was_translating,
            smooth_delta=smooth_delta,
            hold_wz=hold_wz,
        )
        return out, next_state

    def commit(self, pending_state: _CorrectorState) -> None:
        self.state = pending_state

    def step(
        self,
        user_cmd: Sequence[float],
        gyro_z: float = 0.0,
        dt: float = 0.02,
        gyro_xyz: Optional[Sequence[float]] = None,
        gravity_xyz: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        out, next_state = self.preview(user_cmd, gyro_z=gyro_z, dt=dt, gyro_xyz=gyro_xyz, gravity_xyz=gravity_xyz)
        self.commit(next_state)
        return out
