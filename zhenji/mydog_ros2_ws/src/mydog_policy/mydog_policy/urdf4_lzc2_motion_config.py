# Copyright (c) 2026-2027 zh
"""读取 URDF4 实机电机映射、工作范围、自主起立与采样限制。"""

import json
from pathlib import Path

import numpy as np
from closed_loop.protocol import IDS

from .urdf4_lzc2_direction import DirectionCorrectorConfig
from .urdf4_lzc2_estimator import DEFAULT_ONBOARD_ESTIMATOR_CONFIG, OnboardStateEstimator


MOTOR_IDS = tuple(motor for ids in IDS.values() for motor in ids)
DEFAULT_TORQUE_FAULT_MARGIN_NM = 1.5
# 基于 urdf4_rs01.urdf 零水平滑移垂直起立预备姿（URDF 策略坐标）：
# 先将大臂小幅背展 ±0.25 rad（膝盖离地抬升 4.3 cm），再将小腿下摆至 ±0.55 rad 使足端落于
# foot_dx = -0.045 m（与名义站姿 -0.041 m 仅差 4 mm），蹬起过程纯垂直上升，不前栽、不后蹬带飞。
URDF4_PRE_STAND_POSE_RAD = (
    0.0, 0.25, 0.55,    # FL
    0.0, -0.25, -0.55,  # FR
    0.0, 0.25, 0.55,    # RL
    0.0, -0.25, -0.55,  # RR
)
# 任意姿态收腿蓄力 (STAND_PREP) -> 垂直蹬起至名义站立目标 (STAND_RISE) -> 站稳保姿 (STAND_HOLD) -> 热切 ONNX。
DEFAULT_STAND_UP_CONFIG = {
    "enabled": False,
    "pre_stand_pose_rad": list(URDF4_PRE_STAND_POSE_RAD),
    "prep_duration_s": 1.6,       # 任意姿态背展蓄力并落足的最短时长
    "rise_duration_s": 2.8,       # 从预备姿垂直蹬起到站立目标的最短时长
    "hip_first_fraction": 0.40,   # STAND_PREP 前 40% 先收髋并抬大臂向后背展，后 60% 小腿下摆落足
    "hold_s": 0.5,                # 站稳判据连续满足的时间
    "settle_joint_speed_rad_s": 0.3,
    "use_nominal_stand_target": True,  # True 且合同含 stand_action 时采用 default + scale*stand_action；否则采用 default
    "kp": None,                   # 起立/保姿阶段可选独立 Kp（推荐 55.0）；null 则沿用顶层 kp
    "kd": None,                   # 起立/保姿阶段可选独立 Kd（推荐 2.8，高阻尼防弹跳带飞）；null 则沿用顶层 kd
    "auto_start_policy": False,   # False: 站稳后等待 ~/start_policy 再切 ONNX
}
COMMAND_TIMEOUT_ACTIONS = ("zero", "fault")


class MotionProfile:
    def __init__(self, file, mode, model_contract):
        data = json.loads(Path(file).read_text())
        if data['model_id'] != model_contract['model_id']:
            raise ValueError('Calibration model ID does not match the selected policy')
        if not data['calibration_reference'].strip():
            raise ValueError('A measured robot calibration reference is required')
        self.kp, self.kd = (float(data[name]) for name in ('kp', 'kd'))
        self.torque_limit_nm = float(data['torque_limit_nm'])
        self.temperature_limit_c = float(data['temperature_limit_c'])
        if not (0 < self.kp <= 500 and 0 < self.kd <= 5 and 0 < self.torque_limit_nm <= 17
                and 0 < self.temperature_limit_c <= 100):
            raise ValueError('Invalid LIVE gains, actuator torque cap, or temperature limit')
        raw_fault_torque = data.get('fault_torque_limit_nm')
        self.fault_torque_limit_nm = (
            min(17.0, self.torque_limit_nm + DEFAULT_TORQUE_FAULT_MARGIN_NM)
            if raw_fault_torque is None else float(raw_fault_torque)
        )
        if not (self.torque_limit_nm <= self.fault_torque_limit_nm <= 17.0):
            raise ValueError('Fault torque trip limit must lie in [torque_limit_nm, 17] N·m')

        motors = data['motors']
        canonical_ids = {f'0x{i:02X}' for i in MOTOR_IDS}
        if set(motors) != canonical_ids:
            raise ValueError('Calibration must include each of the twelve motor IDs exactly once')
        by_id = {motor: motors[f'0x{motor:02X}'] for motor in MOTOR_IDS}
        self.motor_ids = MOTOR_IDS
        self.direction_corrector = None
        if mode in ('policy', 'blind'):
            spec = data['policy']
            by_joint = {m['joint']: motor for motor, m in by_id.items()}
            if len(by_joint) != len(MOTOR_IDS) or set(by_joint) != set(model_contract['joint_order']):
                raise ValueError('Policy mode requires the twelve calibrated URDF4 joints')
            self.motor_ids = tuple(by_joint[joint] for joint in model_contract['joint_order'])
            self.sign = np.array([by_id[i]['sign'] for i in self.motor_ids], dtype=np.float32)
            self.zero = np.array([by_id[i]['zero_rad'] for i in self.motor_ids], dtype=np.float32)
            if not np.isin(self.sign, (-1., 1.)).all() or not np.isfinite(self.zero).all():
                raise ValueError('Invalid calibrated joint sign or zero angle')
            self.imu_mount_deg = self._vector(spec['imu_mount_rpy_deg'], 3)
            self.gyro_bias = self._vector(spec['imu_gyro_bias_rad_s'], 3)
            if mode == 'blind':
                self.state_source = 'proprioceptive'
                self.state_topic = ''
                self.state_skew_ns = 0
                self.onboard_estimator = None
                self.rough = False
                raw_dc = spec.get('direction_corrector')
                if raw_dc is not None:
                    if not isinstance(raw_dc, dict):
                        raise ValueError('policy.direction_corrector must be a JSON object')
                    self.direction_corrector = DirectionCorrectorConfig.from_dict(raw_dc)
            else:
                raw_source = spec.get('state_source')
                if raw_source is None:
                    raw_source = 'topic' if spec.get('state_topic') else 'onboard'
                if raw_source not in ('onboard', 'topic'):
                    raise ValueError('policy.state_source must be "onboard" or "topic"')
                self.state_source = raw_source
                if self.state_source == 'topic':
                    self.state_topic = spec['state_topic']
                    if not isinstance(self.state_topic, str) or not self.state_topic.startswith('/') or len(self.state_topic) < 2:
                        raise ValueError('Use the commissioned estimator absolute ROS topic')
                    self.state_skew_ns = int(float(spec['state_skew_ms']) * 1.e6)
                    if not 0 < self.state_skew_ns <= 20_000_000:
                        raise ValueError('Invalid policy state skew window')
                    self.onboard_estimator = None
                else:
                    self.state_topic = ''
                    self.state_skew_ns = 0
                    estimator_cfg = dict(DEFAULT_ONBOARD_ESTIMATOR_CONFIG)
                    overrides = spec.get('onboard_estimator')
                    if overrides is not None:
                        if not isinstance(overrides, dict):
                            raise ValueError('policy.onboard_estimator must be a JSON object')
                        unknown = set(overrides) - set(DEFAULT_ONBOARD_ESTIMATOR_CONFIG)
                        if unknown:
                            raise ValueError(f'Unknown onboard_estimator parameters: {sorted(unknown)}')
                        estimator_cfg.update(overrides)
                    # Eagerly validate estimator parameters before touching SPI.
                    OnboardStateEstimator(**estimator_cfg)
                    self.onboard_estimator = estimator_cfg
                if type(spec['rough']) is not bool:
                    raise ValueError('Invalid policy tilt, start tolerance, or terrain flag')
                self.rough = spec['rough']
            self.command_min = self._vector(spec['command_min'], 3)
            self.command_max = self._vector(spec['command_max'], 3)
            ranges = model_contract['training_settings']['commands']['ranges']
            limits = np.array([ranges[key] for key in ('lin_vel_x', 'lin_vel_y', 'ang_vel_yaw')], dtype=np.float32)
            training_min, training_max = limits.T
            if not (np.all(training_min <= self.command_min) and np.all(self.command_min <= 0)
                    and np.all(self.command_max <= training_max) and np.all(self.command_max >= 0)):
                raise ValueError('Policy command range must contain zero and fit the training envelope')
            self.max_tilt_rad = float(spec['max_tilt_rad'])
            self.start_tolerance_rad = float(spec['start_tolerance_rad'])
            if not (0 < self.max_tilt_rad < np.pi / 2 and 0 < self.start_tolerance_rad <= .25):
                raise ValueError('Invalid policy tilt, start tolerance, or terrain flag')
        self.lower = self._vector([by_id[i]['minimum_rad'] for i in self.motor_ids], 12)
        self.upper = self._vector([by_id[i]['maximum_rad'] for i in self.motor_ids], 12)
        self.speed = self._vector([by_id[i]['max_speed_rad_s'] for i in self.motor_ids], 12)
        self.tracking_error = self._vector([by_id[i]['max_tracking_error_rad'] for i in self.motor_ids], 12)
        if not (np.all(self.lower >= -12.56) and np.all(self.lower < self.upper) and np.all(self.upper <= 12.56)
                and np.all((self.speed > 0) & (self.speed <= 44))
                and np.all((self.tracking_error > 0) & (self.tracking_error <= np.pi))):
            raise ValueError('Invalid calibrated position, velocity, or tracking-error limits')
        self.command_timeout_ns = int(float(data['command_timeout_ms']) * 1.e6)
        if not 20_000_000 <= self.command_timeout_ns <= 500_000_000:
            raise ValueError('Command timeout must be between 20 and 500 ms')
        if mode in ('policy', 'blind'):
            self._parse_stand_up(spec, model_contract)

    def _parse_stand_up(self, spec, model_contract):
        action = spec.get('command_timeout_action', 'zero')
        if action not in COMMAND_TIMEOUT_ACTIONS:
            raise ValueError('policy.command_timeout_action must be "zero" or "fault"')
        # zero: 速度指令缺失/超时视为零速原地站立；fault: 缺失即停机保护（原行为）。
        self.command_timeout_action = action
        stand = dict(DEFAULT_STAND_UP_CONFIG)
        overrides = spec.get('stand_up')
        if overrides is not None:
            if not isinstance(overrides, dict):
                raise ValueError('policy.stand_up must be a JSON object')
            unknown = set(overrides) - set(DEFAULT_STAND_UP_CONFIG)
            if unknown:
                raise ValueError(f'Unknown stand_up parameters: {sorted(unknown)}')
            stand.update(overrides)
        if (type(stand['enabled']) is not bool or type(stand['auto_start_policy']) is not bool
                or type(stand['use_nominal_stand_target']) is not bool):
            raise ValueError('stand_up boolean flags must be boolean')
        self.stand_up_enabled = stand['enabled']
        self.stand_prep_duration_s = float(stand['prep_duration_s'])
        self.stand_rise_duration_s = float(stand['rise_duration_s'])
        self.stand_hip_first_fraction = float(stand['hip_first_fraction'])
        self.stand_hold_s = float(stand['hold_s'])
        self.stand_settle_speed = float(stand['settle_joint_speed_rad_s'])
        self.stand_use_nominal_target = stand['use_nominal_stand_target']
        self.stand_auto_start_policy = stand['auto_start_policy']
        self.stand_kp = self.kp if stand['kp'] is None else float(stand['kp'])
        self.stand_kd = self.kd if stand['kd'] is None else float(stand['kd'])
        if not (0.3 <= self.stand_prep_duration_s <= 10. and 0.5 <= self.stand_rise_duration_s <= 10.
                and 0. <= self.stand_hip_first_fraction <= .6 and 0. <= self.stand_hold_s <= 5.
                and 0. < self.stand_settle_speed <= 2. and 0. < self.stand_kp <= 500. and 0. < self.stand_kd <= 5.):
            raise ValueError('Invalid stand_up durations, gains, hip fraction, hold time, or settle speed')
        order = model_contract['joint_order']
        default = np.array([model_contract['default_joint_angles'][name] for name in order], dtype=np.float32)
        if self.stand_use_nominal_target and 'stand_action' in model_contract:
            scales = np.array([model_contract['control']['action_scale_by_joint'][n.split('_')[1]] for n in order],
                              dtype=np.float32)
            stand_action = np.asarray(model_contract['stand_action'], dtype=np.float32)
            stand_policy_target = (default + scales * stand_action).astype(np.float32)
        else:
            stand_policy_target = default
        pre_stand_policy = self._vector(stand['pre_stand_pose_rad'], 12)
        # 预备蓄力姿与最终站立目标（电机原始坐标）必须均落在实测标定软限位内。
        self.pre_stand_motor_target = (self.zero + self.sign * pre_stand_policy).astype(np.float32)
        self.stand_motor_target = (self.zero + self.sign * stand_policy_target).astype(np.float32)
        if self.stand_up_enabled:
            self.check_positions(self.pre_stand_motor_target)
            self.check_positions(self.stand_motor_target)

    @staticmethod
    def _vector(values, width):
        result = np.asarray(values, dtype=np.float32)
        if result.shape != (width,) or not np.isfinite(result).all():
            raise ValueError(f'Expected {width} finite calibration values')
        return result

    def observations(self, observed, latest):
        motors = self.motor_ids
        state = np.array([observed['values'][str(motor)] for motor in motors], dtype=np.float32)
        feedback = np.array([(latest[m]['q'], latest[m]['dq'], latest[m]['torque'], latest[m]['temperature'])
                             for m in motors], dtype=np.float32)
        if (not np.isfinite(feedback).all() or np.any(np.abs(feedback[:, 1]) > self.speed)
                or np.any(np.abs(feedback[:, 2]) > self.fault_torque_limit_nm)
                or np.any(feedback[:, 3] > self.temperature_limit_c)):
            raise RuntimeError('Motor feedback exceeded speed, torque, or temperature limits')
        self.check_positions(feedback[:, 0])
        return state[:, 0], state[:, 1], feedback[:, 0]

    def motor_torques(self, latest):
        torques = np.array([latest[m]['torque'] for m in self.motor_ids], dtype=np.float32)
        if not np.isfinite(torques).all():
            raise RuntimeError('Motor torque feedback contains nonfinite values')
        return torques

    def check_positions(self, targets):
        if not np.all(np.isfinite(targets) & (self.lower <= targets) & (targets <= self.upper)):
            raise ValueError('Motor position outside the calibrated range')

    def targets(self, q, previous, desired, *, bound_rate):
        self.check_positions(desired)
        step = self.speed * np.float32(.02)
        delta = desired - previous
        if not bound_rate and np.any(np.abs(delta) > step + 1.e-6):
            raise RuntimeError('Policy target rate exceeds the calibrated motor limit')
        bounded = previous + np.clip(delta, -step, step) if bound_rate else desired
        err = bounded - q
        if np.any(np.abs(err) > self.tracking_error):
            idx = int(np.argmax(np.abs(err) - self.tracking_error))
            mid = self.motor_ids[idx]
            summary = ', '.join(
                f'0x{m:02X}:{float(qa):+.2f}/{float(qt):+.2f}'
                for m, qa, qt in zip(self.motor_ids, q, bounded)
            )
            raise RuntimeError(
                f'Motor 0x{mid:02X} position tracking error exceeds the calibrated limit '
                f'(target={float(bounded[idx]):+.4f}, actual={float(q[idx]):+.4f}, '
                f'err={float(err[idx]):+.4f}, limit={float(self.tracking_error[idx]):.4f}) '
                f'[all actual/target: {summary}]'
            )
        return bounded, dict(zip(self.motor_ids, map(float, bounded)))
