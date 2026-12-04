# Copyright (c) 2026-2027 zh
"""读取 URDF4 实机电机映射、工作范围及采样限制。"""

import json
from pathlib import Path

import numpy as np
from closed_loop.protocol import IDS


MOTOR_IDS = tuple(motor for ids in IDS.values() for motor in ids)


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
        if not (0 < self.kp <= 500 and 0 < self.kd <= 5 and 0 < self.torque_limit_nm <= 14
                and 0 < self.temperature_limit_c <= 100):
            raise ValueError('Invalid LIVE gains, actuator torque cap, or temperature limit')

        motors = data['motors']
        canonical_ids = {f'0x{i:02X}' for i in MOTOR_IDS}
        if set(motors) != canonical_ids:
            raise ValueError('Calibration must include each of the twelve motor IDs exactly once')
        by_id = {motor: motors[f'0x{motor:02X}'] for motor in MOTOR_IDS}
        self.motor_ids = MOTOR_IDS
        if mode == 'policy':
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
            self.state_topic = spec['state_topic']
            if not self.state_topic.startswith('/') or len(self.state_topic) < 2:
                raise ValueError('Use the commissioned estimator absolute ROS topic')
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
            self.state_skew_ns = int(float(spec['state_skew_ms']) * 1.e6)
            if not (0 < self.max_tilt_rad < np.pi / 2 and 0 < self.start_tolerance_rad <= .25
                    and 0 < self.state_skew_ns <= 20_000_000 and type(spec['rough']) is bool):
                raise ValueError('Invalid policy tilt, start tolerance, state skew, or terrain flag')
            self.rough = spec['rough']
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
                or np.any(np.abs(feedback[:, 2]) > self.torque_limit_nm)
                or np.any(feedback[:, 3] > self.temperature_limit_c)):
            raise RuntimeError('Motor feedback exceeded speed, torque, or temperature limits')
        self.check_positions(feedback[:, 0])
        return state[:, 0], state[:, 1], feedback[:, 0]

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
        if np.any(np.abs(bounded - q) > self.tracking_error):
            raise RuntimeError('Motor position tracking error exceeds the calibrated limit')
        return bounded, dict(zip(self.motor_ids, map(float, bounded)))
