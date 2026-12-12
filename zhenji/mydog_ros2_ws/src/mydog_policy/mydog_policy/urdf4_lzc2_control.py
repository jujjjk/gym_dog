# Copyright (c) 2026-2027 zh
"""用实时反馈生成电机位置帧，按双板确认推进控制历史。"""

from collections import deque
from threading import Lock
from time import monotonic_ns

import numpy as np

from closed_loop.urdf4_motion import InputUnavailable
from .observation_pipeline import mount_rotation, quaternion_matrix
from .urdf4_lzc2_estimator import OnboardStateEstimator


class MotionInputs:
    def __init__(self):
        self.command_stamp = 0
        self.command = None
        self.states = deque(maxlen=16)
        self.lock = Lock()

    def command_received(self, values):
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError('Command contains nonfinite or malformed values')
        with self.lock:
            self.command = values
            self.command_stamp = monotonic_ns()

    def state_received(self, values):
        packet = np.asarray(values, dtype=np.float64)
        if packet.shape != (26,) or not np.isfinite(packet).all():
            raise ValueError('Expected exactly 26 finite URDF4 state fields')
        if not np.isin(packet[10:14], (0., 1.)).all() or np.any(packet[22:] < 0.):
            raise ValueError('Invalid foot contact or force fields')
        stamp_ns = int(packet[0]) * 1000
        if packet[0] != int(packet[0]) or not 0 <= monotonic_ns()-stamp_ns <= 60_000_000:
            raise ValueError('Invalid, stale, or foreign-clock URDF4 state timestamp')
        with self.lock:
            if self.states and stamp_ns <= self.states[-1][0]:
                raise ValueError('URDF4 state timestamp did not advance')
            self.states.append((stamp_ns, packet[1:].astype(np.float32)))

    def current_command(self, expiry_ns):
        with self.lock:
            if self.command is None or not 0 <= monotonic_ns()-self.command_stamp <= expiry_ns:
                raise InputUnavailable('Missing or stale motor/velocity command')
            return self.command

    def matching_state(self, reference_ns, skew_ns):
        now = monotonic_ns()
        with self.lock:
            candidates = [(abs(stamp-reference_ns), state) for stamp, state in self.states
                          if 0 <= now-stamp <= 60_000_000]
        if not candidates:
            raise InputUnavailable('No fresh URDF4 state from estimator')
        skew, state = min(candidates, key=lambda item: item[0])
        if skew > skew_ns:
            raise InputUnavailable('Estimator state is not aligned to the motor/IMU reference')
        return state


class JointControl:
    def __init__(self, profile, inputs):
        self.profile, self.inputs = profile, inputs

    def prime(self, observed, latest):
        desired = self.inputs.current_command(self.profile.command_timeout_ns)
        self.profile.check_positions(desired)
        _, _, self.previous = self.profile.observations(observed, latest)

    def propose(self, observed, latest):
        desired = self.inputs.current_command(self.profile.command_timeout_ns)
        _, _, actual = self.profile.observations(observed, latest)
        self.pending, targets = self.profile.targets(actual, self.previous, desired, bound_rate=True)
        return targets

    def confirm(self):
        self.previous = self.pending


class JogControl:
    """使用一个电机的反馈原始坐标执行相对位移，优化现场轴向确认。"""

    def __init__(self, motor_id, inputs, travel_rad=.05):
        if not 0 < travel_rad <= .05:
            raise ValueError('Jog travel must be in (0, 0.05] rad')
        self.motor_id, self.inputs, self.travel = motor_id, inputs, float(np.float32(travel_rad))
        self.center = None

    def prime(self, observed, latest):
        offset = float(self.inputs.current_command(200_000_000)[0])
        if abs(offset) > 1.e-6:
            raise InputUnavailable('Publish a zero jog offset until the motor is armed')
        q = float(latest[self.motor_id]['q'])
        if abs(q) + self.travel > 12.56:
            raise ValueError('Jog travel exceeds the motor protocol position range')
        self.center = q
        self.previous = self.center
        self._check_feedback(latest)

    def _check_feedback(self, latest):
        motor = latest[self.motor_id]
        q, dq, torque, temp = (float(motor[key]) for key in ('q', 'dq', 'torque', 'temperature'))
        if (not np.isfinite([q, dq, torque, temp]).all() or abs(q-self.center) > self.travel+.02
                or abs(dq) > .5 or abs(torque) > 1. or temp > 60.):
            raise RuntimeError('Jog motor feedback exceeded travel, speed, torque, or temperature limits')

    def propose(self, observed, latest):
        offset = float(self.inputs.current_command(200_000_000)[0])
        if abs(offset) > self.travel:
            raise ValueError('Jog offset exceeds configured relative travel')
        self._check_feedback(latest)
        desired = self.center+offset
        self.pending = self.previous+float(np.clip(desired-self.previous, -.003, .003))
        targets = {motor: state['q'] for motor, state in latest.items()}
        targets[self.motor_id] = self.pending
        return targets

    def confirm(self):
        self.previous = self.pending


class JointPolicyControl:
    """统一策略使用的本体坐标、启动条件和双板确认语义。"""

    def __init__(self, profile, inputs, policy):
        from .urdf4_lzc2_targets import JointTargets

        self.profile, self.inputs, self.policy = profile, inputs, policy
        self.motion = JointTargets(policy.contract)
        self.mount = mount_rotation(*profile.imu_mount_deg)
        self.previous_action = np.zeros(12, dtype=np.float32)
        self.warmed = False

    def _proprioception(self, observed, latest):
        profile = self.profile
        cmd = self.inputs.current_command(profile.command_timeout_ns)
        if not np.all((profile.command_min <= cmd) & (cmd <= profile.command_max)):
            raise ValueError('Velocity request outside the calibrated command envelope')
        imu = observed['imu']['values']
        imu_rotation = quaternion_matrix(imu['quat']) @ self.mount.T
        if imu_rotation[2, 2] < np.cos(profile.max_tilt_rad):
            raise RuntimeError('Base pitch/roll exceeded the calibrated limit')
        gyro = self.mount @ (np.asarray(imu['gyro']) - profile.gyro_bias)
        q, dq, actual = profile.observations(observed, latest)
        return cmd, gyro, imu_rotation, (q-profile.zero)*profile.sign, dq*profile.sign, actual

    def _start(self, cmd, q, actual):
        if np.any(cmd) or np.any(np.abs(q-self.motion.default) > self.profile.start_tolerance_rad):
            raise InputUnavailable('Policy startup requires zero velocity command and calibrated starting posture')
        self.motion.joint_target = (actual-self.profile.zero)*self.profile.sign
        self.motion.joint_rate.fill(0.)
        self.previous_action.fill(0.)
        self.previous = actual

    def _targets(self, raw, actual):
        q, rate = self.motion.preview_target(raw)
        desired = self.profile.zero+self.profile.sign*q
        bounded, targets = self.profile.targets(actual, self.previous, desired, bound_rate=False)
        clipped = np.clip(raw, -self.motion.action_limit, self.motion.action_limit)
        self.pending = q, rate, clipped, bounded
        return targets

    def confirm(self):
        self.motion.joint_target, self.motion.joint_rate, self.previous_action, self.previous = self.pending


class PolicyControl(JointPolicyControl):
    def __init__(self, profile, inputs, policy):
        super().__init__(profile, inputs, policy)
        self.estimator = (
            OnboardStateEstimator(**profile.onboard_estimator)
            if profile.state_source == 'onboard' else None
        )
        self.pending_estimate = None

    def _read(self, observed, latest, *, reset_estimator=False):
        from .urdf4_lzc2_runtime import TransitionSensors

        cmd, gyro, imu_rotation, q_policy, dq_policy, actual = self._proprioception(observed, latest)
        profile = self.profile
        if self.estimator is not None:
            tau_policy = profile.motor_torques(latest) * profile.sign
            if reset_estimator:
                raw_sensors = self.estimator.reset(q_policy, dq_policy, tau_policy, imu_rotation, gyro)
                pending_estimate = None
            else:
                raw_sensors, pending_estimate = self.estimator.preview(
                    q_policy, dq_policy, tau_policy, imu_rotation, gyro, dt=float(self.motion.dt)
                )
            sensors = TransitionSensors(*raw_sensors)
            return cmd, sensors, actual, pending_estimate

        state = self.inputs.matching_state(observed['reference_ns'], self.profile.state_skew_ns)
        xy, orientation, velocity = state[:2], state[2:6], state[6:9]
        orientation_wxyz = orientation[[3, 0, 1, 2]]
        rotation = quaternion_matrix(orientation_wxyz)
        if rotation[2, 2] < np.cos(self.profile.max_tilt_rad):
            raise RuntimeError('Base pitch/roll exceeded the calibrated limit')
        sensors = TransitionSensors(xy, orientation, velocity, gyro, -rotation[2], q_policy, dq_policy,
                                    state[9:13].astype(bool), state[13:21].reshape(4, 2), state[21:25])
        return cmd, sensors, actual, None

    def prime(self, observed, latest):
        from .urdf4_lzc2_runtime import TransitionRuntime

        cmd, sensors, actual, _ = self._read(observed, latest, reset_estimator=True)
        self.pending_estimate = None
        self._start(cmd, sensors.q, actual)
        if not self.warmed:
            warmup = TransitionRuntime(self.policy.contract, sensors, rough=self.profile.rough)
            for _ in range(20):
                self.policy.infer(warmup.observe(sensors, cmd, self.previous_action))
            self.warmed = True
        self.runtime = TransitionRuntime(self.policy.contract, sensors, rough=self.profile.rough)

    def propose(self, observed, latest):
        cmd, sensors, actual, self.pending_estimate = self._read(observed, latest)
        raw = self.policy.infer(self.runtime.observe(sensors, cmd, self.previous_action))
        return self._targets(raw, actual)

    def confirm(self):
        super().confirm()
        if self.pending_estimate is not None:
            self.estimator.commit(self.pending_estimate)
            self.pending_estimate = None
