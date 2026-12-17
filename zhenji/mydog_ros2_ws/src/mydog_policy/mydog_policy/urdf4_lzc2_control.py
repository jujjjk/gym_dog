# Copyright (c) 2026-2027 zh
"""用实时反馈生成电机位置帧，按双板确认推进控制历史。"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
from threading import Lock
from time import monotonic_ns

import numpy as np

from closed_loop.urdf4_motion import InputUnavailable
from .observation_pipeline import mount_rotation, quaternion_matrix
from .urdf4_lzc2_estimator import OnboardStateEstimator
from .urdf4_lzc2_return_zero import ReturnToZeroSequence


PHASE_STAND_PREP = 'STAND_PREP'
PHASE_STAND_RISE = 'STAND_RISE'
PHASE_STAND_HOLD = 'STAND_HOLD'
PHASE_POLICY = 'POLICY'
_HIP_INDICES = (0, 3, 6, 9)
_THIGH_INDICES = (1, 4, 7, 10)
_CALF_INDICES = (2, 5, 8, 11)
_PREP_FIRST_INDICES = _HIP_INDICES + _THIGH_INDICES
_LEG_INDICES = (1, 2, 4, 5, 7, 8, 10, 11)
_SMOOTHERSTEP_MAX_DERIV = 1.875
_HANDOFF_GAIN_STEPS = 15
_MAX_INFERENCE_HOLD_STEPS = 3


def _policy_worker_main(conn, model_path, contract_path, rough):
    """Run TransitionRuntime + OnnxPolicy in an isolated OS process (zero GIL contention with SPI)."""
    try:
        import os
        import torch
        from .urdf4_lzc2_onnx import OnnxPolicy
        from .urdf4_lzc2_runtime import TransitionRuntime, TransitionSensors

        ncpu = os.cpu_count() or 0
        if ncpu >= 6 and hasattr(os, 'sched_setaffinity'):
            try:
                os.sched_setaffinity(0, set(range(ncpu - 2, ncpu)))
            except OSError:
                pass
        torch.set_num_threads(1)
        policy = OnnxPolicy(model_path, contract_path)
        runtime = None
        conn.send(('ready', None))
        while True:
            msg = conn.recv()
            kind = msg[0]
            if kind == 'close':
                break
            if kind == 'warmup':
                sensors = TransitionSensors(*msg[1])
                zero_cmd = np.zeros(3, dtype=np.float32)
                zero_action = np.zeros(12, dtype=np.float32)
                warmup = TransitionRuntime(policy.contract, sensors, rough=rough)
                public = warmup.observe(sensors, zero_cmd, zero_action)
                for _ in range(20):
                    policy.infer(public)
                runtime = TransitionRuntime(policy.contract, sensors, rough=rough)
                conn.send(('ok', None))
            elif kind == 'infer':
                sensors_tuple, cmd, prev_action, reset_pose = msg[1:]
                sensors = TransitionSensors(*sensors_tuple)
                if reset_pose:
                    runtime.reset_start_pose(sensors)
                action = policy.infer(runtime.observe(sensors, cmd, prev_action))
                conn.send(('ok', np.asarray(action, dtype=np.float32)))
    except BaseException as exc:
        try:
            conn.send(('error', f'{type(exc).__name__}: {exc}'))
        except Exception:
            pass
    finally:
        conn.close()


class _ProcessFuture:
    """Non-blocking Future-compatible handle backed by a multiprocessing Pipe."""

    def __init__(self, conn):
        self._conn = conn
        self._done = False
        self._value = None
        self._error = None

    def _poll_once(self):
        if self._done:
            return True
        if not self._conn.poll(0):
            return False
        status, payload = self._conn.recv()
        self._done = True
        if status == 'error':
            self._error = RuntimeError(f'Policy worker failed: {payload}')
        else:
            self._value = payload
        return True

    def done(self):
        return self._poll_once()

    def result(self, timeout=None):
        if not self._done:
            if timeout is not None and not self._conn.poll(timeout):
                raise TimeoutError('Policy worker timed out')
            status, payload = self._conn.recv()
            self._done = True
            if status == 'error':
                self._error = RuntimeError(f'Policy worker failed: {payload}')
            else:
                self._value = payload
        if self._error is not None:
            raise self._error
        return self._value


class _PolicyInferenceProcess:
    """Dedicated OS subprocess for ONNX + TransitionRuntime so the 50 Hz SPI loop never contends on Python's GIL."""

    def __init__(self, model_path, contract_path, rough):
        ctx = mp.get_context('spawn')
        parent, child = ctx.Pipe()
        self._conn = parent
        self._proc = ctx.Process(
            target=_policy_worker_main,
            args=(child, model_path, contract_path, bool(rough)),
            name='urdf4-policy-worker',
            daemon=True,
        )
        self._proc.start()
        child.close()
        status, payload = self._conn.recv()
        if status != 'ready':
            self.shutdown()
            raise RuntimeError(f'Policy worker failed to start: {payload}')

    def warmup(self, sensors):
        self._conn.send(('warmup', tuple(sensors)))
        status, payload = self._conn.recv()
        if status != 'ok':
            raise RuntimeError(f'Policy worker warmup failed: {payload}')

    def submit_infer(self, sensors, cmd, previous_action, reset_pose):
        self._conn.send(('infer', tuple(sensors), np.asarray(cmd, dtype=np.float32),
                         np.asarray(previous_action, dtype=np.float32), bool(reset_pose)))
        return _ProcessFuture(self._conn)

    def shutdown(self, wait=True, cancel_futures=True):
        try:
            if self._proc.is_alive():
                self._conn.send(('close', None))
        except Exception:
            pass
        try:
            self._conn.close()
        except Exception:
            pass
        if wait:
            self._proc.join(timeout=2.0)
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=1.0)


def _smootherstep(progress):
    s = float(np.clip(progress, 0.0, 1.0))
    return s * s * s * (s * (6.0 * s - 15.0) + 10.0)


class MotionInputs:
    def __init__(self):
        self.command_stamp = 0
        self.command = None
        self.states = deque(maxlen=16)
        self._policy_start = False
        self._return_to_zero = False
        self.lock = Lock()

    def request_policy_start(self):
        with self.lock:
            self._policy_start = True

    def policy_start_requested(self):
        with self.lock:
            return self._policy_start

    def request_return_to_zero(self):
        with self.lock:
            self._return_to_zero = True

    def return_to_zero_requested(self):
        with self.lock:
            return self._return_to_zero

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

    def current_command_or_zero(self, expiry_ns, width=3):
        with self.lock:
            if self.command is None or not 0 <= monotonic_ns()-self.command_stamp <= expiry_ns:
                return np.zeros(width, dtype=np.float32)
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


class PolicyControl:
    def __init__(self, profile, inputs, policy):
        from .urdf4_lzc2_policy import ShadowReplay

        self.profile, self.inputs, self.policy = profile, inputs, policy
        self.motion = ShadowReplay(policy.contract)
        self.mount = mount_rotation(*profile.imu_mount_deg)
        self.estimator = (
            OnboardStateEstimator(**profile.onboard_estimator)
            if profile.state_source == 'onboard' else None
        )
        self.pending_estimate = None
        self.previous_action = np.zeros(12, dtype=np.float32)
        self.warmed = False
        self._inference_proc = (
            _PolicyInferenceProcess(policy.model_path, policy.contract_path, profile.rough)
            if (profile.stand_up_enabled and hasattr(policy, 'model_path') and hasattr(policy, 'contract_path'))
            else None
        )
        self._inference_pool = (
            None if self._inference_proc is not None
            else ThreadPoolExecutor(max_workers=1, thread_name_prefix='urdf4-policy')
            if profile.stand_up_enabled else None
        )
        self._has_async_worker = (self._inference_proc is not None) or (self._inference_pool is not None)
        self._inference_future = None
        self._ready_action = None
        self._inference_started = False
        self._handoff_frame_sent = False
        self._inference_hold_steps = 0
        self._gain_steps = 0
        self._pending_action_ready = False
        self._pending_future_used = False
        self.phase = PHASE_STAND_PREP if profile.stand_up_enabled else PHASE_POLICY
        self.runtime = None
        self.prep_start = None
        self.prep_step = 0
        self.prep_hip_steps = 0
        self.prep_total_steps = 0
        self.rise_start = None
        self.rise_step = 0
        self.rise_total_steps = 0
        self.hold_steps = 0
        self.hold_required_steps = max(1, round(profile.stand_hold_s / float(self.motion.dt))) if profile.stand_hold_s > 0 else 0
        self._hold_announced = False
        self._pending_phase = None
        self._return_seq = None

    def is_done(self):
        return self._return_seq is not None and self._return_seq.done

    def current_gains(self, default_kp, default_kd):
        """首拍保留起立增益，按已确认的策略目标逐步切回常规增益；回零收尾阶段交由回零状态机平滑接管。"""
        if self._return_seq is not None and self._return_seq.active:
            return self._return_seq.current_gains()
        if self.phase != PHASE_POLICY:
            return self.profile.stand_kp, self.profile.stand_kd
        if not self._has_async_worker or self._gain_steps >= _HANDOFF_GAIN_STEPS:
            return default_kp, default_kd
        fraction = (self._gain_steps + int(self._pending_action_ready)) / _HANDOFF_GAIN_STEPS
        kp, kd = self.profile.stand_kp, self.profile.stand_kd
        return kp + fraction * (default_kp - kp), kd + fraction * (default_kd - kd)

    def close(self):
        if self._inference_proc is not None:
            self._inference_proc.shutdown(wait=True)
        if self._inference_pool is not None:
            try:
                self._inference_pool.shutdown(wait=True, cancel_futures=True)
            except TypeError:
                self._inference_pool.shutdown(wait=True)

    def _read_command(self):
        profile = self.profile
        if profile.command_timeout_action == 'zero':
            cmd = self.inputs.current_command_or_zero(profile.command_timeout_ns, 3)
        else:
            cmd = self.inputs.current_command(profile.command_timeout_ns)
        if not np.all((profile.command_min <= cmd) & (cmd <= profile.command_max)):
            cmd = np.clip(cmd, profile.command_min, profile.command_max)
        return cmd

    def _read_imu_and_motors(self, observed, latest):
        profile = self.profile
        imu = observed['imu']['values']
        imu_rotation = quaternion_matrix(imu['quat']) @ self.mount.T
        if imu_rotation[2, 2] < np.cos(profile.max_tilt_rad):
            raise RuntimeError('Base pitch/roll exceeded the calibrated limit')
        gyro = self.mount @ (np.asarray(imu['gyro']) - profile.gyro_bias)
        q, dq, actual = profile.observations(observed, latest)
        return imu_rotation, gyro, q, dq, actual

    def _read(self, observed, latest, *, reset_estimator=False):
        from .urdf4_lzc2_runtime import TransitionSensors

        profile = self.profile
        cmd = self._read_command()
        imu_rotation, gyro, q, dq, actual = self._read_imu_and_motors(observed, latest)
        q_policy = (q - profile.zero) * profile.sign
        dq_policy = dq * profile.sign
        if self.estimator is not None:
            tau_policy = profile.motor_torques(latest) * profile.sign
            if reset_estimator:
                raw_sensors, pending_estimate = self.estimator.preview_reset(
                    q_policy, dq_policy, tau_policy, imu_rotation, gyro
                )
            else:
                raw_sensors, pending_estimate = self.estimator.preview(
                    q_policy, dq_policy, tau_policy, imu_rotation, gyro, dt=float(self.motion.dt)
                )
            sensors = TransitionSensors(*raw_sensors)
            return cmd, sensors, actual, pending_estimate

        state = self.inputs.matching_state(observed['reference_ns'], profile.state_skew_ns)
        xy, orientation, velocity = state[:2], state[2:6], state[6:9]
        orientation_wxyz = orientation[[3, 0, 1, 2]]
        rotation = quaternion_matrix(orientation_wxyz)
        if rotation[2, 2] < np.cos(profile.max_tilt_rad):
            raise RuntimeError('Base pitch/roll exceeded the calibrated limit')
        sensors = TransitionSensors(xy, orientation, velocity, gyro, -rotation[2],
                                    q_policy, dq_policy,
                                    state[9:13].astype(bool), state[13:21].reshape(4, 2), state[21:25])
        return cmd, sensors, actual, None

    def _warmup_policy(self, sensors):
        from .urdf4_lzc2_runtime import TransitionRuntime

        if self.warmed:
            return
        zero_cmd = np.zeros(3, dtype=np.float32)
        zero_action = np.zeros(12, dtype=np.float32)
        warmup = TransitionRuntime(self.policy.contract, sensors, rough=self.profile.rough)
        public = warmup.observe(sensors, zero_cmd, zero_action)
        for _ in range(20):
            self.policy.infer(public)
        if self._inference_pool is not None:
            self.runtime = TransitionRuntime(self.policy.contract, sensors, rough=self.profile.rough)
        self.warmed = True

    def _infer(self, sensors, cmd, previous_action, reset_pose):
        if reset_pose:
            self.runtime.reset_start_pose(sensors)
        return self.policy.infer(self.runtime.observe(sensors, cmd, previous_action))

    def _plan_stand_prep(self, start_motor_q):
        profile = self.profile
        dt = float(self.motion.dt)
        target = profile.pre_stand_motor_target
        delta = np.abs(target - start_motor_q)
        safe_speed = np.maximum(profile.speed * np.float32(0.8), np.float32(0.1))
        hip_frac = profile.stand_hip_first_fraction
        if hip_frac > 0.0:
            first_min_s = float(np.max(_SMOOTHERSTEP_MAX_DERIV * delta[list(_PREP_FIRST_INDICES)] / safe_speed[list(_PREP_FIRST_INDICES)]))
            calf_min_s = float(np.max(_SMOOTHERSTEP_MAX_DERIV * delta[list(_CALF_INDICES)] / safe_speed[list(_CALF_INDICES)]))
            hip_s = max(profile.stand_prep_duration_s * hip_frac, first_min_s)
            leg_s = max(profile.stand_prep_duration_s * (1.0 - hip_frac), calf_min_s)
            self.prep_hip_steps = max(1, int(np.ceil(hip_s / dt)))
            self.prep_total_steps = self.prep_hip_steps + max(1, int(np.ceil(leg_s / dt)))
        else:
            total_min_s = float(np.max(_SMOOTHERSTEP_MAX_DERIV * delta / safe_speed))
            total_s = max(profile.stand_prep_duration_s, total_min_s)
            self.prep_hip_steps = 0
            self.prep_total_steps = max(1, int(np.ceil(total_s / dt)))

    def _plan_stand_rise(self, rise_start_q):
        profile = self.profile
        dt = float(self.motion.dt)
        delta = np.abs(profile.stand_motor_target - rise_start_q)
        safe_speed = np.maximum(profile.speed * np.float32(0.8), np.float32(0.1))
        total_min_s = float(np.max(_SMOOTHERSTEP_MAX_DERIV * delta / safe_speed))
        total_s = max(profile.stand_rise_duration_s, total_min_s)
        self.rise_total_steps = max(1, int(np.ceil(total_s / dt)))

    def _stand_prep_desired(self, next_step):
        target = self.profile.pre_stand_motor_target
        if self.prep_hip_steps == 0:
            s = _smootherstep(next_step / self.prep_total_steps)
            return (self.prep_start + (target - self.prep_start) * np.float32(s)).astype(np.float32)
        desired = self.prep_start.copy()
        s_first = _smootherstep(next_step / self.prep_hip_steps)
        for idx in _PREP_FIRST_INDICES:
            desired[idx] = self.prep_start[idx] + (target[idx] - self.prep_start[idx]) * np.float32(s_first)
        if next_step > self.prep_hip_steps:
            calf_steps = self.prep_total_steps - self.prep_hip_steps
            s_calf = _smootherstep((next_step - self.prep_hip_steps) / calf_steps)
            for idx in _CALF_INDICES:
                desired[idx] = self.prep_start[idx] + (target[idx] - self.prep_start[idx]) * np.float32(s_calf)
        return desired

    def _stand_rise_desired(self, next_step):
        s = _smootherstep(next_step / self.rise_total_steps)
        target = self.profile.stand_motor_target
        return (self.rise_start + (target - self.rise_start) * np.float32(s)).astype(np.float32)

    def prime(self, observed, latest):
        from .urdf4_lzc2_runtime import TransitionRuntime, TransitionSensors

        if self.profile.stand_up_enabled:
            _, _, _, _, actual = self._read_imu_and_motors(observed, latest)
            if not self.warmed:
                # Initialise the observation runtime and warm ONNX on the worker before ARM.
                warmup_sensors = TransitionSensors(
                    np.zeros(2, dtype=np.float32),
                    np.array([0., 0., 0., 1.], dtype=np.float32),
                    np.zeros(3, dtype=np.float32),
                    np.zeros(3, dtype=np.float32),
                    np.array([0., 0., -1.], dtype=np.float32),
                    self.motion.default.copy(),
                    np.zeros(12, dtype=np.float32),
                    np.ones(4, dtype=bool),
                    np.zeros((4, 2), dtype=np.float32),
                    np.full(4, 30., dtype=np.float32),
                )
                if self._inference_proc is not None:
                    self._inference_proc.warmup(warmup_sensors)
                    self.warmed = True
                else:
                    self._inference_pool.submit(self._warmup_policy, warmup_sensors).result()
            self.prep_start = actual.copy()
            self._plan_stand_prep(self.prep_start)
            self.rise_start = self.profile.pre_stand_motor_target.copy()
            self._plan_stand_rise(self.rise_start)
            self.phase = PHASE_STAND_PREP
            self.prep_step = 0
            self.rise_step = 0
            self.hold_steps = 0
            self._hold_announced = False
            self.previous = actual.copy()
            self.previous_action = np.zeros(12, dtype=np.float32)
            self.motion.joint_target = (actual - self.profile.zero) * self.profile.sign
            self.motion.joint_rate = np.zeros(12, dtype=np.float32)
            self.pending = None
            self.pending_estimate = None
            self._pending_phase = None
            self._return_seq = None
            return

        cmd, sensors, actual, estimate = self._read(observed, latest, reset_estimator=True)
        if np.any(cmd) or np.any(np.abs(sensors.q-self.motion.default) > self.profile.start_tolerance_rad):
            raise InputUnavailable('Policy startup requires zero velocity command and calibrated starting posture')
        self._warmup_policy(sensors)
        self.phase = PHASE_POLICY
        self.runtime = TransitionRuntime(self.policy.contract, sensors, rough=self.profile.rough)
        if estimate is not None:
            self.estimator.commit(estimate)
        self.motion.joint_target = (actual-self.profile.zero)*self.profile.sign
        self.motion.joint_rate = np.zeros(12, dtype=np.float32)
        self.previous = actual
        self.pending_estimate = None
        self._pending_phase = None
        self._return_seq = None

    def propose(self, observed, latest):
        if self._return_seq is not None and self._return_seq.active:
            _, _, _, _, actual = self._read_imu_and_motors(observed, latest)
            return self._return_seq.propose(actual, self.previous, latest)
        if self.inputs.return_to_zero_requested():
            _, _, _, _, actual = self._read_imu_and_motors(observed, latest)
            cur_kp, cur_kd = self.current_gains(self.profile.kp, self.profile.kd)
            seq = ReturnToZeroSequence(self.profile, dt=float(self.motion.dt))
            seq.start(self.previous, cur_kp, cur_kd)
            self._return_seq = seq
            self._pending_phase = None
            self.pending = None
            self.pending_estimate = None
            return self._return_seq.propose(actual, self.previous, latest)

        if self.phase == PHASE_STAND_PREP:
            _, _, _, _, actual = self._read_imu_and_motors(observed, latest)
            next_step = self.prep_step + 1
            desired = self._stand_prep_desired(next_step)
            if next_step % 25 == 0 or next_step == self.prep_total_steps:
                torques = self.profile.motor_torques(latest)
                print(
                    f'[PREP {next_step}/{self.prep_total_steps}] '
                    f'FL({actual[1]:+.2f},{actual[2]:+.2f}) FR({actual[4]:+.2f},{actual[5]:+.2f}) '
                    f'RL({actual[7]:+.2f},{actual[8]:+.2f}) RR({actual[10]:+.2f},{actual[11]:+.2f}) '
                    f'max|tau|={float(np.max(np.abs(torques))):.2f}Nm',
                    flush=True,
                )
            bounded, targets = self.profile.targets(actual, self.previous, desired, bound_rate=True)
            next_phase = PHASE_STAND_RISE if next_step >= self.prep_total_steps else PHASE_STAND_PREP
            self._pending_phase = (next_phase, next_step, 0, 0, bounded)
            self.pending = None
            self.pending_estimate = None
            return targets

        if self.phase == PHASE_STAND_RISE:
            _, _, _, _, actual = self._read_imu_and_motors(observed, latest)
            next_step = self.rise_step + 1
            desired = self._stand_rise_desired(next_step)
            if next_step % 25 == 0 or next_step == self.rise_total_steps:
                torques = self.profile.motor_torques(latest)
                print(
                    f'[RISE {next_step}/{self.rise_total_steps}] '
                    f'FL({actual[1]:+.2f},{actual[2]:+.2f}) FR({actual[4]:+.2f},{actual[5]:+.2f}) '
                    f'RL({actual[7]:+.2f},{actual[8]:+.2f}) RR({actual[10]:+.2f},{actual[11]:+.2f}) '
                    f'max|tau|={float(np.max(np.abs(torques))):.2f}Nm',
                    flush=True,
                )
            bounded, targets = self.profile.targets(actual, self.previous, desired, bound_rate=True)
            next_phase = PHASE_STAND_HOLD if next_step >= self.rise_total_steps else PHASE_STAND_RISE
            self._pending_phase = (next_phase, self.prep_step, next_step, 0, bounded)
            self.pending = None
            self.pending_estimate = None
            return targets

        if self.phase == PHASE_STAND_HOLD:
            _, _, _, dq, actual = self._read_imu_and_motors(observed, latest)
            bounded, targets = self.profile.targets(actual, self.previous, self.profile.stand_motor_target, bound_rate=True)
            q_policy = (actual - self.profile.zero) * self.profile.sign
            dq_policy = dq * self.profile.sign
            settled = (
                bool(np.all(np.abs(q_policy - self.motion.default) <= self.profile.start_tolerance_rad))
                and bool(np.all(np.abs(dq_policy) <= self.profile.stand_settle_speed))
            )
            next_hold = self.hold_steps + 1 if settled else 0
            hold_done = settled and next_hold >= self.hold_required_steps
            trigger = self.profile.stand_auto_start_policy or self.inputs.policy_start_requested()
            if hold_done and not trigger and not self._hold_announced:
                print('URDF4 STAND_HOLD settled; publish ~/start_policy to enter ONNX policy.', flush=True)
                self._hold_announced = True
            next_phase = PHASE_POLICY if (hold_done and trigger) else PHASE_STAND_HOLD
            self._pending_phase = (next_phase, self.prep_step, self.rise_step, next_hold, bounded)
            self.pending = None
            self.pending_estimate = None
            return targets

        if not self._has_async_worker:
            cmd, sensors, actual, self.pending_estimate = self._read(observed, latest)
            return self._propose_action(actual, self._infer(sensors, cmd, self.previous_action, False))

        # The controller never waits for PyTorch/ONNX inside the SPI submit window.
        # Use fresh motor feedback to guard every candidate, including a hold frame.
        self._read_command()
        _, _, _, _, actual = self._read_imu_and_motors(observed, latest)
        future = self._inference_future
        self._pending_future_used = self._handoff_frame_sent and future is not None and future.done()
        raw = None
        if self._handoff_frame_sent:
            raw = future.result() if self._pending_future_used else self._ready_action
        self._pending_action_ready = raw is not None
        if self._pending_action_ready:
            return self._propose_action(actual, raw)
        if self._inference_hold_steps >= _MAX_INFERENCE_HOLD_STEPS:
            if (self._inference_hold_steps == _MAX_INFERENCE_HOLD_STEPS
                    or self._inference_hold_steps % 25 == 0):
                print(
                    f'[WARN] Policy inference delayed ({self._inference_hold_steps} ticks); '
                    'holding last confirmed motor target (keeping motors enabled).',
                    flush=True,
                )
        bounded, targets = self.profile.targets(actual, self.previous, self.previous, bound_rate=False)
        self.pending = self.motion.joint_target, np.zeros_like(self.motion.joint_rate), self.previous_action, bounded
        return targets

    def _propose_action(self, actual, raw):
        q, rate = self.motion.preview_target(raw)
        desired = self.profile.zero+self.profile.sign*q
        bounded, targets = self.profile.targets(actual, self.previous, desired, bound_rate=False)
        clipped = np.clip(raw, -self.motion.action_limit, self.motion.action_limit)
        self.pending = q, rate, clipped, bounded
        return targets

    def confirm(self):
        if self._return_seq is not None and self._return_seq.active:
            self.previous = self._return_seq.confirm()
            self.phase = self._return_seq.phase
            return

        if self._pending_phase is not None:
            next_phase, next_prep, next_rise, next_hold, bounded = self._pending_phase
            previous_phase = self.phase
            self.phase = next_phase
            self.prep_step = next_prep
            self.rise_step = next_rise
            self.hold_steps = next_hold
            self.previous = bounded
            self._pending_phase = None
            if previous_phase == PHASE_STAND_PREP and next_phase == PHASE_STAND_RISE:
                # Re-anchor STAND_RISE from the confirmed end-of-prep target for C0/C1 continuity.
                self.rise_start = bounded.copy()
                self._plan_stand_rise(self.rise_start)
                print('URDF4 STAND_PREP complete -> lifting vertically in STAND_RISE.', flush=True)
            elif previous_phase == PHASE_STAND_RISE and next_phase == PHASE_STAND_HOLD:
                print('URDF4 STAND_RISE complete -> entering STAND_HOLD.', flush=True)
            elif previous_phase == PHASE_STAND_HOLD and next_phase == PHASE_POLICY:
                self.previous_action = np.zeros(12, dtype=np.float32)
                self.motion.joint_target = (bounded - self.profile.zero) * self.profile.sign
                self.motion.joint_rate = np.zeros(12, dtype=np.float32)
                print('URDF4 STAND_HOLD -> entering ONNX POLICY closed loop.', flush=True)
            return

        self.motion.joint_target, self.motion.joint_rate, self.previous_action, self.previous = self.pending
        if self.estimator is not None and self.pending_estimate is not None:
            self.estimator.commit(self.pending_estimate)
            self.pending_estimate = None
        if self._has_async_worker:
            if self._pending_action_ready:
                self._ready_action = None
                if self._pending_future_used:
                    self._inference_future = None
                self._inference_hold_steps = 0
                self._gain_steps = min(self._gain_steps + 1, _HANDOFF_GAIN_STEPS)
            elif self._handoff_frame_sent:
                self._inference_hold_steps += 1
            self._handoff_frame_sent = True
            self._pending_action_ready = False
            self._pending_future_used = False

    def needs_confirmed_observation(self):
        if self._return_seq is not None and self._return_seq.active:
            return False
        return self._has_async_worker and self.phase == PHASE_POLICY

    def observe_confirmed(self, observed, latest):
        """Feed the worker from the sample collected after successful dual-board CAN TX."""
        reset = not self._inference_started
        cmd, sensors, _, estimate = self._read(observed, latest, reset_estimator=reset)
        if estimate is not None:
            self.estimator.commit(estimate)
        future = self._inference_future
        if future is not None:
            if not future.done():
                return
            # A result can finish between propose and confirm. Save it for the next
            # frame and start computing from the newest confirmed observation now.
            self._ready_action = future.result()
        if self._inference_proc is not None:
            self._inference_future = self._inference_proc.submit_infer(
                sensors, cmd, self.previous_action, reset
            )
        else:
            self._inference_future = self._inference_pool.submit(
                self._infer, sensors, cmd, self.previous_action, reset
            )
        self._inference_started = True
