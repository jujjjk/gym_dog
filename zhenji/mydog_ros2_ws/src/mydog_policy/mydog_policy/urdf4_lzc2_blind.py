# Copyright (c) 2026-2027 zh
"""纯本体策略只使用机身 IMU、12 路电机反馈、速度指令和已确认动作，支持四阶段自主起立与独立推理子进程。"""

from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from closed_loop.urdf4_motion import InputUnavailable
from .observation_pipeline import mount_rotation, quaternion_matrix
from .urdf4_lzc2_control import (
    PHASE_POLICY,
    PHASE_STAND_HOLD,
    PHASE_STAND_PREP,
    PHASE_STAND_RISE,
    _CALF_INDICES,
    _HANDOFF_GAIN_STEPS,
    _MAX_INFERENCE_HOLD_STEPS,
    _PREP_FIRST_INDICES,
    _SMOOTHERSTEP_MAX_DERIV,
    _ProcessFuture,
    _smootherstep,
)
from .urdf4_lzc2_direction import DirectionCorrector, DirectionCorrectorConfig
from .urdf4_lzc2_onnx import OnnxSession
from .urdf4_lzc2_return_zero import ReturnToZeroSequence
from .urdf4_lzc2_targets import JOINT_ORDER, JointTargets


FRAME_FIELDS = (
    'gyro*.25:3', 'gravity:3', 'command*[2,2,.25]:3', 'q-default:12', 'dq*.05:12',
    'previous_clipped_action:12',
)


def _blind_worker_main(conn, bundle_dir):
    """Run BlindOnnxPolicy in an isolated OS process (zero Python GIL contention with 50 Hz SPI)."""
    try:
        import os

        ncpu = os.cpu_count() or 0
        if ncpu >= 6 and hasattr(os, 'sched_setaffinity'):
            try:
                os.sched_setaffinity(0, set(range(ncpu - 2, ncpu)))
            except OSError:
                pass
        policy = BlindOnnxPolicy(bundle_dir)
        conn.send(('ready', None))
        while True:
            msg = conn.recv()
            kind = msg[0]
            if kind == 'close':
                break
            if kind == 'warmup':
                obs = np.asarray(msg[1], dtype=np.float32)
                for _ in range(20):
                    policy.infer(obs)
                conn.send(('ok', None))
            elif kind == 'infer':
                obs = np.asarray(msg[1], dtype=np.float32)
                action = policy.infer(obs)
                conn.send(('ok', np.asarray(action, dtype=np.float32)))
    except BaseException as exc:
        try:
            conn.send(('error', f'{type(exc).__name__}: {exc}'))
        except Exception:
            pass
    finally:
        conn.close()


class _BlindInferenceProcess:
    """Dedicated OS subprocess for BlindOnnxPolicy so the 50 Hz dual-SPI loop never contends on Python's GIL."""

    def __init__(self, bundle_dir):
        ctx = mp.get_context('spawn')
        parent, child = ctx.Pipe()
        self._conn = parent
        self._proc = ctx.Process(
            target=_blind_worker_main,
            args=(child, str(bundle_dir)),
            name='urdf4-blind-worker',
            daemon=True,
        )
        self._proc.start()
        child.close()
        status, payload = self._conn.recv()
        if status != 'ready':
            self.shutdown()
            raise RuntimeError(f'Blind policy worker failed to start: {payload}')

    def warmup(self, public_obs):
        self._conn.send(('warmup', np.asarray(public_obs, dtype=np.float32)))
        status, payload = self._conn.recv()
        if status != 'ok':
            raise RuntimeError(f'Blind policy worker warmup failed: {payload}')

    def submit_infer(self, public_obs):
        self._conn.send(('infer', np.asarray(public_obs, dtype=np.float32)))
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


class BlindOnnxPolicy(OnnxSession):
    def __init__(self, bundle):
        directory = Path(bundle)
        self.bundle_dir = directory
        self.model_path = directory / 'student.onnx'
        self.contract_path = directory / 'model_contract.json'
        self.contract = json.loads(self.contract_path.read_text(encoding='utf-8'))
        c = self.contract
        if (c['schema'] != 'urdf4_blind_v1' or c['public_size'] != 900 or c['frame_size'] != 45
                or c['history_length'] != 20 or tuple(c['public_frame']) != FRAME_FIELDS
                or tuple(c['joint_order']) != JOINT_ORDER or c['dt'] != .02
                or c['actuator']['control_dt_s'] != .02 or c['action_clip'] != 4.
                or c['normalization']['clip_actions'] != c['action_clip']):
            raise ValueError('Unsupported URDF4 blind deployment contract')
        super().__init__(self.model_path, c['onnx']['sha256'], [1, 900])


class BlindControl:
    """双板确认同一动作后，才推进观测历史、上一动作、限速器与方向修正状态；支持四阶段自主起立与独立推理子进程。"""

    def __init__(self, profile, inputs, policy, direction_corrector=None):
        self.profile, self.inputs, self.policy = profile, inputs, policy
        self.motion = JointTargets(policy.contract)
        self.mount = mount_rotation(*profile.imu_mount_deg)
        self.previous_action = np.zeros(12, dtype=np.float32)
        self.warmed = False

        self.history = np.empty((20, 45), dtype=np.float32)
        self.candidate = np.empty_like(self.history)
        self.first_frame = True
        self.obs_limit = policy.contract['normalization']['clip_observations']

        cfg = direction_corrector if direction_corrector is not None else getattr(profile, 'direction_corrector', None)
        if isinstance(cfg, dict):
            cfg = DirectionCorrectorConfig.from_dict(cfg)
        self.corrector = DirectionCorrector(cfg) if cfg is not None else None
        self.pending_corrector = None
        self.last_effective_cmd = np.zeros(3, dtype=np.float32)

        self._inference_proc = (
            _BlindInferenceProcess(policy.bundle_dir)
            if (profile.stand_up_enabled and hasattr(policy, 'bundle_dir'))
            else None
        )
        self._inference_pool = (
            None if self._inference_proc is not None
            else ThreadPoolExecutor(max_workers=1, thread_name_prefix='urdf4-blind')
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
        self.prep_start = None
        self.prep_step = 0
        self.prep_hip_steps = 0
        self.prep_total_steps = 0
        self.rise_start = None
        self.rise_step = 0
        self.rise_total_steps = 0
        self.hold_steps = 0
        self._stand_gz_samples = []
        self.calibrated_gyro_z_bias = 0.0
        self.hold_required_steps = (
            max(1, round(profile.stand_hold_s / float(self.motion.dt))) if profile.stand_hold_s > 0 else 0
        )
        self._hold_announced = False
        self._pending_phase = None
        self.pending = None
        self._return_seq = None

    def is_done(self):
        return self._return_seq is not None and self._return_seq.done

    def current_gains(self, default_kp, default_kd):
        """起立/保姿及切策略首拍保留起立增益，随后按已确认策略帧 15 拍线性切回常规增益；回零收尾交由回零状态机接管。"""
        if self._return_seq is not None and self._return_seq.active:
            return self._return_seq.current_gains()
        if not self.profile.stand_up_enabled:
            return default_kp, default_kd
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

    def _proprioception(self, observed, latest):
        cmd = self._read_command()
        imu_rotation, gyro, q, dq, actual = self._read_imu_and_motors(observed, latest)
        profile = self.profile
        return cmd, gyro, imu_rotation, (q - profile.zero) * profile.sign, dq * profile.sign, actual

    def _preview(self, cmd, gyro, gravity, q, dq):
        frame = self.candidate[0]
        frame[:3] = gyro * .25
        frame[3:6] = gravity
        frame[6:9] = cmd * (2., 2., .25)
        frame[9:21] = q - self.motion.default
        frame[21:33] = dq * .05
        frame[33:] = self.previous_action
        np.clip(frame, -self.obs_limit, self.obs_limit, out=frame)
        self.candidate[1:] = frame if self.first_frame else self.history[:-1]
        return self.candidate.reshape(1, 900)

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

    def _warmup_on_thread(self, public_obs):
        if self.warmed:
            return
        for _ in range(20):
            self.policy.infer(public_obs)
        self.warmed = True

    def prime(self, observed, latest):
        if self.profile.stand_up_enabled:
            _, _, _, _, actual = self._read_imu_and_motors(observed, latest)
            if not self.warmed:
                self.first_frame = True
                self.previous_action.fill(0.)
                warmup_obs = self._preview(
                    np.zeros(3, dtype=np.float32),
                    np.zeros(3, dtype=np.float32),
                    np.array([0., 0., -1.], dtype=np.float32),
                    self.motion.default.copy(),
                    np.zeros(12, dtype=np.float32),
                ).copy()
                if self._inference_proc is not None:
                    self._inference_proc.warmup(warmup_obs)
                    self.warmed = True
                else:
                    self._inference_pool.submit(self._warmup_on_thread, warmup_obs).result()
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
            self.previous_action.fill(0.)
            self.motion.joint_target = (actual - self.profile.zero) * self.profile.sign
            self.motion.joint_rate.fill(0.)
            self.first_frame = True
            self.pending = None
            self.pending_corrector = None
            self._pending_phase = None
            self._return_seq = None
            self._inference_future = None
            self._ready_action = None
            self._inference_started = False
            self._handoff_frame_sent = False
            self._inference_hold_steps = 0
            self._gain_steps = 0
            self._pending_action_ready = False
            self._pending_future_used = False
            self._stand_gz_samples = []
            self.calibrated_gyro_z_bias = 0.0
            if self.corrector is not None:
                self.corrector.reset(gyro_z_bias=0.0)
            self.last_effective_cmd = np.zeros(3, dtype=np.float32)
            print(
                f'URDF4 BLIND primed: model_id={self.policy.contract.get("model_id", "unknown")} '
                f'stand_up=True corrector={bool(self.corrector and self.corrector.cfg.enabled)}',
                flush=True,
            )
            return

        cmd, gyro, rotation, q, dq, actual = self._proprioception(observed, latest)
        if np.any(cmd) or np.any(np.abs(q - self.motion.default) > self.profile.start_tolerance_rad):
            raise InputUnavailable('Policy startup requires zero velocity command and calibrated starting posture')
        self.phase = PHASE_POLICY
        self.motion.joint_target = (actual - self.profile.zero) * self.profile.sign
        self.motion.joint_rate.fill(0.)
        self.previous_action.fill(0.)
        self.previous = actual
        self.first_frame = True
        self.pending = None
        self.pending_corrector = None
        self._pending_phase = None
        self._return_seq = None
        if self.corrector is not None:
            # gyro 已由 _proprioception() 扣除 profile.gyro_bias 并完成 mount 旋转，此处零偏置零防重复扣除
            self.corrector.reset(gyro_z_bias=0.0)
        self.last_effective_cmd = np.asarray(cmd, dtype=np.float32).copy()
        if not self.warmed:
            public = self._preview(cmd, gyro, -rotation[2], q, dq)
            for _ in range(20):
                self.policy.infer(public)
            self.warmed = True

    def _propose_action(self, actual, raw):
        q, rate = self.motion.preview_target(raw)
        desired = self.profile.zero + self.profile.sign * q
        bounded, targets = self.profile.targets(actual, self.previous, desired, bound_rate=False)
        clipped = np.clip(raw, -self.motion.action_limit, self.motion.action_limit)
        self.pending = q, rate, clipped, bounded
        return targets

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
            self.pending_corrector = None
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
            return targets

        if self.phase == PHASE_STAND_HOLD:
            _, gyro, _, dq, actual = self._read_imu_and_motors(observed, latest)
            bounded, targets = self.profile.targets(actual, self.previous, self.profile.stand_motor_target, bound_rate=True)
            q_policy = (actual - self.profile.zero) * self.profile.sign
            dq_policy = dq * self.profile.sign
            settled = (
                bool(np.all(np.abs(q_policy - self.motion.default) <= self.profile.start_tolerance_rad))
                and bool(np.all(np.abs(dq_policy) <= self.profile.stand_settle_speed))
            )
            next_hold = self.hold_steps + 1 if settled else 0
            if settled and next_hold > 5 and bool(np.all(np.abs(gyro) < 0.05)):
                self._stand_gz_samples.append(float(gyro[2]))
                if len(self._stand_gz_samples) > 200:
                    self._stand_gz_samples.pop(0)
            hold_done = settled and next_hold >= self.hold_required_steps
            trigger = self.profile.stand_auto_start_policy or self.inputs.policy_start_requested()
            if hold_done and not trigger and not self._hold_announced:
                print('URDF4 BLIND STAND_HOLD settled; publish ~/start_policy to enter ONNX policy.', flush=True)
                self._hold_announced = True
            next_phase = PHASE_POLICY if (hold_done and trigger) else PHASE_STAND_HOLD
            self._pending_phase = (next_phase, self.prep_step, self.rise_step, next_hold, bounded)
            self.pending = None
            return targets

        if not self._has_async_worker:
            cmd, gyro, rotation, q, dq, actual = self._proprioception(observed, latest)
            gravity = -rotation[2]
            if self.corrector is not None and self.corrector.cfg.enabled:
                eff_cmd, self.pending_corrector = self.corrector.preview(
                    cmd, dt=float(self.motion.dt), gyro_xyz=gyro, gravity_xyz=gravity
                )
            else:
                eff_cmd = cmd
                self.pending_corrector = None
            self.last_effective_cmd = np.asarray(eff_cmd, dtype=np.float32)
            raw = self.policy.infer(self._preview(eff_cmd, gyro, gravity, q, dq))
            return self._propose_action(actual, raw)

        # Async subprocess mode: never wait for ONNX inside the SPI submit window.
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
                    f'[WARN] Blind policy inference delayed ({self._inference_hold_steps} ticks); '
                    'holding last confirmed motor target (keeping motors enabled).',
                    flush=True,
                )
        bounded, targets = self.profile.targets(actual, self.previous, self.previous, bound_rate=False)
        self.pending = self.motion.joint_target, np.zeros_like(self.motion.joint_rate), self.previous_action, bounded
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
                self.rise_start = bounded.copy()
                self._plan_stand_rise(self.rise_start)
                print('URDF4 BLIND STAND_PREP complete -> lifting vertically in STAND_RISE.', flush=True)
            elif previous_phase == PHASE_STAND_RISE and next_phase == PHASE_STAND_HOLD:
                print('URDF4 BLIND STAND_RISE complete -> entering STAND_HOLD.', flush=True)
            elif previous_phase == PHASE_STAND_HOLD and next_phase == PHASE_POLICY:
                self.previous_action.fill(0.)
                self.motion.joint_target = (bounded - self.profile.zero) * self.profile.sign
                self.motion.joint_rate.fill(0.)
                self.first_frame = True
                self._inference_started = False
                self._handoff_frame_sent = False
                self._inference_hold_steps = 0
                self._gain_steps = 0
                calibrated_gz_bias = 0.0
                if len(self._stand_gz_samples) >= 10:
                    limit = float(getattr(self.corrector.cfg, 'bias_limit_rad_s', 0.03)) if self.corrector is not None else 0.03
                    calibrated_gz_bias = float(np.clip(np.median(self._stand_gz_samples), -limit, limit))
                self.calibrated_gyro_z_bias = calibrated_gz_bias
                if self.corrector is not None:
                    self.corrector.reset(gyro_z_bias=calibrated_gz_bias)
                print(
                    f'URDF4 BLIND STAND_HOLD -> entering ONNX POLICY closed loop '
                    f'(model_id={self.policy.contract.get("model_id", "unknown")}, '
                    f'gyro_z_bias={calibrated_gz_bias:+.5f} rad/s from {len(self._stand_gz_samples)} quiet ticks).',
                    flush=True,
                )
            return

        self.motion.joint_target, self.motion.joint_rate, self.previous_action, self.previous = self.pending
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
            return

        if self.corrector is not None and self.pending_corrector is not None:
            self.corrector.commit(self.pending_corrector)
            self.pending_corrector = None
        self.history, self.candidate = self.candidate, self.history
        self.first_frame = False

    def needs_confirmed_observation(self):
        if self._return_seq is not None and self._return_seq.active:
            return False
        return self._has_async_worker and self.phase == PHASE_POLICY

    def observe_confirmed(self, observed, latest):
        """Feed the isolated ONNX worker from the sample collected after successful dual-board CAN TX."""
        cmd, gyro, rotation, q, dq, _ = self._proprioception(observed, latest)
        gravity = -rotation[2]
        future = self._inference_future
        if future is not None:
            if not future.done():
                return
            self._ready_action = future.result()

        reset = not self._inference_started
        if reset:
            self.first_frame = True
            if self.corrector is not None:
                self.corrector.reset(gyro_z_bias=self.calibrated_gyro_z_bias)
        if self.corrector is not None and self.corrector.cfg.enabled:
            eff_cmd = self.corrector.step(cmd, dt=float(self.motion.dt), gyro_xyz=gyro, gravity_xyz=gravity)
        else:
            eff_cmd = cmd
        self.last_effective_cmd = np.asarray(eff_cmd, dtype=np.float32)

        public_obs = self._preview(eff_cmd, gyro, gravity, q, dq).copy()
        self.history, self.candidate = self.candidate, self.history
        self.first_frame = False

        if self._inference_proc is not None:
            self._inference_future = self._inference_proc.submit_infer(public_obs)
        else:
            self._inference_future = self._inference_pool.submit(self.policy.infer, public_obs)
        self._inference_started = True
