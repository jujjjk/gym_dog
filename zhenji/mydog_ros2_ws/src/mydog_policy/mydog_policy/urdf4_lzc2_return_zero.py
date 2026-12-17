# Copyright (c) 2026-2027 zh
"""URDF4 运动后安全回站立 -> 屈膝下蹲 -> 回零点并停机节点与状态机。

支持两种运行模式：
1. 触发模式（默认 mode=auto/trigger）：当 `mydog_urdf4_lzc2_motion` 正在运行时，
   先发送短暂零速制动，再在**同一 SPI 使能会话内**发送 `~/return_to_zero`，
   让控制器无缝完成：回站立 (RETURN_STAND) -> 垂直屈膝下蹲 (RETURN_CROUCH)
   -> 先收小腿落腹再回大臂到 0 点 (RETURN_ZERO) -> 安全停机去使能 (DISARM)，全程不掉电砸地。
2. 独立模式（mode=standalone 且 enable_motion:=true）：无主运动节点运行时，
   直接独占 SPI 依次执行 回站立 -> 屈膝下蹲 -> 回 0 点 -> 停机去使能。
"""

from contextlib import ExitStack
import json
from pathlib import Path
from threading import Event, Thread
import time

import numpy as np

from .observation_pipeline import mount_rotation, quaternion_matrix


PHASE_RETURN_STAND = 'RETURN_STAND'
PHASE_RETURN_CROUCH = 'RETURN_CROUCH'
PHASE_RETURN_ZERO = 'RETURN_ZERO'
PHASE_RETURN_DONE = 'RETURN_DONE'
RETURN_PHASES = (
    PHASE_RETURN_STAND,
    PHASE_RETURN_CROUCH,
    PHASE_RETURN_ZERO,
    PHASE_RETURN_DONE,
)

_HIP_INDICES = (0, 3, 6, 9)
_THIGH_INDICES = (1, 4, 7, 10)
_CALF_INDICES = (2, 5, 8, 11)
_UPPER_INDICES = _HIP_INDICES + _THIGH_INDICES
_SMOOTHERSTEP_MAX_DERIV = 1.875


def _smootherstep(progress):
    s = float(np.clip(progress, 0.0, 1.0))
    return s * s * s * (s * (6.0 * s - 15.0) + 10.0)


class ReturnToZeroSequence:
    """三阶段平滑收尾状态机：回站立 (RETURN_STAND) -> 垂直屈膝 (RETURN_CROUCH) -> 收腿回零 (RETURN_ZERO) -> DONE。

    所有阶段均采用 C0/C1 连续 smootherstep 轨迹，且严格遵循 propose() 幂等、confirm() 提交的事务约束。
    """

    def __init__(
        self,
        profile,
        *,
        dt=0.02,
        stand_duration_s=1.2,
        stand_hold_s=0.5,
        crouch_duration_s=2.4,
        crouch_hold_s=0.3,
        zero_duration_s=2.0,
        zero_calf_first_fraction=0.60,
        zero_hold_s=0.4,
        skip_stand=False,
    ):
        self.profile = profile
        self.dt = float(dt)
        self.stand_duration_s = float(stand_duration_s)
        self.stand_hold_s = float(stand_hold_s)
        self.crouch_duration_s = float(crouch_duration_s)
        self.crouch_hold_s = float(crouch_hold_s)
        self.zero_duration_s = float(zero_duration_s)
        self.zero_calf_first_fraction = float(zero_calf_first_fraction)
        self.zero_hold_s = float(zero_hold_s)
        self.skip_stand = bool(skip_stand)

        self.zero_motor_target = np.asarray(profile.zero, dtype=np.float32).copy()
        profile.check_positions(profile.stand_motor_target)
        profile.check_positions(profile.pre_stand_motor_target)
        profile.check_positions(self.zero_motor_target)

        self.stand_kp = float(profile.stand_kp)
        self.stand_kd = float(profile.stand_kd)
        # 回零阶段腹部即将/已经着地、四腿卸荷，切回柔和刚度与 1.0 阻尼避免轻载抖振与足端顶地内力。
        self.zero_kp = float(min(self.stand_kp, 20.0))
        self.zero_kd = float(min(self.stand_kd, 1.0))

        self.active = False
        self.phase = None
        self._start_kp = self.stand_kp
        self._start_kd = self.stand_kd
        self._stage_start = None
        self._step = 0
        self._move_steps = 1
        self._hold_steps = 0
        self._calf_steps = 0
        self._pending = None

    @property
    def done(self):
        return self.active and self.phase == PHASE_RETURN_DONE

    def _safe_move_steps(self, start_q, target_q, min_duration_s, indices=None):
        delta = np.abs(target_q - start_q)
        safe_speed = np.maximum(self.profile.speed * np.float32(0.8), np.float32(0.1))
        if indices is not None:
            idx = list(indices)
            min_s = float(np.max(_SMOOTHERSTEP_MAX_DERIV * delta[idx] / safe_speed[idx]))
        else:
            min_s = float(np.max(_SMOOTHERSTEP_MAX_DERIV * delta / safe_speed))
        return max(1, int(np.ceil(max(min_duration_s, min_s) / self.dt)))

    def _enter_stage(self, phase, start_q):
        self.phase = phase
        self._stage_start = np.asarray(start_q, dtype=np.float32).copy()
        self._step = 0
        self._calf_steps = 0
        if phase == PHASE_RETURN_STAND:
            self._move_steps = self._safe_move_steps(
                self._stage_start, self.profile.stand_motor_target, self.stand_duration_s
            )
            self._hold_steps = max(0, round(self.stand_hold_s / self.dt))
            print(
                f'URDF4 RETURN_TO_ZERO: entering RETURN_STAND '
                f'({self._move_steps} move + {self._hold_steps} hold ticks).',
                flush=True,
            )
        elif phase == PHASE_RETURN_CROUCH:
            self._move_steps = self._safe_move_steps(
                self._stage_start, self.profile.pre_stand_motor_target, self.crouch_duration_s
            )
            self._hold_steps = max(0, round(self.crouch_hold_s / self.dt))
            print(
                f'URDF4 RETURN_TO_ZERO: STAND settled -> crouching vertically in RETURN_CROUCH '
                f'({self._move_steps} move + {self._hold_steps} hold ticks).',
                flush=True,
            )
        elif phase == PHASE_RETURN_ZERO:
            frac = float(np.clip(self.zero_calf_first_fraction, 0.0, 0.85))
            if frac > 0.0:
                calf_steps = self._safe_move_steps(
                    self._stage_start, self.zero_motor_target, self.zero_duration_s * frac, _CALF_INDICES
                )
                upper_steps = self._safe_move_steps(
                    self._stage_start, self.zero_motor_target, self.zero_duration_s * (1.0 - frac), _UPPER_INDICES
                )
                self._calf_steps = calf_steps
                self._move_steps = calf_steps + upper_steps
            else:
                self._calf_steps = 0
                self._move_steps = self._safe_move_steps(
                    self._stage_start, self.zero_motor_target, self.zero_duration_s
                )
            self._hold_steps = max(0, round(self.zero_hold_s / self.dt))
            print(
                f'URDF4 RETURN_TO_ZERO: CROUCH complete -> folding knees to 0 rad in RETURN_ZERO '
                f'({self._move_steps} move + {self._hold_steps} hold ticks).',
                flush=True,
            )
        elif phase == PHASE_RETURN_DONE:
            self._move_steps = 0
            self._hold_steps = 0
            print('URDF4 RETURN_TO_ZERO: reached 0 rad and settled -> requesting clean DISARM.', flush=True)

    def start(self, current_motor_q, current_kp, current_kd):
        self.active = True
        self._start_kp = float(current_kp)
        self._start_kd = float(current_kd)
        self._pending = None
        first_phase = PHASE_RETURN_CROUCH if self.skip_stand else PHASE_RETURN_STAND
        self._enter_stage(first_phase, current_motor_q)

    def _desired(self, next_step):
        if self.phase == PHASE_RETURN_STAND:
            s = _smootherstep(min(next_step, self._move_steps) / self._move_steps)
            target = self.profile.stand_motor_target
            return (self._stage_start + (target - self._stage_start) * np.float32(s)).astype(np.float32)
        if self.phase == PHASE_RETURN_CROUCH:
            s = _smootherstep(min(next_step, self._move_steps) / self._move_steps)
            target = self.profile.pre_stand_motor_target
            return (self._stage_start + (target - self._stage_start) * np.float32(s)).astype(np.float32)
        if self.phase == PHASE_RETURN_ZERO:
            target = self.zero_motor_target
            clamped = min(next_step, self._move_steps)
            if self._calf_steps == 0:
                s = _smootherstep(clamped / self._move_steps)
                return (self._stage_start + (target - self._stage_start) * np.float32(s)).astype(np.float32)
            # 先收小腿（60% 时长）让躯干垂直轻落地面、膝盖保持离地不刮擦；再落大臂和髋（40% 时长）至精确 0 rad。
            desired = self._stage_start.copy()
            s_calf = _smootherstep(clamped / self._calf_steps)
            for idx in _CALF_INDICES:
                desired[idx] = self._stage_start[idx] + (target[idx] - self._stage_start[idx]) * np.float32(s_calf)
            if clamped > self._calf_steps:
                upper_steps = max(1, self._move_steps - self._calf_steps)
                s_upper = _smootherstep((clamped - self._calf_steps) / upper_steps)
                for idx in _UPPER_INDICES:
                    desired[idx] = self._stage_start[idx] + (target[idx] - self._stage_start[idx]) * np.float32(s_upper)
            return desired
        return self.zero_motor_target.copy()

    def current_gains(self):
        step_for_gains = self._pending[1] if self._pending is not None else self._step
        if self.phase == PHASE_RETURN_STAND:
            frac = _smootherstep(min(step_for_gains, self._move_steps) / max(1, self._move_steps))
            kp = self._start_kp + frac * (self.stand_kp - self._start_kp)
            kd = self._start_kd + frac * (self.stand_kd - self._start_kd)
            return float(kp), float(kd)
        if self.phase == PHASE_RETURN_CROUCH:
            return self.stand_kp, self.stand_kd
        if self.phase == PHASE_RETURN_ZERO:
            frac = _smootherstep(min(step_for_gains, self._move_steps) / max(1, self._move_steps))
            kp = self.stand_kp + frac * (self.zero_kp - self.stand_kp)
            kd = self.stand_kd + frac * (self.zero_kd - self.stand_kd)
            return float(kp), float(kd)
        return self.zero_kp, self.zero_kd

    def propose(self, actual, previous, latest):
        if self.phase == PHASE_RETURN_DONE:
            bounded, targets = self.profile.targets(actual, previous, self.zero_motor_target, bound_rate=True)
            self._pending = (PHASE_RETURN_DONE, self._step, bounded)
            return targets

        next_step = self._step + 1
        total_steps = self._move_steps + self._hold_steps
        desired = self._desired(next_step)
        if next_step % 25 == 0 or next_step == self._move_steps or next_step == total_steps:
            torques = self.profile.motor_torques(latest)
            print(
                f'[{self.phase} {next_step}/{total_steps}] '
                f'FL({actual[1]:+.2f},{actual[2]:+.2f}) FR({actual[4]:+.2f},{actual[5]:+.2f}) '
                f'RL({actual[7]:+.2f},{actual[8]:+.2f}) RR({actual[10]:+.2f},{actual[11]:+.2f}) '
                f'max|tau|={float(np.max(np.abs(torques))):.2f}Nm',
                flush=True,
            )
        bounded, targets = self.profile.targets(actual, previous, desired, bound_rate=True)
        if next_step >= total_steps:
            if self.phase == PHASE_RETURN_STAND:
                next_phase = PHASE_RETURN_CROUCH
            elif self.phase == PHASE_RETURN_CROUCH:
                next_phase = PHASE_RETURN_ZERO
            else:
                next_phase = PHASE_RETURN_DONE
        else:
            next_phase = self.phase
        self._pending = (next_phase, next_step, bounded)
        return targets

    def confirm(self):
        if self._pending is None:
            raise RuntimeError('ReturnToZeroSequence.confirm() called without a pending proposal')
        next_phase, next_step, bounded = self._pending
        self._pending = None
        if next_phase != self.phase:
            self._enter_stage(next_phase, bounded)
        else:
            self._step = next_step
        return bounded


class ReturnToZeroControl:
    """独立 SPI 控制器：直接执行 回站立 -> 垂直屈膝 -> 回 0 点 -> 自动触发停机去使能。"""

    def __init__(self, profile, *, skip_stand=False, **seq_kwargs):
        self.profile = profile
        self.mount = mount_rotation(*profile.imu_mount_deg)
        self.sequence = ReturnToZeroSequence(profile, skip_stand=skip_stand, **seq_kwargs)
        self.previous = None
        self.phase = None

    def is_done(self):
        return self.sequence.done

    def close(self):
        return None

    def _read_imu_and_motors(self, observed, latest):
        profile = self.profile
        imu = observed['imu']['values']
        imu_rotation = quaternion_matrix(imu['quat']) @ self.mount.T
        if imu_rotation[2, 2] < np.cos(profile.max_tilt_rad):
            raise RuntimeError('Base pitch/roll exceeded the calibrated limit')
        q, dq, actual = profile.observations(observed, latest)
        return imu_rotation, q, dq, actual

    def current_gains(self, default_kp, default_kd):
        if self.sequence.active:
            return self.sequence.current_gains()
        return self.profile.stand_kp, self.profile.stand_kd

    def prime(self, observed, latest):
        _, _, _, actual = self._read_imu_and_motors(observed, latest)
        self.previous = actual.copy()
        self.sequence.start(self.previous, self.profile.stand_kp, self.profile.stand_kd)
        self.phase = self.sequence.phase

    def propose(self, observed, latest):
        _, _, _, actual = self._read_imu_and_motors(observed, latest)
        return self.sequence.propose(actual, self.previous, latest)

    def confirm(self):
        self.previous = self.sequence.confirm()
        self.phase = self.sequence.phase


def _trigger_active_motion_node(node, namespace, settle_zero_cmd_s, wait_timeout_s):
    """向正在运行的 mydog_urdf4_lzc2_motion 先发零速制动，再发 ~/return_to_zero 并等待安全停机完成。"""
    import rclpy
    from geometry_msgs.msg import Twist
    from std_msgs.msg import Empty

    ns = namespace.rstrip('/')
    cmd_topic = f'{ns}/cmd_vel'
    trigger_topic = f'{ns}/return_to_zero'
    cmd_pub = node.create_publisher(Twist, cmd_topic, 1)
    trig_pub = node.create_publisher(Empty, trigger_topic, 1)

    # 等待 DDS 发现运行中的运动节点
    deadline = time.monotonic() + 1.5
    while rclpy.ok() and trig_pub.get_subscription_count() == 0 and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)

    if trig_pub.get_subscription_count() == 0:
        return False

    node.get_logger().info(
        f'Detected active motion node on {trigger_topic}. '
        f'Publishing zero velocity for {settle_zero_cmd_s:.2f}s before return-to-zero...'
    )
    zero = Twist()
    t0 = time.monotonic()
    while rclpy.ok() and time.monotonic() - t0 < settle_zero_cmd_s:
        cmd_pub.publish(zero)
        rclpy.spin_once(node, timeout_sec=0.05)

    node.get_logger().info(
        f'Triggering {trigger_topic}: RETURN_STAND -> RETURN_CROUCH -> RETURN_ZERO -> DISARM.'
    )
    for _ in range(3):
        trig_pub.publish(Empty())
        rclpy.spin_once(node, timeout_sec=0.05)

    wait_end = time.monotonic() + wait_timeout_s
    while rclpy.ok() and trig_pub.get_subscription_count() > 0 and time.monotonic() < wait_end:
        rclpy.spin_once(node, timeout_sec=0.1)

    if trig_pub.get_subscription_count() == 0:
        node.get_logger().info('Active motion node completed return-to-zero and disarmed cleanly.')
        return True
    raise TimeoutError(
        f'Timed out after {wait_timeout_s:.1f}s waiting for {ns} to finish return-to-zero and disarm'
    )


def main():
    import rclpy
    from ament_index_python.packages import get_package_share_directory
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.node import Node
    from std_msgs.msg import Empty

    rclpy.init()
    node = Node('mydog_urdf4_lzc2_return_zero')
    stop = Event()
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def spin():
        try:
            while rclpy.ok() and not stop.is_set():
                executor.spin_once(timeout_sec=.05)
        except ExternalShutdownException:
            stop.set()

    try:
        default_bundle = Path(get_package_share_directory('mydog_policy')) / 'models' / 'urdf4_graceful_2400'
        params = node.declare_parameters('', [
            ('mode', 'auto'),
            ('enable_motion', False),
            ('motion_namespace', '/mydog_urdf4_lzc2_motion'),
            ('settle_zero_cmd_s', 0.6),
            ('wait_timeout_s', 25.0),
            ('profile', str(default_bundle / 'motion_profile.real_rs01.json')),
            ('model_dir', str(default_bundle)),
            ('skip_stand', False),
            ('stand_duration_s', 1.2),
            ('stand_hold_s', 0.5),
            ('crouch_duration_s', 2.4),
            ('crouch_hold_s', 0.3),
            ('zero_duration_s', 2.0),
            ('zero_hold_s', 0.4),
            ('speed_hz', 10_000_000),
            ('gap_us', 50),
            ('imu_device', '/dev/myimu'),
            ('ready_timeout_s', 10.0),
            ('log_dir', '~/mydog_logs'),
        ])
        options = {p.name: p.value for p in params}
        mode = str(options['mode']).strip().lower()
        if mode not in ('auto', 'trigger', 'standalone'):
            raise ValueError('mode must be auto, trigger, or standalone')

        if mode in ('auto', 'trigger'):
            handled = _trigger_active_motion_node(
                node,
                options['motion_namespace'],
                float(options['settle_zero_cmd_s']),
                float(options['wait_timeout_s']),
            )
            if handled:
                return
            if mode == 'trigger':
                raise RuntimeError(
                    f'No active motion node subscribed to {options["motion_namespace"].rstrip("/")}/return_to_zero'
                )
            node.get_logger().info(
                'No active motion node found; falling back to standalone SPI return-to-zero mode.'
            )

        if not options['enable_motion']:
            raise PermissionError(
                'No active motion node found. Set enable_motion:=true to run standalone SPI return-to-zero.'
            )

        from closed_loop.bench_io import ImuReader
        from closed_loop.urdf4_motion import MotionFault, run_motion
        from .urdf4_lzc2_motion_config import MotionProfile

        contract_path = Path(options['model_dir']) / 'model_contract.json'
        contract = json.loads(contract_path.read_text(encoding='utf-8'))
        profile_mode = 'blind' if contract.get('schema') == 'urdf4_blind_v1' else 'policy'
        profile = MotionProfile(options['profile'], profile_mode, contract)
        controller = ReturnToZeroControl(
            profile,
            skip_stand=bool(options['skip_stand']),
            stand_duration_s=float(options['stand_duration_s']),
            stand_hold_s=float(options['stand_hold_s']),
            crouch_duration_s=float(options['crouch_duration_s']),
            crouch_hold_s=float(options['crouch_hold_s']),
            zero_duration_s=float(options['zero_duration_s']),
            zero_hold_s=float(options['zero_hold_s']),
        )

        node.create_subscription(Empty, '~/stop', lambda _: stop.set(), 1)
        with ExitStack() as resources:
            imu = ImuReader(options['imu_device'])
            resources.callback(imu.close)
            callbacks = Thread(target=spin, name='urdf4-return-zero-ros', daemon=True)
            callbacks.start()
            telemetry_logger = None
            log_dir = str(options['log_dir']).strip()
            if log_dir:
                from .urdf4_lzc2_logger import MotionTelemetryLogger

                telemetry_logger = MotionTelemetryLogger(
                    log_dir,
                    profile.motor_ids,
                    metadata={
                        'mode': 'return_to_zero_standalone',
                        'profile': options['profile'],
                        'skip_stand': bool(options['skip_stand']),
                        'speed_hz': options['speed_hz'],
                        'gap_us': options['gap_us'],
                    },
                )
                node.get_logger().info(f'Return-to-zero log dir: {telemetry_logger.run_dir}')
            node.get_logger().info(
                f'Starting standalone return-to-zero (gap_us={options["gap_us"]}, '
                f'skip_stand={options["skip_stand"]}). Use ~/stop or Ctrl+C to abort.'
            )
            final_evidence = None
            try:
                result = run_motion(
                    speed_hz=options['speed_hz'],
                    gap_us=options['gap_us'],
                    motor_ids=profile.motor_ids,
                    torque_limit_nm=profile.torque_limit_nm,
                    kp=profile.stand_kp,
                    kd=profile.stand_kd,
                    imu=imu,
                    controller=controller,
                    stop_requested=lambda: stop.is_set() or not rclpy.ok() or controller.is_done(),
                    ready_timeout_s=options['ready_timeout_s'],
                    on_cycle=telemetry_logger.record_cycle if telemetry_logger is not None else None,
                    on_fault=telemetry_logger.record_fault if telemetry_logger is not None else None,
                )
                final_evidence = result
                print(json.dumps(result, allow_nan=False), flush=True)
            except MotionFault as error:
                final_evidence = error.evidence
                print(json.dumps(error.evidence, allow_nan=False), flush=True)
                raise
            finally:
                stop.set()
                callbacks.join()
                if telemetry_logger is not None:
                    telemetry_logger.close(evidence=final_evidence)
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
