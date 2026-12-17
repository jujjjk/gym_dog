# Copyright (c) 2026-2027 zh
"""URDF4 LZC2 手柄遥控节点：直读 Xbox 360 (XInput/libusb) 或 /dev/input/js0 映射为全向速度与安全控制指令。"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import subprocess
from threading import Lock, Thread
import time
from typing import Optional, Tuple


XBOX360_VID = 0x045E
XBOX360_PID = 0x028E
XBOX360_EP_IN = 0x81
XBOX360_EP_OUT = 0x01

# XInput 20-byte report button bitmasks
BTN_DPAD_UP = 0x0001
BTN_DPAD_DOWN = 0x0002
BTN_DPAD_LEFT = 0x0004
BTN_DPAD_RIGHT = 0x0008
BTN_START = 0x0010
BTN_BACK = 0x0020
BTN_LS = 0x0040
BTN_RS = 0x0080
BTN_LB = 0x0100
BTN_RB = 0x0200
BTN_GUIDE = 0x0400
BTN_A = 0x1000
BTN_B = 0x2000
BTN_X = 0x4000
BTN_Y = 0x8000


@dataclass(frozen=True)
class GamepadState:
    """Normalized gamepad state: sticks in [-1, 1] (+Y up, +X right), triggers in [0, 1]."""

    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    lt: float = 0.0
    rt: float = 0.0
    buttons: int = 0
    timestamp: float = 0.0

    def pressed(self, mask: int) -> bool:
        return bool(self.buttons & mask)


def _norm_axis_i16(raw: int) -> float:
    if raw >= 0:
        return min(1.0, raw / 32767.0)
    return max(-1.0, raw / 32768.0)


def parse_xinput_report(packet: bytes, timestamp: float = 0.0) -> Optional[GamepadState]:
    """Decode a standard 20-byte Xbox 360 USB Interrupt IN report (header 0x00 0x14)."""
    if len(packet) < 14 or packet[0] != 0x00 or packet[1] != 0x14:
        return None
    buttons = packet[2] | (packet[3] << 8)
    lt = packet[4] / 255.0
    rt = packet[5] / 255.0
    lx, ly, rx, ry = struct.unpack_from('<hhhh', packet, 6)
    return GamepadState(
        lx=_norm_axis_i16(lx),
        ly=_norm_axis_i16(ly),
        rx=_norm_axis_i16(rx),
        ry=_norm_axis_i16(ry),
        lt=lt,
        rt=rt,
        buttons=buttons,
        timestamp=timestamp,
    )


def apply_deadzone(value: float, deadzone: float) -> float:
    mag = abs(value)
    if mag <= deadzone:
        return 0.0
    scaled = (mag - deadzone) / max(1e-6, 1.0 - deadzone)
    return max(-1.0, min(1.0, scaled if value > 0.0 else -scaled))


def _slew(current: float, target: float, max_rate: float, dt: float) -> float:
    if max_rate <= 0.0 or dt <= 0.0:
        return target
    delta = target - current
    step = max_rate * dt
    if abs(delta) <= step:
        return target
    return current + (step if delta > 0.0 else -step)


@dataclass
class TeleopConfig:
    command_min: Tuple[float, float, float] = (-0.30, -0.20, -0.60)
    command_max: Tuple[float, float, float] = (0.50, 0.20, 0.60)
    deadzone: float = 0.12
    slow_scale: float = 0.50
    full_scale: float = 1.00
    require_deadman: bool = True
    nintendo_layout: bool = False
    max_accel: Tuple[float, float, float] = (1.2, 0.8, 2.4)
    stop_decel_multiplier: float = 2.5

    @classmethod
    def from_profile(cls, profile_path: Optional[str]) -> 'TeleopConfig':
        cfg = cls()
        if not profile_path:
            return cfg
        path = Path(profile_path).expanduser()
        if not path.is_file():
            return cfg
        data = json.loads(path.read_text(encoding='utf-8'))
        policy = data.get('policy', {})
        cmin = policy.get('command_min')
        cmax = policy.get('command_max')
        if isinstance(cmin, list) and len(cmin) == 3 and isinstance(cmax, list) and len(cmax) == 3:
            cfg.command_min = (float(cmin[0]), float(cmin[1]), float(cmin[2]))
            cfg.command_max = (float(cmax[0]), float(cmax[1]), float(cmax[2]))
        return cfg


@dataclass(frozen=True)
class TeleopOutput:
    vx: float
    vy: float
    wz: float
    mode: str
    stand_up: bool = False
    start_policy: bool = False
    return_to_zero: bool = False
    stop_motion: bool = False


class GamepadMapper:
    """Maps normalized Xbox 360 gamepad state into smooth, bounded (vx, vy, wz) commands."""

    def __init__(self, config: Optional[TeleopConfig] = None):
        self.config = config or TeleopConfig()
        self._cmd = [0.0, 0.0, 0.0]
        self._prev_buttons = 0

    def reset_velocity(self) -> None:
        self._cmd = [0.0, 0.0, 0.0]

    def _axis_to_range(self, norm: float, neg_limit: float, pos_limit: float, scale: float) -> float:
        if norm >= 0.0:
            return norm * pos_limit * scale
        return (-norm) * neg_limit * scale

    def update(self, state: Optional[GamepadState], dt: float) -> TeleopOutput:
        cfg = self.config
        if state is None:
            self._cmd = [
                _slew(self._cmd[i], 0.0, cfg.max_accel[i] * cfg.stop_decel_multiplier, dt)
                for i in range(3)
            ]
            return TeleopOutput(self._cmd[0], self._cmd[1], self._cmd[2], mode='DISCONNECTED')

        rising = state.buttons & (~self._prev_buttons)
        self._prev_buttons = state.buttons

        # TVP NS / Switch-labeled controllers in XInput mode swap physical A<->B (and X<->Y)
        stand_btn = BTN_B if cfg.nintendo_layout else BTN_A
        stop_btn = BTN_A if cfg.nintendo_layout else BTN_B
        return_btn = BTN_Y if cfg.nintendo_layout else BTN_X

        stop_motion = bool(rising & (stop_btn | BTN_BACK))
        lb = state.pressed(BTN_LB)
        rb = state.pressed(BTN_RB)
        stand_up = bool(rising & stand_btn) and (lb or not cfg.require_deadman) and not stop_motion
        return_to_zero = bool(rising & return_btn) and (lb or not cfg.require_deadman) and not stop_motion
        start_policy = bool(rising & BTN_START) and not stop_motion

        if stop_motion:
            self._cmd = [0.0, 0.0, 0.0]
            return TeleopOutput(
                0.0, 0.0, 0.0, mode='ESTOP',
                stand_up=False, start_policy=False, return_to_zero=False, stop_motion=True,
            )

        if return_to_zero:
            self._cmd = [0.0, 0.0, 0.0]
            return TeleopOutput(
                0.0, 0.0, 0.0, mode='RETURN_ZERO',
                stand_up=False, start_policy=False, return_to_zero=True, stop_motion=False,
            )

        if cfg.require_deadman:
            if rb:
                scale, mode = cfg.full_scale, 'FULL(RB)'
            elif lb:
                scale, mode = cfg.slow_scale, 'SLOW(LB)'
            else:
                scale, mode = 0.0, 'HOLD'
        else:
            scale = cfg.full_scale if rb else cfg.slow_scale
            mode = 'FULL' if rb else 'SLOW'

        if scale <= 0.0:
            targets = (0.0, 0.0, 0.0)
        else:
            # ROS right-hand frame: +vx forward (+ly), +vy left (-lx), +wz CCW left (-rx)
            forward = apply_deadzone(state.ly, cfg.deadzone)
            left = apply_deadzone(-state.lx, cfg.deadzone)
            yaw_left = apply_deadzone(-state.rx, cfg.deadzone)
            targets = (
                self._axis_to_range(forward, cfg.command_min[0], cfg.command_max[0], scale),
                self._axis_to_range(left, cfg.command_min[1], cfg.command_max[1], scale),
                self._axis_to_range(yaw_left, cfg.command_min[2], cfg.command_max[2], scale),
            )

        for i in range(3):
            rate = cfg.max_accel[i] * (cfg.stop_decel_multiplier if targets[i] == 0.0 else 1.0)
            self._cmd[i] = _slew(self._cmd[i], targets[i], rate, dt)
            self._cmd[i] = max(cfg.command_min[i], min(cfg.command_max[i], self._cmd[i]))

        return TeleopOutput(
            self._cmd[0],
            self._cmd[1],
            self._cmd[2],
            mode=mode,
            stand_up=stand_up,
            start_policy=start_policy,
            return_to_zero=False,
            stop_motion=False,
        )


class LibusbXbox360Reader:
    """Direct libusb-1.0 reader for Xbox 360 XInput USB controllers (045e:028e), no xpad.ko needed."""

    def __init__(self, vid: int = XBOX360_VID, pid: int = XBOX360_PID, interface: int = 0):
        self.vid = vid
        self.pid = pid
        self.interface = interface
        self._lib = ctypes.CDLL('libusb-1.0.so.0')
        self._configure_signatures()
        self._ctx = ctypes.c_void_p()
        rc = self._lib.libusb_init(ctypes.byref(self._ctx))
        if rc != 0:
            raise RuntimeError(f'libusb_init failed with error {rc}')
        self._handle = ctypes.c_void_p()
        self._buf = (ctypes.c_ubyte * 64)()
        self._transferred = ctypes.c_int(0)
        self._last_state: Optional[GamepadState] = None

    def _configure_signatures(self) -> None:
        lib = self._lib
        lib.libusb_init.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.libusb_init.restype = ctypes.c_int
        lib.libusb_exit.argtypes = [ctypes.c_void_p]
        lib.libusb_exit.restype = None
        lib.libusb_open_device_with_vid_pid.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint16]
        lib.libusb_open_device_with_vid_pid.restype = ctypes.c_void_p
        lib.libusb_close.argtypes = [ctypes.c_void_p]
        lib.libusb_close.restype = None
        lib.libusb_set_auto_detach_kernel_driver.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.libusb_set_auto_detach_kernel_driver.restype = ctypes.c_int
        lib.libusb_claim_interface.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.libusb_claim_interface.restype = ctypes.c_int
        lib.libusb_release_interface.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.libusb_release_interface.restype = ctypes.c_int
        lib.libusb_interrupt_transfer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ubyte,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_uint,
        ]
        lib.libusb_interrupt_transfer.restype = ctypes.c_int

    @property
    def connected(self) -> bool:
        return bool(self._handle)

    def open(self) -> bool:
        self.close_device()
        handle = self._lib.libusb_open_device_with_vid_pid(self._ctx, self.vid, self.pid)
        if not handle:
            return False
        self._handle = ctypes.c_void_p(handle)
        self._lib.libusb_set_auto_detach_kernel_driver(self._handle, 1)
        rc = self._lib.libusb_claim_interface(self._handle, self.interface)
        if rc != 0:
            self.close_device()
            raise PermissionError(f'libusb_claim_interface({self.interface}) failed with {rc}')
        # Set Player-1 solid LED (ignore errors on clones that do not support LED control)
        led = (ctypes.c_ubyte * 3)(0x01, 0x03, 0x06)
        sent = ctypes.c_int(0)
        self._lib.libusb_interrupt_transfer(self._handle, XBOX360_EP_OUT, led, 3, ctypes.byref(sent), 50)
        self._last_state = GamepadState(timestamp=time.monotonic())
        return True

    def poll(self, timeout_ms: int = 30) -> Optional[GamepadState]:
        if not self._handle:
            if not self.open():
                return None
        rc = self._lib.libusb_interrupt_transfer(
            self._handle,
            XBOX360_EP_IN,
            self._buf,
            len(self._buf),
            ctypes.byref(self._transferred),
            timeout_ms,
        )
        now = time.monotonic()
        if rc == 0 and self._transferred.value > 0:
            parsed = parse_xinput_report(bytes(self._buf[: self._transferred.value]), timestamp=now)
            if parsed is not None:
                self._last_state = parsed
            return self._last_state
        if rc == -7:  # LIBUSB_ERROR_TIMEOUT: no change on sticks/buttons, keep last state
            return self._last_state
        # Device disconnected or USB bus error
        self.close_device()
        self._last_state = None
        return None

    def close_device(self) -> None:
        if self._handle:
            try:
                self._lib.libusb_release_interface(self._handle, self.interface)
            finally:
                self._lib.libusb_close(self._handle)
                self._handle = ctypes.c_void_p()

    def close(self) -> None:
        self.close_device()
        if self._ctx:
            self._lib.libusb_exit(self._ctx)
            self._ctx = ctypes.c_void_p()


def _format_buttons(mask: int, nintendo_layout: bool = False) -> str:
    abxy = (
        [(BTN_B, 'A'), (BTN_A, 'B'), (BTN_Y, 'X'), (BTN_X, 'Y')]
        if nintendo_layout
        else [(BTN_A, 'A'), (BTN_B, 'B'), (BTN_X, 'X'), (BTN_Y, 'Y')]
    )
    names = [
        (BTN_LB, 'LB'), (BTN_RB, 'RB'), *abxy,
        (BTN_START, 'START'), (BTN_BACK, 'BACK'),
        (BTN_DPAD_UP, 'UP'), (BTN_DPAD_DOWN, 'DOWN'), (BTN_DPAD_LEFT, 'LEFT'), (BTN_DPAD_RIGHT, 'RIGHT'),
    ]
    active = [name for bit, name in names if mask & bit]
    return '+'.join(active) if active else '-'


class _MotionProcessManager:
    """Spawns/stops ~/bin/urdf4-run and ~/bin/urdf4-stop from gamepad buttons without blocking the 20Hz loop."""

    def __init__(self, stand_cmd: str, stop_cmd: str, logger):
        self.stand_cmd = str(Path(stand_cmd).expanduser()) if stand_cmd else ''
        self.stop_cmd = str(Path(stop_cmd).expanduser()) if stop_cmd else ''
        self._logger = logger
        self._lock = Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._stopping = False
        self._log_file = None

    def is_running(self) -> bool:
        if self._proc is not None and self._proc.poll() is None:
            return True
        res = subprocess.run(
            ['pgrep', '-f', 'mydog_urdf4_lzc2_motion'],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return res.returncode == 0

    def trigger_stand_up(self) -> None:
        if not self.stand_cmd or not Path(self.stand_cmd).is_file():
            self._logger.warning(f'Stand-up script not found: {self.stand_cmd}')
            return
        with self._lock:
            if self._stopping:
                self._logger.warning('Stop in progress; wait a moment before standing up.')
                return
            if self.is_running():
                self._logger.info('Motion node already running; ignoring duplicate stand-up trigger.')
                return
            log_dir = Path.home() / 'mydog_logs'
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f'run_{time.strftime("%Y%m%d_%H%M%S")}.log'
            latest_link = Path('/tmp/urdf4_run_teleop.log')
            if self._log_file is not None:
                try:
                    self._log_file.close()
                except OSError:
                    pass
            self._log_file = log_path.open('wb')
            try:
                if latest_link.is_symlink() or latest_link.exists():
                    latest_link.unlink()
                latest_link.symlink_to(log_path)
            except OSError:
                pass
            self._proc = subprocess.Popen(
                [self.stand_cmd],
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self._logger.info(
                f'Gamepad LB+A pressed -> launched {self.stand_cmd} (pid={self._proc.pid}, log={log_path})'
            )

    def trigger_stop(self) -> None:
        if not self.stop_cmd or not Path(self.stop_cmd).is_file():
            return
        with self._lock:
            if self._stopping:
                return
            self._stopping = True

        def _worker():
            try:
                res = subprocess.run(
                    [self.stop_cmd],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=15.0,
                )
                if res.returncode == 0:
                    self._logger.warning('Hardware ESTOP/DISARM completed via urdf4-stop.')
                else:
                    self._logger.error(f'urdf4-stop exited with {res.returncode}: {res.stdout.strip()}')
            except Exception as exc:
                self._logger.error(f'urdf4-stop failed: {exc}')
            finally:
                with self._lock:
                    self._proc = None
                    self._stopping = False

        Thread(target=_worker, name='urdf4-teleop-stop', daemon=True).start()


def _run_test_mode(reader: LibusbXbox360Reader, mapper: GamepadMapper, rate_hz: float) -> int:
    print('[urdf4-teleop] TEST MODE (not publishing ROS topics). Press Ctrl+C to exit.', flush=True)
    period = 1.0 / max(1.0, rate_hz)
    last_t = time.monotonic()
    last_print = 0.0
    try:
        while True:
            state = reader.poll(timeout_ms=max(10, int(period * 1000)))
            now = time.monotonic()
            dt = max(1e-3, now - last_t)
            last_t = now
            out = mapper.update(state, dt)
            if now - last_print >= 0.1 or out.stand_up or out.start_policy or out.return_to_zero or out.stop_motion:
                last_print = now
                if state is None:
                    print('[DISCONNECTED] Waiting for Xbox 360 controller (045e:028e)...', flush=True)
                else:
                    flags = []
                    if out.stand_up:
                        flags.append('>>STAND_UP<<')
                    if out.start_policy:
                        flags.append('>>START_POLICY<<')
                    if out.return_to_zero:
                        flags.append('>>RETURN_ZERO<<')
                    if out.stop_motion:
                        flags.append('>>ESTOP<<')
                    flag_s = (' ' + ' '.join(flags)) if flags else ''
                    print(
                        f'[{out.mode:8s}] L=({state.lx:+.2f},{state.ly:+.2f}) R=({state.rx:+.2f},{state.ry:+.2f}) '
                        f'btn={_format_buttons(state.buttons, mapper.config.nintendo_layout):12s} => '
                        f'vx={out.vx:+.2f} vy={out.vy:+.2f} wz={out.wz:+.2f}{flag_s}',
                        flush=True,
                    )
    except KeyboardInterrupt:
        print('\n[urdf4-teleop] Test mode stopped.', flush=True)
        return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='URDF4 LZC2 Xbox 360 gamepad teleop node')
    parser.add_argument('--profile', default='', help='Path to motion_profile JSON for command_min/command_max')
    parser.add_argument('--rate', type=float, default=20.0, help='Publish rate in Hz (default: 20)')
    parser.add_argument('--deadzone', type=float, default=0.12, help='Stick deadzone [0..0.5] (default: 0.12)')
    parser.add_argument('--slow-scale', type=float, default=0.50, help='Speed scale while holding LB (default: 0.50)')
    parser.add_argument('--no-deadman', action='store_true', help='Allow stick control without holding LB/RB')
    parser.add_argument('--switch-layout', action='store_true', help='Swap A/B and X/Y labels if controller reports swapped XInput')
    parser.add_argument('--namespace', default='/mydog_urdf4_lzc2_motion', help='Target motion node namespace')
    parser.add_argument('--stand-cmd', default='~/bin/urdf4-run', help='Command triggered by LB+A to stand up')
    parser.add_argument('--stop-cmd', default='~/bin/urdf4-stop', help='Command triggered by B/BACK for hardware disarm')
    parser.add_argument('--test', action='store_true', help='Print raw sticks and mapped velocity without ROS')
    args = parser.parse_args(argv)

    cfg = TeleopConfig.from_profile(args.profile)
    cfg.deadzone = args.deadzone
    cfg.slow_scale = args.slow_scale
    cfg.require_deadman = not args.no_deadman
    cfg.nintendo_layout = args.switch_layout
    mapper = GamepadMapper(cfg)

    reader = LibusbXbox360Reader()
    try:
        if args.test:
            return _run_test_mode(reader, mapper, args.rate)

        import rclpy
        from geometry_msgs.msg import Twist
        from rclpy.node import Node
        from std_msgs.msg import Empty

        rclpy.init()
        node = Node('urdf4_lzc2_teleop')
        ns = args.namespace.rstrip('/')
        pub_vel = node.create_publisher(Twist, f'{ns}/cmd_vel', 10)
        pub_start = node.create_publisher(Empty, f'{ns}/start_policy', 1)
        pub_return_zero = node.create_publisher(Empty, f'{ns}/return_to_zero', 1)
        pub_stop = node.create_publisher(Empty, f'{ns}/stop', 1)
        motion_mgr = _MotionProcessManager(args.stand_cmd, args.stop_cmd, node.get_logger())

        node.get_logger().info(
            f'URDF4 teleop ready -> {ns}/cmd_vel | '
            f'vx:[{cfg.command_min[0]:+.2f},{cfg.command_max[0]:+.2f}] '
            f'vy:[{cfg.command_min[1]:+.2f},{cfg.command_max[1]:+.2f}] '
            f'wz:[{cfg.command_min[2]:+.2f},{cfg.command_max[2]:+.2f}] | '
            f'LB+A=STAND UP, LB+X=RETURN ZERO(stand->crouch->0), '
            f'Hold LB=slow({cfg.slow_scale:.0%}), RB=full(100%), START=policy, B/BACK=ESTOP'
        )

        period = 1.0 / max(5.0, args.rate)
        last_t = time.monotonic()
        last_log = 0.0
        was_connected = False
        pending_return_zero_at: Optional[float] = None

        try:
            while rclpy.ok():
                t_loop = time.monotonic()
                state = reader.poll(timeout_ms=max(10, int(period * 1000)))
                now = time.monotonic()
                dt = max(1e-3, now - last_t)
                last_t = now

                if state is not None and not was_connected:
                    node.get_logger().info('Xbox 360 controller connected (045e:028e).')
                    was_connected = True
                elif state is None and was_connected:
                    node.get_logger().warning('Xbox 360 controller disconnected! Sending zero velocity.')
                    was_connected = False

                out = mapper.update(state, dt)

                if out.stop_motion:
                    pending_return_zero_at = None
                    node.get_logger().warning('Gamepad ESTOP pressed (B/BACK)! Publishing ~/stop + hardware disarm.')
                    pub_vel.publish(Twist())
                    pub_stop.publish(Empty())
                    motion_mgr.trigger_stop()
                else:
                    if out.return_to_zero:
                        if motion_mgr.is_running():
                            pending_return_zero_at = now + 0.4
                            node.get_logger().info(
                                'Gamepad LB+X pressed! Braking 0.4s then triggering ~/return_to_zero '
                                '(RETURN_STAND -> RETURN_CROUCH -> RETURN_ZERO -> DISARM).'
                            )
                        else:
                            node.get_logger().info(
                                'Gamepad LB+X pressed, but motion node is not running (already disarmed).'
                            )
                    if out.stand_up:
                        pending_return_zero_at = None
                        motion_mgr.trigger_stand_up()

                    if pending_return_zero_at is not None:
                        pub_vel.publish(Twist())
                        if now >= pending_return_zero_at:
                            pub_return_zero.publish(Empty())
                            node.get_logger().info('Published ~/return_to_zero to active motion node.')
                            pending_return_zero_at = None
                    else:
                        msg = Twist()
                        msg.linear.x = float(out.vx)
                        msg.linear.y = float(out.vy)
                        msg.angular.z = float(out.wz)
                        pub_vel.publish(msg)
                        if out.start_policy:
                            node.get_logger().info('Gamepad START pressed! Publishing ~/start_policy.')
                            pub_start.publish(Empty())

                if now - last_log >= 0.5:
                    last_log = now
                    if state is not None and (out.mode != 'HOLD' or abs(out.vx) + abs(out.vy) + abs(out.wz) > 1e-3):
                        node.get_logger().info(
                            f'[{out.mode}] vx={out.vx:+.2f} vy={out.vy:+.2f} wz={out.wz:+.2f}'
                        )

                elapsed = time.monotonic() - t_loop
                if elapsed < period:
                    time.sleep(period - elapsed)
        except KeyboardInterrupt:
            pass
        finally:
            if rclpy.ok():
                zero = Twist()
                for _ in range(5):
                    pub_vel.publish(zero)
                    time.sleep(0.03)
            node.destroy_node()
            rclpy.try_shutdown()
    finally:
        reader.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
