# -*- coding: utf-8 -*-
"""Thread-safe LZC2 LIVE SPI bridge for motor telemetry and guarded DEBUG_CAN."""
from __future__ import annotations

import copy
import math
import struct
import threading
import time
from typing import Any

from .hardware import SpiProcess
from .live import LiveCoordinator
from .live_protocol import (
    DEBUG_CAN,
    DIAG,
    LIVE_CAP_DEBUG_CAN,
    MOTOR,
    REPORTS,
    debug_can_payload,
    decode_diag,
    decode_motor,
)
from .monitor import motor_view
from .protocol import IDS, Op, State

# RS01 / RS04 CAN protocol constants (matches lingzu_motor.py bit-for-bit)
MASTER_ID = 0xFD
CMD_MOTION_CTRL = 1
CMD_ENABLE = 3
CMD_STOP = 4
CMD_SET_ZERO = 6
CMD_GET_PARAM = 0x11
CMD_SET_PARAM = 0x12

IDX_RUN_MODE = 0x7005
IDX_IQ_REF = 0x7006
IDX_SPEED_REF = 0x700A
IDX_TORQUE_LIMIT = 0x700B
IDX_POS_REF = 0x7016
IDX_CUR_LIMIT = 0x7018
IDX_SPEED_ACCEL = 0x7022
IDX_PP_SPEED = 0x7024
IDX_PP_ACCEL = 0x7025

P_MIN, P_MAX = -12.57, 12.57
V_MIN, V_MAX = -44.0, 44.0
KP_MIN, KP_MAX = 0.0, 500.0
KD_MIN, KD_MAX = 0.0, 5.0
T_MIN, T_MAX = -17.0, 17.0

MOTOR_IDS = [
    0x11, 0x12, 0x13,
    0x21, 0x22, 0x23,
    0x31, 0x32, 0x33,
    0x41, 0x42, 0x43,
]

MOTOR_ROUTE: dict[int, tuple[int, int, int]] = {}
for _board, _ids in IDS.items():
    for _slot, _mid in enumerate(_ids):
        MOTOR_ROUTE[_mid] = (_board, _slot // 3 + 1, _slot)


def float_to_uint(x: float, x_min: float, x_max: float, bits: int) -> int:
    x = max(x_min, min(x_max, float(x)))
    span = x_max - x_min
    return int((x - x_min) * ((1 << bits) - 1) / span)


def build_ext_id(cmd_type: int, data_info_16: int, target_id: int) -> int:
    return (
        ((cmd_type & 0x1F) << 24)
        | ((data_info_16 & 0xFFFF) << 8)
        | (target_id & 0xFF)
    )


def encode_enable(motor_id: int) -> tuple[int, bytes]:
    return build_ext_id(CMD_ENABLE, MASTER_ID, motor_id), bytes(8)


def encode_stop(motor_id: int, clear_error: bool = False) -> tuple[int, bytes]:
    data = bytearray(8)
    data[0] = 1 if clear_error else 0
    return build_ext_id(CMD_STOP, MASTER_ID, motor_id), bytes(data)


def encode_set_zero(motor_id: int) -> tuple[int, bytes]:
    return build_ext_id(CMD_SET_ZERO, MASTER_ID, motor_id), bytes([1, 0, 0, 0, 0, 0, 0, 0])


def encode_get_param(motor_id: int, index: int) -> tuple[int, bytes]:
    data = bytearray(8)
    data[0] = index & 0xFF
    data[1] = (index >> 8) & 0xFF
    return build_ext_id(CMD_GET_PARAM, MASTER_ID, motor_id), bytes(data)


def encode_set_param_u8(motor_id: int, index: int, value: int) -> tuple[int, bytes]:
    data = bytearray(8)
    data[0] = index & 0xFF
    data[1] = (index >> 8) & 0xFF
    data[4] = value & 0xFF
    return build_ext_id(CMD_SET_PARAM, MASTER_ID, motor_id), bytes(data)


def encode_set_param_f32(motor_id: int, index: int, value: float) -> tuple[int, bytes]:
    data = bytearray(8)
    data[0] = index & 0xFF
    data[1] = (index >> 8) & 0xFF
    data[4:8] = struct.pack("<f", float(value))
    return build_ext_id(CMD_SET_PARAM, MASTER_ID, motor_id), bytes(data)


def encode_motion_control(
    motor_id: int,
    *,
    torque: float,
    position: float,
    speed: float,
    kp: float,
    kd: float,
) -> tuple[int, bytes]:
    p_u = float_to_uint(position, P_MIN, P_MAX, 16)
    v_u = float_to_uint(speed, V_MIN, V_MAX, 16)
    kp_u = float_to_uint(kp, KP_MIN, KP_MAX, 16)
    kd_u = float_to_uint(kd, KD_MIN, KD_MAX, 16)
    t_u = float_to_uint(torque, T_MIN, T_MAX, 16)
    data = bytes([
        (p_u >> 8) & 0xFF, p_u & 0xFF,
        (v_u >> 8) & 0xFF, v_u & 0xFF,
        (kp_u >> 8) & 0xFF, kp_u & 0xFF,
        (kd_u >> 8) & 0xFF, kd_u & 0xFF,
    ])
    return build_ext_id(CMD_MOTION_CTRL, t_u, motor_id), data


class Lzc2Bridge:
    """Thread-safe exclusive LZC2 LIVE SPI owner shared by telemetry poll and debug APIs."""

    def __init__(self, *, poll_hz: float = 10.0, transport_factory=SpiProcess):
        self.poll_hz = max(1.0, float(poll_hz))
        self._transport_factory = transport_factory
        self._spi_lock = threading.Lock()
        # Only user-issued enables/targets in this process may be refreshed.
        # No enable replay, no persistence across reconnect or failure.
        self._enabled: set[int] = set()
        self._motion_hold: dict[int, tuple[int, bytes]] = {}
        self._hold_sent_at: dict[int, float] = {}
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._transport: Any = None
        self._coord: LiveCoordinator | None = None
        self._data: dict[str, Any] = {
            "protocol": "LZC2 LIVE",
            "read_only": False,
            "debug_can_supported": False,
            "boards": {},
            "motors": {},
            "error": "正在连接双板",
            "updated_monotonic": None,
            "updated_wall": 0.0,
            "cycles": 0,
            "refresh_dt_ms": float("inf"),
        }

    def start(self) -> None:
        self._stop_event.clear()
        self._open_link()
        try:
            self.poll_once()
        except Exception as exc:
            with self._state_lock:
                self._data["error"] = str(exc)
        self._thread = threading.Thread(target=self._poll_loop, name="lzc2-web-poll", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._spi_lock:
            self._close_link_locked()

    def _close_link_locked(self) -> None:
        self._enabled.clear()
        self._motion_hold.clear()
        self._hold_sent_at.clear()
        if self._transport is not None:
            try:
                self._transport.close()
            except Exception:
                pass
            self._transport = None
            self._coord = None

    def _open_link(self) -> None:
        with self._spi_lock:
            self._close_link_locked()
            try:
                tr = self._transport_factory()
                c = LiveCoordinator(tr)
                caps_ok = True
                for b in IDS:
                    c._rpc(Op.HELLO, b, session=0, allow_fault=True)
                    d = decode_diag(c._rpc(DIAG, b, allow_fault=True))
                    st = c.statuses[b]
                    if not (int(st["capabilities"]) & LIVE_CAP_DEBUG_CAN):
                        caps_ok = False
                    if not st["session"] and not d["armed_mask"]:
                        if st["state"] == State.FAULT:
                            c._rpc(Op.DISARM, b, session=0, allow_fault=True)
                            c._rpc(Op.HELLO, b, session=0, allow_fault=True)
                        c._rpc(REPORTS, b, session=0, allow_fault=True)
                self._transport = tr
                self._coord = c
                with self._state_lock:
                    self._data["debug_can_supported"] = caps_ok
                    self._data["error"] = None
            except Exception as exc:
                self._close_link_locked()
                with self._state_lock:
                    self._data["error"] = str(exc)

    def _ensure_coord_locked(self) -> LiveCoordinator:
        if self._coord is None:
            raise RuntimeError(self._data.get("error") or "LZC2 SPI link not connected")
        return self._coord

    def poll_once(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self._spi_lock:
            c = self._ensure_coord_locked()
            motors: dict[str, dict[str, Any]] = {}
            boards: dict[str, dict[str, Any]] = {}
            sampled = time.monotonic()
            wall = time.time()
            caps_ok = True
            for b, ids in IDS.items():
                c._rpc(Op.STATUS, b, allow_fault=True)
                st = c.statuses[b]
                if not (int(st["capabilities"]) & LIVE_CAP_DEBUG_CAN):
                    caps_ok = False
                for slot, motor in enumerate(ids):
                    f = c._rpc(MOTOR, b, part=slot, allow_fault=True)
                    raw = decode_motor(f)
                    if raw["id"] != motor:
                        raise RuntimeError("motor ID mismatch")
                    motors[f"0x{motor:02X}"] = motor_view(raw, f.deadline_us)
                diag = decode_diag(c._rpc(DIAG, b, allow_fault=True))
                if int(st['capabilities']) & 0x100:
                    h = c._rpc(20, b, allow_fault=True).payload
                    hm, unavailable, failures, stamp = struct.unpack_from('<HHII', h)
                    diag.update(hold_mask=hm, hold_unavailable_mask=unavailable,
                                hold_can_enqueue_failures=failures, hold_attempt_us=stamp)
                boards["A" if b == 0xA1 else "B"] = dict(
                    state=int(st["state"]),
                    fault=int(st["fault"]),
                    capabilities=int(st["capabilities"]),
                    debug_can_supported=bool(int(st["capabilities"]) & LIVE_CAP_DEBUG_CAN),
                    boot=str(st["boot"]),
                    **diag,
                )
            c.metrics.clear()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        with self._state_lock:
            self._data["boards"] = boards
            self._data["motors"] = motors
            self._data["debug_can_supported"] = caps_ok
            self._data["error"] = None
            self._data["updated_monotonic"] = sampled
            self._data["updated_wall"] = wall
            self._data["cycles"] = int(self._data["cycles"]) + 1
            self._data["refresh_dt_ms"] = dt_ms
        return self.live_snapshot()

    def _transport_failed(self) -> bool:
        tr = self._transport
        return tr is None or bool(getattr(tr, "failed", False))

    def _poll_loop(self) -> None:
        period = 1.0 / self.poll_hz
        next_poll = 0.0
        deadline = time.monotonic()
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            try:
                if self._coord is None or self._transport_failed():
                    self._open_link()
                if self._coord is not None and not self._transport_failed():
                    self.refresh_motion_hold()
                    if t0 >= next_poll:
                        self.poll_once()
                        next_poll = time.monotonic() + period
            except Exception as exc:
                with self._spi_lock:
                    self._enabled.clear()
                    self._motion_hold.clear()
                    self._hold_sent_at.clear()
                with self._state_lock:
                    self._data["error"] = str(exc)
                if self._transport_failed():
                    self._stop_event.wait(0.5)
                    continue
            deadline += 0.02
            now = time.monotonic()
            if deadline <= now:
                deadline = now + 0.02  # no catch-up burst after scheduler stalls
            self._stop_event.wait(deadline - now)

    def refresh_motion_hold(self) -> None:
        """Refresh accepted Motion targets; never replay Enable or restart a timeout.

        60 ms host gap is below the configured 100 ms motor watchdog. If the
        service stalls, drop the target and let that watchdog stop the motor.
        This manual hold is not a policy cycle or an execution confirmation.
        """
        with self._spi_lock:
            c = self._ensure_coord_locked()
            now = time.monotonic()
            for board in IDS:
                st = c.statuses.get(board, {})
                if st.get('capabilities', 0) & 0x100 and st.get('state') == State.DISARMED:
                    # Web lease, not a policy heartbeat. MCU holds locally if it expires.
                    c._rpc(19, board, session=0, allow_fault=True)
            for mid in list(self._motion_hold):
                if now - self._hold_sent_at[mid] >= 0.06 and not (
                    c.statuses[MOTOR_ROUTE[mid][0]]['capabilities'] & 0x100
                ):
                    self._motion_hold.pop(mid)
                    self._hold_sent_at.pop(mid)
                    self._enabled.discard(mid)
            for board in IDS:
                mids = [m for m in self._motion_hold if MOTOR_ROUTE[m][0] == board]
                if not mids:
                    continue
                c._rpc(Op.STATUS, board, session=0, allow_fault=True)
                st = c.statuses[board]
                if st['session'] or st['state'] != State.DISARMED:
                    self._motion_hold.clear()
                    self._enabled.clear()
                    self._hold_sent_at.clear()
                    raise RuntimeError('Motion hold cancelled: MCU fault or closed-loop session')
                for idx in range(0, len(mids), 3):
                    chunk = mids[idx:idx + 3]
                    entries = [(MOTOR_ROUTE[m][1], *self._motion_hold[m]) for m in chunk]
                    c._rpc(DEBUG_CAN, board, session=0,
                           payload=debug_can_payload(entries), allow_fault=True)
                    if c.statuses[board]['state'] != State.DISARMED:
                        self._motion_hold.clear()
                        self._enabled.clear()
                        self._hold_sent_at.clear()
                        raise RuntimeError('Motion hold rejected by MCU')
                    for mid in chunk:
                        self._hold_sent_at[mid] = time.monotonic()

    def recover_and_reports(self, *, reconnect: bool = False) -> dict[str, Any]:
        if reconnect or self._coord is None or self._transport_failed():
            self._open_link()
        with self._spi_lock:
            c = self._ensure_coord_locked()
            for b in IDS:
                c._rpc(Op.HELLO, b, session=0, allow_fault=True)
                d = decode_diag(c._rpc(DIAG, b, allow_fault=True))
                st = c.statuses[b]
                if st["session"] or d["armed_mask"]:
                    raise RuntimeError(f"board 0x{b:02X} has active closed-loop session/armed motors")
                c._rpc(Op.DISARM, b, session=0, allow_fault=True)
                c._rpc(Op.HELLO, b, session=0, allow_fault=True)
                c._rpc(REPORTS, b, session=0, allow_fault=True)
        return self.poll_once()

    def send_can_frames(self, frames: list[tuple[int, int, bytes]]) -> int:
        try:
            return self._send_can_frames(frames)
        except Exception:
            with self._spi_lock:
                self._enabled.clear()
                self._motion_hold.clear()
                self._hold_sent_at.clear()
            raise

    def fault_hold(self) -> None:
        """Request support hold without any disable command; do not clear faults."""
        with self._spi_lock:
            self._motion_hold.clear()
            self._enabled.clear()
            self._hold_sent_at.clear()
            c = self._ensure_coord_locked()
            for board in IDS:
                if not c.statuses[board]['capabilities'] & 0x100:
                    raise RuntimeError('Fault HOLD requires new A/B firmware')
                c._rpc(18, board, session=0, allow_fault=True)

    def _send_can_frames(self, frames: list[tuple[int, int, bytes]]) -> int:
        if not frames:
            return 0
        grouped: dict[int, list[tuple[int, int, bytes]]] = {}
        for motor_id, ext_id, data in frames:
            if motor_id not in MOTOR_ROUTE:
                raise ValueError(f"motor_id 0x{motor_id:02X} not in {MOTOR_IDS}")
            if len(data) != 8:
                raise ValueError("CAN data must be 8 bytes")
            board, port, _ = MOTOR_ROUTE[motor_id]
            grouped.setdefault(board, []).append((port, ext_id, data))

        rpc_count = 0
        if self._coord is None or self._transport_failed():
            self._open_link()
        # New firmware disables the device communication timeout explicitly;
        # verify its uint32 zero readback before sending any user Enable.
        for mid, ext_id, _ in frames:
            if (ext_id >> 24) & 31 == CMD_ENABLE:
                if self._coord and len({bool(s['capabilities'] & 0x100)
                                        for s in self._coord.statuses.values()}) != 1:
                    raise RuntimeError('A/B HOLD firmware mismatch; flash both before Enable')
                board = MOTOR_ROUTE[mid][0]
                if self._coord and self._coord.statuses[board]['capabilities'] & 0x100:
                    self._send_can_frames([(mid, *encode_set_param_u8(mid, 0x7028, 0))])
                    if self.read_param_f32(mid, 0x7028) != 0.0:
                        raise RuntimeError('0x7028 zero readback failed; Enable not sent')
        with self._spi_lock:
            c = self._ensure_coord_locked()
            # Cancel before issuing stop/zero/mode writes, even when CAN fails.
            for mid, ext_id, data in frames:
                cmd = (ext_id >> 24) & 31
                if cmd in (CMD_STOP, CMD_SET_ZERO) or (
                    cmd == CMD_SET_PARAM and int.from_bytes(data[:2], 'little') == IDX_RUN_MODE
                ):
                    self._enabled.discard(mid)
                    self._motion_hold.pop(mid, None)
                    self._hold_sent_at.pop(mid, None)
            for board, entries in grouped.items():
                st = c.statuses.get(board)
                if st is None:
                    c._rpc(Op.HELLO, board, session=0, allow_fault=True)
                    st = c.statuses[board]
                if not (int(st["capabilities"]) & LIVE_CAP_DEBUG_CAN):
                    raise RuntimeError(
                        f"STM32 0x{board:02X} 固件不支持 DEBUG_CAN (capabilities=0x{st['capabilities']:04X})，"
                        "请先用 ST-Link 烧录最新 live_a.hex / live_b.hex"
                    )
                if st["session"]:
                    raise RuntimeError(f"STM32 0x{board:02X} 存在活跃闭环会话，拒绝调试下发")
                if st["state"] == State.FAULT:
                    all_stop = all(((ext_id >> 24) & 0x1F) == CMD_STOP for _, ext_id, _ in entries)
                    if not all_stop:
                        c._rpc(Op.DISARM, board, session=0, allow_fault=True)
                        c._rpc(Op.HELLO, board, session=0, allow_fault=True)
                        if c.statuses[board]["state"] != State.DISARMED:
                            raise RuntimeError(
                                f"STM32 0x{board:02X} 处于故障状态 (fault={c.statuses[board]['fault']})"
                            )
                for idx in range(0, len(entries), 3):
                    chunk = entries[idx : idx + 3]
                    payload = debug_can_payload(chunk)
                    c._rpc(DEBUG_CAN, board, session=0, payload=payload, allow_fault=True)
                    st_after = c.statuses[board]
                    if st_after["state"] == State.FAULT and st_after["fault"]:
                        raise RuntimeError(
                            f"STM32 0x{board:02X} 拒绝 DEBUG_CAN (fault={st_after['fault']})"
                        )
                    rpc_count += 1
                    for _, ext_id, data in chunk:
                        mid, cmd = ext_id & 255, (ext_id >> 24) & 31
                        if cmd == CMD_ENABLE:
                            self._enabled.add(mid)
                        elif cmd == CMD_MOTION_CTRL and mid in self._enabled:
                            self._motion_hold[mid] = (ext_id, bytes(data))
                            self._hold_sent_at[mid] = time.monotonic()
        return rpc_count

    def read_param_f32(self, motor_id: int, index: int, timeout: float = 0.35) -> float:
        if motor_id not in MOTOR_ROUTE:
            raise ValueError(f"unknown motor_id 0x{motor_id:02X}")
        board, port, slot = MOTOR_ROUTE[motor_id]
        ext_id, data = encode_get_param(motor_id, index)
        deadline = time.monotonic() + max(0.05, float(timeout))
        with self._spi_lock:
            c = self._ensure_coord_locked()
            st = c.statuses.get(board)
            if st is None:
                c._rpc(Op.HELLO, board, session=0, allow_fault=True)
                st = c.statuses[board]
            if not (int(st["capabilities"]) & LIVE_CAP_DEBUG_CAN):
                raise RuntimeError("STM32 firmware lacks DEBUG_CAN capability; flash updated live_a/live_b.hex")
            before = decode_motor(c._rpc(MOTOR, board, part=slot, allow_fault=True))
            before_stamp = before["param_stamp"]
            c._rpc(
                DEBUG_CAN,
                board,
                session=0,
                payload=debug_can_payload([(port, ext_id, data)]),
                allow_fault=True,
            )
            while time.monotonic() < deadline:
                time.sleep(0.005)
                cur = decode_motor(c._rpc(MOTOR, board, part=slot, allow_fault=True))
                if cur["param_stamp"] != before_stamp and cur["param_index"] == int(index):
                    val = struct.unpack("<f", struct.pack("<I", cur["param_raw"]))[0]
                    if not math.isfinite(val):
                        raise RuntimeError("motor parameter read returned non-finite value")
                    return float(val)
        raise TimeoutError(f"parameter readback timeout: motor=0x{motor_id:02X}, index=0x{index:04X}")

    def live_snapshot(self) -> dict[str, Any]:
        with self._spi_lock:
            holding = [f"0x{mid:02X}" for mid in sorted(self._motion_hold)]
        with self._state_lock:
            result = copy.deepcopy(self._data)
        result["motion_hold_motor_ids"] = holding
        result["motion_hold_period_ms"] = 20
        stamp = result.pop("updated_monotonic")
        result.pop("updated_wall", None)
        result.pop("refresh_dt_ms", None)
        age = None if stamp is None else (time.monotonic() - stamp) * 1000.0
        result["cache_age_ms"] = age
        result["stale"] = bool(result["error"] or age is None or age > 500.0)
        for m in result["motors"].values():
            m["online"] = bool(m["online"] and not result["stale"])
        return result

    def legacy_motor_dict(self, motor_id: int) -> dict[str, Any]:
        with self._state_lock:
            snap = copy.deepcopy(self._data)
        stamp = snap["updated_monotonic"]
        age_ms: float | None = None if stamp is None else (time.monotonic() - stamp) * 1000.0
        stale = bool(snap["error"] or age_ms is None or age_ms > 500.0)
        board_id, _, _ = MOTOR_ROUTE[motor_id]
        board_key = "A" if board_id == 0xA1 else "B"
        binfo = snap["boards"].get(board_key, {})
        m = snap["motors"].get(f"0x{motor_id:02X}", {})
        fb_age = m.get("feedback_age_ms")
        online = bool(m.get("online", False) and not stale)
        return {
            "can_id": int(motor_id),
            "angle": float(m["q"]) if m.get("q") is not None else 0.0,
            "speed": float(m["dq"]) if m.get("dq") is not None else 0.0,
            "torque": float(m["torque"]) if m.get("torque") is not None else 0.0,
            "temp": float(m["temperature"]) if m.get("temperature") is not None else 0.0,
            "error_code": int(m.get("fault", 0)),
            "online": online,
            "last_update_ts": float(snap["updated_wall"]),
            "mode_state": int(m.get("mode", 0)),
            "age_ms": int(round(fb_age)) if fb_age is not None else 65535,
            "board_tag": int(board_id),
            "snapshot_seq": int(snap["cycles"]),
            "board_tick_ms": int(binfo.get("timer_irq_us", 0) // 1000),
            "board_capabilities": int(binfo.get("capabilities", 0)),
            "state_cache_age_ms": age_ms,
            "communication_ok": not stale,
        }
