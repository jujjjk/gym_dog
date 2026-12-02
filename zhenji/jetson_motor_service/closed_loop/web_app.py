# -*- coding: utf-8 -*-
"""LZC2 LIVE web debug + telemetry server (drop-in replacement for legacy app.py).

Serves:
  - GET /                    : Multi-joint position/motion debug tuner (static/index.html)
  - GET /live                : 12-motor LZC2 live status monitor (closed_loop/monitor.html)
  - GET /static/*            : Static assets including state_monitor.html
  - GET /api/state           : Unified telemetry (compatible with /live, state_monitor.html, legacy scripts)
  - GET /api/live/state      : Native LZC2 telemetry snapshot
  - POST /api/lzc2/recover   : Clear unarmed SPI/BAD_FRAME fault (DISARM) and re-send REPORTS
  - POST /api/enable, /api/stop, /api/zero, /api/rs04/*, /api/raw_hex :
      All motor debug commands routed over LZC2 v2 LIVE SPI via guarded DEBUG_CAN (op=17).

Exclusive SPI owner via SpiProcess (/tmp/lingzu_spi_owner.lock). Stop this service
before running bench.sh.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any
import os
import threading
import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .debug_bridge import (
    IDX_CUR_LIMIT,
    IDX_IQ_REF,
    IDX_POS_REF,
    IDX_PP_ACCEL,
    IDX_PP_SPEED,
    IDX_RUN_MODE,
    IDX_SPEED_ACCEL,
    IDX_SPEED_REF,
    IDX_TORQUE_LIMIT,
    MOTOR_IDS,
    MOTOR_ROUTE,
    T_MAX,
    Lzc2Bridge,
    encode_enable,
    encode_motion_control,
    encode_set_param_f32,
    encode_set_param_u8,
    encode_set_zero,
    encode_stop,
)


# ---------------------------------------------------------------------------
# FastAPI application (compatible with legacy app.py + LZC2 /live monitor)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR.parent / "static"
MONITOR_HTML = BASE_DIR / "monitor.html"

STATE_REFRESH_HZ = float(os.environ.get("LZC2_WEB_POLL_HZ", "10"))

app = FastAPI(title="LZC2 Motor Control & Monitor API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

bridge = Lzc2Bridge(poll_hz=STATE_REFRESH_HZ)

_control_timing_lock = threading.Lock()
_control_send_stamps: deque[float] = deque(maxlen=200)
_configured_motion_torque_limits: dict[int, float] = {}
_configured_motion_current_limits: dict[int, float] = {}
_verified_motion_safety_limits: dict[int, dict[str, float]] = {}


def _invalidate_motion_safety_limits() -> None:
    _configured_motion_torque_limits.clear()
    _configured_motion_current_limits.clear()
    _verified_motion_safety_limits.clear()


def _record_control_send_timing() -> dict[str, float]:
    now = time.perf_counter()
    with _control_timing_lock:
        if _control_send_stamps and (now - _control_send_stamps[-1]) > 0.5:
            _control_send_stamps.clear()
        _control_send_stamps.append(now)
        stamps = tuple(_control_send_stamps)
    if len(stamps) < 2:
        return {"actual_send_hz": 0.0, "send_period_p95_ms": 0.0, "send_period_max_ms": 0.0}
    periods = [b - a for a, b in zip(stamps, stamps[1:])]
    ordered = sorted(periods)
    p95_index = min(len(ordered) - 1, int(0.95 * len(ordered)))
    return {
        "actual_send_hz": (len(stamps) - 1) / (stamps[-1] - stamps[0]),
        "send_period_p95_ms": ordered[p95_index] * 1000.0,
        "send_period_max_ms": max(periods) * 1000.0,
    }


def _send_or_503(frames: list[tuple[int, int, bytes]]) -> int:
    try:
        return bridge.send_can_frames(frames)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _validate_motor_id(motor_id: int) -> int:
    mid = int(motor_id)
    if mid not in MOTOR_ROUTE:
        raise HTTPException(status_code=400, detail=f"motor_id {mid} not in {MOTOR_IDS}")
    return mid


@app.on_event("startup")
def _on_startup() -> None:
    if os.environ.get("LZC2_WEB_SKIP_HARDWARE") == "1":
        return
    bridge.start()


@app.on_event("shutdown")
def _on_shutdown() -> None:
    bridge.stop()


@app.get("/")
def index():
    index_path = STATIC_DIR / "index.html"
    if index_path.is_file():
        return FileResponse(index_path)
    return FileResponse(MONITOR_HTML)


@app.get("/live")
def live_page():
    return FileResponse(MONITOR_HTML)


@app.get("/api")
def api_root():
    snap = bridge.live_snapshot()
    return {
        "ok": True,
        "msg": "LZC2 LIVE Control & Monitor API running",
        "protocol": "LZC2 LIVE",
        "debug_can_supported": snap["debug_can_supported"],
        "motor_ids": MOTOR_IDS,
    }


@app.get("/api/live/state")
def api_live_state():
    return bridge.live_snapshot()


@app.get("/api/state")
def api_state(motor_id: int | None = None):
    if motor_id is not None:
        mid = _validate_motor_id(motor_id)
        return bridge.legacy_motor_dict(mid)
    snap = bridge.live_snapshot()
    out: dict[str, Any] = dict(snap)
    for mid in MOTOR_IDS:
        out[hex(mid)] = bridge.legacy_motor_dict(mid)
    out["__meta__"] = {
        "state_cache_age_ms": snap["cache_age_ms"],
        "board_a_seq": snap["cycles"],
        "board_b_seq": snap["cycles"],
        "communication_ok": not snap["stale"],
        "protocol": "LZC2 LIVE",
        "debug_can_supported": snap["debug_can_supported"],
    }
    return out


@app.post("/api/state/refresh_once")
def api_state_refresh_once():
    try:
        snap = bridge.poll_once()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "ok": True,
        "state_cache_age_ms": snap["cache_age_ms"],
        "cycles": snap["cycles"],
        "communication_ok": not snap["stale"],
    }


@app.post("/api/lzc2/recover")
def api_lzc2_recover(reconnect: bool = False):
    try:
        snap = bridge.recover_and_reports(reconnect=reconnect)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"ok": True, "state": snap}


class MotorIdsBody(BaseModel):
    motor_id: int | None = None
    motor_ids: list[int] | None = None


class ZeroCmd(BaseModel):
    motor_id: int | None = None
    motor_ids: list[int] | None = None
    stop_first: bool = True
    set_motion_mode: bool = True


def _resolve_motor_ids(body: MotorIdsBody | ZeroCmd | None) -> list[int]:
    if body is None:
        return list(MOTOR_IDS)
    if body.motor_ids:
        return [_validate_motor_id(m) for m in body.motor_ids]
    if body.motor_id is not None:
        return [_validate_motor_id(body.motor_id)]
    return list(MOTOR_IDS)


@app.post("/api/enable")
def api_enable(body: MotorIdsBody | None = None):
    ids = _resolve_motor_ids(body)
    _send_or_503([(mid, *encode_enable(mid)) for mid in ids])
    return {"ok": True, "motor_ids": ids}


@app.post("/api/stop")
def api_stop(clear_error: bool = False, body: MotorIdsBody | None = None):
    ids = _resolve_motor_ids(body)
    _send_or_503([(mid, *encode_stop(mid, clear_error=clear_error)) for mid in ids])
    return {"ok": True, "motor_ids": ids, "clear_error": clear_error}


@app.post("/api/zero")
def api_zero(cmd: ZeroCmd | None = None):
    ids = _resolve_motor_ids(cmd)
    stop_first = True if cmd is None else cmd.stop_first
    set_motion_mode = True if cmd is None else cmd.set_motion_mode

    if stop_first:
        _send_or_503([(mid, *encode_stop(mid, clear_error=False)) for mid in ids])
        time.sleep(0.05)
    if set_motion_mode:
        _send_or_503([(mid, *encode_set_param_u8(mid, IDX_RUN_MODE, 0)) for mid in ids])
        time.sleep(0.05)
    for mid in ids:
        _send_or_503([(mid, *encode_set_zero(mid))])
        time.sleep(0.02)
    try:
        bridge.poll_once()
    except Exception:
        pass
    return {"ok": True, "action": "set_zero", "motor_ids": ids, "count": len(ids)}


class MotionCmd(BaseModel):
    motor_id: int = 0x11
    position: float = 0.0
    speed: float = 0.0
    torque: float = 0.0
    kp: float = 4.0
    kd: float = 4.0
    enable_first: bool = True
    stop_first: bool = False


class MotionBatchItem(BaseModel):
    motor_id: int
    position: float = 0.0
    speed: float = 0.0
    torque: float = 0.0
    kp: float = 4.0
    kd: float = 4.0


class MotionBatchCmd(BaseModel):
    items: list[MotionBatchItem]
    enable_first: bool = True
    stop_first: bool = False
    require_hardware_torque_limits: bool = False
    require_verified_hardware_safety_limits: bool = False


class PosCmd(BaseModel):
    motor_id: int = 0x11
    position: float = 0.0
    speed: float = 2.0
    accel: float = 1.0


class SpeedCmd(BaseModel):
    motor_id: int = 0x11
    speed: float = 2.0
    accel: float = 2.0


class SpeedExactCmd(BaseModel):
    motor_id: int = 0x11
    speed: float = 3.0
    accel: float = 2.0
    current_limit: float = 2.0


class CurrentCmd(BaseModel):
    motor_id: int = 0x11
    iq: float = 0.0


class MotionTorqueLimitItem(BaseModel):
    motor_id: int
    torque_limit_nm: float


class MotionTorqueLimitsCmd(BaseModel):
    items: list[MotionTorqueLimitItem]


class MotionSafetyLimitItem(BaseModel):
    motor_id: int
    torque_limit_nm: float
    current_limit_amp: float


class MotionSafetyLimitsCmd(BaseModel):
    items: list[MotionSafetyLimitItem]


class RawHexCmd(BaseModel):
    hex12: str


@app.post("/api/rs04/motion_mode_run")
def rs04_motion_mode_run(cmd: MotionCmd):
    mid = _validate_motor_id(cmd.motor_id)
    if cmd.stop_first:
        _send_or_503([(mid, *encode_stop(mid, clear_error=False))])
        time.sleep(0.05)
    _send_or_503([(mid, *encode_set_param_u8(mid, IDX_RUN_MODE, 0))])
    time.sleep(0.03)
    if cmd.enable_first:
        _send_or_503([(mid, *encode_enable(mid))])
        time.sleep(0.03)
    _send_or_503([(
        mid,
        *encode_motion_control(
            mid,
            torque=cmd.torque,
            position=cmd.position,
            speed=cmd.speed,
            kp=cmd.kp,
            kd=cmd.kd,
        ),
    )])
    return {
        "ok": True,
        "mode": "motion",
        "motor_id": mid,
        "position": cmd.position,
        "speed": cmd.speed,
        "torque": cmd.torque,
        "kp": cmd.kp,
        "kd": cmd.kd,
    }


@app.post("/api/rs04/motion_mode_run_batch")
def rs04_motion_mode_run_batch(cmd: MotionBatchCmd):
    ids = [_validate_motor_id(item.motor_id) for item in cmd.items]
    if cmd.stop_first:
        _send_or_503([(mid, *encode_stop(mid, clear_error=False)) for mid in ids])
        time.sleep(0.05)
    _send_or_503([(mid, *encode_set_param_u8(mid, IDX_RUN_MODE, 0)) for mid in ids])
    time.sleep(0.03)
    if cmd.enable_first:
        _send_or_503([(mid, *encode_enable(mid)) for mid in ids])
        time.sleep(0.03)
    _send_or_503([
        (
            _validate_motor_id(item.motor_id),
            *encode_motion_control(
                int(item.motor_id),
                torque=item.torque,
                position=item.position,
                speed=item.speed,
                kp=item.kp,
                kd=item.kd,
            ),
        )
        for item in cmd.items
    ])
    return {"ok": True, "mode": "motion_batch", "count": len(cmd.items)}


@app.post("/api/rs04/motion_batch_fast")
def rs04_motion_batch_fast(cmd: MotionBatchCmd):
    if cmd.require_hardware_torque_limits and len(_configured_motion_torque_limits) != len(MOTOR_IDS):
        raise HTTPException(status_code=409, detail="RS01 hardware torque limits are not configured")
    if cmd.require_verified_hardware_safety_limits and len(_verified_motion_safety_limits) != len(MOTOR_IDS):
        raise HTTPException(status_code=409, detail="verified RS01 torque/current limits are not active")
    t0 = time.perf_counter()
    items = list(cmd.items)
    ids = [_validate_motor_id(item.motor_id) for item in items]
    if cmd.enable_first and (len(ids) != len(MOTOR_IDS) or set(ids) != set(MOTOR_IDS)):
        raise HTTPException(status_code=400, detail="enable_first requires all 12 motors exactly once")

    motion_frames = [
        (
            int(item.motor_id),
            *encode_motion_control(
                int(item.motor_id),
                torque=item.torque,
                position=item.position,
                speed=item.speed,
                kp=item.kp,
                kd=item.kd,
            ),
        )
        for item in items
    ]
    t_spi = time.perf_counter()
    stop_applied = False
    target_primed = False
    enable_applied = False
    priming_spi_frames = 0
    try:
        if cmd.stop_first:
            _send_or_503([(mid, *encode_stop(mid, clear_error=False)) for mid in ids])
            stop_applied = True
        if cmd.enable_first:
            _send_or_503([(mid, *encode_set_param_u8(mid, IDX_RUN_MODE, 0)) for mid in ids])
            time.sleep(0.01)
            priming_spi_frames = _send_or_503(motion_frames)
            target_primed = True
            _send_or_503([(mid, *encode_enable(mid)) for mid in ids])
            time.sleep(0.01)
            enable_applied = True
        num_spi_frames = _send_or_503(motion_frames)
    except HTTPException:
        if cmd.enable_first or cmd.stop_first:
            try:
                bridge.fault_hold()
            except Exception:
                pass
        raise
    spi_send_ms = (time.perf_counter() - t_spi) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0
    timing = _record_control_send_timing()
    return {
        "ok": True,
        "mode": "motion_batch_fast",
        "protocol": "LZC2 LIVE",
        "count": len(items),
        "spi_send_ms": spi_send_ms,
        "total_ms": total_ms,
        "num_spi_frames": num_spi_frames,
        "priming_spi_frames": priming_spi_frames,
        "num_can_frames": len(items),
        "batch_active": True,
        "stop_applied": stop_applied,
        "target_primed": target_primed,
        "enable_applied": enable_applied,
        **timing,
    }


@app.post("/api/rs04/pp_mode_run")
def rs04_pp_mode_run(cmd: PosCmd):
    mid = _validate_motor_id(cmd.motor_id)
    _send_or_503([(mid, *encode_set_param_u8(mid, IDX_RUN_MODE, 1))])
    time.sleep(0.05)
    _send_or_503([(mid, *encode_set_param_f32(mid, IDX_PP_SPEED, cmd.speed))])
    time.sleep(0.05)
    _send_or_503([(mid, *encode_set_param_f32(mid, IDX_PP_ACCEL, cmd.accel))])
    time.sleep(0.05)
    _send_or_503([(mid, *encode_enable(mid))])
    time.sleep(0.05)
    _send_or_503([(mid, *encode_set_param_f32(mid, IDX_POS_REF, cmd.position))])
    return {
        "ok": True,
        "mode": "pp",
        "motor_id": mid,
        "position": cmd.position,
        "speed": cmd.speed,
        "accel": cmd.accel,
    }


@app.post("/api/rs04/speed_mode_run_exact")
def rs04_speed_mode_run_exact(cmd: SpeedExactCmd):
    mid = _validate_motor_id(cmd.motor_id)
    _invalidate_motion_safety_limits()
    _send_or_503([(mid, *encode_set_param_u8(mid, IDX_RUN_MODE, 2))])
    time.sleep(0.05)
    _send_or_503([(mid, *encode_enable(mid))])
    time.sleep(0.05)
    _send_or_503([(mid, *encode_set_param_f32(mid, IDX_CUR_LIMIT, cmd.current_limit))])
    time.sleep(0.05)
    _send_or_503([(mid, *encode_set_param_f32(mid, IDX_SPEED_ACCEL, cmd.accel))])
    time.sleep(0.05)
    _send_or_503([(mid, *encode_set_param_f32(mid, IDX_SPEED_REF, cmd.speed))])
    time.sleep(0.05)
    return {
        "ok": True,
        "mode": "speed_exact",
        "motor_id": mid,
        "speed": cmd.speed,
        "accel": cmd.accel,
        "current_limit": cmd.current_limit,
    }


@app.post("/api/rs04/speed_mode_run")
def rs04_speed_mode_run(cmd: SpeedCmd):
    mid = _validate_motor_id(cmd.motor_id)
    _invalidate_motion_safety_limits()
    _send_or_503([(mid, *encode_set_param_u8(mid, IDX_RUN_MODE, 2))])
    time.sleep(0.08)
    _send_or_503([(mid, *encode_enable(mid))])
    time.sleep(0.08)
    _send_or_503([(mid, *encode_set_param_f32(mid, IDX_CUR_LIMIT, 2.0))])
    time.sleep(0.08)
    _send_or_503([(mid, *encode_set_param_f32(mid, IDX_SPEED_ACCEL, cmd.accel))])
    time.sleep(0.08)
    _send_or_503([(mid, *encode_set_param_f32(mid, IDX_SPEED_REF, cmd.speed))])
    time.sleep(0.08)
    return {"ok": True, "mode": "speed", "motor_id": mid, "speed": cmd.speed, "accel": cmd.accel, "current_limit": 2.0}


@app.post("/api/rs04/current_mode_run")
def rs04_current_mode_run(cmd: CurrentCmd):
    mid = _validate_motor_id(cmd.motor_id)
    _send_or_503([(mid, *encode_set_param_u8(mid, IDX_RUN_MODE, 3))])
    time.sleep(0.05)
    _send_or_503([(mid, *encode_enable(mid))])
    time.sleep(0.05)
    _send_or_503([(mid, *encode_set_param_f32(mid, IDX_IQ_REF, cmd.iq))])
    return {"ok": True, "mode": "current", "motor_id": mid, "iq": cmd.iq}


@app.get("/api/rs04/read_param_f32")
def rs04_read_param_f32(motor_id: int, index: int):
    mid = _validate_motor_id(motor_id)
    if not 0 <= int(index) <= 0xFFFF:
        raise HTTPException(status_code=400, detail="index must fit uint16")
    try:
        value = bridge.read_param_f32(mid, int(index))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"RS01 parameter read failed: {exc}") from exc
    return {"ok": True, "motor_id": hex(mid), "index": hex(int(index)), "value": float(value)}


@app.post("/api/rs04/configure_motion_torque_limits")
def rs04_configure_motion_torque_limits(cmd: MotionTorqueLimitsCmd):
    items = list(cmd.items)
    _invalidate_motion_safety_limits()
    ids = [int(item.motor_id) for item in items]
    if len(items) != len(MOTOR_IDS) or set(ids) != set(MOTOR_IDS):
        raise HTTPException(status_code=400, detail="torque-limit configuration must contain all 12 motors exactly once")
    requested: dict[int, float] = {}
    for item in items:
        limit_nm = float(item.torque_limit_nm)
        if not 0.0 < limit_nm <= T_MAX:
            raise HTTPException(status_code=400, detail=f"invalid torque limit for motor 0x{item.motor_id:02X}")
        requested[int(item.motor_id)] = limit_nm
    _send_or_503([(mid, *encode_set_param_f32(mid, IDX_TORQUE_LIMIT, requested[mid])) for mid in MOTOR_IDS])
    _configured_motion_torque_limits.update(requested)
    return {
        "ok": True,
        "configured": True,
        "parameter_index": "0x700B",
        "count": len(requested),
        "limits": {hex(mid): _configured_motion_torque_limits[mid] for mid in MOTOR_IDS},
    }


@app.get("/api/rs04/configured_motion_torque_limits")
def rs04_configured_motion_torque_limits():
    configured = len(_configured_motion_torque_limits) == len(MOTOR_IDS)
    return {
        "ok": True,
        "configured": configured,
        "parameter_index": "0x700B",
        "count": len(_configured_motion_torque_limits),
        "limits": {hex(mid): v for mid, v in sorted(_configured_motion_torque_limits.items())},
    }


@app.post("/api/rs04/configure_verified_motion_safety_limits")
def rs04_configure_verified_motion_safety_limits(cmd: MotionSafetyLimitsCmd):
    items = list(cmd.items)
    ids = [int(item.motor_id) for item in items]
    if len(items) != len(MOTOR_IDS) or set(ids) != set(MOTOR_IDS):
        raise HTTPException(status_code=400, detail="safety configuration must contain all 12 motors exactly once")
    requested: dict[int, dict[str, float]] = {}
    for item in items:
        torque = float(item.torque_limit_nm)
        current = float(item.current_limit_amp)
        if not 0.0 < torque <= T_MAX or not 0.0 < current <= 23.0:
            raise HTTPException(status_code=400, detail=f"invalid limits for motor 0x{item.motor_id:02X}")
        requested[int(item.motor_id)] = {"torque_limit_nm": torque, "current_limit_amp": current}

    verified: dict[int, dict[str, float]] = {}
    try:
        _send_or_503([(mid, *encode_stop(mid, clear_error=False)) for mid in MOTOR_IDS])
        time.sleep(0.02)
        for mid in MOTOR_IDS:
            vals = requested[mid]
            _send_or_503([(mid, *encode_set_param_f32(mid, IDX_TORQUE_LIMIT, vals["torque_limit_nm"]))])
            time.sleep(0.01)
            t_act = bridge.read_param_f32(mid, IDX_TORQUE_LIMIT)
            if abs(t_act - vals["torque_limit_nm"]) > 0.05:
                raise RuntimeError(f"0x700B verify mismatch on 0x{mid:02X}: {t_act:.3f}")
            _send_or_503([(mid, *encode_set_param_f32(mid, IDX_CUR_LIMIT, vals["current_limit_amp"]))])
            time.sleep(0.01)
            c_act = bridge.read_param_f32(mid, IDX_CUR_LIMIT)
            if abs(c_act - vals["current_limit_amp"]) > 0.05:
                raise RuntimeError(f"0x7018 verify mismatch on 0x{mid:02X}: {c_act:.3f}")
            verified[mid] = {"torque_limit_nm": t_act, "current_limit_amp": c_act}
    except Exception as exc:
        _invalidate_motion_safety_limits()
        try:
            bridge.fault_hold()
        except Exception:
            pass
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(status_code=503, detail=f"verified RS01 safety configuration failed: {exc}") from exc

    _invalidate_motion_safety_limits()
    _configured_motion_torque_limits.update({m: v["torque_limit_nm"] for m, v in verified.items()})
    _configured_motion_current_limits.update({m: v["current_limit_amp"] for m, v in verified.items()})
    _verified_motion_safety_limits.update(verified)
    return {
        "ok": True,
        "configured": True,
        "verified": True,
        "count": len(verified),
        "parameter_indices": ["0x700B", "0x7018"],
        "limits": {hex(mid): verified[mid] for mid in MOTOR_IDS},
    }


@app.get("/api/rs04/verified_motion_safety_limits")
def rs04_verified_motion_safety_limits():
    verified = len(_verified_motion_safety_limits) == len(MOTOR_IDS)
    return {
        "ok": True,
        "configured": verified,
        "verified": verified,
        "count": len(_verified_motion_safety_limits),
        "parameter_indices": ["0x700B", "0x7018"],
        "limits": {hex(mid): vals for mid, vals in sorted(_verified_motion_safety_limits.items())},
    }


@app.post("/api/raw_hex")
def raw_hex(cmd: RawHexCmd):
    parts = cmd.hex12.strip().split()
    if len(parts) != 12:
        return {"ok": False, "error": "Need exactly 12 bytes"}
    vals = bytes(int(x, 16) for x in parts)
    ext_id = int.from_bytes(vals[:4], "big")
    data = vals[4:12]
    target_id = _validate_motor_id(ext_id & 0xFF)
    _send_or_503([(target_id, ext_id, data)])
    return {"ok": True}
