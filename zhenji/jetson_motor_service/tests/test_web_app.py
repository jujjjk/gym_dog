"""Tests for host clock-bound tightening, Lzc2Bridge, and FastAPI web_app."""
import struct
import pytest

from closed_loop.debug_bridge import (
    MOTOR_IDS,
    Lzc2Bridge,
    encode_enable,
    encode_motion_control,
    encode_stop,
    encode_set_param_u8,
    IDX_RUN_MODE,
)
from closed_loop.live import LiveCoordinator
from closed_loop.live_protocol import (
    DEBUG_CAN,
    DIAG,
    LIVE_CAPS,
    LIVE_CAP_DEBUG_CAN,
    MOTOR,
    REPORTS,
    SYNC,
    frame,
)
from closed_loop.protocol import IDS, State


class FakeLzc2Transport:
    def __init__(self, *, caps=LIVE_CAPS | LIVE_CAP_DEBUG_CAN, first_us=280.0, total_us=710.0):
        self.caps = caps
        self.first_us = first_us
        self.total_us = total_us
        self.host_us = 1_000_000.0
        self.offset_us = {0xA1: 50_000.0, 0xB1: 80_000.0}
        self.debug_can_frames = []
        self.reports_calls = []
        self.param_val = {m: 0 for ids in IDS.values() for m in ids}
        self.param_idx = {m: 0 for ids in IDS.values() for m in ids}
        self.param_stamp = {m: 0 for ids in IDS.values() for m in ids}

    def close(self):
        pass

    def rpc(self, f, *, sync_offset=None):
        start = self.host_us
        rx_end = start + self.first_us
        finish = start + self.total_us
        self.host_us = finish + 50.0
        board_rx = round(start + self.first_us * 0.65 + self.offset_us[f.board]) & 0xFFFFFFFF
        board_tx = (board_rx + 28) & 0xFFFFFFFF

        if f.op == REPORTS:
            self.reports_calls.append((f.board, f.payload))
        elif f.op == DEBUG_CAN:
            assert f.payload[0] == 0xDB and f.payload[1] == 0x5A
            cnt = f.payload[2]
            for k in range(cnt):
                off = 3 + 13 * k
                port, ext_id = struct.unpack_from("<BI", f.payload, off)
                data = f.payload[off + 5 : off + 13]
                self.debug_can_frames.append((f.board, port, ext_id, data))
                cmd = (ext_id >> 24) & 0x1F
                mid = ext_id & 0xFF
                if cmd == 0x11:
                    idx = data[0] | (data[1] << 8)
                    self.param_idx[mid] = idx
                    self.param_stamp[mid] = board_tx
                elif cmd == 0x12:
                    idx = data[0] | (data[1] << 8)
                    val = struct.unpack_from("<I", data, 4)[0]
                    self.param_idx[mid] = idx
                    self.param_val[mid] = val
                    self.param_stamp[mid] = board_tx
        elif f.op == SYNC:
            assert len(f.payload) == 12

        if f.op == MOTOR:
            mid = IDS[f.board][f.part]
            p = struct.pack(
                "<BBBBIIffffIIIIIHH",
                mid, 1, 0, 0, 42, (board_tx - 3000) & 0xFFFFFFFF,
                0.123, -0.05, 0.0, 26.5, 0, 0, 0,
                self.param_stamp[mid], self.param_val[mid], self.param_idx[mid], 0,
            )
            ans = frame(0x80 | MOTOR, f.board, session=f.session, seq=f.seq,
                        part=f.part, parts=6, apply_us=board_rx, deadline_us=board_tx, payload=p)
        elif f.op == 20:
            ans = frame(0x94, f.board, session=f.session, seq=f.seq,
                        apply_us=board_rx, deadline_us=board_tx, payload=bytes(52))
        elif f.op == DIAG:
            p = struct.pack("<8IHH4I", 0, 0, 0, 0, board_tx, 0, 0, 0, 0, 0, 120, 4, 1, 0)
            ans = frame(0x80 | DIAG, f.board, session=f.session, seq=f.seq,
                        apply_us=board_rx, deadline_us=board_tx, payload=p)
        else:
            p = struct.pack("<QBBH8IHHI", 999 + f.board, int(State.DISARMED), 0, self.caps,
                            0, 0, 0, 0, 1, board_tx, 0, 0, 0, 0, 0)
            ans = frame(0x86, f.board, session=f.session, seq=f.seq,
                        apply_us=board_rx, deadline_us=board_tx, payload=p)

        timing = dict(
            host_tx_us=start,
            host_rx_us=finish,
            host_rx_end_us=rx_end,
            spi_rtt_ms=(finish - start) / 1000.0,
            first_transfer_ms=(rx_end - start) / 1000.0,
        )
        return ans, timing


def test_clock_mapper_uses_xfer1_bound_to_stay_under_220us():
    tr = FakeLzc2Transport(first_us=280.0, total_us=710.0)
    c = LiveCoordinator(tr, clock=lambda: tr.host_us)
    c.connect(reports=False)
    for b in IDS:
        est = c.clocks[b]
        assert est.uncertainty(tr.host_us) < 160.0
        assert abs(est.offset_us - tr.offset_us[b]) < 160.0


def test_lzc2_bridge_telemetry_and_debug_can_routing():
    tr = FakeLzc2Transport()
    bridge = Lzc2Bridge(poll_hz=20.0, transport_factory=lambda: tr)
    bridge._open_link()
    snap = bridge.poll_once()
    assert snap["debug_can_supported"] is True
    assert snap["stale"] is False
    assert len(snap["motors"]) == 12
    assert snap["motors"]["0x23"]["online"] is True
    assert snap["motors"]["0x33"]["online"] is True

    one = bridge.legacy_motor_dict(0x23)
    assert one["can_id"] == 0x23 and one["online"] is True

    rpcs = bridge.send_can_frames([
        (0x11, *encode_enable(0x11)),
        (0x23, *encode_enable(0x23)),
        (0x33, *encode_stop(0x33, clear_error=True)),
    ])
    assert rpcs == 2  # Board A batch of 2 + Board B batch of 1
    assert [(b, p, ext & 0xFF, (ext >> 24) & 0x1F) for b, p, ext, _ in tr.debug_can_frames] == [
        (0xA1, 1, 0x11, 3),
        (0xA1, 2, 0x23, 3),
        (0xB1, 1, 0x33, 4),
    ]
    assert tr.debug_can_frames[2][3][0] == 1

    tr.debug_can_frames.clear()
    rpcs = bridge.send_can_frames([
        (m, *encode_motion_control(m, torque=0.0, position=0.1, speed=0.0, kp=20.0, kd=2.0))
        for m in MOTOR_IDS
    ])
    assert rpcs == 4  # 6 motors per board / 3 per RPC = 2 RPCs per board
    assert len(tr.debug_can_frames) == 12


def test_lzc2_bridge_rejects_debug_can_on_old_firmware():
    tr = FakeLzc2Transport(caps=LIVE_CAPS)  # missing LIVE_CAP_DEBUG_CAN (0x80)
    bridge = Lzc2Bridge(poll_hz=20.0, transport_factory=lambda: tr)
    bridge._open_link()
    snap = bridge.poll_once()
    assert snap["debug_can_supported"] is False
    with pytest.raises(RuntimeError, match="DEBUG_CAN"):
        bridge.send_can_frames([(0x11, *encode_enable(0x11))])


def test_fastapi_web_app_if_installed(monkeypatch):
    pytest.importorskip("fastapi")
    from closed_loop import web_app

    tr = FakeLzc2Transport()
    test_bridge = Lzc2Bridge(poll_hz=20.0, transport_factory=lambda: tr)
    test_bridge._open_link()
    test_bridge.poll_once()
    monkeypatch.setattr(web_app, "bridge", test_bridge)

    assert web_app.api_root()["debug_can_supported"] is True
    state = web_app.api_state()
    assert state["0x23"]["can_id"] == 0x23 and state["__meta__"]["communication_ok"] is True
    web_app.api_enable(web_app.MotorIdsBody(motor_ids=[0x23, 0x33]))
    assert len(tr.debug_can_frames) == 2


def test_motion_hold_refresh_stop_mode_and_reconnect(monkeypatch):
    from closed_loop import debug_bridge as module
    clock = [1.0]
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    tr = FakeLzc2Transport()
    bridge = Lzc2Bridge(transport_factory=lambda: tr)
    bridge._open_link()
    mid = 0x11
    target = (mid, *encode_motion_control(mid, torque=0, position=.1, speed=0, kp=40, kd=5))
    bridge.send_can_frames([target])
    assert not bridge._motion_hold  # no implicit enable
    bridge.send_can_frames([(mid, *encode_enable(mid)), target])
    start = len(tr.debug_can_frames)
    for _ in range(20):
        clock[0] += .02
        bridge.refresh_motion_hold()
    repeated = tr.debug_can_frames[start:]
    assert len(repeated) == 20
    assert all(((f[2] >> 24) & 31) == 1 for f in repeated)
    assert all(f[2:] == target[1:] for f in repeated)
    bridge.send_can_frames([(mid, *encode_stop(mid))])
    start = len(tr.debug_can_frames)
    bridge.refresh_motion_hold()
    assert len(tr.debug_can_frames) == start
    bridge.send_can_frames([(mid, *encode_enable(mid)), target])
    bridge.send_can_frames([(mid, *encode_set_param_u8(mid, IDX_RUN_MODE, 1))])
    assert not bridge._motion_hold
    bridge.send_can_frames([(mid, *encode_enable(mid)), target])
    bridge._open_link()
    assert not bridge._motion_hold and not bridge._enabled


def test_motion_hold_does_not_revive_after_watchdog_gap(monkeypatch):
    from closed_loop import debug_bridge as module
    clock = [1.0]
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    tr = FakeLzc2Transport()
    bridge = Lzc2Bridge(transport_factory=lambda: tr)
    bridge._open_link()
    mid = 0x11
    bridge.send_can_frames([(mid, *encode_enable(mid)),
        (mid, *encode_motion_control(mid, torque=0, position=0, speed=0, kp=40, kd=5))])
    start = len(tr.debug_can_frames)
    clock[0] += .1
    bridge.refresh_motion_hold()
    assert len(tr.debug_can_frames) == start
    assert not bridge._motion_hold and not bridge._enabled


def test_failed_stop_cancels_hold():
    tr = FakeLzc2Transport()
    bridge = Lzc2Bridge(transport_factory=lambda: tr)
    bridge._open_link()
    mid = 0x11
    bridge.send_can_frames([(mid, *encode_enable(mid)),
        (mid, *encode_motion_control(mid, torque=0, position=0, speed=0, kp=40, kd=5))])
    def fail(*args, **kwargs):
        raise TimeoutError('lost SPI response')
    tr.rpc = fail
    with pytest.raises(TimeoutError):
        bridge.send_can_frames([(mid, *encode_stop(mid))])
    assert not bridge._motion_hold and not bridge._enabled


def test_new_firmware_disable_timeout_readback_before_enable_and_heartbeat():
    tr = FakeLzc2Transport(caps=LIVE_CAPS | LIVE_CAP_DEBUG_CAN | 0x100)
    bridge = Lzc2Bridge(transport_factory=lambda: tr)
    bridge._open_link()
    bridge.send_can_frames([(0x11, *encode_enable(0x11))])
    cmds = [((f[2] >> 24) & 31, int.from_bytes(f[3][:2], 'little')) for f in tr.debug_can_frames]
    assert cmds == [(0x12, 0x7028), (0x11, 0x7028), (3, 0)]
    assert bridge.poll_once()['boards']['A']['hold_mask'] == 0
    bridge.refresh_motion_hold()
    bridge.fault_hold()
    assert not bridge._enabled
    assert all((f[2] >> 24) & 31 != 4 for f in tr.debug_can_frames)
