# Copyright (c) 2026-2027 zh
"""用本地假传输校验 URDF4 只读查询、能力位与反馈边界。"""

from dataclasses import replace
from pathlib import Path
import struct
import sys
import time
from types import ModuleType

import pytest

from closed_loop.live_protocol import ARM, DIAG, ESTOP, FAULT_HOLD, HOLD_DIAG, MOTOR, REPORTS, SYNC
from closed_loop.protocol import IDS, Op, State
from closed_loop.urdf4_readonly import _PassiveLink, _collect_read_only, read_only


class PassiveTransport:
    def __init__(self):
        self.requests = []
        self.statuses = {board: dict(boot=100 + board, capabilities=510, state=State.DISARMED,
                                     fault=0, session=0) for board in IDS}
        self.motor_payloads = {}
        self.armed = {board: 0 for board in IDS}
        self.reboot_on_status = False
        self.status_after_hold = {board: {} for board in IDS}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def rpc(self, request):
        self.requests.append(request)
        board, op = request.board, request.op
        reply = replace(request, op=op | 0x80, apply_us=11, deadline_us=20_000)
        if op in (Op.HELLO, Op.STATUS):
            status = self.statuses[board]
            boot = status['boot'] + int(self.reboot_on_status and op == Op.STATUS)
            payload = struct.pack('<QBBH8IHHI', boot, status['state'], status['fault'],
                                  status['capabilities'], *([0] * 11))
            reply = replace(reply, op=0x86, session=status['session'], payload=payload)
        elif op == DIAG:
            payload = struct.pack('<8IHH4I', *([0] * 8), self.armed[board], *([0] * 5))
            reply = replace(reply, payload=payload)
        elif op == HOLD_DIAG:
            reply = replace(reply, payload=bytes(52))
            self.statuses[board].update(self.status_after_hold[board])
        else:
            assert op == MOTOR
            motor = IDS[board][request.part]
            valid, count, stamp, q, dq = self.motor_payloads.get(motor, (1, 5, 2**32 - 10_000, .2, .3))
            payload = struct.pack('<BBBBIIffffIIIIIHH', motor, valid, 0, 0, count,
                                  stamp, q, dq, .4, 25., *([0] * 7))
            reply = replace(reply, parts=6, payload=payload)
        return reply, {}

    def rpc_many(self, requests):
        return [self.rpc(request) for request in requests]


def test_passive_reader_only_queries_and_uses_mcu_age_across_wrap(monkeypatch, tmp_path):
    transport = PassiveTransport()
    transport.motor_payloads[0x11] = (0, 0, 0, 0., 0.)
    transport.motor_payloads[0x12] = (0, 6, 2**32 - 50_000, .2, .3)
    transport.motor_payloads[0x13] = (1, 6, 17_000, float('nan'), .2)
    monkeypatch.setattr('closed_loop.urdf4_readonly.SpiProcess', lambda **_: transport)
    report = read_only(speed_hz=10_000_000, gap_us=80, samples=2, imu_device=str(tmp_path/'myimu'))
    assert report['samples'] == 2 and not report['feedback_ready']
    assert report['clock_synchronized_by_reader'] is False
    assert set(report['boards']) == {'0xA1', '0xB1'}
    assert len(report['motors']) == 12
    assert report['motors']['0x11']['q'] is None and not report['motors']['0x11']['received']
    assert report['motors']['0x12']['feedback_age_ms'] == 70 and not report['motors']['0x12']['online']
    assert report['motors']['0x13']['q'] is None and not report['motors']['0x13']['finite']
    assert report['motors']['0x23']['feedback_age_ms'] == 30
    assert report['valid_reads_by_motor']['0x23'] == 2
    assert report['distinct_valid_reports_by_motor']['0x23'] == 1
    assert report['valid_reads_by_motor']['0x11'] == report['distinct_valid_reports_by_motor']['0x11'] == 0
    assert report['imu']['ready'] is False
    assert {entry.op for entry in transport.requests} == {Op.HELLO, Op.STATUS, DIAG, MOTOR, HOLD_DIAG}
    assert all(entry.flags == 2 and not entry.session and not entry.payload for entry in transport.requests)
    assert [entry.seq for entry in transport.requests] == list(range(1, len(transport.requests) + 1))
    for board in IDS:
        summary = report['boards'][f'0x{board:02X}']['status']
        last_status = next(entry for entry in reversed(transport.requests) if entry.board == board and entry.op == Op.STATUS)
        last_data = max(entry.seq for entry in transport.requests if entry.op in (MOTOR, DIAG, HOLD_DIAG))
        assert summary['request_seq'] == last_status.seq and last_status.seq > last_data


@pytest.mark.parametrize('op', [Op.OPEN, Op.PREPARE, Op.COMMIT, Op.DISARM, ARM, ESTOP, FAULT_HOLD, REPORTS, SYNC])
def test_write_and_sync_operations_are_rejected_before_transport(op):
    transport = PassiveTransport()
    link = _PassiveLink(transport)
    with pytest.raises(PermissionError, match='passive LZC2 allowlist'):
        link.request(0xa1, op)
    assert not transport.requests


@pytest.mark.parametrize(('status', 'reason'), [({'capabilities': 254}, 'capabilities'),
                                              ({'boot': 0}, 'DISARMED'),
                                              ({'state': State.ACTIVE}, 'DISARMED'),
                                              ({'fault': 12}, 'DISARMED'),
                                              ({'session': 7}, 'open LZC2 session')])
def test_board_identity_and_safe_state_gate_motor_poll(status, reason):
    transport = PassiveTransport()
    transport.statuses[0xb1].update(status)
    with pytest.raises(RuntimeError, match=reason):
        _collect_read_only(transport, 1)
    assert all(entry.op == Op.HELLO for entry in transport.requests)


def test_web_enabled_motor_and_reboot_are_reported_without_recovery():
    transport = PassiveTransport()
    transport.armed[0xb1] = 1
    with pytest.raises(RuntimeError, match='web motor mask is armed'):
        _collect_read_only(transport, 1)
    assert all(entry.op in (Op.HELLO, DIAG) for entry in transport.requests)

    transport = PassiveTransport()
    transport.reboot_on_status = True
    with pytest.raises(RuntimeError, match='rebooted'):
        _collect_read_only(transport, 1)
    assert all(entry.op in (Op.HELLO, Op.STATUS, DIAG) for entry in transport.requests)


@pytest.mark.parametrize(('status', 'reason'), [({'boot': 999}, 'rebooted'),
                                              ({'fault': 12, 'state': State.FAULT}, 'DISARMED'),
                                              ({'session': 7}, 'open LZC2 session')])
def test_revalidates_both_boards_after_last_motor_and_diagnostic_reply(status, reason):
    transport = PassiveTransport()
    transport.status_after_hold[0xa1] = status
    with pytest.raises(RuntimeError, match=reason):
        _collect_read_only(transport, 1)
    assert {request.op for request in transport.requests} == {Op.HELLO, Op.STATUS, MOTOR, DIAG, HOLD_DIAG}
    assert transport.requests[-2].op == HOLD_DIAG and transport.requests[-2].board == 0xb1
    assert transport.requests[-1].op == Op.STATUS and transport.requests[-1].board == 0xa1


def test_invalid_sample_count_fails_without_acquiring_spi(monkeypatch):
    monkeypatch.setattr('closed_loop.urdf4_readonly.SpiProcess', lambda **_: pytest.fail('SPI acquired'))
    with pytest.raises(ValueError, match='sample count must be positive'):
        read_only(speed_hz=10_000_000, gap_us=80, samples=0, imu_device='/dev/myimu')


def test_passive_imu_reports_receive_timestamp_and_closes_reader(monkeypatch):
    events = []

    class FakeImu:
        def __init__(self, port):
            events.append(port)

        def start(self):
            events.append('start')

        def get_frame_history(self):
            stamp = time.monotonic()
            return dict(gyro=[(stamp, (.1, .0, .2))], quat=[(stamp, (1., .0, .0, .0))])

        def stop(self):
            events.append('stop')

    imu_module = ModuleType('mydog_policy.rs01_timestamped_imu')
    imu_module.FrameStampedImu = FakeImu
    monkeypatch.setitem(sys.modules, imu_module.__name__, imu_module)
    monkeypatch.setattr(Path, 'is_char_device', lambda _: True)
    monkeypatch.setattr('closed_loop.urdf4_readonly.SpiProcess', lambda **_: PassiveTransport())
    result = read_only(speed_hz=10_000_000, gap_us=80, samples=1, imu_device='/dev/myimu')['imu']
    assert events == ['/dev/myimu', 'start', 'stop']
    assert result['ready'] and not result['acquisition_sync_verified']
    assert result['time_source'] == 'host_receive_monotonic'
    assert result['gyro_rad_s'] == [.1, 0., .2] and result['quat_wxyz'] == [1., 0., 0., 0.]
