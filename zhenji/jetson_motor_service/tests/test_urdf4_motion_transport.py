# Copyright (c) 2026-2027 zh
"""用独立工作进程和模拟 SPI 验证中断后的有界保护发送。"""

from io import BytesIO
import multiprocessing as mp
import os
from queue import Empty
import signal
import sys
import time
from types import SimpleNamespace

import pytest

from closed_loop import hardware
from closed_loop.live_protocol import DIAG, ESTOP, FAULT_HOLD, SYNC, frame
from closed_loop.protocol import IDS, Frame, Op


class FakeDevice:
    def __init__(self, calls, behavior):
        self.calls = calls
        self.behavior = behavior
        self.transfers = 0
        self.emergencies = 0
        self.previous = bytes(96)

    def open(self, bus, device):
        self.board = (0xa1, 0xb1)[bus]
        assert device == 0

    def xfer2(self, data):
        incoming = Frame.unpack(bytes(data))
        assert incoming.board == self.board
        self.calls.put((self.board, incoming.op, incoming.seq, incoming.session))
        self.transfers += 1
        if incoming.op in (ESTOP, FAULT_HOLD):
            self.emergencies += 1
            if (self.behavior, self.board) in (('blocking_a', 0xa1), ('blocking_b', 0xb1)):
                time.sleep(4.)
            if self.behavior == 'stale_b' and self.board == 0xb1:
                if self.emergencies == 1:
                    time.sleep(.12)
                else:
                    raise OSError('new B request write failed')
        if self.behavior == 'failing_a' and self.board == 0xa1:
            raise OSError('A ioctl failed')
        if self.behavior == 'blocking_a_normal' and self.board == 0xa1:
            time.sleep(4.)
        if self.behavior == 'slow_first_rpc' and self.board == 0xa1 and self.transfers == 1:
            time.sleep(.12)
        previous = self.previous
        self.previous = frame(0x86, self.board, seq=incoming.seq, apply_us=incoming.apply_us).pack()
        return list(previous)

    def close(self):
        pass


@pytest.fixture
def transport_factory(monkeypatch):
    context = mp.get_context('fork')
    monkeypatch.setattr(hardware, 'mp', SimpleNamespace(get_context=lambda _: context))
    monkeypatch.setattr(hardware, 'claim_devices', BytesIO)

    def start(behavior, timeout=.1):
        calls = context.Queue()
        monkeypatch.setitem(sys.modules, 'spidev', SimpleNamespace(SpiDev=lambda: FakeDevice(calls, behavior)))
        return hardware.SpiProcess(timeout=timeout), calls

    return start


def test_board_error_leaves_worker_for_independent_emergency_writes(transport_factory):
    transport, calls = transport_factory('failing_a')
    with transport:
        with pytest.raises(OSError, match='A ioctl failed'):
            transport.rpc(frame(Op.STATUS, 0xa1, seq=1))
        assert transport.failed and transport.process.is_alive()

        results = transport.emergency_request(FAULT_HOLD)
        assert results[0xa1]['attempted'] is True and results[0xa1]['write_returned'] is False
        assert 'A ioctl failed' in results[0xa1]['error']
        assert results[0xb1] == {'attempted': True, 'write_returned': True, 'error': None}
        assert [calls.get(timeout=1) for _ in range(3)] == [
            (0xa1, Op.STATUS, 1, 0), (0xa1, FAULT_HOLD, 0xf0000001, 0), (0xb1, FAULT_HOLD, 0xf0000001, 0),
        ]
        with pytest.raises(RuntimeError, match='fault latched'):
            transport.rpc(frame(Op.STATUS, 0xb1, seq=2))
        # 绕过父端正常入口也不能让已限制的子进程再次发送普通帧。
        transport.parent.send((0xb1, frame(Op.STATUS, 0xb1).pack(), None, None))
        assert transport.parent.poll(1)
        assert transport.parent.recv() == ('error', 'SPI worker restricted to emergency requests')


def test_emergency_ignores_queued_normal_reply_after_timeout(transport_factory):
    transport, calls = transport_factory('slow_first_rpc', timeout=.04)
    with transport:
        with pytest.raises(TimeoutError, match='worker deadline'):
            transport.rpc(frame(Op.STATUS, 0xa1, seq=1))
        transport.timeout = .5
        result = transport.emergency_request(ESTOP)
        assert all(value['write_returned'] for value in result.values())
        assert transport.parent.poll(1) and transport.parent.recv()[0] == 'ok'
        assert [calls.get(timeout=1) for _ in range(4)] == [
            (0xa1, Op.STATUS, 1, 0), (0xa1, Op.STATUS, 1, 0),
            (0xa1, ESTOP, 0xf0000001, 0), (0xb1, ESTOP, 0xf0000001, 0),
        ]


def test_stale_emergency_reply_does_not_confirm_later_request(transport_factory):
    transport, calls = transport_factory('stale_b', timeout=.04)
    with transport:
        first = transport.emergency_request(FAULT_HOLD)
        assert first[0xa1]['write_returned'] is True and first[0xb1]['write_returned'] is None

        transport.timeout = .5
        second = transport.emergency_request(ESTOP)
        assert second[0xa1]['write_returned'] is True and second[0xb1]['write_returned'] is False
        assert 'new B request write failed' in second[0xb1]['error']
        assert [calls.get(timeout=1) for _ in range(4)] == [
            (0xa1, FAULT_HOLD, 0xf0000001, 0), (0xb1, FAULT_HOLD, 0xf0000001, 0),
            (0xa1, ESTOP, 0xf0000002, 0), (0xb1, ESTOP, 0xf0000002, 0),
        ]


def test_stuck_ioctl_reports_unknown_board_without_worker_restart(transport_factory):
    transport, calls = transport_factory('blocking_b', timeout=.04)
    with transport:
        pid = transport.process.pid
        started = time.monotonic()
        result = transport.emergency_request(ESTOP)
        assert time.monotonic() - started < .8
        assert result[0xa1]['write_returned'] is True and result[0xb1]['attempted'] is None
        assert 'unconfirmed' in result[0xb1]['error']
        assert transport.process.pid == pid
        assert calls.get(timeout=1) == (0xa1, ESTOP, 0xf0000001, 0)
        assert calls.get(timeout=1) == (0xb1, ESTOP, 0xf0000001, 0)


@pytest.mark.parametrize('behavior', ('blocking_a', 'blocking_a_normal'))
def test_first_board_hung_reports_both_attempts_unconfirmed(transport_factory, behavior):
    transport, calls = transport_factory(behavior, timeout=.04)
    with transport:
        if behavior == 'blocking_a_normal':
            with pytest.raises(TimeoutError, match='worker deadline'):
                transport.rpc(frame(Op.STATUS, 0xa1, seq=1))
            first_call = (0xa1, Op.STATUS, 1, 0)
        else:
            first_call = (0xa1, ESTOP, 0xf0000001, 0)
        results = transport.emergency_request(ESTOP)
        assert set(results) == set(IDS)
        assert all(row['attempted'] is row['write_returned'] is None and 'unconfirmed' in row['error']
                   for row in results.values())
        assert calls.get(timeout=1) == first_call
        with pytest.raises(Empty):
            calls.get(timeout=.04)


def test_child_ignores_ctrl_c_but_can_be_terminated(transport_factory):
    transport, _ = transport_factory('normal')
    with transport:
        os.kill(transport.process.pid, signal.SIGINT)
        result = transport.emergency_request(ESTOP)
        assert set(result) == set(IDS) and all(value['write_returned'] for value in result.values())
        transport.process.terminate()
        transport.process.join(1)
        assert transport.process.exitcode == -signal.SIGTERM


def test_emergency_rejects_non_protection_requests_before_io(transport_factory):
    transport, calls = transport_factory('normal')
    with transport:
        for operation in (Op.COMMIT, float(ESTOP)):
            with pytest.raises(PermissionError, match='only ESTOP or FAULT_HOLD'):
                transport.emergency_request(operation)
        assert not transport.failed and transport.emergency_token == 0
        transport.rpc(frame(Op.STATUS, 0xa1, seq=1))
        assert calls.get(timeout=1)[1] == Op.STATUS


@pytest.mark.parametrize('batch', (False, True))
def test_keyboard_interrupt_leaves_normal_api_fault_latched(batch):
    class InterruptedPipe:
        def send(self, command):
            pass

        def poll(self, timeout):
            raise KeyboardInterrupt

    transport = hardware.SpiProcess.__new__(hardware.SpiProcess)
    transport.failed = False
    transport.parent = InterruptedPipe()
    transport.timeout = .015
    request = frame(Op.STATUS, 0xa1, seq=1)
    with pytest.raises(KeyboardInterrupt):
        if batch:
            transport.rpc_many((request,))
        else:
            transport.rpc(request)
    assert transport.failed


def test_normal_batch_pipeline_and_sync_crc_are_preserved(transport_factory):
    transport, calls = transport_factory('normal')
    with transport:
        replies = transport.rpc_many((frame(Op.STATUS, 0xa1, seq=10), frame(DIAG, 0xa1, seq=11)))
        assert [reply.seq for reply, _ in replies] == [10, 11]
        assert all(timing['host_tx_us'] <= timing['host_rx_end_us'] <= timing['host_rx_us']
                   for _, timing in replies)
        lower_us = round(time.monotonic_ns() / 1000) + 10_000
        synced, _ = transport.rpc(frame(SYNC, 0xb1, seq=12), sync_offset=10_000)
        upper_us = round(time.monotonic_ns() / 1000) + 10_000
        assert ((synced.apply_us - lower_us) & 0xffffffff) <= upper_us - lower_us
        assert [calls.get(timeout=1) for _ in range(5)] == [
            (0xa1, Op.STATUS, 10, 0), (0xa1, DIAG, 11, 0), (0xa1, Op.STATUS, 11, 0),
            (0xb1, SYNC, 12, 0), (0xb1, Op.STATUS, 12, 0),
        ]
