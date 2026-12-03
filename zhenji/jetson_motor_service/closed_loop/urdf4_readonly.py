# Copyright (c) 2026-2027 zh
"""通过 LZC2 v2 LIVE 独占链路读取双板及电机反馈，独立检查 IMU 收包。"""

import math
from pathlib import Path
import struct
import time

from .hardware import SpiProcess
from .live_protocol import (
    DIAG, HOLD_DIAG, LIVE_CAPS, LIVE_CAP_DEBUG_CAN, LIVE_CAP_FAULT_HOLD, MOTOR,
    decode_diag, decode_motor, decode_status, frame,
)
from .monitor import motor_view
from .protocol import IDS, Op, State


EXPECTED_CAPABILITIES = LIVE_CAPS | LIVE_CAP_DEBUG_CAN | LIVE_CAP_FAULT_HOLD
READ_OPS = frozenset((Op.HELLO, Op.STATUS, MOTOR, DIAG, HOLD_DIAG))


class _PassiveLink:
    def __init__(self, transport):
        self.transport = transport
        self.sequence = 0
        self.boot = {}

    def request(self, board, operation, part=0):
        if operation not in READ_OPS:
            raise PermissionError('Operation is outside the passive LZC2 allowlist')
        self.sequence = (self.sequence + 1) & 0xffffffff
        return frame(operation, board, seq=self.sequence, part=part)

    def query(self, board, operation):
        reply, _ = self.transport.rpc(self.request(board, operation))
        if reply.session:
            raise RuntimeError(f'Board {board:#x} has an open LZC2 session')
        return reply

    def status(self, board, operation):
        status = decode_status(self.query(board, operation))
        if status['capabilities'] != EXPECTED_CAPABILITIES:
            raise RuntimeError(f'Board {board:#x} capabilities {status["capabilities"]:#06x}; expected 0x01fe')
        if not status['boot'] or status['state'] != State.DISARMED or status['fault']:
            raise RuntimeError(f'Board {board:#x} is not healthy and DISARMED: {status}')
        if operation == Op.HELLO:
            self.boot[board] = status['boot']
        elif status['boot'] != self.boot[board]:
            raise RuntimeError(f'Board {board:#x} rebooted during passive sampling')
        status['boot'] = str(status['boot'])
        status['state'] = status['state'].name
        return status

    def motors(self, board):
        ids = IDS[board]
        replies = self.transport.rpc_many([self.request(board, MOTOR, slot) for slot in range(len(ids))])
        motors = {}
        for slot, (motor, (reply, _)) in enumerate(zip(ids, replies)):
            data = decode_motor(reply)
            if reply.session or reply.part != slot or reply.parts != len(ids) or data['id'] != motor:
                raise RuntimeError(f'Board {board:#x} motor telemetry slot mismatch: {slot}')
            motors[f'0x{motor:02X}'] = motor_view(data, reply.deadline_us)
        return motors

    def diagnostics(self, board):
        diag = decode_diag(self.query(board, DIAG))
        if diag['armed_mask']:
            raise RuntimeError(f'Board {board:#x} drive or web motor mask is armed: {diag["armed_mask"]:#x}')
        return diag

    def hold_diagnostics(self, board):
        reply = self.query(board, HOLD_DIAG)
        if reply.op != (0x80 | HOLD_DIAG) or len(reply.payload) != 52:
            raise ValueError(f'Board {board:#x} did not return HOLD diagnostics')
        hold, unavailable, failures, stamp = struct.unpack_from('<HHII', reply.payload)
        return dict(hold_mask=hold, hold_unavailable_mask=unavailable,
                    hold_enqueue_failures=failures, hold_attempt_mcu_us=stamp)


def _collect_read_only(transport, samples):
    """统计缓存读取与不同的有效电机报告，保留经双板复核的末次快照。"""
    link = _PassiveLink(transport)
    for board in IDS:
        link.status(board, Op.HELLO)
    for board in IDS:
        link.diagnostics(board)
    valid_reads = {f'0x{motor:02X}': 0 for motors in IDS.values() for motor in motors}
    distinct_reports = valid_reads.copy()
    last_reports = dict.fromkeys(valid_reads)
    for _ in range(samples):
        for board in IDS:
            link.status(board, Op.STATUS)
        boards = {}
        motors = {}
        for board in IDS:
            motors.update(link.motors(board))
            boards[f'0x{board:02X}'] = dict(diagnostics=link.diagnostics(board),
                                           hold=link.hold_diagnostics(board))
        # 两板都采完后才确认整轮有效，检测采样期间出现的重启或锁存故障。
        for board in IDS:
            boards[f'0x{board:02X}']['status'] = link.status(board, Op.STATUS)
        for motor, snapshot in motors.items():
            if snapshot['online']:
                # 同一启动标识内，固件只在收到电机报告时同时更新计数和时间戳。
                report = (snapshot['count'], snapshot['stamp_us'])
                valid_reads[motor] += 1
                distinct_reports[motor] += report != last_reports[motor]
                last_reports[motor] = report
    return dict(protocol='LZC2 v2 LIVE', mode='read_only', samples=samples,
                clock_synchronized_by_reader=False, motor_stamp_clock='mcu_local',
                boards=boards, motors=motors, valid_reads_by_motor=valid_reads,
                distinct_valid_reports_by_motor=distinct_reports,
                feedback_ready=all(count == samples for count in valid_reads.values()))


def _passive_imu(port):
    if not Path(port).is_char_device():
        return dict(device=port, ready=False, reason='Serial device unavailable')

    # 基类仅监听现有 RAW/QUAT 报告，避免使用会写入采样频率的派生接口。
    from mydog_policy.rs01_timestamped_imu import FrameStampedImu

    device = FrameStampedImu(port=port)
    try:
        device.start()
        expiry = time.monotonic() + 3.
        while time.monotonic() < expiry:
            frames = device.get_frame_history()
            if frames['gyro'] and frames['quat']:
                gyro_stamp, gyro = frames['gyro'][-1]
                quat_stamp, quat = frames['quat'][-1]
                if (time.monotonic() - min(gyro_stamp, quat_stamp) <= .080
                        and abs(gyro_stamp - quat_stamp) <= .060
                        and len(gyro) == 3 and len(quat) == 4
                        and all(math.isfinite(value) for value in (*gyro, *quat))
                        and math.hypot(*quat) > 1.e-8):
                    return dict(device=port, ready=True, time_source='host_receive_monotonic',
                                acquisition_sync_verified=False, gyro_rad_s=list(map(float, gyro)),
                                quat_wxyz=list(map(float, quat)),
                                gyro_rx_s=gyro_stamp, quat_rx_s=quat_stamp)
            time.sleep(.01)
        return dict(device=port, ready=False, reason='No fresh finite RAW/QUAT frames')
    finally:
        device.stop()


def read_only(*, speed_hz: int, gap_us: int, samples: int, imu_device: str) -> dict:
    """完成独占的双板只读采样，再单独检查 IMU 数据是否到达。"""
    if samples < 1:
        raise ValueError('Read-only sample count must be positive')
    with SpiProcess(speed_hz=speed_hz, gap_us=gap_us) as transport:
        snapshot = _collect_read_only(transport, samples)
    snapshot['imu'] = _passive_imu(imu_device)
    return snapshot
