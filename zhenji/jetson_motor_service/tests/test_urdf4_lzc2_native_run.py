# Copyright (c) 2026-2027 zh
"""用原固件 C 核心验证双板 LIVE 连续事务和微秒计数回绕。"""

import ctypes as C
from dataclasses import replace
import struct

from closed_loop.live_protocol import decode_status, frame, live_prepare
from closed_loop.native import NativeBoard
from closed_loop.protocol import IDS, Op, State, motion_payload


def open_native_board(library, board_id, first_tick):
    tick_before = first_tick - 20_000
    board = NativeBoard(library, board_id, boot=board_id)
    board.lib.cl_live_mode.argtypes = [C.c_void_p]
    board.lib.cl_live_arm.argtypes = [C.c_void_p, C.c_uint16, C.POINTER(C.c_float)]
    board.lib.cl_note_tx.argtypes = [C.c_void_p, C.c_uint32, C.c_uint8]
    board.lib.cl_live_mode(board.context)
    board.health(tick_before)
    opened = frame(Op.OPEN, board_id, session=1, cycle=1, apply_us=first_tick,
                   payload=struct.pack('<Q', board.boot))
    assert board.receive(opened.pack(), tick_before) == 0
    assert board.lib.cl_live_arm(board.context, 0x3f, (C.c_float * 6)()) == 0
    return board


def tick_live(board, now):
    board._tick_entries = 0
    board.lib.cl_tick(board.context, now, board._callback, None)
    return decode_status(board.snapshot(now))


def test_native_live_dual_board_30000_ticks_across_wrap(library):
    # 使用合成 CAN 反馈和发送证据，整个测试无设备访问。
    first_tick = 2**32 - 1_000_000
    boards = {board_id: open_native_board(library, board_id, first_tick) for board_id in IDS}
    payloads = {board_id: motion_payload(board_id, [(mid, 0., .02, 0., 3., .15) for mid in ids])
                for board_id, ids in IDS.items()}
    events = {board_id: list(struct.iter_unpack('<BI8s', data)) for board_id, data in payloads.items()}
    for cycle in range(1, 30_001):
        apply = (first_tick + (cycle - 1) * 20_000) & 0xffffffff
        lead = (apply - 11_500) & 0xffffffff
        deadline = (apply - 1_000) & 0xffffffff
        for board_id, board in boards.items():
            board.health(lead)
            first, second = live_prepare(board_id, 1, cycle, cycle, apply, deadline, payloads[board_id])
            assert board.receive(first.pack(), lead) == 0
            assert board.receive(second.pack(), lead) == 0
            commit = replace(first, op=Op.COMMIT, part=0, parts=0, payload=b'')
            assert board.receive(commit.pack(), lead) == 0
            tick_live(board, (apply - 1) & 0xffffffff)
            assert not board.queued
        for board_id, board in boards.items():
            executed = tick_live(board, apply)
            assert executed['state'] == State.ACTIVE and executed['fault'] == 0
            assert executed['dispatched'] == cycle and executed['enqueue_mask'] == 0x3f and executed['tx_mask'] == 0
            assert board.queued == events[board_id]
            for slot in range(6):
                board.lib.cl_note_tx(board.context, cycle, slot)
            confirmed = decode_status(board.snapshot(apply))
            assert confirmed['dispatched'] == cycle and confirmed['tx_mask'] == 0x3f
            board.queued.clear()
    assert apply < first_tick
