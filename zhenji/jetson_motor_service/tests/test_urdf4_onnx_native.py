# Copyright (c) 2026-2027 zh
"""用虚拟时钟串联 ONNX 策略、实机映射、双板事务和原生 C 固件核心。"""

import ctypes
from dataclasses import replace
import json
import os
from pathlib import Path
import struct

import pytest

from closed_loop.live import LiveCoordinator
from closed_loop.live_protocol import DIAG, FAULT_HOLD, MOTOR, decode_status
from closed_loop.native import NativeBoard
from closed_loop.protocol import IDS, PERIOD_US, Frame, Op, State


PACKAGE = Path(__file__).resolve().parents[2] / 'mydog_ros2_ws/src/mydog_policy'
MODELS = PACKAGE / 'resource/urdf4_lzc2'
MOTORS = tuple(motor for motors in IDS.values() for motor in motors)
WRAP = 2**32
QUANTUM_RAD = 25.14 / 65535


class NativeLiveLink:
    """编解码及事务经真实固件核心，适配器遥测和 TX 事件由测试注入。"""

    def __init__(self, library, initial_q):
        self.first_tick = WRAP - 10_000
        self.time_us = self.first_tick - 60_000
        self.offset = {0xa1: 37, 0xb1: 193}
        self.boards = {board: NativeBoard(library, board, board + 100) for board in IDS}
        self.feedback = dict(initial_q)
        self.feedback_us = self.time_us
        self.action_seq = 0
        self.hold_requests = []
        for native in self.boards.values():
            native.lib.cl_live_mode.argtypes = [ctypes.c_void_p]
            native.lib.cl_live_mode.restype = None
            native.lib.cl_live_arm.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.POINTER(ctypes.c_float)]
            native.lib.cl_note_tx.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint8]
            native.lib.cl_note_tx.restype = None
            native.lib.cl_fault.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
            native.lib.cl_fault.restype = None
            native.lib.cl_live_mode(native.context)

    def now(self):
        return self.time_us

    def board_us(self, board, host_us):
        return (host_us + self.offset[board]) % WRAP

    def _snapshot(self, request, native, tx):
        status = native.snapshot(tx)
        if request.op == DIAG:
            fields = (0, 0, 0, self.board_us(request.board, self.feedback_us), 0, 0, 0, 0,
                      63, 0, 10, 4, 1, 0)
            return replace(status, op=0x80 | DIAG, payload=struct.pack('<8IHH4I', *fields))
        if request.op == MOTOR:
            motor = IDS[request.board][request.part]
            board_stamp = self.board_us(request.board, self.feedback_us)
            data = struct.pack('<BBBBIIffffIIIIIHH', motor, 1, 0, 2, self.action_seq+1, board_stamp,
                               self.feedback[motor], 0., 0., 28., board_stamp, board_stamp,
                               self.action_seq, 0, 0, 0, 1)
            return replace(status, op=0x80 | MOTOR, part=request.part, parts=6, payload=data)
        payload = bytearray(status.payload)
        struct.pack_into('<H', payload, 10, 0x01fe)
        return replace(status, payload=bytes(payload))

    def rpc(self, request, *, sync_offset=None):
        assert sync_offset is None
        native = self.boards[request.board]
        host_start = self.time_us
        rx = self.board_us(request.board, host_start + 10)
        tx = self.board_us(request.board, host_start + 14)
        if request.op == FAULT_HOLD:
            native.lib.cl_fault(native.context, 11)
            self.hold_requests.append(request.board)
        elif request.op not in (DIAG, MOTOR):
            assert native.receive(request.pack(), rx) == 0
        reply = replace(self._snapshot(request, native, tx), seq=request.seq, apply_us=rx, deadline_us=tx)
        self.time_us += 24
        return Frame.unpack(reply.pack()), dict(host_tx_us=host_start, host_rx_us=self.time_us,
                                                spi_rtt_ms=.024, first_transfer_ms=.014)

    def rpc_many(self, requests):
        return [self.rpc(request) for request in requests]

    def open_and_arm_native(self, coordinator):
        for board in IDS:
            for _ in range(4):
                coordinator._rpc(Op.HELLO, board, session=0)
        coordinator.refresh_clocks()
        for board, native in self.boards.items():
            tick = coordinator.clocks[board].board_time(self.first_tick)
            coordinator._rpc(Op.OPEN, board, session=coordinator.session, cycle=1, apply_us=tick,
                             payload=struct.pack('<Q', native.boot))
            native.health(self.board_us(board, self.feedback_us))
            centers = (ctypes.c_float*6)(*(self.feedback[motor] for motor in IDS[board]))
            assert native.lib.cl_live_arm(native.context, 63, centers) == 0
            coordinator.board_epochs[board] = tick
            coordinator.masks[board] = 63

    def dispatch(self, seq, apply_us, targets, kp, kd, *, missing_tx=None):
        # 先检查 COMMIT 保持等待，只有到排程 tick 才允许调用 CAN 入队。
        ticks = {}
        max_error = 0.
        for board, native in self.boards.items():
            local_tick = self.board_us(board, apply_us)
            ticks[board] = local_tick
            before = (local_tick-1) % WRAP
            assert decode_status(native.snapshot(before))['committed'] == seq
            native.queued.clear()
            native._tick_entries = 0
            native.lib.cl_tick(native.context, before, native._callback, None)
            assert not native.queued
            native.lib.cl_tick(native.context, local_tick, native._callback, None)
            status = decode_status(native.snapshot(local_tick))
            assert (status['dispatched'], status['enqueue_mask'], status['tx_mask']) == (seq, 63, 0)
            assert status['missed'] == 0 and len(native.queued) == 6
            for slot, ((port, can_id, payload), motor) in enumerate(zip(native.queued, IDS[board])):
                assert port == slot//3+1 and can_id & 255 == motor and can_id >> 24 == 1
                position, speed, proportional, damping = struct.unpack('>HHHH', payload)
                assert ((can_id >> 8) & 0xffff, speed) == (32767, 32767)
                assert (proportional, damping) == (int(kp*65535/500), int(kd*65535/5))
                # 虚拟电机采用理想位置回送，只核验数据通路与量化。
                self.feedback[motor] = -12.57 + position * QUANTUM_RAD
                max_error = max(max_error, abs(self.feedback[motor]-targets[motor]))
                if motor != missing_tx:
                    native.lib.cl_note_tx(native.context, seq, slot)
            expected_tx = 63 if missing_tx not in IDS[board] else 63 ^ (1 << IDS[board].index(missing_tx))
            assert decode_status(native.snapshot(local_tick))['tx_mask'] == expected_tx
            native.health(local_tick)
        self.feedback_us = apply_us
        self.action_seq = seq
        self.time_us = apply_us + (2_400 if seq == 1 else 700)
        return ticks, max_error


class FixedImu:
    def at(self, reference_us, _now_us):
        return dict(reference_us=reference_us, values=dict(gyro=(0., 0., 0.), quat=(1., 0., 0., 0.)))


def synthetic_profile(tmp_path, policy, motion_profile):
    calibration = json.loads((MODELS / 'motion_profile.example.json').read_text())
    calibration.update(calibration_reference='synthetic native integration fixture', kp=40, kd=1,
                       torque_limit_nm=14, temperature_limit_c=60, command_timeout_ms=200)
    calibration['policy'].update(imu_mount_rpy_deg=[0.]*3, imu_gyro_bias_rad_s=[0.]*3,
                                 state_source='topic', command_timeout_action='fault',
                                 stand_up={'enabled': False},
                                 command_min=[-.3, -.2, -.6], command_max=[.5, .2, .6], max_tilt_rad=.3,
                                 start_tolerance_rad=.12, state_skew_ms=10., state_topic='/fixture/test_state')
    # 打乱策略关节到通信槽的顺序，并交替符号和零位，以检验真实映射代码。
    for index, (joint, motor) in enumerate(zip(policy.contract['joint_order'], reversed(MOTORS))):
        calibration['motors'][f'0x{motor:02X}'].update(joint=joint, sign=(-1)**index, zero_rad=index*.013,
                                                     minimum_rad=-3., maximum_rad=3., max_speed_rad_s=10.,
                                                     max_tracking_error_rad=.5)
    path = tmp_path/'synthetic_mapping.json'
    path.write_text(json.dumps(calibration), encoding='utf-8')
    return motion_profile(path, 'policy', policy.contract)


def publish_state(inputs, observation):
    # 估计器信号是固定离线样本，不用目标速度冒充真机估计。
    stamp_us = observation['reference_ns'] // 1000
    inputs.state_received([stamp_us, 0., 0., 0., 0., 0., 1., 0., 0., 0.,
                           *([1.]*4), *([0.]*8), *([25.]*4)])


def test_onnx_policy_native_full_motor_transactions_across_wrap(library, tmp_path, monkeypatch):
    pytest.importorskip('onnxruntime')
    np = pytest.importorskip('numpy')
    torch = pytest.importorskip('torch')
    torch.set_num_threads(1)
    monkeypatch.syspath_prepend(str(PACKAGE))
    from mydog_policy import urdf4_lzc2_control as controls
    from mydog_policy.urdf4_lzc2_motion_config import MotionProfile
    from mydog_policy.urdf4_lzc2_onnx import OnnxPolicy

    policy = OnnxPolicy(MODELS/'student.onnx', MODELS/'model_contract.json')
    assert policy.session.get_providers() == ['CPUExecutionProvider']
    profile = synthetic_profile(tmp_path, policy, MotionProfile)
    assert profile.motor_ids == tuple(reversed(MOTORS))
    np.testing.assert_array_equal(profile.sign, np.array([1., -1.] * 6))
    inputs = controls.MotionInputs()
    control = controls.PolicyControl(profile, inputs, policy)
    initial = dict(zip(profile.motor_ids, profile.zero+profile.sign*control.motion.default))
    link = NativeLiveLink(library, initial)
    monkeypatch.setattr(controls, 'monotonic_ns', lambda: link.now()*1000)
    coordinator = LiveCoordinator(link, clock=link.now)
    link.open_and_arm_native(coordinator)
    coordinator.refresh_clocks()
    coordinator.sample()
    imu = FixedImu()
    observed = coordinator.observation(imu)
    inputs.command_received((0., 0., 0.))
    publish_state(inputs, observed)
    control.prime(observed, coordinator.latest)
    actual_infer = policy.infer
    inference_count = 0

    def count_inference(public):
        nonlocal inference_count
        action = actual_infer(public)
        inference_count += 1
        return action

    monkeypatch.setattr(policy, 'infer', count_inference)

    commands = ((0., 0., 0.), (.18, 0., 0.), (-.15, 0., 0.), (0., .1, 0.), (0., -.1, 0.),
                (0., 0., .4), (0., 0., -.4), (0., 0., 0.))
    minimum_cycles = len(commands)*24
    active_cycles = (int(os.environ['URDF4_ONNX_NATIVE_CYCLES']) if 'URDF4_ONNX_NATIVE_CYCLES' in os.environ
                     else minimum_cycles)
    assert active_cycles >= minimum_cycles, 'Native ONNX soak requires at least the complete 192-cycle sequence'
    previous_ticks = None
    crossed = set()
    max_wire_error = 0.
    min_positions = np.full(12, np.inf)
    max_positions = np.full(12, -np.inf)
    for cycle in range(1, active_cycles+2):
        apply_us = link.first_tick + (cycle-1)*PERIOD_US
        link.time_us = apply_us - 11_500
        coordinator.refresh_clocks()
        inputs.command_received(commands[((cycle-1)//24) % len(commands)])
        targets = control.propose(coordinator.observation(imu), coordinator.latest)
        assert set(targets) == set(MOTORS)
        mapped = profile.zero + profile.sign*control.pending[0]
        np.testing.assert_array_equal([targets[m] for m in profile.motor_ids], mapped.astype(float))
        previous = control.previous_action.copy()
        seq = coordinator.submit(targets, cycle=cycle, apply_us=apply_us, deadline_us=apply_us-1_000,
                                 kp=profile.kp, kd=profile.kd)
        assert seq == cycle and coordinator.pending == seq and coordinator.uncertain
        ticks, quantization_error = link.dispatch(seq, apply_us, targets, profile.kp, profile.kd,
                                                   missing_tx=0x43 if cycle > active_cycles else None)
        max_wire_error = max(max_wire_error, quantization_error)
        if previous_ticks is not None:
            crossed.update(board for board, tick in ticks.items() if tick < previous_ticks[board])
        previous_ticks = ticks
        if cycle > active_cycles:
            previous_joints = control.motion.joint_target.copy()
            previous_rates = control.motion.joint_rate.copy()
            with pytest.raises(RuntimeError, match='dual dispatch/TX evidence incomplete'):
                coordinator.confirm()
            np.testing.assert_array_equal(control.previous_action, previous)
            np.testing.assert_array_equal(control.motion.joint_target, previous_joints)
            np.testing.assert_array_equal(control.motion.joint_rate, previous_rates)
            assert coordinator.confirmed_seq == active_cycles and coordinator.pending == seq and coordinator.uncertain
            assert link.hold_requests == list(IDS)
            break
        coordinator.confirm()
        latest = coordinator.sample()
        assert all(latest[motor]['action_seq'] == seq for motor in MOTORS)
        np.testing.assert_array_equal(control.previous_action, previous)
        control.confirm()
        np.testing.assert_array_equal(control.previous_action, control.pending[2])
        positions = [link.feedback[motor] for motor in MOTORS]
        np.minimum(min_positions, positions, out=min_positions)
        np.maximum(max_positions, positions, out=max_positions)
        publish_state(inputs, coordinator.observation(imu))

    assert crossed == set(IDS) and max_wire_error <= QUANTUM_RAD + 1.e-9
    assert np.all(max_positions-min_positions > QUANTUM_RAD)
    assert inference_count == active_cycles+1
    assert all(coordinator.statuses[board]['state'] == State.FAULT for board in IDS)
    print(f'Native LIVE ONNX integration: {active_cycles} x 12 confirmed CAN targets, both clocks crossed wrap, '
          f'max wire position error={max_wire_error:.9f} rad, missing B TX rejected.')
