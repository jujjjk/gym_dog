# Copyright (c) 2026-2027 zh
"""用虚拟时间和通信协调器检查主动循环的时序、确认和停机。"""

from contextlib import nullcontext

import pytest

from closed_loop import urdf4_motion as motion
from closed_loop.live import LiveCoordinator
from closed_loop.live_protocol import DIAG, ESTOP, FAULT_HOLD, REPORTS, frame
from closed_loop.protocol import IDS, Op


class FakeClock:
    def __init__(self):
        self.time_us = 1_000_000

    def now(self):
        return self.time_us

    def sleep(self, seconds):
        self.time_us += round(seconds * 1e6)


class FakeTransport:
    def __init__(self):
        self.failed = False
        self.emergency_operations = []

    def emergency_request(self, op):
        self.emergency_operations.append(op)
        return {board: {'attempted': True, 'write_returned': True, 'error': None} for board in IDS}


class FakeCoordinator:
    def __init__(self, clock):
        self.now = clock.now
        self.calls = []
        self.latest = {}
        self.statuses = {board: {'capabilities': 0x01fe} for board in IDS}
        self.armed = False
        self.pending = None
        self.fault = None
        self.uncertain = False
        self.confirmed_seq = 0
        self.action_seq = 0
        self.submit_times = []
        self.submitted_cycles = []
        self.sync_count = 0
        self.fail_step = ''
        self.masks = {}
        self.active_motors = set()
        self.torque_limit_nm = None
        self.gains = None
        self.transport = FakeTransport()

    def _rpc(self, operation, board, **_):
        self.calls.append((operation, board))
        if operation == DIAG:
            return frame(0x80 | DIAG, board, payload=bytes(52))
        if operation == Op.STATUS:
            if self.fail_step == 'stop_reboot':
                raise RuntimeError('MCU reboot; action outcome unknown')
            return
        assert operation == REPORTS

    def connect(self, *, reports):
        assert not reports
        self.calls.append('connect')

    def refresh_clocks(self):
        pass

    def sync(self, *, skip_status):
        assert skip_status
        self.sync_count += 1

    def sample(self):
        self.calls.append('sample')
        self.latest = {i: dict(action_seq=self.confirmed_seq if i in self.active_motors else 0,
                               mode=2 if self.armed and i in self.active_motors else 0) for i in motion.MOTORS}
        if self.confirmed_seq and self.fail_step == 'motor_sequence':
            self.latest[0x43]['action_seq'] -= 1
        return self.latest

    def observation(self, imu):
        return {'sample_time': self.now(), 'imu': imu}

    def open(self):
        self.calls.append('open')

    def configure(self, masks, *, torque_limit_nm):
        assert set(masks) == set(IDS)
        self.torque_limit_nm = torque_limit_nm
        self.masks = masks
        self.active_motors = {motor for board, ids in IDS.items() for slot, motor in enumerate(ids)
                              if masks[board] & (1 << slot)}
        self.calls.append('configure')
        if self.fail_step == 'configure':
            raise RuntimeError('configuration failed after first board')

    def arm(self, *, authorized):
        assert authorized
        self.calls.append('arm')
        self.armed = True
        return self.now() + 55_000

    def submit(self, targets, *, cycle, apply_us, deadline_us, kp, kd):
        assert set(targets) == set(motion.MOTORS)
        self.gains = kp, kd
        assert deadline_us == apply_us - 1_000
        if self.now() >= deadline_us:
            raise TimeoutError('missed prepare budget')
        self.submit_times.append((self.now(), apply_us))
        self.submitted_cycles.append(cycle)
        self.calls.append('submit')
        self.action_seq += 1
        self.pending = self.action_seq
        self.uncertain = True
        if self.fail_step == 'partial_commit':
            self.protect('second board missing COMMIT')
            raise RuntimeError('second board missing COMMIT')
        if self.fail_step == 'transport':
            self.transport.failed = True
            raise RuntimeError('SPI failed during COMMIT')
        return self.action_seq

    def confirm(self):
        self.calls.append('dual_confirm')
        assert self.now() >= self.submit_times[-1][1] + (2_400 if self.pending == 1 else 700)
        self.confirmed_seq = self.pending
        self.pending = None
        self.uncertain = False

    def protect(self, reason):
        self.fault = reason
        self.calls.append('protect')

    def stop_and_verify(self):
        self.calls.append('stop')
        if self.fail_step in ('stop', 'stop_transport'):
            self.transport.failed = self.fail_step == 'stop_transport'
            raise RuntimeError('STOP feedback timed out')
        for board in IDS:
            self._rpc(Op.STATUS, board)
        self.armed = False
        return {'stopped_feedback_confirmed': True}


class FakeController:
    def __init__(self, clock, coordinator):
        self.clock = clock
        self.coordinator = coordinator
        self.primes = self.proposals = self.commits = 0
        self.wait_count = self.compute_us = 0

    def prime(self, observed, latest):
        self.primes += 1
        assert set(latest) == set(motion.MOTORS) and observed['sample_time'] == self.clock.now()
        self.coordinator.calls.append('prime')
        if self.primes <= self.wait_count:
            raise motion.InputUnavailable('waiting for calibrated command')

    def propose(self, observed, latest):
        assert set(latest) == set(motion.MOTORS) and observed['sample_time'] == self.clock.now()
        self.proposals += 1
        self.clock.time_us += self.compute_us
        self.coordinator.calls.append('propose')
        return dict.fromkeys(motion.MOTORS, .2)

    def confirm(self):
        self.commits += 1
        self.coordinator.calls.append('controller_confirm')


@pytest.fixture
def rig(monkeypatch):
    clock = FakeClock()
    coordinator = FakeCoordinator(clock)
    controller = FakeController(clock, coordinator)
    monkeypatch.setattr(motion, 'now_us', clock.now)
    monkeypatch.setattr(motion.time, 'sleep', clock.sleep)
    monkeypatch.setattr(motion, 'SpiProcess', lambda **_kwargs: nullcontext(coordinator.transport))
    monkeypatch.setattr(motion, 'LiveCoordinator', lambda *_args, **_kwargs: coordinator)
    return controller, coordinator


def run(controller, stop_requested=lambda: False, ready_timeout_s=.2, motor_ids=motion.MOTORS,
        torque_limit_nm=14, kp=40, kd=1):
    return motion.run_motion(speed_hz=10_000_000, gap_us=80, torque_limit_nm=torque_limit_nm, kp=kp, kd=kd, imu=None,
                             motor_ids=motor_ids, controller=controller, stop_requested=stop_requested,
                             ready_timeout_s=ready_timeout_s)


def test_absolute_fifty_hz_and_history_only_after_fresh_motor_confirmation(rig, capsys):
    controller, coordinator = rig
    controller.wait_count = 1
    result = run(controller, stop_requested=lambda: controller.commits == 5)
    assert controller.primes == 3 and result['confirmed_cycles'] == result['last_confirmed_seq'] == 5
    assert result['last_confirmed_tx_masks_by_board'] == {'0xA1': 63, '0xB1': 63}
    assert result['min_host_commit_ack_margin_us'] == 14_000
    assert result['stopped_feedback_confirmed'] and not result['uncertain']
    assert coordinator.torque_limit_nm == 14 and coordinator.gains == (40, 1)
    assert capsys.readouterr().out.count('LZC2 ARMED:') == 1
    assert coordinator.calls.index('prime') < coordinator.calls.index('open') < coordinator.calls.index('arm')
    for index, call in enumerate(coordinator.calls):
        if call == 'controller_confirm':
            assert coordinator.calls[index - 3:index] == ['submit', 'dual_confirm', 'sample']
    submits, deadlines = zip(*coordinator.submit_times)
    assert [end - start for start, end in zip(submits, deadlines)] == [18_000] + [15_000] * 4
    assert [b - a for a, b in zip(deadlines, deadlines[1:])] == [20_000] * 4
    assert coordinator.calls[-3:] == ['stop', (Op.STATUS, 0xa1), (Op.STATUS, 0xb1)]


@pytest.mark.parametrize(('step', 'uncertain', 'reason'), [('partial_commit', True, 'COMMIT'),
                                                           ('motor_sequence', False, 'CAN TX sequence')])
def test_network_or_telemetry_fault_never_commits_controller_or_resubmits(rig, step, uncertain, reason):
    controller, coordinator = rig
    coordinator.fail_step = step
    with pytest.raises(motion.MotionFault, match=reason) as error:
        run(controller)
    assert controller.proposals == 1 and controller.commits == 0
    assert coordinator.calls.count('protect') == 1 and 'stop' not in coordinator.calls
    assert error.value.evidence['candidate_unconfirmed'] and error.value.evidence['uncertain'] == uncertain
    assert not error.value.evidence['stopped_feedback_confirmed']


def test_operator_stop_between_submit_and_confirmation_preserves_uncertainty(rig):
    controller, coordinator = rig
    result = run(controller, stop_requested=lambda: coordinator.pending is not None)
    assert result['uncertain'] and result['candidate_unconfirmed'] and result['stopped_feedback_confirmed']
    assert controller.commits == 0 and 'dual_confirm' not in coordinator.calls
    assert coordinator.calls[-3:] == ['stop', (Op.STATUS, 0xa1), (Op.STATUS, 0xb1)]


def test_late_inference_does_not_submit_or_catch_up(rig):
    controller, coordinator = rig
    controller.compute_us = 20_000
    with pytest.raises(motion.MotionFault, match='missed prepare budget'):
        run(controller)
    assert controller.proposals == 1 and not coordinator.submit_times
    assert coordinator.calls[-1] == 'protect'


def test_startup_timeout_never_opens_or_arms(rig):
    controller, coordinator = rig
    controller.wait_count = 100
    with pytest.raises(TimeoutError, match='waiting for the first valid control input'):
        run(controller, ready_timeout_s=.012)
    assert controller.primes == 4 and controller.proposals == 0
    assert not {'open', 'arm', 'stop'}.intersection(coordinator.calls)


def test_configuration_failure_requests_explicit_stop_before_leaving(rig):
    controller, coordinator = rig
    coordinator.fail_step = 'configure'
    with pytest.raises(motion.MotionFault, match='configuration failed') as error:
        run(controller)
    assert 'arm' not in coordinator.calls and coordinator.calls[-3] == 'stop'
    assert error.value.evidence['stopped_feedback_confirmed']


@pytest.mark.parametrize('step', ('stop', 'stop_reboot'))
def test_stop_without_firmware_confirmation_is_reported_as_failure(rig, step):
    controller, coordinator = rig
    coordinator.fail_step = step
    with pytest.raises(motion.MotionFault, match='STOP UNCONFIRMED') as error:
        run(controller, stop_requested=lambda: controller.commits == 1)
    assert not error.value.evidence['stopped_feedback_confirmed']


@pytest.mark.parametrize(('step', 'op'), [('transport', FAULT_HOLD), ('stop_transport', ESTOP)])
def test_latched_link_attempts_only_one_emergency_request_and_does_not_claim_stop(rig, step, op):
    controller, coordinator = rig
    coordinator.fail_step = step
    with pytest.raises(motion.MotionFault) as error:
        run(controller, stop_requested=lambda: controller.commits == 1)
    assert coordinator.transport.emergency_operations == [op]
    assert all(state['write_returned'] for state in error.value.evidence['emergency_writes'].values())
    assert not error.value.evidence['stopped_feedback_confirmed']


def test_stop_first_board_ack_failure_does_not_hide_second_board_request_or_check(monkeypatch):
    coordinator = LiveCoordinator(None, clock=lambda: 0)
    calls = []

    def exchange(operation, board, **_kwargs):
        calls.append((operation, board))
        if operation == ESTOP and board == 0xa1:
            raise ValueError('Replay of damaged A STOP reply')
        if operation == DIAG:
            return frame(0x80 | DIAG, board, payload=bytes(52))

    monkeypatch.setattr(coordinator, '_rpc', exchange)
    result = coordinator.stop_and_verify()
    assert result['stopped_feedback_confirmed'] and 0xa1 in result['stop_request_errors']
    assert calls[:2] == [(ESTOP, 0xa1), (ESTOP, 0xb1)]
    assert (Op.STATUS, 0xb1) in calls


def test_exact_board_capabilities_required_before_feedback_report_request(rig):
    controller, coordinator = rig
    coordinator.statuses[0xb1]['capabilities'] = 254
    with pytest.raises(RuntimeError, match='expected 0x01fe'):
        run(controller)
    assert not any((REPORTS, board) in coordinator.calls for board in IDS)
    assert 'open' not in coordinator.calls


def test_one_motor_uses_one_mask_bit_and_all_board_transactions(rig):
    controller, coordinator = rig
    result = run(controller, stop_requested=lambda: controller.commits == 5, motor_ids=(0x31,),
                 torque_limit_nm=1., kp=3., kd=.15)
    assert coordinator.masks == {0xa1: 0, 0xb1: 1}
    assert coordinator.torque_limit_nm == 1. and coordinator.gains == (3., .15)
    assert result['motor_ids'] == (0x31,) and result['confirmed_cycles'] == 5
    assert result['last_confirmed_tx_masks_by_board'] == {'0xA1': 0, '0xB1': 1}
    assert result['stopped_feedback_confirmed']
    assert coordinator.latest[0x31]['action_seq'] == 5
    assert all(data['action_seq'] == 0 for motor, data in coordinator.latest.items() if motor != 0x31)


@pytest.mark.parametrize('motor_ids', [(), (0x11, 0x11), (0x10,)])
def test_invalid_motor_selection_fails_before_link_acquisition(rig, motor_ids):
    controller, coordinator = rig
    with pytest.raises(ValueError, match='motor ID'):
        run(controller, motor_ids=motor_ids)
    assert not coordinator.calls


def test_keyboard_interrupt_after_arm_gets_explicit_stop(rig, monkeypatch):
    controller, coordinator = rig

    def interrupted(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(controller, 'propose', interrupted)
    result = run(controller)
    assert result['stopped_feedback_confirmed'] and result['confirmed_cycles'] == 0
    assert coordinator.calls[-3:] == ['stop', (Op.STATUS, 0xa1), (Op.STATUS, 0xb1)]
    assert 'protect' not in coordinator.calls and not coordinator.submit_times


def test_skips_one_late_cycle_and_recovers_with_history_intact(rig, monkeypatch):
    controller, coordinator = rig
    # Proposal 1 (cycle 1) succeeds; proposal 2 (cycle 2) misses the submit
    # submit reserve and is skipped; proposal 3 (cycle 3) recovers; proposal 4
    # (cycle 4) misses once more and recovers on cycle 5, proving the consecutive
    # counter resets after recovery.
    latencies = {2: 10_000, 4: 10_000}
    original_propose = controller.propose
    worker_samples = []

    def timed_propose(observed, latest):
        controller.compute_us = latencies.get(controller.proposals + 1, 0)
        return original_propose(observed, latest)

    def observe_confirmed(observed, latest):
        assert observed['sample_time'] == controller.clock.now()
        assert controller.commits == coordinator.confirmed_seq
        assert all(state['action_seq'] == controller.commits for state in latest.values())
        worker_samples.append(controller.commits)

    monkeypatch.setattr(controller, 'propose', timed_propose)
    monkeypatch.setattr(controller, 'needs_confirmed_observation', lambda: True, raising=False)
    monkeypatch.setattr(controller, 'observe_confirmed', observe_confirmed, raising=False)
    result = run(controller, stop_requested=lambda: controller.commits == 3)
    assert result['confirmed_cycles'] == result['last_confirmed_seq'] == 3
    assert result['skipped_cycles'] == 2 and result['max_consecutive_skipped_cycles'] == 1
    assert coordinator.submitted_cycles == [1, 3, 5]
    assert worker_samples == [1, 2, 3]
    assert controller.proposals == 5 and controller.commits == 3
    assert result['stopped_feedback_confirmed'] and not result['uncertain']
    assert 'protect' not in coordinator.calls
    assert coordinator.sync_count >= 1


def test_second_consecutive_missed_cycle_triggers_fault_hold(rig, monkeypatch):
    controller, coordinator = rig
    original_propose = controller.propose

    def timed_propose(observed, latest):
        # Cycle 1 succeeds; cycles 2..3 both exceed the submit reserve (2 consecutive misses).
        controller.compute_us = 0 if controller.proposals == 0 else 10_000
        return original_propose(observed, latest)

    monkeypatch.setattr(controller, 'propose', timed_propose)
    with pytest.raises(motion.MotionFault, match='missed prepare budget') as error:
        run(controller)
    assert coordinator.submitted_cycles == [1]
    assert controller.commits == 1
    assert error.value.evidence['confirmed_cycles'] == 1
    assert error.value.evidence['skipped_cycles'] == 1
    assert error.value.evidence['max_consecutive_skipped_cycles'] == 1
    assert error.value.evidence['protection'] == 'hold_attempted_unconfirmed'
    assert coordinator.calls[-1] == 'protect'
