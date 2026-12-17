# Copyright (c) 2026-2027 zh
"""使用 LZC2 LIVE 在双板上执行 URDF4 控制器的逐帧目标。"""

import gc
import math
import os
import time

from .hardware import SpiProcess
from .live import LiveCoordinator, MAX_SKIPPED_CYCLES, now_us
from .live_protocol import DIAG, ESTOP, FAULT_HOLD, REPORTS, decode_diag
from .protocol import IDS, PERIOD_US
from .urdf4_readonly import EXPECTED_CAPABILITIES


MOTORS = tuple(motor for ids in IDS.values() for motor in ids)
# Minimum time before deadline_us required to complete dual-board PREPARE+COMMIT.
# If remaining budget falls below this after cycle 1, skip the cycle cleanly
# (keeping the boards in CL_HOLD with the previous target) instead of sending a
# late/partial PREPARE that would latch CL_DEADLINE.
SUBMIT_RESERVE_US = 8_000
SYNC_KEEPALIVE_US = 200_000
SAMPLE_KEEPALIVE_US = 15_000


class InputUnavailable(RuntimeError):
    """配置和使能前，控制器等待第一条完整输入。"""


class MotionFault(RuntimeError):
    """终止后仍可供调用方记录停止、保持和未确认动作的证据。"""

    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


class _StopRequested(Exception):
    pass


def _check_stop(stop_requested):
    if stop_requested():
        raise _StopRequested


def _wait_until(target_us, stop_requested):
    while True:
        _check_stop(stop_requested)
        remaining_us = target_us - now_us()
        if remaining_us <= 0:
            return
        time.sleep(min(remaining_us, 2_000) / 1e6)


def _warm_feedback(coordinator, rounds, stop_requested):
    for _ in range(rounds):
        _check_stop(stop_requested)
        coordinator.refresh_clocks()
        coordinator.sample()
        coordinator.sync(skip_status=True)
        _wait_until(now_us() + 4_000, stop_requested)


def _prime(coordinator, controller, imu, timeout_s, stop_requested):
    expiry = now_us() + timeout_s * 1e6
    while True:
        _check_stop(stop_requested)
        try:
            controller.prime(coordinator.observation(imu), coordinator.latest)
        except InputUnavailable as error:
            if now_us() >= expiry:
                raise TimeoutError('Timed out waiting for the first valid control input') from error
            _warm_feedback(coordinator, 1, stop_requested)
        else:
            return


def _stop(coordinator, transport, evidence):
    try:
        result = coordinator.stop_and_verify()
    except Exception as error:
        evidence.update(protection='stop_unconfirmed', stop_error=str(error))
        if transport.failed:
            evidence['emergency_writes'] = transport.emergency_request(ESTOP)
        raise MotionFault(f'STOP UNCONFIRMED: {error}; use independent emergency power cut', evidence) from error
    evidence.update(result)
    evidence['protection'] = 'stop_confirmed'


def _check_motion_limits(torque_limit_nm, kp, kd, ready_timeout_s):
    if not (0 < torque_limit_nm <= 17 and 0 <= kp <= 500 and 0 <= kd <= 5):
        raise ValueError('Torque or gains are outside the LZC2 LIVE wire range')
    if not math.isfinite(ready_timeout_s) or ready_timeout_s <= 0:
        raise ValueError('Input readiness timeout must be positive and finite')


def run_motion(*, speed_hz, gap_us, torque_limit_nm, kp, kd, motor_ids, imu, controller,
               stop_requested, ready_timeout_s, on_cycle=None, on_fault=None) -> dict:
    """执行已获外层许可的控制，逐帧确认双板和电机 CAN TX 证据。"""
    _check_motion_limits(torque_limit_nm, kp, kd, ready_timeout_s)
    needs_confirmed_observation = getattr(controller, 'needs_confirmed_observation', None)
    selected = frozenset(motor_ids)
    if not selected or len(selected) != len(motor_ids) or not selected.issubset(MOTORS):
        raise ValueError('Select at least one valid LZC2 motor ID without duplicates')
    masks = {board: sum(1 << slot for slot, motor in enumerate(ids) if motor in selected)
             for board, ids in IDS.items()}
    mask_report = {f'0x{board:02X}': mask for board, mask in masks.items()}
    evidence = dict(confirmed_cycles=0, last_confirmed_seq=0, uncertain=False,
                    arm_acknowledged=False, candidate_unconfirmed=False,
                    stopped_feedback_confirmed=False, protection='not_armed',
                    motor_ids=tuple(motor for motor in MOTORS if motor in selected),
                    requested_masks_by_board=mask_report, last_confirmed_tx_masks_by_board={},
                    skipped_cycles=0, max_consecutive_skipped_cycles=0,
                    max_host_observation_and_control_us=0., min_host_commit_ack_margin_us=None)
    if stop_requested():
        return evidence

    with SpiProcess(speed_hz=speed_hz, gap_us=gap_us) as transport:
        coordinator = LiveCoordinator(transport, clock=now_us)
        session_started = arming_started = False
        gc_was_enabled = gc.isenabled()
        try:
            coordinator.connect(reports=False)
            for board in IDS:
                _check_stop(stop_requested)
                status = coordinator.statuses[board]
                if status['capabilities'] != EXPECTED_CAPABILITIES:
                    raise RuntimeError(f'Board {board:#x} capabilities {status["capabilities"]:#06x}; expected 0x01fe')
                if decode_diag(coordinator._rpc(DIAG, board))['armed_mask']:
                    raise RuntimeError(f'Board {board:#x} drive or web motor mask is armed')
            for board in IDS:
                _check_stop(stop_requested)
                coordinator._rpc(REPORTS, board, session=0)
            # 先收集跨帧反馈以支持同一参考时刻内插，再检查控制器输入。
            _wait_until(now_us() + PERIOD_US, stop_requested)
            _warm_feedback(coordinator, 6, stop_requested)
            _prime(coordinator, controller, imu, ready_timeout_s, stop_requested)
            _check_stop(stop_requested)
            session_started = True
            coordinator.open()
            _check_stop(stop_requested)
            coordinator.configure(masks, torque_limit_nm=torque_limit_nm)
            gc.collect()
            gc.disable()
            if hasattr(os, 'nice'):
                try:
                    os.nice(-10)
                except OSError:
                    pass
            ncpu = os.cpu_count() or 0
            if ncpu >= 6 and hasattr(os, 'sched_setaffinity'):
                try:
                    os.sched_setaffinity(0, {1, 2})
                except OSError:
                    pass
            _warm_feedback(coordinator, 4, stop_requested)
            # 配置期间输入可能超时，ARM 前重新校验且此时停止等待新输入。
            controller.prime(coordinator.observation(imu), coordinator.latest)
            _check_stop(stop_requested)
            arming_started = True
            first_us = coordinator.arm(authorized=True)
            evidence['arm_acknowledged'] = True
            print('LZC2 ARMED: both boards acknowledged; awaiting first scheduled action.', flush=True)
            while first_us - now_us() > 28_000:
                _check_stop(stop_requested)
                coordinator.refresh_clocks()
                coordinator.sample()
                _wait_until(now_us() + 2_000, stop_requested)
            coordinator.sync(skip_status=True)
            last_sync_us = now_us()
            last_sample_us = last_sync_us

            def _skip_cycle(reason):
                nonlocal consecutive_skipped, last_sync_us, last_sample_us, cached_obs
                if confirmed_cycles == 0 or consecutive_skipped >= MAX_SKIPPED_CYCLES:
                    raise TimeoutError(reason)
                consecutive_skipped += 1
                evidence['skipped_cycles'] += 1
                if consecutive_skipped > evidence['max_consecutive_skipped_cycles']:
                    evidence['max_consecutive_skipped_cycles'] = consecutive_skipped
                # Keep MCU clock_locked (<1000 ms) and host observation history alive across HOLD.
                now = now_us()
                if now - last_sync_us >= SYNC_KEEPALIVE_US:
                    coordinator.sync(skip_status=True)
                    last_sync_us = now_us()
                coordinator.sample()
                last_sample_us = now_us()
                cached_obs = None

            cycle = 1
            confirmed_cycles = 0
            consecutive_skipped = 0
            cached_obs = None
            while True:
                apply_us = first_us + (cycle - 1) * PERIOD_US
                deadline_us = apply_us - 300
                _wait_until(apply_us - 18_000, stop_requested)
                if now_us() >= deadline_us - SUBMIT_RESERVE_US:
                    _skip_cycle('Control cycle missed prepare budget; no catch-up')
                    cycle += 1
                    continue
                coordinator.refresh_clocks()
                if cycle == 1:
                    coordinator.sample()
                    last_sample_us = now_us()
                    cached_obs = None
                if cycle > 10 and any(coordinator.latest[motor]['mode'] != 2 for motor in selected):
                    raise RuntimeError('Not all selected motors report RUNNING mode')
                _check_stop(stop_requested)
                proposal_start = now_us()
                obs_for_propose = cached_obs if cached_obs is not None else coordinator.observation(imu)
                cached_obs = None
                targets = controller.propose(obs_for_propose, coordinator.latest)
                proposal_duration = now_us() - proposal_start
                evidence['max_host_observation_and_control_us'] = max(evidence['max_host_observation_and_control_us'],
                                                                      proposal_duration)
                _check_stop(stop_requested)
                if now_us() >= deadline_us - SUBMIT_RESERVE_US:
                    _skip_cycle('Control cycle missed prepare budget after proposal; no catch-up')
                    cycle += 1
                    continue
                evidence['candidate_unconfirmed'] = True
                step_kp, step_kd = controller.current_gains(kp, kd) if hasattr(controller, 'current_gains') else (kp, kd)
                seq = coordinator.submit(targets, cycle=cycle, apply_us=apply_us, deadline_us=deadline_us,
                                         kp=step_kp, kd=step_kd)
                margin = deadline_us - now_us()
                previous_margin = evidence['min_host_commit_ack_margin_us']
                evidence['min_host_commit_ack_margin_us'] = margin if previous_margin is None else min(margin, previous_margin)
                _check_stop(stop_requested)
                if cycle % 10 == 2 or now_us() - last_sync_us >= SYNC_KEEPALIVE_US:
                    coordinator.sync(skip_status=True)
                    last_sync_us = now_us()
                _wait_until(apply_us + (2_400 if cycle == 1 else 700), stop_requested)
                coordinator.confirm()
                _check_stop(stop_requested)
                latest = coordinator.sample()
                for _ in range(2):
                    if not any(latest[motor]['action_seq'] != seq for motor in selected):
                        break
                    _wait_until(now_us() + 500, stop_requested)
                    latest = coordinator.sample()
                last_sample_us = now_us()
                if coordinator.confirmed_seq != seq or any(latest[motor]['action_seq'] != seq for motor in selected):
                    raise RuntimeError('Motor CAN TX sequence mismatch')
                _check_stop(stop_requested)
                controller.confirm()
                confirmed_cycles += 1
                consecutive_skipped = 0
                evidence.update(confirmed_cycles=confirmed_cycles, last_confirmed_seq=seq, candidate_unconfirmed=False,
                                last_confirmed_tx_masks_by_board=mask_report)
                if needs_confirmed_observation is not None and needs_confirmed_observation():
                    cached_obs = coordinator.observation(imu)
                    controller.observe_confirmed(cached_obs, latest)
                if on_cycle is not None:
                    try:
                        on_cycle(
                            cycle=cycle,
                            seq=seq,
                            sample_us=last_sample_us,
                            proposal_us=proposal_duration,
                            commit_margin_us=margin,
                            skipped_cycles=evidence['skipped_cycles'],
                            step_kp=step_kp,
                            step_kd=step_kd,
                            targets=targets,
                            observed=cached_obs if cached_obs is not None else obs_for_propose,
                            latest=latest,
                            controller=controller,
                        )
                    except Exception:
                        pass
                cycle += 1
        except (_StopRequested, KeyboardInterrupt):
            evidence['uncertain'] = coordinator.uncertain or (arming_started and not evidence['arm_acknowledged'])
            if session_started:
                _stop(coordinator, transport, evidence)
        except BaseException as error:
            if on_fault is not None:
                try:
                    on_fault(error=error, latest=coordinator.latest, statuses=coordinator.statuses, evidence=evidence)
                except Exception:
                    pass
            if not session_started:
                raise
            evidence['uncertain'] = coordinator.uncertain or (arming_started and not evidence['arm_acknowledged'])
            if not arming_started or stop_requested():
                try:
                    _stop(coordinator, transport, evidence)
                except MotionFault as stop_error:
                    raise MotionFault(f'{error}; {stop_error}', evidence) from error
            else:
                if coordinator.fault is None:
                    coordinator.protect(str(error))
                evidence['protection'] = 'hold_attempted_unconfirmed'
                if transport.failed:
                    evidence['emergency_writes'] = transport.emergency_request(FAULT_HOLD)
            raise MotionFault(f'{error}; terminal protection state: {evidence["protection"]}', evidence) from error
        finally:
            if gc_was_enabled:
                gc.enable()
    return evidence
