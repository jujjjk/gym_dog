# Copyright (c) 2026-2027 zh
"""验证四阶段自主起立 (STAND_PREP -> STAND_RISE -> STAND_HOLD -> POLICY) 状态机与独立增益切换。"""

import json
from concurrent.futures import Future
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import NamedTuple
import unittest
from unittest.mock import patch

import numpy as np

from closed_loop.urdf4_motion import InputUnavailable
from mydog_policy.urdf4_lzc2_control import (
    PHASE_POLICY,
    PHASE_STAND_HOLD,
    PHASE_STAND_PREP,
    PHASE_STAND_RISE,
    MotionInputs,
    PolicyControl,
)
from mydog_policy.urdf4_lzc2_motion_config import MOTOR_IDS, MotionProfile


PACKAGE = Path(__file__).resolve().parents[1]
MODELS = PACKAGE / "resource/urdf4_lzc2"


class _FakeTransitionSensors(NamedTuple):
    position_xy: np.ndarray
    quaternion_xyzw: np.ndarray
    velocity_world: np.ndarray
    gyro: np.ndarray
    gravity: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    contacts: np.ndarray
    foot_velocity_xy: np.ndarray
    foot_load: np.ndarray


class _FakeShadowReplay:
    def __init__(self, contract):
        order = contract["joint_order"]
        self.default = np.array([contract["default_joint_angles"][n] for n in order], dtype=np.float32)
        self.action_limit = float(contract["normalization"]["clip_actions"])
        self.dt = np.float32(contract["actuator"]["control_dt_s"])
        self.joint_target = self.default.copy()
        self.joint_rate = np.zeros(12, dtype=np.float32)

    def preview_target(self, raw_action):
        clipped = np.clip(raw_action, -self.action_limit, self.action_limit)
        desired = self.default + np.float32(0.1) * clipped
        step = np.clip(desired - self.joint_target, -0.04, 0.04)
        return (self.joint_target + step).astype(np.float32), (step / self.dt).astype(np.float32)


class _FakeTransitionRuntime:
    def __init__(self, contract, sensors, *, rough=False):
        self.contract = contract
        self.init_sensors = sensors
        self.rough = rough
        self.observe_calls = []

    def reset_start_pose(self, sensors):
        self.init_sensors = sensors

    def observe(self, sensors, cmd, previous_action):
        self.observe_calls.append((np.asarray(cmd, dtype=np.float32).copy(), np.asarray(previous_action, dtype=np.float32).copy()))
        return np.zeros((1, 1029), dtype=np.float32)


class _StubPolicy:
    def __init__(self, contract):
        self.contract = contract
        self.infer_calls = 0

    def infer(self, _obs):
        self.infer_calls += 1
        return np.full(12, 0.05, dtype=np.float32)


def _make_feedback(motor_q, dq=0.0, torque=0.0):
    motor_q = np.asarray(motor_q, dtype=np.float32)
    observed = {
        "values": {str(m): [float(v), float(dq)] for m, v in zip(MOTOR_IDS, motor_q)},
        "imu": {"values": {"gyro": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]}},
    }
    latest = {
        m: {"q": float(v), "dq": float(dq), "torque": float(torque), "temperature": 30.0}
        for m, v in zip(MOTOR_IDS, motor_q)
    }
    return observed, latest


class Urdf4StandUpStateMachineTests(unittest.TestCase):
    def setUp(self):
        self.contract = json.loads((MODELS / "model_contract.json").read_text(encoding="utf-8"))

    def _build_profile(self, *, stand_up_overrides=None, timeout_action="zero"):
        data = json.loads((MODELS / "motion_profile.example.json").read_text(encoding="utf-8"))
        data.update(
            calibration_reference="standup unit test",
            kp=40.0,
            kd=1.0,
            torque_limit_nm=12.0,
            temperature_limit_c=60.0,
        )
        data["policy"].update(
            imu_mount_rpy_deg=[0.0, 0.0, 0.0],
            imu_gyro_bias_rad_s=[0.0, 0.0, 0.0],
            state_source="onboard",
            command_timeout_action=timeout_action,
            command_min=[-0.3, -0.2, -0.6],
            command_max=[0.5, 0.2, 0.6],
            max_tilt_rad=0.45,
            start_tolerance_rad=0.15,
        )
        if stand_up_overrides:
            data["policy"]["stand_up"].update(stand_up_overrides)
        for idx, (joint, motor) in enumerate(zip(self.contract["joint_order"], data["motors"].values())):
            motor.update(
                joint=joint,
                sign=1 if idx % 2 == 0 else -1,
                zero_rad=0.05,
                minimum_rad=-3.0,
                maximum_rad=3.0,
                max_speed_rad_s=10.0,
                max_tracking_error_rad=0.5,
            )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            return MotionProfile(path, "policy", self.contract)

    def _run_with_stubs(self):
        fake_policy_mod = SimpleNamespace(ShadowReplay=_FakeShadowReplay)
        fake_runtime_mod = SimpleNamespace(
            TransitionRuntime=_FakeTransitionRuntime,
            TransitionSensors=_FakeTransitionSensors,
        )
        return patch.dict(
            sys.modules,
            {
                "mydog_policy.urdf4_lzc2_policy": fake_policy_mod,
                "mydog_policy.urdf4_lzc2_runtime": fake_runtime_mod,
            },
        )

    def test_four_phase_self_stand_with_pre_stand_pose_nominal_target_and_gains(self):
        profile = self._build_profile(
            stand_up_overrides={
                "enabled": True,
                "prep_duration_s": 0.4,
                "rise_duration_s": 0.5,
                "hip_first_fraction": 0.4,
                "hold_s": 0.06,
                "use_nominal_stand_target": True,
                "kp": 55.0,
                "kd": 1.6,
                "auto_start_policy": False,
            },
            timeout_action="zero",
        )
        # Verify stand_motor_target uses nominal stand (default + scale * stand_action), not bare default.
        order = self.contract["joint_order"]
        default_q = np.array([self.contract["default_joint_angles"][n] for n in order], dtype=np.float32)
        scales = np.array([self.contract["control"]["action_scale_by_joint"][n.split("_")[1]] for n in order], dtype=np.float32)
        expected_nominal_motor = (profile.zero + profile.sign * (default_q + scales * np.asarray(self.contract["stand_action"], dtype=np.float32))).astype(np.float32)
        np.testing.assert_allclose(profile.stand_motor_target, expected_nominal_motor, atol=1e-6)

        inbox = MotionInputs()
        stub_policy = _StubPolicy(self.contract)

        with self._run_with_stubs():
            ctrl = PolicyControl(profile, inbox, stub_policy)
            self.addCleanup(ctrl.close)
            self.assertEqual(ctrl.phase, PHASE_STAND_PREP)
            self.assertEqual(ctrl.current_gains(profile.kp, profile.kd), (55.0, 1.6))

            # Start from an arbitrary splayed/lying pose (no cmd_vel published)
            arbitrary_policy_q = np.array([0.4, -0.9, 1.6] * 4, dtype=np.float32)
            current_motor_q = (profile.zero + profile.sign * arbitrary_policy_q).astype(np.float32)
            observed, latest = _make_feedback(current_motor_q)

            ctrl.prime(observed, latest)
            self.assertEqual(stub_policy.infer_calls, 20)
            self.assertEqual(ctrl.phase, PHASE_STAND_PREP)

            # First STAND_PREP tick: hips and thighs move toward pre_stand_pose (thigh-back) while calves stay put
            first_targets = ctrl.propose(observed, latest)
            first_vec = np.array([first_targets[m] for m in profile.motor_ids], dtype=np.float32)
            self.assertTrue(np.any(np.abs(first_vec[[0, 1, 3, 4, 6, 7, 9, 10]] - current_motor_q[[0, 1, 3, 4, 6, 7, 9, 10]]) > 1e-5))
            np.testing.assert_allclose(first_vec[[2, 5, 8, 11]], current_motor_q[[2, 5, 8, 11]], atol=1e-6)

            # Unconfirmed propose() does NOT advance prep_step
            self.assertEqual(ctrl.prep_step, 0)
            ctrl.propose(observed, latest)
            self.assertEqual(ctrl.prep_step, 0)

            # Phase 1: STAND_PREP reaches exact pre_stand_motor_target
            for _ in range(ctrl.prep_total_steps):
                observed, latest = _make_feedback(current_motor_q)
                targets = ctrl.propose(observed, latest)
                ctrl.confirm()
                current_motor_q = np.array([targets[m] for m in profile.motor_ids], dtype=np.float32)
            self.assertEqual(ctrl.phase, PHASE_STAND_RISE)
            np.testing.assert_allclose(current_motor_q, profile.pre_stand_motor_target, atol=1e-5)

            # Phase 2: STAND_RISE lifts vertically from pre_stand_motor_target to nominal stand target
            for _ in range(ctrl.rise_total_steps):
                observed, latest = _make_feedback(current_motor_q)
                targets = ctrl.propose(observed, latest)
                ctrl.confirm()
                current_motor_q = np.array([targets[m] for m in profile.motor_ids], dtype=np.float32)
            self.assertEqual(ctrl.phase, PHASE_STAND_HOLD)
            np.testing.assert_allclose(current_motor_q, profile.stand_motor_target, atol=1e-5)

            # Phase 3: STAND_HOLD keeps sending nominal stand target with strong stand gains;
            # simulate realistic slight gravity sag so actual rests near default_q.
            actual_with_sag = (profile.zero + profile.sign * default_q).astype(np.float32)
            for _ in range(8):
                observed, latest = _make_feedback(actual_with_sag)
                targets = ctrl.propose(observed, latest)
                ctrl.confirm()
                np.testing.assert_allclose([targets[m] for m in profile.motor_ids], profile.stand_motor_target, atol=1e-5)
            self.assertEqual(ctrl.phase, PHASE_STAND_HOLD)
            self.assertEqual(ctrl.current_gains(profile.kp, profile.kd), (55.0, 1.6))

            # The first policy frame keeps the last stand command and gains even when ONNX is ready.
            inbox.request_policy_start()
            observed, latest = _make_feedback(actual_with_sag)
            last_hold = ctrl.propose(observed, latest)
            ctrl.confirm()
            self.assertEqual(ctrl.phase, PHASE_POLICY)
            self.assertEqual(stub_policy.infer_calls, 20)
            before_reset = ctrl.estimator.state
            self.assertEqual(ctrl.propose(observed, latest), last_hold)
            self.assertIs(ctrl.estimator.state, before_reset)
            self.assertEqual(ctrl.runtime.observe_calls, [])
            ctrl.observe_confirmed(observed, latest)
            ctrl._inference_future.result(timeout=2)
            self.assertEqual(stub_policy.infer_calls, 21)
            np.testing.assert_array_equal(ctrl.runtime.observe_calls[-1][0], np.zeros(3, dtype=np.float32))
            self.assertEqual(ctrl.propose(observed, latest), last_hold)
            self.assertEqual(ctrl.current_gains(profile.kp, profile.kd), (55.0, 1.6))
            ctrl.confirm()
            ctrl.observe_confirmed(observed, latest)

            proposal = ctrl.propose(observed, latest)
            step_gains = ctrl.current_gains(profile.kp, profile.kd)
            self.assertGreater(step_gains[0], 40.0)
            self.assertLess(step_gains[0], 55.0)
            self.assertEqual(ctrl.propose(observed, latest), proposal)
            self.assertEqual(ctrl.current_gains(profile.kp, profile.kd), step_gains)
            np.testing.assert_array_equal(ctrl.previous_action, np.zeros(12, dtype=np.float32))
            ctrl.confirm()
            np.testing.assert_array_equal(ctrl.previous_action, np.full(12, 0.05, dtype=np.float32))
            ctrl.observe_confirmed(observed, latest)
            ctrl._inference_future.result(timeout=2)

            # A single late inference reuses the confirmed target and gains without queueing more work.
            delayed = Future()
            ctrl._inference_future = delayed
            ctrl._ready_action = None
            last_confirmed = dict(zip(profile.motor_ids, map(float, ctrl.previous)))
            self.assertEqual(ctrl.propose(observed, latest), last_confirmed)
            self.assertEqual(ctrl.current_gains(profile.kp, profile.kd), step_gains)
            delayed.set_result(np.full(12, 0.05, dtype=np.float32))
            ctrl.confirm()
            ctrl.observe_confirmed(observed, latest)
            self.assertIsNot(ctrl._inference_future, delayed)
            self.assertIsNotNone(ctrl._ready_action)
            ctrl._inference_future.result(timeout=2)

    def test_auto_start_policy_and_fault_timeout_action(self):
        profile = self._build_profile(
            stand_up_overrides={
                "enabled": True,
                "prep_duration_s": 0.3,
                "rise_duration_s": 0.5,
                "hip_first_fraction": 0.0,
                "hold_s": 0.04,
                "use_nominal_stand_target": False,
                "auto_start_policy": True,
            },
            timeout_action="fault",
        )
        inbox = MotionInputs()
        stub_policy = _StubPolicy(self.contract)

        with self._run_with_stubs():
            ctrl = PolicyControl(profile, inbox, stub_policy)
            self.addCleanup(ctrl.close)
            current_motor_q = profile.pre_stand_motor_target.copy()
            observed, latest = _make_feedback(current_motor_q)
            ctrl.prime(observed, latest)

            total = ctrl.prep_total_steps + ctrl.rise_total_steps + ctrl.hold_required_steps
            for _ in range(total):
                observed, latest = _make_feedback(current_motor_q)
                targets = ctrl.propose(observed, latest)
                ctrl.confirm()
                current_motor_q = np.array([targets[m] for m in profile.motor_ids], dtype=np.float32)

            self.assertEqual(ctrl.phase, PHASE_POLICY)
            observed, latest = _make_feedback(current_motor_q)
            with self.assertRaises(InputUnavailable):
                ctrl.propose(observed, latest)

            inbox.command_received([0.1, 0.0, 0.0])
            targets = ctrl.propose(observed, latest)
            self.assertEqual(set(targets), set(MOTOR_IDS))
            ctrl.confirm()

    def test_sustained_inference_delay_holds_target_without_disarming(self):
        with self._run_with_stubs():
            profile = self._build_profile()
            ctrl = PolicyControl(profile, MotionInputs(), _StubPolicy(self.contract))
            self.addCleanup(ctrl.close)
            observed, latest = _make_feedback(profile.stand_motor_target)
            ctrl.prime(observed, latest)
            ctrl.phase = PHASE_POLICY
            ctrl.previous = profile.stand_motor_target.copy()
            ctrl._inference_started = True
            ctrl._handoff_frame_sent = True
            delayed = Future()
            ctrl._inference_future = delayed
            last_confirmed = dict(zip(profile.motor_ids, map(float, ctrl.previous)))
            # Even beyond _MAX_INFERENCE_HOLD_STEPS (3), hold the last confirmed target without disarming.
            for _ in range(5):
                self.assertEqual(ctrl.propose(observed, latest), last_confirmed)
                ctrl.confirm()
            self.assertEqual(ctrl._inference_hold_steps, 5)
            # Once inference completes, control resumes cleanly and resets the hold counter.
            delayed.set_result(np.full(12, 0.05, dtype=np.float32))
            ctrl.propose(observed, latest)
            ctrl.confirm()
            self.assertEqual(ctrl._inference_hold_steps, 0)

    def test_invalid_stand_up_and_timeout_config_rejected(self):
        with self.assertRaisesRegex(ValueError, "command_timeout_action"):
            self._build_profile(timeout_action="bogus")
        with self.assertRaisesRegex(ValueError, "Unknown stand_up"):
            self._build_profile(stand_up_overrides={"unknown_param": 1})
        with self.assertRaisesRegex(ValueError, "Invalid stand_up"):
            self._build_profile(stand_up_overrides={"rise_duration_s": 0.1})
        with self.assertRaisesRegex(ValueError, "Invalid stand_up"):
            self._build_profile(stand_up_overrides={"kp": 0.0})


if __name__ == "__main__":
    unittest.main()
