# Copyright (c) 2026-2027 zh
"""验证运动后安全回站立 -> 垂直屈膝下蹲 -> 回零点并停机状态机（BlindControl / PolicyControl / 独立控制器）。"""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import NamedTuple
import unittest
from unittest.mock import patch

import numpy as np

from mydog_policy.urdf4_lzc2_blind import BlindControl, BlindOnnxPolicy
from mydog_policy.urdf4_lzc2_control import PHASE_POLICY, MotionInputs, PolicyControl
from mydog_policy.urdf4_lzc2_motion_config import MOTOR_IDS, MotionProfile
from mydog_policy.urdf4_lzc2_return_zero import (
    PHASE_RETURN_CROUCH,
    PHASE_RETURN_DONE,
    PHASE_RETURN_STAND,
    PHASE_RETURN_ZERO,
    ReturnToZeroControl,
)


PACKAGE = Path(__file__).resolve().parents[1]
BUNDLE_2400 = PACKAGE / "resource/urdf4_graceful_2400"
BUNDLE_LZC2 = PACKAGE / "resource/urdf4_lzc2"


def _make_feedback(motor_ids, motor_q, dq=0.0, quat=(1.0, 0.0, 0.0, 0.0)):
    motor_q = np.asarray(motor_q, dtype=np.float32)
    observed = {
        "values": {str(m): [float(v), float(dq)] for m, v in zip(motor_ids, motor_q)},
        "imu": {"values": {"gyro": [0.0114, 0.0, 0.0], "quat": list(quat)}},
    }
    latest = {
        m: {"q": float(v), "dq": float(dq), "torque": 1.5, "temperature": 33.0}
        for m, v in zip(motor_ids, motor_q)
    }
    return observed, latest


class _StubBlindPolicy:
    def __init__(self, contract):
        self.contract = contract

    def infer(self, _obs):
        return np.zeros(12, dtype=np.float32)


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
        return self.default.copy(), np.zeros(12, dtype=np.float32)


class _FakeTransitionRuntime:
    def __init__(self, contract, sensors, *, rough=False):
        pass

    def reset_start_pose(self, sensors):
        pass

    def observe(self, sensors, cmd, previous_action):
        return np.zeros((1, 1029), dtype=np.float32)


class ReturnToZeroTests(unittest.TestCase):
    def _load_2400_profile(self, *, stand_up_enabled=True):
        contract = json.loads((BUNDLE_2400 / "model_contract.json").read_text(encoding="utf-8"))
        data = json.loads((BUNDLE_2400 / "motion_profile.real_rs01.json").read_text(encoding="utf-8"))
        data["policy"]["stand_up"]["enabled"] = stand_up_enabled
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            return contract, MotionProfile(path, "blind", contract)

    def test_blind_control_walking_to_stand_crouch_zero_and_done(self):
        contract, profile = self._load_2400_profile(stand_up_enabled=True)
        inbox = MotionInputs()
        ctrl = BlindControl(profile, inbox, _StubBlindPolicy(contract))
        self.addCleanup(ctrl.close)

        # Simulate robot actively walking in PHASE_POLICY at a non-zero mid-stride posture
        mid_walk_pol = np.array(
            [0.08, -0.55, 1.45, -0.05, 0.30, -1.10, -0.04, -0.32, 1.15, 0.06, 0.52, -1.42],
            dtype=np.float32,
        )
        current_q = (profile.zero + profile.sign * mid_walk_pol).astype(np.float32)
        obs, lat = _make_feedback(profile.motor_ids, current_q)
        ctrl.prime(obs, lat)
        ctrl.phase = PHASE_POLICY
        ctrl.previous = current_q.copy()
        ctrl._gain_steps = 15  # fully in policy gains (40, 1.0)
        self.assertEqual(ctrl.current_gains(profile.kp, profile.kd), (40.0, 1.0))
        self.assertTrue(ctrl.needs_confirmed_observation())
        self.assertFalse(ctrl.is_done())

        # Trigger ~/return_to_zero while a stale walk command is still present
        inbox.command_received([0.50, -0.20, 0.30])
        inbox.request_return_to_zero()

        # First propose() enters RETURN_STAND and must be 100% idempotent before confirm()
        t_first = ctrl.propose(obs, lat)
        t_repeat = ctrl.propose(obs, lat)
        self.assertEqual(t_first, t_repeat)
        self.assertEqual(ctrl._return_seq.phase, PHASE_RETURN_STAND)
        self.assertFalse(ctrl.needs_confirmed_observation())

        phases_seen = []
        calf_first_checked = False
        crouch_reached_q = None
        stand_reached_q = None
        gains_by_phase = {}

        for _ in range(600):
            obs, lat = _make_feedback(profile.motor_ids, current_q)
            targets = ctrl.propose(obs, lat)
            phase_now = ctrl._return_seq.phase
            if phase_now not in phases_seen:
                phases_seen.append(phase_now)
            gains_by_phase[phase_now] = ctrl.current_gains(profile.kp, profile.kd)

            # During the first tick of RETURN_ZERO, calves must fold while hips & thighs stay put
            if phase_now == PHASE_RETURN_ZERO and not calf_first_checked:
                vec = np.array([targets[m] for m in profile.motor_ids], dtype=np.float32)
                np.testing.assert_allclose(
                    vec[[0, 1, 3, 4, 6, 7, 9, 10]],
                    current_q[[0, 1, 3, 4, 6, 7, 9, 10]],
                    atol=1e-6,
                )
                self.assertTrue(np.any(np.abs(vec[[2, 5, 8, 11]] - current_q[[2, 5, 8, 11]]) > 1e-6))
                calf_first_checked = True

            ctrl.confirm()
            current_q = np.array([targets[m] for m in profile.motor_ids], dtype=np.float32)
            if phase_now == PHASE_RETURN_STAND and ctrl.phase == PHASE_RETURN_CROUCH:
                stand_reached_q = current_q.copy()
            if phase_now == PHASE_RETURN_CROUCH and ctrl.phase == PHASE_RETURN_ZERO:
                crouch_reached_q = current_q.copy()
            if ctrl.is_done():
                phases_seen.append(ctrl.phase)
                break

        self.assertTrue(ctrl.is_done())
        self.assertTrue(calf_first_checked)
        self.assertEqual(
            phases_seen,
            [PHASE_RETURN_STAND, PHASE_RETURN_CROUCH, PHASE_RETURN_ZERO, PHASE_RETURN_DONE],
        )
        np.testing.assert_allclose(stand_reached_q, profile.stand_motor_target, atol=1e-5)
        np.testing.assert_allclose(crouch_reached_q, profile.pre_stand_motor_target, atol=1e-5)
        np.testing.assert_allclose(current_q, np.zeros(12, dtype=np.float32), atol=1e-5)
        # Gains ramp smoothly: STAND -> (55, 2.8), CROUCH holds (55, 2.8), ZERO softens to (20, 1.0)
        self.assertAlmostEqual(gains_by_phase[PHASE_RETURN_STAND][0], 55.0, places=4)
        self.assertEqual(gains_by_phase[PHASE_RETURN_CROUCH], (55.0, 2.8))
        self.assertAlmostEqual(gains_by_phase[PHASE_RETURN_ZERO][0], 20.0, places=4)
        self.assertAlmostEqual(gains_by_phase[PHASE_RETURN_ZERO][1], 1.0, places=4)

    def test_standalone_return_to_zero_control_and_tilt_guard(self):
        _, profile = self._load_2400_profile(stand_up_enabled=True)
        ctrl = ReturnToZeroControl(
            profile,
            stand_duration_s=0.2,
            stand_hold_s=0.04,
            crouch_duration_s=0.3,
            crouch_hold_s=0.04,
            zero_duration_s=0.3,
            zero_hold_s=0.04,
        )
        current_q = profile.stand_motor_target.copy()
        obs, lat = _make_feedback(profile.motor_ids, current_q)
        ctrl.prime(obs, lat)
        self.assertEqual(ctrl.phase, PHASE_RETURN_STAND)

        # Tilt exceeding max_tilt_rad must raise immediately
        bad_obs, _ = _make_feedback(profile.motor_ids, current_q, quat=(np.cos(0.7), np.sin(0.7), 0.0, 0.0))
        with self.assertRaisesRegex(RuntimeError, "pitch/roll"):
            ctrl.propose(bad_obs, lat)

        for _ in range(200):
            obs, lat = _make_feedback(profile.motor_ids, current_q)
            targets = ctrl.propose(obs, lat)
            self.assertEqual(set(targets), set(MOTOR_IDS))
            ctrl.confirm()
            current_q = np.array([targets[m] for m in profile.motor_ids], dtype=np.float32)
            if ctrl.is_done():
                break

        self.assertTrue(ctrl.is_done())
        self.assertEqual(ctrl.phase, PHASE_RETURN_DONE)
        np.testing.assert_allclose(current_q, np.zeros(12, dtype=np.float32), atol=1e-5)

    def test_policy_control_also_supports_return_to_zero(self):
        contract = json.loads((BUNDLE_LZC2 / "model_contract.json").read_text(encoding="utf-8"))
        profile = MotionProfile(BUNDLE_LZC2 / "motion_profile.real_rs01.json", "policy", contract)
        inbox = MotionInputs()
        fake_policy_mod = SimpleNamespace(ShadowReplay=_FakeShadowReplay)
        fake_runtime_mod = SimpleNamespace(
            TransitionRuntime=_FakeTransitionRuntime,
            TransitionSensors=_FakeTransitionSensors,
        )
        with patch.dict(
            sys.modules,
            {
                "mydog_policy.urdf4_lzc2_policy": fake_policy_mod,
                "mydog_policy.urdf4_lzc2_runtime": fake_runtime_mod,
            },
        ):
            ctrl = PolicyControl(profile, inbox, _StubBlindPolicy(contract))
            self.addCleanup(ctrl.close)
            current_q = profile.stand_motor_target.copy()
            obs, lat = _make_feedback(profile.motor_ids, current_q)
            ctrl.prime(obs, lat)
            ctrl.phase = PHASE_POLICY
            ctrl.previous = current_q.copy()
            inbox.request_return_to_zero()
            for _ in range(500):
                obs, lat = _make_feedback(profile.motor_ids, current_q)
                targets = ctrl.propose(obs, lat)
                ctrl.confirm()
                current_q = np.array([targets[m] for m in profile.motor_ids], dtype=np.float32)
                if ctrl.is_done():
                    break
            self.assertTrue(ctrl.is_done())
            np.testing.assert_allclose(current_q, np.zeros(12, dtype=np.float32), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
