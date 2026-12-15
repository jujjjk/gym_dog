# Copyright (c) 2026-2027 zh
"""验证 BlindControl（model_2400 + V3 方向修正）在新版四阶段自主起立与独立 ONNX 子进程上的闭环行为。"""

import json
from concurrent.futures import Future
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mydog_policy.urdf4_lzc2_blind import BlindControl, BlindOnnxPolicy
from mydog_policy.urdf4_lzc2_control import (
    PHASE_POLICY,
    PHASE_STAND_HOLD,
    PHASE_STAND_PREP,
    PHASE_STAND_RISE,
    MotionInputs,
)
from mydog_policy.urdf4_lzc2_motion_config import MOTOR_IDS, MotionProfile


PACKAGE = Path(__file__).resolve().parents[1]
BUNDLE_2400 = PACKAGE / "resource/urdf4_graceful_2400"


def _make_feedback(motor_ids, motor_q, dq=0.0, gyro=(0.0114, 0.0, 0.0)):
    motor_q = np.asarray(motor_q, dtype=np.float32)
    observed = {
        "values": {str(m): [float(v), float(dq)] for m, v in zip(motor_ids, motor_q)},
        "imu": {"values": {"gyro": list(gyro), "quat": [1.0, 0.0, 0.0, 0.0]}},
    }
    latest = {
        m: {"q": float(v), "dq": float(dq), "torque": 1.0, "temperature": 32.0}
        for m, v in zip(motor_ids, motor_q)
    }
    return observed, latest


class BlindStandUpSubprocessTests(unittest.TestCase):
    def test_real_model_2400_four_phase_standup_subprocess_and_v3_corrector(self):
        policy = BlindOnnxPolicy(BUNDLE_2400)
        data = json.loads((BUNDLE_2400 / "motion_profile.real_rs01.json").read_text(encoding="utf-8"))
        # Shorten durations slightly for a fast deterministic unit test while exercising all 4 phases.
        data["policy"]["stand_up"].update(prep_duration_s=0.4, rise_duration_s=0.5, hold_s=0.06)
        with tempfile.TemporaryDirectory() as directory:
            prof_path = Path(directory) / "profile.json"
            prof_path.write_text(json.dumps(data), encoding="utf-8")
            profile = MotionProfile(prof_path, "blind", policy.contract)

        self.assertTrue(profile.stand_up_enabled)
        self.assertEqual(profile.command_timeout_action, "zero")
        self.assertEqual((profile.stand_kp, profile.stand_kd), (55.0, 2.8))
        self.assertIsNotNone(profile.direction_corrector)
        self.assertTrue(profile.direction_corrector.enabled)

        inbox = MotionInputs()
        ctrl = BlindControl(profile, inbox, policy)
        self.addCleanup(ctrl.close)

        # Must run ONNX in the dedicated OS subprocess (zero GIL contention with 50 Hz SPI).
        self.assertIsNotNone(ctrl._inference_proc)
        self.assertEqual(ctrl.phase, PHASE_STAND_PREP)
        self.assertEqual(ctrl.current_gains(profile.kp, profile.kd), (55.0, 2.8))

        # Start from a realistic lying-down pose without any cmd_vel published yet.
        lying_policy_q = np.array([0.0, 0.45, 0.90, 0.0, -0.45, -0.90, 0.0, 0.45, 0.90, 0.0, -0.45, -0.90], dtype=np.float32)
        current_motor_q = (profile.zero + profile.sign * lying_policy_q).astype(np.float32)
        observed, latest = _make_feedback(profile.motor_ids, current_motor_q)
        ctrl.prime(observed, latest)
        self.assertTrue(ctrl.warmed)
        self.assertFalse(ctrl.needs_confirmed_observation())

        # Phase 1: STAND_PREP -> reaches pre_stand_motor_target
        for _ in range(ctrl.prep_total_steps):
            observed, latest = _make_feedback(profile.motor_ids, current_motor_q)
            targets = ctrl.propose(observed, latest)
            ctrl.confirm()
            current_motor_q = np.array([targets[m] for m in profile.motor_ids], dtype=np.float32)
        self.assertEqual(ctrl.phase, PHASE_STAND_RISE)
        np.testing.assert_allclose(current_motor_q, profile.pre_stand_motor_target, atol=1e-5)

        # Phase 2: STAND_RISE -> reaches stand_motor_target (= default_joint_angles)
        for _ in range(ctrl.rise_total_steps):
            observed, latest = _make_feedback(profile.motor_ids, current_motor_q)
            targets = ctrl.propose(observed, latest)
            ctrl.confirm()
            current_motor_q = np.array([targets[m] for m in profile.motor_ids], dtype=np.float32)
        self.assertEqual(ctrl.phase, PHASE_STAND_HOLD)
        np.testing.assert_allclose(current_motor_q, profile.stand_motor_target, atol=1e-5)

        # Phase 3: STAND_HOLD -> settles and waits for ~/start_policy
        for _ in range(6):
            observed, latest = _make_feedback(profile.motor_ids, current_motor_q)
            targets = ctrl.propose(observed, latest)
            ctrl.confirm()
        self.assertEqual(ctrl.phase, PHASE_STAND_HOLD)
        self.assertEqual(ctrl.current_gains(profile.kp, profile.kd), (55.0, 2.8))

        # Trigger ~/start_policy -> transitions into POLICY with isolated subprocess + 15-frame gain handoff
        inbox.request_policy_start()
        observed, latest = _make_feedback(profile.motor_ids, current_motor_q)
        last_hold = ctrl.propose(observed, latest)
        ctrl.confirm()
        self.assertEqual(ctrl.phase, PHASE_POLICY)
        self.assertTrue(ctrl.needs_confirmed_observation())

        # Post-confirm observation launches first subprocess ONNX inference (zero cmd because timeout_action=zero)
        ctrl.observe_confirmed(observed, latest)
        ctrl._inference_future.result(timeout=5.0)

        # Handoff frame: holds exact stand target and stand gains
        self.assertEqual(ctrl.propose(observed, latest), last_hold)
        self.assertEqual(ctrl.current_gains(profile.kp, profile.kd), (55.0, 2.8))
        ctrl.confirm()
        ctrl.observe_confirmed(observed, latest)
        ctrl._inference_future.result(timeout=5.0)

        # Next 15 active policy frames smoothly ramp gains from (55, 2.8) -> (40, 1.0)
        # while applying V3 lateral feedforward (+dvx when commanding right lateral vy=-0.20)
        inbox.command_received([0.0, -0.20, 0.0])
        prev_kp = 55.0
        for step in range(15):
            observed, latest = _make_feedback(profile.motor_ids, current_motor_q)
            targets = ctrl.propose(observed, latest)
            step_kp, step_kd = ctrl.current_gains(profile.kp, profile.kd)
            self.assertLess(step_kp, prev_kp)
            prev_kp = step_kp
            ctrl.confirm()
            current_motor_q = np.array([targets[m] for m in profile.motor_ids], dtype=np.float32)
            observed, latest = _make_feedback(profile.motor_ids, current_motor_q)
            ctrl.observe_confirmed(observed, latest)
            ctrl._inference_future.result(timeout=5.0)

        self.assertAlmostEqual(ctrl.current_gains(profile.kp, profile.kd)[0], 40.0, places=5)
        self.assertAlmostEqual(ctrl.current_gains(profile.kp, profile.kd)[1], 1.0, places=5)
        # V3 corrector must have injected positive forward compensation (+dvx > 0) for right lateral (-0.20 m/s)
        self.assertGreater(float(ctrl.last_effective_cmd[0]), 0.005)
        self.assertEqual(set(targets), set(MOTOR_IDS))

        # Delayed inference holds last confirmed target without disarming
        delayed = Future()
        ctrl._inference_future = delayed
        ctrl._ready_action = None
        last_confirmed = dict(zip(profile.motor_ids, map(float, ctrl.previous)))
        self.assertEqual(ctrl.propose(observed, latest), last_confirmed)
        ctrl.confirm()
        self.assertEqual(ctrl._inference_hold_steps, 1)


if __name__ == "__main__":
    unittest.main()
