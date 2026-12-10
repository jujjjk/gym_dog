# Copyright (c) 2026-2027 zh
"""覆盖电机点动、策略校准、数据超时和提交前后的控制状态。"""

import json
from pathlib import Path
import tempfile
from time import monotonic_ns
import unittest

import numpy as np

from closed_loop.urdf4_motion import InputUnavailable
from mydog_policy.urdf4_lzc2_control import JogControl, JointControl, MotionInputs, PolicyControl
from mydog_policy.urdf4_lzc2_motion_config import MOTOR_IDS, MotionProfile
from mydog_policy.urdf4_lzc2_motion_node import parse_joint_targets
from mydog_policy.urdf4_lzc2_onnx import OnnxPolicy


MODELS = Path(__file__).resolve().parents[1]/'resource/urdf4_lzc2'


def make_feedback(q):
    observed = {'values': {str(m): [float(v), 0.] for m, v in zip(MOTOR_IDS, q)},
                'imu': {'values': {'gyro': [0., 0., 0.], 'quat': [1., 0., 0., 0.]}}}
    latest = {m: {'q': float(v), 'dq': 0., 'torque': 0., 'temperature': 30.} for m, v in zip(MOTOR_IDS, q)}
    return observed, latest


class MotionControlTests(unittest.TestCase):
    def test_relative_jog_without_profile_limits_step_and_only_updates_selected_target(self):
        inbox = MotionInputs()
        jog = JogControl(0x32, inbox)
        observed, latest = make_feedback(np.linspace(.1, .4, 12))
        inbox.command_received([.02])
        with self.assertRaises(InputUnavailable):
            jog.prime(observed, latest)
        inbox.command_received([0.])
        jog.prime(observed, latest)
        latest[0x32]['q'] += .06
        jog.prime(observed, latest)
        self.assertEqual(jog.propose(observed, latest)[0x32], latest[0x32]['q'])
        inbox.command_received([.05])
        first = jog.propose(observed, latest)
        self.assertAlmostEqual(first[0x32], latest[0x32]['q']+.003)
        self.assertEqual(first, jog.propose(observed, latest))
        self.assertTrue(all(first[m] == latest[m]['q'] for m in MOTOR_IDS if m != 0x32))
        jog.confirm()
        self.assertAlmostEqual(jog.propose(observed, latest)[0x32], latest[0x32]['q']+.006)
        inbox.command_received([.051])
        with self.assertRaisesRegex(ValueError, 'relative travel'):
            jog.propose(observed, latest)

    def test_requires_fresh_state_in_same_monotonic_clock(self):
        inbox = MotionInputs()
        stamp = monotonic_ns() // 1000
        data = [stamp, 0., 0., 0., 0., 0., 1., 0., 0., 0., *([1.]*4), *([0.]*8), *([30.]*4)]
        inbox.state_received(data)
        self.assertEqual(inbox.matching_state(stamp*1000, 1).size, 25)
        with self.assertRaisesRegex(InputUnavailable, 'not aligned'):
            inbox.matching_state(stamp*1000+35_000_000, 10_000_000)
        with self.assertRaisesRegex(ValueError, 'did not advance'):
            inbox.state_received(data)

    def _profile(self, mode, state_source='topic', stand_up_enabled=False, command_timeout_action='fault'):
        contract = json.loads((MODELS/'model_contract.json').read_text())
        data = json.loads((MODELS/'motion_profile.example.json').read_text())
        data.update(calibration_reference='synthetic offline fixture', kp=15, kd=1,
                    torque_limit_nm=5, temperature_limit_c=50)
        data['policy'].update(imu_mount_rpy_deg=[0.]*3, imu_gyro_bias_rad_s=[0.]*3,
                              state_source=state_source,
                              command_timeout_action=command_timeout_action,
                              stand_up={'enabled': stand_up_enabled, 'prep_duration_s': 0.3, 'rise_duration_s': 0.5,
                                        'hold_s': 0.04, 'hip_first_fraction': 0.35, 'settle_joint_speed_rad_s': 0.3,
                                        'use_nominal_stand_target': True, 'kp': 50.0, 'kd': 1.5,
                                        'auto_start_policy': False},
                              command_min=[-.3, -.2, -.6], command_max=[.5, .2, .6], max_tilt_rad=.3,
                              start_tolerance_rad=.12, state_skew_ms=10.,
                              state_topic='/fixture/estimator' if state_source == 'topic' else '')
        for joint, motor in zip(contract['joint_order'], data['motors'].values()):
            motor.update(joint=joint, sign=-1, zero_rad=.1, minimum_rad=-2., maximum_rad=2.,
                         max_speed_rad_s=4., max_tracking_error_rad=.4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'profile.json'
            path.write_text(json.dumps(data))
            return MotionProfile(path, mode, contract)

    def test_joint_requires_all_ids_and_bounds_target_from_measured_position(self):
        profile, inbox = self._profile('joint'), MotionInputs()
        control = JointControl(profile, inbox)
        labels = [f'0x{i:02X}' for i in reversed(MOTOR_IDS)]
        reverse = np.linspace(.2, .5, 12)
        inbox.command_received(parse_joint_targets(labels, reverse, MOTOR_IDS))
        observed, latest = make_feedback([0.]*12)
        control.prime(observed, latest)
        self.assertAlmostEqual(control.propose(observed, latest)[0x11], .08)
        with self.assertRaises(ValueError):
            parse_joint_targets(labels[:-1]+[labels[0]], reverse, MOTOR_IDS)

    def test_live_policy_uses_its_actual_model_and_commits_action_after_confirmation(self):
        import torch

        torch.set_num_threads(1)
        profile, inbox = self._profile('policy'), MotionInputs()
        policy = OnnxPolicy(MODELS/'student.onnx', MODELS/'model_contract.json')
        control = PolicyControl(profile, inbox, policy)
        actual = profile.zero+profile.sign*control.motion.default
        observed, latest = make_feedback(actual)
        stamp = monotonic_ns() // 1000
        observed['reference_ns'] = stamp*1000
        packet = [stamp, 0., 0., 0., 0., 0., 1., 0., 0., 0., *([1.]*4), *([0.]*8), *([30.]*4)]
        inbox.command_received([0., 0., 0.])
        inbox.state_received(packet)
        control.prime(observed, latest)
        stamp = monotonic_ns() // 1000
        packet[0] = stamp
        observed['reference_ns'] = stamp*1000
        inbox.state_received(packet)
        inbox.command_received([0., 0., 0.])
        targets = control.propose(observed, latest)
        self.assertEqual(set(targets), set(MOTOR_IDS))
        self.assertTrue(np.all(control.previous_action == 0.))
        self.assertTrue(np.any(np.abs(control.pending[2]) > 0.))
        control.confirm()
        np.testing.assert_array_equal(control.previous_action, control.pending[2])

    def test_onboard_policy_runs_without_external_state_topic_and_commits_on_confirm(self):
        import torch

        torch.set_num_threads(1)
        profile, inbox = self._profile('policy', state_source='onboard'), MotionInputs()
        policy = OnnxPolicy(MODELS/'student.onnx', MODELS/'model_contract.json')
        control = PolicyControl(profile, inbox, policy)
        actual = profile.zero + profile.sign * control.motion.default
        observed, latest = make_feedback(actual)
        inbox.command_received([0., 0., 0.])
        control.prime(observed, latest)
        inbox.command_received([0., 0., 0.])
        targets = control.propose(observed, latest)
        self.assertEqual(set(targets), set(MOTOR_IDS))
        self.assertIsNotNone(control.pending_estimate)
        control.confirm()
        self.assertIsNone(control.pending_estimate)
        np.testing.assert_array_equal(control.previous_action, control.pending[2])
