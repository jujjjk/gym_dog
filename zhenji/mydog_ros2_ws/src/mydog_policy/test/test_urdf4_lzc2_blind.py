# Copyright (c) 2026-2027 zh
"""离线验证纯本体输入、外部 ONNX 加载和双板确认后的状态推进。"""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from onnx import TensorProto, helper

from closed_loop.urdf4_motion import InputUnavailable
from mydog_policy.urdf4_lzc2_blind import BlindControl, BlindOnnxPolicy
from mydog_policy.urdf4_lzc2_control import MotionInputs
from mydog_policy.urdf4_lzc2_motion_config import MOTOR_IDS, MotionProfile


ASSETS = Path(__file__).resolve().parents[1] / 'resource/urdf4_lzc2'


def make_model(directory):
    # 用固定网络将横向命令广播到各关节，同时覆盖两个方向的动作裁剪。
    graph = helper.make_graph(
        [helper.make_node('Gather', ['public_obs', 'vy'], ['command'], axis=1),
         helper.make_node('Add', ['command', 'offset'], ['action'])], 'blind_fixture',
        [helper.make_tensor_value_info('public_obs', TensorProto.FLOAT, [1, 900])],
        [helper.make_tensor_value_info('action', TensorProto.FLOAT, [1, 12])],
        [helper.make_tensor('vy', TensorProto.INT64, [1], [7]),
         helper.make_tensor('offset', TensorProto.FLOAT, [12], [5., -5.] + [0.] * 10)])
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid('', 17)])
    payload = model.SerializeToString()
    (directory / 'student.onnx').write_bytes(payload)
    contract = json.loads((ASSETS / 'model_contract.json').read_text())
    contract.update(schema='urdf4_blind_v1', model_id='synthetic_blind', public_size=900, frame_size=45,
                    history_length=20, public_frame=contract['public_frame'][:6], dt=.02,
                    onnx={'sha256': hashlib.sha256(payload).hexdigest()})
    (directory / 'model_contract.json').write_text(json.dumps(contract))
    return contract


def make_profile(directory, contract):
    config = json.loads((ASSETS / 'motion_profile.example.json').read_text())
    config.update(model_id=contract['model_id'], calibration_reference='synthetic offline calibration',
                  kp=40., kd=1., torque_limit_nm=14., temperature_limit_c=60.)
    config['policy'] = dict(imu_mount_rpy_deg=[0., 0., 90.], imu_gyro_bias_rad_s=[.01, 0., 0.],
                            command_min=[-.3, -.2, -.6], command_max=[.5, .2, .6],
                            max_tilt_rad=.3, start_tolerance_rad=.12)
    for i, (joint, motor_id) in enumerate(zip(contract['joint_order'], reversed(MOTOR_IDS))):
        config['motors'][f'0x{motor_id:02X}'].update(
            joint=joint, sign=(-1)**i, zero_rad=.01*i, minimum_rad=-2., maximum_rad=2.,
            max_speed_rad_s=4., max_tracking_error_rad=.4)
    path = directory / 'profile.json'
    path.write_text(json.dumps(config))
    return MotionProfile(path, 'blind', contract)


class BlindControlTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        contract = make_model(self.directory)
        self.profile = profile = make_profile(self.directory, contract)
        self.inputs = MotionInputs()
        self.control = BlindControl(profile, self.inputs, BlindOnnxPolicy(self.directory))
        actual = profile.zero + profile.sign*self.control.motion.default
        values = {str(motor): [float(q), 2.] for motor, q in zip(profile.motor_ids, actual)}
        self.observed = dict(values=values, imu=dict(values=dict(gyro=[1.01, 0., 0.], quat=[1., 0., 0., 0.])))
        self.latest = {motor: dict(q=q, dq=2., torque=0., temperature=31.) for motor, q in zip(profile.motor_ids, actual)}
        self.inputs.command_received([0., 0., 0.])

    def test_history_and_motor_mapping_without_external_state(self):
        control = self.control
        control.prime(self.observed, self.latest)
        self.inputs.command_received([.2, .1, -.2])
        targets = control.propose(self.observed, self.latest)
        self.assertEqual(set(targets), set(MOTOR_IDS))
        self.assertEqual(self.profile.motor_ids, tuple(reversed(MOTOR_IDS)))
        expected = np.array([0., .25, 0., 0., 0., -1., .4, .2, -.05] + [0.]*12 + [.1, -.1]*6 + [0.]*12)
        np.testing.assert_allclose(control.candidate, np.tile(expected, (20, 1)), atol=1.e-6)
        self.assertEqual(control.propose(self.observed, self.latest), targets)
        np.testing.assert_array_equal(control.previous_action, np.zeros(12))
        np.testing.assert_array_equal(control.motion.joint_rate, np.zeros(12))
        control.confirm()
        np.testing.assert_allclose(control.previous_action, [4., -4.] + [.2]*10, atol=1.e-6)
        actual = self.profile.zero + self.profile.sign*control.motion.joint_target
        np.testing.assert_array_equal([targets[m] for m in self.profile.motor_ids], actual)
        self.inputs.command_received([0., -.1, 0.])
        control.propose(self.observed, self.latest)
        np.testing.assert_allclose(control.candidate[0, 6:9], [0., -.2, 0.])
        np.testing.assert_array_equal(control.candidate[0, 33:], control.previous_action)
        np.testing.assert_array_equal(control.candidate[1:], control.history[:-1])
        np.testing.assert_allclose(control.history[0], expected, atol=1.e-6)

    def test_identity_and_frame_contract(self):
        path = self.directory / 'model_contract.json'
        contract = json.loads(path.read_text())
        contract['onnx']['sha256'] = '0' * 64
        path.write_text(json.dumps(contract))
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            BlindOnnxPolicy(self.directory)
        contract['public_frame'].reverse()
        path.write_text(json.dumps(contract))
        with self.assertRaisesRegex(ValueError, 'blind deployment contract'):
            BlindOnnxPolicy(self.directory)

    def test_startup_and_tilt_use_local_feedback(self):
        self.inputs.command_received([.1, 0., 0.])
        with self.assertRaisesRegex(InputUnavailable, 'zero velocity'):
            self.control.prime(self.observed, self.latest)
        self.inputs.command_received([0., 0., 0.])
        self.observed['imu']['values']['quat'] = [np.cos(.2), np.sin(.2), 0., 0.]
        with self.assertRaisesRegex(RuntimeError, 'pitch/roll'):
            self.control.prime(self.observed, self.latest)
