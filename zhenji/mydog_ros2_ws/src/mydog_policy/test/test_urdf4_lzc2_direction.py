# Copyright (c) 2026-2027 zh
"""验证 V3 外围方向修正模块与冻结 model_2400 实机部署包的契约、幂等性与安全门控。"""

import math
from pathlib import Path
import unittest

import numpy as np

from mydog_policy.observation_pipeline import quaternion_matrix
from mydog_policy.urdf4_lzc2_blind import BlindControl, BlindOnnxPolicy
from mydog_policy.urdf4_lzc2_control import MotionInputs
from mydog_policy.urdf4_lzc2_direction import DirectionCorrector, DirectionCorrectorConfig
from mydog_policy.urdf4_lzc2_motion_config import MOTOR_IDS, MotionProfile


BUNDLE = Path(__file__).resolve().parents[1] / 'resource/urdf4_graceful_2400'


class DirectionCorrectorUnitTests(unittest.TestCase):
    def test_disabled_passthrough(self):
        dc = DirectionCorrector(DirectionCorrectorConfig(enabled=False))
        for cmd in ((0.8, 0.0, 0.0), (0.0, -0.35, 0.0), (0.15, -0.08, 0.0)):
            out, st = dc.preview(cmd, gyro_xyz=(0.1, -0.2, 0.3), gravity_xyz=(0.0, 0.0, -1.0))
            dc.commit(st)
            np.testing.assert_allclose(out, np.asarray(cmd, dtype=np.float32), atol=1e-7)

    def test_3d_imu_yaw_projection_sign(self):
        # 绕世界 Z 轴以 +1 rad/s 旋转，同时机身有 +15 deg 横滚角（roll > 0）：
        # 世界角速度 (0, 0, 1) 投影到机身系为 (0, sin(roll), cos(roll))；
        # 重力 (0, 0, -1) 投影到机身系为 -rotation[2] = (0, -sin(roll), -cos(roll))。
        roll = math.radians(15.0)
        q_wxyz = [math.cos(roll / 2.0), math.sin(roll / 2.0), 0.0, 0.0]
        R = quaternion_matrix(q_wxyz)
        gravity = -R[2]
        gyro_body = R.T @ np.array([0.0, 0.0, 1.0])
        dc = DirectionCorrector(DirectionCorrectorConfig(heading_hold_enabled=False))
        dc.step((0.5, 0.0, 0.0), dt=0.02, gyro_xyz=gyro_body, gravity_xyz=gravity)
        # 1 tick (0.02s) @ +1.0 rad/s => yaw_est 应精确等于 +0.02 rad
        self.assertAlmostEqual(dc.yaw_est, 0.02, places=6)

    def test_continuous_speed_change_preserves_yaw_ref_and_turn_releases(self):
        dc = DirectionCorrector()
        dc.step((0.18, 0.0, 0.0), dt=0.02, gyro_xyz=(0.0, 0.0, 0.0), gravity_xyz=(0.0, 0.0, -1.0))
        ref0 = dc.yaw_ref
        for _ in range(25):
            out = dc.step((0.80, 0.0, 0.0), dt=0.02, gyro_xyz=(0.0, 0.0, 0.05), gravity_xyz=(0.0, 0.0, -1.0))
        self.assertEqual(dc.yaw_ref, ref0)
        self.assertLess(out[2], -0.02)
        dc.step((0.0, 0.0, 0.6), dt=0.02, gyro_xyz=(0.0, 0.0, 0.6), gravity_xyz=(0.0, 0.0, -1.0))
        self.assertEqual(dc.hold_wz, 0.0)

    def test_real_model_2400_bundle_and_transactional_blind_control(self):
        policy = BlindOnnxPolicy(BUNDLE)
        self.assertEqual(policy.contract['model_id'], 'urdf4_blind_2400_9d3f4e52e29c')
        for pname in ('motion_profile.real_rs01.json', 'motion_profile.real_rs01_full.json'):
            profile = MotionProfile(BUNDLE / pname, 'blind', policy.contract)
            self.assertIsNotNone(profile.direction_corrector)
            self.assertTrue(profile.direction_corrector.enabled)

        import json as _json, tempfile as _tempfile
        _raw = _json.loads((BUNDLE / 'motion_profile.real_rs01.json').read_text(encoding='utf-8'))
        self.assertTrue(_raw['policy']['stand_up']['enabled'])
        _raw['policy']['stand_up']['enabled'] = False
        _tmp = _tempfile.TemporaryDirectory()
        self.addCleanup(_tmp.cleanup)
        _p = Path(_tmp.name) / 'profile_sync.json'
        _p.write_text(_json.dumps(_raw), encoding='utf-8')
        profile = MotionProfile(_p, 'blind', policy.contract)
        inputs = MotionInputs()
        control = BlindControl(profile, inputs, policy)
        actual = profile.zero + profile.sign * control.motion.default
        values = {str(m): [float(q), 0.0] for m, q in zip(profile.motor_ids, actual)}
        observed = dict(values=values, imu=dict(values=dict(gyro=[0.0114, 0.0, 0.05], quat=[1.0, 0.0, 0.0, 0.0])))
        latest = {m: dict(q=float(q), dq=0.0, torque=0.0, temperature=32.0) for m, q in zip(profile.motor_ids, actual)}
        inputs.command_received([0.0, 0.0, 0.0])
        control.prime(observed, latest)
        self.assertEqual(control.corrector.yaw_est, 0.0)

        # 右移指令触发 V3 向前补偿 (dvx > 0) 与航向抑制；重复 propose() 必须完全幂等且不推进已提交状态
        inputs.command_received([0.0, -0.25, 0.0])
        t1 = control.propose(observed, latest)
        eff1 = control.last_effective_cmd.copy()
        self.assertEqual(set(t1), set(MOTOR_IDS))
        self.assertGreater(eff1[0], 0.0)
        self.assertEqual(control.corrector.yaw_est, 0.0)  # confirm() 前不推进
        t2 = control.propose(observed, latest)
        self.assertEqual(t1, t2)
        np.testing.assert_array_equal(eff1, control.last_effective_cmd)

        control.confirm()
        self.assertGreater(control.corrector.yaw_est, 0.0)


if __name__ == '__main__':
    unittest.main()
