# Copyright (c) 2026-2027 zh
"""核对生成源码、向量合同及主动运行器的变速与拖滑状态。"""

import json
from pathlib import Path
import runpy
import unittest

import numpy as np
import torch

from mydog_policy import urdf4_lzc2_formulas
from mydog_policy.urdf4_lzc2_runtime import TransitionRuntime, TransitionSensors


PACKAGE = Path(__file__).resolve().parents[1]
CONTRACT = PACKAGE / "resource/urdf4_lzc2/model_contract.json"


class Urdf4TransitionRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
        q = [self.contract["default_joint_angles"][name] for name in self.contract["joint_order"]]
        half_yaw = np.sqrt(.5)
        self.sensors = TransitionSensors(np.zeros(2), np.array([0., 0., half_yaw, half_yaw]), np.zeros(3),
                                         np.zeros(3), np.array([0., 0., -1.]), np.array(q), np.zeros(12),
                                         np.ones(4, dtype=bool), np.zeros((4, 2)), np.full(4, 24.))
        self.action = np.zeros(12, dtype=np.float32)

    def test_release_formulas_match_the_shared_sources(self):
        source = Path(__file__).resolve().parents[5] / "unitree_rl_gym/legged_gym/envs/urdf4"
        generate = runpy.run_path(str(PACKAGE / "tools/urdf4_lzc2_export_runtime.py"))["generate"]
        self.assertEqual(generate(source), Path(urdf4_lzc2_formulas.__file__).read_text(encoding="utf-8"))

    def test_cold_start_and_missing_signals(self):
        runtime = TransitionRuntime(self.contract, self.sensors)
        public = runtime.observe(self.sensors, (.3, 0., 0.), self.action)
        self.assertEqual(public.shape, (1, 1029))
        self.assertEqual(public.dtype, torch.float32)
        self.assertFalse(runtime.gait_enabled.item())
        torch.testing.assert_close(public[0, :1020].reshape(20, 51), public[0, :51].expand(20, 51))
        with self.assertRaisesRegex(ValueError, "NaN"):
            runtime.observe(self.sensors._replace(foot_load=np.full(4, np.nan)), (.3, 0., 0.), self.action)
        with self.assertRaisesRegex(ValueError, "quaternion"):
            runtime.observe(self.sensors._replace(quaternion_xyzw=np.zeros(4)), (.3, 0., 0.), self.action)

    def test_sideways_speed_change_preserves_the_entry_line(self):
        runtime = TransitionRuntime(self.contract, self.sensors)
        for _ in range(90):
            runtime.observe(self.sensors, (-.3, 0., 0.), self.action)
        entry = self.sensors._replace(position_xy=np.array([.1, .2]))
        runtime.observe(entry, (0., .10, 0.), self.action)
        self.assertTrue(runtime.lateral_tracking.active.item())
        later = entry._replace(position_xy=np.array([.3, .25]))
        for _ in range(23):
            runtime.observe(later, (0., -.20, 0.), self.action)
        torch.testing.assert_close(runtime.lateral_tracking.origin[0], torch.tensor([.1, .2]))
        self.assertLess(abs(float(runtime.external_commands[0, 0])), 1.e-4)

    def test_loaded_moving_rear_foot_triggers_recovery(self):
        runtime = TransitionRuntime(self.contract, self.sensors)
        foot_velocity = np.array([[0., 0.], [0., 0.], [1., 0.], [1., 0.]])
        loaded_swing = self.sensors._replace(foot_velocity_xy=foot_velocity)
        found = False
        for _ in range(300):
            runtime.observe(loaded_swing, (.50, 0., 0.), self.action)
            if runtime.drag_recovery.remaining.item() > 0:
                found = True
                break
        self.assertTrue(found)
        self.assertLessEqual(float(runtime.commands[0, 0]), np.float32(runtime.drag_recovery.forward_cap))
