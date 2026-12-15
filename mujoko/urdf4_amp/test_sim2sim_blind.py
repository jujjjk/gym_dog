# Copyright (c) 2026-2027 zh
"""
内容：
    核对纯本体仿真的历史、保持拍、低姿初始化和支撑指标。

用法：
    python mujoko/urdf4_amp/test_sim2sim_blind.py
"""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from sim2sim import ROOT, prepare_scene
from sim2sim_blind import BlindSim, URDF, support_metrics


class ActionFixture:
    """用固定动作隔离测试执行器和历史。"""

    def run(self, outputs, inputs):
        self.public = inputs["public_obs"]
        return [np.ones((1, 12), dtype=np.float32)]


class TestBlindSim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = tempfile.TemporaryDirectory()
        folder = Path(cls.scene.name)
        base = ROOT / "zhenji/mydog_ros2_ws/src/mydog_policy/resource/urdf4_lzc2/model_contract.json"
        contract = json.loads(base.read_text())
        metadata = json.loads((URDF.parents[1] / "source.json").read_text())
        contract.update(urdf=str(URDF), urdf_sha256=metadata["training_urdf_sha256"],
                        initial_root=[0., 0., .30, 1., 0., 0., 0.], physics_dt_s=.0025)
        contract["training_settings"]["init_state"] = dict(
            low_pose=[0., -.16428, .78031, 0., .16428, -.78031] * 2, low_height=.212)
        (folder / "contract.json").write_text(json.dumps(contract))
        prepare_scene(folder)

    @classmethod
    def tearDownClass(cls):
        cls.scene.cleanup()

    def setUp(self):
        self.actor = ActionFixture()
        self.sim = BlindSim(self.scene.name, policy=self.actor)

    def test_first_frame_and_hold(self):
        sim = self.sim
        sim.initialize("flat", rise=False, disturbed=False, seed=1)
        sim.command[:] = [.2, -.1, .4]
        sim.hold_probability = 1.
        sim.advance()
        self.assertFalse(sim.held)
        expected = np.zeros(45, dtype=np.float32)
        expected[5:9] = [-1., .4, -.2, .1]
        np.testing.assert_allclose(self.actor.public, np.tile(expected, (1, 20)), atol=1.e-6)
        target, rate = sim.target.copy(), sim.rate.copy()
        self.assertGreater(float(np.max(np.abs(rate))), 0.)
        sim.command[:] = 0.
        sim.advance()
        self.assertTrue(sim.held)
        self.assertEqual(sim.policy_tick, 2)
        np.testing.assert_array_equal(sim.target, target)
        np.testing.assert_array_equal(sim.rate, rate)
        np.testing.assert_array_equal(sim.action, np.ones(12))
        np.testing.assert_array_equal(sim.history[0, 33:], sim.action)
        np.testing.assert_array_equal(sim.history[0, 6:9], np.zeros(3))
        np.testing.assert_allclose(sim.history[1], expected, atol=1.e-6)
        sim.advance()
        self.assertFalse(sim.held)
        self.assertEqual(self.actor.public.dtype, np.float32)

    def test_low_pose_actuator_reset(self):
        sim = self.sim
        sim.initialize("flat", rise=True, disturbed=False, seed=1)
        self.assertAlmostEqual(float(sim.m.body_mass.sum()), 13.25, places=6)
        self.assertAlmostEqual(sim.d.qpos[2], .212)
        np.testing.assert_allclose(sim.d.qpos[sim.qa], sim.target)
        np.testing.assert_array_equal(sim.response, sim.target)
        np.testing.assert_array_equal(sim.delay, np.tile(sim.target, (len(sim.delay), 1)))
        np.testing.assert_array_equal(sim.rate, np.zeros(12))

    def test_support_anchor_restarts_at_touchdown(self):
        contact = np.array([[1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0], [1, 0, 0, 1],
                            [1, 0, 1, 0], [0, 0, 0, 0]], dtype=bool)
        feet = np.zeros((len(contact), 4, 2))
        feet[1, 0, 0] = .01
        feet[3:, 0, 0] = .2
        metrics = support_metrics(contact, feet, .02)
        self.assertEqual(metrics["diagonal_alternations"], 2)
        self.assertAlmostEqual(metrics["stance_slip_peak_m"], .01)
        self.assertAlmostEqual(metrics["flight_s"], .02)
        self.assertAlmostEqual(metrics["illegal_support_s"], .04)


if __name__ == "__main__":
    unittest.main()
