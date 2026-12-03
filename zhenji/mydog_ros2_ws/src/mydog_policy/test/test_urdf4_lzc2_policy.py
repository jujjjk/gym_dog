# Copyright (c) 2026-2027 zh
"""验证实际部署模型与影子回放的输入、历史和关节目标合同。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from mydog_policy.urdf4_lzc2_policy import CAPTURE_FIELDS, ShadowPolicy, ShadowReplay


ASSETS = Path(__file__).resolve().parents[1] / "resource/urdf4_lzc2"


class Urdf4ShadowTests(unittest.TestCase):
    def test_real_model_shape_dtype_and_finite_check(self):
        policy = ShadowPolicy(ASSETS / "student.pt", ASSETS / "model_contract.json")
        public = torch.zeros((1, 1029), dtype=torch.float32)
        action = policy.infer(public)
        self.assertEqual(action.shape, (12,))
        self.assertTrue(np.isfinite(action).all())
        with self.assertRaisesRegex(ValueError, "shape"):
            policy.infer(public.expand(2, -1))
        with self.assertRaisesRegex(ValueError, "float32"):
            policy.infer(public.double())
        public[0, 0] = torch.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            policy.infer(public)

    def test_reject_incorrect_weight_hash_and_control_rate(self):
        contract = json.loads((ASSETS / "model_contract.json").read_text(encoding="utf-8"))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model_contract.json"
            path.write_text(json.dumps(dict(contract, dt=.025)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                ShadowPolicy(ASSETS / "student.pt", path)
            path.write_text(json.dumps(dict(contract, torchscript_sha256="0" * 64)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ShadowPolicy(ASSETS / "student.pt", path)

    def test_history_is_filled_once_then_advanced_newest_first(self):
        contract = json.loads((ASSETS / "model_contract.json").read_text(encoding="utf-8"))
        runner = ShadowReplay(contract)
        trace = {name: torch.zeros((2, width)) for name, width in CAPTURE_FIELDS.items()}
        trace["gyro"][:, 0] = torch.tensor([4., 8.])
        trace["joint_position"][:] = torch.from_numpy(runner.default)
        trace["phase"][:, 0] = torch.tensor([.25, .5])
        trace["extras"][:, 3] = torch.tensor([.12, .40])
        first = runner.observe(trace, 0)[0]
        second = runner.observe(trace, 1)[0]
        torch.testing.assert_close(first[:1020].reshape(20, 51)[:, 0], torch.ones(20))
        torch.testing.assert_close(second[:1020].reshape(20, 51)[:, 0], torch.tensor([2.] + [1.] * 19))
        torch.testing.assert_close(first[45:47], torch.tensor([1., 0.]), rtol=0., atol=1.e-6)
        torch.testing.assert_close(second[45:47], torch.tensor([0., -1.]), rtol=0., atol=1.e-6)
        torch.testing.assert_close(torch.stack((first[1023], second[1023])), torch.tensor([.12, .40]))

    def test_target_limits_acceleration_then_rate_without_overshooting(self):
        contract = json.loads((ASSETS / "model_contract.json").read_text(encoding="utf-8"))
        runner = ShadowReplay(contract)
        raw = np.full(12, 12., dtype=np.float32)
        step_one = runner.target(raw).copy()
        step_two = runner.target(raw).copy()
        np.testing.assert_allclose(step_one[:3] - runner.default[:3], [.024, .0312, .0384], rtol=0., atol=1.e-7)
        np.testing.assert_allclose(step_two[:3] - step_one[:3], [.040, .052, .064], rtol=0., atol=1.e-7)
        for _ in range(50):
            target = runner.target(raw)
        np.testing.assert_allclose(target, runner.default + 4. * runner.action_scale, rtol=0., atol=1.e-7)
