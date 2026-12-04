# Copyright (c) 2026-2027 zh
"""用固定的 MuJoCo 轨迹验证发布 ONNX 的模型、线程和动作限幅合同。"""

import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import unittest

import numpy as np
import onnxruntime as ort
import torch

from mydog_policy.urdf4_lzc2_onnx import OnnxPolicy, PROVIDER
from mydog_policy.urdf4_lzc2_policy import CAPTURE_SCHEMA, LimiterParity, ShadowPolicy, inference_percentiles


PACKAGE = Path(__file__).resolve().parents[1]
ASSETS = PACKAGE / "resource/urdf4_lzc2"
CAPTURE = PACKAGE / "test/data/urdf4_lzc2_flat_omni.npz"
ACTION_ABS_TOLERANCE = 1.e-4
RS01_POSITION_LSB_RAD = (2. * 12.57) / 65535.


class Urdf4OnnxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.policy = OnnxPolicy(ASSETS / "student.onnx", ASSETS / "model_contract.json")

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_graph_runtime_guards(self):
        self.assertEqual(self.policy.session.get_providers(), [PROVIDER])
        options = self.policy.session.get_session_options()
        self.assertEqual((options.intra_op_num_threads, options.inter_op_num_threads), (1, 1))
        self.assertEqual(options.execution_mode, ort.ExecutionMode.ORT_SEQUENTIAL)
        public = torch.zeros((1, 1029), dtype=torch.float32)
        action = self.policy.infer(public)
        self.assertEqual(action.shape, (12,))
        self.assertEqual(action.dtype, np.float32)
        self.assertTrue(np.isfinite(action).all())
        with self.assertRaisesRegex(ValueError, "shape"):
            self.policy.infer(public.expand(2, -1))
        with self.assertRaisesRegex(ValueError, "float32"):
            self.policy.infer(public.double())
        public[0, 0] = torch.nan
        with self.assertRaisesRegex(ValueError, "NaN"):
            self.policy.infer(public)

    def test_atan2_on_the_vertical_axis(self):
        reference = ShadowPolicy(ASSETS / "student.pt", ASSETS / "model_contract.json")
        with np.load(CAPTURE, allow_pickle=False) as capture:
            public = torch.from_numpy(capture["public"][0].copy())[None]
        history = public[0, :20 * 51].view(20, 51)
        # 时钟 cos 为零，航向 cos-1 为 -1，两处 atan2 的 x 均为零。
        history[:, 45:47] = torch.tensor([1., 0.])
        history[:, 48:50] = torch.tensor([-1., -1.])
        np.testing.assert_allclose(self.policy.infer(public), reference.infer(public), rtol=0., atol=ACTION_ABS_TOLERANCE)

    def test_limiter_parity_rejects_a_real_target_offset(self):
        with np.load(CAPTURE, allow_pickle=False) as capture:
            actions = capture["action"][:50]
        limiter = LimiterParity(self.policy.contract)
        for action in actions:
            limiter.step(action, action + np.float32(.01))
        self.assertFalse(limiter.passed(limiter.report()))

    def test_identity_and_provider_are_required(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "contract.json"
            contract = json.loads((ASSETS / "model_contract.json").read_text(encoding="utf-8"))
            contract["onnx"]["sha256"] = "0" * 64
            path.write_text(json.dumps(contract), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                OnnxPolicy(ASSETS / "student.onnx", path)
            contract["onnx"]["provider"] = "CUDAExecutionProvider"
            path.write_text(json.dumps(contract), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ONNX CPU"):
                OnnxPolicy(ASSETS / "student.onnx", path)

    def test_reference_tie_order(self):
        functions = runpy.run_path(str(PACKAGE / "tools/urdf4_lzc2_export_onnx.py"))
        cpu_top8 = functions["cpu_top8"]
        random = torch.Generator().manual_seed(42)
        tied = torch.randint(0, 8, (200, 43), generator=random).float()
        continuous = torch.rand((200, 43), generator=random)
        for scores in torch.cat((tied, continuous, torch.ones(1, 43))):
            expected = torch.topk(scores, 8, largest=False, sorted=True).indices
            torch.testing.assert_close(cpu_top8(scores), expected)

    def test_replay_all_6000_frames(self):
        with np.load(CAPTURE, allow_pickle=False) as capture:
            self.assertEqual(capture["schema"].item(), CAPTURE_SCHEMA)
            self.assertEqual(capture["model_sha256"].item(), self.policy.contract["torchscript_sha256"])
            self.assertEqual(capture["checkpoint_sha256"].item(), self.policy.contract["checkpoint_sha256"])
            public, actions, targets = (capture[name] for name in ("public", "action", "target"))
            commands = capture["user_command"]
        self.assertEqual(public.shape, (6000, 1029))
        segments = 1 + int(np.any(np.diff(commands, axis=0) != 0., axis=1).sum())
        self.assertEqual(segments, 20)
        reference = ShadowPolicy(ASSETS / "student.pt", ASSETS / "model_contract.json")
        limiter = LimiterParity(self.policy.contract)
        action_error = np.empty((6000, 12))
        timings = np.empty((6000, 2))
        for i, row in enumerate(torch.from_numpy(public)):
            started = perf_counter_ns()
            ort_action = self.policy.infer(row[None])
            onnx_done = perf_counter_ns()
            ts_action = reference.infer(row[None])
            torch_done = perf_counter_ns()
            timings[i] = ((onnx_done - started) * 1.e-6, (torch_done - onnx_done) * 1.e-6)
            action_error[i] = np.abs(ort_action - ts_action)
            ts_target, _ = limiter.step(ts_action, ort_action)
            np.testing.assert_allclose(ts_action, actions[i], rtol=0., atol=2.e-5)
            np.testing.assert_allclose(ts_target, targets[i], rtol=0., atol=2.e-5)
        limiter_report = limiter.report()
        report = dict(
            mode="onnx_torchscript_offline_parity", frames=len(public), segments=segments,
            onnx_sha256=self.policy.model_sha256, source_torchscript_sha256=reference.model_sha256,
            ort_version=ort.__version__, torch_version=torch.__version__, cpu_threads_per_backend=1,
            action_max_abs_error=float(action_error.max()), action_abs_tolerance=ACTION_ABS_TOLERANCE,
            frames_above_2e_5_action=int(np.count_nonzero(action_error.max(axis=1) > 2.e-5)),
            **limiter_report,
            position_lsb_rad=RS01_POSITION_LSB_RAD,
            warmup_ticks=20, onnx_first_inference_ms=float(timings[0, 0]),
            torchscript_first_inference_ms=float(timings[0, 1]),
            onnx_warm_inference_ms=inference_percentiles(timings[20:, 0]),
            torchscript_warm_inference_ms=inference_percentiles(timings[20:, 1]),
        )
        print("ONNX_PARITY_REPORT " + json.dumps(report), flush=True)
        self.assertLessEqual(report["action_max_abs_error"], ACTION_ABS_TOLERANCE)
        self.assertTrue(limiter.passed(limiter_report), limiter_report)
