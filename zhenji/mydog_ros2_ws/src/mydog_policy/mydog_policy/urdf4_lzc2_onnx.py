# Copyright (c) 2026-2027 zh
"""按 URDF4 发布合同执行固定尺寸的 ONNX CPU 推理。"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .urdf4_lzc2_targets import JOINT_ORDER


INPUT = dict(name="public_obs", shape=[1, 1029], dtype="float32")
OUTPUT = dict(name="action", shape=[1, 12], dtype="float32")
PROVIDER = "CPUExecutionProvider"
OPSET = 17


class OnnxSession:
    """发布时按合同核验权重，固定使用单线程 CPU 推理。"""

    def __init__(self, model_path, expected_hash, input_shape):
        model = Path(model_path).read_bytes()
        self.model_sha256 = hashlib.sha256(model).hexdigest()
        if self.model_sha256 != expected_hash:
            raise ValueError("ONNX SHA-256 differs from the deployment contract")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(model, sess_options=options, providers=[PROVIDER])
        self.session.disable_fallback()
        if self.session.get_providers() != [PROVIDER]:
            raise ValueError("URDF4 policy requires the ONNX Runtime CPU execution provider")
        inputs = [(value.name, value.shape, value.type) for value in self.session.get_inputs()]
        outputs = [(value.name, value.shape, value.type) for value in self.session.get_outputs()]
        if inputs != [(INPUT["name"], input_shape, "tensor(float)")] or outputs != [(OUTPUT["name"], OUTPUT["shape"], "tensor(float)")]:
            raise ValueError("ONNX graph inputs or outputs differ from the fixed URDF4 contract")

    def infer(self, observation):
        if not np.isfinite(observation).all():
            raise ValueError("ONNX policy input contains NaN or Inf")
        action, = self.session.run([OUTPUT["name"]], {INPUT["name"]: observation})
        if list(action.shape) != OUTPUT["shape"] or action.dtype != np.float32 or not np.isfinite(action).all():
            raise ValueError("Expected a finite float32 ONNX action of shape (1, 12)")
        return action[0]


class OnnxPolicy(OnnxSession):
    """保持与独立 URDF4 控制器约定的策略顺序及浮点动作。"""

    def __init__(self, model_path, contract_path):
        from .urdf4_lzc2_policy import EXTRA_FIELDS, FRAME_FIELDS, SCHEMA

        self.model_path = Path(model_path)
        self.contract_path = Path(contract_path)
        self.contract = json.loads(self.contract_path.read_text(encoding="utf-8"))
        c = self.contract
        if (c["schema"] != SCHEMA or c["public_size"] != 1029 or c["frame_size"] != 51
                or c["input_shape"] != [None, 1029] or c["output_shape"] != [None, 12]
                or not math.isclose(c["dt"], .02, rel_tol=0., abs_tol=1.e-9)
                or c["actuator"]["control_dt_s"] != .02 or tuple(c["joint_order"]) != JOINT_ORDER
                or tuple(c["public_frame"]) != FRAME_FIELDS or tuple(c["public_extra"]) != EXTRA_FIELDS):
            raise ValueError("Unsupported URDF4 transition deployment contract")
        spec = c["onnx"]
        if (spec["input"] != INPUT or spec["output"] != OUTPUT or spec["opset"] != OPSET
                or spec["provider"] != PROVIDER or spec["intra_op_threads"] != 1 or spec["inter_op_threads"] != 1
                or spec["source_torchscript_sha256"] != c["torchscript_sha256"]):
            raise ValueError("Unsupported URDF4 ONNX CPU deployment contract")
        super().__init__(model_path, spec["sha256"], INPUT["shape"])

    def infer(self, public):
        import torch

        if list(public.shape) != INPUT["shape"] or public.dtype != torch.float32 or public.device.type != "cpu":
            raise ValueError("Expected a float32 CPU observation of shape (1, 1029)")
        observation = np.ascontiguousarray(public.detach().numpy())
        return super().infer(observation)
