# Copyright (c) 2026-2027 zh
"""纯本体策略只使用机身 IMU、12 路电机反馈、速度指令和已确认动作。"""

import json
from pathlib import Path

import numpy as np

from .urdf4_lzc2_control import JointPolicyControl
from .urdf4_lzc2_onnx import OnnxSession
from .urdf4_lzc2_targets import JOINT_ORDER


FRAME_FIELDS = (
    'gyro*.25:3', 'gravity:3', 'command*[2,2,.25]:3', 'q-default:12', 'dq*.05:12',
    'previous_clipped_action:12',
)


class BlindOnnxPolicy(OnnxSession):
    def __init__(self, bundle):
        directory = Path(bundle)
        self.contract = json.loads((directory / 'model_contract.json').read_text(encoding='utf-8'))
        c = self.contract
        if (c['schema'] != 'urdf4_blind_v1' or c['public_size'] != 900 or c['frame_size'] != 45
                or c['history_length'] != 20 or tuple(c['public_frame']) != FRAME_FIELDS
                or tuple(c['joint_order']) != JOINT_ORDER or c['dt'] != .02
                or c['actuator']['control_dt_s'] != .02 or c['action_clip'] != 4.
                or c['normalization']['clip_actions'] != c['action_clip']):
            raise ValueError('Unsupported URDF4 blind deployment contract')
        super().__init__(directory / 'student.onnx', c['onnx']['sha256'], [1, 900])


class BlindControl(JointPolicyControl):
    """双板确认同一动作后，才推进观测历史、上一动作和限速器状态。"""

    def __init__(self, profile, inputs, policy):
        super().__init__(profile, inputs, policy)
        self.history = np.empty((20, 45), dtype=np.float32)
        self.candidate = np.empty_like(self.history)
        self.obs_limit = policy.contract['normalization']['clip_observations']

    def _preview(self, cmd, gyro, gravity, q, dq):
        frame = self.candidate[0]
        frame[:3] = gyro * .25
        frame[3:6] = gravity
        frame[6:9] = cmd * (2., 2., .25)
        frame[9:21] = q - self.motion.default
        frame[21:33] = dq * .05
        frame[33:] = self.previous_action
        np.clip(frame, -self.obs_limit, self.obs_limit, out=frame)
        self.candidate[1:] = frame if self.first_frame else self.history[:-1]
        return self.candidate.reshape(1, 900)

    def prime(self, observed, latest):
        cmd, gyro, rotation, q, dq, actual = self._proprioception(observed, latest)
        self._start(cmd, q, actual)
        self.first_frame = True
        if not self.warmed:
            public = self._preview(cmd, gyro, -rotation[2], q, dq)
            for _ in range(20):
                self.policy.infer(public)
            self.warmed = True

    def propose(self, observed, latest):
        cmd, gyro, rotation, q, dq, actual = self._proprioception(observed, latest)
        raw = self.policy.infer(self._preview(cmd, gyro, -rotation[2], q, dq))
        return self._targets(raw, actual)

    def confirm(self):
        super().confirm()
        self.history, self.candidate = self.candidate, self.history
        self.first_frame = False
