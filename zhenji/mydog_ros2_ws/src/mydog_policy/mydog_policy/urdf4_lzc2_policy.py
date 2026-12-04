# Copyright (c) 2026-2027 zh
"""校验 URDF4 过渡策略合同，运行离线影子推理与逐帧回放。"""

import hashlib
import json
import math
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch


SCHEMA = "v4_transition_sequence_and_body_stability_v1"
CAPTURE_SCHEMA = "urdf4_lzc2_shadow_capture_v1"
JOINT_ORDER = tuple(f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR") for joint in ("hip", "thigh", "calf"))
FRAME_FIELDS = (
    "gyro*.25:3", "gravity:3", "command*[2,2,.25]:3", "q-default:12", "dq*.05:12",
    "previous_clipped_action:12", "clock_sin_cos:2", "stride_mean_yaw_error*4:1",
    "heading_sin_cos_minus1:2", "gait_enable:1",
)
EXTRA_FIELDS = ("motion_goal:3", "ramped_external_command:3", "localized_heading_frame_velocity:2", "motion_amplitude:1")
CAPTURE_FIELDS = {
    "gyro": 3, "gravity": 3, "shaped_command": 3, "joint_position": 12, "joint_velocity": 12,
    "previous_action": 12, "phase": 1, "yaw_rate_error_mean": 1, "heading_error": 1,
    "gait_enable": 1, "extras": 9, "user_command": 3, "public": 1029, "action": 12, "target": 12,
}


class ShadowPolicy:
    """仅执行 student 推理，输出为策略顺序的浮点动作。"""

    def __init__(self, model_path, contract_path):
        self.contract = json.loads(Path(contract_path).read_text(encoding="utf-8"))
        c = self.contract
        if (c["schema"] != SCHEMA or c["public_size"] != 1029 or c["frame_size"] != 51
                or c["input_shape"] != [None, 1029] or c["output_shape"] != [None, 12]
                or not math.isclose(c["dt"], .02, rel_tol=0., abs_tol=1.e-9)
                or c["actuator"]["control_dt_s"] != .02 or tuple(c["joint_order"]) != JOINT_ORDER
                or tuple(c["public_frame"]) != FRAME_FIELDS or tuple(c["public_extra"]) != EXTRA_FIELDS):
            raise ValueError("Unsupported URDF4 transition deployment contract")
        self.model_sha256 = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
        if self.model_sha256 != c["torchscript_sha256"]:
            raise ValueError("TorchScript SHA-256 differs from the deployment contract")
        self.model = torch.jit.load(str(model_path), map_location="cpu").eval()

    @torch.inference_mode()
    def infer(self, public):
        if public.shape != (1, 1029) or public.dtype != torch.float32 or not torch.isfinite(public).all():
            raise ValueError("Expected a finite float32 public observation of shape (1, 1029)")
        action = self.model(public)
        if action.shape != (1, 12) or action.dtype != torch.float32 or not torch.isfinite(action).all():
            raise ValueError("Expected a finite float32 policy action of shape (1, 12)")
        return action[0].numpy().copy()


class ShadowReplay:
    """从已对齐的回放信号重建观测历史及限速后的策略关节目标。"""

    def __init__(self, contract):
        norm = contract["normalization"]
        self.obs_limit = norm["clip_observations"]
        self.action_limit = norm["clip_actions"]
        scales = norm["obs_scales"]
        self.gyro_scale = scales["ang_vel"]
        self.command_scale = torch.tensor([scales["lin_vel"], scales["lin_vel"], scales["ang_vel"]])
        self.position_scale = scales["dof_pos"]
        self.velocity_scale = scales["dof_vel"]
        self.yaw_error_scale = scales["yaw_rate_error_mean"]
        self.default = np.array([contract["default_joint_angles"][name] for name in JOINT_ORDER], dtype=np.float32)
        joints = [name.split("_")[1] for name in JOINT_ORDER]
        actuator = contract["actuator"]
        self.action_scale = np.array([contract["control"]["action_scale_by_joint"][joint] for joint in joints], dtype=np.float32)
        self.rate_limit = np.array([actuator["target_rate_limit_rad_s"][joint] for joint in joints], dtype=np.float32)
        self.dt = np.float32(actuator["control_dt_s"])
        self.accel_step = np.array([actuator["target_acceleration_limit_rad_s2"][joint] for joint in joints], dtype=np.float32) * self.dt
        self.history = torch.empty((20, 51), dtype=torch.float32)
        self.first_frame = True
        self.joint_target = self.default.copy()
        self.joint_rate = np.zeros_like(self.joint_target)

    def observe(self, trace, tick):
        angle = (2. * math.pi) * trace["phase"][tick]
        heading = trace["heading_error"][tick]
        frame = torch.cat((
            trace["gyro"][tick] * self.gyro_scale,
            trace["gravity"][tick],
            trace["shaped_command"][tick] * self.command_scale,
            (trace["joint_position"][tick] - torch.from_numpy(self.default)) * self.position_scale,
            trace["joint_velocity"][tick] * self.velocity_scale,
            trace["previous_action"][tick],
            angle.sin(), angle.cos(),
            trace["yaw_rate_error_mean"][tick] * self.yaw_error_scale,
            heading.sin(), heading.cos() - 1., trace["gait_enable"][tick],
        ))
        if self.first_frame:
            self.history[:] = frame
            self.first_frame = False
        else:
            self.history = torch.roll(self.history, 1, 0)
            self.history[0] = frame
        public = torch.cat((self.history.flatten(), trace["extras"][tick])).unsqueeze(0)
        return public.clamp(-self.obs_limit, self.obs_limit)

    def preview_target(self, raw_action):
        clipped = np.clip(raw_action, -self.action_limit, self.action_limit)
        desired = self.default + self.action_scale * clipped
        error = desired - self.joint_target
        want = np.clip(error / self.dt, -self.rate_limit, self.rate_limit)
        delta = np.clip(want - self.joint_rate, -self.accel_step, self.accel_step)
        rate = np.clip(self.joint_rate + delta, -self.rate_limit, self.rate_limit)
        next_target = self.joint_target + self.dt * rate
        crossed = error * (desired - next_target) <= 0.
        return np.where(crossed, desired, next_target), np.where(crossed, np.float32(0.), rate)

    def target(self, raw_action):
        self.joint_target, self.joint_rate = self.preview_target(raw_action)
        return self.joint_target

    def one_step_residual(self, raw_action):
        clipped = np.clip(raw_action, -self.action_limit, self.action_limit)
        desired = self.default + self.action_scale * clipped
        want = np.clip((desired - self.joint_target) / self.dt, -self.rate_limit, self.rate_limit)
        delta = np.clip(want - self.joint_rate, -self.accel_step, self.accel_step)
        rate = np.clip(self.joint_rate + delta, -self.rate_limit, self.rate_limit)
        return np.abs(desired - (self.joint_target + self.dt * rate))


class LimiterParity:
    """比较两个推理后端各自驱动的限幅器。

    训练限幅器在一步到达时按剩余量符号决定是否保留目标速度，该符号可能只是 float32 舍入。
    因此同一状态下的单步目标须一致，独立运行时只允许在舍入并列处分叉并在有限周期内重新对齐。
    """

    TARGET_TOLERANCE_RAD = 2.e-5
    RATE_SPLIT_RAD_S = 1.e-3
    TIE_RESIDUAL_RAD = 1.e-6
    DIVERGENCE_TICK_LIMIT = 12

    def __init__(self, contract):
        self.reference, self.candidate = ShadowReplay(contract), ShadowReplay(contract)
        self.same_state_error = 0.
        self.free_error = []
        self.split_residual = []
        self.rate_violation = False

    def step(self, reference_action, candidate_action):
        ref, cand = self.reference, self.candidate
        ref_target, ref_rate = ref.preview_target(reference_action)
        same_state, _ = ref.preview_target(candidate_action)
        self.same_state_error = max(self.same_state_error, float(np.max(np.abs(same_state - ref_target))))
        synced = ((np.abs(cand.joint_target - ref.joint_target) <= self.TARGET_TOLERANCE_RAD)
                  & (np.abs(cand.joint_rate - ref.joint_rate) <= self.RATE_SPLIT_RAD_S))
        residual = np.minimum(ref.one_step_residual(reference_action), cand.one_step_residual(candidate_action))
        cand_target, cand_rate = cand.preview_target(candidate_action)
        split = synced & ((np.abs(cand_target - ref_target) > self.TARGET_TOLERANCE_RAD)
                          | (np.abs(cand_rate - ref_rate) > self.RATE_SPLIT_RAD_S))
        self.split_residual.extend(residual[split].tolist())
        self.rate_violation |= bool(np.any(np.abs(cand_target - cand.joint_target)
                                           > cand.dt * cand.rate_limit + self.TARGET_TOLERANCE_RAD))
        ref.joint_target, ref.joint_rate = ref_target, ref_rate
        cand.joint_target, cand.joint_rate = cand_target, cand_rate
        self.free_error.append(np.abs(cand_target - ref_target))
        return ref_target, cand_target

    def report(self):
        free = np.asarray(self.free_error).reshape(-1, 12)
        diverged = free > self.TARGET_TOLERANCE_RAD
        runs = [len(run) for axis in diverged.T for run in "".join("1" if v else "0" for v in axis).split("0") if run]
        return dict(
            same_state_joint_target_max_abs_error_rad=self.same_state_error,
            target_abs_tolerance_rad=self.TARGET_TOLERANCE_RAD,
            free_running_joint_target_max_abs_error_rad=float(free.max(initial=0.)),
            free_running_joint_target_max_abs_error_rad_by_axis=dict(
                zip(JOINT_ORDER, free.max(axis=0, initial=0.).tolist())),
            limiter_state_splits=len(self.split_residual),
            max_one_step_residual_at_split_rad=float(max(self.split_residual, default=0.)),
            tie_residual_tolerance_rad=self.TIE_RESIDUAL_RAD,
            max_divergence_ticks=max(runs, default=0), divergence_tick_limit=self.DIVERGENCE_TICK_LIMIT,
            diverged_at_end=bool(len(free) and diverged[-1].any()),
            rate_limit_respected=not self.rate_violation,
        )

    def passed(self, report):
        return (report["same_state_joint_target_max_abs_error_rad"] <= self.TARGET_TOLERANCE_RAD
                and report["max_one_step_residual_at_split_rad"] <= self.TIE_RESIDUAL_RAD
                and report["max_divergence_ticks"] <= self.DIVERGENCE_TICK_LIMIT
                and not report["diverged_at_end"] and report["rate_limit_respected"])


def inference_percentiles(samples_ms):
    percentiles = (0, 1, 5, 50, 95, 99, 99.9, 100)
    names = ("min", "p1", "p5", "p50", "p95", "p99", "p99_9", "max")
    return dict(zip(names, np.percentile(samples_ms, percentiles).tolist()))


def replay(model_path, contract_path, capture_path):
    """验证一条从复位开始的连续回放，不接触通信设备。"""
    return replay_with_policy(ShadowPolicy(model_path, contract_path), capture_path)


def replay_with_policy(policy, capture_path, *, action_atol=2.e-5):
    """用同一份来源动作核验当前推理后端的观测、动作与限幅目标。"""
    runner = ShadowReplay(policy.contract)
    reference_hash = policy.contract['torchscript_sha256']
    with np.load(capture_path, allow_pickle=False) as capture:
        if (capture["schema"].item() != CAPTURE_SCHEMA or capture["model_sha256"].item() != reference_hash
                or capture["checkpoint_sha256"].item() != policy.contract["checkpoint_sha256"]):
            raise ValueError("Replay schema, model or checkpoint SHA-256 mismatch")
        count = len(capture["gyro"])
        if count == 0:
            raise ValueError("Replay must contain at least one control tick")
        trace = {}
        for name, width in CAPTURE_FIELDS.items():
            values = capture[name]
            if values.shape != (count, width) or values.dtype != np.float32 or not np.isfinite(values).all():
                raise ValueError(f"Invalid replay field {name}: expected finite float32 ({count}, {width})")
            trace[name] = torch.from_numpy(values)

    expected_previous = torch.cat((torch.zeros((1, 12)), trace["action"][:-1].clamp(-runner.action_limit, runner.action_limit)))
    previous_error = float((trace["previous_action"] - expected_previous).abs().max())
    errors = np.empty((count, 3), dtype=np.float64)
    inference_ms = np.empty(count, dtype=np.float64)
    limiter = LimiterParity(policy.contract)
    for tick in range(count):
        public = runner.observe(trace, tick)
        started = perf_counter_ns()
        action = policy.infer(public)
        inference_ms[tick] = (perf_counter_ns() - started) * 1.e-6
        recorded = trace["action"][tick].numpy()
        reference_target, _ = limiter.step(recorded, action)
        errors[tick] = (
            float((public[0] - trace["public"][tick]).abs().max()),
            np.max(np.abs(action - recorded)),
            np.max(np.abs(reference_target - trace["target"][tick].numpy())),
        )
    public_error, action_error, target_error = errors.max(axis=0).tolist()
    limiter_report = limiter.report()
    if (action_error > action_atol or max(public_error, target_error, previous_error) > 2.e-5
            or not limiter.passed(limiter_report)):
        raise ValueError(f"Replay parity failed: public={public_error}, action={action_error}, "
                         f"target_rad={target_error}, previous_action={previous_error}, limiter={limiter_report}")
    segments = int((trace["user_command"][1:] != trace["user_command"][:-1]).any(dim=1).sum()) + 1
    warmup_ticks = min(20, count - 1)
    return dict(mode="offline_shadow_replay", model_sha256=policy.model_sha256, frames=count, segments=segments,
                reference_torchscript_sha256=reference_hash,
                duration_s=count * policy.contract["actuator"]["control_dt_s"],
                public_max_abs_error=public_error, action_max_abs_error=action_error,
                joint_target_max_abs_error_rad=target_error, previous_action_max_abs_error=previous_error,
                limiter=limiter_report,
                abs_tolerance=2.e-5, action_abs_tolerance=action_atol, inference_ms=inference_percentiles(inference_ms),
                first_inference_ms=float(inference_ms[0]), warmup_ticks=warmup_ticks,
                inference_after_warmup_ms=inference_percentiles(inference_ms[warmup_ticks:]),
                torch_threads=torch.get_num_threads())
