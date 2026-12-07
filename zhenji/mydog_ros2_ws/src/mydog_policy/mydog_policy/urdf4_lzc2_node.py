# Copyright (c) 2026-2027 zh
"""运行 URDF4 LZC2 模型核验、离线影子回放或真机只读诊断。"""

import json
from pathlib import Path


def run_diagnostic(mode, model_dir, capture, *, speed_hz, gap_us, samples, imu_device):
    if mode == 'read_only':
        from closed_loop.urdf4_readonly import read_only

        detail = read_only(speed_hz=speed_hz, gap_us=gap_us, samples=samples, imu_device=imu_device)
    elif mode == 'check':
        from .urdf4_lzc2_onnx import OnnxPolicy

        policy = OnnxPolicy(model_dir / 'student.onnx', model_dir / 'model_contract.json')
        contract = policy.contract
        detail = {key: contract[key] for key in ('model_id', 'checkpoint_sha256', 'onnx', 'dt')}
        detail['motion_needs_site_validation'] = contract['deployment']['motion_needs_site_validation']
    elif mode == 'shadow_replay':
        if not capture:
            raise ValueError('shadow_replay requires a recorded observation capture')
        import torch
        from .urdf4_lzc2_onnx import OnnxPolicy
        from .urdf4_lzc2_policy import replay_with_policy

        torch.set_num_threads(1)
        policy = OnnxPolicy(model_dir / 'student.onnx', model_dir / 'model_contract.json')
        # 动作采用归一化单位，目标角仍按弧度的原验收阈值核对。
        detail = replay_with_policy(policy, Path(capture), action_atol=1.e-4)
    else:
        raise PermissionError('Diagnostic modes: check, shadow_replay, read_only. Use the active motion entry point to drive motors.')
    return {'mode': mode, 'motion_enabled': False, 'detail': detail}


def main():
    import rclpy
    from ament_index_python.packages import get_package_share_directory
    from rclpy.node import Node

    rclpy.init()
    node = Node('mydog_urdf4_lzc2')
    try:
        params = node.declare_parameters('', [
            ('mode', 'check'), ('capture', ''), ('report', ''), ('speed_hz', 10_000_000),
            ('gap_us', 80), ('samples', 1), ('imu_device', '/dev/myimu'),
        ])
        values = {param.name: param.value for param in params}
        models = Path(get_package_share_directory('mydog_policy')) / 'models' / 'urdf4_lzc2'
        report = values.pop('report')
        result = run_diagnostic(model_dir=models, **values)
        payload = json.dumps(result, indent=2, allow_nan=False)
        if report:
            with Path(report).open('x', encoding='utf-8') as output:
                output.write(payload + '\n')
        node.get_logger().info(payload)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
