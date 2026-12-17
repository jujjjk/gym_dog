# Copyright (c) 2026-2027 zh
"""启动 LZC2 主动电机控制，接收关节目标或全向运动指令（支持 policy 与 blind 纯本体模式 + 自主起立）。"""

from contextlib import ExitStack
import json
from pathlib import Path
from threading import Event, Thread


def parse_joint_targets(names, positions, motor_ids):
    targets = {int(name, 0): position for name, position in zip(names, positions)}
    if len(names) != len(motor_ids) or len(positions) != len(motor_ids) or set(targets) != set(motor_ids):
        raise ValueError('Joint command must contain all twelve named motor positions exactly once')
    return [targets[motor_id] for motor_id in motor_ids]


def _subscriptions(node, mode, stop, inputs, motor_ids, state_topic):
    from geometry_msgs.msg import Twist
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Empty, Float64, Float64MultiArray

    def receive(consume, label):
        def callback(message):
            try:
                consume(message)
            except ValueError as error:
                # Never trigger operator ESTOP (torque release) on a bad/stale ROS packet;
                # drop it so the control loop enters firmware FAULT_HOLD on timeout if needed.
                node.get_logger().warning(f'Dropping invalid {label} packet: {error}')
        return callback

    node.create_subscription(Empty, '~/stop', lambda _: stop.set(), 1)
    if mode == 'jog':
        node.create_subscription(Float64, '~/jog_offset', receive(lambda msg: inputs.command_received([msg.data]), 'jog_offset'), 1)
    elif mode == 'joint':
        def joint_target(msg):
            inputs.command_received(parse_joint_targets(msg.name, msg.position, motor_ids))

        node.create_subscription(JointState, '~/joint_targets', receive(joint_target, 'joint_targets'), 1)
    else:
        def velocity(msg):
            inputs.command_received((msg.linear.x, msg.linear.y, msg.angular.z))

        node.create_subscription(Twist, '~/cmd_vel', receive(velocity, 'cmd_vel'), 1)
        node.create_subscription(Empty, '~/start_policy', lambda _: inputs.request_policy_start(), 1)
        node.create_subscription(Empty, '~/return_to_zero', lambda _: inputs.request_return_to_zero(), 1)
        if state_topic:
            state_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            node.create_subscription(
                Float64MultiArray, state_topic,
                receive(lambda message: inputs.state_received(message.data), 'state'), state_qos,
            )


def main():
    import rclpy
    from ament_index_python.packages import get_package_share_directory
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.node import Node

    rclpy.init()
    node = Node('mydog_urdf4_lzc2_motion')
    stop = Event()
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def spin():
        try:
            while rclpy.ok() and not stop.is_set():
                executor.spin_once(timeout_sec=.05)
        except ExternalShutdownException:
            stop.set()

    try:
        params = node.declare_parameters('', [
            ('enable_motion', False), ('mode', 'policy'), ('profile', ''), ('model_dir', ''),
            ('direction_corrector', ''), ('motor_id', ''), ('jog_travel_rad', .05),
            ('speed_hz', 10_000_000), ('gap_us', 50), ('imu_device', '/dev/myimu'), ('ready_timeout_s', 10.),
            ('log_dir', '~/mydog_logs'),
        ])
        options = {parameter.name: parameter.value for parameter in params}
        if not options['enable_motion']:
            raise PermissionError('Set enable_motion:=true to start the active motor node')
        mode = options['mode']
        if mode not in ('jog', 'joint', 'policy', 'blind'):
            raise ValueError('Active mode must be jog, joint, policy, or blind')
        if (mode == 'blind') != bool(options['model_dir']):
            raise ValueError('Only blind mode takes a model_dir, and it is required')
        if mode != 'jog' and not options['profile']:
            raise ValueError('Joint, policy and blind modes require the measured robot profile')

        from closed_loop.urdf4_motion import MotionFault, run_motion
        from .urdf4_lzc2_control import JogControl, JointControl, MotionInputs, PolicyControl
        from .urdf4_lzc2_motion_config import MOTOR_IDS, MotionProfile

        inputs = MotionInputs()
        state_topic = ''
        if mode == 'jog':
            if not options['motor_id'] or int(options['motor_id'], 0) not in MOTOR_IDS:
                raise ValueError('Jog requires one motor_id on the LZC2 bus, such as 0x11')
            motor_ids = (int(options['motor_id'], 0),)
            controller = JogControl(motor_ids[0], inputs, options['jog_travel_rad'])
            kp, kd, torque_limit = 3., .15, 1.
        else:
            if mode == 'blind':
                from .urdf4_lzc2_blind import BlindControl, BlindOnnxPolicy

                policy = BlindOnnxPolicy(options['model_dir'])
                contract = policy.contract
            else:
                models = Path(get_package_share_directory('mydog_policy')) / 'models' / 'urdf4_lzc2'
                contract_path = models / 'model_contract.json'
                contract = json.loads(contract_path.read_text())
            profile = MotionProfile(options['profile'], mode, contract)
            motor_ids = profile.motor_ids
            kp, kd, torque_limit = profile.kp, profile.kd, profile.torque_limit_nm
            if mode == 'policy':
                state_topic = profile.state_topic
        _subscriptions(node, mode, stop, inputs, motor_ids, state_topic)

        with ExitStack() as resources:
            imu = None
            if mode == 'joint':
                controller = JointControl(profile, inputs)
            elif mode in ('policy', 'blind'):
                from closed_loop.bench_io import ImuReader

                if mode == 'blind':
                    from .urdf4_lzc2_direction import DirectionCorrectorConfig

                    dc_opt = str(options['direction_corrector']).strip()
                    if not dc_opt:
                        dc_cfg = profile.direction_corrector
                    elif dc_opt.lower() in ('off', 'false', '0', 'none'):
                        dc_cfg = DirectionCorrectorConfig(enabled=False)
                    elif dc_opt.lower() in ('on', 'true', '1', 'default'):
                        dc_cfg = DirectionCorrectorConfig(enabled=True)
                    else:
                        dc_cfg = DirectionCorrectorConfig.from_json(Path(dc_opt))
                    controller = BlindControl(profile, inputs, policy, direction_corrector=dc_cfg)
                else:
                    import torch
                    from .urdf4_lzc2_onnx import OnnxPolicy

                    torch.set_num_threads(1)
                    policy = OnnxPolicy(models / 'student.onnx', contract_path)
                    controller = PolicyControl(profile, inputs, policy)
                resources.callback(controller.close)
                imu = ImuReader(options['imu_device'])
                resources.callback(imu.close)
                stand_hint = (
                    ' Stand-up ramp enabled (auto policy handoff).'
                    if profile.stand_up_enabled and profile.stand_auto_start_policy
                    else ' Stand-up ramp enabled; publish ~/start_policy after STAND_HOLD settles.'
                    if profile.stand_up_enabled
                    else ''
                )
                dc_desc = (
                    f'enabled(kp_yaw={controller.corrector.cfg.kp_yaw}, ki_yaw={controller.corrector.cfg.ki_yaw})'
                    if (mode == 'blind' and controller.corrector is not None and controller.corrector.cfg.enabled)
                    else 'disabled'
                )
                node.get_logger().info(
                    f'ONNX policy verified: {policy.model_sha256}. All twelve policy joints mapped. '
                    f'State source: {profile.state_source}. Timeout action: {profile.command_timeout_action}. '
                    f'Direction corrector: {dc_desc}.{stand_hint}'
                )
            callbacks = Thread(target=spin, name='urdf4-ros-input', daemon=True)
            callbacks.start()
            telemetry_logger = None
            log_dir = str(options['log_dir']).strip()
            if log_dir:
                from .urdf4_lzc2_logger import MotionTelemetryLogger

                telemetry_logger = MotionTelemetryLogger(
                    log_dir,
                    motor_ids,
                    metadata={
                        'mode': mode,
                        'profile': options['profile'],
                        'model_dir': options['model_dir'],
                        'model_sha256': getattr(locals().get('policy'), 'model_sha256', ''),
                        'speed_hz': options['speed_hz'],
                        'gap_us': options['gap_us'],
                    },
                )
                node.get_logger().info(f'Motion flight-recorder logging to: {telemetry_logger.run_dir}')
            node.get_logger().info(f'Starting active {mode} control. Keep publishing commands; use ~/stop to stop.')
            final_evidence = None
            try:
                result = run_motion(speed_hz=options['speed_hz'], gap_us=options['gap_us'],
                                    motor_ids=motor_ids, torque_limit_nm=torque_limit, kp=kp, kd=kd,
                                    imu=imu, controller=controller,
                                    stop_requested=lambda: stop.is_set() or not rclpy.ok() or (
                                        hasattr(controller, 'is_done') and controller.is_done()
                                    ),
                                    ready_timeout_s=options['ready_timeout_s'],
                                    on_cycle=telemetry_logger.record_cycle if telemetry_logger is not None else None,
                                    on_fault=telemetry_logger.record_fault if telemetry_logger is not None else None)
                final_evidence = result
                print(json.dumps(result, allow_nan=False), flush=True)
            except MotionFault as error:
                final_evidence = error.evidence
                print(json.dumps(error.evidence, allow_nan=False), flush=True)
                raise
            finally:
                stop.set()
                callbacks.join()
                if telemetry_logger is not None:
                    telemetry_logger.close(evidence=final_evidence)
                    node.get_logger().info(f'Motion log saved: {telemetry_logger.run_dir}')
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
