# Copyright (c) 2026-2027 zh
"""启动 URDF4 模型核验、回放影子或 LZC2 只读诊断。"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def require_success(event, _context):
    if event.returncode != 0:
        raise RuntimeError(f'URDF4 LZC2 diagnostic exited with status {event.returncode}')


def generate_launch_description():
    arguments = {
        'mode': ('check', str), 'capture': ('', str), 'report': ('', str),
        'speed_hz': ('10000000', int), 'gap_us': ('80', int), 'samples': ('1', int),
        'imu_device': ('/dev/myimu', str),
    }
    node = Node(package='mydog_policy', executable='mydog_urdf4_lzc2', output='screen', parameters=[{
        name: ParameterValue(LaunchConfiguration(name), value_type=value_type)
        for name, (_, value_type) in arguments.items()
    }])
    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=default) for name, (default, _) in arguments.items()],
        RegisterEventHandler(OnProcessExit(target_action=node, on_exit=require_success)),
        node,
    ])
