# Copyright (c) 2026-2027 zh
"""运行 URDF4 运动后安全回站立 -> 屈膝下蹲 -> 回零点并停机节点。"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def require_success(event, _context):
    if event.returncode != 0:
        raise RuntimeError(f'URDF4 return-to-zero exited with status {event.returncode}')


def generate_launch_description():
    bundle_dir = Path(get_package_share_directory('mydog_policy')) / 'models' / 'urdf4_graceful_2400'
    arguments = {
        'mode': ('auto', str),
        'enable_motion': ('false', bool),
        'motion_namespace': ('/mydog_urdf4_lzc2_motion', str),
        'settle_zero_cmd_s': ('0.6', float),
        'wait_timeout_s': ('25.0', float),
        'profile': (str(bundle_dir / 'motion_profile.real_rs01.json'), str),
        'model_dir': (str(bundle_dir), str),
        'skip_stand': ('false', bool),
        'speed_hz': ('10000000', int),
        'gap_us': ('50', int),
        'imu_device': ('/dev/myimu', str),
        'ready_timeout_s': ('10.0', float),
    }
    driver = Node(
        package='mydog_policy',
        executable='mydog_urdf4_lzc2_return_zero',
        output='screen',
        parameters=[{
            name: ParameterValue(LaunchConfiguration(name), value_type=kind)
            for name, (_, kind) in arguments.items()
        }],
    )
    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=default) for name, (default, _) in arguments.items()],
        RegisterEventHandler(OnProcessExit(target_action=driver, on_exit=require_success)),
        driver,
    ])
