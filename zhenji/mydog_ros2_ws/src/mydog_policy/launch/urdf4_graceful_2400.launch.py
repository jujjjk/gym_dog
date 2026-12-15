# Copyright (c) 2026-2027 zh
"""启动冻结 model_2400 纯本体步态 + V3 外围方向修正 + 新版 50us 双板 SPI 通信 + 四阶段自主起立。"""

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
        raise RuntimeError(f'URDF4 graceful 2400 motion exited with status {event.returncode}')


def generate_launch_description():
    bundle_dir = Path(get_package_share_directory('mydog_policy')) / 'models' / 'urdf4_graceful_2400'
    arguments = {
        'enable_motion': ('false', bool),
        'model_dir': (str(bundle_dir), str),
        'profile': (str(bundle_dir / 'motion_profile.real_rs01.json'), str),
        'direction_corrector': ('', str),
        'speed_hz': ('10000000', int),
        'gap_us': ('50', int),
        'imu_device': ('/dev/myimu', str),
        'ready_timeout_s': ('10.0', float),
    }
    driver = Node(
        package='mydog_policy',
        executable='mydog_urdf4_lzc2_motion',
        output='screen',
        parameters=[{
            'enable_motion': ParameterValue(LaunchConfiguration('enable_motion'), value_type=bool),
            'mode': 'blind',
            'model_dir': ParameterValue(LaunchConfiguration('model_dir'), value_type=str),
            'profile': ParameterValue(LaunchConfiguration('profile'), value_type=str),
            'direction_corrector': ParameterValue(LaunchConfiguration('direction_corrector'), value_type=str),
            'speed_hz': ParameterValue(LaunchConfiguration('speed_hz'), value_type=int),
            'gap_us': ParameterValue(LaunchConfiguration('gap_us'), value_type=int),
            'imu_device': ParameterValue(LaunchConfiguration('imu_device'), value_type=str),
            'ready_timeout_s': ParameterValue(LaunchConfiguration('ready_timeout_s'), value_type=float),
        }],
    )
    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=default) for name, (default, _) in arguments.items()],
        RegisterEventHandler(OnProcessExit(target_action=driver, on_exit=require_success)),
        driver,
    ])
