# Copyright (c) 2026-2027 zh
"""运行 URDF4 实机主动位置控制或全向策略（新版 50 us 双板 SPI 通信栈）。"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def require_success(event, _context):
    if event.returncode != 0:
        raise RuntimeError(f'URDF4 LZC2 motion exited with status {event.returncode}')


def generate_launch_description():
    arguments = {
        'enable_motion': ('false', bool), 'mode': ('policy', str), 'profile': ('', str), 'model_dir': ('', str),
        'direction_corrector': ('', str), 'motor_id': ('', str), 'jog_travel_rad': ('0.05', float),
        'speed_hz': ('10000000', int), 'gap_us': ('50', int), 'imu_device': ('/dev/myimu', str),
        'ready_timeout_s': ('10.0', float),
    }
    driver = Node(package='mydog_policy', executable='mydog_urdf4_lzc2_motion', output='screen', parameters=[{
        name: ParameterValue(LaunchConfiguration(name), value_type=kind) for name, (_, kind) in arguments.items()
    }])
    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=default) for name, (default, _) in arguments.items()],
        RegisterEventHandler(OnProcessExit(target_action=driver, on_exit=require_success)), driver,
    ])
