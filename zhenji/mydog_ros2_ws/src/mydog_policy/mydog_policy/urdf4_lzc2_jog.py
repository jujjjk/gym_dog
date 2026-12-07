# Copyright (c) 2026-2027 zh
"""为 LZC2 单电机点动持续发布相对角度。

用法：
    ros2 run mydog_policy mydog_urdf4_lzc2_jog
"""

import math
from threading import Thread


def main():
    import rclpy
    from rclpy.duration import Duration
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from std_msgs.msg import Empty, Float64

    rclpy.init()
    node = Node('mydog_urdf4_lzc2_jog')
    target = node.create_publisher(Float64, '/mydog_urdf4_lzc2_motion/jog_offset', 1)
    stop = node.create_publisher(Empty, '/mydog_urdf4_lzc2_motion/stop', 1)
    offset = 0.
    node.create_timer(.02, lambda: target.publish(Float64(data=offset)))

    def publish_loop():
        try:
            rclpy.spin(node)
        except ExternalShutdownException:
            pass

    worker = Thread(target=publish_loop, name='jog-commands', daemon=True)
    worker.start()
    print('Publishing zero offset. Wait for the motor driver to report ARM before entering a target.', flush=True)
    try:
        while rclpy.ok():
            text = input('Offset in rad [-0.05, 0.05], or q to stop: ').strip()
            if text.lower() == 'q':
                break
            try:
                position = float(text)
            except ValueError:
                print('Enter a numeric offset or q.', flush=True)
                continue
            if not math.isfinite(position) or abs(position) > .05:
                print('Offset must be finite and within 0.05 rad.', flush=True)
                continue
            offset = position
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        if rclpy.ok():
            stop.publish(Empty())
            stop.wait_for_all_acked(Duration(seconds=.2))
        rclpy.try_shutdown()
        worker.join()
        node.destroy_node()
