"""ROS 2 entry point: ros2 run faisal_ghost_stage3 controller (no arguments).

Thin adapter around Brain. Subscribes only to the topics the Stage 3 rules allow
(/scan, /ego_racecar/odom, /ego_racecar/collision, /competition/race_status,
/competition/lap_count) and publishes /drive from this single node.
"""
import math
import os
import sys
import time

# Keep numerical libraries to one thread each: the simulator shares the CPU.
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import rclpy  # noqa: E402
from ackermann_msgs.msg import AckermannDriveStamped  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.executors import ExternalShutdownException  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy  # noqa: E402
from sensor_msgs.msg import LaserScan  # noqa: E402
from std_msgs.msg import Bool, Int32, String  # noqa: E402

from .brain import Brain  # noqa: E402


class GhostNode(Node):
    def __init__(self):
        super().__init__("faisal_ghost_stage3")
        self.t0 = time.monotonic()
        mode = os.environ.get("F1TENTH_MODE", "")
        # An unset mode is a local race with no practice data, even if an old
        # DATA_DIR is still exported in the shell.
        data_dir = os.environ.get("F1TENTH_DATA_DIR", "") if mode in ("practice", "race") else ""
        tmp_dir = os.environ.get("F1TENTH_TMP_DIR", "")
        log = self.get_logger().info
        self.brain = Brain(mode=mode, data_dir=data_dir, tmp_dir=tmp_dir, log=log)
        self.scan = None
        self.odom = None
        fast = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST,
                          depth=1, durability=DurabilityPolicy.VOLATILE)
        self.pub = self.create_publisher(AckermannDriveStamped, "/drive", 10)
        self.create_subscription(LaserScan, "/scan", self.on_scan, fast)
        self.create_subscription(Odometry, "/ego_racecar/odom", self.on_odom, fast)
        self.create_subscription(Bool, "/ego_racecar/collision", self.on_collision, 10)
        self.create_subscription(String, "/competition/race_status", self.on_status, 10)
        self.create_subscription(Int32, "/competition/lap_count", self.on_lap, 10)
        self.period = 0.02
        self.create_timer(self.period, self.tick)
        self.ticks = 0
        self.slow = 0

    def now(self):
        return time.monotonic() - self.t0

    def on_scan(self, msg):
        self.scan = msg

    def on_odom(self, msg):
        self.odom = msg

    def on_collision(self, msg):
        self.brain.on_collision(bool(msg.data))

    def on_status(self, msg):
        self.brain.on_status(msg.data)

    def on_lap(self, msg):
        self.brain.on_lap_count(int(msg.data))

    def tick(self):
        if self.scan is None or self.odom is None:
            return
        t = self.now()
        o = self.odom
        q = o.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        tw = o.twist.twist
        c0 = time.perf_counter()
        self.brain.on_odom(t, o.pose.pose.position.x, o.pose.pose.position.y, yaw,
                           tw.linear.x, tw.linear.y, tw.angular.z)
        s = self.scan
        steer, speed = self.brain.on_scan(t, s.ranges, s.angle_min, s.angle_increment)
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.drive.steering_angle = float(steer)
        msg.drive.speed = float(speed)
        self.pub.publish(msg)
        dt = time.perf_counter() - c0
        self.ticks += 1
        if dt > 0.015:
            self.slow += 1
            if self.slow % 50 == 1:
                self.get_logger().warn(f"slow control tick {dt * 1000:.1f} ms ({self.slow} so far)")


def main(args=None):
    rclpy.init(args=args)
    node = GhostNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.brain.shutdown()
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.try_shutdown()


if __name__ == "__main__":
    main(sys.argv)
