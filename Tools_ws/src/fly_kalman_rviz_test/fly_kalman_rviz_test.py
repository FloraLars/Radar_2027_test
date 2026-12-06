#!/usr/bin/env python3
"""不启动视觉识别，把飞行器聚类和球坐标卡尔曼一起显示到 RViz。

红色立方体是 /livox/lidar_fly_cluster 的原始中心。
绿色球体是同一套 FlySphericalTracker 的滤波结果，丢帧时球体仍会沿预测走一小段。
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
MAIN_WS = REPO / "Main_ws"
for extra in (MAIN_WS, MAIN_WS / "src", REPO / "Camera_ws" / "src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from visualization_msgs.msg import Marker, MarkerArray

from tracker.CascadeMatchTracker.spherical import FlySphericalTracker


def _load_fly_kalman(params_file: Path) -> dict:
    with params_file.open("r", encoding="utf-8") as file:
        params = yaml.safe_load(file) or {}
    config = params.get("lidar_fusion", {}).get("fly_kalman", {})
    if not isinstance(config, dict):
        raise ValueError(f"{params_file} 里没有 lidar_fusion.fly_kalman")
    return config


class FlyKalmanRvizTest(Node):
    def __init__(self) -> None:
        super().__init__("fly_kalman_rviz_test")
        default_params = MAIN_WS / "config" / "params.yaml"
        params_file = Path(
            self.declare_parameter("params_file", str(default_params)).value
        )
        input_topic = str(
            self.declare_parameter("input_topic", "/livox/lidar_fly_cluster").value
        )
        marker_topic = str(
            self.declare_parameter("marker_topic", "/fly_kalman_markers").value
        )
        self._frame_id = str(self.declare_parameter("frame_id", "rm_frame").value)
        self._marker_scale = float(self.declare_parameter("marker_scale_m", 0.20).value)
        self._tracker = FlySphericalTracker(_load_fly_kalman(params_file))
        self._publisher = self.create_publisher(MarkerArray, marker_topic, 10)
        self.create_subscription(PointCloud2, input_topic, self._on_cloud, 10)
        self.get_logger().info(
            f"飞行器卡尔曼测试: {input_topic} -> {marker_topic} "
            f"参数={params_file} 原点={self._tracker.origin.tolist()}"
        )

    def _on_cloud(self, msg: PointCloud2) -> None:
        raw_points = []
        for point in point_cloud2.read_points(
            msg, field_names=("x", "y", "z"), skip_nans=True
        ):
            raw_points.append((float(point[0]), float(point[1]), float(point[2])))
        stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        filtered = self._tracker.track(raw_points, stamp)
        frame_id = msg.header.frame_id or self._frame_id
        markers = MarkerArray()
        markers.markers.append(
            self._marker(
                "fly_raw",
                Marker.CUBE_LIST,
                raw_points,
                (1.0, 0.15, 0.1),
                frame_id,
                msg.header.stamp,
            )
        )
        markers.markers.append(
            self._marker(
                "fly_kalman",
                Marker.SPHERE_LIST,
                filtered,
                (0.1, 0.9, 0.2),
                frame_id,
                msg.header.stamp,
            )
        )
        self._publisher.publish(markers)
        self.get_logger().info(
            f"原始飞行器聚类 {len(raw_points)} 个，卡尔曼 {len(filtered)} 个",
            throttle_duration_sec=1.0,
        )

    def _marker(self, name, shape, points, color, frame_id, stamp) -> Marker:
        marker = Marker()
        marker.header.frame_id = frame_id
        marker.header.stamp = stamp
        marker.ns = name
        marker.id = 0
        marker.type = shape
        marker.action = Marker.ADD if points else Marker.DELETEALL
        marker.pose.orientation.w = 1.0
        marker.scale.x = self._marker_scale
        marker.scale.y = self._marker_scale
        marker.scale.z = self._marker_scale
        marker.color.r = float(color[0])
        marker.color.g = float(color[1])
        marker.color.b = float(color[2])
        marker.color.a = 0.85
        for xyz in points:
            marker.points.append(Point(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2])))
        return marker


def main() -> None:
    rclpy.init()
    node = FlyKalmanRvizTest()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
