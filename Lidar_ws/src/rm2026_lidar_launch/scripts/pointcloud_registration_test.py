#!/usr/bin/python3
"""用现有 localization 接口做点云匹配测试。

不改配准算法：把场地 PCD 变到 livox_frame 后发到 /livox/lidar，
再读 localization 发布的 TF rm_frame -> livox_frame，和期望外参比较。
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TransformStamped
from rclpy.duration import Duration
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener


def _resolve_path(path_value: str, base_dir: str) -> str:
    if os.path.isabs(path_value):
        return path_value
    return os.path.normpath(os.path.join(base_dir, path_value))


def rpy_deg_to_matrix(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """与 localization.cpp 一致：R = Rz(yaw) * Ry(pitch) * Rx(roll)。"""
    roll = math.radians(roll_deg)
    pitch = math.radians(pitch_deg)
    yaw = math.radians(yaw_deg)
    cx, sx = math.cos(roll), math.sin(roll)
    cy, sy = math.cos(pitch), math.sin(pitch)
    cz, sz = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def transform_from_translation_rpy(
    translation, rpy_deg, invert: bool
) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rpy_deg_to_matrix(*rpy_deg)
    matrix[:3, 3] = np.array(translation, dtype=np.float64)
    if invert:
        matrix = np.linalg.inv(matrix)
    return matrix


def rotation_angle_deg(rotation: np.ndarray) -> float:
    clamped = max(-1.0, min(1.0, (np.trace(rotation) - 1.0) * 0.5))
    return math.degrees(math.acos(clamped))


def tf_to_matrix(msg: TransformStamped) -> np.ndarray:
    t = msg.transform.translation
    q = msg.transform.rotation
    n = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) or 1.0
    x, y, z, w = q.x / n, q.y / n, q.z / n, q.w / n
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    matrix[:3, 3] = [t.x, t.y, t.z]
    return matrix


def load_pcd_xyz(path: str) -> np.ndarray:
    with open(path, "rb") as pcd_file:
        header_lines = []
        while True:
            line = pcd_file.readline()
            if not line:
                raise RuntimeError(f"PCD 头不完整: {path}")
            text = line.decode("ascii", errors="replace").strip()
            header_lines.append(text)
            if text.startswith("DATA "):
                data_kind = text.split(None, 1)[1].strip().lower()
                break
        payload = np.fromfile(pcd_file, dtype=np.uint8)

    fields = []
    sizes = []
    point_count = 0
    for text in header_lines:
        if text.startswith("FIELDS "):
            fields = text.split()[1:]
        elif text.startswith("SIZE "):
            sizes = [int(item) for item in text.split()[1:]]
        elif text.startswith("POINTS "):
            point_count = int(text.split()[1])

    if "x" not in fields or "y" not in fields or "z" not in fields:
        raise RuntimeError(f"PCD 缺少 xyz: {path}")
    if data_kind != "binary":
        raise RuntimeError(f"仅支持 binary PCD，当前为 {data_kind}: {path}")

    point_step = sum(sizes) if sizes else 12
    usable = (payload.size // point_step) * point_step
    table = payload[:usable].reshape(-1, point_step)
    if point_count > 0:
        table = table[:point_count]

    offsets = np.cumsum([0] + sizes[:-1]) if sizes else np.array([0, 4, 8])
    field_offset = {name: int(offsets[index]) for index, name in enumerate(fields)}
    xyz = np.empty((table.shape[0], 3), dtype=np.float32)
    for axis, name in enumerate(("x", "y", "z")):
        start = field_offset[name]
        xyz[:, axis] = np.frombuffer(
            np.ascontiguousarray(table[:, start : start + 4]),
            dtype=np.float32,
        )
    finite = np.isfinite(xyz).all(axis=1)
    return xyz[finite]


def voxel_downsample(points: np.ndarray, leaf_size: float) -> np.ndarray:
    if points.size == 0 or leaf_size <= 0.0:
        return points
    keys = np.floor(points / leaf_size).astype(np.int32)
    _, unique_index = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(unique_index)]


def apply_transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    rotation = matrix[:3, :3]
    translation = matrix[:3, 3]
    return (points @ rotation.T) + translation


def in_localization_roi(points: np.ndarray) -> np.ndarray:
    return (
        (points[:, 0] > 5.0)
        & (points[:, 0] < 30.0)
        & (points[:, 1] > -10.0)
        & (points[:, 1] < 8.0)
        & (points[:, 2] < 7.0)
    )


class PointcloudRegistrationTest(Node):
    def __init__(self) -> None:
        super().__init__("pointcloud_registration_test")
        self.declare_parameter("params_file", "")
        self.declare_parameter("source_pcd", "")
        self.declare_parameter("voxel_leaf_size", 0.2)
        self.declare_parameter("publish_hz", 10.0)
        self.declare_parameter("publish_synthetic", True)
        self.declare_parameter("perturb_translation", [0.3, 0.2, 0.0])
        self.declare_parameter("perturb_rpy_deg", [0.0, 0.0, 3.0])
        self.declare_parameter("evaluate_after_sec", 8.0)
        self.declare_parameter("evaluate_tf", True)
        self.declare_parameter("translation_tolerance_m", 0.35)
        self.declare_parameter("rotation_tolerance_deg", 3.0)
        self.declare_parameter("exit_after_eval", True)

        params_file = self.get_parameter("params_file").get_parameter_value().string_value
        if not params_file:
            pkg_share = get_package_share_directory("rm2026_lidar_launch")
            params_file = os.path.join(pkg_share, "config", "params.yaml")
        params_file = os.path.abspath(params_file)
        params = yaml.safe_load(open(params_file, encoding="utf-8")) or {}
        common_cfg = params.get("common", {})
        pkg_share = get_package_share_directory("rm2026_lidar_launch")
        params_root = os.path.dirname(os.path.dirname(params_file))

        map_cfg = common_cfg.get("map", {})
        map_package = str(map_cfg.get("package", "dynamic_cloud"))
        map_relative = str(map_cfg.get("relative_path", "config/RMUC2026.pcd"))
        map_path = _resolve_path(
            map_relative, get_package_share_directory(map_package)
        )

        source_pcd = self.get_parameter("source_pcd").get_parameter_value().string_value
        self.source_is_map = not source_pcd
        publish_synthetic = bool(self.get_parameter("publish_synthetic").value)
        cloud_path = source_pcd if source_pcd else map_path
        if publish_synthetic and not os.path.exists(cloud_path):
            raise FileNotFoundError(f"点云不存在: {cloud_path}")

        extrinsics_file = str(
            common_cfg.get("extrinsics_file", "config/lidar_extrinsics.yaml")
        )
        extrinsics_path = _resolve_path(extrinsics_file, params_root)
        if not os.path.exists(extrinsics_path):
            extrinsics_path = _resolve_path(extrinsics_file, pkg_share)
        tf_cfg = (yaml.safe_load(open(extrinsics_path, encoding="utf-8")) or {}).get(
            "lidar_tf", {}
        )
        translation = tf_cfg.get("translation", [0.0, 0.0, 0.0])
        rpy = tf_cfg.get("rpy", [0.0, 0.0, 0.0])
        invert = bool(tf_cfg.get("invert", False))
        self.nominal_tf = transform_from_translation_rpy(translation, rpy, invert)

        perturb_t = list(
            self.get_parameter("perturb_translation").get_parameter_value().double_array_value
        )
        perturb_rpy = list(
            self.get_parameter("perturb_rpy_deg").get_parameter_value().double_array_value
        )
        if len(perturb_t) != 3:
            perturb_t = [0.3, 0.2, 0.0]
        if len(perturb_rpy) != 3:
            perturb_rpy = [0.0, 0.0, 3.0]
        self.perturb_tf = transform_from_translation_rpy(perturb_t, perturb_rpy, False)
        # 扫描 = T_delta * T_nom^{-1} * p_map，期望 TF = T_nom * T_delta^{-1}
        self.expected_tf = self.nominal_tf @ np.linalg.inv(self.perturb_tf)
        self.points = []
        self.publisher = None

        if publish_synthetic:
            raw_points = load_pcd_xyz(cloud_path)
            leaf = float(self.get_parameter("voxel_leaf_size").value)
            points = voxel_downsample(raw_points, leaf)
            if self.source_is_map:
                points = apply_transform(points, np.linalg.inv(self.nominal_tf))
            roi_mask = in_localization_roi(points)
            if int(roi_mask.sum()) < 200:
                raise RuntimeError(
                    "变到 livox_frame 并经过定位 ROI 后点数过少。"
                    "默认请使用 params_registration_test.yaml；"
                    "若测真实雷达外参，请传入 source_pcd:=真实扫描.pcd"
                )
            points = apply_transform(points[roi_mask], self.perturb_tf)
            self.points = [(float(x), float(y), float(z)) for x, y, z in points]
            self.publisher = self.create_publisher(PointCloud2, "/livox/lidar", 10)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        if self.publisher is not None:
            hz = float(self.get_parameter("publish_hz").value)
            self.create_timer(1.0 / max(hz, 1.0), self._publish_scan)
        evaluate_tf = bool(self.get_parameter("evaluate_tf").value)
        evaluate_after = float(self.get_parameter("evaluate_after_sec").value)
        if evaluate_tf:
            self.create_timer(evaluate_after, self._evaluate_once)
        self._evaluated = False
        self.exit_after_eval = bool(self.get_parameter("exit_after_eval").value)
        self.passed = not evaluate_tf

        if publish_synthetic:
            self.get_logger().info(
                f"匹配测试: source={cloud_path} points={len(self.points)} "
                f"synthetic_from_map={self.source_is_map} "
                f"perturb_t={perturb_t} perturb_rpy_deg={perturb_rpy}"
            )
            self.get_logger().info(
                "发布合成 /livox/lidar，等待 localization TF rm_frame -> livox_frame"
            )
        elif evaluate_tf:
            expected_t = self.expected_tf[:3, 3]
            self.get_logger().info(
                "匹配测试: 使用真实 /livox/lidar，"
                f"期望初值平移 [{expected_t[0]:.3f}, {expected_t[1]:.3f}, {expected_t[2]:.3f}] m"
            )
            self.get_logger().info(
                "等待 localization TF rm_frame -> livox_frame"
            )
        else:
            self.get_logger().info(
                "可视化测试: 只看 /livox/lidar 与 /livox/map（livox_frame），不检查 rm_frame TF"
            )

    def _publish_scan(self) -> None:
        if self.publisher is None:
            return
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = "livox_frame"
        self.publisher.publish(point_cloud2.create_cloud_xyz32(header, self.points))

    def _evaluate_once(self) -> None:
        if self._evaluated:
            return
        self._evaluated = True
        try:
            tf_msg = self.tf_buffer.lookup_transform(
                "rm_frame",
                "livox_frame",
                rclpy.time.Time(),
                timeout=Duration(seconds=1.0),
            )
        except TransformException as exc:
            self.get_logger().error(f"读不到 TF: {exc}")
            self._finish(False)
            return

        actual = tf_to_matrix(tf_msg)
        delta = np.linalg.inv(self.expected_tf) @ actual
        trans_err = float(np.linalg.norm(delta[:3, 3]))
        rot_err = rotation_angle_deg(delta[:3, :3])
        trans_tol = float(self.get_parameter("translation_tolerance_m").value)
        rot_tol = float(self.get_parameter("rotation_tolerance_deg").value)
        self.passed = trans_err <= trans_tol and rot_err <= rot_tol
        expected_t = self.expected_tf[:3, 3]
        actual_t = actual[:3, 3]
        self.get_logger().info(
            f"期望平移 [{expected_t[0]:.3f}, {expected_t[1]:.3f}, {expected_t[2]:.3f}] m"
        )
        self.get_logger().info(
            f"实际平移 [{actual_t[0]:.3f}, {actual_t[1]:.3f}, {actual_t[2]:.3f}] m"
        )
        self.get_logger().info(
            f"平移误差 {trans_err:.3f} m (阈值 {trans_tol:.3f}), "
            f"旋转误差 {rot_err:.2f} deg (阈值 {rot_tol:.2f})"
        )
        if self.passed:
            self.get_logger().info("点云匹配测试 PASS")
        else:
            self.get_logger().error("点云匹配测试 FAIL")
        self._finish(self.passed)

    def _finish(self, passed: bool) -> None:
        self.passed = passed
        if self.exit_after_eval:
            rclpy.shutdown()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = PointcloudRegistrationTest()
        rclpy.spin(node)
    except Exception:
        if node is not None:
            node.get_logger().exception("点云匹配测试异常退出")
        if rclpy.ok():
            rclpy.shutdown()
        raise
    code = 0 if node is not None and node.passed else 1
    if node is not None:
        node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
