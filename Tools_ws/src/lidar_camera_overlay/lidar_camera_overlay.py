#!/usr/bin/env python3
"""把当前整帧雷达点云投到主相机实时画面上，用来看雷达和相机是否对齐。

默认订阅 /livox/lidar。这是雷达原始点，坐标系是 livox_frame。
点留在 livox_frame。刚体变换只读本工具 config/lidar_to_camera.yaml 的 R、t，
内参和畸变读 Camera_ws 的 cameras.yaml。改完 R、t 后在窗口按 r 重新读取。

不要和主程序同时开，相机会被占用。雷达管线需要已经在发点云。

按键：
  q / Esc   退出
  + / -     点的大小
  d / h     按相机深度上色 / 按雷达 z 上色
  r         重新读取外参
  s         保存当前画面
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
MAIN_WS = REPO / "Main_ws"
for extra in (MAIN_WS, MAIN_WS / "src", REPO / "Camera_ws" / "src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

GROUP = "lidar_overlay"
WINDOW = "lidar_camera_overlay"
DEFAULT_TOPIC = "/livox/lidar"
LIDAR_FRAME = "livox_frame"
DEFAULT_LIDAR_TO_CAMERA = Path(__file__).resolve().parent / "config" / "lidar_to_camera.yaml"


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def _finite_matrix(value, shape: tuple[int, ...], name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64).reshape(shape)
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} 含有非有限数值")
    return matrix


def _camera_params(config_path: Path) -> dict:
    """优先用传入文件里的 transform。正式配置的内参在 cameras.yaml。"""
    loaded = _load_yaml(config_path)
    if loaded.get("transform"):
        return loaded
    from hik_camera.camera_config import load_camera_config

    return load_camera_config()


def load_projection(params: dict, lidar_to_camera_path: Path) -> dict:
    """内参来自相机配置，雷达到主相机的 R、t 来自单独的参数文件。"""
    transform = params.get("transform") or {}
    camera_matrix = _finite_matrix(transform.get("K"), (3, 3), "transform.K")
    dist_coeffs = _finite_matrix(
        transform.get("dist_coeffs", [0.0, 0.0, 0.0, 0.0, 0.0]),
        (-1,),
        "transform.dist_coeffs",
    )
    if not lidar_to_camera_path.is_file():
        raise FileNotFoundError(f"找不到雷达到相机外参: {lidar_to_camera_path}")
    extrinsic = _load_yaml(lidar_to_camera_path)
    rotation = _finite_matrix(extrinsic.get("R"), (3, 3), "lidar_to_camera.R")
    translation = _finite_matrix(extrinsic.get("t"), (3,), "lidar_to_camera.t")
    return {
        "K": camera_matrix,
        "dist": dist_coeffs,
        "R": rotation,
        "t": translation,
        "rvec": cv2.Rodrigues(rotation)[0],
        "source": str(lidar_to_camera_path),
    }


def scale_camera_matrix(camera_matrix: np.ndarray, image_shape, device_size) -> np.ndarray:
    """内参按 device.yaml 的分辨率标定。实际图像尺寸不同时按比例缩放。"""
    height, width = image_shape[:2]
    device_width, device_height = device_size
    if device_width <= 0 or device_height <= 0:
        return camera_matrix
    if width == device_width and height == device_height:
        return camera_matrix
    scaled = camera_matrix.copy()
    scaled[0, :] *= width / float(device_width)
    scaled[1, :] *= height / float(device_height)
    return scaled


def pointcloud2_to_xyz(msg) -> np.ndarray:
    """从 PointCloud2 取出有限的 xyz。Livox/PCL 的 x、y、z 是 float32。"""
    from sensor_msgs.msg import PointField

    offsets = {}
    types = {}
    for field in msg.fields:
        offsets[field.name] = int(field.offset)
        types[field.name] = int(field.datatype)
    if any(name not in offsets for name in ("x", "y", "z")):
        return np.empty((0, 3), dtype=np.float32)
    if any(types[name] != int(PointField.FLOAT32) for name in ("x", "y", "z")):
        return np.empty((0, 3), dtype=np.float32)
    count = int(msg.width) * int(msg.height)
    if count <= 0 or int(msg.point_step) <= 0 or len(msg.data) < count * int(msg.point_step):
        return np.empty((0, 3), dtype=np.float32)
    packed = msg.height <= 1 or int(msg.row_step) == int(msg.width) * int(msg.point_step)
    if not packed:
        return np.empty((0, 3), dtype=np.float32)
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [np.float32, np.float32, np.float32],
            "offsets": [offsets["x"], offsets["y"], offsets["z"]],
            "itemsize": int(msg.point_step),
        }
    )
    cloud = np.frombuffer(msg.data, dtype=dtype, count=count)
    xyz = np.column_stack((cloud["x"], cloud["y"], cloud["z"]))
    keep = np.isfinite(xyz).all(axis=1)
    return np.ascontiguousarray(xyz[keep])


def subsample(points: np.ndarray, limit: int) -> np.ndarray:
    if limit <= 0 or len(points) <= limit:
        return points
    index = np.linspace(0, len(points) - 1, limit).astype(np.int64)
    return points[index]


def project_points(
    points: np.ndarray,
    rotation: np.ndarray,
    rvec: np.ndarray,
    translation: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    image_shape,
    min_depth: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回图像坐标、相机深度、雷达坐标系的 z。相机后方和画面外的点丢掉。"""
    if len(points) == 0:
        empty_uv = np.empty((0, 2), dtype=np.float64)
        empty = np.empty((0,), dtype=np.float64)
        return empty_uv, empty, empty
    camera = points @ rotation.T + translation.reshape(1, 3)
    depth = camera[:, 2]
    keep = np.isfinite(depth) & (depth > min_depth)
    points = points[keep]
    depth = depth[keep]
    if len(points) == 0:
        empty_uv = np.empty((0, 2), dtype=np.float64)
        empty = np.empty((0,), dtype=np.float64)
        return empty_uv, empty, empty
    image_points, _ = cv2.projectPoints(
        points.reshape(-1, 1, 3),
        rvec,
        translation.reshape(3, 1),
        camera_matrix,
        dist_coeffs,
    )
    uv = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    height, width = image_shape[:2]
    inside = (
        np.isfinite(uv).all(axis=1)
        & (uv[:, 0] >= 0.0)
        & (uv[:, 0] < width)
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] < height)
    )
    return uv[inside], depth[inside], points[inside, 2]


def colorize(values: np.ndarray, vmin: float, vmax: float, invert: bool) -> np.ndarray:
    if len(values) == 0:
        return np.empty((0, 3), dtype=np.uint8)
    span = max(float(vmax) - float(vmin), 1e-6)
    normalized = np.clip((values - vmin) / span, 0.0, 1.0)
    if invert:
        normalized = 1.0 - normalized
    gray = np.rint(normalized * 255.0).astype(np.uint8)
    colormap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    return cv2.applyColorMap(gray.reshape(-1, 1), colormap).reshape(-1, 3)


def paint_points(image: np.ndarray, uv: np.ndarray, colors: np.ndarray, radius: int) -> None:
    if len(uv) == 0:
        return
    height, width = image.shape[:2]
    ui = np.rint(uv[:, 0]).astype(np.int32)
    vi = np.rint(uv[:, 1]).astype(np.int32)
    inside = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    ui = ui[inside]
    vi = vi[inside]
    colors = colors[inside]
    if radius <= 1:
        image[vi, ui] = colors
        return
    for x, y, color in zip(ui.tolist(), vi.tolist(), colors.tolist()):
        cv2.circle(image, (x, y), radius, color, -1, lineType=cv2.LINE_8)


def _put_text(image: np.ndarray, text: str, origin: tuple[int, int], color) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


class CloudBuffer:
    def __init__(self, topic: str) -> None:
        from rclpy.node import Node
        from sensor_msgs.msg import PointCloud2

        class _Node(Node):
            def __init__(self, owner: "CloudBuffer", cloud_topic: str) -> None:
                super().__init__("lidar_camera_overlay")
                self._owner = owner
                self.create_subscription(PointCloud2, cloud_topic, self._callback, 10)

            def _callback(self, msg) -> None:
                try:
                    points = pointcloud2_to_xyz(msg)
                except (ValueError, BufferError):
                    return
                status = str(msg.header.frame_id) or "无frame"
                input_count = len(points)
                with self._owner._lock:
                    self._owner._points = points
                    self._owner._input_count = input_count
                    self._owner._status = status
                    self._owner._received = time.monotonic()

        self._lock = threading.Lock()
        self._points = np.empty((0, 3), dtype=np.float32)
        self._input_count = 0
        self._status = ""
        self._received = None
        self.node = _Node(self, topic)

    def snapshot(self) -> tuple[np.ndarray, int, str, float | None]:
        with self._lock:
            return self._points, self._input_count, self._status, self._received


def _main_args(device: dict) -> SimpleNamespace:
    camera = device.get("camera") or {}
    return SimpleNamespace(
        serial=str(camera.get("serial") or "").strip(),
        width=int(camera.get("width", 1920)),
        height=int(camera.get("height", 1080)),
        exposure_time=float(camera.get("exposure_time", 10000)),
        gain=float(camera.get("gain", 16.0)),
        acquisition_rate=float(camera.get("acquisition_rate", 20.0)),
        display_fps=False,
        recording_workers_num=1,
        recording_save_root_dir="recorder",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="把雷达点云投到相机实时图像上")
    parser.add_argument("--config", default=str(MAIN_WS / "config" / "params.yaml"))
    parser.add_argument("--device_config", default=str(MAIN_WS / "config" / "device.yaml"))
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument(
        "--lidar-to-camera",
        default=str(DEFAULT_LIDAR_TO_CAMERA),
        help="雷达到主相机的 R、t，默认 config/lidar_to_camera.yaml",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=0,
        help="最多投影多少个点。0 表示当前帧全部投影",
    )
    parser.add_argument("--display-width", type=int, default=1400)
    parser.add_argument("--min-depth", type=float, default=0.3)
    args = parser.parse_args()

    params = _camera_params(Path(args.config))
    device = _load_yaml(Path(args.device_config))
    camera_cfg = device.get("camera") or {}
    device_size = (int(camera_cfg.get("width", 0)), int(camera_cfg.get("height", 0)))
    lidar_to_camera = Path(args.lidar_to_camera)
    projection = load_projection(params, lidar_to_camera)

    import rclpy
    from hik_camera.hik import SimpleHikCamera
    from rclpy.executors import SingleThreadedExecutor

    rclpy.init()
    camera = None
    executor = None
    cloud = None
    spin_thread = None
    try:
        camera = SimpleHikCamera(_main_args(device), role="main")
        camera.register_group(GROUP)
        camera.start_streaming()
        cloud = CloudBuffer(args.topic)
        executor = SingleThreadedExecutor()
        executor.add_node(cloud.node)
        spin_thread = threading.Thread(target=executor.spin, daemon=True)
        spin_thread.start()

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        print(
            f"话题 {args.topic}，外参 {projection['source']}。"
            "按 q 退出，+/- 改点大小，d/h 切换颜色，r 重读外参，s 存图。"
            "不要和主程序同时开相机。",
            flush=True,
        )
        radius = 1
        color_mode = "depth"
        last_image = None
        while True:
            image, _stamp = camera.get_image_latest(GROUP, timeout=0.0)
            if image is not None:
                last_image = image
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("+"), ord("=")):
                radius = min(radius + 1, 8)
            elif key in (ord("-"), ord("_")):
                radius = max(radius - 1, 1)
            elif key in (ord("d"), ord("D")):
                color_mode = "depth"
            elif key in (ord("h"), ord("H")):
                color_mode = "height"
            elif key in (ord("r"), ord("R")):
                try:
                    params = _camera_params(Path(args.config))
                    projection = load_projection(params, lidar_to_camera)
                    print(f"已重新读取外参: {projection['source']}", flush=True)
                except Exception as error:
                    print(f"读取外参失败: {error}", flush=True)
            if last_image is None:
                blank = np.zeros((480, 960, 3), dtype=np.uint8)
                _put_text(blank, "等待相机第一帧", (20, 240), (0, 200, 255))
                cv2.imshow(WINDOW, blank)
                continue

            frame = cv2.cvtColor(last_image, cv2.COLOR_RGB2BGR)
            full_h, full_w = frame.shape[:2]
            camera_matrix = scale_camera_matrix(projection["K"], frame.shape, device_size)
            points, raw_count, frame_status, received = cloud.snapshot()
            points = subsample(points, int(args.max_points))
            uv, depth, height = project_points(
                points.astype(np.float64, copy=False),
                projection["R"],
                projection["rvec"],
                projection["t"],
                camera_matrix,
                projection["dist"],
                frame.shape,
                float(args.min_depth),
            )
            scale = max(int(args.display_width), 320) / float(full_w)
            display = cv2.resize(
                frame,
                (max(1, int(round(full_w * scale))), max(1, int(round(full_h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
            if color_mode == "height":
                colors = colorize(height, -1.0, 2.0, invert=False)
                legend = "颜色=雷达z -1m蓝 -> 2m红"
            else:
                colors = colorize(depth, 1.0, 25.0, invert=True)
                legend = "颜色=相机深度 近红 -> 25m蓝"
            paint_points(display, uv * scale, colors, radius)
            age = None if received is None else time.monotonic() - received
            age_text = "无点云" if age is None else f"点云 {age:.2f}s前"
            frame_text = frame_status or "无点云"
            frame_color = (0, 220, 0) if frame_text == LIDAR_FRAME else (0, 0, 255)
            size_note = ""
            if device_size[0] and (full_w, full_h) != (device_size[0], device_size[1]):
                size_note = "  内参已按图像尺寸缩放"
            lines = [
                (f"{args.topic}  {frame_text}  {age_text}", frame_color),
                (
                    f"收到 {raw_count}  画面内 {len(uv)}  点半径 {radius}  {legend}",
                    (240, 240, 240),
                ),
                (f"外参 {projection['source']}", (220, 220, 220)),
                (f"图像 {full_w}x{full_h}{size_note}   q退出 +/-点大小 d深度 h高度 r重读 s存图", (180, 180, 180)),
            ]
            y = 24
            for text, color in lines:
                _put_text(display, text, (12, y), color)
                y += 24
            if key in (ord("s"), ord("S")):
                save_dir = MAIN_WS / "recorder"
                save_dir.mkdir(parents=True, exist_ok=True)
                save_path = save_dir / f"lidar_overlay_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(str(save_path), display)
                print(f"已保存 {save_path}", flush=True)
            cv2.imshow(WINDOW, display)
        return 0
    finally:
        cv2.destroyAllWindows()
        if executor is not None:
            executor.shutdown()
        if spin_thread is not None:
            spin_thread.join(timeout=1.0)
        if cloud is not None:
            cloud.node.destroy_node()
        if camera is not None:
            try:
                camera.stop_streaming()
            except Exception:
                pass
            try:
                camera.close()
            except Exception:
                pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
