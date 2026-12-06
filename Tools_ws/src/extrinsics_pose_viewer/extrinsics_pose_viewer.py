#!/usr/bin/env python3
"""本机外参位姿页面。

在 127.0.0.1 上提供可拖动的场地矩形和相机箭头，并显示 R、t 与投影残差。
"""

from __future__ import annotations

import json
import logging
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
PROJECT_DIR = REPO / "Main_ws"
for extra in (PROJECT_DIR, PROJECT_DIR / "src", REPO / "Camera_ws" / "src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from transform.tf_debug_publisher import CameraTfDebugPublisher

logger = logging.getLogger(__name__)

HTML_FILE = Path(__file__).with_name("extrinsics_pose_viewer.html")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8770
_KEEP = object()
_ARROW_LENGTH_M = 4.0
_ARROW_HEAD_LENGTH_M = 0.9
_ARROW_HEAD_WIDTH_M = 0.35


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _matrix3(value: Any, name: str) -> np.ndarray:
    matrix = np.array(value, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} 含有非有限数值")
    return matrix


def _vector3(value: Any, name: str) -> np.ndarray:
    vector = np.array(value, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} 含有非有限数值")
    return vector


def _quaternion_xyzw(rotation: np.ndarray) -> list[float]:
    qx, qy, qz, qw = CameraTfDebugPublisher._rotation_matrix_to_quaternion(rotation)
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm <= 0.0:
        return [0.0, 0.0, 0.0, 1.0]
    return [qx / norm, qy / norm, qz / norm, qw / norm]


def _tolist(vector: np.ndarray) -> list[float]:
    return [float(item) for item in np.asarray(vector, dtype=np.float64).reshape(-1)]


def field_pose_from_config(tf_cfg: dict | None) -> tuple[np.ndarray, np.ndarray]:
    """按 tf_debug 的 field->rm 约定读取场地平移和旋转。"""
    cfg = tf_cfg or {}
    translation = _vector3(cfg.get("translation_xyz", [0.0, 0.0, 0.0]), "translation_xyz")
    mode = str(cfg.get("rotation_mode", "rpy")).lower()
    if mode == "matrix" and cfg.get("rotation_matrix_row_major") is not None:
        rotation = _matrix3(cfg.get("rotation_matrix_row_major"), "rotation_matrix_row_major")
        return translation, rotation
    rpy = _vector3(cfg.get("rotation_rpy_deg", [0.0, 0.0, 0.0]), "rotation_rpy_deg")
    return translation, CameraTfDebugPublisher._build_rm_to_field_rotation(rpy)


def _normalize(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-9:
        return None
    return vector / norm


def _arrow_points(origin: np.ndarray, direction: np.ndarray) -> dict[str, list[float] | list[list[float]]] | None:
    forward = _normalize(direction)
    if forward is None:
        return None
    tip = origin + forward * _ARROW_LENGTH_M
    reference = np.array([0.0, 0.0, 1.0]) if abs(float(forward[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
    side = _normalize(np.cross(forward, reference))
    if side is None:
        return None
    base = tip - forward * _ARROW_HEAD_LENGTH_M
    left = base + side * _ARROW_HEAD_WIDTH_M
    right = base - side * _ARROW_HEAD_WIDTH_M
    return {
        "origin": _tolist(origin),
        "tip": _tolist(tip),
        "head": [_tolist(left), _tolist(right)],
    }


def build_pose_snapshot(
    field_translation: np.ndarray,
    field_rotation: np.ndarray,
    field_length: float,
    field_width: float,
    residual_warn_px: float,
    r_cw: np.ndarray | None = None,
    t_cw: np.ndarray | None = None,
    residual_px: float | None = None,
) -> dict[str, Any]:
    """把场地矩形、相机箭头和 PnP 外参整理成页面使用的 JSON。"""
    length = float(field_length)
    width = float(field_width)
    corners_field = np.array(
        [
            [0.0, 0.0, 0.0],
            [length, 0.0, 0.0],
            [length, width, 0.0],
            [0.0, width, 0.0],
        ],
        dtype=np.float64,
    )
    corners_rm = (field_rotation @ corners_field.T).T + field_translation.reshape(1, 3)
    center_field = np.array([length * 0.5, width * 0.5, 0.0], dtype=np.float64)
    center_rm = field_rotation @ center_field + field_translation

    camera = None
    rotation_list = None
    translation_list = None
    if r_cw is not None and t_cw is not None:
        r_wc = r_cw.T
        t_wc = (-r_wc @ t_cw.reshape(3, 1)).reshape(3)
        forward_field = r_wc @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        rotation_rm = field_rotation @ r_wc
        translation_rm = field_rotation @ t_wc + field_translation
        forward_rm = field_rotation @ forward_field
        camera = {
            "translation_field": _tolist(t_wc),
            "quaternion_xyzw_field": _quaternion_xyzw(r_wc),
            "forward_field": _tolist(forward_field),
            "translation_rm": _tolist(translation_rm),
            "quaternion_xyzw_rm": _quaternion_xyzw(rotation_rm),
            "forward_rm": _tolist(forward_rm),
            "arrow_rm": _arrow_points(translation_rm, forward_rm),
        }
        rotation_list = [[float(value) for value in row] for row in r_cw]
        translation_list = _tolist(t_cw.reshape(3))

    residual = _finite_float(residual_px)
    warn = float(residual_warn_px)
    return {
        "timestamp": time.time(),
        "field": {
            "frame": "rm_frame",
            "child": "field",
            "translation": _tolist(field_translation),
            "quaternion_xyzw": _quaternion_xyzw(field_rotation),
            "size_m": [length, width],
            "corners_rm": [_tolist(corner) for corner in corners_rm],
            "center_rm": _tolist(center_rm),
        },
        "camera": camera,
        "extrinsics": {
            "R": rotation_list,
            "t": translation_list,
            "residual_px": residual,
            "residual_warn_px": warn,
            "alarm": residual is not None and residual >= warn,
        },
    }


class ExtrinsicsPoseViewer:
    """保存最新位姿，并在本机回环地址上提供页面。"""

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        field_length: float = 28.0,
        field_width: float = 15.0,
        residual_warn_px: float = 30.0,
        enabled: bool = True,
    ):
        self.enabled = bool(enabled)
        self.host = _loopback_host(host)
        self.port = int(port)
        self.field_length = float(field_length)
        self.field_width = float(field_width)
        self.residual_warn_px = float(residual_warn_px)
        self._lock = threading.RLock()
        self._field_translation = np.zeros(3, dtype=np.float64)
        self._field_rotation = np.eye(3, dtype=np.float64)
        self._r_cw: np.ndarray | None = None
        self._t_cw: np.ndarray | None = None
        self._residual_px: float | None = None
        self._snapshot = self._build_locked()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @classmethod
    def from_config(cls, config: dict | None) -> "ExtrinsicsPoseViewer":
        cfg = config or {}
        debug = cfg.get("debug", {}).get("extrinsics_pose_viewer", {})
        lidar = cfg.get("lidar_fusion", {})
        return cls(
            enabled=bool(debug.get("enabled", True)),
            host=str(debug.get("host", DEFAULT_HOST)),
            port=int(debug.get("port", DEFAULT_PORT)),
            field_length=float(lidar.get("field_length", 28.0)),
            field_width=float(lidar.get("field_width", 15.0)),
            residual_warn_px=float(debug.get("residual_warn_px", 30.0)),
        )

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def seed_from_app_config(self, config: dict | None) -> None:
        """用场地 tf 和相机配置里的默认外参填第一帧。残差保持为空。"""
        cfg = config or {}
        tf_cfg = cfg.get("debug", {}).get("tf_debug", {}).get("rm_to_field_tf", {})
        try:
            translation, rotation = field_pose_from_config(tf_cfg)
        except (TypeError, ValueError) as exc:
            logger.warning("场地位姿配置无效，页面使用单位阵: %s", exc)
            translation = np.zeros(3, dtype=np.float64)
            rotation = np.eye(3, dtype=np.float64)

        transform = cfg.get("transform", {})
        r_cw = transform.get("R")
        t_cw = transform.get("t")
        if r_cw is None or t_cw is None:
            self.update_geometry(translation, rotation, r_cw=None, t_cw=None, residual_px=None)
            return
        try:
            self.update_geometry(
                translation,
                rotation,
                r_cw=_matrix3(r_cw, "transform.R"),
                t_cw=_vector3(t_cw, "transform.t"),
                residual_px=None,
            )
        except (TypeError, ValueError) as exc:
            logger.warning("默认外参无效，页面只显示场地矩形: %s", exc)
            self.update_geometry(translation, rotation, r_cw=None, t_cw=None, residual_px=None)

    def update_geometry(
        self,
        field_translation: Any,
        field_rotation: Any,
        r_cw: Any = _KEEP,
        t_cw: Any = _KEEP,
        residual_px: Any = _KEEP,
    ) -> None:
        """更新场地或相机。未传入的相机外参和残差沿用上一帧。"""
        with self._lock:
            self._field_translation = _vector3(field_translation, "field_translation")
            self._field_rotation = _matrix3(field_rotation, "field_rotation")
            if r_cw is not _KEEP:
                self._r_cw = None if r_cw is None else _matrix3(r_cw, "R")
            if t_cw is not _KEEP:
                self._t_cw = None if t_cw is None else _vector3(t_cw, "t")
            if residual_px is not _KEEP:
                self._residual_px = _finite_float(residual_px)
            self._snapshot = self._build_locked()

    def update_extrinsics(self, r_cw: Any, t_cw: Any, residual_px: Any = _KEEP) -> None:
        with self._lock:
            self.update_geometry(
                self._field_translation,
                self._field_rotation,
                r_cw=r_cw,
                t_cw=t_cw,
                residual_px=residual_px,
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._snapshot))

    def start(self) -> bool:
        if not self.enabled:
            return False
        if self._httpd is not None:
            return True
        try:
            self._httpd = _PoseHttpServer((self.host, self.port), self)
        except OSError as exc:
            logger.warning("外参位姿页面绑定 %s:%s 失败: %s", self.host, self.port, exc)
            self._httpd = None
            return False
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            name="extrinsics-pose-viewer",
            daemon=True,
        )
        self._thread.start()
        logger.info("外参位姿页面已启动: %s", self.url)
        return True

    def stop(self) -> None:
        server = self._httpd
        thread = self._thread
        self._httpd = None
        self._thread = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def _build_locked(self) -> dict[str, Any]:
        return build_pose_snapshot(
            self._field_translation,
            self._field_rotation,
            self.field_length,
            self.field_width,
            self.residual_warn_px,
            self._r_cw,
            self._t_cw,
            self._residual_px,
        )


class _PoseHttpServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, viewer: ExtrinsicsPoseViewer):
        self.viewer = viewer
        super().__init__(server_address, _PoseHandler)


class _PoseHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send_bytes(200, "text/html; charset=utf-8", HTML_FILE.read_bytes())
            return
        if path == "/pose.json":
            payload = json.dumps(self.server.viewer.snapshot()).encode("utf-8")
            self._send_bytes(200, "application/json; charset=utf-8", payload, no_store=True)
            return
        self._send_bytes(404, "text/plain; charset=utf-8", b"not found")

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_bytes(self, status: int, content_type: str, body: bytes, no_store: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if no_store:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def _loopback_host(host: str) -> str:
    text = str(host).strip() or DEFAULT_HOST
    if text not in {"127.0.0.1", "localhost"}:
        logger.warning("外参位姿页面只监听回环地址，已将 host=%s 改为 127.0.0.1", text)
        return DEFAULT_HOST
    return "127.0.0.1" if text == "localhost" else text


def main() -> None:
    import yaml

    config_path = PROJECT_DIR / "config" / "params.yaml"
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    from hik_camera.camera_config import merge_camera_config

    merge_camera_config(config)
    viewer = ExtrinsicsPoseViewer.from_config(config)
    viewer.enabled = True
    viewer.seed_from_app_config(config)
    if not viewer.start():
        raise SystemExit(f"无法在 {viewer.url} 启动外参位姿页面")
    print(f"外参位姿页面: {viewer.url}")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        viewer.stop()


if __name__ == "__main__":
    main()
