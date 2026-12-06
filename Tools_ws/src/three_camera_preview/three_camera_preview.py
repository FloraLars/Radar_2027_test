#!/usr/bin/env python3
"""三相机同窗预览：型号 + 采集时间戳，用来看哪一路输入或显示卡住。

主相机走 device.yaml，两台副相机走 Camera_ws 的 cameras.yaml。
不要和主程序同时开，相机会被占用。

覆盖文字含义：
  采集时间 / 采集FPS  采集线程写入环缓的时刻和频率（输入）
  显示时间 / 显示FPS  本窗口取到新图并画出的时刻和频率（输出）
  滞后                  墙钟相对最后一帧采集时间的间隔
  输入断                采集时间不再前进、采集FPS 接近 0
  输出断                采集还在涨、窗口这一路不再换图
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta, timezone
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

from hik_camera.include.MvImport.CameraParams_header import MVCC_STRINGVALUE
from hik_camera.hik import (
    HikState,
    SimpleHikCamera,
    close_auxiliary_cameras,
    start_auxiliary_cameras,
)

TZ = timezone(timedelta(hours=8))
GROUP = "preview"
PANE_W = 640
PANE_H = 480
STALL_FRAMES = 5.0


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def _format_clock(epoch: float | None) -> str:
    if epoch is None or epoch <= 0:
        return "--:--:--.---"
    return datetime.fromtimestamp(epoch, TZ).strftime("%H:%M:%S.%f")[:-3]


def _sdk_string(camera: SimpleHikCamera, key: str) -> str:
    value = MVCC_STRINGVALUE()
    try:
        ret = camera.cam.MV_CC_GetStringValue(key, value)
    except Exception:
        return ""
    if ret != 0:
        return ""
    return bytes(value.chCurValue).split(b"\x00")[0].decode("ascii", errors="ignore").strip()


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


def _letterbox(image: np.ndarray, width: int, height: int) -> np.ndarray:
    pane = np.zeros((height, width, 3), dtype=np.uint8)
    source_h, source_w = image.shape[:2]
    if source_h <= 0 or source_w <= 0:
        return pane
    scale = min(width / source_w, height / source_h)
    resized_w = max(1, int(source_w * scale))
    resized_h = max(1, int(source_h * scale))
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    x0 = (width - resized_w) // 2
    y0 = (height - resized_h) // 2
    pane[y0 : y0 + resized_h, x0 : x0 + resized_w] = resized
    return pane


def _put_lines(pane: np.ndarray, lines: list[tuple[str, tuple[int, int, int]]]) -> None:
    y = 22
    for text, color in lines:
        cv2.putText(
            pane,
            text,
            (8, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            pane,
            text,
            (8, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )
        y += 20


class PaneState:
    def __init__(self, title: str, camera: SimpleHikCamera | None, message: str, rate: float):
        self.title = title
        self.camera = camera
        self.message = message
        self.rate = max(float(rate), 1.0)
        self.model = ""
        self.serial = ""
        self.last_capture = None
        self.last_display = None
        self.grab_count = 0
        self.show_count = 0
        self.ui_fps = 0.0
        self._fps_stamp = time.time()
        self.image = np.zeros((PANE_H, PANE_W, 3), dtype=np.uint8)
        if camera is not None:
            camera.register_group(GROUP)
            self.serial = str(getattr(camera, "serial", "") or "")

    def refresh_identity(self) -> None:
        if self.camera is None or self.model:
            return
        if self.camera.status != HikState.WORKING:
            return
        self.model = _sdk_string(self.camera, "DeviceModelName")
        serial = _sdk_string(self.camera, "DeviceSerialNumber")
        if serial:
            self.serial = serial

    def poll(self, now: float) -> None:
        self.refresh_identity()
        if self.camera is None:
            return
        image, stamp = self.camera.get_image_latest(GROUP, timeout=0.0)
        if image is None:
            return
        self.grab_count += 1
        self.show_count += 1
        self.last_capture = stamp
        self.last_display = now
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        self.image = _letterbox(bgr, PANE_W, PANE_H)
        elapsed = now - self._fps_stamp
        if elapsed >= 1.0:
            self.ui_fps = self.show_count / elapsed
            self.show_count = 0
            self._fps_stamp = now

    def render(self, now: float) -> np.ndarray:
        pane = self.image.copy()
        stall_limit = STALL_FRAMES / self.rate
        capture_age = None if self.last_capture is None else now - self.last_capture
        display_age = None if self.last_display is None else now - self.last_display
        grab_fps = 0.0 if self.camera is None else float(self.camera.get_fps())
        status = "未打开" if self.camera is None else self.camera.status.name
        if self.camera is None:
            verdict = self.message or "未打开"
            color = (0, 0, 255)
        elif capture_age is None:
            verdict = "等待第一帧"
            color = (0, 200, 255)
        elif capture_age > stall_limit and grab_fps < 0.5:
            verdict = "输入断 采集停"
            color = (0, 0, 255)
        elif display_age is not None and display_age > stall_limit and grab_fps >= 0.5:
            verdict = "输出断 窗口停"
            color = (0, 80, 255)
        elif capture_age > stall_limit:
            verdict = "采集滞后"
            color = (0, 165, 255)
        else:
            verdict = "正常"
            color = (0, 220, 0)
        model = self.model or "型号未知"
        serial = self.serial or "无序列号"
        lines = [
            (f"{self.title}  {model}", (255, 255, 255)),
            (f"SN {serial}  {status}", (220, 220, 220)),
            (f"采集 {_format_clock(self.last_capture)}  {grab_fps:.1f} fps", color),
            (f"显示 {_format_clock(self.last_display)}  {self.ui_fps:.1f} fps", color),
            (
                f"滞后 {0.0 if capture_age is None else capture_age:.2f}s  {verdict}",
                color,
            ),
        ]
        _put_lines(pane, lines)
        cv2.rectangle(pane, (0, 0), (PANE_W - 1, PANE_H - 1), color, 2)
        return pane


def _open_main(device: dict) -> tuple[SimpleHikCamera | None, str]:
    try:
        camera = SimpleHikCamera(_main_args(device), role="main")
        camera.start_streaming()
        return camera, ""
    except Exception as error:
        return None, f"打开失败: {error}"


def main() -> int:
    parser = argparse.ArgumentParser(description="三相机同窗预览")
    parser.add_argument("--config", default=str(MAIN_WS / "config" / "params.yaml"))
    parser.add_argument("--device_config", default=str(MAIN_WS / "config" / "device.yaml"))
    args = parser.parse_args()

    params = _load_yaml(Path(args.config))
    device = _load_yaml(Path(args.device_config))
    aux_cfg = params.get("auxiliary_cameras")
    if not aux_cfg:
        from hik_camera.camera_config import load_camera_config

        aux_cfg = load_camera_config().get("auxiliary_cameras") or {}

    import rclpy

    rclpy.init()
    main_camera = None
    try:
        main_camera, main_message = _open_main(device)
        start_auxiliary_cameras(aux_cfg)
        aux_slots = list(SimpleHikCamera.auxiliary_slots)
        while len(aux_slots) < 2:
            aux_slots.append(None)

        panes = [
            PaneState(
                "主相机",
                main_camera,
                main_message,
                float((device.get("camera") or {}).get("acquisition_rate", 20.0)),
            )
        ]
        aux_entries = list(aux_cfg.get("cameras") or [])
        for index in range(2):
            slot = aux_slots[index]
            entry = aux_entries[index] if index < len(aux_entries) else {}
            camera = None if slot is None else slot.camera
            message = "" if slot is None else slot.message
            name = str(entry.get("name") or (slot.name if slot else f"副相机{index + 1}"))
            panes.append(
                PaneState(
                    name,
                    camera,
                    message,
                    float(entry.get("acquisition_rate", 15.0)),
                )
            )

        window = "three_camera_preview"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, PANE_W * 3, PANE_H + 40)
        print("按 q 或 Esc 退出。不要和主程序同时开相机。")
        last_log = 0.0
        while True:
            now = time.time()
            for pane in panes:
                pane.poll(now)
            mosaic = np.hstack([pane.render(now) for pane in panes])
            footer = np.zeros((40, mosaic.shape[1], 3), dtype=np.uint8)
            cv2.putText(
                footer,
                "采集=环缓写入  显示=本窗口取图  红=这一路停  q退出",
                (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(window, np.vstack([mosaic, footer]))
            if now - last_log >= 1.0:
                last_log = now
                parts = []
                for pane in panes:
                    age = 0.0 if pane.last_capture is None else now - pane.last_capture
                    grab = 0.0 if pane.camera is None else pane.camera.get_fps()
                    parts.append(
                        f"{pane.title}/{pane.model or '?'}"
                        f" 采集{grab:.1f} 显示{pane.ui_fps:.1f} 滞后{age:.2f}s"
                    )
                print(" | ".join(parts), flush=True)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
        cv2.destroyAllWindows()
        return 0
    finally:
        close_auxiliary_cameras()
        if main_camera is not None:
            try:
                main_camera.stop_streaming()
            except Exception:
                pass
            try:
                main_camera.close()
            except Exception:
                pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
