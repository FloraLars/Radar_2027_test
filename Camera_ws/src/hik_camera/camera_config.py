"""主相机和副相机参数的位置。"""

from __future__ import annotations

from pathlib import Path

import yaml

CAMERA_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "cameras.yaml"


def camera_config_path() -> str:
    return str(CAMERA_CONFIG_PATH)


def load_camera_config() -> dict:
    with CAMERA_CONFIG_PATH.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    missing = [key for key in ("transform", "auxiliary_cameras") if key not in data]
    if missing:
        raise KeyError(f"{CAMERA_CONFIG_PATH} 缺少 {', '.join(missing)}")
    return data


def merge_camera_config(config: dict) -> dict:
    """params.yaml 里没有相机段时，用 Camera_ws 的配置补上。已有的段保持不变。"""
    if not isinstance(config, dict):
        return config
    cameras = load_camera_config()
    for key in ("transform", "auxiliary_cameras"):
        if key not in config:
            config[key] = cameras[key]
    return config
