#!/usr/bin/env python3
"""分别测量三台相机车辆网络单次前向的时间。

通道转换、缩放、归一化和拷到显卡都在计时开始前做完。
计时只包网络前向，到原始预测张量返回为止。
三台模型按主相机、副相机 1、副相机 2 的顺序各加载一次，测完就释放。
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
MAIN_WS = REPO / "Main_ws"
for extra in (MAIN_WS, MAIN_WS / "src", REPO / "Camera_ws" / "src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from model.yolov12.predictor import Predictor


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def _cameras(params: dict, device: dict) -> list[tuple[str, int, int]]:
    main_camera = device.get("camera", {})
    cameras = [
        (
            "主相机",
            int(main_camera.get("width", 1920)),
            int(main_camera.get("height", 1080)),
        )
    ]
    for index, camera in enumerate(
        params.get("auxiliary_cameras", {}).get("cameras", [])
    ):
        cameras.append(
            (
                f"副相机{index}",
                int(camera.get("width", 1920)),
                int(camera.get("height", 1080)),
            )
        )
    return cameras[:3]


def _release(predictor) -> None:
    del predictor
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _measure(predictor: Predictor, image: np.ndarray, repeat: int, warmup: int) -> dict:
    import torch

    kwargs = {
        "imgsz": predictor.input_size,
        "conf": predictor.conf_thres,
        "iou": predictor.iou_thres,
        "max_det": predictor.max_det,
        "verbose": False,
    }
    # 先走一遍完整 predict，把 TensorRT 上下文建好。这一步不计入结果。
    for _ in range(max(1, warmup)):
        predictor.model.predict(image, **kwargs)

    engine = predictor.model.predictor
    # 格式转换、letterbox、归一化和拷到显卡都在这里完成，位于计时之外。
    network_input = engine.preprocess([image])
    use_cuda = network_input.is_cuda
    if use_cuda:
        torch.cuda.synchronize()
    samples = []
    for _ in range(repeat):
        if use_cuda:
            started = torch.cuda.Event(enable_timing=True)
            finished = torch.cuda.Event(enable_timing=True)
            started.record()
            raw = engine.inference(network_input)
            finished.record()
            torch.cuda.synchronize()
            samples.append(float(started.elapsed_time(finished)))
        else:
            started = time.perf_counter()
            raw = engine.inference(network_input)
            samples.append((time.perf_counter() - started) * 1000.0)
        if raw is None:
            raise RuntimeError("网络没有返回原始输出")
    return {
        "mean": float(np.mean(samples)),
        "min": float(np.min(samples)),
        "max": float(np.max(samples)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="分别测量三台相机车辆网络单次推理时间")
    parser.add_argument("--params", default=str(MAIN_WS / "config" / "params.yaml"))
    parser.add_argument("--device-config", default=str(MAIN_WS / "config" / "device.yaml"))
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 1:
        raise SystemExit("--repeat 至少为 1")

    params = _load_yaml(Path(args.params))
    if not params.get("auxiliary_cameras"):
        from hik_camera.camera_config import merge_camera_config

        merge_camera_config(params)
    device = _load_yaml(Path(args.device_config))
    car = params["car_detector"]
    weights = MAIN_WS / car["weights_path"]
    if not weights.is_file():
        raise SystemExit(f"找不到车辆权重: {weights}")

    print("计时区间: 图像已转成网络输入之后，只到原始预测张量返回")
    print(f"权重: {weights}")
    print(f"输入尺寸: {car['img_size']}  预热: {args.warmup}  统计: {args.repeat}")
    print("通道转换不计入。三台依次单独加载，测的是一台模型独占显卡时的时间。")

    for name, width, height in _cameras(params, device):
        image = np.zeros((height, width, 3), dtype=np.uint8)
        predictor = Predictor(
            str(weights),
            img_size=car["img_size"],
            conf_thres=car["conf_thres"],
            iou_thres=car["iou_thres"],
            max_det=car["max_det"],
            device=params.get("device", "cuda"),
            verbose=False,
        )
        try:
            stats = _measure(predictor, image, args.repeat, args.warmup)
        finally:
            _release(predictor)
        print(
            f"{name} {width}x{height}  "
            f"网络 {stats['mean']:.2f} ms"
            f"（最小 {stats['min']:.2f}，最大 {stats['max']:.2f}）"
        )


if __name__ == "__main__":
    main()
