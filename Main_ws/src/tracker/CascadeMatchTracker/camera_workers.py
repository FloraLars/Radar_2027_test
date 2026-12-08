"""三台相机各自取图。主相机线程完成车辆检测和装甲检测，融合线程只使用这份结果。"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class MainRecognition:
    sequence: int
    frame: np.ndarray
    stamp: object
    cars: tuple
    detections: tuple | None
    car_timings: dict
    ready_monotonic: float
    armor_timings: dict | None = None


@dataclass
class AuxRecognition:
    candidates: tuple
    frames: tuple
    detections: tuple
    stamp: object = None


SHARED_BUFFER_SIZE = 12


@dataclass
class SharedRecognition:
    """同一缓冲区里的一条识别结果，用来源区分三台相机。"""

    source: str
    result: object


class CameraRecognitionPool:
    """主相机单独线程用已加载模型，结果进缓冲区。两台副相机共用第二份权重，落点直接发布。"""

    def __init__(self, camera, tracker, aux_localizer, stop_event: threading.Event, measurement_filter=None) -> None:
        self.camera = camera
        self.tracker = tracker
        self.aux_localizer = aux_localizer
        self.measurement_filter = measurement_filter
        self._stop = stop_event
        self._aux_turn = threading.Condition()
        self._aux_waiters: deque[int] = deque()
        self._aux_car_model = None
        self._aux_armor_model = None
        self._condition = threading.Condition()
        self._buffer: deque[SharedRecognition] = deque(maxlen=SHARED_BUFFER_SIZE)
        self._main_sequence = 0
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        try:
            self.camera.register_group("recognize")
        except Exception:
            logger.exception("主相机识别线程无法注册取图组")
        self._load_aux_models()
        workers = [
            ("camera-recognize-main", self._main_loop),
            ("camera-recognize-aux-0", lambda: self._aux_loop(0)),
            ("camera-recognize-aux-1", lambda: self._aux_loop(1)),
        ]
        for name, target in workers:
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        with self._aux_turn:
            self._aux_turn.notify_all()
        with self._condition:
            self._condition.notify_all()
        for thread in self._threads:
            thread.join(timeout=2.0)
        self._threads.clear()

    def wait_main(self, timeout: float) -> Optional[MainRecognition]:
        """在同一缓冲区里取出下一条主相机结果。停机或超时时返回空。"""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._condition:
            while True:
                main_index = next(
                    (
                        index
                        for index, item in enumerate(self._buffer)
                        if item.source == "main"
                    ),
                    None,
                )
                if main_index is not None:
                    chosen = self._buffer[main_index]
                    remaining = [
                        item
                        for index, item in enumerate(self._buffer)
                        if index != main_index
                    ]
                    self._buffer.clear()
                    self._buffer.extend(remaining)
                    return chosen.result
                remaining_time = deadline - time.monotonic()
                if remaining_time <= 0 or self._stop.is_set():
                    return None
                self._condition.wait(remaining_time)

    def _publish(self, source: str, result) -> None:
        with self._condition:
            self._buffer.append(SharedRecognition(source, result))
            self._condition.notify_all()

    def _main_loop(self) -> None:
        while not self._stop.is_set():
            frame, stamp = self.camera.get_image_latest("recognize", timeout=0.2)
            if frame is None:
                continue
            cars, car_timings = self.tracker.detect_cars(frame)
            observed_at = time.monotonic()
            detections, _, armor_timings = self.tracker.detect_armors(
                frame, cars, observed_at
            )
            with self._condition:
                self._main_sequence += 1
                sequence = self._main_sequence
            self._publish(
                "main",
                MainRecognition(
                    sequence=sequence,
                    frame=frame,
                    stamp=stamp,
                    cars=tuple(cars),
                    detections=tuple(detections),
                    car_timings=dict(car_timings),
                    ready_monotonic=time.monotonic(),
                    armor_timings=dict(armor_timings),
                )
            )

    def _aux_loop(self, index: int) -> None:
        if self._aux_car_model is None or self._aux_armor_model is None:
            logger.error("副相机 %s 没有可用的共享模型，识别线程退出", index)
            return
        while not self._stop.is_set():
            if not getattr(self.aux_localizer, "enabled", False):
                time.sleep(0.2)
                continue
            camera = self._aux_camera(index)
            if camera is None:
                time.sleep(0.2)
                continue
            camera.register_group("recognize")
            image, stamp = camera.get_image_latest("recognize", timeout=0.2)
            if image is None:
                continue
            projector = None
            projectors = getattr(self.aux_localizer, "projectors", [])
            if index < len(projectors):
                projector = projectors[index]
            recognized = self._infer_aux_when_ready(
                index,
                lambda: self._recognize_aux(index, image, projector),
            )
            if recognized is None:
                continue
            candidates, detections = recognized
            result = AuxRecognition(
                candidates=candidates,
                frames=((index, image),),
                detections=detections,
                stamp=stamp,
            )
            self.aux_localizer._publish_previews(
                result.frames, result.candidates, result.detections
            )
            if self.measurement_filter is not None:
                faction = getattr(self.tracker, "faction", None)
                self.measurement_filter.publish_aux(index, stamp, result.detections, faction)

    def _recognize_aux(self, index: int, image, projector):
        candidates = tuple(
            self.aux_localizer._vehicles_from_image(
                self.tracker,
                index,
                image,
                projector,
                predictor=self._aux_car_model,
            )
        )
        detections = tuple(
            self.aux_localizer._detect_armors(
                self.tracker,
                candidates,
                time.monotonic(),
                armor_detector=self._aux_armor_model,
            )
        )
        return candidates, detections

    def _infer_aux_when_ready(self, index: int, infer):
        """两台副相机都在等时按排队顺序用模型；只有一台在等时立刻用。"""
        with self._aux_turn:
            self._aux_waiters.append(index)
            try:
                while not self._stop.is_set() and self._aux_waiters[0] != index:
                    self._aux_turn.wait(timeout=0.05)
                if self._stop.is_set():
                    return None
                return infer()
            finally:
                self._aux_waiters.remove(index)
                self._aux_turn.notify_all()

    def _load_aux_models(self) -> None:
        """再加载一份权重，供两台副相机串行共用。主相机继续用 tracker 里的那一份。"""
        try:
            from model.armor_detector import TwoStepArmorDetectorClassifier
            from model.yolov12.predictor import Predictor

            config = self.tracker.config
            car_cfg = config["car_detector"]
            aux_weights = car_cfg.get("aux_weights_path", "weights/car/best_640.engine")
            aux_img_size = int(car_cfg.get("aux_img_size", 640))
            self._aux_car_model = Predictor(
                model_path=aux_weights,
                img_size=aux_img_size,
                max_det=car_cfg["max_det"],
                conf_thres=car_cfg["conf_thres"],
                iou_thres=car_cfg["iou_thres"],
                device=config["device"],
                verbose=False,
            )
            self._aux_armor_model = TwoStepArmorDetectorClassifier.from_config(config)
            logger.info(
                "两台副相机共用车辆权重 %s，输入 %d",
                aux_weights,
                aux_img_size,
            )
        except Exception:
            logger.exception("副相机共享权重加载失败")
            self._aux_car_model = None
            self._aux_armor_model = None

    @staticmethod
    def _aux_camera(index: int):
        try:
            from hik_camera.hik import SimpleHikCamera
        except Exception:
            return None
        slots = list(getattr(SimpleHikCamera, "auxiliary_slots", []) or [])
        if index >= len(slots):
            return None
        return slots[index].camera
