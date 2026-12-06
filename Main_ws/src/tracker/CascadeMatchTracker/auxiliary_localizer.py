"""副相机定位。采集仍在各自线程，检测接到主融合之前，并让主相机观测优先。"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from model.yolov12.image_utils import rgb_to_ultralytics_bgr_view
from tracker.CascadeMatchTracker.pipeline import CarStageItem
from tracker.CascadeMatchTracker.type import ProjectionMode, SingleDetectionResult
from transform.ray_renderer import PixelToWorld

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AuxCarCandidate:
    camera_index: int
    car: CarStageItem
    projector: object = field(compare=False, repr=False)


class AuxVehicleSnapshot(tuple):
    """A 阶段副相机车辆，附带各相机当时的画面。"""

    frames: Tuple[Tuple[int, np.ndarray], ...]

    def __new__(cls, candidates, frames):
        snapshot = super().__new__(cls, candidates)
        snapshot.frames = tuple(frames)
        return snapshot


class AuxVehicleSnapshot(tuple):
    """一帧副相机车辆检测。本身可当候选列表迭代，同时带着各自的原图。"""

    frames: Tuple[Tuple[int, np.ndarray], ...]

    def __new__(cls, candidates, frames=()):
        snapshot = super().__new__(cls, candidates)
        snapshot.frames = tuple(frames)
        return snapshot


def write_auxiliary_extrinsics(
    path, index: int, rotation, translation, relative_rotation=None, relative_translation=None
) -> None:
    """只改 cameras.yaml 里指定副相机的 R 和 t，保留文件其余内容。"""
    file_path = Path(path)
    lines = file_path.read_text(encoding="utf-8").splitlines(keepends=True)
    camera_starts = []
    in_section = False
    for line_index, line in enumerate(lines):
        stripped = line.lstrip()
        if line.startswith("auxiliary_cameras:"):
            in_section = True
            continue
        if in_section and line.strip() and not line.startswith((" ", "\t", "#")):
            in_section = False
        if in_section and stripped.startswith("- name:"):
            camera_starts.append(line_index)
    if index < 0 or index >= len(camera_starts):
        raise IndexError(f"副相机序号 {index} 超出配置")
    block_end = camera_starts[index + 1] if index + 1 < len(camera_starts) else len(lines)
    for line_index in range(camera_starts[index] + 1, block_end):
        if lines[line_index].strip() and not lines[line_index].startswith((" ", "\t", "#")):
            block_end = line_index
            break
    indent = "      "
    for line in lines[camera_starts[index] + 1 : block_end]:
        if line.strip() and not line.lstrip().startswith(("#", "-")):
            indent = line[: len(line) - len(line.lstrip())]
            break
    block = lines[camera_starts[index] : block_end]
    rotation_at = _key_line(block, indent, "R")
    translation_at = _key_line(block, indent, "t")
    relative_at = _key_line(block, indent, "relative_to_main")
    if rotation_at is None or translation_at is None:
        raise ValueError("副相机配置里没有 R 或 t")
    present = [item for item in (rotation_at, translation_at, relative_at) if item is not None]
    first = min(present)
    last_end = _block_end(block, indent, max(present))
    replacement = _extrinsic_yaml(
        indent, rotation, translation, relative_rotation, relative_translation
    )
    lines[camera_starts[index] + first : camera_starts[index] + last_end] = replacement
    file_path.write_text("".join(lines), encoding="utf-8")


def _key_line(block, indent: str, key: str):
    prefix = f"{indent}{key}:"
    for index, line in enumerate(block):
        if line.startswith(prefix):
            return index
    return None


def _block_end(block, indent: str, key_index: int) -> int:
    end = key_index + 1
    while end < len(block):
        line = block[end]
        stripped = line.strip()
        if (
            not stripped
            or stripped.startswith("#")
            or stripped == "]"
            or line.startswith(indent + " ")
        ):
            end += 1
            continue
        break
    return end


def _matrix_lines(indent: str, key: str, values, columns: int):
    rows = np.asarray(values, dtype=float).reshape(-1, columns)
    lines = [f"{indent}{key}: [\n"]
    for row in rows:
        lines.append(indent + "  [" + ", ".join(f"{float(value):.8f}" for value in row) + "],\n")
    lines.append(f"{indent}]\n")
    return lines


def _extrinsic_yaml(
    indent: str,
    rotation,
    translation,
    relative_rotation=None,
    relative_translation=None,
):
    lines = _matrix_lines(indent, "R", rotation, 3)
    lines.extend(_matrix_lines(indent, "t", translation, 1))
    if relative_rotation is not None and relative_translation is not None:
        lines.append(f"{indent}relative_to_main:\n")
        nested = indent + "  "
        lines.extend(_matrix_lines(nested, "R", relative_rotation, 3))
        lines.extend(_matrix_lines(nested, "t", relative_translation, 1))
    return lines


def prefer_main_camera(main_cars, aux_cars, gate_m: float):
    """副相机投影落在主相机投影附近时丢弃，其余观测接在主相机后面。"""
    gate = float(gate_m)
    main_points = [
        np.asarray(car.ray_uwb_2d[:2], dtype=float)
        for car in main_cars
        if getattr(car, "ray_uwb_2d", None) is not None
    ]
    kept = []
    next_index = max((int(car.car_index) for car in main_cars), default=-1) + 1
    for car in aux_cars:
        ray = getattr(car, "ray_uwb_2d", None)
        if ray is None:
            continue
        point = np.asarray(ray[:2], dtype=float)
        if not np.isfinite(point).all():
            continue
        if any(float(np.linalg.norm(point - main_point)) <= gate for main_point in main_points):
            continue
        kept.append(replace(car, car_index=next_index))
        next_index += 1
    return list(main_cars) + kept


class AuxiliaryLocalizer:
    def __init__(self, config: dict) -> None:
        cfg = config.get("auxiliary_cameras") or {}
        self.enabled = bool(cfg.get("enabled", False))
        self.gate_m = float(cfg.get("prefer_main_distance_m", 1.5))
        self.projectors: List[Optional[PixelToWorld]] = []
        self._entries: list = []
        self._warned = set()
        self._mesh = None
        self.preview_images = {}
        self._preview_lock = threading.Lock()
        visual = config.get("visualization") or {}
        self._overlay_style = {
            "max_width": max(320, int(visual.get("output_max_width", 1280))),
            "max_height": max(240, int(visual.get("output_max_height", 960))),
            "box_thickness": max(1, int(visual.get("box_thickness", 2))),
            "label_font_scale": max(0.1, float(visual.get("label_font_scale", 0.5))),
            "label_font_thickness": max(1, int(visual.get("label_font_thickness", 2))),
            "label_offset_y": max(0, int(visual.get("label_offset_y", 10))),
        }
        mesh = None
        if self.enabled:
            try:
                import open3d as o3d

                mesh = o3d.io.read_triangle_mesh(config["field"]["mesh_path"])
                self._mesh = mesh
            except Exception as error:
                logger.warning("副相机定位无法加载场地模型，只显示不参与定位: %s", error)
                self.enabled = False
        for index, entry in enumerate(list(cfg.get("cameras") or [])[:2]):
            stored = dict(entry or {})
            self._entries.append(stored)
            self.projectors.append(self._build_projector(index, stored, mesh))

    def set_extrinsics(self, index: int, rotation, translation) -> bool:
        """用新的外参重建这一台副相机的投影器。"""
        if index < 0 or index >= len(self._entries) or self._mesh is None:
            return False
        entry = self._entries[index]
        entry["R"] = np.asarray(rotation, dtype=float).reshape(3, 3).tolist()
        entry["t"] = np.asarray(translation, dtype=float).reshape(3, 1).tolist()
        projector = self._build_projector(index, entry, self._mesh)
        if projector is None:
            return False
        self.projectors[index] = projector
        return True

    def _build_projector(self, index: int, entry: dict, mesh):
        name = str(entry.get("name") or f"副相机{index + 1}")
        intrinsics = entry.get("K")
        distortion = entry.get("dist_coeffs")
        rotation = entry.get("R")
        translation = entry.get("t")
        if not intrinsics or not distortion or not rotation or not translation or mesh is None:
            self._warn_once(name, "内参或外参为空，只显示画面")
            return None
        try:
            return PixelToWorld(
                camera_matrix=np.array(intrinsics, dtype=np.float64),
                dist_coeffs=np.array(distortion, dtype=np.float64),
                R=np.array(rotation, dtype=np.float64),
                T=np.array(translation, dtype=np.float64),
                mesh=mesh,
            )
        except Exception as error:
            self._warn_once(name, f"投影器创建失败: {error}")
            return None

    def _warn_once(self, name: str, message: str) -> None:
        if name in self._warned:
            return
        self._warned.add(name)
        logger.warning("%s：%s", name, message)

    def detect_vehicles(self, tracker) -> AuxVehicleSnapshot:
        if not self.enabled:
            return AuxVehicleSnapshot((), ())
        try:
            from hik_camera.hik import SimpleHikCamera
        except Exception:
            return AuxVehicleSnapshot((), ())
        slots = list(getattr(SimpleHikCamera, "auxiliary_slots", []) or [])
        candidates = []
        frames = []
        for index in range(max(len(self.projectors), len(slots), 2)):
            if index >= len(slots) or slots[index].camera is None:
                continue
            try:
                image, _stamp = slots[index].camera.get_image_latest(
                    "localize", timeout=0.0
                )
            except Exception:
                continue
            if image is None:
                continue
            frames.append((index, image))
            projector = self.projectors[index] if index < len(self.projectors) else None
            candidates.extend(
                self._vehicles_from_image(tracker, index, image, projector)
            )
        return AuxVehicleSnapshot(candidates, frames)

    def merge(self, tracker, main_cars, faction, candidates=None):
        if not self.enabled:
            return list(main_cars)
        if candidates is None:
            candidates = self.detect_vehicles(tracker)
        ready = getattr(candidates, "ready_detections", None)
        if ready is not None:
            if not ready:
                return list(main_cars)
            aux_cars = tracker._build_car_observations(list(ready), faction)
            return prefer_main_camera(main_cars, aux_cars, self.gate_m)
        frames = getattr(candidates, "frames", ())
        detections = self._detect_armors(tracker, candidates, time.monotonic())
        self._publish_previews(frames, candidates, detections)
        if not detections:
            return list(main_cars)
        aux_cars = tracker._build_car_observations(detections, faction)
        return prefer_main_camera(main_cars, aux_cars, self.gate_m)

    def _publish_previews(self, frames, candidates, detections) -> None:
        if not frames:
            return
        from utils.async_visualization import draw_overlay, snapshot_detections

        grouped = {}
        for candidate, detection in zip(candidates, detections):
            grouped.setdefault(int(candidate.camera_index), []).append(detection)
        rendered = {}
        for index, image in frames:
            rendered[int(index)] = draw_overlay(
                image,
                snapshot_detections(grouped.get(int(index), ())),
                max_width=self._overlay_style["max_width"],
                max_height=self._overlay_style["max_height"],
                box_thickness=self._overlay_style["box_thickness"],
                label_font_scale=self._overlay_style["label_font_scale"],
                label_font_thickness=self._overlay_style["label_font_thickness"],
                label_offset_y=self._overlay_style["label_offset_y"],
            )
        with self._preview_lock:
            updated = dict(self.preview_images)
            updated.update(rendered)
            self.preview_images = updated

    def _vehicles_from_image(
        self, tracker, camera_index, image, projector, predictor=None
    ):
        predictor = tracker.car_detector if predictor is None else predictor
        resized = cv2.resize(
            image,
            (predictor.input_size, predictor.input_size),
            interpolation=cv2.INTER_LINEAR,
        )
        result = predictor.model.predict(
            rgb_to_ultralytics_bgr_view(resized),
            imgsz=predictor.input_size,
            conf=predictor.conf_thres,
            iou=predictor.iou_thres,
            max_det=predictor.max_det,
            verbose=False,
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []
        import torch

        packed = torch.cat(
            (
                result.boxes.xyxyn,
                result.boxes.conf[:, None],
                result.boxes.cls[:, None],
            ),
            dim=1,
        ).detach().cpu().numpy()
        height, width = image.shape[:2]
        packed[:, [0, 2]] *= width
        packed[:, [1, 3]] *= height
        cars = []
        for detection_index, (x1, y1, x2, y2, confidence, class_id) in enumerate(packed):
            box = [float(x1), float(y1), float(x2), float(y2)]
            clipped = tracker._clip_box(box, width, height)
            if clipped is None:
                continue
            left, top, right, bottom = [int(value) for value in clipped]
            roi = np.ascontiguousarray(image[top:bottom, left:right])
            if roi.size == 0:
                continue
            cars.append(
                AuxCarCandidate(
                    camera_index=camera_index,
                    projector=projector,
                    car=CarStageItem(
                        car_class_id=int(class_id),
                        car_box=tuple(float(value) for value in clipped),
                        car_conf=float(confidence),
                        track_id=20000 + camera_index * 100 + detection_index,
                        vehicle_roi=roi,
                    ),
                )
            )
        return cars

    def _detect_armors(
        self, tracker, candidates: Sequence[AuxCarCandidate], stamp: float, armor_detector=None
    ):
        if not candidates:
            return []
        crops = [candidate.car.vehicle_roi for candidate in candidates]
        detector = tracker.armor_detector if armor_detector is None else armor_detector
        armor_batches, _ = detector.predict_batch(crops)
        detections = []
        for raw_armors, candidate in zip(armor_batches, candidates):
            car = candidate.car
            crop = car.vehicle_roi
            armor_observations = tracker._parse_armor_observations(
                raw_armors, crop.shape[1], crop.shape[0]
            )
            selected = tracker._select_armor(armor_observations)
            pos_3d = self._project(candidate.projector, car.car_box)
            detections.append(
                SingleDetectionResult(
                    class_id=-1 if selected is None else selected.raw_class_id,
                    class_conf=0.0 if selected is None else selected.combined_confidence,
                    armor_box=[0.0, 0.0, 0.0, 0.0] if selected is None else list(selected.armor_box),
                    car_box=list(car.car_box),
                    car_conf=float(car.car_conf),
                    pos_3d=pos_3d,
                    time_stamp=float(stamp),
                    bot_id=int(car.track_id),
                    armor_observations=armor_observations,
                    selected_armor=selected,
                    projection_mode=ProjectionMode.DIRECT,
                )
            )
        return detections

    @staticmethod
    def _project(projector, car_box) -> Optional[list]:
        if projector is None:
            return None
        u = (float(car_box[0]) + float(car_box[2])) * 0.5
        v = float(car_box[3])
        point = projector.pixel_to_world((u, v))
        if point is None:
            return None
        values = [float(value) for value in point]
        if len(values) < 3 or not np.isfinite(values[:3]).all():
            return None
        return values[:3]
