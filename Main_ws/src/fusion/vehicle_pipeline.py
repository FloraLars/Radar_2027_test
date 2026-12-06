"""车辆信息怎么来，只看这个文件。

1. 主相机检测在本进程里完成，并和内存里的雷达点配对。
2. 配对得到的原始测量发到 /fusion/main_lidar_measurements。
3. 两台副相机各自检测，场地坐标发到 /fusion/auxiliary_positions，不参与这次配对。
4. 卡尔曼只在订阅这两个话题的回调里更新。界面和裁判用这份位置。

雷达点本身仍由雷达进程写入 LidarClient；这里只读它已经复制好的快照。
"""

from __future__ import annotations

import json
import threading
from typing import Optional, Sequence

from tracker.CascadeMatchTracker.auxiliary_localizer import AuxVehicleSnapshot
from tracker.CascadeMatchTracker.camera_workers import take_matching_aux
from tracker.CascadeMatchTracker.type import (
    ArmorColor,
    ArmorObservation,
    ProjectionMode,
    SingleDetectionResult,
)

AUX_TOPIC = "/fusion/auxiliary_vehicles"
AUX_HISTORY = 12


def lidar_points_in_memory(snapshot) -> tuple:
    """读当前进程里的雷达点。不访问 ROS。"""
    if snapshot is None:
        return ()
    points = getattr(snapshot, "points_xy_m", ()) or ()
    kept = []
    for point in points:
        if point is None or len(point) < 2:
            continue
        kept.append((float(point[0]), float(point[1])))
    return tuple(kept)


def build_fused_cars(tracker, main_detections, faction, lidar_snapshot, aux_snapshot, aux_localizer):
    """按固定顺序生成这一帧要跟踪的车辆观测。"""
    main_cars = tracker._build_car_observations(main_detections, faction)
    # 雷达配对使用的就是这份内存点。process_observations 会再按阵营做镜像和年龄检查。
    _points = lidar_points_in_memory(lidar_snapshot)
    del _points
    if aux_localizer is None:
        return list(main_cars)
    return aux_localizer.merge(tracker, main_cars, faction, aux_snapshot)


def _armor_to_dict(armor: Optional[ArmorObservation]):
    if armor is None:
        return None
    return {
        "armor_box": [float(value) for value in armor.armor_box],
        "armor_confidence": float(armor.armor_confidence),
        "digit_index": int(armor.digit_index),
        "digit_confidence": float(armor.digit_confidence),
        "color": armor.color.value,
        "raw_class_id": int(armor.raw_class_id),
        "combined_confidence": float(armor.combined_confidence),
    }


def _armor_from_dict(payload) -> Optional[ArmorObservation]:
    if not payload:
        return None
    return ArmorObservation(
        armor_box=tuple(float(value) for value in payload["armor_box"]),
        armor_confidence=float(payload["armor_confidence"]),
        digit_index=int(payload["digit_index"]),
        digit_confidence=float(payload["digit_confidence"]),
        color=ArmorColor(payload["color"]),
        raw_class_id=int(payload["raw_class_id"]),
        combined_confidence=float(payload["combined_confidence"]),
    )


def encode_aux_vehicles(camera_index: int, stamp, detections: Sequence[SingleDetectionResult]) -> str:
    """副相机车辆检测写成一条 ROS 字符串消息。"""
    cars = []
    for detection in detections:
        cars.append(
            {
                "class_id": int(detection.class_id),
                "class_conf": float(detection.class_conf),
                "armor_box": [float(value) for value in detection.armor_box],
                "car_box": [float(value) for value in detection.car_box],
                "car_conf": float(detection.car_conf),
                "pos_3d": None
                if detection.pos_3d is None
                else [float(value) for value in detection.pos_3d[:3]],
                "bot_id": int(detection.bot_id),
                "projection_mode": detection.projection_mode.value,
                "armor_observations": [
                    _armor_to_dict(armor) for armor in detection.armor_observations
                ],
                "selected_armor": _armor_to_dict(detection.selected_armor),
            }
        )
    try:
        stamp_value = float(stamp)
    except (TypeError, ValueError):
        stamp_value = None
    return json.dumps(
        {"camera_index": int(camera_index), "stamp": stamp_value, "cars": cars},
        ensure_ascii=False,
    )


def decode_aux_vehicles(payload: str) -> tuple[int, Optional[float], tuple]:
    message = json.loads(payload)
    detections = []
    for car in message.get("cars") or []:
        observations = tuple(
            _armor_from_dict(item) for item in car.get("armor_observations") or []
        )
        detections.append(
            SingleDetectionResult(
                class_id=int(car["class_id"]),
                class_conf=float(car["class_conf"]),
                armor_box=[float(value) for value in car["armor_box"]],
                car_box=[float(value) for value in car["car_box"]],
                car_conf=float(car["car_conf"]),
                pos_3d=None if car.get("pos_3d") is None else [float(value) for value in car["pos_3d"]],
                time_stamp=float(message["stamp"] or 0.0),
                bot_id=int(car["bot_id"]),
                armor_observations=observations,
                selected_armor=_armor_from_dict(car.get("selected_armor")),
                projection_mode=ProjectionMode(car.get("projection_mode", "direct")),
            )
        )
    stamp = message.get("stamp")
    return int(message["camera_index"]), None if stamp is None else float(stamp), tuple(detections)


class _AuxRecord:
    def __init__(self, stamp, detections):
        self.stamp = stamp
        self.detections = detections


class AuxiliaryVehicleBus:
    """两台副相机发布车辆信息，融合线程按主相机时间戳取回。"""

    def __init__(self, topic: str = AUX_TOPIC) -> None:
        self.topic = topic
        self._lock = threading.Lock()
        self._history = {0: [], 1: []}
        self._node = None
        self._publisher = None
        self._executor = None
        self._thread = None

    def start(self) -> None:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from std_msgs.msg import String

        class _Node(Node):
            def __init__(self, owner: "AuxiliaryVehicleBus") -> None:
                super().__init__("auxiliary_vehicle_bus")
                self._owner = owner
                self._publisher = self.create_publisher(String, owner.topic, 10)
                self.create_subscription(String, owner.topic, self._on_message, 10)

            def _on_message(self, message: String) -> None:
                try:
                    camera_index, stamp, detections = decode_aux_vehicles(message.data)
                except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                    return
                if camera_index not in (0, 1):
                    return
                self._owner._remember(camera_index, stamp, detections)

        if not rclpy.ok():
            return
        self._node = _Node(self)
        self._publisher = self._node._publisher
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._thread = threading.Thread(target=self._executor.spin, name="aux-vehicle-ros", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._executor is not None:
            self._executor.shutdown()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._node is not None:
            self._node.destroy_node()
        self._executor = None
        self._thread = None
        self._node = None
        self._publisher = None

    def publish_detections(self, camera_index: int, stamp, detections) -> None:
        """副相机线程调用。融合侧只通过订阅看到这些车。"""
        from std_msgs.msg import String

        publisher = self._publisher
        if publisher is None:
            return
        text = encode_aux_vehicles(camera_index, stamp, detections)
        publisher.publish(String(data=text))

    def _remember(self, camera_index: int, stamp, detections) -> None:
        with self._lock:
            history = self._history.setdefault(int(camera_index), [])
            history.append(_AuxRecord(stamp, detections))
            if len(history) > AUX_HISTORY:
                del history[: len(history) - AUX_HISTORY]

    def vehicles_near(self, main_stamp, window_sec: float = 0.15) -> AuxVehicleSnapshot:
        """取两台副相机里不比主相机新、且时间最近的一帧。"""
        with self._lock:
            stored = {index: list(records) for index, records in self._history.items()}
        detections = []
        remaining = {}
        for camera_index in (0, 1):
            chosen, rest = take_matching_aux(stored.get(camera_index, ()), main_stamp, window_sec)
            remaining[camera_index] = list(rest)
            if chosen is not None:
                detections.extend(chosen.detections)
        with self._lock:
            self._history = remaining
        snapshot = AuxVehicleSnapshot((), ())
        snapshot.ready_detections = tuple(detections)
        return snapshot
