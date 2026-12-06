"""主相机雷达测量和副相机测量分开发布，卡尔曼只在订阅里做一次。"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass

from tracker.CascadeMatchTracker.kalman import KalmanFilter2d
from tracker.CascadeMatchTracker.type import FrameSource, IdentityState

MAIN_LIDAR_TOPIC = "/fusion/main_lidar_measurements"
AUX_POSITION_TOPIC = "/fusion/auxiliary_positions"

_MEASURED = {
    FrameSource.CAMERA_LIDAR,
    FrameSource.GRAY_CAMERA_LIDAR,
    FrameSource.ALLY_LIDAR,
    FrameSource.ALLY_FEEDBACK,
    FrameSource.LIDAR_HISTORY,
}


@dataclass
class FilteredPosition:
    x: float
    y: float
    source: str
    identity_state: str
    stamp: float


def field_xy(pos_3d, faction) -> tuple | None:
    """把相机射线落点换成场地平面坐标。"""
    if pos_3d is None or len(pos_3d) < 2:
        return None
    try:
        raw = [float(pos_3d[0]), float(pos_3d[1]), float(pos_3d[2]) if len(pos_3d) > 2 else 0.0]
    except (TypeError, ValueError):
        return None
    if not all(value == value for value in raw):
        return None
    x, y = raw[0], raw[1]
    if getattr(faction, "name", "RED") != "RED":
        x, y = 28.0 - x, 15.0 - y
    if not (0.0 <= x <= 28.0 and 0.0 <= y <= 15.0):
        return None
    return x, y


def _encode(stamp, cars) -> str:
    return json.dumps({"stamp": None if stamp is None else float(stamp), "cars": cars}, ensure_ascii=False)


def _decode(payload: str):
    message = json.loads(payload)
    stamp = message.get("stamp")
    cars = []
    for car in message.get("cars") or []:
        class_id = int(car["class_id"])
        if not 0 <= class_id <= 9:
            continue
        cars.append(
            {
                "class_id": class_id,
                "x": float(car["x"]),
                "y": float(car["y"]),
                "source": str(car.get("source") or "auxiliary"),
                "identity_state": str(car.get("identity_state") or IdentityState.CONFIRMED.value),
                "camera_index": car.get("camera_index"),
            }
        )
    return None if stamp is None else float(stamp), cars


class _TrackFilter:
    def __init__(self) -> None:
        self.kalman = KalmanFilter2d(initial_pos=[0.0, 0.0], q_std=2.0, r_std=0.2, dt=0.033)
        self.ready = False
        self.last_stamp = None
        self.source = "invalid"
        self.identity_state = IdentityState.UNSEEN.value

    def update(self, x: float, y: float, stamp, source: str, identity_state: str) -> tuple[float, float]:
        if self.ready and stamp is not None and self.last_stamp is not None:
            dt = float(stamp) - float(self.last_stamp)
            if dt > 1e-4:
                self.kalman.predict(dt=min(dt, 0.5))
        if not self.ready:
            self.kalman.hard_reset([x, y], initial_position_std_m=0.5, initial_velocity_std_mps=1.0)
            self.ready = True
        else:
            self.kalman.update([x, y])
        if stamp is not None:
            self.last_stamp = float(stamp)
        self.source = source
        self.identity_state = identity_state
        position = self.kalman.get_position()
        return float(position[0]), float(position[1])


class MeasurementFilter:
    """订阅两路车辆测量，按车号各维持一套二维卡尔曼。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._filters = {class_id: _TrackFilter() for class_id in range(10)}
        self._positions: dict[int, FilteredPosition] = {}
        self._node = None
        self._main_pub = None
        self._aux_pub = None
        self._executor = None
        self._thread = None
        self._updated = threading.Event()

    def start(self) -> None:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from std_msgs.msg import String

        owner = self

        class _Node(Node):
            def __init__(self) -> None:
                super().__init__("measurement_filter")
                self.create_subscription(String, MAIN_LIDAR_TOPIC, self._on_main, 10)
                self.create_subscription(String, AUX_POSITION_TOPIC, self._on_aux, 10)

            def _on_main(self, message: String) -> None:
                owner._on_message(message.data)

            def _on_aux(self, message: String) -> None:
                owner._on_message(message.data)

        if not rclpy.ok():
            return
        self._node = _Node()
        self._main_pub = self._node.create_publisher(String, MAIN_LIDAR_TOPIC, 10)
        self._aux_pub = self._node.create_publisher(String, AUX_POSITION_TOPIC, 10)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._thread = threading.Thread(target=self._executor.spin, name="measurement-filter", daemon=True)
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
        self._main_pub = None
        self._aux_pub = None

    def publish_main(self, tracks, stamp) -> None:
        """发布这一帧主相机和雷达配上的原始测量，不是滤波位置。"""
        cars = []
        for track in tracks:
            if track.frame_source not in _MEASURED:
                continue
            if track.last_measurement_position is None:
                continue
            if track.last_update_monotonic is None or abs(float(track.last_update_monotonic) - float(stamp)) > 1e-6:
                continue
            point = track.last_measurement_position
            cars.append(
                {
                    "class_id": int(track.class_id),
                    "x": float(point[0]),
                    "y": float(point[1]),
                    "source": track.frame_source.value,
                    "identity_state": track.identity_state.value,
                }
            )
        self._publish(self._main_pub, stamp, cars)

    def publish_aux(self, camera_index: int, stamp, detections, faction) -> None:
        """发布副相机投影后的场地坐标。"""
        cars = []
        for detection in detections:
            point = field_xy(getattr(detection, "pos_3d", None), faction)
            class_id = int(getattr(detection, "class_id", -1))
            if point is None or not 0 <= class_id <= 9:
                continue
            cars.append(
                {
                    "class_id": class_id,
                    "x": point[0],
                    "y": point[1],
                    "source": "auxiliary",
                    "identity_state": IdentityState.CONFIRMED.value,
                    "camera_index": int(camera_index),
                }
            )
        self._publish(self._aux_pub, stamp, cars, wait=False)

    def apply(self, tracks) -> None:
        """用订阅端滤出的位置覆盖本帧要显示和发送的坐标。"""
        with self._lock:
            positions = dict(self._positions)
        for track in tracks:
            filtered = positions.get(int(track.class_id))
            if filtered is None:
                continue
            track.output_position_2d_m = [filtered.x, filtered.y]
            track.pos_3d = [filtered.x, filtered.y, 0.0]
            track.output_valid = True

    def _publish(self, publisher, stamp, cars, wait: bool = True) -> None:
        from std_msgs.msg import String

        if publisher is None:
            return
        self._updated.clear()
        publisher.publish(String(data=_encode(stamp, cars)))
        if wait and cars:
            self._updated.wait(0.05)

    def _on_message(self, payload: str) -> None:
        try:
            stamp, cars = _decode(payload)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            return
        with self._lock:
            for car in cars:
                track_filter = self._filters[car["class_id"]]
                x, y = track_filter.update(
                    car["x"], car["y"], stamp, car["source"], car["identity_state"]
                )
                self._positions[car["class_id"]] = FilteredPosition(
                    x=x,
                    y=y,
                    source=car["source"],
                    identity_state=car["identity_state"],
                    stamp=0.0 if stamp is None else stamp,
                )
        self._updated.set()
