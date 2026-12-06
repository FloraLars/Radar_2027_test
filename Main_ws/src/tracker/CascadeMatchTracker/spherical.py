"""飞行器球坐标卡尔曼。状态为方位角、俯仰角、距离及其变化率。"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from tracker.CascadeMatchTracker.kalman import KalmanFilter


def _wrap_angle(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def _as_vector(values, size: int) -> np.ndarray:
    vector = np.asarray(values, dtype=float).reshape(-1)
    if vector.size != size:
        raise ValueError(f"expected {size} values, got {vector.size}")
    return vector


class SphericalKalmanFilter:
    """恒定变化率模型。测量是方位角、俯仰角和距离。"""

    def __init__(
        self,
        angle_accel_std: float = 0.5,
        range_accel_std: float = 3.0,
        azimuth_std_rad: float = 0.005,
        elevation_std_rad: float = 0.005,
        range_std_m: float = 0.05,
        initial_angle_std_rad: float = 0.05,
        initial_range_std_m: float = 0.25,
        initial_angle_rate_std: float = 0.5,
        initial_range_rate_std: float = 2.0,
        dt: float = 0.1,
    ) -> None:
        self.angle_accel_std = float(angle_accel_std)
        self.range_accel_std = float(range_accel_std)
        self.dt = float(dt)
        self.kf = KalmanFilter(dim_x=6, dim_z=3)
        self.kf.H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            ]
        )
        self.kf.R = np.diag(
            [
                float(azimuth_std_rad) ** 2,
                float(elevation_std_rad) ** 2,
                float(range_std_m) ** 2,
            ]
        )
        self._initial_std = (
            float(initial_angle_std_rad),
            float(initial_range_std_m),
            float(initial_angle_rate_std),
            float(initial_range_rate_std),
        )
        self._set_transition(self.dt)
        self.reset((0.0, 0.0, 1.0))

    def _set_transition(self, dt: float) -> None:
        self.dt = float(dt)
        self.kf.F = np.array(
            [
                [1.0, 0.0, 0.0, dt, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, dt, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, dt],
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ]
        )
        self.kf.Q = np.zeros((6, 6))
        for index, sigma in (
            (0, self.angle_accel_std),
            (1, self.angle_accel_std),
            (2, self.range_accel_std),
        ):
            variance = float(sigma) ** 2
            self.kf.Q[index, index] = variance * dt**4 / 4.0
            self.kf.Q[index, index + 3] = variance * dt**3 / 2.0
            self.kf.Q[index + 3, index] = variance * dt**3 / 2.0
            self.kf.Q[index + 3, index + 3] = variance * dt**2

    def predict(self, dt: Optional[float] = None) -> Tuple[float, float, float]:
        if dt is None:
            dt = self.dt
        self._set_transition(float(dt))
        self.kf.predict()
        self._normalize_state()
        return self.measurement()

    def update(self, measurement: Sequence[float]) -> Tuple[float, float, float]:
        measured = _as_vector(measurement, 3)
        predicted = _as_vector(self.kf.H @ self.kf.x, 3)
        innovation = np.array(
            [
                _wrap_angle(measured[0] - predicted[0]),
                _wrap_angle(measured[1] - predicted[1]),
                measured[2] - predicted[2],
            ]
        )
        self.kf.update(predicted + innovation)
        self._normalize_state()
        return self.measurement()

    def reset(self, measurement: Sequence[float]) -> None:
        measured = _as_vector(measurement, 3)
        angle_std, range_std, angle_rate_std, range_rate_std = self._initial_std
        self.kf.x = np.array(
            [
                _wrap_angle(measured[0]),
                _wrap_angle(measured[1]),
                float(measured[2]),
                0.0,
                0.0,
                0.0,
            ]
        )
        self.kf.P = np.diag(
            [
                angle_std**2,
                angle_std**2,
                range_std**2,
                angle_rate_std**2,
                angle_rate_std**2,
                range_rate_std**2,
            ]
        )

    def measurement(self) -> Tuple[float, float, float]:
        state = _as_vector(self.kf.x, 6)
        return float(state[0]), float(state[1]), float(state[2])

    def _normalize_state(self) -> None:
        state = _as_vector(self.kf.x, 6)
        state[0] = _wrap_angle(state[0])
        state[1] = _wrap_angle(state[1])
        if state[2] < 0.0:
            state[2] = 0.0
            state[5] = 0.0
        self.kf.x = state


class FlySphericalTracker:
    """把 rm_frame 下的飞行器聚类中心关联到球坐标轨迹。"""

    def __init__(self, config: Optional[dict] = None) -> None:
        cfg = config or {}
        origin = cfg.get("origin_xyz", [1.5, 12.6, 0.6])
        self.origin = _as_vector(origin, 3)
        self.default_dt = float(cfg.get("default_dt_sec", 0.1))
        self.min_dt = float(cfg.get("min_dt_sec", 0.001))
        self.max_dt = float(cfg.get("max_dt_sec", 0.5))
        self.gate_m = float(cfg.get("associate_gate_m", 1.5))
        self.max_miss_frames = int(cfg.get("max_miss_frames", 5))
        self.min_range_m = float(cfg.get("min_range_m", 0.3))
        self._filter_args = {
            "angle_accel_std": float(cfg.get("process_angle_accel_std", 0.5)),
            "range_accel_std": float(cfg.get("process_range_accel_std", 3.0)),
            "azimuth_std_rad": float(cfg.get("measurement_azimuth_std_rad", 0.005)),
            "elevation_std_rad": float(cfg.get("measurement_elevation_std_rad", 0.005)),
            "range_std_m": float(cfg.get("measurement_range_std_m", 0.05)),
            "initial_angle_std_rad": float(cfg.get("initial_angle_std_rad", 0.05)),
            "initial_range_std_m": float(cfg.get("initial_range_std_m", 0.25)),
            "initial_angle_rate_std": float(cfg.get("initial_angle_rate_std", 0.5)),
            "initial_range_rate_std": float(cfg.get("initial_range_rate_std", 2.0)),
            "dt": self.default_dt,
        }
        self.tracks: List[_FlyTrack] = []
        self._last_stamp: Optional[float] = None

    def track(
        self, points_xyz: Sequence[Sequence[float]], stamp_sec: Optional[float]
    ) -> Tuple[Tuple[float, float, float], ...]:
        measurements = []
        for point in points_xyz or []:
            spherical = self._to_spherical(point)
            if spherical is not None:
                measurements.append((np.asarray(point[:3], dtype=float), spherical))
        if stamp_sec is None or not math.isfinite(float(stamp_sec)):
            stamp_sec = None
        else:
            stamp_sec = float(stamp_sec)
        if (
            stamp_sec is not None
            and self._last_stamp is not None
            and abs(stamp_sec - self._last_stamp) <= 1e-6
        ):
            return self._positions()

        dt = self._resolve_dt(stamp_sec)
        predicted = [track.predict(dt, self.origin) for track in self.tracks]
        matched_tracks = set()
        matched_measurements = set()
        candidates = []
        for track_index, predicted_xyz in enumerate(predicted):
            for measurement_index, (xyz, _spherical) in enumerate(measurements):
                distance = float(np.linalg.norm(predicted_xyz - xyz))
                if distance <= self.gate_m:
                    candidates.append((distance, track_index, measurement_index))
        for _distance, track_index, measurement_index in sorted(candidates):
            if track_index in matched_tracks or measurement_index in matched_measurements:
                continue
            _xyz, spherical = measurements[measurement_index]
            self.tracks[track_index].update(spherical)
            matched_tracks.add(track_index)
            matched_measurements.add(measurement_index)

        surviving = []
        for track_index, track in enumerate(self.tracks):
            if track_index not in matched_tracks:
                track.miss_count += 1
            if track.miss_count <= self.max_miss_frames:
                surviving.append(track)
        for measurement_index, (_xyz, spherical) in enumerate(measurements):
            if measurement_index in matched_measurements:
                continue
            surviving.append(_FlyTrack(self._filter_args, spherical))
        self.tracks = surviving
        if stamp_sec is not None:
            self._last_stamp = stamp_sec
        return self._positions()

    def _resolve_dt(self, stamp_sec: Optional[float]) -> float:
        if stamp_sec is None or self._last_stamp is None:
            return self.default_dt
        dt = stamp_sec - self._last_stamp
        if not math.isfinite(dt) or dt <= 0.0:
            return self.default_dt
        return min(self.max_dt, max(self.min_dt, dt))

    def _to_spherical(self, point: Sequence[float]):
        if len(point) < 3:
            return None
        try:
            relative = _as_vector(point[:3], 3) - self.origin
        except (TypeError, ValueError):
            return None
        if not np.isfinite(relative).all():
            return None
        range_m = float(np.linalg.norm(relative))
        if range_m < self.min_range_m:
            return None
        azimuth = math.atan2(float(relative[1]), float(relative[0]))
        horizontal = math.hypot(float(relative[0]), float(relative[1]))
        elevation = math.atan2(float(relative[2]), horizontal)
        return azimuth, elevation, range_m

    def _positions(self) -> Tuple[Tuple[float, float, float], ...]:
        ordered = sorted(self.tracks, key=lambda track: (-track.age, track.miss_count))
        return tuple(track.xyz(self.origin) for track in ordered)


class _FlyTrack:
    def __init__(self, filter_args: dict, measurement: Tuple[float, float, float]) -> None:
        self.filter = SphericalKalmanFilter(**filter_args)
        self.filter.reset(measurement)
        self.miss_count = 0
        self.age = 1

    def predict(self, dt: float, origin: np.ndarray) -> np.ndarray:
        azimuth, elevation, range_m = self.filter.predict(dt)
        return origin + _spherical_to_relative(azimuth, elevation, range_m)

    def update(self, measurement: Tuple[float, float, float]) -> None:
        self.filter.update(measurement)
        self.miss_count = 0
        self.age += 1

    def xyz(self, origin: np.ndarray) -> Tuple[float, float, float]:
        azimuth, elevation, range_m = self.filter.measurement()
        relative = _spherical_to_relative(azimuth, elevation, range_m)
        position = origin + relative
        return float(position[0]), float(position[1]), float(position[2])


def _spherical_to_relative(azimuth: float, elevation: float, range_m: float) -> np.ndarray:
    horizontal = range_m * math.cos(elevation)
    return np.array(
        [
            horizontal * math.cos(azimuth),
            horizontal * math.sin(azimuth),
            range_m * math.sin(elevation),
        ]
    )
