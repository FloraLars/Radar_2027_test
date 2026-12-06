import math
import unittest

import numpy as np

from tracker.CascadeMatchTracker.spherical import FlySphericalTracker, SphericalKalmanFilter


ORIGIN = (1.5, 12.6, 0.6)


def world(azimuth, elevation, range_m):
    horizontal = range_m * math.cos(elevation)
    return (
        ORIGIN[0] + horizontal * math.cos(azimuth),
        ORIGIN[1] + horizontal * math.sin(azimuth),
        ORIGIN[2] + range_m * math.sin(elevation),
    )


class SphericalKalmanTest(unittest.TestCase):
    def test_azimuth_wrap_uses_the_short_innovation(self):
        filt = SphericalKalmanFilter(
            azimuth_std_rad=0.001,
            elevation_std_rad=0.001,
            range_std_m=0.001,
            initial_angle_std_rad=0.2,
            initial_range_std_m=0.2,
        )
        filt.reset((math.pi - 0.02, 0.1, 8.0))
        azimuth, elevation, range_m = filt.update((-math.pi + 0.02, 0.1, 8.0))
        self.assertLess(abs(azimuth - (-math.pi + 0.02)), 0.05)
        self.assertLess(abs(elevation - 0.1), 0.02)
        self.assertLess(abs(range_m - 8.0), 0.05)

    def test_tracker_follows_motion_and_holds_the_same_cloud(self):
        tracker = FlySphericalTracker(
            {
                "origin_xyz": list(ORIGIN),
                "default_dt_sec": 0.1,
                "associate_gate_m": 1.5,
                "measurement_azimuth_std_rad": 0.01,
                "measurement_elevation_std_rad": 0.01,
                "measurement_range_std_m": 0.05,
            }
        )
        positions = []
        for step in range(8):
            point = world(0.2 + 0.01 * step, 0.15, 10.0 + 0.2 * step)
            filtered = tracker.track([point], stamp_sec=step * 0.1)
            positions.append(filtered)
            repeated = tracker.track([point], stamp_sec=step * 0.1)
            self.assertEqual(filtered, repeated)
        self.assertEqual(len(positions[-1]), 1)
        np.testing.assert_allclose(positions[-1][0], world(0.27, 0.15, 11.4), atol=0.35)

    def test_missing_frames_coast_then_drop(self):
        tracker = FlySphericalTracker(
            {
                "origin_xyz": list(ORIGIN),
                "max_miss_frames": 2,
                "default_dt_sec": 0.1,
            }
        )
        point = world(0.4, 0.2, 6.0)
        self.assertEqual(len(tracker.track([point], 0.0)), 1)
        self.assertEqual(len(tracker.track([], 0.1)), 1)
        self.assertEqual(len(tracker.track([], 0.2)), 1)
        self.assertEqual(tracker.track([], 0.3), ())


if __name__ == "__main__":
    unittest.main()
