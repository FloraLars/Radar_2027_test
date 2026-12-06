import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from tracker.CascadeMatchTracker.auxiliary_localizer import (
    prefer_main_camera,
    write_auxiliary_extrinsics,
)
from tracker.CascadeMatchTracker.type import (
    ArmorColor,
    ArmorObservation,
    CarObservation,
    ProjectionMode,
)


def car(index, ray):
    armor = ArmorObservation(
        armor_box=(0.0, 0.0, 10.0, 10.0),
        armor_confidence=0.9,
        digit_index=1,
        digit_confidence=0.9,
        color=ArmorColor.BLUE,
        raw_class_id=1,
        combined_confidence=0.9,
    )
    return CarObservation(
        car_index=index,
        car_box=(0.0, 0.0, 10.0, 10.0),
        car_confidence=0.9,
        bot_id=index + 1,
        armor_observations=(armor,),
        selected_armor=armor,
        semantic_candidates=(1,),
        projection_mode=ProjectionMode.DIRECT,
        ray_world_3d=(ray[0], ray[1], 0.0),
        ray_uwb_2d=ray,
    )


class AuxiliaryPriorityTest(unittest.TestCase):
    def test_nearby_auxiliary_observation_is_dropped(self):
        merged = prefer_main_camera(
            [car(0, (1.0, 1.0))],
            [car(3, (1.4, 1.1)), car(4, (8.0, 2.0))],
            1.5,
        )
        self.assertEqual([item.car_index for item in merged], [0, 1])
        self.assertEqual(merged[1].ray_uwb_2d, (8.0, 2.0))

    def test_extrinsic_write_keeps_the_other_camera(self):
        text = """
auxiliary_cameras:
  cameras:
    - name: "sub_camera1"
      serial: "A"
      K: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
      R:
      t:
    - name: "sub_camera2"
      serial: "B"
      R:
      t:
debug:
  camera_mode: "camera"
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "params.yaml"
            path.write_text(text, encoding="utf-8")
            rotation = np.eye(3)
            translation = np.array([[1.0], [2.0], [3.0]])
            write_auxiliary_extrinsics(path, 0, rotation, translation)
            saved = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.assertEqual(saved["auxiliary_cameras"]["cameras"][0]["R"], np.eye(3).tolist())
        self.assertEqual(saved["auxiliary_cameras"]["cameras"][0]["t"], [[1.0], [2.0], [3.0]])
        self.assertIsNone(saved["auxiliary_cameras"]["cameras"][1]["R"])
        self.assertEqual(saved["debug"]["camera_mode"], "camera")

    def test_relative_pose_roundtrip_and_yaml(self):
        from interface.camera_calibration import (
            apply_saved_relative_extrinsics,
            relative_extrinsics,
            world_extrinsics_from_relative,
        )

        main_rotation = np.array(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=float
        )
        main_translation = np.array([[1.0], [2.0], [3.0]])
        aux_rotation = np.eye(3)
        aux_translation = np.array([[4.0], [0.0], [1.0]])
        relative_rotation, relative_translation = relative_extrinsics(
            main_rotation, main_translation, aux_rotation, aux_translation
        )
        new_main_rotation = np.eye(3)
        new_main_translation = np.array([[0.5], [-1.0], [2.0]])
        derived_rotation, derived_translation = world_extrinsics_from_relative(
            new_main_rotation,
            new_main_translation,
            relative_rotation,
            relative_translation,
        )
        restored_rotation, restored_translation = world_extrinsics_from_relative(
            main_rotation, main_translation, relative_rotation, relative_translation
        )
        np.testing.assert_allclose(restored_rotation, aux_rotation)
        np.testing.assert_allclose(restored_translation, aux_translation)

        text = """
auxiliary_cameras:
  cameras:
    - name: "sub_camera1"
      R:
      t:
    - name: "sub_camera2"
      R: [[9, 0, 0], [0, 9, 0], [0, 0, 9]]
      t: [[8], [8], [8]]
debug:
  camera_mode: "camera"
"""
        config = {
            "auxiliary_cameras": {
                "cameras": [
                    {
                        "name": "sub_camera1",
                        "relative_to_main": {
                            "R": relative_rotation.tolist(),
                            "t": relative_translation.tolist(),
                        },
                    },
                    {"name": "sub_camera2"},
                ]
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "params.yaml"
            path.write_text(text, encoding="utf-8")
            apply_saved_relative_extrinsics(
                config, new_main_rotation, new_main_translation, path
            )
            saved = yaml.safe_load(path.read_text(encoding="utf-8"))
        camera0 = saved["auxiliary_cameras"]["cameras"][0]
        np.testing.assert_allclose(camera0["R"], derived_rotation)
        np.testing.assert_allclose(np.asarray(camera0["t"]), derived_translation)
        np.testing.assert_allclose(camera0["relative_to_main"]["R"], relative_rotation)
        self.assertEqual(saved["auxiliary_cameras"]["cameras"][1]["R"][0][0], 9)
        self.assertEqual(saved["debug"]["camera_mode"], "camera")

    def test_auxiliary_overlay_uses_the_same_car_box_color(self):
        from utils.async_visualization import DetectionVisualSnapshot, draw_overlay

        image = np.zeros((80, 80, 3), dtype=np.uint8)
        rendered = draw_overlay(
            image,
            [
                DetectionVisualSnapshot(
                    car_box=(10.0, 10.0, 50.0, 50.0),
                    car_conf=0.8,
                    bot_id=3,
                    class_id=-1,
                    armor_box=None,
                    armor_confidence=None,
                    digit_confidence=None,
                    combined_confidence=None,
                )
            ],
            max_width=1280,
            max_height=960,
            box_thickness=2,
            label_font_scale=0.5,
            label_font_thickness=1,
            label_offset_y=4,
        )
        self.assertTrue(np.any(np.all(rendered == np.array([0, 255, 0]), axis=2)))

    def test_auxiliary_results_stay_paired_across_cameras(self):
        from tracker.CascadeMatchTracker.camera_workers import (
            AuxRecognition,
            combine_aux_results,
        )

        first = AuxRecognition(candidates=("car-a",), frames=((0, "frame-a"),), detections=("det-a",))
        second = AuxRecognition(candidates=("car-b",), frames=((1, "frame-b"),), detections=("det-b",))
        combined = combine_aux_results((first, None, second))
        self.assertEqual(tuple(combined), ("car-a", "car-b"))
        self.assertEqual(combined.frames, ((0, "frame-a"), (1, "frame-b")))
        self.assertEqual(combined.ready_detections, ("det-a", "det-b"))

    def test_auxiliary_buffer_picks_the_closest_older_result(self):
        from tracker.CascadeMatchTracker.camera_workers import (
            AuxRecognition,
            take_matching_aux,
        )

        older = AuxRecognition(candidates=(), frames=(), detections=("old",), stamp=1.0)
        close = AuxRecognition(candidates=(), frames=(), detections=("close",), stamp=1.90)
        newer = AuxRecognition(candidates=(), frames=(), detections=("new",), stamp=2.05)
        chosen, remaining = take_matching_aux((older, close, newer), 2.0)
        self.assertEqual(chosen.detections, ("close",))
        self.assertEqual([item.detections for item in remaining], [("new",)])

    def test_shared_buffer_keeps_other_cameras(self):
        from tracker.CascadeMatchTracker.camera_workers import (
            AuxRecognition,
            MainRecognition,
            SharedRecognition,
            match_shared_buffer,
        )

        main = MainRecognition(
            sequence=1,
            frame=None,
            stamp=2.0,
            cars=(),
            detections=(),
            car_timings={},
            ready_monotonic=2.0,
        )
        records = [
            SharedRecognition("aux-1", AuxRecognition((), (), ("far-old",), stamp=1.0)),
            SharedRecognition("main", MainRecognition(2, None, 1.5, (), (), {}, 1.5)),
            SharedRecognition("aux-0", AuxRecognition((), (), ("close-0",), stamp=1.95)),
            SharedRecognition("aux-0", AuxRecognition((), (), ("new-0",), stamp=2.2)),
            SharedRecognition("aux-1", AuxRecognition((), (), ("close-1",), stamp=1.92)),
        ]
        matched, remaining = match_shared_buffer(records, main)
        self.assertEqual(matched[0].detections, ("close-0",))
        self.assertEqual(matched[1].detections, ("close-1",))
        self.assertEqual(
            [(item.source, item.result.detections) for item in remaining if item.source != "main"],
            [("aux-0", ("new-0",))],
        )
        self.assertEqual([item.source for item in remaining if item.source == "main"], ["main"])


if __name__ == "__main__":
    unittest.main()
