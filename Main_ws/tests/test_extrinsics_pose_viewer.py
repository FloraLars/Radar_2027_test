import json
from urllib.request import urlopen

import numpy as np

from extrinsics_pose_viewer import ExtrinsicsPoseViewer, build_pose_snapshot


def test_camera_pose_inverts_pnp_extrinsics_and_warns_on_large_residual():
    field_rotation = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    snapshot = build_pose_snapshot(
        field_translation=np.zeros(3),
        field_rotation=field_rotation,
        field_length=28.0,
        field_width=15.0,
        residual_warn_px=5.0,
        r_cw=np.eye(3),
        t_cw=np.array([1.0, 2.0, 3.0]),
        residual_px=8.5,
    )

    assert snapshot["field"]["quaternion_xyzw"][0] == 0.0
    assert snapshot["field"]["quaternion_xyzw"][1] == 0.0
    assert abs(snapshot["field"]["quaternion_xyzw"][2] - np.sqrt(0.5)) < 1e-6
    assert abs(snapshot["field"]["quaternion_xyzw"][3] - np.sqrt(0.5)) < 1e-6
    assert snapshot["camera"]["translation_field"] == [-1.0, -2.0, -3.0]
    assert snapshot["camera"]["forward_field"] == [0.0, 0.0, 1.0]
    np.testing.assert_allclose(snapshot["camera"]["translation_rm"], [2.0, -1.0, -3.0])
    assert snapshot["field"]["corners_rm"][1] == [0.0, 28.0, 0.0]
    assert snapshot["extrinsics"]["alarm"] is True
    assert snapshot["extrinsics"]["residual_px"] == 8.5


def test_missing_residual_does_not_alarm_and_page_serves_snapshot():
    viewer = ExtrinsicsPoseViewer(
        host="127.0.0.1",
        port=0,
        field_length=28.0,
        field_width=15.0,
        residual_warn_px=5.0,
    )
    viewer.update_geometry(
        [0.0, 0.0, 0.0],
        np.eye(3),
        r_cw=np.eye(3),
        t_cw=[0.0, 0.0, 5.0],
        residual_px=None,
    )
    assert viewer.snapshot()["extrinsics"]["residual_px"] is None
    assert viewer.snapshot()["extrinsics"]["alarm"] is False
    assert viewer.start()
    try:
        with urlopen(viewer.url, timeout=2) as response:
            page = response.read().decode("utf-8")
        with urlopen(viewer.url + "pose.json", timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
    finally:
        viewer.stop()

    assert "拖动旋转" in page
    assert payload["camera"]["translation_field"] == [0.0, 0.0, -5.0]
    assert payload["extrinsics"]["t"] == [0.0, 0.0, 5.0]


def test_field_only_update_keeps_residual():
    viewer = ExtrinsicsPoseViewer(host="127.0.0.1", port=0, enabled=False)
    viewer.update_extrinsics(np.eye(3), [1.0, 0.0, 0.0], residual_px=1.25)
    viewer.update_geometry([0.0, 1.0, 0.0], np.eye(3))
    snapshot = viewer.snapshot()
    assert snapshot["extrinsics"]["residual_px"] == 1.25
    assert snapshot["extrinsics"]["alarm"] is False
    assert snapshot["field"]["translation"] == [0.0, 1.0, 0.0]
    assert snapshot["camera"]["translation_field"] == [-1.0, 0.0, 0.0]
