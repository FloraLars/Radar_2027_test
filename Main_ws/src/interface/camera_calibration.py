"""主相机外参标定，以及由它派生的副相机标定。"""

from __future__ import annotations

import numpy as np


def _clock_text() -> str:
    from PyQt5.QtCore import QDateTime

    return QDateTime.currentDateTime().toString("hh:mm:ss")


def relative_extrinsics(main_rotation, main_translation, aux_rotation, aux_translation):
    """副相机相对主相机：X_aux = R_rel X_main + t_rel。"""
    main_rotation = np.asarray(main_rotation, dtype=float).reshape(3, 3)
    main_translation = np.asarray(main_translation, dtype=float).reshape(3, 1)
    aux_rotation = np.asarray(aux_rotation, dtype=float).reshape(3, 3)
    aux_translation = np.asarray(aux_translation, dtype=float).reshape(3, 1)
    relative_rotation = aux_rotation @ main_rotation.T
    relative_translation = aux_translation - relative_rotation @ main_translation
    return relative_rotation, relative_translation


def world_extrinsics_from_relative(
    main_rotation, main_translation, relative_rotation, relative_translation
):
    """用主相机外参和相对位姿恢复副相机相对场地的外参。"""
    main_rotation = np.asarray(main_rotation, dtype=float).reshape(3, 3)
    main_translation = np.asarray(main_translation, dtype=float).reshape(3, 1)
    relative_rotation = np.asarray(relative_rotation, dtype=float).reshape(3, 3)
    relative_translation = np.asarray(relative_translation, dtype=float).reshape(3, 1)
    aux_rotation = relative_rotation @ main_rotation
    aux_translation = relative_rotation @ main_translation + relative_translation
    return aux_rotation, aux_translation


class CameraExtrinsicCalibration:
    """主相机标定。点选关键点、求解外参并应用到主相机。"""

    title = "主相机"

    def open(self, window) -> None:
        from PyQt5.QtWidgets import QMessageBox

        from interface.core import KeypointCalibrationDialog

        try:
            background_image = self.grab_image(window)
            if background_image is None:
                QMessageBox.warning(window, self.title, "无法获取当前图像")
                return
            dialog = KeypointCalibrationDialog(
                window,
                background_image,
                pnp_config=self.pnp_config(window),
                keypoint_file=window._resolve_pnp_keypoint_file(),
                initial_outpost_roi=self.initial_outpost_roi(window),
            )
            dialog.setWindowTitle(f"{self.title} 外参标定")
            dialog.exec_()
            result = dialog.get_calibration_result()
            if not result.get("success"):
                window.log_text.append(
                    f"[{_clock_text()}] {self.title} 外参校准失败"
                )
                return
            self.apply(window, result)
        except Exception as error:
            QMessageBox.critical(window, self.title, f"标定发生错误:\n{error}")
            window.logger.error("%s calibration failed: %s", self.title, error)

    def grab_image(self, window):
        image, _stamp = window.camera.get_image_latest("radar_station", timeout=1)
        if image is None:
            return None
        return window._prepare_display_image(image)

    def pnp_config(self, window):
        return window.config

    def initial_outpost_roi(self, window):
        return window.outpost_roi

    def apply(self, window, result) -> None:
        window.display_calibration_result(result)
        residual = result.get("residual")
        window.log_text.append(
            f"[{_clock_text()}] 外参校准成功，残差: {float(residual):.4f}"
        )


class AuxiliaryCameraCalibration(CameraExtrinsicCalibration):
    """副相机标定。新标定会更新它相对主相机的位姿。"""

    def __init__(self, camera_index: int) -> None:
        self.camera_index = int(camera_index)
        self.title = f"副相机{self.camera_index + 1}"

    def grab_image(self, window):
        from hik_camera.hik import SimpleHikCamera

        slots = list(getattr(SimpleHikCamera, "auxiliary_slots", []) or [])
        camera = slots[self.camera_index].camera
        camera.register_group("calibrate")
        image, _stamp = camera.get_image_latest("calibrate", timeout=1.0)
        if image is None:
            return None
        return window._prepare_display_image(np.array(image, copy=True))

    def pnp_config(self, window):
        entry = self._entry(window)
        self.title = str(entry.get("name") or self.title)
        return {
            "transform": {
                "K": entry["K"],
                "dist_coeffs": entry["dist_coeffs"],
                "verbose": False,
            }
        }

    def initial_outpost_roi(self, window):
        return None

    def open(self, window) -> None:
        from PyQt5.QtWidgets import QMessageBox

        from hik_camera.hik import SimpleHikCamera

        slots = list(getattr(SimpleHikCamera, "auxiliary_slots", []) or [])
        if self.camera_index >= len(slots) or slots[self.camera_index].camera is None:
            message = (
                slots[self.camera_index].message
                if self.camera_index < len(slots) and slots[self.camera_index].message
                else "副相机未打开"
            )
            QMessageBox.warning(window, self.title, message)
            return
        entry = self._entry(window)
        if entry is None:
            QMessageBox.warning(window, self.title, "cameras.yaml 里没有这台副相机")
            return
        if not entry.get("K") or not entry.get("dist_coeffs"):
            QMessageBox.warning(window, self.title, "请先填好这台相机的 K 和 dist_coeffs")
            return
        super().open(window)

    def apply(self, window, result) -> None:
        from tracker.CascadeMatchTracker.auxiliary_localizer import (
            write_auxiliary_extrinsics,
        )
        from hik_camera.camera_config import camera_config_path

        rotation = np.asarray(result["rotation_matrix"], dtype=float).reshape(3, 3)
        translation = np.asarray(result["translation_vector"], dtype=float).reshape(3, 1)
        main_rotation, main_translation = window._get_initial_extrinsics()
        relative_rotation = relative_translation = None
        if main_rotation is not None and main_translation is not None:
            relative_rotation, relative_translation = relative_extrinsics(
                main_rotation, main_translation, rotation, translation
            )
        params_path = camera_config_path()
        write_auxiliary_extrinsics(
            params_path,
            self.camera_index,
            rotation,
            translation,
            relative_rotation,
            relative_translation,
        )
        entry = self._entry(window)
        if entry is not None:
            entry["R"] = rotation.tolist()
            entry["t"] = translation.tolist()
            if relative_rotation is not None:
                entry["relative_to_main"] = {
                    "R": relative_rotation.tolist(),
                    "t": relative_translation.tolist(),
                }
        _apply_localizer(window, self.camera_index, rotation, translation)
        residual = result.get("residual")
        window.log_text.append(
            f"[{_clock_text()}] {self.title} 使用新标定，残差 {float(residual):.4f}"
        )

    def _entry(self, window):
        cameras = list((window.config.get("auxiliary_cameras") or {}).get("cameras") or [])
        if self.camera_index >= len(cameras):
            return None
        return cameras[self.camera_index]


def sync_auxiliary_extrinsics(window) -> None:
    """没有新的副相机标定时，用上次相对主相机的位姿更新副相机外参。"""
    main_rotation, main_translation = window._get_initial_extrinsics()
    if main_rotation is None or main_translation is None:
        return
    from hik_camera.camera_config import camera_config_path

    event_loop = window._get_main_event_loop_instance()
    localizer = getattr(event_loop, "aux_localizer", None) if event_loop else None
    apply_saved_relative_extrinsics(
        window.config,
        main_rotation,
        main_translation,
        camera_config_path(),
        localizer,
    )
    for entry in list((window.config.get("auxiliary_cameras") or {}).get("cameras") or [])[:2]:
        relative = entry.get("relative_to_main") or {}
        if relative.get("R") and relative.get("t"):
            window.log_text.append(
                f"[{_clock_text()}] {entry.get('name', '副相机')} 沿用相对主相机的位姿"
            )


def apply_saved_relative_extrinsics(
    config, main_rotation, main_translation, params_path, localizer=None
) -> None:
    """按已保存的相对位姿，把两台副相机的场地外参写成当前主相机外参下的结果。"""
    from tracker.CascadeMatchTracker.auxiliary_localizer import (
        write_auxiliary_extrinsics,
    )

    cameras = list((config.get("auxiliary_cameras") or {}).get("cameras") or [])
    for index, entry in enumerate(cameras[:2]):
        relative = entry.get("relative_to_main") or {}
        if not relative.get("R") or not relative.get("t"):
            continue
        rotation, translation = world_extrinsics_from_relative(
            main_rotation, main_translation, relative["R"], relative["t"]
        )
        write_auxiliary_extrinsics(
            params_path,
            index,
            rotation,
            translation,
            np.asarray(relative["R"], dtype=float),
            np.asarray(relative["t"], dtype=float),
        )
        entry["R"] = rotation.tolist()
        entry["t"] = translation.tolist()
        if localizer is not None:
            localizer.set_extrinsics(index, rotation, translation)


def _apply_localizer(window, index: int, rotation, translation) -> None:
    event_loop = window._get_main_event_loop_instance()
    localizer = getattr(event_loop, "aux_localizer", None) if event_loop else None
    if localizer is not None:
        localizer.set_extrinsics(index, rotation, translation)
