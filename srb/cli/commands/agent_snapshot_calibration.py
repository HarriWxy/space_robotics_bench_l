"""Load camera calibration for the snapshot camera."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from pxr import UsdGeom


@dataclass(frozen=True)
class SnapshotCalibration:
    """OpenCV pinhole calibration with integer pixel-center coordinates."""

    image_size: tuple[int, int]
    intrinsics: np.ndarray
    distortion_coefficients: tuple[float, float, float, float, float]

    def spawn_camera(self, prim_path: str) -> UsdGeom.Camera:
        """Spawn a camera that uses the calibrated lens model in RTX."""
        from isaaclab.sim import OpenCvPinholeDistortionCfg, PinholeCameraCfg
        from pxr import UsdGeom

        k1, k2, p1, p2, k3 = self.distortion_coefficients
        distortion = OpenCvPinholeDistortionCfg(
            image_size=self.image_size,
            fx=float(self.intrinsics[0, 0]),
            fy=float(self.intrinsics[1, 1]),
            # RTX places pixel centers at half-integer coordinates.
            cx=float(self.intrinsics[0, 2]) + 0.5,
            cy=float(self.intrinsics[1, 2]) + 0.5,
            k1=k1,
            k2=k2,
            k3=k3,
            p1=p1,
            p2=p2,
        )
        cfg = PinholeCameraCfg(
            clipping_range=(0.01, 1e6),
            distortion=distortion,
        )
        return UsdGeom.Camera(cfg.func(prim_path, cfg))


def _calibration_values(
    data: dict[str, Any],
    name: str,
    count: int,
    *,
    shape: tuple[int, ...] | None = None,
) -> list[float]:
    if name not in data:
        raise ValueError(f"Calibration file is missing '{name}'.")
    values = np.asarray(data[name])
    if shape is not None and values.shape != shape:
        raise ValueError(f"Calibration field '{name}' must have shape {shape}.")
    if (
        values.size != count
        or values.dtype.kind not in "fiu"
        or not np.isfinite(values).all()
    ):
        raise ValueError(
            f"Calibration field '{name}' must contain {count} finite real value(s)."
        )
    return values.astype(np.float64).ravel().tolist()


def _make_calibration(
    width: float,
    height: float,
    intrinsics: np.ndarray,
    distortion: tuple[float, float, float, float, float],
) -> SnapshotCalibration:
    if not all(
        dimension.is_integer() and 0 < dimension <= np.iinfo(np.int32).max
        for dimension in (width, height)
    ):
        raise ValueError(
            "Calibration image width and height must be positive integers."
        )
    if intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0:
        raise ValueError("Calibration focal lengths must be positive.")
    intrinsics.flags.writeable = False
    return SnapshotCalibration((int(width), int(height)), intrinsics, distortion)


def load_snapshot_calibration(path: Path) -> SnapshotCalibration:
    """Read an OpenCV JSON or Bouguet MAT calibration."""
    if path.suffix.lower() == ".json":
        return _load_json_calibration(path)
    return _load_mat_calibration(path)


def _load_json_calibration(path: Path) -> SnapshotCalibration:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read calibration JSON file '{path}': {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Calibration JSON must contain an object.")  # noqa: TRY004
    if data.get("distortion_model", "opencv_pinhole") != "opencv_pinhole":
        raise ValueError(
            "Calibration JSON must use the opencv_pinhole distortion model."
        )
    pixel_origin = "first pixel center at (0, 0)"
    if data.get("image_origin", pixel_origin) != pixel_origin:
        raise ValueError(
            "Calibration JSON must use OpenCV pixel centers starting at (0, 0)."
        )

    width = _calibration_values(data, "width", 1)[0]
    height = _calibration_values(data, "height", 1)[0]
    intrinsics = np.array(_calibration_values(data, "K", 9, shape=(3, 3))).reshape(3, 3)
    if (
        intrinsics[0, 1] != 0
        or intrinsics[1, 0] != 0
        or not np.array_equal(intrinsics[2], [0, 0, 1])
    ):
        raise ValueError(
            "Calibration K must be an OpenCV intrinsic matrix with zero skew."
        )
    k1, k2, p1, p2, k3 = _calibration_values(data, "distortion_coefficients", 5)
    return _make_calibration(width, height, intrinsics, (k1, k2, p1, p2, k3))


def _load_mat_calibration(path: Path) -> SnapshotCalibration:
    from scipy.io import loadmat
    from scipy.io.matlab import MatReadError

    try:
        data = loadmat(path, variable_names=("nx", "ny", "fc", "cc", "alpha_c", "kc"))
    except (OSError, ValueError, NotImplementedError, MatReadError) as exc:
        raise ValueError(f"Cannot read calibration MAT file '{path}': {exc}") from exc

    width = _calibration_values(data, "nx", 1)[0]
    height = _calibration_values(data, "ny", 1)[0]
    fx, fy = _calibration_values(data, "fc", 2)
    cx, cy = _calibration_values(data, "cc", 2)
    if _calibration_values(data, "alpha_c", 1)[0] != 0:
        raise ValueError("The RTX OpenCV pinhole model requires zero skew ('alpha_c').")
    k1, k2, p1, p2, k3 = _calibration_values(data, "kc", 5)

    intrinsics = np.array(((fx, 0.0, cx), (0.0, fy, cy), (0.0, 0.0, 1.0)))
    return _make_calibration(width, height, intrinsics, (k1, k2, p1, p2, k3))
