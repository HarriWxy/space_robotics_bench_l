"""Reproject a linear RTX snapshot into a calibrated OpenCV image."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from srb.cli.commands.agent_snapshot_calibration import SnapshotCalibration


class SnapshotReprojection:
    """Build an inverse distortion map with enough pinhole overscan."""

    focal_length = 24.0

    def __init__(
        self, calibration: SnapshotCalibration, *, render_scale: int = 1
    ) -> None:
        import cv2

        width, height = calibration.image_size
        if min(width, height) < 3:
            raise ValueError("Snapshot reprojection needs at least 3×3 pixels.")
        if render_scale < 1:
            raise ValueError("Snapshot render scale must be at least one.")
        self._size = (height, width)
        self.render_size = (width * render_scale, height * render_scale)

        rows, cols = np.indices(self._size, dtype=np.float64)
        pixels = np.stack((cols, rows), axis=-1).reshape(-1, 1, 2)
        intrinsics = calibration.intrinsics
        distortion = np.asarray(calibration.distortion_coefficients)
        self._rays = cv2.undistortPointsIter(
            pixels,
            intrinsics,
            distortion,
            None,
            None,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 240, 1e-7),
        ).reshape(height, width, 2)
        self._validate_rays(intrinsics, distortion, rows, cols)

        max_x, max_y = np.abs(self._rays).max(axis=(0, 1))
        # Leave a source pixel margin for bilinear interpolation. Match the
        # render product aspect so the viewport fit cannot crop the overscan.
        aperture_per_pixel = self.focal_length * max(
            max_x / (width / 2 - 1), max_y / (height / 2 - 1)
        )
        self.horizontal_aperture = float(aperture_per_pixel * width)
        self.vertical_aperture = float(aperture_per_pixel * height)
        self._source_intrinsics: np.ndarray | None = None
        self._source_maps: tuple[np.ndarray, np.ndarray] | None = None

    def remap(self, rgb: np.ndarray, source_intrinsics: np.ndarray) -> np.ndarray:
        """Sample RGB using the actual camera matrix reported by Replicator."""
        import cv2

        width, height = self.render_size
        if rgb.shape[:2] != (height, width):
            raise ValueError(
                "Pinhole render size does not match the requested resolution."
            )
        if self._source_maps is None or not np.array_equal(
            self._source_intrinsics, source_intrinsics
        ):
            # Replicator's raster origin is the image corner. OpenCV remap
            # addresses pixel centers with integer array indices.
            source_pixels = (
                self._rays @ source_intrinsics[:2, :2].T
                + source_intrinsics[:2, 2]
                - 0.5
            )
            map_x, map_y = np.moveaxis(source_pixels, -1, 0)
            if not (
                np.isfinite(source_pixels).all()
                and 0 <= map_x.min() <= map_x.max() <= width - 1
                and 0 <= map_y.min() <= map_y.max() <= height - 1
            ):
                raise ValueError(
                    "The pinhole render does not cover the calibrated image rays."
                )
            self._source_maps = (map_x.astype(np.float32), map_y.astype(np.float32))
            self._source_intrinsics = source_intrinsics.copy()

        return cv2.remap(rgb, *self._source_maps, cv2.INTER_LINEAR)

    def _validate_rays(
        self,
        intrinsics: np.ndarray,
        distortion: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
    ) -> None:
        """Check that inverse distortion maps back to the requested pixels."""
        x, y = np.moveaxis(self._rays, -1, 0)
        k1, k2, p1, p2, k3 = distortion
        radius2 = x * x + y * y
        radial = 1 + radius2 * (k1 + radius2 * (k2 + radius2 * k3))
        distorted_x = x * radial + 2 * p1 * x * y + p2 * (radius2 + 2 * x * x)
        distorted_y = y * radial + p1 * (radius2 + 2 * y * y) + 2 * p2 * x * y
        if not (
            np.allclose(
                intrinsics[0, 0] * distorted_x + intrinsics[0, 2],
                cols,
                rtol=0,
                atol=0.01,
            )
            and np.allclose(
                intrinsics[1, 1] * distorted_y + intrinsics[1, 2],
                rows,
                rtol=0,
                atol=0.01,
            )
        ):
            raise ValueError("Could not invert lens distortion across the image.")
