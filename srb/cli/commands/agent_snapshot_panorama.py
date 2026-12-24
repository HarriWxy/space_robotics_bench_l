"""Project three synchronized station cameras into a panorama and a ground-plane view."""

from __future__ import annotations

from collections.abc import Sequence
from math import cos, radians, sin, tan

import numpy as np

from srb.cli.commands.agent_snapshot_settings import DEFAULT_SCENE, PanoramaSettings

# Relative to the station's horizontal heading. Positive yaw turns right.
_YAWS = (-120.0, 0.0, 120.0)
_BLEND_DEG = 6.0


def _source_geometry(settings: PanoramaSettings) -> dict:
    return {
        "source_yaw_right_deg": list(_YAWS),
        "source_pitch_up_deg": settings.pitch_up_deg,
        "source_horizontal_fov_deg": settings.horizontal_fov_deg,
        "source_vertical_fov_deg": settings.vertical_fov_deg,
        "blend_width_deg": _BLEND_DEG,
    }


def panorama_metadata(
    image_size: tuple[int, int], settings: PanoramaSettings = DEFAULT_SCENE.panorama
) -> dict:
    """Describe image edges, with an even raster height for H.264."""
    half = settings.vertical_fov_deg / 2
    top = min(90.0, settings.pitch_up_deg + half)
    bottom = max(-90.0, settings.pitch_up_deg - half)
    width = 2 * image_size[0]
    return {
        "projection": "equirectangular",
        "width": width,
        "height": 2 * max(1, round(width * (top - bottom) / 720)),
        "longitude_deg_left_to_right": [-180.0, 180.0],
        "elevation_deg_top_to_bottom": [top, bottom],
        "valid_mask": "panorama/valid.png",
        **_source_geometry(settings),
    }


def bev_metadata(settings: PanoramaSettings, station_height_m: float) -> dict:
    """Square inverse perspective map on the horizontal plane below the station."""
    return {
        "projection": "ground_plane_ipm",
        "width": settings.bev_resolution_px,
        "height": settings.bev_resolution_px,
        "ground_plane_distance_m": station_height_m,
        "size_m": settings.bev_size_m,
        "meters_per_pixel": settings.bev_size_m / settings.bev_resolution_px,
        "image_up": "station horizontal forward",
        "valid_mask": "bev/valid.png",
        **_source_geometry(settings),
    }


def _optical_pose(eye, forward, right) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = (right, np.cross(forward, right), forward)
    pose[:3, 3] = -pose[:3, :3] @ eye
    return pose


def _rays(geometry: dict):
    """Pixel-center rays in the level station frame (+X right, +Y down, +Z forward)."""
    width, height = geometry["width"], geometry["height"]
    cols = np.arange(width, dtype=np.float32) + 0.5
    rows = np.arange(height, dtype=np.float32)[:, None] + 0.5
    if geometry["projection"] == "ground_plane_ipm":
        scale = geometry["meters_per_pixel"]
        return (
            (cols - width / 2) * scale,
            geometry["ground_plane_distance_m"],
            (height / 2 - rows) * scale,
        )
    top, bottom = geometry["elevation_deg_top_to_bottom"]
    lon = np.deg2rad(cols * (360 / width) - 180)
    lat = np.deg2rad(top + rows * ((bottom - top) / height))
    return np.sin(lon), -np.tan(lat), np.cos(lon)


class _ProjectionMap:
    """Cache source pixels and normalized seam weights for one output grid."""

    def __init__(self, geometry: dict, rotations, intrinsics: np.ndarray):
        import cv2

        right, down, forward = _rays(geometry)
        longitude = np.rad2deg(np.arctan2(right, forward))
        limit_x = tan(radians(geometry["source_horizontal_fov_deg"]) / 2)
        limit_y = tan(radians(geometry["source_vertical_fov_deg"]) / 2)
        maps, distances = [], []
        for yaw, rotation, k in zip(_YAWS, rotations, intrinsics, strict=True):
            # No translation between cameras. Test each ray against both physical
            # aperture angles, including parts of a seam covered by only one head.
            x, y, z = (
                a * right + b * down + c * forward
                for a, b, c in rotation.astype(np.float32)
            )
            valid = (z > 0) & (np.abs(x) <= z * limit_x) & (np.abs(y) <= z * limit_y)
            distance = np.abs((longitude - yaw + 180) % 360 - 180)
            distances.append(np.where(valid, distance, 720.0))
            # Replicator K is corner-based, OpenCV samples at integer centers.
            z[~valid] = 1
            u = x / z * float(k[0, 0]) + (float(k[0, 2]) - 0.5)
            v = y / z * float(k[1, 1]) + (float(k[1, 2]) - 0.5)
            maps.append(cv2.convertMaps(u, v, cv2.CV_16SC2))

        nearest = np.minimum.reduce(distances)
        self.valid = nearest <= 180
        # The difference of the two angular distances changes twice as fast as
        # longitude across the bisector. Fade only between visible cameras.
        weights = []
        for distance in distances:
            t = 0.5 * np.clip(1 - (distance - nearest) / _BLEND_DEG, 0, 1)
            fade = t * t * (3 - 2 * t)
            # Nearest gets weight 1. After normalization the other camera's
            # contribution is exactly the smoothstep across the 6-degree strip.
            weights.append(fade / (1 - fade) * self.valid)
        total = np.maximum(np.add.reduce(weights), 1)
        self.maps = []
        for (coords, fractions), weight in zip(maps, weights, strict=True):
            weight /= total
            self.maps.append((coords, fractions, weight))

    def apply(self, frames: Sequence[np.ndarray]) -> np.ndarray:
        import cv2

        result = np.zeros((*self.valid.shape, 3), np.float32)
        for frame, (coords, fractions, weight) in zip(frames, self.maps, strict=True):
            # Pixel centers within half a pixel of the aperture use the edge
            # texel. Directions outside the physical FOV have zero weight.
            tile = cv2.remap(
                frame,
                coords,
                fractions,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            result += tile[..., :3] * weight[..., None]
        return cv2.convertScaleAbs(result)


class StationPanorama:
    """Co-located pinhole cameras with separate horizontal and vertical FOVs."""

    def __init__(
        self,
        eye,
        lookat,
        image_size: tuple[int, int],
        render_scale: int,
        *,
        settings: PanoramaSettings = DEFAULT_SCENE.panorama,
        station_height_m: float = DEFAULT_SCENE.station.height_m,
    ):
        self.metadata = panorama_metadata(image_size, settings)
        self.bev = bev_metadata(settings, station_height_m)
        self.horizontal_fov_deg = settings.horizontal_fov_deg
        # Match the film gate to the requested angular FOVs. A 16:9 raster
        # with a horizontal angle of 120 degrees would see too much vertically.
        self.render_aspect = tan(radians(settings.horizontal_fov_deg / 2)) / tan(
            radians(settings.vertical_fov_deg / 2)
        )
        width = image_size[0] * render_scale
        height = 2 * round(width / self.render_aspect / 2)
        if min(width, height) < 2 or max(width, height) >= 32767:
            raise ValueError("Invalid station render size for OpenCV remap.")
        self.render_size = (width, height)
        forward = np.subtract(lookat, eye, dtype=float)
        forward[2] = 0
        length = np.linalg.norm(forward)
        if not length:
            raise ValueError("The station panorama requires a horizontal heading.")
        forward /= length
        right = np.cross(forward, [0, 0, 1])
        self.camera_from_world = _optical_pose(eye, forward, right)
        self.bev_from_world = _optical_pose(eye, np.array([0.0, 0.0, -1.0]), right)
        self.sources = []
        pitch = radians(settings.pitch_up_deg)
        for yaw in map(radians, _YAWS):
            heading = cos(yaw) * forward + sin(yaw) * right
            tilted = cos(pitch) * heading + np.array([0, 0, sin(pitch)])
            self.sources.append(
                _optical_pose(eye, tilted, cos(yaw) * right - sin(yaw) * forward)
            )
        self._intrinsics = None
        self._maps = {}

    def prepare(self, calibrations: Sequence[tuple[np.ndarray, np.ndarray]]) -> None:
        """Check the actual renderer optics before reusing the fixed projection maps."""
        if len(calibrations) != len(self.sources):
            raise ValueError("A station panorama requires three synchronized cameras.")
        for (pose, _), source in zip(calibrations, self.sources, strict=True):
            if not np.allclose(pose, source, atol=1e-5, rtol=0):
                raise ValueError(
                    "Station camera pose does not match the shared optical center and orientation."
                )
        intrinsics = np.stack([k for _, k in calibrations])
        if self._intrinsics is not None:
            if not np.allclose(intrinsics, self._intrinsics, atol=1e-4, rtol=0):
                raise ValueError("Station camera intrinsics changed during capture.")
            return
        # Allow raster rounding, but never stretch a narrow render to fill the map.
        half_size = np.array(self.render_size) / 2
        tangents = np.tan(
            np.deg2rad(
                [self.horizontal_fov_deg, self.metadata["source_vertical_fov_deg"]]
            )
            / 2
        )
        for k in intrinsics:
            if not (
                np.allclose(np.diag(k)[:2] * tangents, half_size, atol=1, rtol=0)
                and np.allclose(k[:2, 2], half_size, atol=0.01, rtol=0)
            ):
                raise ValueError(
                    f"Rendered station intrinsics do not cover the requested FOV: {k}"
                )
        rotations = [s[:3, :3] @ self.camera_from_world[:3, :3].T for s in self.sources]
        self._maps = {
            "panorama": _ProjectionMap(self.metadata, rotations, intrinsics),
            "bev": _ProjectionMap(self.bev, rotations, intrinsics),
        }
        self._intrinsics = intrinsics

    def valid_mask(self, view: str) -> np.ndarray:
        return self._maps[view].valid.astype(np.uint8) * 255

    def stitch(
        self,
        frames: Sequence[np.ndarray],
        calibrations: Sequence[tuple[np.ndarray, np.ndarray]],
        *,
        view: str = "panorama",
    ) -> np.ndarray:
        """Project frozen RGB(A) sources directly onto either grid, with one resampling."""
        if len(frames) != len(self.sources):
            raise ValueError("A station panorama requires three synchronized cameras.")
        for frame in frames:
            if (
                frame.ndim != 3
                or frame.shape[2] not in (3, 4)
                or frame.shape[1::-1] != self.render_size
            ):
                raise ValueError("Unexpected station camera image dimensions.")
        self.prepare(calibrations)
        return self._maps[view].apply(frames)
