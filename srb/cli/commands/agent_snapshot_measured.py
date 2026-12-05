"""Place a measured soil sample in the terrain material for a snapshot."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile, is_zipfile

import numpy as np


@dataclass
class MeasuredGroundPatch:
    height_m: np.ndarray
    texel_size_m: float
    center_xy_m: np.ndarray
    source: str
    relative_reflectance: np.ndarray | None

    @classmethod
    def load(cls, path: Path) -> MeasuredGroundPatch:
        """Load a north-up, regularly spaced grid of detrended heights in metres."""
        required = {"height_m", "texel_size_m", "center_xy_m", "source"}
        try:
            if not is_zipfile(path):
                raise ValueError("expected an NPZ archive")
            with np.load(path, allow_pickle=False) as data:
                keys = set(data.files)
                if not required <= keys or keys - (required | {"relative_reflectance"}):
                    raise ValueError(
                        f"expected {sorted(required)} and optional relative_reflectance"
                    )
                height = data["height_m"]
                if (
                    height.ndim != 2
                    or min(height.shape) < 2
                    or height.dtype.kind != "f"
                    or height.dtype.itemsize != 4
                    or not np.isfinite(height).all()
                ):
                    raise ValueError(
                        "height_m must be a finite 2D float32 grid with at least 2 rows and columns"
                    )
                spacing = data["texel_size_m"]
                if (
                    spacing.shape != ()
                    or spacing.dtype.kind not in "fiu"
                    or not np.isfinite(spacing)
                    or spacing <= 0
                ):
                    raise ValueError("texel_size_m must be a finite positive number")
                center = data["center_xy_m"]
                if (
                    center.shape != (2,)
                    or center.dtype.kind not in "fiu"
                    or not np.isfinite(center).all()
                ):
                    raise ValueError("center_xy_m must contain two finite coordinates")
                source = data["source"]
                if (
                    source.shape != ()
                    or source.dtype.kind != "U"
                    or not str(source).strip()
                ):
                    raise ValueError("source must be a nonempty text scalar")
                ratio = data.get("relative_reflectance")
                if ratio is not None:
                    if (
                        ratio.shape != height.shape
                        or ratio.dtype.kind not in "fiu"
                        or not np.isfinite(ratio).all()
                        or ratio.min() < 0
                        or ratio.max() > 4
                    ):
                        raise ValueError(
                            "relative_reflectance must match height_m and contain finite linear ratios in [0, 4]"
                        )
                    ratio = ratio.astype(np.float32, copy=False)
                result = cls(
                    height.astype(np.float32, copy=False),
                    float(spacing),
                    center.astype(float),
                    str(source).strip(),
                    ratio,
                )
                if not np.isfinite(result.bounds).all():
                    raise ValueError("the metric footprint is too large")
                return result
        except (OSError, BadZipFile, ValueError) as exc:
            raise ValueError(
                f"Cannot load measured ground patch {path}: {exc}"
            ) from exc

    @property
    def bounds(self) -> np.ndarray:
        half = np.asarray(self.height_m.shape[::-1]) * self.texel_size_m / 2
        return np.stack((self.center_xy_m - half, self.center_xy_m + half))

    def metadata(self) -> dict:
        return {
            "source": self.source,
            "size_px": list(self.height_m.shape[::-1]),
            "texel_size_m": self.texel_size_m,
            "world_bounds_xy_m": self.bounds.tolist(),
            "center_xy_m": self.center_xy_m.tolist(),
            "height": "detrended_relative_metres",
            "has_relative_reflectance": self.relative_reflectance is not None,
            "visual_only": True,
        }

    def blend(
        self,
        slopes: tuple[np.ndarray, np.ndarray],
        brightness: np.ndarray,
        roughness: np.ndarray,
        *,
        west: float,
        north: float,
        spacing: float,
    ) -> None:
        """Replace local material detail once, sampling at atlas texel centres."""
        import cv2

        (xmin, ymin), (xmax, ymax) = self.bounds
        x = west + (np.arange(brightness.shape[1]) + 0.5) * spacing
        y = north - (np.arange(brightness.shape[0]) + 0.5) * spacing
        cols = np.flatnonzero((xmin <= x) & (x < xmax))
        rows = np.flatnonzero((ymin < y) & (y <= ymax))
        if not len(rows) or not len(cols):
            raise ValueError(
                "Measured ground patch misses all atlas texel centres; check its centre and physical size."
            )
        x, y = x[cols], y[rows]
        roi = np.s_[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        extents = self.bounds[1] - self.bounds[0]
        edge_distance = np.minimum(
            np.minimum(x - xmin, xmax - x)[None, :],
            np.minimum(y - ymin, ymax - y)[:, None],
        )
        fade = np.clip(edge_distance / min(0.5, 0.12 * extents.min()), 0, 1).astype(
            np.float32
        )
        fade = fade * fade * (3 - 2 * fade)

        def prefilter(grid: np.ndarray) -> np.ndarray:
            # Area-average subtexel features before differentiating or sampling.
            if self.texel_size_m < spacing:
                size = np.maximum(1, np.rint(extents / spacing)).astype(int)
                return cv2.resize(grid, tuple(size), interpolation=cv2.INTER_AREA)
            return grid

        def sample(grid: np.ndarray) -> np.ndarray:
            u = (x - xmin) * (grid.shape[1] / extents[0]) - 0.5
            v = (ymax - y) * (grid.shape[0] / extents[1]) - 0.5
            uv = np.meshgrid(u.astype(np.float32), v.astype(np.float32))
            return cv2.remap(
                grid, *uv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )

        # Retain longer wavelengths below the sampled surface. Include the
        # surrounding ground in the low-pass filter so feathered edges meet it.
        sigma = min(1.0, 0.20 * extents.min()) / spacing
        pad = int(np.ceil(4 * sigma))
        top, left = max(0, rows[0] - pad), max(0, cols[0] - pad)
        context = np.s_[top : rows[-1] + 1 + pad, left : cols[-1] + 1 + pad]
        inner = np.s_[
            rows[0] - top : rows[-1] - top + 1, cols[0] - left : cols[-1] - left + 1
        ]

        def base(field: np.ndarray) -> np.ndarray:
            sample = field[context]
            h, w = sample.shape
            factor = max(1, int(sigma / 4))
            small = cv2.resize(
                sample,
                (max(1, w // factor), max(1, h // factor)),
                interpolation=cv2.INTER_AREA,
            )
            blurred = cv2.GaussianBlur(
                small,
                (0, 0),
                sigma * small.shape[1] / w,
                sigmaY=sigma * small.shape[0] / h,
            )
            return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)[inner]

        # Differentiate in the original sample footprint, including when the
        # atlas clips one side. Blending slopes keeps vertical offsets from
        # producing a fictitious bank around the feathered boundary.
        height = prefilter(self.height_m)
        for axis, (slope, extent) in enumerate(zip(slopes, extents[::-1], strict=True)):
            target = base(slope)
            if height.shape[axis] > 1:
                step_m = extent / height.shape[axis]
                target += sample(np.gradient(height, step_m, axis=axis))
            slope[roi] += fade * (target - slope[roi])
        # The atlas uses sRGB code values. A reflectance ratio multiplies
        # linear light; 1.0 preserves the background tone at unit strength.
        gray = base(brightness) / 255.0
        if self.relative_reflectance is not None:
            linear = np.where(
                gray <= 0.04045, gray / 12.92, ((gray + 0.055) / 1.055) ** 2.4
            )
            linear *= sample(prefilter(self.relative_reflectance))
            gray = np.where(
                linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
            )
        brightness[roi] += fade * (255.0 * gray - brightness[roi])
        roughness[roi] = np.rint((1 - fade) * roughness[roi] + fade * base(roughness))
