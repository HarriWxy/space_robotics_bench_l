"""Place a measured soil sample in the terrain material for a snapshot."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile, is_zipfile

import numpy as np

from srb.cli.commands.agent_snapshot_gravel import soil_exposure


@dataclass
class _PatchTint:
    roi: tuple[slice, slice]
    rgb_gain: np.ndarray

    def apply(self, albedo_bgr: np.ndarray) -> None:
        """Tint the local sRGB atlas region in linear light."""
        pixels = albedo_bgr[self.roi]
        codes = np.arange(256, dtype=np.float32) / 255.0
        linear = np.where(
            codes <= 0.04045, codes / 12.92, ((codes + 0.055) / 1.055) ** 2.4
        )
        tinted = linear[pixels] * self.rgb_gain[..., ::-1]
        srgb = np.where(
            tinted <= 0.0031308, 12.92 * tinted, 1.055 * tinted ** (1 / 2.4) - 0.055
        )
        pixels[:] = np.rint(np.clip(srgb, 0.0, 1.0) * 255).astype(np.uint8)


_NEUTRAL_RGB = (1.0, 1.0, 1.0)


def _material_weight(
    x: np.ndarray,
    y: np.ndarray,
    bounds: np.ndarray,
    width_m: float,
    seed: int,
) -> np.ndarray:
    """Round the optical footprint without moving any measured texels."""
    (xmin, ymin), (xmax, ymax) = bounds
    short_side = min(xmax - xmin, ymax - ymin)
    # Limit the feather to retain a fully measured core even on small samples.
    width = min(width_m, 0.36 * short_side)
    radius = min(1.25 * width, 0.45 * short_side)
    dx = np.maximum(radius - np.minimum(x - xmin, xmax - x), 0)
    dy = np.maximum(radius - np.minimum(y - ymin, ymax - y), 0)
    distance = radius - np.hypot(dx[None, :], dy[:, None])
    t = np.clip(distance / width, 0, 1).astype(np.float32)
    # Vary the transition in world space. The two endpoints stay fixed.
    cover = soil_exposure(1.8 * x[None, :], 1.8 * y[:, None], seed)
    t += 0.75 * (1 - 2 * cover) * t * (1 - t)
    return t * t * (3 - 2 * t)


@dataclass
class MeasuredGroundPatch:
    height_m: np.ndarray
    texel_size_m: float
    center_xy_m: np.ndarray
    source: str
    relative_reflectance: np.ndarray | None
    soil_rgb_gain: tuple[float, float, float] = _NEUTRAL_RGB
    exposed_rgb_gain: tuple[float, float, float] = _NEUTRAL_RGB
    input_file: str | None = None

    @classmethod
    def load(cls, path: Path) -> MeasuredGroundPatch:
        """Load a north-up, regularly spaced grid of detrended heights in metres."""
        required = {"height_m", "texel_size_m", "center_xy_m", "source"}
        optional = {"relative_reflectance", "soil_rgb_gain", "exposed_rgb_gain"}
        try:
            if not is_zipfile(path):
                raise ValueError("expected an NPZ archive")
            with np.load(path, allow_pickle=False) as data:
                keys = set(data.files)
                if not required <= keys or keys - (required | optional):
                    raise ValueError(
                        f"expected {sorted(required)} with optional {sorted(optional)}"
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

                def rgb_gain(name: str) -> tuple[float, float, float]:
                    if name not in data:
                        return _NEUTRAL_RGB
                    gain = data[name]
                    if (
                        gain.shape != (3,)
                        or gain.dtype.kind not in "fiu"
                        or not np.isfinite(gain).all()
                        or gain.min() < 0
                        or gain.max() > 4
                    ):
                        raise ValueError(
                            f"{name} must be three finite linear RGB gains in [0, 4]"
                        )
                    return float(gain[0]), float(gain[1]), float(gain[2])

                result = cls(
                    height.astype(np.float32, copy=False),
                    float(spacing),
                    center.astype(float),
                    str(source).strip(),
                    ratio,
                    rgb_gain("soil_rgb_gain"),
                    rgb_gain("exposed_rgb_gain"),
                    Path(path).name,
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

    def metadata(self, *, visual_only: bool = True) -> dict:
        result = {
            "source": self.source,
            "size_px": list(self.height_m.shape[::-1]),
            "texel_size_m": self.texel_size_m,
            "world_bounds_xy_m": self.bounds.tolist(),
            "center_xy_m": self.center_xy_m.tolist(),
            "height": "detrended_relative_metres",
            "has_relative_reflectance": self.relative_reflectance is not None,
            "visual_only": visual_only,
        }
        if self.input_file is not None:
            result["input_file"] = self.input_file
        if self.soil_rgb_gain != _NEUTRAL_RGB or self.exposed_rgb_gain != _NEUTRAL_RGB:
            result["artistic_color_linear_rgb"] = {
                "soil": list(self.soil_rgb_gain),
                "exposed": list(self.exposed_rgb_gain),
            }
        return result

    def blend(
        self,
        slopes: tuple[np.ndarray, np.ndarray],
        brightness: np.ndarray,
        roughness: np.ndarray,
        *,
        west: float,
        north: float,
        spacing: float,
        relief: np.ndarray | None = None,
        patch_blend_m: float = 0.0,
        seed: int = 17,
    ) -> _PatchTint | None:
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
        if relief is not None:
            # Samples have their own vertical datum. Retain the broad synthetic
            # grade and feather metric height residuals into the surrounding bed.
            target_height = base(relief) + sample(height) - float(np.median(height))
            relief[roi] += fade * (target_height - relief[roi])

        weight = fade
        if patch_blend_m:
            weight = _material_weight(x, y, self.bounds, patch_blend_m, seed)
            # Linear mixing halves the variance of independent grains at the
            # midpoint. Use square-root weights for just the fine residuals.
            extra_bed = np.sqrt(1 - weight) - (1 - weight)
            extra_patch = np.sqrt(weight) - weight
            grain_sigma = min(0.032, 0.05 * extents.min()) / spacing

        def mix_detail(field: np.ndarray, target: np.ndarray) -> None:
            bed = field[roi]
            change = weight * (target - bed)
            if patch_blend_m:
                fine_bed = bed - cv2.GaussianBlur(bed, (0, 0), grain_sigma)
                fine_patch = target - cv2.GaussianBlur(target, (0, 0), grain_sigma)
                change += extra_bed * fine_bed + extra_patch * fine_patch
            bed += change

        for axis, (slope, extent) in enumerate(zip(slopes, extents[::-1], strict=True)):
            target = base(slope)
            if height.shape[axis] > 1:
                step_m = extent / height.shape[axis]
                target += sample(np.gradient(height, step_m, axis=axis))
            mix_detail(slope, target)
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
        mix_detail(brightness, 255.0 * gray)
        roughness[roi] = np.rint(
            (1 - weight) * roughness[roi] + weight * base(roughness)
        )

        if self.soil_rgb_gain == _NEUTRAL_RGB and self.exposed_rgb_gain == _NEUTRAL_RGB:
            return None

        soil = np.asarray(self.soil_rgb_gain, dtype=np.float32)
        exposed = np.asarray(self.exposed_rgb_gain, dtype=np.float32)
        gain = soil
        if self.soil_rgb_gain != self.exposed_rgb_gain:
            # Use roughness of the measured surface as an artistic exposure
            # mask. All distances below are metres; the acquisition light
            # direction and the scene sun do not enter the calculation.
            step_x, step_y = extents / height.shape[::-1]

            def smooth(field: np.ndarray, radius_m: float) -> np.ndarray:
                radius = min(radius_m, 0.2 * extents.min())
                return cv2.GaussianBlur(
                    field, (0, 0), radius / step_x, sigmaY=radius / step_y
                )

            residual = height - smooth(height, 0.14)
            rms = sample(np.sqrt(np.maximum(smooth(residual * residual, 0.10), 0)))
            exposure = np.clip((rms - 0.0025) / (0.012 - 0.0025), 0, 1)
            exposure *= exposure * (3 - 2 * exposure)
            gain = soil + exposure[..., None] * (exposed - soil)
        tint = weight
        if not patch_blend_m:
            # Preserve the original independent elliptical colour mask.
            u = 2 * (x - self.center_xy_m[0]) / extents[0]
            v = 2 * (y - self.center_xy_m[1]) / extents[1]
            radius = np.hypot(u[None, :], v[:, None]).astype(np.float32)
            tint = np.clip((1.0 - radius) / 0.55, 0, 1)
            tint *= tint * (3 - 2 * tint)
        return _PatchTint(roi, 1 + tint[..., None] * (gain - 1))
