"""Register LROC Apollo 17 orthophotos to the baked mesh before local relief."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Product-specific sampling intervals of NAC_DTM_APOLLO17_4 and its two orthos.
_DEM_GSD_M = 2.0
_ORTHO_GSD_M = 0.60


def apollo17_orthophotos(directory: Path | None = None) -> tuple[Path, ...]:
    """Use the two native-scale observations of the bundled APOLLO17_4 strip."""
    if directory is None:
        from srb.utils.path import SRB_DIR

        directory = SRB_DIR / "dog" / "apollo17"
    paths = (
        directory / f"NAC_DTM_APOLLO17_4_M{exposure}_60CM.TIF"
        for exposure in (150314689, 150321473)
    )
    return tuple(path for path in paths if path.is_file())


@dataclass
class ApolloOrtho:
    """Estimated relative reflectance and usable fraction on the same UV grid."""

    residual: np.ndarray
    confidence: np.ndarray
    metadata: dict

    def blend(
        self,
        gray: np.ndarray,
        center: float,
        base_gray: float,
        strength: float,
        sample: Callable[[np.ndarray], np.ndarray],
    ) -> None:
        """Blend in the code space shared by the atlas and LunarRegolithGround."""
        # Convert a relative change in linear light to an sRGB code difference.
        # Both the near atlas and the distant shader scale differences by 0.45.
        base = base_gray / 255.0
        linear = base / 12.92 if base <= 0.04045 else ((base + 0.055) / 1.055) ** 2.4
        light = linear * (1.0 + self.residual)
        srgb = np.where(
            light <= 0.0031308, 12.92 * light, 1.055 * light ** (1 / 2.4) - 0.055
        )
        weight = strength * self.confidence
        # Premultiply before interpolation to keep masked edges neutral.
        gray += sample(weight * (srgb - base)) * (255.0 / 0.45) + (
            center - gray
        ) * sample(weight)


def _remove_lighting(
    image: np.ndarray, east: np.ndarray, south: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the brightness attributable to slope in one orbital exposure."""
    import cv2

    usable = (image > 1) & (image < 254)
    if not usable.any():
        return np.zeros_like(image), np.zeros_like(image)
    median = float(np.median(image[usable]))
    # Dark cast shadows and clipped highlights carry little albedo information.
    weight = np.clip((image / median - 0.25) / 0.35, 0, 1)
    weight *= np.clip((254.0 - image) / 30.0, 0, 1) * usable
    # Fit at the terrain cell scale. Each pixel in these arrays is centred
    # between four original vertices, including at the edges of the mesh.
    size = east.shape[::-1]
    cover = cv2.resize(weight, size, interpolation=cv2.INTER_AREA)
    value = cv2.resize(weight * image, size, interpolation=cv2.INTER_AREA)
    valid = cover > 0.8
    if not valid.any():
        return np.zeros_like(image), np.zeros_like(image)
    target = value[valid] / cover[valid]
    design = np.column_stack((np.ones_like(target), east[valid], south[valid]))
    # Reject anomalous rocks, dark ejecta and residual shadows in the fit only.
    keep = np.ones(len(target), dtype=bool)
    for _ in range(3):
        fit = np.linalg.lstsq(design[keep], target[keep], rcond=None)[0]
        error = np.abs(target - design @ fit)
        keep = error <= max(2.0, 3.5 * np.median(error))
    predicted = fit[0] + fit[1] * east + fit[2] * south
    prediction = cv2.resize(predicted, image.shape[::-1])
    # Bound the residual. Unresolved facets can still contain baked lighting.
    residual = (image - prediction) / np.maximum(prediction, 0.5 * median)
    return np.clip(residual, -0.30, 0.30), weight


def load_apollo17_ortho(
    paths: tuple[Path, ...],
    metadata_path: Path,
    points: np.ndarray,
    max_size: int,
) -> ApolloOrtho:
    """Read only the projected footprint and combine the two looks at native scale."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds

    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    if meta.get("site") != "apollo17" or not meta.get("georef"):
        raise ValueError(
            f"Expected a georeferenced Apollo 17 terrain in {metadata_path}"
        )
    geo = meta["georef"]
    # SRB writes the regular north-up grid first, then skirts and a bottom.
    # LOD strides start at the NW sample. UVs span the first to last retained
    # vertex, not the outer pixel edges of the nominal crop.
    native_size = round(meta["patch_size_m"] / _DEM_GSD_M)
    step = float(points[1, 0] - points[0, 0])
    stride = round(step / _DEM_GSD_M)
    if stride < 1 or not np.isclose(step, stride * _DEM_GSD_M):
        raise ValueError("Expected the original Apollo 17 DEM sampling interval")
    n = (native_size - 1) // stride + 1
    if n < 2 or len(points) < n * n:
        raise ValueError("Apollo 17 mesh does not match its projected footprint")
    grid = points[: n * n].reshape(n, n, 3)
    axis = (np.arange(n) - (n - 1) / 2) * step
    if not np.allclose(grid[..., 0], axis) or not np.allclose(
        grid[..., 1], -axis[:, None]
    ):
        raise ValueError(
            "Expected the centred, north-up Apollo 17 DEM before refinement"
        )
    x, y = geo["patch_center_xy_m"]
    half_span = (native_size - 1) * _DEM_GSD_M / 2
    width = (n - 1) * step
    west, north = x - half_span, y + half_span
    bounds = (west, north - width, west + width, north)
    z = grid[..., 2]
    east = np.diff((z[1:] + z[:-1]) / (2 * step), axis=1)
    south = np.diff((z[:, 1:] + z[:, :-1]) / (2 * step), axis=0)
    size = min(max_size, round(width / _ORTHO_GSD_M))
    total = np.zeros((size, size), np.float32)
    weights = np.zeros_like(total)
    sources = []
    for path in paths:
        with rasterio.open(path) as src:
            if (
                src.crs != rasterio.crs.CRS.from_wkt(geo["crs"])
                or src.count != 1
                or src.dtypes[0] != "uint8"
                or not np.allclose(
                    (
                        src.transform.a,
                        src.transform.b,
                        src.transform.d,
                        src.transform.e,
                    ),
                    (_ORTHO_GSD_M, 0.0, 0.0, -_ORTHO_GSD_M),
                )
            ):
                raise ValueError(
                    f"Expected a matching 0.60 m Apollo 17 grayscale GeoTIFF: {path}"
                )
            window = from_bounds(*bounds, transform=src.transform)
            if (
                window.col_off < 0
                or window.row_off < 0
                or window.col_off + window.width > src.width
                or window.row_off + window.height > src.height
            ):
                raise ValueError(
                    f"Apollo 17 orthophoto does not cover the terrain: {path}"
                )
            image = src.read(
                1,
                window=window,
                out_shape=total.shape,
                resampling=Resampling.bilinear,
                masked=True,
                out_dtype="float32",
            ).filled(0)
        residual, weight = _remove_lighting(image, east, south)
        total += weight * residual
        weights += weight
        sources.append(
            {"file": path.name, "usable_fraction": float((weight > 0).mean())}
        )
    if not weights.any():
        raise ValueError(
            "No usable Apollo 17 orthophoto samples in the selected terrain"
        )
    np.divide(total, weights, out=total, where=weights > 0)
    return ApolloOrtho(
        total,
        np.minimum(weights, 1.0),
        {
            "sources": sources,
            "attribution": "NASA/GSFC/Arizona State University, LROC NAC APOLLO17_4",
            "visual_only": True,
            "method": "slope-corrected relative grayscale, exposure-weighted",
            "projected_bounds_wsen_m": list(bounds),
            "source_texel_size_m": _ORTHO_GSD_M,
            "sample_size_px": size,
            "coverage_fraction": float((weights > 0).mean()),
        },
    )
