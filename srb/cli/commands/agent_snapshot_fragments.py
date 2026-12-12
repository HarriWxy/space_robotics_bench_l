"""Bake the exposed upper faces of partly buried Apollo scans into the soil atlas."""

from __future__ import annotations

from functools import lru_cache
from math import ceil

import numpy as np


@lru_cache(maxsize=5)
def _upper_surface(sample_id: int) -> tuple[np.ndarray, float]:
    """Rasterize the highest mesh intersection at each XY sample, in metres."""
    from pxr import Usd, UsdGeom

    from srb.utils.path import SRB_ASSETS_DIR_SRB_OBJECT

    path = SRB_ASSETS_DIR_SRB_OBJECT / "rock" / f"apollo_sample{sample_id}.usdz"
    stage = Usd.Stage.Open(str(path))
    prim = next(prim for prim in stage.Traverse() if prim.IsA(UsdGeom.Mesh))
    mesh = UsdGeom.Mesh(prim)
    transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
    points = (
        np.asarray(mesh.GetPointsAttr().Get()) @ transform[:3, :3] + transform[3, :3]
    )
    points *= UsdGeom.GetStageMetersPerUnit(stage)
    low, high = points.min(axis=0), points.max(axis=0)
    points -= ((low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2])
    width = float(max((high - low)[:2]))
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    first, second, third = points[indices].transpose(1, 0, 2)
    ab, ac = second - first, third - first
    determinant = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    valid = np.abs(determinant) > width**2 * 1e-9
    ab, ac, first, determinant = ab[valid], ac[valid], first[valid], determinant[valid]
    resolution = 40
    axis = ((np.arange(resolution) + 0.5) / resolution - 0.5) * width
    dx = axis[:, None] - first[:, 0]
    surface = np.empty((resolution, resolution), dtype=np.float32)
    for row, y in enumerate(axis[::-1]):
        dy = y - first[:, 1]
        u = (dx * ac[:, 1] - dy * ac[:, 0]) / determinant
        v = (dy * ab[:, 0] - dx * ab[:, 1]) / determinant
        z = first[:, 2] + u * ab[:, 2] + v * ac[:, 2]
        surface[row] = np.where((u >= 0) & (v >= 0) & (u + v <= 1), z, 0).max(axis=1)
    return surface, width


def add_embedded_fragments(
    relief: np.ndarray,
    color: np.ndarray,
    exposure: np.ndarray,
    texel_size_m: float,
    rng: np.random.Generator,
) -> None:
    """Add centimetre-scale relief and diffuse reflectance to the atlases in place."""
    import cv2

    rows, cols = relief.shape
    # Thin a uniform field, in fragments per square metre, using the exposure mask.
    plain_density, exposed_density = 0.35, 55.0
    count = round(rows * cols * texel_size_m**2 * exposed_density)
    y, x = rng.integers(rows, size=count), rng.integers(cols, size=count)
    weight = np.clip(exposure[y, x], 0, 1)
    density = plain_density + (exposed_density - plain_density) * weight**1.5
    keep = rng.uniform(0, exposed_density, count) < density
    x, y, weight = x[keep], y[keep], weight[keep]
    if not len(x):
        return
    scans = [_upper_surface(index) for index in (1, 3, 5, 9, 18)]
    variants = rng.integers(len(scans), size=len(x))
    sizes = rng.uniform(0.72, 1.20, len(x))
    angles = rng.uniform(0, 360, len(x))
    burials = rng.uniform(0.60, 0.82, len(x)) - 0.12 * weight
    # Dust reduces the exposed mineral contrast, independently of the light direction.
    contrast = rng.uniform(-0.045, 0.22, len(x)) * (0.65 + 0.35 * weight)
    jitters = rng.uniform(-0.5, 0.5, (len(x), 2))
    # Subpixel coverage matters in the wider atlas, where a sliver spans ~1 texel.
    samples = 3
    # Touch only the occupied atlas regions. Overlapping scan faces share a
    # ground plane, so their upper envelope determines the visible height.
    deposited = np.zeros(relief.shape, dtype=np.float16)
    for i, (cx, cy) in enumerate(zip(x, y, strict=True)):
        surface, width = scans[variants[i]]
        width_px = width * sizes[i] / texel_size_m
        radius = ceil(0.71 * width_px + 1)
        side = 2 * radius + 1
        origin = (surface.shape[0] - 1) / 2
        transform = cv2.getRotationMatrix2D(
            (origin, origin), angles[i], samples * width_px / surface.shape[0]
        )
        transform[:, 2] += (side * samples - 1) / 2 - origin + samples * jitters[i]
        upper = cv2.warpAffine(surface, transform, (side * samples, side * samples))
        peak = surface.max()
        height = np.maximum(upper - peak * burials[i], 0)
        coverage = np.minimum(height / (0.14 * peak), 1)
        # A dust mantle rounds the contact with the plain. Retain sharper
        # faces in freshly exposed debris where there is less infill.
        height *= (0.60 + 0.30 * weight[i]) * height / (height + 0.08 * peak)
        height = cv2.resize(height, (side, side), interpolation=cv2.INTER_AREA)
        coverage = cv2.resize(coverage, (side, side), interpolation=cv2.INTER_AREA)
        left, top = cx - radius, cy - radius
        x0, x1 = max(0, left), min(cols, left + side)
        y0, y1 = max(0, top), min(rows, top + side)
        chip = np.s_[y0 - top : y1 - top, x0 - left : x1 - left]
        previous = deposited[y0:y1, x0:x1]
        top_height = height[chip] * np.float32(sizes[i])
        lift = np.maximum(top_height - previous, 0)
        relief[y0:y1, x0:x1] += lift
        color[y0:y1, x0:x1] += (
            coverage[chip] * contrast[i] * (lift / np.maximum(top_height, 1e-7))
        )
        np.maximum(previous, top_height, out=previous)
