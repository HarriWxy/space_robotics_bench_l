"""Synthesize fine lunar soil between measured footprints in the near-field atlas."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from srb.cli.commands.agent_snapshot_measured import MeasuredGroundPatch


def texture_sources(
    patches: Sequence[MeasuredGroundPatch],
    spacing: float,
) -> tuple[MeasuredGroundPatch, ...]:
    """Select paired samples that can supply rotated 96 cm windows at centimetre scale."""
    if spacing > 0.024:
        return ()
    return tuple(
        patch
        for patch in patches
        if patch.relative_reflectance is not None
        and patch.texel_size_m <= 0.012
        and min(patch.height_m.shape) * patch.texel_size_m >= 1.5
    )


def _soil_residuals(patch: MeasuredGroundPatch, spacing: float) -> np.ndarray:
    """Remove the local grade and broad illumination before reusing any fine detail."""
    import cv2

    pair = np.stack((patch.relative_reflectance, patch.height_m), axis=-1)
    scale = patch.texel_size_m / spacing
    pair = cv2.resize(
        pair,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    # The source is a reflectance estimate from a lit orthophoto. Limit the
    # contribution of any residual shadows and large boulders to the new bed.
    residual = pair - cv2.GaussianBlur(pair, (0, 0), 0.055 / spacing)
    np.clip(residual[..., 0], -0.22, 0.22, out=residual[..., 0])
    np.clip(residual[..., 1], -0.006, 0.006, out=residual[..., 1])
    return residual


def _quilt_soil(
    sources: Sequence[MeasuredGroundPatch],
    shape: tuple[int, int],
    spacing: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Resample paired soil windows at their physical scale with a smooth overlap."""
    import cv2

    samples = [_soil_residuals(patch, spacing) for patch in sources]
    step = max(1, round(0.48 / spacing))
    side = 2 * step
    # Neighbouring windows have squared weights summing to one. This preserves
    # local contrast through the overlaps. Zero end slopes avoid seams in normals.
    t = (np.arange(step, dtype=np.float32) + 0.5) / step
    ramp = np.sin((np.pi / 2) * t**2 * (3 - 2 * t))
    axis = np.concatenate((ramp, ramp[::-1]))
    window = np.outer(axis, axis)[..., None]
    margin = np.sqrt(2) * step
    rows, cols = shape
    result = np.zeros((rows, cols, 2), dtype=np.float32)
    for y in range(-step, rows, step):
        for x in range(-step, cols, step):
            src = samples[rng.integers(len(samples))]
            # Rotate the height itself, then differentiate the assembled field.
            # This keeps the normal axes and the reflectance features aligned.
            transform = cv2.getRotationMatrix2D((0, 0), rng.uniform(0, 360), 1.0)
            center = rng.uniform(margin, np.array(src.shape[1::-1]) - margin)
            transform[:, 2] = center - transform[:, :2].sum(axis=1) * (step - 0.5)
            tile = cv2.warpAffine(
                src,
                transform,
                (side, side),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            )
            tile *= window
            x0, x1 = max(0, x), min(cols, x + side)
            y0, y1 = max(0, y), min(rows, y + side)
            result[y0:y1, x0:x1] += tile[y0 - y : y1 - y, x0 - x : x1 - x]
    return result


def add_soil_texture(
    patches: Sequence[MeasuredGroundPatch],
    brightness: np.ndarray,
    slopes: tuple[np.ndarray, np.ndarray],
    exposure: np.ndarray,
    spacing: float,
    strength: float,
    rng: np.random.Generator,
) -> None:
    """Apply visual soil variation before the original patches replace their interiors."""
    sources = texture_sources(patches, spacing)
    if not sources or strength == 0:
        return
    detail = _quilt_soil(sources, brightness.shape, spacing, rng)
    # Fine material is quieter in sheltered areas. Only the tangent slopes
    # change here. The geometry and the collider keep their original heights.
    for start in range(0, brightness.shape[0], 128):
        region = slice(start, start + 128)
        amount = strength * (0.45 + 0.84 * exposure[region])
        ratio = 1 + np.clip(1.35 * amount * detail[region, :, 0], -0.36, 0.36)
        brightness[region] += (brightness[region] + 14.025) * (ratio ** (1 / 2.4) - 1)
        detail[region, :, 1] *= amount
    for axis, slope in enumerate(slopes):
        gradient = np.gradient(detail[..., 1], spacing, axis=axis)
        slope += np.clip(1.18 * gradient, -0.4, 0.4)
