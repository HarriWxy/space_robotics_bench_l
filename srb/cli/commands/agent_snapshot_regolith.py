"""Synthesize fine lunar soil between measured footprints in the near-field atlas."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from srb.cli.commands.agent_snapshot_measured import MeasuredGroundPatch
from srb.cli.commands.agent_snapshot_settings import GroundSettings


def crater_deposit(distance: np.ndarray, exposed: np.ndarray) -> np.ndarray:
    """Signed dust (-) and excavated material (+) on the actual distorted bowl."""
    floor = np.clip((0.68 - distance) / 0.40, 0, 1)
    floor *= floor * (3 - 2 * floor)
    # Inner faces can show through on both sides. Outside the lip only broken
    # sectors of the ejecta survive. Neither term depends on sun direction.
    wall = np.exp(-np.square((distance - 0.72) / 0.23))
    apron = np.exp(-np.square((distance - 1.04) / 0.29))
    return (0.42 + 0.53 * exposed) * wall + 0.94 * exposed * apron - floor


def blend_soil_zones(
    brightness: np.ndarray,
    roughness: np.ndarray,
    material_band: np.ndarray,
    cover: np.ndarray,
    deposits: np.ndarray | None,
    fade: np.ndarray,
    spacing: float,
    ground: GroundSettings,
) -> np.ndarray:
    """Vary matched glTF and measured-grain weights without moving any relief."""
    import cv2

    rng = np.random.default_rng(ground.seed + 11)
    n = brightness.shape[0]

    # Broken outcrops at decimetre and fragment scales. Keep the same noise
    # across material channels and independent of the geometry's RNG stream.
    def patches(width: float) -> np.ndarray:
        side = min(n, max(2, round(n * spacing / width)))
        field = rng.standard_normal((side, side), dtype=np.float32)
        return cv2.resize(field, (n, n), interpolation=cv2.INTER_CUBIC)

    breaks = 0.46 * patches(0.24) + 0.29 * patches(0.065)
    # Reuse the protection mask for the signed tint returned to the atlas.
    zones = fade
    for start in range(0, n, 128):
        area = slice(start, start + 128)
        grain = breaks[area]
        plain = ground.soil_variation_strength * np.clip(
            1.6 * (cover[area] - 0.5) + 0.48 * grain, -1, 1
        )
        if deposits is not None:
            deposit = deposits[area]
            # Break up the apron more than the sheltered, dust-filled floor.
            variable = np.where(deposit > 0, 0.85, 0.30).astype(np.float32)
            crater = np.clip(deposit * np.maximum(0, 1.22 + variable * grain), -1, 1)
            amount = ground.crater_material_strength
            plain += amount * (crater - np.abs(crater) * plain)
        zone = zones[area]
        zone *= plain
        rock = np.maximum(zone, 0)
        dust = np.maximum(-zone, 0)
        for exposure in (material_band[area], cover[area]):
            exposure += rock * (1 - exposure) - dust * exposure
        # Relative albedo only. Keep cast shadows and highlights in RTX.
        brightness[area] *= 1 + 0.122 * rock - 0.09 * dust
        base = roughness[area].astype(np.float32)
        roughness[area] = np.rint(base + rock * (186 - base) + dust * (246 - base))
    return zones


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
