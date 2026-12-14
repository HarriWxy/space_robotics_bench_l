"""World-space distribution of exposed gravel in the calibrated lunar view."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from srb.cli.commands.agent_snapshot_settings import DEFAULT_SCENE, GravelSettings

# Along the outcrop from far to near: world Y, centre X, half-width (metres),
# and exposed fraction. Zero exposure leaves a gap between patches of rubble.
_SECTIONS = np.array(
    [
        (-22.0, -4.7, 0.70, 0.00),
        (-20.1, -4.0, 1.30, 0.88),
        (-18.6, -3.4, 1.05, 0.60),
        (-17.2, -3.2, 0.55, 0.06),
        (-15.4, -3.4, 1.45, 1.00),
        (-13.5, -2.6, 1.10, 0.86),
        (-12.0, -2.1, 0.65, 0.20),
        (-10.5, -2.3, 0.75, 0.65),
        (-8.6, -2.8, 0.90, 0.95),
        (-7.1, -3.1, 0.45, 0.04),
        (-5.8, -3.6, 1.00, 0.85),
        (-4.5, -4.0, 1.15, 1.00),
        (-3.4, -4.2, 0.50, 0.00),
        (-2.3, -4.6, 0.95, 0.90),
        (-0.7, -5.2, 1.40, 1.00),
        (1.6, -5.8, 0.55, 0.00),
    ],
    dtype=np.float32,
)


def gravel_bounds(
    settings: GravelSettings,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Conservative shared bounds for the deposit and its noisy outer apron."""
    y, x, width, _ = _SECTIONS.T
    x = x + settings.offset_x_m
    width = width * settings.width_scale
    return (np.min(x - 4 * width), y[0]), (np.max(x + 4 * width), y[-1])


@lru_cache(maxsize=8)
def _noise_table(seed: int) -> np.ndarray:
    table = np.random.default_rng(seed).uniform(-1, 1, (64, 64)).astype(np.float32)
    table.flags.writeable = False
    return table


def _value_noise(u: np.ndarray, v: np.ndarray, seed: int) -> np.ndarray:
    """Evaluate continuous noise at the same coordinates for meshes and texels."""
    i = np.floor(u).astype(np.int32)
    j = np.floor(v).astype(np.int32)
    du = u - i.astype(np.float32)
    dv = v - j.astype(np.float32)
    du *= du * (3.0 - 2.0 * du)
    dv *= dv * (3.0 - 2.0 * dv)
    noise = _noise_table(seed)
    size = noise.shape[0]
    left, right = i % size, (i + 1) % size
    lower, upper = j % size, (j + 1) % size
    a = noise[lower, left] * (1.0 - du) + noise[lower, right] * du
    b = noise[upper, left] * (1.0 - du) + noise[upper, right] * du
    return a + (b - a) * dv


def soil_exposure(x: np.ndarray, y: np.ndarray, seed: int = 17) -> np.ndarray:
    """Return the exposed fraction shared by soil textures and chip placement."""
    broad = _value_noise(0.52 * x + 0.32 * y, 0.83 * y - 0.51 * x, seed)
    edges = _value_noise(2.17 * x - 1.63 * y, 2.06 * y + 1.14 * x, seed)
    return np.clip(0.50 + 0.92 * broad + 0.48 * edges, 0.0, 1.0)


def gravel_band_weight(
    x: float | np.ndarray,
    y: float | np.ndarray,
    settings: GravelSettings = DEFAULT_SCENE.ground.gravel,
):
    """Return exposure from dust (0) to gravel (1) at world coordinates in metres."""
    along_y, centre_x, half_width, exposure = _SECTIONS.T
    low, high = gravel_bounds(settings)
    x, y = np.broadcast_arrays(np.asarray(x, np.float32), np.asarray(y, np.float32))
    # Evaluate the fine field only on the part of the terrain atlas containing
    # the deposit. Scalar rock queries and 2D atlas queries use the same field.
    active = (y >= low[1]) & (y <= high[1]) & (x >= low[0]) & (x <= high[0])
    weight = np.zeros(x.shape, dtype=np.float32)
    x, y = x[active], y[active]
    centre = np.interp(y, along_y, centre_x).astype(np.float32) + settings.offset_x_m
    width = np.interp(y, along_y, half_width).astype(np.float32) * settings.width_scale
    strength = np.interp(y, along_y, exposure).astype(np.float32)

    # Metre-scale bends in the ledge and smaller patches where it breaks up.
    bend = _value_noise(0.80 * x + 0.32 * y, 0.70 * y - 0.38 * x, settings.seed)
    fracture = _value_noise(2.1 * x - 0.85 * y + 13.0, 1.8 * y + 0.8 * x, settings.seed)
    pockets = _value_noise(5.2 * x + 2.4 * y, 4.0 * y - 1.7 * x + 8.0, settings.seed)
    across = (x - centre) / width - 1.15 * bend - 0.32 * fracture
    face = np.clip(1.25 - np.abs(across + 0.28), 0.0, 1.0)
    # Fragments from the face also form a wider, less continuous apron on one side.
    apron = np.clip(1.0 - np.abs(across - 0.82) / 1.54, 0.0, 1.0)
    apron *= np.clip(0.40 + 1.05 * fracture + 0.50 * pockets, 0.0, 1.0)
    coverage = np.maximum(face, 0.88 * apron)
    coverage *= np.clip(0.80 + 0.72 * fracture + 0.39 * pockets, 0.08, 1.0)
    weight[active] = strength * coverage
    return weight[()]
