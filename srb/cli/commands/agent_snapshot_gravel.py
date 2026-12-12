"""World-space distribution of exposed gravel in the calibrated lunar view."""

from __future__ import annotations

import numpy as np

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

# Conservative bounds for the noisy belt and its apron. The atlas mask and
# mesh scatter use the same limits, even when the centreline is edited.
GRAVEL_MIN_XY = (np.min(_SECTIONS[:, 1] - 4 * _SECTIONS[:, 2]), _SECTIONS[0, 0])
GRAVEL_MAX_XY = (np.max(_SECTIONS[:, 1] + 4 * _SECTIONS[:, 2]), _SECTIONS[-1, 0])

_NOISE = np.random.default_rng(17).uniform(-1, 1, (64, 64)).astype(np.float32)


def _value_noise(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Evaluate continuous noise at the same coordinates for meshes and texels."""
    i = np.floor(u).astype(np.int32)
    j = np.floor(v).astype(np.int32)
    du = u - i.astype(np.float32)
    dv = v - j.astype(np.float32)
    du *= du * (3.0 - 2.0 * du)
    dv *= dv * (3.0 - 2.0 * dv)
    size = _NOISE.shape[0]
    left, right = i % size, (i + 1) % size
    lower, upper = j % size, (j + 1) % size
    a = _NOISE[lower, left] * (1.0 - du) + _NOISE[lower, right] * du
    b = _NOISE[upper, left] * (1.0 - du) + _NOISE[upper, right] * du
    return a + (b - a) * dv


def gravel_band_weight(x: float | np.ndarray, y: float | np.ndarray):
    """Return exposure from dust (0) to gravel (1) at world coordinates in metres."""
    along_y, centre_x, half_width, exposure = _SECTIONS.T
    x, y = np.broadcast_arrays(np.asarray(x, np.float32), np.asarray(y, np.float32))
    # Evaluate the fine field only on the part of the terrain atlas containing
    # the deposit. Scalar rock queries and 2D atlas queries use the same field.
    active = (
        (y >= GRAVEL_MIN_XY[1])
        & (y <= GRAVEL_MAX_XY[1])
        & (x >= GRAVEL_MIN_XY[0])
        & (x <= GRAVEL_MAX_XY[0])
    )
    weight = np.zeros(x.shape, dtype=np.float32)
    x, y = x[active], y[active]
    centre = np.interp(y, along_y, centre_x).astype(np.float32)
    width = np.interp(y, along_y, half_width).astype(np.float32)
    strength = np.interp(y, along_y, exposure).astype(np.float32)

    # Metre-scale bends in the ledge and smaller patches where it breaks up.
    bend = _value_noise(0.80 * x + 0.32 * y, 0.70 * y - 0.38 * x)
    fracture = _value_noise(2.1 * x - 0.85 * y + 13.0, 1.8 * y + 0.8 * x)
    pockets = _value_noise(5.2 * x + 2.4 * y, 4.0 * y - 1.7 * x + 8.0)
    across = (x - centre) / width - 1.15 * bend - 0.32 * fracture
    face = np.clip(1.25 - np.abs(across + 0.28), 0.0, 1.0)
    # Fragments from the face also form a wider, less continuous apron on one side.
    apron = np.clip(1.0 - np.abs(across - 0.82) / 1.54, 0.0, 1.0)
    apron *= np.clip(0.40 + 1.05 * fracture + 0.50 * pockets, 0.0, 1.0)
    coverage = np.maximum(face, 0.88 * apron)
    coverage *= np.clip(0.80 + 0.72 * fracture + 0.39 * pockets, 0.08, 1.0)
    weight[active] = strength * coverage
    return weight[()]
