"""Project the CAD quadruped's articulation onto an RGB snapshot."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from PIL import ImageDraw

if TYPE_CHECKING:
    from isaaclab.scene import InteractiveScene
    from PIL.Image import Image


_LEG_COLORS = {
    "FL": "#ffba46",
    "FR": "#40cfff",
    "RL": "#82f075",
    "RR": "#ff75bc",
}
_LEG_LINKS = {
    leg: tuple(f"{leg}_{link}" for link in ("hip", "thigh", "shank", "foot"))
    for leg in _LEG_COLORS
}
_TORSO = ("FL_hip", "FR_hip", "RR_hip", "RL_hip", "FL_hip")


def draw_shousuo_skeleton(
    image: Image,
    scene: InteractiveScene,
    camera_from_world: np.ndarray,
    intrinsics: np.ndarray,
    *,
    distortion: tuple[float, float, float, float, float] | None = None,
) -> Image:
    """Draw the ground-truth skeleton, including joints occluded in the RGB."""
    names = ["base", *(link for chain in _LEG_LINKS.values() for link in chain)]
    try:
        robot = scene["robot"]
        indices = [robot.body_names.index(name) for name in names]
        # Each child link origin is its USD joint anchor in both CAD rigs.
        world = robot.data.body_link_pos_w.torch.cpu().numpy()[:, indices]
    except (KeyError, AttributeError, ValueError) as exc:
        raise RuntimeError(
            "--snapshot-skeleton requires the ShousuoDog or LYSD501 articulation."
        ) from exc

    optical = world @ camera_from_world[:3, :3].T + camera_from_world[:3, 3]
    valid = np.isfinite(optical).all(axis=-1) & (optical[..., 2] >= 0.01)
    pixels = np.full((*valid.shape, 2), np.nan)
    optical_points = optical[valid]
    pixels[valid] = _project_to_pixel_indices(optical_points, intrinsics, distortion)

    result = image.copy()
    draw = ImageDraw.Draw(result)
    width = max(2, round(min(image.size) / 180))
    radius = width + 1
    outline = "#171a20"
    chains = (
        (_TORSO, "#eef2fa"),
        *((chain, _LEG_COLORS[leg]) for leg, chain in _LEG_LINKS.items()),
    )
    for robot_pixels, robot_valid in zip(pixels, valid, strict=True):
        points = {
            name: tuple(np.rint(point).astype(int))
            for name, point, is_valid in zip(
                names, robot_pixels, robot_valid, strict=True
            )
            if is_valid
        }
        for chain, color in chains:
            for start, end in pairwise(chain):
                if start in points and end in points:
                    segment = [points[start], points[end]]
                    draw.line(segment, fill=outline, width=width + 2)
                    draw.line(segment, fill=color, width=width)
        for name, (x, y) in points.items():
            if 0 <= x < image.width and 0 <= y < image.height:
                color = _LEG_COLORS.get(name[:2], "#eef2fa")
                draw.ellipse(
                    (x - radius, y - radius, x + radius, y + radius),
                    fill=color,
                    outline=outline,
                    width=2,
                )
                if name.endswith("_foot"):
                    draw.text(
                        (x + radius + 3, y + radius),
                        name[:2],
                        fill=color,
                        stroke_width=1,
                        stroke_fill=outline,
                    )
    return result


def _project_to_pixel_indices(
    optical: np.ndarray,
    intrinsics: np.ndarray,
    distortion: tuple[float, float, float, float, float] | None,
) -> np.ndarray:
    normalized = optical[:, :2] / optical[:, 2:3]
    if distortion is None:
        # Replicator pinhole intrinsics use the image corner as the origin.
        return normalized @ intrinsics[:2, :2].T + intrinsics[:2, 2] - 0.5

    k1, k2, p1, p2, k3 = distortion
    x, y = normalized.T
    radius_sq = x * x + y * y
    radial = 1 + radius_sq * (k1 + radius_sq * (k2 + radius_sq * k3))
    xy = x * y
    distorted = np.column_stack(
        (
            x * radial + 2 * p1 * xy + p2 * (radius_sq + 2 * x * x),
            y * radial + p1 * (radius_sq + 2 * y * y) + 2 * p2 * xy,
        )
    )
    # OpenCV calibration coordinates already use pixel indices.
    return distorted @ intrinsics[:2, :2].T + intrinsics[:2, 2]
