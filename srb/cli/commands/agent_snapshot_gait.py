"""Terrain-aware scripted steps for ShousuoDog snapshot sequences."""

from __future__ import annotations

from math import acos, atan2, cos, hypot, pi, sin
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from isaaclab.assets import Articulation
    from torch import Tensor


# ShousuoDog USD joint origins in meters. Each thigh and shank is 0.28 m.
# The phase offset makes the front-left/rear-right pair step together.
_LEG_LAYOUT = (
    ("FL", 0.529, 0.3635, 0.0),
    ("FR", 0.529, -0.3635, 0.5),
    ("RL", -0.528, 0.3635, 0.5),
    ("RR", -0.528, -0.3635, 0.0),
)
_LEG_LINK_LENGTH = 0.28
_FOOT_PAD_DEPTH = 0.036
_STEP_PERIOD_S = 0.85
_STANCE_FRACTION = 0.6


def _sagittal_joint_angles(forward: float, down: float) -> tuple[float, float]:
    """Compute pitch and knee angles for a foot target relative to the hip."""
    reach = min(max(hypot(forward, down), 0.05), 2.0 * _LEG_LINK_LENGTH - 1e-5)
    # In the (forward, down) plane, the USD reference pose has thigh
    # orientation 135 degrees and relative knee bend -90 degrees.
    knee = -acos(0.5 * (reach / _LEG_LINK_LENGTH) ** 2 - 1.0)
    pitch = atan2(down, forward) - atan2(sin(knee), 1.0 + cos(knee))
    return pitch - 0.75 * pi, knee + 0.5 * pi


def scripted_joint_positions(
    robot: Articulation,
    xy: tuple[float, float],
    root_z: float,
    yaw_radians: float,
    speed_mps: float,
    time_s: float,
    ground_height: Callable[[float, float], float],
) -> Tensor:
    """Build one set of kinematic joint positions from a terrain-relative trot."""
    heading_x, heading_y = cos(yaw_radians), sin(yaw_radians)
    speed = max(0.0, speed_mps)
    stride = min(speed * _STEP_PERIOD_S * _STANCE_FRACTION, 0.24)
    lift = 0.055 * min(speed / 0.18, 1.0)

    angles: dict[str, float] = {}
    for leg, hip_x, foot_y, phase_offset in _LEG_LAYOUT:
        phase = (time_s / _STEP_PERIOD_S + phase_offset) % 1.0
        if phase < _STANCE_FRACTION:
            forward = stride * (0.5 - phase / _STANCE_FRACTION)
            clearance = 0.0
        else:
            swing = (phase - _STANCE_FRACTION) / (1.0 - _STANCE_FRACTION)
            forward = -0.5 * stride * cos(pi * swing)
            clearance = lift * sin(pi * swing) ** 2

        foot_x = hip_x + forward
        world_x = xy[0] + heading_x * foot_x - heading_y * foot_y
        world_y = xy[1] + heading_y * foot_x + heading_x * foot_y
        down = root_z - ground_height(world_x, world_y) - _FOOT_PAD_DEPTH - clearance
        pitch, knee = _sagittal_joint_angles(forward, down)
        angles[f"{leg}_roll"] = 0.0
        angles[f"{leg}_pitch"] = pitch
        angles[f"{leg}_knee"] = knee

    reference = robot.data.default_joint_pos.torch
    positions = reference.new_tensor([[angles[name] for name in robot.joint_names]])
    limits = robot.data.joint_pos_limits.torch[0:1]
    return positions.clamp(min=limits[..., 0], max=limits[..., 1])
