"""Terrain-aware scripted steps for the CAD quadruped snapshot sequences."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from math import acos, atan2, cos, hypot, pi, radians, sin, sqrt
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable


_STEP_PERIOD_S = 0.85
_STANCE_FRACTION = 0.6


@dataclass(frozen=True)
class _Leg:
    name: str
    hip: tuple[float, float, float]
    foot_x: float
    foot_y: float
    pad_depth: float
    pad_points: np.ndarray = field(repr=False, compare=False)
    thigh_length: float
    shank_length: float
    rest_pitch: float
    rest_bend: float
    max_reach: float
    phase_offset: float

    @property
    def lateral_offset(self) -> float:
        return self.foot_y - self.hip[1]

    def joint_angles(self, target: np.ndarray) -> tuple[float, float, float]:
        """Solve from the hip roll pivot to the ankle, in the tilted base frame."""
        forward, side, z = target
        # The pitch axis sits outboard of the roll axis. Its lateral offset
        # rotates with the leg and must be removed before solving the two links.
        down = sqrt(max(side**2 + z**2 - self.lateral_offset**2, 0.0))
        roll = atan2(side, -z) - atan2(self.lateral_offset, down)
        upper, lower = self.thigh_length, self.shank_length
        reach = min(
            max(hypot(forward, down), abs(upper - lower) + 1e-5), upper + lower - 1e-5
        )
        bend = -acos(
            (reach * reach - upper * upper - lower * lower) / (2 * upper * lower)
        )
        pitch = atan2(down, forward) - atan2(
            lower * sin(bend), upper + lower * cos(bend)
        )
        return roll, pitch - self.rest_pitch, bend - self.rest_bend


@dataclass(frozen=True)
class DogGeometry:
    legs: tuple[_Leg, ...]
    standing_height: float

    @property
    def drop_height(self) -> float:
        """Start settling about 19 cm above the standing pose."""
        return round(self.standing_height + 0.19, 2)

    @property
    def walking_height(self) -> float:
        """Allow about 3 cm of knee flexion during the scripted trot."""
        return round(self.standing_height - 0.03, 2)


@lru_cache(maxsize=2)
def dog_geometry(usd_path: str) -> DogGeometry:
    """Read the neutral link anchors and sole heights from the source articulation."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(usd_path)
    root = stage.GetDefaultPrim()
    legs = []
    standing_height = 0.0
    for name, phase in (("FL", 0.0), ("FR", 0.5), ("RL", 0.5), ("RR", 0.0)):
        # Both CAD rigs use parent-aligned link axes at q=0 and +Y pitch joints.
        hip, thigh, knee, ankle = (
            UsdGeom.Xformable(root.GetChild(f"{name}_{link}"))
            .GetLocalTransformation()
            .ExtractTranslation()
            for link in ("hip", "thigh", "shank", "foot")
        )
        pad = UsdGeom.Mesh(root.GetChild(f"{name}_foot").GetChild("pad_collision"))
        points = np.asarray(pad.GetPointsAttr().Get(), dtype=float)
        depth = -float(points[:, 2].min())
        standing_height = max(standing_height, depth - ankle[2])
        # A ridge can meet a long sole edge between its endpoints. Subdivide
        # the lower edges of these triangular hulls once when loading the rig.
        faces = np.asarray(pad.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        edges = np.stack((faces.ravel(), np.roll(faces, 1, axis=1).ravel()), axis=1)
        pairs = points[np.unique(np.sort(edges, axis=1), axis=0)]
        samples = [points]
        for a, b in pairs:
            if max(a[2], b[2]) < -depth / 2 and np.linalg.norm(a - b) > 0.008:
                samples.append(np.linspace(a, b, 5)[1:-1])
        pad_points = np.concatenate(samples)
        pad_points.setflags(write=False)
        upper, lower = knee - thigh, ankle - knee
        rest_pitch = atan2(-upper[2], upper[0])
        rest_bend = atan2(-lower[2], lower[0]) - rest_pitch
        joint = root.GetChild("joints").GetChild(f"{name}_knee")
        max_knee = radians(joint.GetAttribute("physics:upperLimit").Get())
        u, v = upper.GetLength(), lower.GetLength()
        bend = min(0.0, rest_bend + max_knee)
        legs.append(
            _Leg(
                name=name,
                hip=tuple(hip),
                foot_x=ankle[0],
                foot_y=ankle[1],
                pad_depth=depth,
                pad_points=pad_points,
                thigh_length=u,
                shank_length=v,
                rest_pitch=rest_pitch,
                rest_bend=rest_bend,
                max_reach=sqrt(u**2 + v**2 + 2 * u * v * cos(bend)),
                phase_offset=phase,
            )
        )
    return DogGeometry(tuple(legs), standing_height)


def scripted_pose(
    geometry: DogGeometry,
    xy: tuple[float, float],
    yaw_radians: float,
    speed_mps: float,
    time_s: float,
    ground_height: Callable[[float, float], float],
) -> tuple[float, float, float, dict[str, float]]:
    """Solve root height (m), roll, pitch and joint angles (rad) for one frame.

    Use only the requested motion time so a GPU shard can start at any frame.
    Keep all ankle XY targets in the heading frame, independent of body tilt.
    """
    from scipy.spatial.transform import Rotation

    heading_x, heading_y = cos(yaw_radians), sin(yaw_radians)
    speed = max(0.0, speed_mps)
    stride = min(speed * _STEP_PERIOD_S * _STANCE_FRACTION, 0.24)
    lift = 0.055 * min(speed / 0.18, 1.0)

    footprint = []
    heights = []
    targets = []
    for leg in geometry.legs:
        phase = (time_s / _STEP_PERIOD_S + leg.phase_offset) % 1.0
        if phase < _STANCE_FRACTION:
            forward = stride * (0.5 - phase / _STANCE_FRACTION)
            clearance = 0.0
        else:
            swing = (phase - _STANCE_FRACTION) / (1.0 - _STANCE_FRACTION)
            forward = -0.5 * stride * cos(pi * swing)
            clearance = lift * sin(pi * swing) ** 2

        foot_x = leg.foot_x + forward
        world_x = xy[0] + heading_x * foot_x - heading_y * leg.foot_y
        world_y = xy[1] + heading_y * foot_x + heading_x * leg.foot_y
        height = ground_height(world_x, world_y)
        footprint.append((foot_x, leg.foot_y, 1.0))
        heights.append(height)
        targets.append((leg, world_x, world_y, height, clearance))

    # Fit the ground under all four feet, excluding swing lift. A diagonal
    # stance pair alone cannot determine both slopes.
    dx, dy, level = np.linalg.lstsq(footprint, heights, rcond=None)[0]
    pitch = -atan2(dx, 1.0)
    roll = atan2(dy, hypot(1.0, dx))
    rotation = Rotation.from_euler("xyz", (roll, pitch, yaw_radians)).as_matrix()
    root_z = float(level) + geometry.walking_height
    for leg, x, y, height, clearance in targets:
        # The roll-to-ankle distance includes the lateral hip offset. Reserve
        # a few mm before full extension for the rotated contact patch.
        hx, hy, hz = rotation @ leg.hip
        horizontal = hypot(x - xy[0] - hx, y - xy[1] - hy)
        radius = hypot(leg.max_reach - 0.005, leg.lateral_offset)
        vertical = sqrt(max(0.0, radius**2 - horizontal**2))
        root_z = min(root_z, height + clearance + leg.pad_depth + vertical - hz)

    angles: dict[str, float] = {}
    for leg, x, y, height, clearance in targets:
        ankle_z = height + leg.pad_depth + clearance
        # The pad is fixed to the shank. Its lowest point changes with the
        # joint angles, and its downhill and uphill edges see different heights.
        for _ in range(4):
            offset = rotation.T @ (x - xy[0], y - xy[1], ankle_z - root_z)
            abduction, flexion, knee = leg.joint_angles(offset - leg.hip)
            shank = Rotation.from_euler("XY", (abduction, flexion + knee))
            pad = leg.pad_points @ (rotation @ shank.as_matrix()).T
            support = max(ground_height(x + px, y + py) - pz for px, py, pz in pad)
            if abs(support + clearance - ankle_z) < 0.00005:
                break
            ankle_z = support + clearance
        angles[f"{leg.name}_roll"] = abduction
        angles[f"{leg.name}_pitch"] = flexion
        angles[f"{leg.name}_knee"] = knee
    return float(root_z), roll, pitch, angles
