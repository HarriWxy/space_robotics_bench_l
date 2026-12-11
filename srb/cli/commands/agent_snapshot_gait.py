"""Terrain-aware scripted steps for the CAD quadruped snapshot sequences."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import acos, atan2, cos, hypot, pi, sin
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from isaaclab.assets import Articulation
    from torch import Tensor


_STEP_PERIOD_S = 0.85
_STANCE_FRACTION = 0.6


@dataclass(frozen=True)
class _Leg:
    name: str
    pitch_origin_x: float
    pitch_origin_z: float
    foot_x: float
    foot_y: float
    pad_depth: float
    thigh_length: float
    shank_length: float
    rest_pitch: float
    rest_bend: float
    phase_offset: float

    def joint_angles(self, forward: float, down: float) -> tuple[float, float]:
        """Solve in the forward/down plane for the backward-bending CAD knees."""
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
        return pitch - self.rest_pitch, bend - self.rest_bend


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
        hip, knee, ankle = (
            UsdGeom.Xformable(root.GetChild(f"{name}_{link}"))
            .GetLocalTransformation()
            .ExtractTranslation()
            for link in ("thigh", "shank", "foot")
        )
        pad = root.GetChild(f"{name}_foot").GetChild("pad_collision")
        depth = -min(p[2] for p in UsdGeom.Mesh(pad).GetPointsAttr().Get())
        standing_height = max(standing_height, depth - ankle[2])
        thigh, shank = knee - hip, ankle - knee
        rest_pitch = atan2(-thigh[2], thigh[0])
        legs.append(
            _Leg(
                name=name,
                pitch_origin_x=hip[0],
                pitch_origin_z=hip[2],
                foot_x=ankle[0],
                foot_y=ankle[1],
                pad_depth=depth,
                thigh_length=hypot(thigh[0], thigh[2]),
                shank_length=hypot(shank[0], shank[2]),
                rest_pitch=rest_pitch,
                rest_bend=atan2(-shank[2], shank[0]) - rest_pitch,
                phase_offset=phase,
            )
        )
    return DogGeometry(tuple(legs), standing_height)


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
    for leg in dog_geometry(robot.cfg.spawn.usd_path).legs:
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
        down = (
            root_z
            + leg.pitch_origin_z
            - ground_height(world_x, world_y)
            - leg.pad_depth
            - clearance
        )
        pitch, knee = leg.joint_angles(foot_x - leg.pitch_origin_x, down)
        angles[f"{leg.name}_roll"] = 0.0
        angles[f"{leg.name}_pitch"] = pitch
        angles[f"{leg.name}_knee"] = knee

    reference = robot.data.default_joint_pos.torch
    positions = reference.new_tensor([[angles[name] for name in robot.joint_names]])
    limits = robot.data.joint_pos_limits.torch[0:1]
    return positions.clamp(min=limits[..., 0], max=limits[..., 1])
