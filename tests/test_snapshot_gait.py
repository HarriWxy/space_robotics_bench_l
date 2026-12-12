"""Verify the snapshot gait against independent USD forward kinematics."""

from math import radians
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from srb.cli.commands.agent_snapshot_gait import dog_geometry, scripted_pose


def _check_pose(model, yaw, time_s, ground, expected_gaps):
    """Compose the USD joint frames and measure the world-space sole heights."""
    path = (
        Path(__file__).resolve().parents[1]
        / "srb/assets/robot/mobile/ground/models"
        / model
        / "robot.usda"
    )
    if not path.is_file():
        pytest.skip(f"Optional {model} rig is not installed")
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    z, roll, pitch, angles = scripted_pose(
        dog_geometry(str(path)), (0.0, 0.0), yaw, 0.5, time_s, ground
    )
    orientation = Rotation.from_euler("ZYX", [yaw, pitch, roll])
    for leg, gap in expected_gaps.items():
        rot = orientation
        pos = np.array([0.0, 0.0, z])
        for suffix in ("roll", "pitch", "knee", "pad_mount"):
            name = f"{leg}_{suffix}"
            joint = root.GetChild("joints").GetChild(name)
            pos += rot.apply(joint.GetAttribute("physics:localPos0").Get())
            if suffix != "pad_mount":
                angle = angles[name]
                assert radians(joint.GetAttribute("physics:lowerLimit").Get()) <= angle
                assert angle <= radians(joint.GetAttribute("physics:upperLimit").Get())
                axis = joint.GetAttribute("physics:axis").Get()
                rot = rot * Rotation.from_euler(axis, angle)
            pos -= rot.apply(joint.GetAttribute("physics:localPos1").Get())
        mesh = UsdGeom.Mesh(root.GetChild(f"{leg}_foot").GetChild("pad_collision"))
        world = pos + rot.apply(mesh.GetPointsAttr().Get())
        clearance = min(pz - ground(px, py) for px, py, pz in world)
        assert clearance == pytest.approx(gap, abs=0.0002), leg
    return orientation


def test_all_stance_feet_reach_across_depression():
    # One foothold is too low to reach from the nominal walking height, even
    # after fitting the ground plane. The body has to lower as well as tilt.
    def depression(x, y):
        return -0.20 if x > 0.45 and y > 0.2 else 0.0

    _check_pose(
        "lysd501", 0.0, 0.0, depression, dict.fromkeys(("FL", "FR", "RL", "RR"), 0.0)
    )


def test_cross_slope_preserves_swing_clearance_and_heading():
    def slope(x, y):
        return 0.15 * x - 0.12 * y

    # At 30% of a cycle the opposite diagonal is at peak swing.
    yaw = 1.2
    body = _check_pose(
        "shousuo_dog",
        yaw,
        0.255,
        slope,
        {"FL": 0.0, "FR": 0.055, "RL": 0.055, "RR": 0.0},
    )
    normal = np.array([-0.15, 0.12, 1.0])
    np.testing.assert_allclose(body.apply([0, 0, 1]), normal / np.linalg.norm(normal))
    assert body.as_euler("ZYX")[0] == pytest.approx(yaw)
