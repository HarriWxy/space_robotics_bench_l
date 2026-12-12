"""Check the optional LYSD501 contact hulls without starting Isaac Sim."""

from pathlib import Path

import numpy as np
import pytest

_MODEL = (
    Path(__file__).resolve().parents[1]
    / "srb/assets/robot/mobile/ground/models/lysd501"
)


@pytest.fixture(scope="module")
def lysd501():
    if not (_MODEL / "robot.usda").is_file() or not (_MODEL / "visuals.usdc").is_file():
        pytest.skip("LYSD501 CAD assets are not installed")
    pytest.importorskip("pxr.Usd")
    from pxr import Usd

    return Usd.Stage.Open(str(_MODEL / "robot.usda"))


@pytest.mark.parametrize("leg", ("FL", "FR", "RL", "RR"))
def test_lysd501_sole_support(lysd501, leg):
    from pxr import UsdGeom, UsdPhysics

    foot = lysd501.GetDefaultPrim().GetChild(f"{leg}_foot")
    pad = foot.GetChild("pad_collision")
    assert UsdPhysics.CollisionAPI(pad).GetCollisionEnabledAttr().Get()
    assert UsdPhysics.MeshCollisionAPI(pad).GetApproximationAttr().Get() == "convexHull"
    cache = UsdGeom.XformCache()

    def points_in_foot_mm(prim):
        mesh = UsdGeom.Mesh(prim)
        vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        used = np.unique(mesh.GetFaceVertexIndicesAttr().Get())
        transform = np.asarray(cache.ComputeRelativeTransform(prim, foot)[0])
        return 1000.0 * (vertices[used] @ transform[:3, :3] + transform[3, :3])

    points = points_in_foot_mm(pad)
    # A single low vertex or a diagonal line would tip the foot to one side.
    assert points[:, 2].min() == pytest.approx(-36.0, abs=0.001)
    sole = points[np.abs(points[:, 2] + 36.0) < 0.001]
    for x in (-3.5, 3.5):
        for y in (-12.5, 12.5):
            assert np.linalg.norm(sole[:, :2] - (x, y), axis=1).min() < 0.001

    # The supporting edge moves with shank pitch because the ankle is fixed.
    visual = points_in_foot_mm(foot.GetChild("visual").GetChild("mesh"))
    pitch = np.deg2rad(np.arange(-40, 41))
    down = np.stack((np.sin(pitch), np.zeros_like(pitch), -np.cos(pitch)))
    np.testing.assert_allclose(
        (points @ down).max(axis=0), (visual @ down).max(axis=0), atol=0.3
    )
