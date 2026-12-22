"""Verify separation and the interstage clearance against the real Apollo USDZ."""

from collections import Counter

import numpy as np
import pytest

from srb.cli.commands.agent_snapshot_apollo_asset import (
    NOZZLE_EXIT_M,
    build_stages,
)
from srb.utils.path import SRB_ASSETS_DIR_SRB_ROBOT

pytest.importorskip("pxr.Usd")

ASSET = SRB_ASSETS_DIR_SRB_ROBOT / "lander" / "apollo.usdz"
pytestmark = pytest.mark.skipif(
    not ASSET.is_file(), reason="Apollo asset submodule is unavailable"
)


def test_assembled_shells_preserve_the_packaged_material_and_separate():
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.CreateInMemory()
    model = UsdGeom.Xform.Define(stage, "/World/Model").GetPrim()
    assert model.GetReferences().AddReference(str(ASSET))
    source = UsdGeom.Mesh.Get(stage, "/World/Model/base/apollo_lander")
    original = UsdShade.MaterialBindingAPI(source.GetPrim()).ComputeBoundMaterial()[0]

    def face_data(mesh):
        points = np.asarray(mesh.GetPointsAttr().Get())
        corners = points[np.asarray(mesh.GetFaceVertexIndicesAttr().Get())]
        normals = np.asarray(mesh.GetNormalsAttr().Get())
        st = np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get())
        return np.column_stack([corners, normals, st]).reshape(-1, 3, 8)

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        up, down = build_stages(stage, model)
        assert source.ComputeVisibility() == UsdGeom.Tokens.invisible
        shells = []
        for part in (up, down):
            mesh = UsdGeom.Mesh(part.GetPrim().GetChild("Shell"))
            material = UsdShade.MaterialBindingAPI(
                mesh.GetPrim()
            ).ComputeBoundMaterial()[0]
            assert material.GetPrim() == original.GetPrim()
            assert mesh.ComputeVisibility() == UsdGeom.Tokens.inherited
            shells.append(face_data(mesh))
        # Compare complete triangle records including hard edges and UV seams.
        # Only the flat deck and bottom vertices of the side tank are refitted.
        reference = face_data(source)
        merged = np.concatenate(shells)
        assert len(merged) == len(reference) - 6

        def outside_interface(data):
            z = data[:, :, 2]
            deck = np.all(np.isclose(z, 3.34984), axis=1)
            tank = np.any((data[:, :, 1] > 1.5) & (z > 3.25) & (z < 3.36), axis=1)
            return Counter(face.tobytes() for face in data[~(deck | tank)])

        assert outside_interface(merged) == outside_interface(reference)
        assert not any(
            prim.HasAPI(UsdPhysics.CollisionAPI) for prim in stage.Traverse()
        )
        # The deflector supports and their four caps must stay on the platform.
        ascent_points = shells[0][:, :, :3].reshape(-1, 3)
        assert not np.any(
            (np.abs(ascent_points[:, :2]) > 1.50).all(axis=1)
            & (ascent_points[:, 2] < 4.0)
        )
        up.AddTranslateOp().Set(Gf.Vec3d(0, 0, 4))
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        raised = cache.ComputeWorldBound(up.GetPrim()).ComputeAlignedRange()
        fixed = cache.ComputeWorldBound(down.GetPrim()).ComputeAlignedRange()
        assert raised.GetMin()[2] == pytest.approx(NOZZLE_EXIT_M[2] + 4)
        assert fixed.GetMin()[2] == pytest.approx(-0.006482, abs=1e-5)
        assert fixed.GetMax()[2] < raised.GetMin()[2]
    stage.GetSessionLayer().Clear()
    assert source.ComputeVisibility() == UsdGeom.Tokens.inherited


def test_packaged_launch_joint_and_nozzle_clearance(tmp_path):
    from pxr import Usd, UsdGeom, UsdPhysics

    from analysis.prepare_apollo_lander import prepare_apollo_lander

    output = tmp_path / "apollo_liftoff.usdz"
    prepare_apollo_lander(output)
    stage = Usd.Stage.CreateInMemory()
    model = UsdGeom.Xform.Define(stage, "/World/Lander")
    assert model.GetPrim().GetReferences().AddReference(str(output))
    up = UsdGeom.Xform.Get(stage, "/World/Lander/base/AscentStage")
    down = UsdGeom.Xform.Get(stage, "/World/Lander/base/DescentStage")
    joint = UsdPhysics.FixedJoint.Get(stage, "/World/Lander/base/InterstageJoint")
    assert joint.GetBody0Rel().GetTargets() == [down.GetPath()]
    assert joint.GetBody1Rel().GetTargets() == [up.GetPath()]
    assert joint.GetJointEnabledAttr().Get()
    assert UsdPhysics.RigidBodyAPI(down.GetPrim()).GetKinematicEnabledAttr().Get()
    assert not UsdPhysics.RigidBodyAPI(up.GetPrim()).GetKinematicEnabledAttr().Get()
    assert UsdPhysics.MassAPI(up.GetPrim()).GetMassAttr().Get() == pytest.approx(
        4988.155
    )
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])

    def collision_bounds(part):
        bounds = []
        for prim in Usd.PrimRange(part.GetPrim()):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                bounds.append((np.array(box.GetMin()), np.array(box.GetMax())))
        assert bounds
        return bounds

    lower = collision_bounds(down)
    upper = collision_bounds(up)
    for low, high in upper:
        for bottom, top in lower:
            clearance = np.maximum(low - top, bottom - high)
            assert clearance.max() > 0.10
    assert min(low[2] for low, _ in upper) == pytest.approx(NOZZLE_EXIT_M[2])


def test_liftoff_seeking_keeps_world_labels_and_platform_aligned():
    from pxr import Gf, Usd, UsdGeom

    from srb.cli.commands.agent_snapshot_apollo import ApolloLiftoff

    stage = Usd.Stage.CreateInMemory()
    placement = UsdGeom.Xform.Define(stage, "/Station")
    origin = Gf.Vec3d(3, -7, 0.25)
    tilt = Gf.Rotation(Gf.Vec3d(1, 0, 0), 7.5).GetQuat()
    placement.AddTranslateOp().Set(origin)
    placement.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(tilt)
    model = UsdGeom.Xform.Define(stage, "/Station/Model")
    assert model.GetPrim().GetReferences().AddReference(str(ASSET))
    flight = ApolloLiftoff(
        stage,
        {
            "prim_path": "/Station",
            "orientation_world_wxyz": [tilt.GetReal(), *tilt.GetImaginary()],
            "position_world_m": list(origin),
        },
        liftoff_s=1.5,
        duration_s=3.0,
        seed=49,
        dust_strength=0,
        ground_height=lambda x, y: 0.0,
        aspect=16 / 9,
    )

    def world(path):
        prim = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        return np.array(prim.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T

    platform = world(flight.metadata["descent_prim"])
    # Jump directly into powered flight, replay the lock, then seek again.
    saved = flight.update(4.25)
    for t in (0.0, 1.5, 3.0, 4.25):
        state = flight.update(t)
        ascent = world(flight.metadata["ascent_prim"])
        np.testing.assert_allclose(ascent, state["T_world_ascent"], atol=1e-10)
        np.testing.assert_allclose(world(flight.metadata["descent_prim"]), platform)
        np.testing.assert_allclose(
            (ascent @ [*NOZZLE_EXIT_M, 1])[:3], state["nozzle_world_m"]
        )
        if t <= 1.5:
            np.testing.assert_allclose(ascent, platform, atol=1e-10)
        else:
            assert ascent[2, 3] > platform[2, 3]
    assert state == saved
