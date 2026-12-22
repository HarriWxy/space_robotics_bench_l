"""Check sampled Apollo ejecta against their world-space and time contracts."""

from math import hypot

import numpy as np
import pytest

from srb.cli.commands.agent_snapshot_apollo_dust import ApolloDust
from srb.core.domain import Domain


def _scene(engine, *, duration=8, strength=1, ground=lambda x, y: 2.0, tilt=3.0):
    usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdGeom

    stage = usd.Stage.CreateInMemory()
    parent = UsdGeom.Xform.Define(stage, "/Lander")
    parent.AddTranslateOp().Set((12, 15, 2))
    parent.AddRotateYOp().Set(tilt)
    ejecta = ApolloDust(
        stage,
        "/Lander",
        (12, 15, 2),
        ground,
        49,
        strength,
        engine_at=engine,
        duration_s=duration,
    )
    return stage, ejecta


def _visible_points(stage):
    from pxr import Usd, UsdGeom

    result = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        transform = mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        points = np.asarray(mesh.GetPointsAttr().Get())
        assert mesh.ValidateTopology(
            mesh.GetFaceVertexIndicesAttr().Get(),
            mesh.GetFaceVertexCountsAttr().Get(),
            len(points),
        )[0]
        result[prim.GetName()] = (
            points @ np.array(transform)[:3, :3] + np.array(transform)[3, :3]
        )
    return result


def test_ejecta_match_across_shards_and_capture_durations():
    def engine(t):
        return (12, 15, 4.62 + 0.75 * t**2), 15570

    stage, launch = _scene(engine)
    initial = stage.GetRootLayer().ExportToString()
    launch.update(-0.1, *engine(-0.1))
    assert not _visible_points(stage)
    launch.update(0.1, *engine(0.1))
    late = launch.update(4, *engine(4))
    early = launch.update(0.5, *engine(0.5))
    assert early["plume_pressure_pa"] > late["plume_pressure_pa"] > 0
    assert early["dust_particles"] and early["foil_fragments"]
    assert stage.GetRootLayer().ExportToString() == initial
    subset, short = _scene(engine, duration=0.5)
    assert short.update(0.5, *engine(0.5)) == early
    direct = _visible_points(subset)
    replay = _visible_points(stage)
    assert len(direct) == len(replay) == 2
    for name, points in direct.items():
        np.testing.assert_array_equal(points, replay[name])
    launch.update(-1, *engine(-1))
    assert not _visible_points(stage)


def test_engine_cutoff_preserves_flight_until_first_terrain_impact():
    def impulse(t):
        return (12, 15, 4.62), 15570 if t == 0 else 0

    stage, launch = _scene(impulse)
    samples = []
    for t in (0, 0.05, 0.1):
        launch.update(t, *impulse(t))
        samples.append(_visible_points(stage)["Regolith"])
    relative = samples[0] - (12, 15, 2)
    assert np.all(np.linalg.norm(relative[:, :2], axis=1) > 2.5)
    assert np.all((relative[:, 2] > 0) & (relative[:, 2] < 0.06))
    velocity = samples[2] - samples[0]
    assert np.all(np.sum(velocity[:, :2] * relative[:, :2], axis=1) > 0)
    acceleration = (samples[2] - 2 * samples[1] + samples[0]) / 0.05**2
    np.testing.assert_allclose(
        acceleration[:, 2], -Domain.MOON.gravity_magnitude, atol=3e-4
    )
    assert launch.update(0.9, *impulse(0.9))["dust_particles"] > 0

    def ridge(x, y):
        return 5.0 if 6.9 < hypot(x - 12, y - 15) < 7.1 else 2.0

    _, blocked = _scene(impulse, ground=ridge)
    assert blocked.update(0.9, *impulse(0.9))["dust_particles"] == 0
    launch.update(8, *impulse(8))
    assert not _visible_points(stage)


def test_off_axis_engine_advects_near_side_faster_and_rim_follows_tilt():
    def pulse(t):
        return (13.5, 15.0, 4.62), 15570 if t == 0 else 0

    stage, launch = _scene(pulse, tilt=8)
    launch.update(0, *pulse(0))
    points = _visible_points(stage)
    # Transform back to the deck frame. The strips should straddle its
    # insulated upper edge even on the inclined lander.
    rim = points["Insulation"] - (12, 15, 2)
    angle = np.deg2rad(8)
    heights = rim[:, 0] * np.sin(angle) + rim[:, 2] * np.cos(angle)
    assert heights.min() > 2.98 and heights.max() < 3.36
    start = points["Regolith"]
    launch.update(0.05, *pulse(0.05))
    speed = np.linalg.norm(_visible_points(stage)["Regolith"] - start, axis=1)
    near = start[:, 0] > 14
    far = start[:, 0] < 10
    assert speed[near].mean() > 1.3 * speed[far].mean()


def test_disabled_ejecta_skip_surface_queries():
    def unexpected(*args):
        pytest.fail("Disabled ejecta sampled the flight or terrain")

    stage, disabled = _scene(unexpected, strength=0, ground=unexpected)
    sample = disabled.update(0.1, (12, 15, 4.62), 15570)
    assert sample["dust_particles"] == sample["foil_fragments"] == 0
    assert not _visible_points(stage)
