"""Scatter partially buried, centimetre-scale visual fragments on the rendered terrain."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pxr import UsdGeom


DEFAULT_CHIPS_PER_M2 = 1.0
DEFAULT_BAND_CHIPS_PER_M2 = 64.0
_WIDTH_M = (0.012, 0.055)
_SCAN_IDS = (1, 3, 5, 9, 18)
_SEED = 24


def _chip_sites(
    mesh: UsdGeom.Mesh,
    bounds: tuple[tuple[float, float], tuple[float, float]],
    plain_density: float,
    band_density: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample the actual upper triangles by horizontal area, including their Z."""
    from pxr import UsdGeom

    from srb.cli.commands.agent_snapshot_gravel import (
        GRAVEL_MAX_XY,
        GRAVEL_MIN_XY,
        gravel_band_weight,
    )

    if plain_density == band_density == 0:
        return np.empty((0, 3))
    points = np.asarray(mesh.GetPointsAttr().Get())
    transform = np.asarray(
        UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim())
    )
    points = points @ transform[:3, :3] + transform[3, :3]
    if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
        raise ValueError("Expected the triangulated Apollo terrain for regolith chips.")
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    triangles = points[faces]
    low, high = np.asarray(bounds)
    overlaps = (triangles[:, :, :2].max(axis=1) >= low).all(axis=1) & (
        triangles[:, :, :2].min(axis=1) <= high
    ).all(axis=1)
    triangles = triangles[overlaps]
    a, b, c = triangles.transpose(1, 0, 2)
    ab, ac = b - a, c - a
    area = (ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]) * 0.5
    if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
        area *= -1
    # The DEM has a skirt and a bottom face. Only its upward faces receive chips.
    # Only triangles touching the belt need to generate candidates at the
    # higher rate. Most of the 48 m atlas is uninterrupted dust.
    touches_band = (triangles[:, :, :2].max(axis=1) >= GRAVEL_MIN_XY).all(axis=1) & (
        triangles[:, :, :2].min(axis=1) <= GRAVEL_MAX_XY
    ).all(axis=1)
    ceiling = np.where(touches_band, max(plain_density, band_density), plain_density)
    ids = np.repeat(np.arange(len(a)), rng.poisson(ceiling * np.maximum(area, 0)))
    uv = rng.random((len(ids), 2))
    outside = uv.sum(axis=1) > 1
    uv[outside] = 1 - uv[outside]
    xyz = a[ids] + uv[:, :1] * ab[ids] + uv[:, 1:] * ac[ids]
    inside = ((xyz[:, :2] >= low) & (xyz[:, :2] <= high)).all(axis=1)
    xyz = xyz[inside]
    exposure = gravel_band_weight(xyz[:, 0], xyz[:, 1])
    density = plain_density + (band_density - plain_density) * exposure
    return xyz[rng.random(len(xyz)) * ceiling[ids[inside]] < density]


def add_ground_chips(
    terrain: UsdGeom.Mesh,
    bounds: tuple[tuple[float, float], tuple[float, float]],
    density: float,
    band_density: float | None = None,
) -> dict:
    """Instance dust-covered scan fragments once per capture, at a fixed world scale."""
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt

    from srb.cli.commands.agent_snapshot_rocks import (
        _DUST_BIAS,
        _SCAN_SCALE,
        _rock_texture,
    )
    from srb.utils.path import SRB_ASSETS_DIR_SRB_OBJECT

    if band_density is None:
        band_density = max(DEFAULT_BAND_CHIPS_PER_M2, 4 * density) if density else 0.0
    if not np.isfinite((density, band_density)).all() or min(density, band_density) < 0:
        raise ValueError("Ground chip densities must be finite and nonnegative.")
    rng = np.random.default_rng(_SEED)
    xyz = _chip_sites(terrain, bounds, density, band_density, rng)
    info = {
        "instances": len(xyz),
        "plain_density_per_m2": density,
        "max_band_density_per_m2": band_density,
        "width_range_m": list(_WIDTH_M),
        "seed": _SEED,
        "source": "scaled Apollo rock scans; synthetic placement",
        "collision": False,
    }
    live_stage = terrain.GetPrim().GetStage()
    path = terrain.GetPath().GetParentPath().AppendChild("RegolithChips")
    library = Sdf.Path("/DatasetRegolithChipField")
    layer = live_stage.GetEditTarget().GetLayer()
    if not len(xyz):
        if layer.GetPrimAtPath(path):
            live_stage.RemovePrim(path)
            live_stage.RemovePrim(library)
        return info
    # Keep the static visual scatter inside a native USD instance. PhysX
    # Fabric otherwise tries to synchronize its prototypes as simulation data.
    stage = Usd.Stage.CreateInMemory()
    field_source = UsdGeom.Xform.Define(stage, library)
    instancer = UsdGeom.PointInstancer.Define(stage, library.AppendChild("Fragments"))
    prototypes = []
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    for sample_id in _SCAN_IDS:
        prototype = instancer.GetPath().AppendChild(f"Sample{sample_id}")
        UsdGeom.Xform.Define(stage, prototype)
        shape = UsdGeom.Xform.Define(stage, prototype.AppendChild("Shape"))
        rock = UsdGeom.Xform.Define(
            stage, shape.GetPath().AppendChild("Scan")
        ).GetPrim()
        asset = SRB_ASSETS_DIR_SRB_OBJECT / "rock" / f"apollo_sample{sample_id}.usdz"
        if not rock.GetReferences().AddReference(str(asset)):
            raise RuntimeError(f"Could not reference Apollo chip shape {asset}")
        box = cache.ComputeLocalBound(shape.GetPrim()).ComputeAlignedRange()
        size, middle = box.GetSize(), box.GetMidpoint()
        # Normalize to one metre wide; bury the lower half before instance scaling.
        shape.AddScaleOp().Set(Gf.Vec3f(1.0 / max(size[0], size[1])))
        shape.AddTranslateOp().Set(-middle)
        texture = _rock_texture(rock)
        texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(*_SCAN_SCALE, 1)
        )
        texture.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(*_DUST_BIAS, 0)
        )
        prototypes.append(prototype)
    instancer.CreatePrototypesRel().SetTargets(prototypes)
    count = len(xyz)
    widths = _WIDTH_M[0] + (_WIDTH_M[1] - _WIDTH_M[0]) * rng.random(count) ** 2.5
    scales = np.column_stack((widths, widths, widths * rng.uniform(0.38, 0.82, count)))
    yaw = rng.uniform(0, np.pi, count)  # half angle of rotation about +Z
    rotations = np.zeros((count, 4), dtype=np.float16)
    rotations[:, 2], rotations[:, 3] = np.sin(yaw), np.cos(yaw)
    instancer.CreateProtoIndicesAttr(
        Vt.IntArray.FromNumpy(rng.integers(len(prototypes), size=count, dtype=np.int32))
    )
    instancer.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(xyz.astype(np.float32)))
    instancer.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(scales.astype(np.float32)))
    instancer.CreateOrientationsAttr(Vt.QuathArray.FromNumpy(rotations))
    # Compute prototype bounds while the scans are concrete. Class geometry is
    # deliberately excluded from USD bounding-box queries.
    field_source.GetPrim().SetSpecifier(Sdf.SpecifierClass)
    field = UsdGeom.Xform.Define(stage, path)
    field.SetResetXformStack(True)  # The sampled positions are in world metres.
    field.GetPrim().GetReferences().AddInternalReference(library)
    field.GetPrim().SetInstanceable(True)
    with Sdf.ChangeBlock():
        Sdf.CreatePrimInLayer(layer, path.GetParentPath())
        for target in (library, path):
            if not Sdf.CopySpec(stage.GetRootLayer(), target, layer, target):
                raise RuntimeError(f"Could not publish regolith fragments at {target}")
    return info
