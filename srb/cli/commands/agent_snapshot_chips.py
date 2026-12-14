"""Scatter partially buried visual fragments on the rendered terrain."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from srb.cli.commands.agent_snapshot_settings import (
    DEFAULT_SCENE,
    ChipSettings,
    GravelSettings,
)

if TYPE_CHECKING:
    from pxr import UsdGeom

    from srb.cli.commands.agent_snapshot_ground_mesh import PatchRefinement


DEFAULT_CHIPS_PER_M2 = 1.0
DEFAULT_BAND_CHIPS_PER_M2 = 64.0
_SCAN_IDS = (1, 3, 5, 9, 18)
_MID_WIDTH_M = (0.10, 0.62)


def _surface_faces(
    mesh: UsdGeom.Mesh,
    low: np.ndarray,
    high: np.ndarray,
    refinement: PatchRefinement | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Find upper-surface candidates without expanding the entire DEM to triangles."""
    from pxr import UsdGeom

    from srb.cli.commands.agent_snapshot_ground_mesh import overlapping_face_ids

    points = np.asarray(mesh.GetPointsAttr().Get())
    transform = np.asarray(
        UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim())
    )
    points = points @ transform[:3, :3] + transform[3, :3]
    if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
        raise ValueError("Expected the triangulated Apollo terrain for regolith chips.")
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    # Preserve the order in which close-up chips are drawn before patch refinement.
    base = refinement.base_faces if refinement is not None else faces
    ids = overlapping_face_ids(points, base, low, high)
    sign = np.sign(np.linalg.det(transform[:3, :3]))
    if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
        sign = -sign
    return points, faces, ids, points[base[ids]], sign


def _sample_area(
    triangles: np.ndarray,
    sign: float,
    ceiling: float | np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw candidates on upward triangles proportional to their projected area."""
    a, b, c = triangles.transpose(1, 0, 2)
    ab, ac = b - a, c - a
    area = (ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]) * (0.5 * sign)
    ids = np.repeat(np.arange(len(a)), rng.poisson(ceiling * np.maximum(area, 0)))
    uv = rng.random((len(ids), 2))
    outside = uv.sum(axis=1) > 1
    uv[outside] = 1 - uv[outside]
    return ids, a[ids] + uv[:, :1] * ab[ids] + uv[:, 1:] * ac[ids]


def _chip_sites(
    mesh: UsdGeom.Mesh,
    bounds: tuple[tuple[float, float], tuple[float, float]],
    plain_density: float,
    band_density: float,
    rng: np.random.Generator,
    chips: ChipSettings = DEFAULT_SCENE.ground.chips,
    gravel: GravelSettings = DEFAULT_SCENE.ground.gravel,
    refinement: PatchRefinement | None = None,
) -> np.ndarray:
    """Sample the actual upper triangles by horizontal area, including their Z."""
    from srb.cli.commands.agent_snapshot_gravel import (
        gravel_band_weight,
        gravel_bounds,
        soil_exposure,
    )

    if plain_density == band_density == 0:
        return np.empty((0, 3))
    low, high = np.asarray(bounds)
    points, faces, overlaps, triangles, sign = _surface_faces(
        mesh, low, high, refinement
    )
    # Only triangles touching the belt need to generate candidates at the
    # higher rate. Most of the 48 m atlas is uninterrupted dust.
    band_min, band_max = gravel_bounds(gravel)
    touches_band = (triangles[:, :, :2].max(axis=1) >= band_min).all(axis=1) & (
        triangles[:, :, :2].min(axis=1) <= band_max
    ).all(axis=1)
    # Cluster the same mean density into exposed patches while leaving quiet
    # pockets of fine dust. Sampling uses the upper bound in each region.
    peak = (1.0 + chips.density_variation) * plain_density
    ceiling = np.where(touches_band, max(peak, band_density), peak)
    ids, xyz = _sample_area(triangles, sign, ceiling, rng)
    inside = ((xyz[:, :2] >= low) & (xyz[:, :2] <= high)).all(axis=1)
    xyz = xyz[inside]
    exposure = gravel_band_weight(xyz[:, 0], xyz[:, 1], gravel)
    cover = soil_exposure(xyz[:, 0], xyz[:, 1], gravel.seed)
    local_density = plain_density * (1.0 + chips.density_variation * (2 * cover - 1.0))
    density = local_density + (band_density - local_density) * exposure
    keep = rng.random(len(xyz)) * ceiling[ids[inside]] < density
    sites = xyz[keep]
    if refinement is not None and len(sites):
        parent = overlaps[ids[inside][keep]]
        _seat_refined_chips(sites, parent, points, faces, refinement.owners)
    return sites


def _seat_refined_chips(
    sites: np.ndarray,
    parent: np.ndarray,
    points: np.ndarray,
    faces: np.ndarray,
    owners: np.ndarray,
) -> None:
    """Project chips in subdivided faces onto their actual child triangles."""
    counts = np.bincount(owners)
    moved = np.flatnonzero(counts[parent] > 1)
    if not len(moved):
        return
    # Match each affected chip to the (usually four) children of its parent.
    starts = np.cumsum(counts) - counts
    repeats = counts[parent[moved]]
    which = np.repeat(moved, repeats)
    offsets = np.arange(len(which)) - np.repeat(np.cumsum(repeats) - repeats, repeats)
    child = np.argsort(owners)[starts[parent[which]] + offsets]
    a, b, c = points[faces[child]].transpose(1, 0, 2)
    ab, ac = b - a, c - a
    xy = sites[which, :2] - a[:, :2]
    det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    u = (xy[:, 0] * ac[:, 1] - xy[:, 1] * ac[:, 0]) / det
    v = (ab[:, 0] * xy[:, 1] - ab[:, 1] * xy[:, 0]) / det
    inside = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
    if len(np.unique(which[inside])) != len(moved):
        raise ValueError("A chip missed its refined terrain triangles.")
    sites[which[inside], 2] = (a[:, 2] + u * ab[:, 2] + v * ac[:, 2])[inside]


def add_ground_chips(
    terrain: UsdGeom.Mesh,
    bounds: tuple[tuple[float, float], tuple[float, float]],
    density: float,
    band_density: float | None = None,
    *,
    chips: ChipSettings = DEFAULT_SCENE.ground.chips,
    gravel: GravelSettings = DEFAULT_SCENE.ground.gravel,
    refinement: PatchRefinement | None = None,
) -> dict:
    """Instance dust-covered scan fragments once per capture, at a fixed world scale."""
    if band_density is None:
        band_density = max(DEFAULT_BAND_CHIPS_PER_M2, 4 * density) if density else 0.0
    if not np.isfinite((density, band_density)).all() or min(density, band_density) < 0:
        raise ValueError("Ground chip densities must be finite and nonnegative.")
    rng = np.random.default_rng(chips.seed)
    xyz = _chip_sites(
        terrain, bounds, density, band_density, rng, chips, gravel, refinement
    )
    widths = (
        chips.width_m[0]
        + (chips.width_m[1] - chips.width_m[0]) * rng.random(len(xyz)) ** 2.5
    )
    _author_fragments(
        terrain, xyz, widths, rng, gravel, "RegolithChips", "/DatasetRegolithChipField"
    )
    return {
        "instances": len(xyz),
        "plain_density_per_m2": density,
        "plain_density_variation": chips.density_variation,
        "max_band_density_per_m2": band_density,
        "width_range_m": list(chips.width_m),
        "seed": chips.seed,
        "source": "scaled Apollo rock scans; synthetic placement",
        "collision": False,
    }


def _midground_sites(
    mesh: UsdGeom.Mesh,
    bounds: tuple[tuple[float, float], tuple[float, float]],
    density: float,
    rng: np.random.Generator,
    seed: int = 17,
) -> np.ndarray:
    """Leave quiet patches of dust between loose groups of larger fragments."""
    from srb.cli.commands.agent_snapshot_gravel import soil_exposure
    from srb.cli.commands.agent_snapshot_ground_mesh import (
        MIDGROUND_RADII_M,
        midground_weight,
    )

    if not density:
        return np.empty((0, 3))
    low, high = np.asarray(bounds)
    centre = (low + high) / 2
    outer = MIDGROUND_RADII_M[1]
    _, _, _, triangles, sign = _surface_faces(mesh, centre - outer, centre + outer)
    _, xyz = _sample_area(triangles, sign, 1.85 * density, rng)
    cover = soil_exposure(0.2 * xyz[:, 0], 0.2 * xyz[:, 1], seed)
    weight = midground_weight(xyz[:, :2], low, high)
    return xyz[rng.random(len(xyz)) * 1.85 < (0.15 + 1.7 * cover) * weight]


def add_midground_rocks(
    terrain: UsdGeom.Mesh,
    bounds: tuple[tuple[float, float], tuple[float, float]],
    density: float,
    *,
    seed: int,
    gravel: GravelSettings,
) -> dict:
    """Seat sparse visual scans on the final displaced surface, independently of near chips."""
    from srb.cli.commands.agent_snapshot_ground_mesh import MIDGROUND_RADII_M

    rng = np.random.default_rng(seed)
    xyz = _midground_sites(terrain, bounds, density, rng, seed)
    small, large = _MID_WIDTH_M
    widths = small + (large - small) * rng.random(len(xyz)) ** 2.7
    if len(xyz):
        from scipy.spatial import cKDTree

        # Normalized scans fit inside a square of the specified width. Reject
        # the later fragment if the two enclosing circles would intersect.
        i, j = (
            cKDTree(xyz[:, :2]).query_pairs(np.sqrt(2) * large, output_type="ndarray").T
        )
        keep = np.ones(len(xyz), dtype=bool)
        distance = np.linalg.norm(xyz[i, :2] - xyz[j, :2], axis=1)
        keep[j[distance < (widths[i] + widths[j]) / np.sqrt(2)]] = False
        xyz, widths = xyz[keep], widths[keep]
    _author_fragments(
        terrain,
        xyz,
        widths,
        rng,
        gravel,
        "MidgroundRocks",
        "/DatasetMidgroundRockField",
    )
    if not density:
        return {}
    return {
        "instances": len(xyz),
        "density_per_m2": density,
        "centre_xy_m": np.mean(bounds, axis=0).tolist(),
        "radii_m": list(MIDGROUND_RADII_M),
        "width_range_m": list(_MID_WIDTH_M),
        "seed": seed,
        "source": "scaled Apollo rock scans; synthetic placement",
        "collision": False,
    }


def _author_fragments(
    terrain: UsdGeom.Mesh,
    xyz: np.ndarray,
    widths: np.ndarray,
    rng: np.random.Generator,
    gravel: GravelSettings,
    field_name: str,
    library_path: str,
) -> None:
    """Publish a static field of scaled Apollo samples in world coordinates."""
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt

    from srb.cli.commands.agent_snapshot_rocks import _rock_texture
    from srb.utils.path import SRB_ASSETS_DIR_SRB_OBJECT

    live_stage = terrain.GetPrim().GetStage()
    path = terrain.GetPath().GetParentPath().AppendChild(field_name)
    library = Sdf.Path(library_path)
    layer = live_stage.GetEditTarget().GetLayer()
    if not len(xyz):
        if layer.GetPrimAtPath(path):
            live_stage.RemovePrim(path)
            live_stage.RemovePrim(library)
        return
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
            Gf.Vec4f(*gravel.scan_scale_rgb, 1)
        )
        texture.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(*gravel.dust_bias_rgb, 0)
        )
        prototypes.append(prototype)
    instancer.CreatePrototypesRel().SetTargets(prototypes)
    count = len(xyz)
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
