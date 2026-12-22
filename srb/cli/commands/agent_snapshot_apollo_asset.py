"""Separate the packaged Apollo lander into independently movable USD stages."""

from __future__ import annotations

from itertools import product
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pxr import Usd, UsdGeom, UsdShade

# Local coordinates in the original Z-up metre asset. The nozzle, interstage
# fittings and shield are approximations fitted to the open underside of the cabin.
NOZZLE_EXIT_M = (0.0, 0.0, 2.62)


def _stage_faces(
    points: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Classify entire connected parts while keeping UV and normal seams intact."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    # Only the connectivity graph welds coincident positions. The output uses
    # original indices so hard edges and different UV islands remain distinct.
    vertices, inverse = np.unique(points.round(5), axis=0, return_inverse=True)
    triangles = inverse.reshape(-1)[faces]
    rows = triangles.ravel()
    cols = triangles[:, (1, 2, 0)].ravel()
    edges = coo_matrix(
        (np.ones(rows.size, dtype=bool), (rows, cols)),
        shape=(len(vertices), len(vertices)),
    )
    count, labels = connected_components(edges, directed=False)
    top = np.full(count, -np.inf)
    bottom = np.full(count, np.inf)
    np.maximum.at(top, labels, vertices[:, 2])
    np.minimum.at(bottom, labels, vertices[:, 2])
    # The cabin panels cross the deck. All reach above the four 3.94 m
    # deflectors. The isolated hatch fitting at 3.52–3.59 m also travels up.
    upper = (top > 4.0) | ((bottom > 3.5) & (top < 3.6))
    ascent = upper[labels[triangles[:, 0]]]
    # Replace only the six triangles spanning the flat octagonal top plate
    # with a recessed heat shield. Retain its raised rim and all other faces.
    deck = np.all(np.abs(points[faces, 2] - 3.34984) < 1e-5, axis=1)
    deck &= np.all(np.linalg.norm(points[faces, :2], axis=2) < 1.99, axis=1)
    if count != 250 or ascent.sum() != 13391 or deck.sum() != 6:
        raise ValueError(
            "Apollo geometry has changed. Check the stage and deck boundaries."
        )
    return ascent, ~(ascent | deck)


def _copy_shell(
    parent: UsdGeom.Xform,
    source: UsdGeom.Mesh,
    points: np.ndarray,
    faces: np.ndarray,
    mask: np.ndarray,
) -> None:
    """Reuse the original face-corner data and the composed material binding."""
    from pxr import UsdGeom, UsdShade, Vt

    mesh = UsdGeom.Mesh.Define(
        parent.GetPrim().GetStage(), parent.GetPath().AppendChild("Shell")
    )
    used, indices = np.unique(faces[mask], return_inverse=True)
    coords = Vt.Vec3fArray.FromNumpy(points[used])
    mesh.CreatePointsAttr(coords)
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(coords))
    mesh.CreateFaceVertexIndicesAttr(
        Vt.IntArray.FromNumpy(indices.ravel().astype(np.int32))
    )
    mesh.CreateFaceVertexCountsAttr(
        Vt.IntArray.FromNumpy(np.full(mask.sum(), 3, dtype=np.int32))
    )
    mesh.CreateSubdivisionSchemeAttr(source.GetSubdivisionSchemeAttr().Get())
    mesh.CreateDoubleSidedAttr(source.GetDoubleSidedAttr().Get())
    normals = np.asarray(source.GetNormalsAttr().Get()).reshape(-1, 3, 3)
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals[mask].reshape(-1, 3)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    uv = UsdGeom.PrimvarsAPI(source).GetPrimvar("st")
    st = np.asarray(uv.ComputeFlattened()).reshape(-1, 3, 2)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", uv.GetTypeName(), UsdGeom.Tokens.faceVarying
    ).Set(Vt.Vec2fArray.FromNumpy(st[mask].reshape(-1, 2)))
    material, _ = UsdShade.MaterialBindingAPI(source.GetPrim()).ComputeBoundMaterial()
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def _metal(
    parent: Usd.Prim, name: str, color: tuple[float, float, float]
) -> UsdShade.Material:
    from pxr import Sdf, UsdShade

    path = parent.GetPath().AppendChild(name)
    stage = parent.GetStage()
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path.AppendChild("Surface"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.68)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.44)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _loft(
    parent: UsdGeom.Xform,
    name: str,
    rings: np.ndarray,
    material: UsdShade.Material,
) -> None:
    """Join matching cross sections in order with a strip of quads per ring."""
    from pxr import UsdGeom, UsdShade, Vt

    mesh = UsdGeom.Mesh.Define(
        parent.GetPrim().GetStage(), parent.GetPath().AppendChild(name)
    )
    points = Vt.Vec3fArray.FromNumpy(rings.reshape(-1, 3).astype(np.float32))
    n = rings.shape[1]
    start = np.arange((len(rings) - 1) * n, dtype=np.int32).reshape(-1, n)
    end = np.roll(start, -1, axis=1)
    indices = np.stack((start, end, end + n, start + n), axis=-1)
    mesh.CreatePointsAttr(points)
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
    mesh.CreateFaceVertexCountsAttr(
        Vt.IntArray.FromNumpy(np.full(start.size, 4, dtype=np.int32))
    )
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices.ravel()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def _box(
    parent: UsdGeom.Xform,
    name: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
) -> UsdGeom.Cube:
    from pxr import Gf, UsdGeom

    cube = UsdGeom.Cube.Define(
        parent.GetPrim().GetStage(), parent.GetPath().AppendChild(name)
    )
    cube.CreateSizeAttr(1.0)
    cube.CreateExtentAttr([(-0.5,) * 3, (0.5,) * 3])
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    return cube


def _interstage(model: Usd.Prim, ascent: UsdGeom.Xform, descent: UsdGeom.Xform) -> None:
    from pxr import UsdShade

    graphite = _metal(model, "HeatShield", (0.072, 0.076, 0.082))
    steel = _metal(model, "NozzleAlloy", (0.29, 0.26, 0.22))
    brass = _metal(model, "Fittings", (0.46, 0.26, 0.10))

    # Match the original rim, recess the central body and leave a deeper,
    # narrower well below the engine. The bottom of the well arrests the jet.
    def octagon(x: float, y: float, corner: float, z: float) -> list:
        return [
            (x, y - corner, z),
            (x - corner, y, z),
            (-x + corner, y, z),
            (-x, y - corner, z),
            (-x, -y + corner, z),
            (-x + corner, -y, z),
            (x - corner, -y, z),
            (x, -y + corner, z),
        ]

    deck = np.array(
        [
            octagon(1.83560, 1.83560, 1.07527, 3.34984),
            octagon(1.00, 1.67, 0.11, 3.22),
            octagon(1.00, 1.67, 0.11, 2.91),
            octagon(0.54, 0.54, 0.315, 2.91),
            octagon(0.52, 0.52, 0.305, 2.39),
        ]
    )
    _loft(descent, "Recess", deck, graphite)
    plate = _box(descent, "Deflector", (0.0, 0.0, 2.36), (1.06, 1.06, 0.06))
    UsdShade.MaterialBindingAPI.Apply(plate.GetPrim()).Bind(steel)
    floor = _box(ascent, "CabinFloor", (0.009, 0.040, 3.04), (1.81, 3.14, 0.044))
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(graphite)

    # Hollow flared bell with an annular lip and a thicker mounting collar.
    profile = [
        (0.10, 3.02),
        (0.15, 2.94),
        (0.26, 2.81),
        (0.33, 2.70),
        (0.36, NOZZLE_EXIT_M[2]),
        (0.38, NOZZLE_EXIT_M[2]),
        (0.38, 2.65),
        (0.365, 2.65),
        (0.345, 2.71),
        (0.275, 2.82),
        (0.17, 2.95),
        (0.22, 2.95),
        (0.22, 3.02),
    ]
    angle = np.arange(64) * (2 * np.pi / 64)
    rings = np.array(
        [
            np.column_stack(
                (r * np.cos(angle), r * np.sin(angle), np.full_like(angle, z))
            )
            for r, z in profile
        ]
    )
    _loft(ascent, "AscentNozzle", rings, steel)
    for i, (x, y) in enumerate(product((-0.76, 0.76), (-1.32, 1.32))):
        pad = _box(descent, f"Socket{i}", (x, y, 2.94), (0.23, 0.23, 0.06))
        lug = _box(ascent, f"Lug{i}", (x, y, 2.994), (0.15, 0.15, 0.048))
        UsdShade.MaterialBindingAPI.Apply(pad.GetPrim()).Bind(steel)
        UsdShade.MaterialBindingAPI.Apply(lug.GetPrim()).Bind(brass)


def build_stages(
    stage: Usd.Stage, model_prim: Usd.Prim
) -> tuple[UsdGeom.Xform, UsdGeom.Xform]:
    """Split a referenced Apollo in the current edit layer and return ascent, descent."""
    from pxr import UsdGeom

    base = model_prim.GetPath().AppendChild("base")
    source = UsdGeom.Mesh.Get(stage, base.AppendChild("apollo_lander"))
    if (
        not source
        or source.GetNormalsInterpolation() != UsdGeom.Tokens.faceVarying
        or (
            UsdGeom.PrimvarsAPI(source).GetPrimvar("st").GetInterpolation()
            != UsdGeom.Tokens.faceVarying
        )
    ):
        raise ValueError("Expected the Apollo mesh with face-varying normals and UVs.")
    points = np.asarray(source.GetPointsAttr().Get())
    indices = np.asarray(source.GetFaceVertexIndicesAttr().Get())
    if not np.all(np.asarray(source.GetFaceVertexCountsAttr().Get()) == 3):
        raise ValueError("Expected a triangulated Apollo mesh.")
    faces = indices.reshape(-1, 3)
    up, down = _stage_faces(points, faces)
    # The lowest four corners of the +Y tank intersect both the original
    # deck rim and its foil. Raise all seam duplicates to clear the 3.35 m rim.
    tank_bottom = (points[:, 1] > 1.5) & (np.abs(points[:, 2] - 3.2507) < 0.0004)
    points = points.copy()
    points[tank_bottom, 2] += 0.105
    ascent = UsdGeom.Xform.Define(stage, base.AppendChild("AscentStage"))
    descent = UsdGeom.Xform.Define(stage, base.AppendChild("DescentStage"))
    _copy_shell(ascent, source, points, faces, up)
    _copy_shell(descent, source, points, faces, down)
    _interstage(model_prim, ascent, descent)
    source.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    return ascent, descent


def add_collision_proxies(
    stage: Usd.Stage, ascent: UsdGeom.Xform, descent: UsdGeom.Xform
) -> None:
    """Fit compound colliders to the launch interface in a separate physics stage."""
    from pxr import UsdGeom, UsdPhysics

    if any(part.GetPrim().GetStage() != stage for part in (ascent, descent)):
        raise ValueError("Both Apollo bodies must belong to the physics stage.")
    # Leave a 0.12 m clearance at the cabin and 0.20 m under the engine.
    # A single convex hull around the descent stage would fill the nozzle well.
    shapes = [
        _box(ascent, "Cabin", (0.0, 0.0, 4.64), (1.8, 3.0, 3.16)),
        _box(ascent, "Forward", (1.40, 0.0, 4.80), (1.0, 2.5, 2.7)),
        _box(ascent, "Aft", (-1.35, 0.0, 5.1), (0.9, 3.0, 2.2)),
        _box(ascent, "Bell", (0.0, 0.0, 2.84), (0.76, 0.76, 0.44)),
        _box(descent, "Base", (0.0, 0.0, 1.86), (3.84, 3.84, 1.12)),
    ]
    for name, sign in (("Left", -1), ("Right", 1)):
        shapes.append(_box(descent, name, (0.0, sign * 1.24, 2.68), (3.84, 1.36, 0.52)))
        shapes.append(
            _box(descent, name + "Wall", (sign * 1.24, 0.0, 2.68), (1.36, 1.12, 0.52))
        )
    for shape in shapes:
        shape.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
