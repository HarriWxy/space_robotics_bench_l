"""Displace the rendered and collidable Apollo DEM with local regolith relief."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pxr import UsdGeom


MIDGROUND_RADII_M = (25.0, 100.0)
MIDGROUND_SPACING_M = 0.25


def midground_weight(xy: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Feather the annulus around the atlas centre, protecting all four near corners."""
    radius = np.linalg.norm(xy - (low + high) / 2, axis=1)
    outside = np.maximum(low - xy, xy - high).max(axis=1)
    inner, outer = MIDGROUND_RADII_M
    t = np.minimum((radius - inner) / 7.0, (outer - radius) / 15.0)
    t = np.clip(np.minimum(t, outside / 6.0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _midground_levels(
    faces: np.ndarray,
    up: np.ndarray,
    xy_min: np.ndarray,
    xy_max: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    levels: np.ndarray,
    point_count: int,
) -> np.ndarray:
    """Schedule extra splits without altering the near triangles used for chip sampling."""
    centre = (low + high) / 2
    outer = MIDGROUND_RADII_M[1]
    # Keep a one-ring buffer. Splitting even an adjacent edge can change which
    # triangles touch the near rectangle and reshuffle the original scatter.
    near = up & (xy_min <= high).all(axis=1) & (xy_max >= low).all(axis=1)
    protected = np.zeros(point_count, dtype=bool)
    protected[faces[near]] = True
    candidates = np.flatnonzero(
        up
        & ~near
        & (xy_min < centre + outer).all(axis=1)
        & (xy_max > centre - outer).all(axis=1)
    )
    gap = np.maximum(
        np.maximum(xy_min[candidates] - centre, centre - xy_max[candidates]), 0
    )
    selected = candidates[
        (np.linalg.norm(gap, axis=1) < outer)
        & ~protected[faces[candidates]].any(axis=1)
    ]
    width = (xy_max[selected] - xy_min[selected]).max(axis=1)
    levels[selected] = np.maximum(
        0, np.ceil(np.log2(width / MIDGROUND_SPACING_M))
    ).astype(np.int32)
    return selected


@dataclass
class PatchRefinement:
    """Local height residuals and face ancestry for repeatable chip placement."""

    bounds: tuple[np.ndarray, ...]
    delta_m: np.ndarray
    base_faces: np.ndarray | None = None
    owners: np.ndarray | None = None

    def refine(
        self,
        world: np.ndarray,
        faces: np.ndarray,
        active: np.ndarray,
        spacing: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Split coarse triangles touching the measured rectangles and join their neighbours."""
        self.base_faces = faces
        owners = np.arange(len(faces), dtype=np.int32)
        while True:
            xy = world[faces, :2]
            low, high = xy.min(axis=1), xy.max(axis=1)
            selected = np.zeros(len(faces), dtype=bool)
            for west_south, east_north in self.bounds:
                selected |= (low < east_north).all(axis=1) & (high > west_south).all(
                    axis=1
                )
            selected &= active[owners] & ((high - low) > spacing * (1 + 1e-6)).any(
                axis=1
            )
            if not selected.any():
                break
            world, faces, owners = _refine(world, faces, owners, selected)
        self.owners = owners
        return world, faces, owners


def _sample_offsets(
    heights: np.ndarray, xy: np.ndarray, low: np.ndarray, high: np.ndarray
) -> np.ndarray:
    """Bilinear height lookup at world coordinates in a north-up vertex grid."""
    spacing = (high - low) / (np.array(heights.shape[::-1]) - 1)
    col, row = ((xy - low) / spacing).T
    row = heights.shape[0] - 1 - row
    col = np.clip(col, 0, heights.shape[1] - 1)
    row = np.clip(row, 0, heights.shape[0] - 1)
    c = np.minimum(col.astype(np.intp), heights.shape[1] - 2)
    r = np.minimum(row.astype(np.intp), heights.shape[0] - 2)
    dx, dy = col - c, row - r
    return (1 - dy) * ((1 - dx) * heights[r, c] + dx * heights[r, c + 1]) + dy * (
        (1 - dx) * heights[r + 1, c] + dx * heights[r + 1, c + 1]
    )


def overlapping_face_ids(
    points: np.ndarray, faces: np.ndarray, low: np.ndarray, high: np.ndarray
) -> np.ndarray:
    """Cull triangles outside an XY box before expanding a multi-kilometre DEM."""
    x, y = points[:, :2].T
    flags = (x < low[0]).astype(np.uint8)
    flags |= (x > high[0]).astype(np.uint8) << 1
    flags |= (y < low[1]).astype(np.uint8) << 2
    flags |= (y > high[1]).astype(np.uint8) << 3
    # Reject only if all three vertices lie beyond the same side.
    a, b, c = faces.T
    return np.flatnonzero((flags[a] & flags[b] & flags[c]) == 0)


def terrain_ray_distances(
    mesh: UsdGeom.Mesh,
    origins: np.ndarray,
    directions: np.ndarray,
    max_distance: float = 200.0,
) -> np.ndarray:
    """Return nearest upper-surface hits in world metres, or infinity for misses.

    A single origin or direction can be shared by a batch of rays. Directions
    are normalised so max_distance and returned values always use metres.
    """
    from pxr import UsdGeom

    origins, directions = np.broadcast_arrays(
        np.atleast_2d(np.asarray(origins, dtype=np.float64)),
        np.atleast_2d(np.asarray(directions, dtype=np.float64)),
    )
    if origins.ndim != 2 or origins.shape[1] != 3:
        raise ValueError("Expected ray origins and directions with three coordinates.")
    lengths = np.linalg.norm(directions, axis=1, keepdims=True)
    if not np.all(np.isfinite(origins)) or not np.all(
        np.isfinite(lengths) & (lengths > 0)
    ):
        raise ValueError(
            "Terrain rays require finite origins and nonzero finite directions."
        )
    if max_distance < 0 or np.isnan(max_distance):
        raise ValueError("The terrain ray distance limit must be nonnegative.")
    if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
        raise ValueError("Terrain ray queries require the triangulated Apollo DEM.")
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
    world = np.asarray(mesh.GetPointsAttr().Get()) @ matrix[:3, :3] + matrix[3, :3]
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    if len(origins) and np.isfinite(max_distance):
        ends = origins[:, :2] + max_distance * (directions / lengths)[:, :2]
        xy = np.vstack((origins[:, :2], ends))
        pad = 1e-9 * np.ptp(world[:, :2], axis=0)
        faces = faces[
            overlapping_face_ids(world, faces, xy.min(0) - pad, xy.max(0) + pad)
        ]
    a, b, c = world[faces].transpose(1, 0, 2)
    ab, ac = b - a, c - a
    sign = np.sign(np.linalg.det(matrix[:3, :3]))
    if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
        sign = -sign
    up = sign * (ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]) > 0
    a, ab, ac = a[up], ab[up], ac[up]
    result = np.full(len(origins), np.inf)
    for i, (origin, direction) in enumerate(
        zip(origins, directions / lengths, strict=True)
    ):
        # Möller–Trumbore. Keep both sides of each upper-surface triangle.
        p = np.cross(direction, ac)
        det = np.einsum("ij,ij->i", ab, p)
        nonparallel = np.abs(det) > 1e-12
        inv = np.divide(1, det, out=np.zeros_like(det), where=nonparallel)
        offset = origin - a
        u = np.einsum("ij,ij->i", offset, p) * inv
        q = np.cross(offset, ab)
        v = np.einsum("j,ij->i", direction, q) * inv
        t = np.einsum("ij,ij->i", ac, q) * inv
        valid = nonparallel & (u >= -1e-10) & (v >= -1e-10) & (u + v <= 1 + 1e-10)
        valid &= (t >= 0) & (t <= max_distance)
        result[i] = np.min(t[valid], initial=np.inf)
    return result


def _refine(
    points: np.ndarray, faces: np.ndarray, parents: np.ndarray, selected: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split all three edges of selected faces and conform their neighbours."""
    # Undirected edge IDs let adjacent faces share exactly one midpoint.
    other = np.roll(faces, -1, axis=1)
    stride = len(points)
    keys = np.minimum(faces, other).astype(np.int64) * stride + np.maximum(faces, other)
    split_keys = np.unique(keys[selected])
    slots = np.minimum(np.searchsorted(split_keys, keys), len(split_keys) - 1)
    split = split_keys[slots] == keys
    mid = (slots + stride).astype(np.int32)
    new_points = 0.5 * (points[split_keys // stride] + points[split_keys % stride])
    cases = split[:, 0] + 2 * split[:, 1] + 4 * split[:, 2]
    face_groups = [faces[cases == 0]]
    parent_groups = [parents[cases == 0]]
    for case in range(1, 8):
        mask = cases == case
        if not np.any(mask):
            continue
        # Rotate a boundary face to put its split edge(s) in the first slot(s).
        start = {1: 0, 2: 1, 4: 2, 3: 0, 6: 1, 5: 2, 7: 0}[case]
        a, b, c = np.roll(faces[mask], -start, axis=1).T
        ab, bc, ca = np.roll(mid[mask], -start, axis=1).T
        if case in (1, 2, 4):
            children = ((a, ab, c), (ab, b, c))
        elif case == 7:
            children = ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
        else:
            children = ((ab, b, bc), (a, ab, bc), (a, bc, c))
        for triangle in children:
            face_groups.append(np.column_stack(triangle))
            parent_groups.append(parents[mask])
    return (
        np.concatenate((points, new_points)),
        np.concatenate(face_groups),
        np.concatenate(parent_groups),
    )


def _refined_uvs(
    values: np.ndarray,
    source_triangles: np.ndarray,
    base_points: np.ndarray,
    faces: np.ndarray,
    parents: np.ndarray,
) -> np.ndarray:
    """Interpolate each source face's UVs, including seams on skirt faces."""
    uv = values.reshape(-1, 3, 2)
    # Most of the DEM stays untouched. Keep the exact original UVs there and
    # compute a basis only for triangles that were actually subdivided.
    out = uv[parents].astype(np.float32, copy=False)
    split = np.bincount(parents) > 1
    originals = np.flatnonzero(split)
    p, t = source_triangles[originals], uv[originals]
    gradients = np.linalg.pinv(p[:, 1:] - p[:, :1]) @ (t[:, 1:] - t[:, :1])
    children = np.flatnonzero(split[parents])
    for start in range(0, len(children), 32768):
        batch = children[start : start + 32768]
        owner = parents[batch]
        offsets = base_points[faces[batch]] - source_triangles[owner, :1]
        out[batch] = (
            uv[owner, :1] + offsets @ gradients[np.searchsorted(originals, owner)]
        )
    return out.reshape(-1, 2)


def displace_ground_mesh(
    mesh: UsdGeom.Mesh,
    height_grid: np.ndarray,
    bounds: tuple[tuple[float, float], tuple[float, float]],
    *,
    refinement: PatchRefinement | None = None,
    midground_heights: np.ndarray | None = None,
) -> dict:
    """Refine the live DEM and add world-Z offsets in metres.

    Bounds are the southwest and northeast grid endpoints in world XY. Row
    zero faces north. Zero perimeter heights join the original terrain.
    """
    from pxr import Sdf, UsdGeom, UsdPhysics, Vt

    low, high = np.asarray(bounds, dtype=np.float64)
    heights = np.asarray(height_grid)
    if (
        heights.ndim != 2
        or min(heights.shape) < 2
        or not np.isfinite(heights).all()
        or np.any(high <= low)
    ):
        raise ValueError("Expected a finite relief grid with ordered XY bounds.")
    if heights[[0, -1]].any() or heights[:, [0, -1]].any():
        raise ValueError("The terrain relief must reach zero at the patch boundary.")
    spacing = (high - low) / (np.array(heights.shape[::-1]) - 1)

    prim = mesh.GetPrim()
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
    local = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    world = local @ matrix[:3, :3] + matrix[3, :3]
    if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
        raise ValueError("Regolith relief requires the triangulated Apollo DEM.")
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32).reshape(
        -1, 3
    )
    source_triangles = world[faces]
    parents = np.arange(len(faces), dtype=np.int32)
    delta = source_triangles[:, 1:] - source_triangles[:, :1]
    handedness = (
        -1 if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded else 1
    )
    up = (
        handedness
        * np.sign(np.linalg.det(matrix[:3, :3]))
        * (delta[:, 0, 0] * delta[:, 1, 1] - delta[:, 1, 0] * delta[:, 0, 1])
        > 0
    )
    xy = source_triangles[:, :, :2]
    xy_min, xy_max = xy.min(axis=1), xy.max(axis=1)
    active = up & (xy_min < high).all(axis=1) & (xy_max > low).all(axis=1)
    if not active.any():
        raise ValueError("No terrain triangles intersect the regolith relief bounds.")
    levels = np.zeros(len(faces), dtype=np.int32)
    cells = np.max((xy_max[active] - xy_min[active]) / spacing, axis=1)
    levels[active] = np.maximum(0, np.ceil(np.log2(cells))).astype(np.int32)
    if midground_heights is not None:
        centre = (low + high) / 2
        outer = MIDGROUND_RADII_M[1]
        mid_low, mid_high = centre - outer, centre + outer
        selected = _midground_levels(
            faces, up, xy_min, xy_max, low, high, levels, len(world)
        )
        # Carry the synthetic field at the original DEM posts through the
        # same midpoint splits as XYZ. Subtract this piecewise-linear base
        # below so the new residual is exactly zero at every measured post.
        posts = np.unique(faces[selected])
        reference = np.zeros(len(world))
        reference[posts] = _sample_offsets(
            midground_heights, world[posts, :2], mid_low, mid_high
        )
        world = np.column_stack((world, reference))
    del xy_min, xy_max, delta
    for level in range(levels.max()):
        world, faces, parents = _refine(world, faces, parents, levels[parents] > level)
    extra = {}
    if midground_heights is not None:
        reference = world[:, 3]
        world = world[:, :3]
    if refinement is not None:
        local_spacing = (high - low) / (np.array(refinement.delta_m.shape[::-1]) - 1)
        base_count = len(faces)
        world, faces, owners = refinement.refine(
            world, faces, active[parents], local_spacing
        )
        parents = parents[owners]
        extra = {
            "patch_grid_spacing_xy_m": local_spacing.tolist(),
            "patch_refinement_extra_faces": len(faces) - base_count,
        }

    # Keep the original face-varying UV mapping on both the top and the skirt.
    # The capture pipeline authors 'st1' alongside 'st' for the far material.
    uvs = []
    for primvar in UsdGeom.PrimvarsAPI(prim).GetAuthoredPrimvars():
        if primvar.GetInterpolation() == UsdGeom.Tokens.constant:
            continue
        values = np.asarray(primvar.ComputeFlattened())
        if primvar.GetInterpolation() != UsdGeom.Tokens.faceVarying or values.shape != (
            3 * len(source_triangles),
            2,
        ):
            raise ValueError(f"Unexpected Apollo terrain primvar {primvar.GetName()}")
        uvs.append(
            (primvar, _refined_uvs(values, source_triangles, world, faces, parents))
        )

    # Only top vertices receive displacement; skirt and underside vertices can
    # share their horizontal coordinates while lying below the visible surface.
    top = up[parents]
    marked = np.zeros(len(world), dtype=bool)
    marked[faces[top].ravel()] = True
    marked &= ((world[:, :2] >= low) & (world[:, :2] <= high)).all(axis=1)
    xy = world[marked, :2]
    offset = _sample_offsets(heights, xy, low, high)
    if refinement is not None:
        offset += _sample_offsets(refinement.delta_m, xy, low, high)
    world[marked, 2] += offset
    if midground_heights is not None:
        mid_faces = (levels > 0) & ~active
        mid_ids = np.unique(faces[mid_faces[parents]])
        mid_xy = world[mid_ids, :2]
        weight = midground_weight(mid_xy, low, high)
        residual = _sample_offsets(midground_heights, mid_xy, mid_low, mid_high)
        residual -= reference[mid_ids]
        residual *= weight
        world[mid_ids, 2] += residual
        extra["synthetic_midground"] = {
            "centre_xy_m": centre.tolist(),
            "radii_m": list(MIDGROUND_RADII_M),
            "target_spacing_m": MIDGROUND_SPACING_M,
            "displaced_vertices": int(np.count_nonzero(residual)),
            "height_range_m": [
                float(residual.min(initial=0)),
                float(residual.max(initial=0)),
            ],
            "height_rms_m": float(np.sqrt(np.mean(residual**2)))
            if residual.size
            else 0.0,
            "preserves_dem_posts": True,
            "collision": True,
        }
    local = (world - matrix[3, :3]) @ np.linalg.inv(matrix[:3, :3])
    tri = local[faces]
    normals = handedness * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vertex_normals = np.zeros_like(local)
    for column in range(3):
        np.add.at(vertex_normals, faces[top, column], normals[top])
    vertex_normals /= np.maximum(
        np.linalg.norm(vertex_normals, axis=1, keepdims=True), 1e-20
    )
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
    corner_normals = np.repeat(normals[:, None, :], 3, axis=1)
    # The baked distant DEM has flat normals. Blend back to its native face
    # shading at the patch boundary, while the close-up soil shades smoothly.
    smooth = np.clip(
        np.minimum(world[:, :2] - low, high - world[:, :2]).min(axis=1)
        / (4 * spacing.max()),
        0,
        1,
    )
    patch_faces = active[parents]
    if midground_heights is not None:
        smooth[mid_ids] = weight
        # Include transition triangles that share a split edge with the ring.
        patch_faces |= top & (smooth[faces] > 0).any(axis=1)
    corners = faces[patch_faces]
    face_normals = corner_normals[patch_faces]
    blended = face_normals + smooth[corners, None] * (
        vertex_normals[corners] - face_normals
    )
    corner_normals[patch_faces] = blended / np.maximum(
        np.linalg.norm(blended, axis=2, keepdims=True), 1e-20
    )
    points = Vt.Vec3fArray.FromNumpy(local.astype(np.float32))
    with Sdf.ChangeBlock():
        mesh.GetPointsAttr().Set(points)
        mesh.GetFaceVertexCountsAttr().Set(
            Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32))
        )
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel()))
        mesh.CreateExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(points))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        mesh.CreateNormalsAttr().Set(
            Vt.Vec3fArray.FromNumpy(corner_normals.reshape(-1, 3).astype(np.float32))
        )
        for primvar, refined in uvs:
            primvar.Set(Vt.Vec2fArray.FromNumpy(refined))
            if primvar.IsIndexed():
                primvar.BlockIndices()
        # Contact and ray queries must retain the new shallow depressions.
        UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Set(
            UsdPhysics.Tokens.none
        )
    # Query inside a displaced triangle so the old collider cannot pass the
    # readiness check just because both surfaces agree at the patch boundary.
    displaced = np.flatnonzero(marked)[np.argmax(np.abs(offset))]
    probe_face = np.flatnonzero(top & (faces == displaced).any(axis=1))[0]
    return {
        "grid_spacing_xy_m": spacing.tolist(),
        **extra,
        "source_faces": len(source_triangles),
        "refined_faces": len(faces),
        "sampled_vertices": int(marked.sum()),
        "height_range_m": [float(offset.min()), float(offset.max())],
        "height_rms_m": float(np.sqrt(np.mean(offset**2))),
        "collision_approximation": "none",
        "collision_probe_world_m": world[faces[probe_face]].mean(axis=0).tolist(),
    }
