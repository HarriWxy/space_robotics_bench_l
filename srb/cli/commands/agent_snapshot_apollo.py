"""Place the visual Apollo lunar module beside the fixed dataset camera."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from math import atan2, degrees, hypot

# Bottom centres of the footpads in apollo.usdz, in its native Z-up metres.
_PAD_RADIUS_M = 4.010585
_PAD_Z_M = -0.006482
_PAD_OFFSET_M = -0.00614
_PAD_XY = (
    (_PAD_RADIUS_M, _PAD_OFFSET_M),
    (-_PAD_RADIUS_M, _PAD_OFFSET_M),
    (_PAD_OFFSET_M, _PAD_RADIUS_M),
    (_PAD_OFFSET_M, -_PAD_RADIUS_M),
)


@contextmanager
def apollo_camera_station(
    terrain_path: str,
    camera_eye: Sequence[float],
    camera_lookat: Sequence[float],
    offset_m: float = 3.9,
) -> Iterator[dict]:
    """Ground the lander just behind the existing optical centre for one sequence."""
    import omni.usd
    from pxr import Gf, Usd, UsdGeom

    from srb.cli.commands.agent_snapshot_dataset import _terrain_height
    from srb.utils.path import SRB_ASSETS_DIR_SRB_ROBOT

    asset = SRB_ASSETS_DIR_SRB_ROBOT / "lander" / "apollo.usdz"
    if not asset.is_file():
        raise FileNotFoundError(f"Apollo lunar module asset is missing: {asset}")

    dx, dy = camera_eye[0] - camera_lookat[0], camera_eye[1] - camera_lookat[1]
    length = hypot(dx, dy)
    if length == 0.0:
        raise ValueError("The fixed camera needs a horizontal viewing direction.")
    # With the legs diagonal to the viewing axis the mesh extends 3.37 m
    # forward. A 3.9 m offset puts both front pads behind the camera station.
    x = camera_eye[0] + offset_m * dx / length
    y = camera_eye[1] + offset_m * dy / length
    up = Gf.Vec3d(0, 0, 1)
    yaw = Gf.Rotation(up, degrees(atan2(dy, dx)) - 45.0)
    pads = [Gf.Vec3d(px, py, _PAD_Z_M) for px, py in _PAD_XY]
    level_pads = [yaw.TransformDir(pad) for pad in pads]
    heights = [_terrain_height(terrain_path, x + p[0], y + p[1]) for p in level_pads]
    # Opposite pads measure each of the two perpendicular slope components.
    normal = Gf.Vec3d(
        (heights[1] - heights[0]) / (2 * _PAD_RADIUS_M),
        (heights[3] - heights[2]) / (2 * _PAD_RADIUS_M),
        1.0,
    )
    tilt = Gf.Rotation(up, yaw.TransformDir(normal).GetNormalized())
    orientation = tilt.GetQuat() * yaw.GetQuat()
    rotated_pads = [Gf.Rotation(orientation).TransformDir(pad) for pad in pads]
    heights = [_terrain_height(terrain_path, x + p[0], y + p[1]) for p in rotated_pads]
    # Seat every foot on or slightly into uneven ground.
    z = min(height - pad[2] for height, pad in zip(heights, rotated_pads, strict=True))
    origin = Gf.Vec3d(x, y, z)

    stage = omni.usd.get_context().get_stage()
    path = "/World/DatasetApolloLander"
    if stage.GetPrimAtPath(path):
        raise RuntimeError(
            f"Cannot place the Apollo lander at occupied USD path {path}"
        )
    layer = stage.GetSessionLayer()
    try:
        with Usd.EditContext(stage, layer):
            lander = UsdGeom.Xform.Define(stage, path)
            lander.AddTranslateOp().Set(origin)
            lander.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(orientation)
            model = UsdGeom.Xform.Define(stage, path + "/Model").GetPrim()
            if not model.GetReferences().AddReference(str(asset)):
                raise RuntimeError(f"Could not reference Apollo lunar module: {asset}")
            mesh = UsdGeom.Mesh.Get(
                stage, model.GetPath().AppendPath("base/apollo_lander")
            )
            if not mesh:
                raise RuntimeError(f"Missing Apollo lander mesh in {asset}")
            bounds = UsdGeom.Boundable.ComputeExtentFromPlugins(
                mesh,
                Usd.TimeCode.Default(),
                UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()),
            )
        yield {
            "asset": "robot/lander/apollo.usdz",
            "prim_path": path,
            "collision": False,
            "position_world_m": list(origin),
            "orientation_world_wxyz": [
                orientation.GetReal(),
                *orientation.GetImaginary(),
            ],
            "fixed_camera_eye_world_m": list(camera_eye),
            "mesh_bounds_world_m": [list(point) for point in bounds],
            "footpad_centers_world_m": [list(origin + pad) for pad in rotated_pads],
            "footpad_terrain_z_m": heights,
        }
    finally:
        with Usd.EditContext(stage, layer):
            stage.RemovePrim(path)
