"""Place the visual Apollo lunar module beside the fixed dataset camera."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from math import atan2, degrees, hypot, radians, tan
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pxr import Usd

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


class ApolloLiftoff:
    """Replay an independently integrated ascent in a frozen dog-pose scene."""

    def __init__(
        self,
        stage: Usd.Stage,
        station: dict,
        *,
        liftoff_s: float,
        duration_s: float,
        seed: int,
        dust_strength: float,
        ground_height: Callable[[float, float], float],
        aspect: float,
    ) -> None:
        from pxr import Gf, Usd, UsdGeom, UsdLux

        from srb.cli.commands.agent_snapshot_apollo_asset import (
            NOZZLE_EXIT_M,
            build_stages,
        )
        from srb.cli.commands.agent_snapshot_apollo_dust import ApolloDust
        from srb.cli.commands.agent_snapshot_apollo_physics import simulate_ascent

        self._stage = stage
        self._liftoff_s = liftoff_s
        self._origin = Gf.Vec3d(*station["position_world_m"])
        self._exit = Gf.Vec3d(*NOZZLE_EXIT_M)
        self._trajectory = simulate_ascent(
            tuple(station["orientation_world_wxyz"]), duration_s
        )
        self._com = Gf.Vec3d(*self._trajectory.metadata["center_of_mass_body_m"])
        path = station["prim_path"]
        self.camera_path = path + "/LaunchCamera"
        # A fixed tripod with pan and tilt. Keep the original station and the
        # dog's calibrated pose independent of the tracking camera.
        x, y = self._origin[0] + 11.0, self._origin[1] + 7.5
        self._eye = Gf.Vec3d(x, y, ground_height(x, y) + 2.1)
        hfov_deg = 72.0
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            ascent, descent = build_stages(stage, stage.GetPrimAtPath(path + "/Model"))
            self._world_to_parent = ascent.ComputeParentToWorldTransform(
                Usd.TimeCode.Default()
            ).GetInverse()
            self._ascent_op = ascent.AddTransformOp()
            # Approximate light scattered at the exhaust exit. The jet itself
            # remains optically thin. The bell and deck occlude the source.
            glow = UsdLux.SphereLight.Define(
                stage, ascent.GetPath().AppendChild("NozzleLight")
            )
            glow.AddTranslateOp().Set(self._exit - Gf.Vec3d(0, 0, 0.06))
            glow.CreateRadiusAttr(0.08)
            glow.CreateNormalizeAttr(True)
            glow.CreateColorAttr(Gf.Vec3f(1.0, 0.69, 0.44))
            self._light = glow.CreateIntensityAttr(0.0)
            camera = UsdGeom.Camera.Define(stage, self.camera_path)
            camera.SetResetXformStack(True)
            camera.CreateFocalLengthAttr(18.0 / tan(radians(hfov_deg) / 2))
            camera.CreateHorizontalApertureAttr(36.0)
            camera.CreateVerticalApertureAttr(36.0 / aspect)
            camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1_000_000.0))
            self._camera_op = camera.AddTransformOp()
        self._dust = ApolloDust(
            stage,
            path,
            tuple(self._origin),
            ground_height,
            seed,
            dust_strength,
            engine_at=self._engine_at,
            duration_s=duration_s,
        )
        self.metadata = {
            "liftoff_s": liftoff_s,
            "ascent_prim": str(ascent.GetPath()),
            "descent_prim": str(descent.GetPath()),
            "nozzle_exit_body_m": list(NOZZLE_EXIT_M),
            "dynamics": self._trajectory.metadata,
            "effects": {
                "model": "parametric_plume_ballistic_ejecta",
                "strength": dust_strength,
                "seed": seed,
            },
            "camera": {
                "eye_world_m": list(self._eye),
                "horizontal_fov_deg": hfov_deg,
                "tracking": "ascent_stage",
            },
        }

    def _world_pose(self, state: dict):
        from pxr import Gf

        rotation = Gf.Quatd(*state["orientation_world_wxyz"])
        position = self._origin + Gf.Vec3d(*state["displacement_world_m"])
        return Gf.Matrix4d(1).SetRotate(rotation).SetTranslateOnly(position)

    def _engine_at(self, elapsed_s: float) -> tuple[tuple[float, float, float], float]:
        state = self._trajectory.sample(elapsed_s)
        return tuple(self._world_pose(state).Transform(self._exit)), state["thrust_n"]

    def update(self, time_s: float) -> dict:
        """Apply one global sample, including the pre-roll of a GPU shard."""
        from pxr import Gf, Usd

        elapsed = time_s - self._liftoff_s
        state = self._trajectory.sample(elapsed)
        world = self._world_pose(state)
        nozzle = world.Transform(self._exit)
        center = world.Transform(self._com)
        # Keep both stages in the frame through separation, then follow the cabin.
        target = center - Gf.Vec3d(0, 0, 0.95)
        view = Gf.Matrix4d().SetLookAt(self._eye, target, Gf.Vec3d(0, 0, 1))
        with Usd.EditContext(self._stage, self._stage.GetSessionLayer()):
            self._ascent_op.Set(world * self._world_to_parent)
            self._light.Set(60.0 if state["thrust_n"] > 0 else 0.0)
            self._camera_op.Set(view.GetInverse())
            effects = self._dust.update(elapsed, tuple(nozzle), state["thrust_n"])
        state.update(
            time_s=time_s,
            T_world_ascent=[list(row) for row in world.GetTranspose()],
            position_world_m=list(world.ExtractTranslation()),
            com_world_m=list(center),
            nozzle_world_m=list(nozzle),
            effects=effects,
        )
        return state
