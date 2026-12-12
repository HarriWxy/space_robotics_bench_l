"""Render the Apollo 17 scene with the selected dog and a lander in one view."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from isaacsim.simulation_app import SimulationApp
    from pxr import UsdGeom

    from srb._typing import AnyEnv


def capture_lunar_overview(
    env: AnyEnv,
    sim_app: SimulationApp,
    *,
    output: Path,
    settle_steps: int,
    warmup: int,
    export_skeleton: bool,
    surface_detail: bool = False,
    preview: bool = False,
    writer_threads: int = 0,
) -> None:
    """Capture a wide render from a dedicated virtual camera."""
    import omni.usd
    import torch
    from pxr import Gf, Usd, UsdGeom, UsdLux

    from srb.cli.commands.agent_runtime import _capture_snapshot, _settle_robots
    from srb.cli.commands.agent_snapshot_dataset import (
        _sunlight_setter,
        _terrain_height,
    )
    from srb.cli.commands.agent_snapshot_gait import dog_geometry
    from srb.cli.commands.agent_snapshot_rocks import scatter_overview_rocks
    from srb.utils.path import SRB_ASSETS_DIR_SRB_ROBOT

    task = env.unwrapped
    terrain_path = task.cfg.scene.scenery.prim_path
    viewer = task.cfg.viewer
    viewer.origin_type = "world"
    viewer.resolution = (2560, 1440)
    viewer.eye = (0.0, 5.0, _terrain_height(terrain_path, 0.0, 5.0) + 21.0)
    viewer.lookat = (0.0, -4.5, _terrain_height(terrain_path, 0.0, -4.5))

    stage = omni.usd.get_context().get_stage()
    lander = UsdGeom.Xform.Define(stage, "/World/OverviewLander")
    asset = SRB_ASSETS_DIR_SRB_ROBOT / "lander" / "resilience.usdz"
    if not lander.GetPrim().GetReferences().AddReference(str(asset)):
        raise RuntimeError(f"Could not load the overview lander from {asset}.")
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    lowest_z = (
        bounds.ComputeWorldBound(lander.GetPrim()).ComputeAlignedRange().GetMin()[2]
    )
    lander_xy = (7.0, -10.3)
    x, y = lander_xy
    # Fit the lander's four footpads to the local Apollo 17 slope.
    left = _terrain_height(terrain_path, x - 1.5, y)
    right = _terrain_height(terrain_path, x + 1.5, y)
    rear = _terrain_height(terrain_path, x, y - 1.5)
    front = _terrain_height(terrain_path, x, y + 1.5)
    height = (left + right + rear + front) / 4
    normal = Gf.Vec3d((left - right) / 3, (rear - front) / 3, 1.0)
    lander.AddTranslateOp().Set(Gf.Vec3d(x, y, height - lowest_z))
    lander.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), normal.GetNormalized()).GetQuat()
    )
    _style_lander_roof(lander)

    robot = task.scene["robot"]
    drop_height = dog_geometry(robot.cfg.spawn.usd_path).drop_height
    pose = robot.data.default_root_state.torch[:, :7].clone()
    x, y = robot.data.root_link_pose_w.torch[0, :2].tolist()
    pose[0, :3] = pose.new_tensor(
        [x, y, _terrain_height(terrain_path, x, y) + drop_height]
    )
    joints = robot.data.default_joint_pos.torch.clone()
    robot.reset()
    robot.write_root_pose_to_sim_index(root_pose=pose)
    robot.write_root_velocity_to_sim_index(root_velocity=pose.new_zeros((1, 6)))
    robot.write_joint_state_to_sim_index(
        position=joints, velocity=torch.zeros_like(joints)
    )
    robot.actuators.target_command.set_position_index(value=joints)
    _settle_robots(env, sim_app, steps=settle_steps)
    if surface_detail:
        robot_x, robot_y = robot.data.root_link_pose_w.torch[0, :2].tolist()
        scatter_overview_rocks(
            stage,
            terrain_path,
            clearings=((*lander_xy, 3.4), (robot_x, robot_y, 1.6)),
        )

    _sunlight_setter(env)(0.0, 34.0, 1550.0)
    sun = UsdLux.DistantLight.Get(stage, task.cfg.scene.sunlight.prim_path)
    sun.CreateAngleAttr(0.53)
    sun.CreateEnableColorTemperatureAttr(False)
    # An overhead fill keeps the cast shadow legible without making it longer.
    fill = UsdLux.DistantLight.Define(stage, "/World/OverviewFill")
    fill.CreateIntensityAttr(120.0)
    fill.CreateAngleAttr(25.0)

    _capture_snapshot(
        env,
        sim_app,
        str(output / "overview.png"),
        focal_length=24.0,
        warmup=warmup,
        export_pose=True,
        export_skeleton=export_skeleton,
        preview=preview,
        writer_threads=writer_threads,
    )


def _style_lander_roof(lander: UsdGeom.Xform) -> None:
    """Give the presentation lander a light thermal cover over its roof."""
    from itertools import accumulate, pairwise

    from pxr import Gf, Sdf, UsdGeom, UsdShade

    stage = lander.GetPrim().GetStage()
    path = lander.GetPath()
    mesh = UsdGeom.Mesh.Get(stage, path.AppendPath("base/base"))
    points = mesh.GetPointsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    ends = list(accumulate(mesh.GetFaceVertexCountsAttr().Get(), initial=0))
    # Resilience's isolated cap starts at z=3.03 m in the asset's local frame.
    faces = [
        face
        for face, (start, end) in enumerate(pairwise(ends))
        if all(points[vertex][2] > 3.0 for vertex in indices[start:end])
    ]
    roof = UsdShade.Material.Define(stage, path.AppendChild("OverviewRoof"))
    shader = UsdShade.Shader.Define(stage, roof.GetPath().AppendChild("Surface"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.75, 0.75, 0.75)
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.65)
    output = shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    roof.CreateSurfaceOutput().ConnectToSource(output)
    subset = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).CreateMaterialBindSubset(
        "overview_roof_faces", faces
    )
    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(roof)
