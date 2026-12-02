"""Resolve a configured robot camera mount for snapshot capture."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pxr import Gf, Usd

    from srb._typing import AnyEnv


def resolve_snapshot_mount(
    env: AnyEnv, stage: Usd.Stage, sensor_name: str
) -> tuple[str, Gf.Matrix4d]:
    """Return a camera prim path and its local USD pose for the first robot."""
    import torch
    from isaaclab.sim import find_matching_prim_paths
    from isaaclab.utils.math import convert_camera_frame_orientation_convention
    from pxr import Gf, Sdf

    from srb.core.sensor import CameraCfg
    from srb.utils.failures import InvalidInputError

    camera = env.cfg._robot.sensor_cfgs.get(sensor_name)
    if not isinstance(camera, CameraCfg):
        raise InvalidInputError(f"Robot camera {sensor_name!r} is not configured.")

    root, separator, relative_path = camera.prim_path.removeprefix(
        "{ENV_REGEX_NS}/"
    ).partition("/")
    if not (
        camera.prim_path.startswith("{ENV_REGEX_NS}/")
        and root
        and separator
        and Sdf.Path.IsValidPathString(f"/{relative_path}")
        and Sdf.Path(relative_path).IsPrimPath()
    ):
        raise InvalidInputError(
            f"Robot camera {sensor_name!r} has no robot-relative prim path."
        )

    scene_robot = env.scene["robot"]
    env_prefix = env.scene.env_prim_paths[0] + "/"
    robot_path = next(
        (
            path
            for path in find_matching_prim_paths(scene_robot.cfg.prim_path, stage=stage)
            if path.startswith(env_prefix)
        ),
        None,
    )
    if robot_path is None:
        raise InvalidInputError(
            "Could not find the robot prim in the first environment."
        )

    mount_path = Sdf.Path(robot_path).AppendPath(relative_path).GetParentPath()
    if not stage.GetPrimAtPath(mount_path):
        raise InvalidInputError(
            f"Robot camera {sensor_name!r} mount {mount_path} is missing."
        )

    offset = camera.offset
    x, y, z, w = convert_camera_frame_orientation_convention(
        torch.tensor(offset.rot, dtype=torch.float64, device="cpu"),
        origin=offset.convention,
        target="opengl",
    ).tolist()
    transform = Gf.Matrix4d(1.0)
    transform.SetRotate(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
    transform.SetTranslateOnly(Gf.Vec3d(*offset.pos))
    return mount_path.AppendChild("SnapshotCamera").pathString, transform
