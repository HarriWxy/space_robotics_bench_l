"""Ground truth for the robot root link in an SRB snapshot."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from isaaclab.scene import InteractiveScene


def snapshot_camera_calibration(
    camera_params: Mapping[str, Any],
    image_shape: tuple[int, int],
    *,
    calibrated_intrinsics: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the optical camera extrinsics and the render's intrinsics."""
    height, width = image_shape
    if tuple(camera_params.get("renderProductResolution", ())) != (width, height):
        raise RuntimeError("Camera parameters do not match the snapshot resolution.")

    # Replicator returns row-vector USD matrices. Convert to column-vector
    # matrices and flip camera Y and Z into the optical convention.
    usd_view = np.asarray(camera_params["cameraViewTransform"]).reshape(4, 4).T
    camera_from_world = np.diag([1.0, -1.0, -1.0, 1.0]) @ usd_view
    if calibrated_intrinsics is not None:
        # Replicator's linear projection matrix does not encode the native lens model.
        return camera_from_world, calibrated_intrinsics

    # Convert the perspective projection from NDC to top-left image coordinates.
    projection = np.asarray(camera_params["cameraProjection"]).reshape(4, 4).T
    fx = float(projection[0, 0]) * width / 2
    fy = float(projection[1, 1]) * height / 2
    cx = (1.0 - float(projection[0, 2])) * width / 2
    cy = (1.0 + float(projection[1, 2])) * height / 2
    intrinsics = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    return camera_from_world, intrinsics


def snapshot_pose_json(
    scene: InteractiveScene,
    image_name: str,
    image_shape: tuple[int, int],
    camera_from_world: np.ndarray,
    intrinsics: np.ndarray | None = None,
    *,
    panorama: dict | None = None,
    distortion: tuple[float, float, float, float, float] | None = None,
    apollo_ascent: dict | None = None,
) -> str:
    """Serialize world and optical frame poses for a frozen render."""
    from srb.utils.math import matrix_from_quat

    try:
        root_pose = scene["robot"].data.root_link_pose_w.torch.cpu()
    except (KeyError, AttributeError) as exc:
        raise RuntimeError(
            "--snapshot-pose requires a scene robot with a root-link pose."
        ) from exc

    height, width = image_shape
    world_from_root = np.tile(np.eye(4), (root_pose.shape[0], 1, 1))
    world_from_root[:, :3, :3] = matrix_from_quat(root_pose[:, 3:]).numpy()
    world_from_root[:, :3, 3] = root_pose[:, :3].numpy()
    camera_from_root = camera_from_world @ world_from_root
    robots = [
        {
            "env_id": env_id,
            "position_world_m": pose[:3],
            "quaternion_world_xyzw": pose[3:],
            "T_world_root": world_from_root[env_id].tolist(),
            "T_camera_root": camera_from_root[env_id].tolist(),
        }
        for env_id, pose in enumerate(root_pose.tolist())
    ]

    if panorama is not None:
        if intrinsics is not None or distortion is not None:
            raise ValueError("A panorama cannot use a pinhole camera model.")
        projection = panorama
    elif intrinsics is not None:
        projection = {"K": intrinsics.tolist()}
    else:
        raise ValueError("A perspective snapshot requires camera intrinsics.")
    record = {
        "image": image_name,
        "width": width,
        "height": height,
        "camera_axes": "x right, y down, z forward",
        "image_origin": "top-left corner, first pixel center at (0.5, 0.5)",
        "translation_unit": "m",
        **projection,
        "T_camera_world": camera_from_world.tolist(),
        "robots": robots,
    }
    if apollo_ascent is not None:
        record["apollo_ascent"] = apollo_ascent.copy()
        record["apollo_ascent"]["T_camera_ascent"] = (
            camera_from_world @ np.asarray(apollo_ascent["T_world_ascent"])
        ).tolist()
    if distortion is not None:
        record["image_origin"] = "first pixel center at (0, 0)"
        record["distortion_model"] = "opencv_pinhole"
        record["distortion_coefficients"] = distortion
    return json.dumps(record, indent=2, allow_nan=False) + "\n"
