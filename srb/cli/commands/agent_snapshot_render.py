"""Replicator render products and frame export for SRB snapshot cameras."""

from __future__ import annotations

from contextlib import contextmanager
from math import ceil, radians, tan
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from pxr import Usd

    from srb._typing import AnyEnv
    from srb.cli.commands.agent_snapshot_calibration import SnapshotCalibration
    from srb.cli.commands.agent_snapshot_reprojection import SnapshotReprojection


DOG_HORIZONTAL_FOV_DEG = 90.0


def snapshot_history_frames(warmup: int) -> int:
    """Number of preceding trajectory frames to replay for 96 RTX updates."""
    return ceil(96 / max(1, warmup))


@contextmanager
def dog_front_camera(
    task: AnyEnv,
    stage: Usd.Stage,
    aspect: float,
    *,
    pitch_deg: float = 0.0,
    horizontal_fov_deg: float = DOG_HORIZONTAL_FOV_DEG,
):
    """Mount a pinhole camera at the asset's front optical center."""
    import omni.usd
    from pxr import Gf, UsdGeom

    from srb.cli.commands.agent_snapshot_mount import resolve_snapshot_mount

    path, transform = resolve_snapshot_mount(task, stage, "cam_front")
    if pitch_deg:
        # In the USD camera frame +X is right, +Y is up, and -Z looks forward.
        tilt = Gf.Matrix4d(1.0).SetRotate(
            Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), pitch_deg)
        )
        transform = tilt * transform
    path = omni.usd.get_stage_next_free_path(stage, path, False)
    camera = UsdGeom.Camera.Define(stage, path)
    try:
        camera.CreateFocalLengthAttr(18.0 / tan(radians(horizontal_fov_deg) / 2))
        camera.CreateHorizontalApertureAttr(36.0)
        camera.CreateVerticalApertureAttr(36.0 / aspect)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1_000_000.0))
        camera.AddTransformOp().Set(transform)
        yield path
    finally:
        stage.RemovePrim(path)


@contextmanager
def snapshot_annotators(sim_app, camera_path: str, resolution, *, camera_params: bool):
    import omni.replicator.core as rep

    from srb.utils import logging
    from srb.utils.isaacsim import update_app_without_physics

    product = rep.create.render_product(camera_path, resolution)
    attached = []
    try:
        for name in ("rgb", "camera_params") if camera_params else ("rgb",):
            annotator = rep.AnnotatorRegistry.get_annotator(name)
            annotator.attach([product])
            attached.append(annotator)
        yield attached[0], attached[1] if camera_params else None
    finally:
        for annotator in attached:
            try:
                annotator.detach([product])
            except Exception as exc:  # noqa: BLE001
                logging.debug("Snapshot annotator detach cleanup failed: %s", exc)
        try:
            # Publish node removals before Hydra destroys the render product.
            update_app_without_physics(sim_app)
        except Exception as exc:  # noqa: BLE001
            logging.debug("Snapshot annotator cleanup update failed: %s", exc)
        finally:
            try:
                product.destroy()
            except Exception as exc:  # noqa: BLE001
                logging.debug("Snapshot render product cleanup failed: %s", exc)


def save_snapshot_view(
    scene,
    output: Path,
    annotators,
    *,
    export_pose: bool,
    export_skeleton: bool = False,
    calibration: SnapshotCalibration | None = None,
    reprojection: SnapshotReprojection | None = None,
    resize: tuple[int, int] | None = None,
) -> None:
    """Read one frozen render and its optical parameters without advancing Kit."""
    import numpy as np
    from PIL import Image

    from srb.cli.commands.agent_snapshot_pose import (
        snapshot_camera_calibration,
        snapshot_pose_json,
    )
    from srb.utils import logging

    rgb_annot, camera_annot = annotators
    frame = rgb_annot.get_data()
    if frame is None or getattr(frame, "size", 0) == 0:
        raise RuntimeError(
            "RGB annotator returned no data — snapshot capture needs "
            "--enable_cameras (camera rendering active)."
        )
    rgb = np.asarray(frame)
    if rgb.ndim == 3 and rgb.shape[-1] >= 3:
        rgb = rgb[..., :3]
    if camera_annot is not None:
        camera_from_world, intrinsics = snapshot_camera_calibration(
            camera_annot.get_data(),
            rgb.shape[:2],
            calibrated_intrinsics=(
                calibration.intrinsics if calibration and reprojection is None else None
            ),
        )
        if reprojection is not None and calibration is not None:
            rgb = reprojection.remap(rgb, intrinsics)
            intrinsics = calibration.intrinsics

    image = Image.fromarray(rgb.astype("uint8", copy=False))
    if resize is not None and image.size != resize:
        # Pinhole K uses the image corner as its origin, so the pixel scale
        # applies to the whole row (including the principal point).
        if camera_annot is not None:
            intrinsics[0, :] *= resize[0] / image.width
            intrinsics[1, :] *= resize[1] / image.height
        image = image.resize(resize, Image.Resampling.LANCZOS)

    distortion = calibration.distortion_coefficients if calibration else None
    pose = None
    skeleton = None
    if export_pose:
        pose = snapshot_pose_json(
            scene,
            output.name,
            (image.height, image.width),
            camera_from_world,
            intrinsics,
            distortion=distortion,
        )
    if export_skeleton:
        from srb.cli.commands.agent_snapshot_skeleton import draw_shousuo_skeleton

        skeleton = draw_shousuo_skeleton(
            image, scene, camera_from_world, intrinsics, distortion=distortion
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    logging.info(f"Saved snapshot ({image.width}x{image.height}) to {output}")
    if pose is not None:
        pose_path = output.with_suffix(".pose.json")
        pose_path.write_text(pose, encoding="utf-8")
        logging.info(f"Saved snapshot pose ground truth to {pose_path}")
    if skeleton is not None:
        skeleton_path = output.with_suffix(".skeleton.png")
        skeleton.save(skeleton_path)
        logging.info(f"Saved snapshot skeleton overlay to {skeleton_path}")
