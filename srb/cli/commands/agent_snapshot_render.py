"""Replicator render products and frame export for SRB snapshot cameras."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from functools import partial
from math import ceil, radians, tan
from typing import TYPE_CHECKING, Self

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from PIL.Image import Image
    from pxr import Usd

    from srb._typing import AnyEnv
    from srb.cli.commands.agent_snapshot_calibration import SnapshotCalibration
    from srb.cli.commands.agent_snapshot_panorama import StationPanorama
    from srb.cli.commands.agent_snapshot_reprojection import SnapshotReprojection


DOG_HORIZONTAL_FOV_DEG = 90.0


class SnapshotWriter:
    """Overlap rendering and CPU frame export, limiting in-flight views per GPU."""

    def __init__(self, workers: int) -> None:
        self._limit = workers
        self._pending: set[Future[None]] = set()
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="snapshot-writer")

    def __enter__(self) -> Self:
        return self

    def submit(self, write: Callable[[], None]) -> None:
        if len(self._pending) >= self._limit:
            done, self._pending = wait(self._pending, return_when=FIRST_COMPLETED)
            for job in done:
                job.result()
        self._pending.add(self._pool.submit(write))

    def __exit__(self, exc_type, _exc, _traceback) -> None:
        try:
            if exc_type is None:
                for job in self._pending:
                    job.result()
        finally:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pending.clear()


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
    from pxr import Gf

    from srb.cli.commands.agent_snapshot_mount import resolve_snapshot_mount

    path, transform = resolve_snapshot_mount(task, stage, "cam_front")
    if pitch_deg:
        # In the USD camera frame +X is right, +Y is up, and -Z looks forward.
        tilt = Gf.Matrix4d(1.0).SetRotate(
            Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), pitch_deg)
        )
        transform = tilt * transform
    with _pinhole_camera(stage, path, transform, aspect, horizontal_fov_deg) as camera:
        yield camera


@contextmanager
def _pinhole_camera(stage, path, transform, aspect: float, horizontal_fov_deg: float):
    import omni.usd
    from pxr import Gf, UsdGeom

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
def panorama_cameras(sim_app, stage, panorama: StationPanorama):
    """Keep all three products active for the same Kit updates as the fixed view."""
    from contextlib import ExitStack

    import numpy as np
    from pxr import Gf

    with ExitStack() as stack:
        views = []
        for i, pose in enumerate(panorama.sources):
            # USD uses row vectors, +Y up, -Z forward.
            transform = np.linalg.inv(np.diag([1, -1, -1, 1]) @ pose).T
            path = stack.enter_context(
                _pinhole_camera(
                    stage,
                    f"/World/StationPanorama{i}",
                    Gf.Matrix4d(*transform.ravel().tolist()),
                    panorama.render_aspect,
                    panorama.horizontal_fov_deg,
                )
            )
            views.append(
                stack.enter_context(
                    snapshot_annotators(
                        sim_app, path, panorama.render_size, camera_params=True
                    )
                )
            )
        yield views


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


def _read_rgb(annotator):
    import numpy as np

    frame = annotator.get_data()
    if frame is None or getattr(frame, "size", 0) == 0:
        raise RuntimeError(
            "RGB annotator returned no data — snapshot capture needs "
            "--enable_cameras (camera rendering active)."
        )
    return np.asarray(frame)


def save_station_panorama(
    scene,
    output: Path,
    panorama: StationPanorama,
    views,
    *,
    save_masks: bool,
    apollo_ascent: dict | None,
    writer: SnapshotWriter | None,
) -> None:
    """Sample the frozen renders before Replicator reuses any input buffers."""
    from PIL import Image

    from srb.cli.commands.agent_snapshot_pose import (
        snapshot_camera_calibration,
        snapshot_pose_json,
    )

    frames, calibrations = [], []
    for rgb, camera in views:
        frame = _read_rgb(rgb)
        frames.append(frame)
        calibrations.append(
            snapshot_camera_calibration(camera.get_data(), frame.shape[:2])
        )
    for view, geometry, transform in (
        ("panorama", panorama.metadata, panorama.camera_from_world),
        ("bev", panorama.bev, panorama.bev_from_world),
    ):
        stitched = panorama.stitch(frames, calibrations, view=view)
        path = output.parent / view / output.name
        if save_masks:
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(panorama.valid_mask(view)).save(
                output.parent / geometry["valid_mask"]
            )
        pose = snapshot_pose_json(
            scene,
            path.name,
            stitched.shape[:2],
            transform,
            panorama={**geometry, "valid_mask": "valid.png"},
            apollo_ascent=apollo_ascent,
        )
        write = partial(
            _write_snapshot_files, path, Image.fromarray(stitched), pose, None, None
        )
        if writer is None:
            write()
        else:
            writer.submit(write)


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
    apollo_ascent: dict | None = None,
    writer: SnapshotWriter | None = None,
) -> None:
    """Read one frozen render and its optical parameters without advancing Kit."""
    import numpy as np
    from PIL import Image

    from srb.cli.commands.agent_snapshot_pose import (
        snapshot_camera_calibration,
        snapshot_pose_json,
    )

    rgb_annot, camera_annot = annotators
    source = _read_rgb(rgb_annot)
    rgb = source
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

    # Replicator may reuse a CPU buffer on the next Kit update. Converting a
    # packed RGBA buffer directly also avoids copying its strided RGB slice.
    detach = writer is not None and np.shares_memory(source, rgb)
    if detach and source.ndim == 3 and source.shape[-1] == 4:
        image = Image.fromarray(source.astype("uint8", copy=False)).convert("RGB")
    else:
        image = Image.fromarray(rgb.astype("uint8", copy=False))
        if detach:
            image = image.copy()
    width, height = resize or image.size
    if image.size != (width, height):
        # Pinhole K uses the image corner as its origin, so the pixel scale
        # applies to the whole row (including the principal point).
        if camera_annot is not None:
            intrinsics = intrinsics.copy()
            intrinsics[0, :] *= width / image.width
            intrinsics[1, :] *= height / image.height
        if export_skeleton:
            image = image.resize((width, height), Image.Resampling.LANCZOS)

    distortion = calibration.distortion_coefficients if calibration else None
    pose = None
    skeleton = None
    if export_pose:
        pose = snapshot_pose_json(
            scene,
            output.name,
            (height, width),
            camera_from_world,
            intrinsics,
            distortion=distortion,
            apollo_ascent=apollo_ascent,
        )
    if export_skeleton:
        from srb.cli.commands.agent_snapshot_skeleton import draw_shousuo_skeleton

        skeleton = draw_shousuo_skeleton(
            image, scene, camera_from_world, intrinsics, distortion=distortion
        )

    write = partial(_write_snapshot_files, output, image, pose, skeleton, resize)
    if writer is None:
        write()
    else:
        writer.submit(write)


def _write_snapshot_files(
    output: Path,
    image: Image,
    pose: str | None,
    skeleton: Image | None,
    resize: tuple[int, int] | None,
) -> None:
    from PIL.Image import Resampling

    from srb.utils import logging

    if resize is not None and image.size != resize:
        image = image.resize(resize, Resampling.LANCZOS)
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
