"""Capture calibrated quadruped images with an optional paired Apollo station and dog view."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

_TASK = "srb/locomotion_velocity_tracking"
_CAPTURE_FILE = re.compile(
    r"(?:frame(?:_[0-9]{6,})?|overview)\.(?:png|pose\.json|skeleton\.png)|manifest\.json"
)
_GROUP_DIR = re.compile(r"group_[0-9]{3,}")
_DOG_VIEW_FILE = re.compile(r"frame(?:_[0-9]{6,})?\.(?:png|pose\.json)")


def _parse_args() -> argparse.Namespace:
    from srb.cli._args import (
        _finite_float_arg,
        _nonnegative_int_arg,
        _positive_int_arg,
    )
    from srb.cli.commands.agent_snapshot_calibration import load_snapshot_calibration
    from srb.cli.commands.agent_snapshot_chips import DEFAULT_CHIPS_PER_M2
    from srb.cli.commands.agent_snapshot_render import DOG_HORIZONTAL_FOV_DEG

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot",
        choices=("shousuo_dog", "lysd501"),
        help="Select the dog model. Defaults to the robot in dog/stand.yaml.",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Dataset output directory."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace previous captures in --output after a successful collection.",
    )
    camera = parser.add_mutually_exclusive_group(required=True)
    camera.add_argument(
        "--calibration",
        type=Path,
        help="Camera calibration JSON or MAT file for dataset collection.",
    )
    camera.add_argument(
        "--lunar-overview",
        action="store_true",
        help="Render a wide lunar scene with a lander and the robot.",
    )
    parser.add_argument(
        "--apollo-dog-view",
        action="store_true",
        help="Place an Apollo lander at the fixed camera station and capture synchronized "
        "front-facing dog images. Dynamic groups also produce one MP4 per view.",
    )
    parser.add_argument(
        "--dog-camera-pitch",
        type=_finite_float_arg,
        metavar="DEG",
        help="Tilt only the dog camera for --apollo-dog-view. Positive angles look up "
        "from the asset mount, default 0 degrees.",
    )
    parser.add_argument(
        "--dog-camera-hfov",
        type=_finite_float_arg,
        metavar="DEG",
        help=f"Horizontal field of view of the dog camera for --apollo-dog-view, "
        f"default {DOG_HORIZONTAL_FOV_DEG:g} degrees.",
    )
    parser.add_argument(
        "--distances",
        nargs="+",
        type=_finite_float_arg,
        default=list(range(1, 11)),
        help="Horizontal camera-to-robot distances in meters, from 1 to 10.",
    )
    parser.add_argument(
        "--yaws",
        nargs="+",
        type=_finite_float_arg,
        default=[0, 90, 180, 270],
        help="Robot headings in degrees.",
    )
    parser.add_argument(
        "--settle",
        type=_nonnegative_int_arg,
        default=240,
        help="Physics steps to settle each placement in the static grid.",
    )
    parser.add_argument(
        "--warmup",
        type=_nonnegative_int_arg,
        default=16,
        help="Render passes before saving each frame.",
    )
    parser.add_argument(
        "--render-scale",
        type=_positive_int_arg,
        default=2,
        help="Internal render resolution multiplier. Output uses the calibrated size.",
    )
    surface = parser.add_mutually_exclusive_group()
    surface.add_argument(
        "--no-surface-detail",
        dest="surface_detail",
        action="store_false",
        help="Use the baked Apollo 17 ground textures without additional surface detail.",
    )
    surface.add_argument(
        "--reference-surface",
        action="store_true",
        help="Render gray lunar soil, shallow craters, and scattered Apollo rock samples (overview default).",
    )
    parser.add_argument(
        "--ground-grain-strength",
        type=_finite_float_arg,
        metavar="0..1",
        help="Blend in the fine regolith tone and normals on the calibrated reference "
        "surface (0 for no fine grain, 1 for full strength, default 1).",
    )
    parser.add_argument(
        "--ground-relief-strength",
        type=_finite_float_arg,
        metavar="0..1",
        help="Scale the geometric relief of the calibrated reference soil: "
        "1 uses the full terrain displacement (default), 0 uses the original mesh.",
    )
    parser.add_argument(
        "--ground-chip-density",
        type=_finite_float_arg,
        metavar="PER_M2",
        help=f"Small embedded fragments per square metre on the plain in calibrated "
        f"--reference-surface captures (default {DEFAULT_CHIPS_PER_M2:g}, 0 disables them).",
    )
    parser.add_argument(
        "--measured-ground-patch",
        action="append",
        type=Path,
        metavar="PATCH.npz",
        help="Place a metric soil sample on the calibrated --reference-surface terrain. Repeat for non-overlapping samples.",
    )
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument(
        "--device", default="cuda:0", help="Isaac Lab simulation device."
    )
    devices.add_argument(
        "--parallel-gpus",
        type=_nonnegative_int_arg,
        nargs="+",
        metavar="GPU",
        help="Split dynamic frames across these CUDA GPUs. Each GPU captures all views "
        "for its frames. Supply one GPU to pin both physics and rendering to that card.",
    )
    parser.add_argument(
        "--worker-frame-range", type=int, nargs=2, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--dynamic-frames",
        type=_positive_int_arg,
        help="Capture this many dynamic frames per group.",
    )
    parser.add_argument(
        "--groups",
        type=_positive_int_arg,
        default=1,
        help="Number of dynamic groups. Multiple groups use numbered subdirectories.",
    )
    parser.add_argument(
        "--start-xy",
        nargs=2,
        type=_finite_float_arg,
        metavar=("X", "Y"),
        help="World XY of the robot base in the first frame of each group, in meters.",
    )
    parser.add_argument(
        "--no-skeleton",
        dest="export_skeleton",
        action="store_false",
        help="Save only the RGB images and pose labels.",
    )
    parser.add_argument(
        "--fps", type=_positive_int_arg, default=12, help="Dynamic sequence frame rate."
    )
    parser.add_argument(
        "--motion-speed",
        type=_finite_float_arg,
        metavar="FACTOR",
        help="Scale the dynamic dog's movement and step cadence. Use 0.8 for "
        "20 percent slower motion. The default is 1.0.",
    )
    parser.add_argument(
        "--seed",
        type=_nonnegative_int_arg,
        default=0,
        help="Seed for the first dynamic group. Each following group adds one.",
    )
    args = parser.parse_args()
    if args.parallel_gpus:
        if len(set(args.parallel_gpus)) != len(args.parallel_gpus):
            parser.error("--parallel-gpus requires distinct CUDA device indices")
        if len(args.parallel_gpus) > 1 and (
            args.dynamic_frames is None or len(args.parallel_gpus) > args.dynamic_frames
        ):
            parser.error("--parallel-gpus needs at least one dynamic frame per GPU")
        args.device = f"cuda:{args.parallel_gpus[0]}"
    if args.worker_frame_range is not None:
        start, stop = args.worker_frame_range
        if (
            args.parallel_gpus
            or not args.dynamic_frames
            or not 0 <= start < stop <= args.dynamic_frames
        ):
            parser.error("Invalid parallel worker frame range")
    if any(
        value is not None
        for value in (
            args.ground_grain_strength,
            args.ground_chip_density,
            args.ground_relief_strength,
        )
    ) and not (args.reference_surface and args.calibration):
        parser.error(
            "Ground detail controls require --reference-surface and --calibration"
        )
    if args.ground_relief_strength is None:
        args.ground_relief_strength = 1.0
    elif not 0.0 <= args.ground_relief_strength <= 1.0:
        parser.error("--ground-relief-strength must be between 0 and 1")
    if args.ground_grain_strength is None:
        args.ground_grain_strength = 1.0
    elif not 0.0 <= args.ground_grain_strength <= 1.0:
        parser.error("--ground-grain-strength must be between 0 and 1")
    if args.ground_chip_density is None:
        args.ground_chip_density = DEFAULT_CHIPS_PER_M2
    elif args.ground_chip_density < 0:
        parser.error("--ground-chip-density must be nonnegative")

    args.output = args.output.expanduser().resolve()
    if args.output.exists() and not args.output.is_dir():
        parser.error("--output must point to a directory")
    if args.output.is_dir() and not args.overwrite and any(args.output.iterdir()):
        parser.error("--output must be new or empty unless --overwrite is set")
    if any(not 1.0 <= distance <= 10.0 for distance in args.distances):
        parser.error("--distances must be between 1 and 10 meters")
    if args.lunar_overview and args.dynamic_frames is not None:
        parser.error("--lunar-overview captures a single scene")
    if args.apollo_dog_view and args.lunar_overview:
        parser.error("--apollo-dog-view requires --calibration")
    if not args.apollo_dog_view and (
        args.dog_camera_pitch is not None or args.dog_camera_hfov is not None
    ):
        parser.error(
            "--dog-camera-pitch and --dog-camera-hfov require --apollo-dog-view"
        )
    if args.dog_camera_pitch is None:
        args.dog_camera_pitch = 0.0
    elif not -90.0 <= args.dog_camera_pitch <= 90.0:
        parser.error("--dog-camera-pitch must be between -90 and 90 degrees")
    if args.dog_camera_hfov is None:
        args.dog_camera_hfov = DOG_HORIZONTAL_FOV_DEG
    elif not 0.0 < args.dog_camera_hfov < 180.0:
        parser.error("--dog-camera-hfov must be between 0 and 180 degrees (exclusive)")
    if args.apollo_dog_view and args.dynamic_frames and shutil.which("ffmpeg") is None:
        parser.error("ffmpeg is required to save the two --apollo-dog-view videos")
    if args.dynamic_frames is None and (args.groups != 1 or args.start_xy is not None):
        parser.error("--groups and --start-xy require --dynamic-frames")
    if args.motion_speed is None:
        args.motion_speed = 1.0
    elif args.dynamic_frames is None or args.motion_speed <= 0.0:
        parser.error("--motion-speed requires a positive factor and --dynamic-frames")
    args.calibration_path = None
    if args.measured_ground_patch is not None:
        if not args.reference_surface or args.calibration is None:
            parser.error(
                "--measured-ground-patch requires --reference-surface and --calibration"
            )
        from srb.cli.commands.agent_snapshot_measured import MeasuredGroundPatch
        from srb.cli.commands.agent_snapshot_surface import validate_patch_footprints

        try:
            patches = tuple(
                MeasuredGroundPatch.load(path.expanduser())
                for path in args.measured_ground_patch
            )
            validate_patch_footprints(patches)
            args.measured_ground_patch = patches[0] if len(patches) == 1 else patches
        except ValueError as exc:
            parser.error(str(exc))
    if args.calibration is not None:
        args.calibration_path = args.calibration.expanduser().absolute()
        try:
            args.calibration = load_snapshot_calibration(args.calibration_path)
        except ValueError as exc:
            parser.error(str(exc))
    return args


def _previous_capture_files(output: Path) -> set[Path]:
    groups = [
        path
        for path in output.iterdir()
        if _GROUP_DIR.fullmatch(path.name) and not path.is_symlink() and path.is_dir()
    ]
    files = {
        path.relative_to(output)
        for folder in [output, *groups]
        for path in folder.iterdir()
        if _CAPTURE_FILE.fullmatch(path.name) and (path.is_symlink() or path.is_file())
    }
    for folder in [output, *groups]:
        dog_view = folder / "dog_view"
        if dog_view.is_dir() and not dog_view.is_symlink():
            files.update(
                path.relative_to(output)
                for path in dog_view.iterdir()
                if _DOG_VIEW_FILE.fullmatch(path.name)
                and (path.is_file() or path.is_symlink())
            )
        # Only remove videos named by an earlier capture. Keep user-encoded MP4s.
        manifest = folder / "manifest.json"
        if manifest.is_file() and not manifest.is_symlink():
            try:
                metadata = json.loads(manifest.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            videos = metadata.get("videos") if isinstance(metadata, dict) else None
            if isinstance(videos, dict):
                for view in ("fixed_view", "dog_view"):
                    path = folder / f"{view}.mp4"
                    if videos.get(view) == path.name and (
                        path.is_file() or path.is_symlink()
                    ):
                        files.add(path.relative_to(output))
    surface = output / "surface_detail"
    if surface.is_dir() and not surface.is_symlink():
        for name in (
            "albedo.png",
            "normal.png",
            "roughness.png",
            "detail_normal.png",
            "detail_grain.png",
            "mdl_ao.png",
            "mdl_roughness.png",
        ):
            path = surface / name
            if path.is_symlink() or path.is_file():
                files.add(path.relative_to(output))
    return files


def _replace_capture(
    staging: Path, output: Path, calibration_path: Path | None
) -> None:
    """Install the new captures, restoring previous files if a move fails."""
    previous = _previous_capture_files(output)
    rendered = {
        path.relative_to(staging) for path in staging.rglob("*") if path.is_file()
    }
    if not rendered:
        raise RuntimeError("No capture files were produced.")
    for folder in {output / parent for path in rendered for parent in path.parents}:
        if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
            raise ValueError(f"Capture output requires a directory: {folder}")
    for path in rendered:
        target = output / path
        if (
            path.name in ("fixed_view.mp4", "dog_view.mp4")
            and path not in previous
            and (target.exists() or target.is_symlink())
        ):
            raise FileExistsError(
                f"An existing video is not listed in the previous capture manifest: {target}"
            )
        if not target.is_symlink() and target.is_dir():
            raise ValueError(
                f"Cannot overwrite a directory with a capture file: {target}"
            )
    if calibration_path is not None:
        targets = {output / path for path in previous | rendered}
        if calibration_path in targets or calibration_path.resolve() in targets:
            raise ValueError(
                "Move the calibration input outside the capture files before overwriting."
            )

    backup = Path(mkdtemp(dir=output, prefix=".capture-backup-"))
    moved = []
    published = []
    try:
        for path in sorted(previous | rendered):
            target = output / path
            if target.exists() or target.is_symlink():
                saved = backup / path
                saved.parent.mkdir(parents=True, exist_ok=True)
                target.replace(saved)
                moved.append(path)
        for path in sorted(rendered):
            target = output / path
            target.parent.mkdir(parents=True, exist_ok=True)
            (staging / path).replace(target)
            published.append(path)
    except BaseException:
        try:
            for path in reversed(published):
                (output / path).unlink()
            for path in reversed(moved):
                (backup / path).replace(output / path)
        except OSError as exc:
            raise RuntimeError(
                f"Capture rollback failed. Previous files are in {backup}."
            ) from exc
        shutil.rmtree(backup)
        raise
    shutil.rmtree(backup)

    folders = {
        parent for path in previous for parent in path.parents if parent != Path(".")
    }
    for relative in sorted(folders, key=lambda path: len(path.parts), reverse=True):
        folder = output / relative
        if not any(folder.iterdir()):
            folder.rmdir()


def _collect(args: argparse.Namespace, config_path: Path, app) -> None:
    from filelock import FileLock

    output = args.output
    parallel = args.parallel_gpus and len(args.parallel_gpus) > 1
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(output.with_name(f".{output.name}.capture.lock"), timeout=0):
        if not args.overwrite:
            if output.is_dir() and any(output.iterdir()):
                raise ValueError(
                    "--output must be new or empty unless --overwrite is set"
                )
            if not parallel:
                _run_collection(args, config_path, app, output=output)
                return

        output.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=output, prefix=".capture-") as directory:
            staging = Path(directory) / "rendered"
            staging.mkdir()
            if parallel:
                from srb.cli.commands.agent_snapshot_parallel import collect_parallel

                collect_parallel(args, sys.argv[1:], staging)
            else:
                _run_collection(args, config_path, app, output=staging)
            _replace_capture(staging, output, args.calibration_path)


def _run_collection(
    args: argparse.Namespace, config_path: Path, app, *, output: Path
) -> None:
    import gymnasium
    from omni.physx import get_physx_interface

    from srb.cli.commands.agent_runtime import requires_physx_gpu_dynamics
    from srb.cli.commands.agent_snapshot_dataset import (
        collect_dog_pose_dataset,
        collect_dog_pose_sequence,
    )
    from srb.cli.runtime_startup import run_agent_startup_checks
    from srb.hydra.sim import hydra_task_config

    run_agent_startup_checks()

    @hydra_task_config(task_name=_TASK, config_path=config_path)
    def collect(env_cfg, _agent_cfg) -> None:
        physx_gpu = requires_physx_gpu_dynamics(env_cfg)
        get_physx_interface().overwrite_gpu_setting(int(physx_gpu))
        if not physx_gpu:
            env_cfg.sim.use_fabric = False
        prepared_relief = None
        if args.reference_surface and args.calibration and args.ground_relief_strength:
            from pxr import Usd, UsdGeom

            from srb.cli.commands.agent_snapshot_surface import (
                prepare_lunar_ground_relief,
            )

            # PhysX reads the refined triangles on its first load. Keep the source
            # asset as a read-only sublayer so its material references still resolve.
            spawn = env_cfg.scene.scenery.spawn
            terrain_path = Path(terrain_dir) / "terrain.usdc"
            stage = Usd.Stage.CreateNew(str(terrain_path))
            stage.GetRootLayer().subLayerPaths = [str(Path(spawn.usd_path).resolve())]
            stage.SetDefaultPrim(stage.GetPrimAtPath("/Terrain"))
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            prepared_relief = prepare_lunar_ground_relief(
                UsdGeom.Mesh.Get(stage, "/Terrain/geom"),
                calibration=args.calibration,
                measured_patch=args.measured_ground_patch,
                ground_relief_strength=args.ground_relief_strength,
            )
            stage.GetRootLayer().Save()
            env_cfg.scene.scenery.spawn = spawn.replace(usd_path=str(terrain_path))
        env = gymnasium.make(_TASK, cfg=env_cfg)
        try:
            if args.render_scale > 1:
                from isaaclab.app.settings_manager import get_settings_manager

                settings = get_settings_manager()
                settings.set("/rtx/post/aa/op", 4)  # DLAA at the render resolution.
                settings.set("/rtx-transient/dlssg/enabled", False)
            env.reset()
            surface_detail = None
            if args.surface_detail:
                from srb.cli.commands.agent_snapshot_surface import (
                    apply_lunar_surface_detail,
                )

                surface_detail = apply_lunar_surface_detail(
                    env,
                    output,
                    reference_style=args.reference_surface or args.lunar_overview,
                    calibration=args.calibration,
                    measured_patch=args.measured_ground_patch,
                    ground_chip_density=args.ground_chip_density,
                    ground_grain_strength=args.ground_grain_strength,
                    ground_relief_strength=args.ground_relief_strength,
                    prepared_relief=prepared_relief,
                )
                del prepared_relief
            if args.lunar_overview:
                from srb.cli.commands.agent_snapshot_overview import (
                    capture_lunar_overview,
                )

                capture_lunar_overview(
                    env,
                    app,
                    output=output,
                    settle_steps=args.settle,
                    warmup=args.warmup,
                    export_skeleton=args.export_skeleton,
                    surface_detail=args.surface_detail,
                )
            elif args.dynamic_frames is None:
                collect_dog_pose_dataset(
                    env,
                    app,
                    output=output,
                    calibration=args.calibration,
                    distances=args.distances,
                    yaws=args.yaws,
                    settle_steps=args.settle,
                    warmup=args.warmup,
                    export_skeleton=args.export_skeleton,
                    render_scale=args.render_scale,
                    surface_detail=surface_detail,
                    apollo_dog_view=args.apollo_dog_view,
                    dog_camera_pitch_deg=args.dog_camera_pitch,
                    dog_camera_hfov_deg=args.dog_camera_hfov,
                )
            else:
                if args.groups > 1 and surface_detail is not None:
                    # Groups share the textures in the parent dataset directory.
                    surface_detail = {
                        **surface_detail,
                        **{
                            key: f"../{surface_detail[key]}"
                            for key in ("albedo", "normal", "roughness")
                            if key in surface_detail
                        },
                    }
                for group_index in range(args.groups):
                    group_output = (
                        output
                        if args.groups == 1
                        else output / f"group_{group_index:03d}"
                    )
                    collect_dog_pose_sequence(
                        env,
                        app,
                        output=group_output,
                        calibration=args.calibration,
                        count=args.dynamic_frames,
                        frame_range=tuple(args.worker_frame_range)
                        if args.worker_frame_range
                        else None,
                        fps=args.fps,
                        motion_speed=args.motion_speed,
                        seed=args.seed + group_index,
                        warmup=args.warmup,
                        start_xy=tuple(args.start_xy)
                        if args.start_xy is not None
                        else None,
                        export_skeleton=args.export_skeleton,
                        render_scale=args.render_scale,
                        surface_detail=surface_detail,
                        apollo_dog_view=args.apollo_dog_view,
                        dog_camera_pitch_deg=args.dog_camera_pitch,
                        dog_camera_hfov_deg=args.dog_camera_hfov,
                    )
        finally:
            env.close()

    with TemporaryDirectory(prefix="srb-dog-terrain-") as terrain_dir:
        collect()


def main() -> int:
    args = _parse_args()
    config_path = Path(__file__).resolve().parent / "dog" / "stand.yaml"
    if args.parallel_gpus and len(args.parallel_gpus) > 1:
        _collect(args, config_path, None)
        return 0

    from srb.cli.capabilities import require_isaac_sim
    from srb.cli.commands._hydra_exit import invoke_hydra_entrypoint
    from srb.cli.commands.agent_launch import plan_agent_app_launch

    require_isaac_sim()
    from srb.core.app import AppLauncher

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    overrides = [
        f"hydra.run.dir={json.dumps(str(args.output), ensure_ascii=False)}",
        f"env.sim.device={args.device}",
        "env.sim.enable_scene_query_support=true",
        "env.robot_positions=[[-0.65,-10.0]]"
        if args.lunar_overview
        else "env.robot_positions=[[3.0,0.0]]",
    ]
    if args.robot is not None:
        overrides.append(f"env.robot.name={args.robot}")
    launcher_kwargs = {"enable_cameras": True, "device": args.device}
    if args.parallel_gpus or args.worker_frame_range:
        launcher_kwargs["multi_gpu"] = False
    plan = plan_agent_app_launch(
        env_id=_TASK,
        headless=True,
        video_enable=False,
        hydra_args=overrides,
        kwargs=launcher_kwargs,
    )
    original_argv = sys.argv
    try:
        sys.argv = [sys.argv[0], *overrides]
        if args.worker_frame_range:
            # Kit normally uses a timestamp with one-second resolution for its log.
            # Pass a single argv entry so paths with spaces work as well.
            sys.argv.append(f"--/log/file={args.output.with_suffix('.kit.log')}")
        launcher = AppLauncher(headless=True, **plan.kwargs)
        if args.worker_frame_range:
            sys.argv = [original_argv[0], *overrides]
        failed = invoke_hydra_entrypoint(
            lambda: _collect(args, config_path, launcher.app),
            label="[Dog pose dataset]",
        )
        status = int(failed)
        launcher.app.close(exit_code=status)
    finally:
        sys.argv = original_argv
    return status


if __name__ == "__main__":
    raise SystemExit(main())
