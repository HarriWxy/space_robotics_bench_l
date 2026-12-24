"""Capture calibrated quadruped images with optional panorama, dog and launch views."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from srb.cli.commands.agent_snapshot_settings import PatchInput

_TASK = "srb/locomotion_velocity_tracking"
_DEFAULT_CAPTURE_CONFIG = Path(__file__).resolve().with_suffix(".yaml")
_STAND_CONFIG = Path(__file__).resolve().parent / "dog" / "stand.yaml"
_DEFAULT_GROUND_PATCH_CONFIG = (
    Path(__file__).resolve().parent / "dog" / "ground_patches.yaml"
)
_CAPTURE_FILE = re.compile(
    r"(?:frame(?:_[0-9]{6,})?|overview)\.(?:png|pose\.json|skeleton\.png)|manifest\.json"
)
_GROUP_DIR = re.compile(r"group_[0-9]{3,}")
_VIEW_FILE = re.compile(r"frame(?:_[0-9]{6,})?\.(?:png|pose\.json)")
_MASK_VIEWS = ("panorama", "bev")
_MANIFEST_VIEWS = ("launch_view", *_MASK_VIEWS)
_VIDEO_VIEWS = ("fixed_view", "dog_view", *_MANIFEST_VIEWS)


def _capture_options(
    parser: argparse.ArgumentParser, config: Path | None, cli: list[str]
) -> list[str]:
    """Expand one preset into ordinary collector options before launching any workers."""
    flags = {arg.partition("=")[0] for arg in cli if arg.startswith("-")}
    if flags & {"-h", "--help"}:
        return cli
    if config is None:
        # Existing commands and GPU workers already supply their own camera mode.
        if flags & {"--calibration", "--lunar-overview"}:
            return cli
        config = _DEFAULT_CAPTURE_CONFIG

    import yaml

    config = config.expanduser().absolute()
    try:
        data = yaml.safe_load(config.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        parser.error(f"Cannot read capture config {config}: {exc}")
    if not isinstance(data, dict):
        parser.error(f"{config}: expected a YAML mapping of capture options")

    # Reuse the CLI's argument types, choices and range checks. A command-line
    # selection replaces the entire group, e.g. --device replaces parallel_gpus.
    actions = {
        flag[2:].replace("-", "_"): (flag, action)
        for action in parser._actions
        for flag in action.option_strings
        if flag.startswith("--")
        and flag
        not in {
            "--help",
            "--config",
            "--overwrite",
            "--worker-frame-range",
            "--check-config",
        }
    }
    skip = flags.copy()
    for group in parser._mutually_exclusive_groups:
        options = {
            opt for action in group._group_actions for opt in action.option_strings
        }
        if flags & options:
            skip.update(options)
    if "--preview" in flags or data.get("preview") is True:
        skip.add("--output")
    if (
        "--dynamic-frames" not in flags
        and "dynamic_frames" in data
        and data["dynamic_frames"] is None
    ):
        skip.update({"--start-xy", "--groups", "--motion-speed"})
    if "--apollo-dog-view" not in flags and data.get("apollo_dog_view") is False:
        skip.update({"--dog-camera-pitch", "--dog-camera-hfov"})
    if "--no-surface-detail" in flags or (
        "--reference-surface" not in flags and data.get("reference_surface") is False
    ):
        skip.update(opt for opt, _ in actions.values() if opt.startswith("--ground-"))
        skip.update(
            {"--prominent-craters", "--measured-ground-patch", "--terrain-cache"}
        )

    preset = []
    for key, value in data.items():
        if key not in actions:
            parser.error(f"{config}: unsupported capture option {key!r}")
        flag, action = actions[key]
        if flag in skip or value is None:
            continue
        if key == "scene":
            try:
                preset.append(f"--scene={json.dumps(value, allow_nan=False)}")
            except (TypeError, ValueError) as exc:
                parser.error(f"{config}: invalid scene settings: {exc}")
        elif action.nargs == 0:
            if not isinstance(value, bool):
                parser.error(f"{config}: {key} must be true or false")
            if value:
                preset.append(flag)
        elif action.type is Path:
            paths = value if key == "measured_ground_patch" else [value]
            if not isinstance(paths, list) or not paths:
                parser.error(f"{config}: {key} must be a nonempty list of paths")
            for entry in paths:
                if not isinstance(entry, str) or not entry.strip():
                    parser.error(f"{config}: {key} requires a nonempty path")
                if key == "output":
                    entry = entry.replace(
                        "{timestamp}", datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    )
                preset.append(f"{flag}={config.parent / Path(entry).expanduser()}")
        elif action.nargs is not None:
            if (
                not isinstance(value, list)
                or not value
                or any(type(x) not in (int, float) for x in value)
            ):
                parser.error(f"{config}: {key} must be a nonempty list of numbers")
            preset.extend([flag, *map(str, value)])
        else:
            if type(value) not in (str, int, float):
                parser.error(f"{config}: {key} requires a single value")
            preset.append(f"{flag}={value}")
    print(
        f"[capture] Using {config}",
        file=sys.stderr if "--check-config" in flags else sys.stdout,
        flush=True,
    )
    return preset + cli


def _ground_patch_inputs(config: Path) -> list[PatchInput]:
    """Resolve ordered NPZ inputs and optional regional palettes relative to the YAML."""
    import yaml

    from srb.cli.commands.agent_snapshot_settings import PatchInput

    try:
        data = yaml.safe_load(config.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot read ground patch config {config}: {exc}") from exc
    if (
        not isinstance(data, dict)
        or set(data) != {"patches"}
        or not isinstance(data["patches"], (list, type(None)))
    ):
        raise ValueError(f"{config}: expected a YAML 'patches' list of NPZ paths")
    entries = data["patches"]
    if entries is None:  # All the list items may have been commented out.
        return []
    inputs = []
    for index, entry in enumerate(entries):
        if isinstance(entry, str):
            entry = {"path": entry}
        try:
            item = PatchInput.model_validate_json(json.dumps(entry, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{config}: patches[{index}]: {exc}") from exc
        path = config.parent / Path(item.path).expanduser()
        if not path.is_file():
            raise ValueError(f"{config}: patches[{index}] file not found: {path}")
        inputs.append(item.model_copy(update={"path": str(path.resolve())}))
    return inputs


def _parse_args() -> argparse.Namespace:
    from srb.cli._args import (
        _finite_float_arg,
        _nonnegative_int_arg,
        _positive_int_arg,
    )
    from srb.cli.commands.agent_snapshot_calibration import load_snapshot_calibration
    from srb.cli.commands.agent_snapshot_chips import (
        DEFAULT_BAND_CHIPS_PER_M2,
        DEFAULT_CHIPS_PER_M2,
    )
    from srb.cli.commands.agent_snapshot_dom import apollo17_orthophotos
    from srb.cli.commands.agent_snapshot_render import DOG_HORIZONTAL_FOV_DEG
    from srb.cli.commands.agent_snapshot_settings import CaptureScene, PatchInput

    selection = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selection.add_argument(
        "--config",
        type=Path,
        metavar="FILE.yaml",
        help="Capture preset. Without an explicit camera mode, the default is "
        "collect_dog_pose_dataset.yaml next to this script. CLI options take priority.",
    )
    preset, cli = selection.parse_known_args()
    parser = argparse.ArgumentParser(description=__doc__, parents=[selection])
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate and print the effective preset, measured patches and materials without launching Kit.",
    )
    parser.add_argument(
        "--scene",
        default="{}",
        metavar="JSON",
        help="Replace the calibrated preset's nested scene section with a JSON object.",
    )
    parser.add_argument(
        "--robot",
        choices=("shousuo_dog", "lysd501"),
        help="Select the dog model. Defaults to the robot in dog/stand.yaml.",
    )
    parser.add_argument(
        "--output", type=Path, help="Output directory, required for dataset capture."
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Preview the first sample, or play the Apollo launch, without exporting the dataset.",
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
    panorama = parser.add_mutually_exclusive_group()
    panorama.add_argument(
        "--station-panorama",
        action="store_true",
        help="Also stitch three synchronized cameras 120 degrees apart at the fixed "
        "station into a 360-degree panorama and a ground-plane bird's-eye view. "
        "Preview uses the original camera.",
    )
    panorama.add_argument(
        "--no-station-panorama",
        dest="station_panorama",
        action="store_false",
        help="Disable panorama and bird's-eye capture for this run.",
    )
    parser.add_argument(
        "--apollo-dog-view",
        action="store_true",
        help="Place an Apollo lander at the fixed camera station and capture synchronized "
        "front-facing dog images. Dynamic groups also produce one MP4 per view.",
    )
    parser.add_argument(
        "--apollo-liftoff-s",
        type=_finite_float_arg,
        metavar="SECONDS",
        help="Separate the Apollo ascent stage at this capture time and record a tracking camera.",
    )
    parser.add_argument(
        "--apollo-dust-strength",
        type=_finite_float_arg,
        default=1.0,
        metavar="0..3",
        help="Scale liftoff dust and debris. Zero disables the effects.",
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
    parser.add_argument(
        "--writer-threads",
        type=_nonnegative_int_arg,
        default=2,
        metavar="N",
        help="Background frame writers per rendering process (default 2). "
        "Use 0 to save synchronously.",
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
        help="Render gray lunar soil and scattered Apollo rocks (overview default). "
        "Calibrated views use a debris belt and optional local glTF texture packs. "
        "Set scene.ground.foothills_strength to add synthetic foothills.",
    )
    parser.add_argument(
        "--terrain-cache",
        type=Path,
        metavar="DIR",
        help="Bake the generated static lunar surface to a reusable USD in DIR. "
        "Matching captures and GPU workers share one terrain asset.",
    )
    parser.add_argument(
        "--ground-grain-strength",
        type=_finite_float_arg,
        metavar="0..1",
        help="Scale fine grain, shallow marks and synthesized soil texture between "
        "measured patches (0 to 1, default 1). In-place measurements are retained.",
    )
    parser.add_argument(
        "--ground-relief-strength",
        type=_finite_float_arg,
        metavar="0..1",
        help="Scale the geometric relief of the calibrated reference soil: "
        "1 uses the full terrain displacement (default), 0 uses the original mesh.",
    )
    parser.add_argument(
        "--prominent-craters",
        action="store_true",
        help="Add fixed metre-scale impact bowls and raised rims to the calibrated "
        "reference terrain mesh. Requires positive --ground-relief-strength.",
    )
    parser.add_argument(
        "--ground-chip-density",
        type=_finite_float_arg,
        metavar="PER_M2",
        help=f"Mean embedded fragments per square metre on the plain in calibrated "
        f"--reference-surface captures (default {DEFAULT_CHIPS_PER_M2:g}).",
    )
    parser.add_argument(
        "--ground-band-chip-density",
        type=_finite_float_arg,
        metavar="PER_M2",
        help="Small fragments per square metre in the most exposed parts of the debris "
        f"belt. Defaults to the larger of {DEFAULT_BAND_CHIPS_PER_M2:g} and four "
        "times the plain density, or 0 "
        "when the plain density is 0.",
    )
    ground = parser.add_mutually_exclusive_group()
    ground.add_argument(
        "--measured-ground-patch",
        action="append",
        type=Path,
        metavar="PATCH.npz",
        help="Override the default patch list. Repeat for non-overlapping samples "
        "on the calibrated --reference-surface terrain.",
    )
    ground.add_argument(
        "--ground-patch-config",
        type=Path,
        metavar="FILE.yaml",
        help="Read a 'patches' list of NPZ paths relative to this YAML file. "
        "Calibrated --reference-surface runs automatically use dog/ground_patches.yaml if present.",
    )
    ground.add_argument(
        "--no-measured-ground",
        action="store_true",
        help="Ignore the default patch list for this run.",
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
        help="Scale the dynamic dog's movement and step cadence (default 0.8).",
    )
    parser.add_argument(
        "--seed",
        type=_nonnegative_int_arg,
        default=0,
        help="Seed for the first dynamic group. Each following group adds one.",
    )
    argv = _capture_options(parser, preset.config, cli)
    args = parser.parse_args(argv)
    args.capture_argv = argv
    try:
        args.scene = CaptureScene.model_validate_json(args.scene)
    except ValueError as exc:
        parser.error(f"Invalid scene settings: {exc}")
    if (
        args.parallel_gpus
        and (args.preview or args.dynamic_frames in (None, 1))
        and not any(arg.partition("=")[0] == "--parallel-gpus" for arg in cli)
    ):
        args.parallel_gpus = args.parallel_gpus[:1]
    if args.preview:
        if args.overwrite:
            parser.error("--overwrite is only used for dataset capture")
        if args.worker_frame_range or len(args.parallel_gpus or ()) > 1:
            parser.error("--preview uses a single GPU")
    elif args.output is None and not args.check_config:
        parser.error("--output is required for dataset capture")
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
            args.ground_band_chip_density,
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
    if args.prominent_craters and not (
        args.reference_surface
        and args.calibration
        and args.ground_relief_strength > 0.0
    ):
        parser.error(
            "--prominent-craters requires --reference-surface, --calibration, "
            "and a positive --ground-relief-strength"
        )
    if args.ground_grain_strength is None:
        args.ground_grain_strength = 1.0
    elif not 0.0 <= args.ground_grain_strength <= 1.0:
        parser.error("--ground-grain-strength must be between 0 and 1")
    if args.ground_chip_density is None:
        args.ground_chip_density = DEFAULT_CHIPS_PER_M2
    elif args.ground_chip_density < 0:
        parser.error("--ground-chip-density must be nonnegative")
    if args.ground_band_chip_density is not None and args.ground_band_chip_density < 0:
        parser.error("--ground-band-chip-density must be nonnegative")

    if args.output is not None:
        args.output = args.output.expanduser().resolve()
        if args.output.exists() and not args.output.is_dir():
            parser.error("--output must point to a directory")
        if args.output.is_dir() and not args.overwrite and any(args.output.iterdir()):
            parser.error("--output must be new or empty unless --overwrite is set")
    if args.terrain_cache is not None:
        args.terrain_cache = args.terrain_cache.expanduser().resolve()
        if args.terrain_cache.exists() and not args.terrain_cache.is_dir():
            parser.error("--terrain-cache must point to a directory")
    if any(not 1.0 <= distance <= 10.0 for distance in args.distances):
        parser.error("--distances must be between 1 and 10 meters")
    if args.lunar_overview and args.dynamic_frames is not None:
        parser.error("--lunar-overview captures a single scene")
    if args.apollo_dog_view and args.lunar_overview:
        parser.error("--apollo-dog-view requires --calibration")
    if args.station_panorama and args.lunar_overview:
        parser.error("--station-panorama requires --calibration")
    if args.apollo_liftoff_s is not None:
        if not args.apollo_dog_view or not args.dynamic_frames:
            parser.error(
                "--apollo-liftoff-s requires --apollo-dog-view and --dynamic-frames"
            )
        if not 0 <= args.apollo_liftoff_s < (args.dynamic_frames - 1) / args.fps:
            parser.error(
                "--apollo-liftoff-s must be nonnegative and precede the last frame"
            )
    if not 0 <= args.apollo_dust_strength <= 3:
        parser.error("--apollo-dust-strength must be between 0 and 3")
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
    if (
        (args.apollo_dog_view or args.station_panorama)
        and args.dynamic_frames
        and not args.preview
        and shutil.which("ffmpeg") is None
    ):
        parser.error("ffmpeg is required for dynamic dog or station panorama videos")
    if args.dynamic_frames is None and (args.groups != 1 or args.start_xy is not None):
        parser.error("--groups and --start-xy require --dynamic-frames")
    if args.motion_speed is None:
        args.motion_speed = 0.8 if args.dynamic_frames is not None else 1.0
    elif args.dynamic_frames is None or args.motion_speed <= 0.0:
        parser.error("--motion-speed requires a positive factor and --dynamic-frames")
    args.calibration_path = None
    args.patch_inputs = [
        PatchInput(path=str(path.expanduser().absolute()))
        for path in args.measured_ground_patch or ()
    ]
    if not args.reference_surface or args.calibration is None:
        if args.measured_ground_patch or args.ground_patch_config:
            parser.error(
                "--measured-ground-patch and --ground-patch-config require "
                "--reference-surface and --calibration"
            )
    elif not args.measured_ground_patch and not args.no_measured_ground:
        config = args.ground_patch_config
        if config is None and _DEFAULT_GROUND_PATCH_CONFIG.exists():
            config = _DEFAULT_GROUND_PATCH_CONFIG
        if config is not None:
            args.ground_patch_config = config.expanduser().absolute()
            try:
                args.patch_inputs = _ground_patch_inputs(args.ground_patch_config)
            except ValueError as exc:
                parser.error(str(exc))
            print(
                f"[ground] Selected {len(args.patch_inputs)} patches from {config}",
                file=sys.stderr if args.check_config else sys.stdout,
                flush=True,
            )
    if args.patch_inputs:
        from dataclasses import replace

        from srb.cli.commands.agent_snapshot_measured import MeasuredGroundPatch
        from srb.cli.commands.agent_snapshot_surface import validate_patch_footprints

        try:
            patches = tuple(
                replace(
                    MeasuredGroundPatch.load(Path(item.path)),
                    **item.model_dump(exclude={"path"}, exclude_none=True),
                )
                for item in args.patch_inputs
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
    if (
        args.reference_surface
        and args.calibration
        and args.scene.ground.apollo17_dom_strength
    ):
        sources = apollo17_orthophotos()
        print(
            f"[ground] Apollo 17 DOM: {len(sources)} orthophoto(s) selected"
            if sources
            else "[ground] No Apollo 17 DOM in dog/apollo17/. Using the existing lunar materials.",
            file=sys.stderr if args.check_config else sys.stdout,
            flush=True,
        )
    return args


def _print_config(args: argparse.Namespace) -> None:
    """Show the inputs that will be used, without writing a dataset or starting Kit."""
    import yaml

    from srb.cli.commands.agent_snapshot_dom import apollo17_orthophotos
    from srb.cli.commands.agent_snapshot_gltf import discover_ground_materials
    from srb.cli.commands.agent_snapshot_surface import _patch_sequence

    report = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key
        not in {
            "config",
            "capture_argv",
            "calibration",
            "scene",
            "check_config",
            "patch_inputs",
            "measured_ground_patch",
            "worker_frame_range",
        }
    }
    if _STAND_CONFIG.is_file():
        stand = yaml.safe_load(_STAND_CONFIG.read_text(encoding="utf-8"))
        report["stand_scenery"] = stand.get("env", {}).get("scenery", {})
    if args.calibration:
        if args.station_panorama:
            from srb.cli.commands.agent_snapshot_panorama import (
                bev_metadata,
                panorama_metadata,
            )

            report["panorama_geometry"] = panorama_metadata(
                args.calibration.image_size, args.scene.panorama
            )
            report["bev_geometry"] = bev_metadata(
                args.scene.panorama, args.scene.station.height_m
            )
        scene = args.scene.model_dump(mode="json")
        if not args.reference_surface:
            scene.pop("ground")
            scene.pop("rocks")
        else:
            report["apollo17_dom_files"] = (
                [str(path) for path in apollo17_orthophotos()]
                if args.scene.ground.apollo17_dom_strength
                else []
            )
            materials = discover_ground_materials(settings=args.scene.ground.materials)
            report["enabled_materials"] = [mat.name for mat in materials]
            report["missing_materials"] = [
                name
                for name, (_, weight) in scene["ground"]["materials"].items()
                if weight and name not in report["enabled_materials"]
            ]
            report["patch_count"] = len(args.patch_inputs)
            report["patches"] = [
                {
                    "path": item.path,
                    "center_xy_m": [round(float(x), 6) for x in patch.center_xy_m],
                    "soil_rgb_gain": [round(x, 6) for x in patch.soil_rgb_gain],
                    "exposed_rgb_gain": [round(x, 6) for x in patch.exposed_rgb_gain],
                }
                for item, patch in zip(
                    args.patch_inputs,
                    _patch_sequence(args.measured_ground_patch),
                    strict=True,
                )
            ]
        report["scene"] = scene
    print(
        yaml.safe_dump(
            report,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=None,
            width=100,
        )
    )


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
                if _VIEW_FILE.fullmatch(path.name)
                and (path.is_file() or path.is_symlink())
            )
        # Preserve custom images and videos absent from the old manifest.
        manifest = folder / "manifest.json"
        if not manifest.is_symlink() and manifest.is_file():
            try:
                metadata = json.loads(manifest.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            if not isinstance(metadata, dict):
                continue
            samples = metadata.get("samples")
            for view in _MANIFEST_VIEWS:
                directory = folder / view
                if directory.is_symlink() or not directory.is_dir():
                    continue
                if view in _MASK_VIEWS:
                    settings = metadata.get(f"station_{view}")
                    mask = directory / "valid.png"
                    if (
                        isinstance(settings, dict)
                        and settings.get("valid_mask") == f"{view}/valid.png"
                        and (mask.is_symlink() or mask.is_file())
                    ):
                        files.add(mask.relative_to(output))
                if not isinstance(samples, list):
                    continue
                for sample in samples:
                    if not isinstance(sample, dict):
                        continue
                    for key in (f"{view}_pose", f"{view}_image"):
                        name = sample.get(key)
                        if not isinstance(name, str) or not name.startswith(f"{view}/"):
                            continue
                        if not _VIEW_FILE.fullmatch(name[len(view) + 1 :]):
                            continue
                        path = folder / name
                        if path.is_symlink() or path.is_file():
                            files.add(path.relative_to(output))
            videos = metadata.get("videos")
            if isinstance(videos, dict):
                for view in _VIDEO_VIEWS:
                    path = folder / f"{view}.mp4"
                    if videos.get(view) == path.name and (
                        path.is_symlink() or path.is_file()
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
            "distant_albedo.png",
            "distant_normal.png",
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
    folders = {output / parent for path in rendered for parent in path.parents}
    for folder in sorted(folders, key=lambda p: len(p.parts)):
        if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
            raise ValueError(f"Capture output requires a directory: {folder}")
    for path in rendered:
        target = output / path
        if (
            (
                (path.suffix == ".mp4" and path.stem in _VIDEO_VIEWS)
                or path.parent.name in _MANIFEST_VIEWS
            )
            and path not in previous
            and (target.is_symlink() or target.exists())
        ):
            raise FileExistsError(
                f"An existing file is not listed in the previous capture manifest: {target}"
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
            if target.is_symlink() or target.exists():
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

                collect_parallel(args, args.capture_argv, staging)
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
        surface_detail = None
        if args.terrain_cache is not None and args.surface_detail:
            from srb.cli.commands.agent_snapshot_surface_cache import (
                get_cached_lunar_surface,
            )

            spawn = env_cfg.scene.scenery.spawn
            terrain_usd, surface_detail = get_cached_lunar_surface(
                args.terrain_cache,
                Path(spawn.usd_path),
                reference_style=args.reference_surface or args.lunar_overview,
                calibration=args.calibration,
                measured_patch=args.measured_ground_patch,
                ground_chip_density=args.ground_chip_density,
                ground_band_chip_density=args.ground_band_chip_density,
                ground_grain_strength=args.ground_grain_strength,
                ground_relief_strength=args.ground_relief_strength
                if args.reference_surface and args.calibration is not None
                else 0.0,
                prominent_craters=args.prominent_craters,
                ground=args.scene.ground,
                station=args.scene.station,
            )
            env_cfg.scene.scenery.spawn = spawn.replace(usd_path=str(terrain_usd))
            # Keep the capture's relative texture paths usable independently of the cache.
            if not args.preview:
                shutil.copytree(
                    terrain_usd.parent / "surface_detail", output / "surface_detail"
                )
            surface_detail["cached_terrain_usd"] = str(terrain_usd)
        elif (
            args.reference_surface and args.calibration and args.ground_relief_strength
        ):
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
                ground_grain_strength=args.ground_grain_strength,
                ground_relief_strength=args.ground_relief_strength,
                prominent_craters=args.prominent_craters,
                ground=args.scene.ground,
                station=args.scene.station,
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
            if (
                surface_detail is not None
                and surface_detail.get("sun_color_temperature_enabled") is False
            ):
                from srb.cli.commands.agent_snapshot_surface import (
                    set_lunar_surface_daylight,
                )

                set_lunar_surface_daylight(env)
            if args.surface_detail and surface_detail is None:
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
                    ground_band_chip_density=args.ground_band_chip_density,
                    ground_grain_strength=args.ground_grain_strength,
                    ground_relief_strength=args.ground_relief_strength,
                    prepared_relief=prepared_relief,
                    ground=args.scene.ground,
                    station=args.scene.station,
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
                    preview=args.preview,
                    writer_threads=args.writer_threads,
                )
            elif args.dynamic_frames is None:
                collect_dog_pose_dataset(
                    env,
                    app,
                    scene=args.scene,
                    output=output,
                    calibration=args.calibration,
                    distances=args.distances,
                    yaws=args.yaws,
                    settle_steps=args.settle,
                    warmup=args.warmup,
                    export_skeleton=args.export_skeleton,
                    render_scale=args.render_scale,
                    surface_detail=surface_detail,
                    station_panorama=args.station_panorama,
                    apollo_dog_view=args.apollo_dog_view,
                    dog_camera_pitch_deg=args.dog_camera_pitch,
                    dog_camera_hfov_deg=args.dog_camera_hfov,
                    preview=args.preview,
                    writer_threads=args.writer_threads,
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
                for group_index in range(1 if args.preview else args.groups):
                    group_output = (
                        output
                        if args.groups == 1
                        else output / f"group_{group_index:03d}"
                    )
                    collect_dog_pose_sequence(
                        env,
                        app,
                        scene=args.scene,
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
                        station_panorama=args.station_panorama,
                        apollo_dog_view=args.apollo_dog_view,
                        apollo_liftoff_s=args.apollo_liftoff_s,
                        apollo_dust_strength=args.apollo_dust_strength,
                        dog_camera_pitch_deg=args.dog_camera_pitch,
                        dog_camera_hfov_deg=args.dog_camera_hfov,
                        preview=args.preview,
                        writer_threads=args.writer_threads,
                    )
        finally:
            env.close()

    with TemporaryDirectory(prefix="srb-dog-terrain-") as terrain_dir:
        collect()


def main() -> int:
    args = _parse_args()
    if args.check_config:
        _print_config(args)
        return 0
    if args.output is not None and not args.worker_frame_range:
        print(f"[capture] Output directory: {args.output}", flush=True)
    config_path = _STAND_CONFIG
    if args.parallel_gpus and len(args.parallel_gpus) > 1:
        _collect(args, config_path, None)
        return 0

    from srb.cli.capabilities import require_isaac_sim
    from srb.cli.commands._hydra_exit import invoke_hydra_entrypoint
    from srb.cli.commands.agent_launch import plan_agent_app_launch

    require_isaac_sim()
    from srb.core.app import AppLauncher

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    preview_output = None
    if args.output is None:
        preview_output = TemporaryDirectory(prefix="srb-dog-preview-")
        args.output = Path(preview_output.name) / "scene"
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
    if args.calibration:
        if args.scene.sun.skydome is not None:
            overrides.append(f"env.skydome={json.dumps(args.scene.sun.skydome)}")
        if args.scene.sun.ambient_intensity is not None:
            overrides.append(
                f"env.visuals.ambient_light_intensity={args.scene.sun.ambient_intensity}"
            )
    launcher_kwargs = {"enable_cameras": True, "device": args.device}
    if args.parallel_gpus or args.worker_frame_range:
        launcher_kwargs["multi_gpu"] = False
    plan = plan_agent_app_launch(
        env_id=_TASK,
        headless=not args.preview,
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
        launcher = AppLauncher(headless=not args.preview, **plan.kwargs)
        if args.worker_frame_range:
            sys.argv = [original_argv[0], *overrides]
        failed = invoke_hydra_entrypoint(
            lambda: _collect(args, config_path, launcher.app),
            label="[Dog pose dataset]",
        )
        status = int(failed)
        if preview_output is not None:
            preview_output.cleanup()
        launcher.app.close(exit_code=status)
    finally:
        sys.argv = original_argv
        if preview_output is not None:
            preview_output.cleanup()
    return status


if __name__ == "__main__":
    raise SystemExit(main())
