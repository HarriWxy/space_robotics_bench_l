"""Capture a fixed-camera ShousuoDog dataset or a lunar scene overview."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_TASK = "srb/locomotion_velocity_tracking"


def _parse_args() -> argparse.Namespace:
    from srb.cli._args import (
        _finite_float_arg,
        _nonnegative_int_arg,
        _positive_int_arg,
    )
    from srb.cli.commands.agent_snapshot_calibration import load_snapshot_calibration

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, type=Path, help="New or empty dataset directory."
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
        "--device", default="cuda:0", help="Isaac Lab simulation device."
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
        "--seed",
        type=_nonnegative_int_arg,
        default=0,
        help="Seed for the first dynamic group. Each following group adds one.",
    )
    args = parser.parse_args()

    args.output = args.output.expanduser().resolve()
    if args.output.exists() and (
        not args.output.is_dir() or any(args.output.iterdir())
    ):
        parser.error("--output must point to a new or empty directory")
    if any(not 1.0 <= distance <= 10.0 for distance in args.distances):
        parser.error("--distances must be between 1 and 10 meters")
    if args.lunar_overview and args.dynamic_frames is not None:
        parser.error("--lunar-overview captures a single scene")
    if args.dynamic_frames is None and (args.groups != 1 or args.start_xy is not None):
        parser.error("--groups and --start-xy require --dynamic-frames")
    if args.calibration is not None:
        try:
            args.calibration = load_snapshot_calibration(args.calibration.expanduser())
        except ValueError as exc:
            parser.error(str(exc))
    return args


def _run_collection(args: argparse.Namespace, config_path: Path, app) -> None:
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
        get_physx_interface().overwrite_gpu_setting(
            int(requires_physx_gpu_dynamics(env_cfg))
        )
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
                    args.output,
                    reference_style=args.reference_surface or args.lunar_overview,
                    calibration=args.calibration,
                )
            if args.lunar_overview:
                from srb.cli.commands.agent_snapshot_overview import (
                    capture_lunar_overview,
                )

                capture_lunar_overview(
                    env,
                    app,
                    output=args.output,
                    settle_steps=args.settle,
                    warmup=args.warmup,
                    export_skeleton=args.export_skeleton,
                    surface_detail=args.surface_detail,
                )
            elif args.dynamic_frames is None:
                collect_dog_pose_dataset(
                    env,
                    app,
                    output=args.output,
                    calibration=args.calibration,
                    distances=args.distances,
                    yaws=args.yaws,
                    settle_steps=args.settle,
                    warmup=args.warmup,
                    export_skeleton=args.export_skeleton,
                    render_scale=args.render_scale,
                    surface_detail=surface_detail,
                )
            else:
                if args.groups > 1 and surface_detail is not None:
                    # Groups share the textures in the parent dataset directory.
                    surface_detail = {
                        **surface_detail,
                        "albedo": f"../{surface_detail['albedo']}",
                        "normal": f"../{surface_detail['normal']}",
                    }
                for group_index in range(args.groups):
                    output = (
                        args.output
                        if args.groups == 1
                        else args.output / f"group_{group_index:03d}"
                    )
                    collect_dog_pose_sequence(
                        env,
                        app,
                        output=output,
                        calibration=args.calibration,
                        count=args.dynamic_frames,
                        fps=args.fps,
                        seed=args.seed + group_index,
                        warmup=args.warmup,
                        start_xy=tuple(args.start_xy)
                        if args.start_xy is not None
                        else None,
                        export_skeleton=args.export_skeleton,
                        render_scale=args.render_scale,
                        surface_detail=surface_detail,
                    )
        finally:
            env.close()

    collect()


def main() -> int:
    args = _parse_args()
    config_path = Path(__file__).resolve().parent / "dog" / "stand.yaml"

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
    plan = plan_agent_app_launch(
        env_id=_TASK,
        headless=True,
        video_enable=False,
        hydra_args=overrides,
        kwargs={"enable_cameras": True, "device": args.device},
    )
    original_argv = sys.argv
    try:
        sys.argv = [sys.argv[0], *overrides]
        launcher = AppLauncher(headless=True, **plan.kwargs)
        failed = invoke_hydra_entrypoint(
            lambda: _run_collection(args, config_path, launcher.app),
            label="[ShousuoDog pose dataset]",
        )
        status = int(failed)
        launcher.app.close(exit_code=status)
    finally:
        sys.argv = original_argv
    return status


if __name__ == "__main__":
    raise SystemExit(main())
