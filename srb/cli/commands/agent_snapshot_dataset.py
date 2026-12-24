"""Collect calibrated fixed-camera images of the selected dog on the Apollo 17 terrain."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from itertools import product
from math import (
    atan,
    atan2,
    ceil,
    copysign,
    cos,
    degrees,
    hypot,
    radians,
    sin,
    tan,
    tau,
)
from random import Random
from typing import TYPE_CHECKING

from srb.cli.commands.agent_snapshot_render import DOG_HORIZONTAL_FOV_DEG
from srb.cli.commands.agent_snapshot_settings import (
    DEFAULT_SCENE,
    CaptureScene,
    StationSettings,
)

if TYPE_CHECKING:
    from pathlib import Path

    from isaacsim.simulation_app import SimulationApp

    from srb._typing import AnyEnv
    from srb.cli.commands.agent_snapshot_calibration import SnapshotCalibration


_PATH_CENTER_Y_M = -3.47


def _terrain_height(terrain_path: str, x: float, y: float) -> float:
    from omni.physx import get_physx_scene_query_interface

    heights: list[float] = []

    def collect_hit(hit) -> bool:
        if hit.collision == terrain_path or hit.collision.startswith(
            terrain_path + "/"
        ):
            heights.append(float(hit.position[2]))
        return True

    get_physx_scene_query_interface().raycast_all(
        (x, y, 100.0), (0.0, 0.0, -1.0), 200.0, collect_hit
    )
    if not heights:
        raise RuntimeError(
            f"No terrain hit below ({x:.3f}, {y:.3f}) at {terrain_path}."
        )
    return max(heights)


def _configure_fixed_camera(
    env: AnyEnv, station: StationSettings = DEFAULT_SCENE.station
) -> str:
    """Place the calibrated camera and return the path of its terrain."""
    task = env.unwrapped
    terrain_path = task.cfg.scene.scenery.prim_path
    camera_ground_z = _terrain_height(terrain_path, 0.0, 0.0)
    task.cfg.viewer.origin_type = "world"
    task.cfg.viewer.eye = (0.0, 0.0, camera_ground_z + station.height_m)
    task.cfg.viewer.lookat = (0.0, station.look_y_m, camera_ground_z)
    return terrain_path


def _sunlight_setter(
    env: AnyEnv, angle_deg: float | None = None
) -> Callable[[float, float, float], None]:
    import omni.usd
    from pxr import UsdLux

    from srb.core.scene_introspection import get_scene_entity
    from srb.utils.math import rpy_to_quat

    task = env.unwrapped
    stage = omni.usd.get_context().get_stage()
    sun = UsdLux.DistantLight(stage.GetPrimAtPath(task.cfg.scene.sunlight.prim_path))
    if angle_deg is not None:
        sun.CreateAngleAttr().Set(angle_deg)
    sun_view = get_scene_entity(task.scene, "sunlight")

    def set_sunlight(azimuth: float, elevation: float, intensity: float) -> None:
        sun_view.set_world_poses(
            orientations=[rpy_to_quat(0.0, 90.0 - elevation, azimuth)]
        )
        sun.GetIntensityAttr().Set(intensity)

    return set_sunlight


def _sample_record(
    index: int,
    count: int,
    azimuth: float,
    elevation: float,
    intensity: float,
    *,
    export_skeleton: bool,
) -> dict:
    stem = "frame" if count == 1 else f"frame_{index:06d}"
    sample = {
        "image": f"{stem}.png",
        "pose": f"{stem}.pose.json",
        "sun_azimuth_deg": azimuth,
        "sun_elevation_deg": elevation,
        "sun_intensity": intensity,
    }
    if export_skeleton:
        sample["skeleton"] = f"{stem}.skeleton.png"
    return sample


def _capture_fixed_dataset(
    env: AnyEnv,
    sim_app: SimulationApp,
    *,
    scene: CaptureScene,
    output: Path,
    calibration: SnapshotCalibration,
    count: int,
    warmup: int,
    prepare_frame: Callable[[int], None],
    samples: list[dict],
    export_skeleton: bool,
    render_scale: int,
    surface_detail: dict | None,
    rock_clearings: Sequence[tuple[float, float, float]],
    apollo_dog_view: bool,
    dog_camera_pitch_deg: float,
    dog_camera_hfov_deg: float,
    station_panorama: bool = False,
    sequence_metadata: dict | None = None,
    apollo_liftoff_s: float | None = None,
    apollo_dust_strength: float = 1.0,
    frame_range: tuple[int, int] | None = None,
    preview: bool = False,
    writer_threads: int = 0,
) -> None:
    from srb.cli.commands.agent_runtime import _capture_snapshot
    from srb.cli.commands.agent_snapshot_rocks import dataset_rocks

    terrain_path = env.unwrapped.cfg.scene.scenery.prim_path
    viewer = env.unwrapped.cfg.viewer
    launch = None
    fps = sequence_metadata["fps"] if sequence_metadata else None
    with ExitStack() as scene_assets:
        capture_surface = scene_assets.enter_context(
            dataset_rocks(
                terrain_path,
                surface_detail,
                rock_clearings,
                scene.rocks,
                scene.ground.gravel,
            )
        )
        if apollo_dog_view:
            from srb.cli.commands.agent_snapshot_apollo import apollo_camera_station

            lander = scene_assets.enter_context(
                apollo_camera_station(
                    terrain_path,
                    viewer.eye,
                    viewer.lookat,
                    scene.station.lander_offset_m,
                )
            )
            if apollo_liftoff_s is not None:
                import omni.usd

                from srb.cli.commands.agent_snapshot_apollo import ApolloLiftoff

                launch = ApolloLiftoff(
                    omni.usd.get_context().get_stage(),
                    lander,
                    liftoff_s=apollo_liftoff_s,
                    duration_s=(count - 1) / fps - apollo_liftoff_s,
                    seed=sequence_metadata["seed"],
                    dust_strength=apollo_dust_strength,
                    ground_height=lambda x, y: _terrain_height(terrain_path, x, y),
                    aspect=calibration.image_size[0] / calibration.image_size[1],
                )
                lander["liftoff"] = launch.metadata

        def prepare_capture(index: int) -> dict | None:
            prepare_frame(index)
            if launch is None:
                return None
            state = launch.update(index / fps)
            if not preview and (frame_range is None or index >= frame_range[0]):
                samples[-1]["apollo_ascent"] = state
            return state

        _capture_snapshot(
            env,
            sim_app,
            str(output / "frame.png"),
            count=count,
            calibration=calibration,
            warmup=warmup,
            export_pose=True,
            export_skeleton=export_skeleton,
            prepare_fixed_view_frame=prepare_capture,
            launch_camera_path=launch.camera_path if launch is not None else None,
            preview_fps=fps if launch is not None else None,
            render_scale=render_scale,
            station_panorama=station_panorama,
            panorama_settings=scene.panorama,
            station_height_m=scene.station.height_m,
            dog_view_directory=output / "dog_view" if apollo_dog_view else None,
            dog_camera_pitch_deg=dog_camera_pitch_deg,
            dog_camera_hfov_deg=dog_camera_hfov_deg,
            frame_range=frame_range,
            preview=preview,
            writer_threads=writer_threads,
        )

    if preview:
        return

    views = []
    if station_panorama:
        views.extend(("panorama", "bev"))
    if apollo_dog_view:
        views.append("dog_view")
    if launch is not None:
        views.append("launch_view")
    for sample in samples:
        with (output / sample["pose"]).open(encoding="utf-8") as handle:
            position = json.load(handle)["robots"][0]["position_world_m"]
        sample["horizontal_distance_m"] = hypot(*position[:2])
        for view in views:
            sample[f"{view}_image"] = f"{view}/{sample['image']}"
            sample[f"{view}_pose"] = f"{view}/{sample['pose']}"
    manifest = {
        "robot_model": env.unwrapped.cfg._robot.name(),
        "camera_height_above_local_ground_m": scene.station.height_m,
        "station_settings": scene.station.model_dump(),
        "sun_settings": scene.sun.model_dump(),
        "camera_eye_world_m": viewer.eye,
        "camera_lookat_world_m": viewer.lookat,
        "render_scale": render_scale,
        "lunar_surface_detail": capture_surface,
        "samples": samples,
    }
    if sequence_metadata is not None:
        manifest["sequence"] = sequence_metadata
    if station_panorama:
        from srb.cli.commands.agent_snapshot_panorama import (
            bev_metadata,
            panorama_metadata,
        )

        manifest["station_panorama"] = panorama_metadata(
            calibration.image_size, scene.panorama
        )
        manifest["station_bev"] = bev_metadata(scene.panorama, scene.station.height_m)
    if apollo_dog_view:
        mount = env.unwrapped.cfg._robot.sensor_cfgs["cam_front"].offset
        width, height = calibration.image_size
        manifest["apollo_lander"] = lander
        manifest["dog_camera"] = {
            "mount": "cam_front",
            "position_in_base_m": mount.pos,
            "projection": "pinhole",
            "pitch_up_deg": dog_camera_pitch_deg,
            "horizontal_fov_deg": dog_camera_hfov_deg,
            "vertical_fov_deg": degrees(
                2 * atan(tan(radians(dog_camera_hfov_deg) / 2) * height / width)
            ),
        }
        if dog_camera_pitch_deg == 0.0:
            manifest["dog_camera"]["forward_axis_in_base"] = "+X"
    if views and sequence_metadata is not None and frame_range is None:
        from srb.cli.commands.agent_snapshot_video import encode_paired_videos

        manifest["videos"] = encode_paired_videos(
            output, sequence_metadata["fps"], samples
        )
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def collect_dog_pose_dataset(
    env: AnyEnv,
    sim_app: SimulationApp,
    *,
    scene: CaptureScene = DEFAULT_SCENE,
    output: Path,
    calibration: SnapshotCalibration,
    distances: Sequence[float],
    yaws: Sequence[float],
    settle_steps: int,
    warmup: int,
    export_skeleton: bool = True,
    render_scale: int = 1,
    surface_detail: dict | None = None,
    station_panorama: bool = False,
    apollo_dog_view: bool = False,
    dog_camera_pitch_deg: float = 0.0,
    dog_camera_hfov_deg: float = DOG_HORIZONTAL_FOV_DEG,
    preview: bool = False,
    writer_threads: int = 0,
) -> None:
    """Capture an image and pose with an optional skeleton per placement and light."""
    import torch

    from srb.cli.commands.agent_runtime import _settle_robots
    from srb.cli.commands.agent_snapshot_gait import dog_geometry
    from srb.utils.math import rpy_to_quat

    task = env.unwrapped
    robot = task.scene["robot"]
    drop_height = dog_geometry(robot.cfg.spawn.usd_path).drop_height
    terrain_path = _configure_fixed_camera(env, scene.station)
    set_sunlight = _sunlight_setter(env, scene.sun.angle_deg)

    ground_z = {
        distance: _terrain_height(terrain_path, 0.0, -distance)
        for distance in distances
    }
    joint_position = robot.data.default_joint_pos.torch.clone()
    joint_velocity = torch.zeros_like(joint_position)
    root_velocity = joint_position.new_zeros((1, 6))
    cases = list(product(distances, yaws, scene.sun.static))
    samples = []

    def prepare_frame(index: int) -> None:
        distance, yaw, (azimuth, elevation, intensity) = cases[index]
        if index % len(scene.sun.static) == 0:
            root_pose = joint_position.new_tensor(
                [
                    [
                        0.0,
                        -distance,
                        ground_z[distance] + drop_height,
                        *rpy_to_quat(0, 0, yaw),
                    ]
                ]
            )
            robot.reset()
            robot.write_root_pose_to_sim_index(root_pose=root_pose)
            robot.write_root_velocity_to_sim_index(root_velocity=root_velocity)
            robot.write_joint_state_to_sim_index(
                position=joint_position, velocity=joint_velocity
            )
            robot.actuators.target_command.set_position_index(value=joint_position)
            _settle_robots(env, sim_app, steps=settle_steps)

            # Align the settled pose to the requested XY while preserving height
            # above the local terrain. Small contact drift otherwise changes range.
            settled = robot.data.root_link_pose_w.torch.clone()
            x, y = settled[0, :2].tolist()
            settled[0, :2] = root_pose[0, :2]
            settled[0, 2] += ground_z[distance] - _terrain_height(terrain_path, x, y)
            robot.write_root_pose_to_sim_index(root_pose=settled)
            robot.write_root_velocity_to_sim_index(root_velocity=root_velocity)

        set_sunlight(azimuth, elevation, intensity)
        sample = _sample_record(
            index,
            len(cases),
            azimuth,
            elevation,
            intensity,
            export_skeleton=export_skeleton,
        )
        sample.update(
            target_horizontal_distance_m=distance,
            target_yaw_deg=yaw,
        )
        samples.append(sample)

    _capture_fixed_dataset(
        env,
        sim_app,
        scene=scene,
        output=output,
        count=len(cases),
        calibration=calibration,
        warmup=warmup,
        prepare_frame=prepare_frame,
        samples=samples,
        export_skeleton=export_skeleton,
        render_scale=render_scale,
        surface_detail=surface_detail,
        rock_clearings=[
            (0.0, -distance, scene.rocks.clearing_radius_m) for distance in ground_z
        ],
        station_panorama=station_panorama,
        apollo_dog_view=apollo_dog_view,
        dog_camera_pitch_deg=dog_camera_pitch_deg,
        dog_camera_hfov_deg=dog_camera_hfov_deg,
        preview=preview,
        writer_threads=writer_threads,
    )


def collect_dog_pose_sequence(
    env: AnyEnv,
    sim_app: SimulationApp,
    *,
    scene: CaptureScene = DEFAULT_SCENE,
    output: Path,
    calibration: SnapshotCalibration,
    count: int,
    fps: int,
    seed: int,
    warmup: int,
    start_xy: tuple[float, float] | None = None,
    motion_speed: float = 1.0,
    export_skeleton: bool = True,
    render_scale: int = 1,
    surface_detail: dict | None = None,
    station_panorama: bool = False,
    apollo_dog_view: bool = False,
    apollo_liftoff_s: float | None = None,
    apollo_dust_strength: float = 1.0,
    dog_camera_pitch_deg: float = 0.0,
    dog_camera_hfov_deg: float = DOG_HORIZONTAL_FOV_DEG,
    frame_range: tuple[int, int] | None = None,
    preview: bool = False,
    writer_threads: int = 0,
) -> None:
    """Render a full motion sequence or a half-open range of its global frame indices."""
    if apollo_liftoff_s is not None and (
        not apollo_dog_view or not 0 <= apollo_liftoff_s < (count - 1) / fps
    ):
        raise ValueError(
            "Apollo liftoff requires a paired capture with frames after ignition."
        )

    import torch

    from srb.cli.commands.agent_snapshot_gait import dog_geometry, scripted_pose
    from srb.utils.math import rpy_to_quat

    robot = env.unwrapped.scene["robot"]
    geometry = dog_geometry(robot.cfg.spawn.usd_path)
    terrain_path = _configure_fixed_camera(env, scene.station)
    set_sunlight = _sunlight_setter(env, scene.sun.angle_deg)
    rest_joints = robot.data.default_joint_pos.torch
    joint_velocity = torch.zeros_like(rest_joints)
    root_velocity = rest_joints.new_zeros((1, 6))
    rng = Random(seed)
    phase, sway, light_phase = (rng.uniform(0.0, tau) for _ in range(3))
    x_radius = rng.uniform(0.85, 1.25)
    y_radius = rng.uniform(1.0, 1.5)
    turn_rate = rng.choice((-1.0, 1.0)) * rng.uniform(0.36, 0.5)
    light_azimuth = rng.uniform(0.0, 360.0)
    # Preserve the original motion RNG stream even when sun settings change.
    if scene.sun.seed is not None:
        sun_rng = Random(scene.sun.seed)
        light_phase = sun_rng.uniform(0.0, tau)
        light_azimuth = sun_rng.uniform(0.0, 360.0)
    samples: list[dict] = []

    initial_sway = 2.0 * phase + sway
    initial_x = x_radius * cos(phase) + 0.12 * sin(initial_sway)
    initial_y = _PATH_CENTER_Y_M + y_radius * sin(phase) + 0.12 * cos(initial_sway)
    offset_x, offset_y = (0.0, 0.0)
    if start_xy is not None:
        offset_x = start_xy[0] - initial_x
        offset_y = start_xy[1] - initial_y

    def ground_height(x: float, y: float) -> float:
        return _terrain_height(terrain_path, x, y)

    def position_at_angle(angle: float) -> tuple[float, float]:
        sway_angle = 2.0 * angle + sway
        return (
            x_radius * cos(angle) + 0.12 * sin(sway_angle) + offset_x,
            _PATH_CENTER_Y_M
            + y_radius * sin(angle)
            + 0.12 * cos(sway_angle)
            + offset_y,
        )

    def prepare_frame(index: int) -> None:
        time_s = index / fps
        motion_time_s = time_s * motion_speed
        angle = phase + turn_rate * motion_time_s
        sway_angle = 2.0 * angle + sway
        x, y = position_at_angle(angle)
        vx = turn_rate * (-x_radius * sin(angle) + 0.24 * cos(sway_angle))
        vy = turn_rate * (y_radius * cos(angle) - 0.24 * sin(sway_angle))
        yaw = atan2(vy, vx)
        # Both the body and the gait run on motion time. Keeping stride length
        # in that same time base avoids extra sliding during stance.
        root_z, roll, pitch, angles = scripted_pose(
            geometry, (x, y), yaw, hypot(vx, vy), motion_time_s, ground_height
        )
        root_pose = rest_joints.new_tensor(
            [[x, y, root_z, *rpy_to_quat(roll, pitch, yaw, deg=False)]]
        )
        limits = robot.data.joint_pos_limits.torch[0:1]
        joint_position = rest_joints.new_tensor(
            [[angles[name] for name in robot.joint_names]]
        ).clamp(min=limits[..., 0], max=limits[..., 1])
        robot.write_root_pose_to_sim_index(root_pose=root_pose)
        robot.write_root_velocity_to_sim_index(root_velocity=root_velocity)
        robot.write_joint_state_to_sim_index(
            position=joint_position, velocity=joint_velocity
        )

        azimuth, elevation, intensity = scene.sun.sample(
            time_s, light_azimuth, light_phase
        )
        set_sunlight(azimuth, elevation, intensity)
        if preview or (frame_range is not None and index < frame_range[0]):
            return
        sample = _sample_record(
            index, count, azimuth, elevation, intensity, export_skeleton=export_skeleton
        )
        sample.update(
            time_s=time_s, target_world_xy_m=[x, y], target_yaw_deg=degrees(yaw)
        )
        samples.append(sample)

    # The curve repeats after one turn. Its root moves at most 0.11 m from
    # the nearest sampled centre, leaving room for feet and rock edges.
    sweep = min(tau, abs(turn_rate) * motion_speed * (count - 1) / fps)
    segments = max(1, ceil(sweep / 0.12))
    signed_sweep = copysign(sweep, turn_rate)
    rock_clearings = [
        (
            *position_at_angle(phase + signed_sweep * i / segments),
            scene.rocks.clearing_radius_m,
        )
        for i in range(segments + 1)
    ]
    _capture_fixed_dataset(
        env,
        sim_app,
        scene=scene,
        output=output,
        count=count,
        calibration=calibration,
        warmup=warmup,
        prepare_frame=prepare_frame,
        samples=samples,
        export_skeleton=export_skeleton,
        render_scale=render_scale,
        surface_detail=surface_detail,
        rock_clearings=rock_clearings,
        station_panorama=station_panorama,
        apollo_dog_view=apollo_dog_view,
        dog_camera_pitch_deg=dog_camera_pitch_deg,
        dog_camera_hfov_deg=dog_camera_hfov_deg,
        frame_range=frame_range,
        apollo_liftoff_s=apollo_liftoff_s,
        apollo_dust_strength=apollo_dust_strength,
        preview=preview,
        writer_threads=writer_threads,
        sequence_metadata={
            "fps": fps,
            "seed": seed,
            "motion": "scripted_kinematic",
            "motion_speed": motion_speed,
            "start_xy_world_m": start_xy
            if start_xy is not None
            else (initial_x, initial_y),
        },
    )
