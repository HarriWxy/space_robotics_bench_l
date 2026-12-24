"""Exercise capture presets and measured ground selection before starting Isaac Sim."""

import json
import sys

import numpy as np
import pytest

import collect_dog_pose_dataset as collector
from srb.cli.commands.agent_snapshot_parallel import _worker_options


@pytest.fixture
def parse_cli(tmp_path, monkeypatch):
    calibration = tmp_path / "camera.json"
    calibration.write_text(
        json.dumps(
            {
                "width": 640,
                "height": 480,
                "K": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
                "distortion_coefficients": [0] * 5,
            }
        )
    )
    monkeypatch.setattr(collector, "_DEFAULT_CAPTURE_CONFIG", tmp_path / "capture.yaml")
    monkeypatch.setattr(
        collector,
        "_DEFAULT_GROUND_PATCH_CONFIG",
        tmp_path / "dog" / "ground_patches.yaml",
    )

    def parse(*options: str):
        monkeypatch.setattr(sys, "argv", ["collect_dog_pose_dataset.py", *options])
        return collector._parse_args()

    return parse


@pytest.fixture
def capture(tmp_path, parse_cli):
    config = tmp_path / "dog" / "ground_patches.yaml"
    config.parent.mkdir()
    for index, name in enumerate(("fine", "coarse")):
        np.savez(
            tmp_path / f"{name}.npz",
            height_m=np.zeros((4, 4), dtype=np.float32),
            texel_size_m=0.005,
            center_xy_m=[index, 0],
            source=name,
        )

    def parse(*options: str):
        return parse_cli("--calibration", str(tmp_path / "camera.json"), *options)

    return config, parse


def test_short_capture_and_preview_use_preset_with_cli_overrides(tmp_path, parse_cli):
    (tmp_path / "capture.yaml").write_text(
        "calibration: camera.json\noutput: runs/trial_{timestamp}\n"
        "parallel_gpus: [1, 0]\ndynamic_frames: 360\nstart_xy: [0, -7.5]\n"
        "motion_speed: 0.5\nno_skeleton: true\n"
    )
    capture = parse_cli()
    assert capture.output.parent == tmp_path / "runs"
    assert capture.output.name.startswith("trial_") and "{" not in capture.output.name
    assert capture.start_xy == [0, -7.5] and not capture.export_skeleton
    assert capture.parallel_gpus == [1, 0] and capture.motion_speed == 0.5
    preview = parse_cli("--preview")
    assert preview.output is None and preview.device == "cuda:1"
    assert preview.parallel_gpus == [1]
    short = parse_cli("--dynamic-frames=3", "--device", "cuda:2", "--motion-speed", "1")
    assert short.dynamic_frames == 3 and short.motion_speed == 1
    assert short.device == "cuda:2" and short.parallel_gpus is None


def test_static_fixed_view_ignores_inactive_preset_controls(tmp_path, parse_cli):
    (tmp_path / "capture.yaml").write_text(
        "calibration: camera.json\noutput: grid\nparallel_gpus: [0, 1]\n"
        "dynamic_frames: null\nstart_xy: [0, -7.5]\nmotion_speed: 0.5\n"
        "apollo_dog_view: false\ndog_camera_pitch: 12\n"
        "reference_surface: false\nground_chip_density: 12\n"
    )
    args = parse_cli()
    assert args.start_xy is None and args.parallel_gpus == [0]
    assert not args.apollo_dog_view and not args.reference_surface


def test_liftoff_requires_a_paired_sequence_with_post_launch_samples(
    tmp_path, parse_cli
):
    (tmp_path / "capture.yaml").write_text(
        "calibration: camera.json\noutput: run\napollo_dog_view: true\n"
        "dynamic_frames: 25\nfps: 12\napollo_liftoff_s: 1.5\n"
    )
    parent = parse_cli("--apollo-liftoff-s", "0", "--apollo-dust-strength", "0")
    worker = parse_cli(
        *_worker_options(parent.capture_argv),
        "--worker-frame-range",
        "12",
        "25",
        "--output",
        str(tmp_path / "worker"),
    )
    assert worker.apollo_liftoff_s == 0 and worker.apollo_dust_strength == 0
    with pytest.raises(SystemExit):
        parse_cli("--apollo-liftoff-s", "2")
    with pytest.raises(SystemExit):
        parse_cli("--apollo-dust-strength", "-1")
    with pytest.raises(SystemExit):
        parse_cli(
            "--calibration",
            str(tmp_path / "camera.json"),
            "--check-config",
            "--apollo-liftoff-s",
            "0",
        )


def test_workers_keep_parent_preset_after_file_changes(tmp_path, parse_cli):
    config = tmp_path / "custom.yaml"
    config.write_text(
        "calibration: camera.json\noutput: runs\nparallel_gpus: [0, 1]\n"
        "dynamic_frames: 10\nseed: 17\n"
        "scene:\n  ground:\n    layers: [[0.8, 0.052, 0.012]]\n"
        "    mid_detail_strength: 0.7\n    material_blend_m: 5.5\n"
        "    patch_blend_m: 0.6\n"
        "    crater_material_strength: 0.9\n    soil_variation_strength: 0.65\n"
        "    mid_relief_strength: 0.65\n    mid_rock_density: 0.035\n"
        "    chips: {seed: 1234}\n  rocks: {plain_count: 42}\n"
        "  sun: {fixed: true, azimuth_deg: 24, intensity: 1500}\n"
    )
    parent = parse_cli("--config", str(config), "--dynamic-frames", "4")
    config.write_text("seed: 99")
    worker = parse_cli(
        *_worker_options(parent.capture_argv),
        "--worker-frame-range",
        "2",
        "4",
        "--device",
        "cuda:1",
        "--output",
        str(tmp_path / "shard"),
    )
    assert worker.seed == 17 and worker.dynamic_frames == 4
    assert worker.scene.ground.layers == ((0.8, 0.052, 0.012),)
    assert worker.scene.ground.mid_detail_strength == 0.7
    assert worker.scene.ground.mid_relief_strength == 0.65
    assert worker.scene.ground.mid_rock_density == 0.035
    assert worker.scene.ground.material_blend_m == 5.5
    assert worker.scene.ground.patch_blend_m == 0.6
    assert worker.scene.ground.crater_material_strength == 0.9
    assert worker.scene.ground.soil_variation_strength == 0.65
    assert worker.scene.ground.chips.seed == 1234
    assert worker.scene.rocks.plain_count == 42
    assert worker.scene.sun.sample(123, 30, 0.8) == (24, 42, 1500)
    assert worker.device == "cuda:1" and worker.parallel_gpus is None
    assert worker.output == tmp_path / "shard"


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ("dynmaic_frames: 12", "dynmaic_frames"),
        ("no_skeleton: 'false'", "no_skeleton"),
        ("start_xy: [0, --overwrite]", "start_xy"),
        ("fps: -1", "--fps"),
        ("overwrite: true", "overwrite"),
        ("scene: {ground: {seed: true}}", "ground.seed"),
        ("scene: {ground: {mid_detail_strength: 1.1}}", "ground.mid_detail_strength"),
        ("scene: {ground: {mid_relief_strength: 1.1}}", "ground.mid_relief_strength"),
        ("scene: {ground: {mid_rock_density: -0.1}}", "ground.mid_rock_density"),
        ("scene: {ground: {patch_blend_m: -0.1}}", "ground.patch_blend_m"),
        (
            "scene: {ground: {crater_material_strength: 1.1}}",
            "ground.crater_material_strength",
        ),
        (
            "scene: {ground: {soil_variation_strength: -0.1}}",
            "ground.soil_variation_strength",
        ),
        ("scene: {ground: {material_blend_m: 0}}", "ground.material_blend_m"),
        ("scene: {ground: {material_blend_m: 24}}", "ground.material_blend_m"),
        ("scene: {ground: {layers: [[0, 0.2, 0.1]]}}", "ground.layers"),
        ("scene: {ground: {materials: {ground_gray: [1, 0.2]}}}", "ground_gray"),
        ("scene: {sun: {elevation_deg: 85}}", "elevation_deg"),
        ("scene: {rocks: {fragment_width_m: [0.2, 0.5]}}", "fragment_width_m"),
    ],
)
def test_invalid_preset_stops_before_launch(
    tmp_path, parse_cli, capsys, entry, message
):
    (tmp_path / "capture.yaml").write_text(
        f"calibration: camera.json\noutput: run\n{entry}\n"
    )
    with pytest.raises(SystemExit) as error:
        parse_cli()
    assert error.value.code == 2
    assert message in capsys.readouterr().err.split("error: ")[-1]


def test_auto_patches_apply_in_config_order_only_on_reference_surface(capture):
    config, parse = capture
    assert parse("--preview", "--reference-surface").measured_ground_patch is None
    config.write_text("patches:\n  - ../coarse.npz\n  - ../fine.npz\n")
    assert parse("--preview").measured_ground_patch is None
    args = parse("--preview", "--reference-surface")
    assert [p.source for p in args.measured_ground_patch] == ["coarse", "fine"]
    config.write_text("patches:\n  # - ../fine.npz\n")
    assert parse("--preview", "--reference-surface").measured_ground_patch is None


def test_palette_override_survives_worker_launch_and_leaves_npz_intact(
    capture, tmp_path, parse_cli
):
    config, parse = capture
    config.write_text(
        "patches:\n  - path: ../fine.npz\n    soil_rgb_gain: [0.9, 0.99, 1.1]\n"
        "  - ../coarse.npz\n"
    )
    parent = parse(
        "--output",
        str(tmp_path / "parent"),
        "--reference-surface",
        "--ground-patch-config",
        str(config),
        "--dynamic-frames",
        "4",
    )
    # A later user's changes must not silently alter a GPU worker's palette.
    config.write_text("patches: []")
    snapshot = tmp_path / "snapshot.yaml"
    argv = _worker_options(
        parent.capture_argv, patch_manifest=snapshot, patch_inputs=parent.patch_inputs
    )
    worker = parse_cli(
        *argv, "--output", str(tmp_path / "worker"), "--worker-frame-range", "2", "4"
    )
    fine, coarse = worker.measured_ground_patch
    assert fine.soil_rgb_gain == (0.9, 0.99, 1.1)
    assert fine.exposed_rgb_gain == coarse.soil_rgb_gain == (1, 1, 1)
    manual = parse(
        "--preview",
        "--reference-surface",
        "--measured-ground-patch",
        str(tmp_path / "fine.npz"),
    )
    assert manual.measured_ground_patch.soil_rgb_gain == (1, 1, 1)


def test_explicit_selection_bypasses_broken_default(capture, tmp_path):
    config, parse = capture
    config.write_text("patches: [missing.npz]")
    base = [
        "--reference-surface",
        "--output",
        str(tmp_path / "out"),
        "--dynamic-frames",
        "2",
    ]
    disabled = parse(*base, "--no-measured-ground")
    assert disabled.measured_ground_patch is None
    assert disabled.motion_speed == 0.8
    manual = parse(*base, "--measured-ground-patch", str(tmp_path / "fine.npz"))
    assert manual.measured_ground_patch.source == "fine"
    other = tmp_path / "custom.yaml"
    other.write_text("patches: [coarse.npz]")
    assert (
        parse(*base, "--ground-patch-config", str(other)).measured_ground_patch.source
        == "coarse"
    )


def test_empty_worker_selection_cannot_reactivate_local_manifest(
    capture, tmp_path, parse_cli
):
    config, parse = capture
    parent = parse(
        "--reference-surface",
        "--no-measured-ground",
        "--check-config",
    )
    config.write_text("patches: [../fine.npz]")
    argv = _worker_options(
        parent.capture_argv,
        patch_manifest=tmp_path / "frozen.yaml",
        patch_inputs=parent.patch_inputs,
    )
    worker = parse_cli(*argv)
    assert not worker.patch_inputs and worker.measured_ground_patch is None


def test_check_config_lists_effective_optional_inputs_without_capture(
    capture, capsys, monkeypatch, tmp_path
):
    import yaml

    from srb.cli.commands import agent_snapshot_gltf

    monkeypatch.setattr(
        agent_snapshot_gltf, "discover_ground_materials", lambda **_: ()
    )
    config, parse = capture
    config.write_text("patches: [../fine.npz]")
    preset = tmp_path / "inspect.yaml"
    preset.write_text(
        "calibration: camera.json\nreference_surface: true\noutput: unused\n"
    )
    args = parse("--config", str(preset), "--check-config")
    collector._print_config(args)
    result = yaml.safe_load(capsys.readouterr().out)
    assert result["patch_count"] == 1
    assert result["patches"][0]["path"] == str(tmp_path / "fine.npz")
    assert result["ground_patch_config"] == str(config)
    assert result["enabled_materials"] == []
    assert result["missing_materials"] == ["ground_grey", "rocks_ground_09"]
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ("patches: ../fine.npz", "patches"),
        ("patches: [../fine.npz, missing.npz]", "missing.npz"),
        ("patches: [../fine.npz, ../fine.npz]", "overlap"),
        (
            "patches: [{path: ../fine.npz, exposed_rgb_gain: [0.9, -0.1, 1]}]",
            "exposed_rgb_gain",
        ),
    ],
)
def test_bad_patch_selection_fails_before_capture(capture, capsys, data, message):
    config, parse = capture
    config.write_text(data)
    with pytest.raises(SystemExit) as error:
        parse("--preview", "--reference-surface")
    assert error.value.code == 2
    assert message in capsys.readouterr().err.split("error: ")[-1]


def test_replace_capture_preserves_unlisted_launch_files(tmp_path):
    previous = tmp_path / "previous"
    images = previous / "launch_view"
    images.mkdir(parents=True)
    (images / "frame_000001.png").write_bytes(b"capture")
    (images / "frame_000002.png").write_bytes(b"custom")
    (previous / "launch_view.mp4").write_bytes(b"user edit")
    (previous / "manifest.json").write_text(
        json.dumps({"samples": [{"launch_view_image": "launch_view/frame_000001.png"}]})
    )
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "launch_view.mp4").write_bytes(b"new")
    with pytest.raises(FileExistsError):
        collector._replace_capture(staging, previous, None)
    assert (images / "frame_000001.png").is_file()
    (staging / "launch_view.mp4").unlink()
    (staging / "manifest.json").write_text("{}")
    collector._replace_capture(staging, previous, None)
    assert not (images / "frame_000001.png").exists()
    assert (images / "frame_000002.png").read_bytes() == b"custom"
    assert (previous / "launch_view.mp4").read_bytes() == b"user edit"
