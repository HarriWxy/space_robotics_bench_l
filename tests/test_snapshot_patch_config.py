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


def test_workers_keep_parent_preset_after_file_changes(tmp_path, parse_cli):
    config = tmp_path / "custom.yaml"
    config.write_text(
        "calibration: camera.json\noutput: runs\nparallel_gpus: [0, 1]\n"
        "dynamic_frames: 10\nseed: 17\n"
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


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ("patches: ../fine.npz", "patches"),
        ("patches: [../fine.npz, missing.npz]", "missing.npz"),
        ("patches: [../fine.npz, ../fine.npz]", "overlap"),
    ],
)
def test_bad_patch_selection_fails_before_capture(capture, capsys, data, message):
    config, parse = capture
    config.write_text(data)
    with pytest.raises(SystemExit) as error:
        parse("--preview", "--reference-surface")
    assert error.value.code == 2
    assert message in capsys.readouterr().err.split("error: ")[-1]
