"""Check station panorama selection and publication without starting Kit."""

import json
import sys
from pathlib import Path

import pytest

import collect_dog_pose_dataset as collector
from srb.cli.commands.agent_snapshot_parallel import _worker_options


def test_panorama_preset_cli_and_workers(tmp_path, monkeypatch):
    config = tmp_path / "capture.yaml"
    monkeypatch.setattr(collector, "_DEFAULT_CAPTURE_CONFIG", config)
    monkeypatch.setattr(collector.shutil, "which", lambda name: f"/usr/bin/{name}")
    camera = tmp_path / "camera.json"
    camera.write_text(
        json.dumps(
            {
                "width": 640,
                "height": 480,
                "K": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
                "distortion_coefficients": [0] * 5,
            }
        )
    )

    def parse(*options):
        monkeypatch.setattr(sys, "argv", ["collect_dog_pose_dataset.py", *options])
        return collector._parse_args()

    preset = "calibration: camera.json\noutput: frames\ndynamic_frames: 2\n"
    config.write_text(preset)
    assert not parse().station_panorama
    assert parse("--station-panorama").station_panorama
    config.write_text(
        preset
        + "station_panorama: true\nparallel_gpus: [0, 1]\n"
        + "scene:\n  panorama:\n    pitch_up_deg: -48\n    bev_size_m: 24\n"
        + "    bev_resolution_px: 512\n"
    )
    assert not parse("--no-station-panorama").station_panorama
    parent = parse()
    assert parent.station_panorama and not parent.apollo_dog_view
    config.write_text(preset)
    worker = parse(
        *_worker_options(parent.capture_argv),
        "--worker-frame-range",
        "1",
        "2",
        "--output",
        str(tmp_path / "worker"),
    )
    assert worker.station_panorama
    assert worker.scene.panorama == parent.scene.panorama
    assert worker.scene.panorama.pitch_up_deg == -48
    assert worker.scene.panorama.bev_size_m == 24
    assert worker.scene.panorama.bev_resolution_px == 512
    with pytest.raises(SystemExit):
        parse("--station-panorama", "--lunar-overview", "--check-config")


@pytest.mark.parametrize(
    ("group", "stem"), [(".", "frame"), ("group_001", "frame_000003")]
)
def test_replace_removes_only_manifest_panorama_files(tmp_path, group, stem):
    output = tmp_path / "old"
    folder = output / group
    (folder / "panorama").mkdir(parents=True)
    sample = {
        "panorama_image": f"panorama/{stem}.png",
        "panorama_pose": f"panorama/{stem}.pose.json",
    }
    videos = {"panorama": "panorama.mp4"}
    for name in [*sample.values(), *videos.values()]:
        (folder / name).write_bytes(b"old")
    (folder / "manifest.json").write_text(
        json.dumps({"samples": [sample], "videos": videos})
    )
    custom = folder / "panorama/frame_000007.png"
    custom.write_bytes(b"user")
    staging = tmp_path / "new"
    staging.mkdir()
    (staging / "manifest.json").write_text("{}")
    collector._replace_capture(staging, output, None)
    for name in [*sample.values(), *videos.values()]:
        assert not (folder / name).exists()
    assert custom.read_bytes() == b"user"


@pytest.mark.parametrize("group", [".", "group_000"])
def test_replace_removes_listed_bev_and_masks(tmp_path, group):
    output, staging = tmp_path / "old", tmp_path / "new"
    folder = output / group
    sample = {"bev_image": "bev/frame.png", "bev_pose": "bev/frame.pose.json"}
    manifest = {
        "samples": [sample],
        "videos": {"bev": "bev.mp4"},
        "station_bev": {"valid_mask": "bev/valid.png"},
        "station_panorama": {"valid_mask": "panorama/valid.png"},
    }
    for name in [*sample.values(), "bev/valid.png", "panorama/valid.png", "bev.mp4"]:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"old")
    (folder / "manifest.json").write_text(json.dumps(manifest))
    custom = folder / "bev/frame_000001.png"
    custom.write_bytes(b"user")
    staging.mkdir()
    (staging / "manifest.json").write_text("{}")
    collector._replace_capture(staging, output, None)
    assert list(custom.parent.iterdir()) == [custom]
    assert custom.read_bytes() == b"user"
    assert not (folder / "panorama").exists()
    assert not (folder / "bev.mp4").exists()


def test_previous_capture_skips_linked_views_and_invalid_mask_paths(tmp_path):
    output = tmp_path / "capture"
    (output / "panorama").mkdir(parents=True)
    (output / "panorama/valid.png").write_bytes(b"user")
    (output / "valid.png").write_bytes(b"user")
    (output / "bev").symlink_to(tmp_path, target_is_directory=True)
    (tmp_path / "valid.png").write_bytes(b"user")
    manifest = {
        "samples": [{"panorama_image": "panorama/../valid.png"}],
        "station_bev": {"valid_mask": "bev/valid.png"},
        "station_panorama": {"valid_mask": "panorama/../../valid.png"},
    }
    (output / "manifest.json").write_text(json.dumps(manifest))
    assert collector._previous_capture_files(output) == {Path("manifest.json")}


@pytest.mark.parametrize(
    "name",
    [
        "panorama.mp4",
        "panorama/frame.png",
        "panorama/frame_000001.pose.json",
        "panorama/valid.png",
        "bev.mp4",
        "bev/frame.png",
        "bev/frame_000001.pose.json",
        "bev/valid.png",
    ],
)
def test_replace_refuses_unlisted_panorama_collisions(tmp_path, name):
    output, staging = tmp_path / "old", tmp_path / "new"
    for root, content in ((output, b"user"), (staging, b"render")):
        (root / name).parent.mkdir(parents=True)
        (root / name).write_bytes(content)
        (root / "manifest.json").write_text("{}")
    with pytest.raises(FileExistsError):
        collector._replace_capture(staging, output, None)
    assert (output / name).read_bytes() == b"user"
