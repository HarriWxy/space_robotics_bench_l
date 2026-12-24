"""Exercise panorama manifests and synchronized video export without Kit."""

import json
import shutil
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from srb.cli.commands import agent_runtime, agent_snapshot_rocks, agent_snapshot_video
from srb.cli.commands.agent_snapshot_dataset import (
    _capture_fixed_dataset,
    _sample_record,
)
from srb.cli.commands.agent_snapshot_parallel import _merge_group
from srb.cli.commands.agent_snapshot_settings import CaptureScene


@pytest.mark.parametrize("dynamic", [False, True])
def test_station_panorama_without_dog_view(tmp_path, monkeypatch, dynamic):
    from srb.cli.commands.agent_snapshot_panorama import bev_metadata, panorama_metadata

    size = (640, 360)
    scene = CaptureScene.model_validate(
        {
            "station": {"height_m": 6.5},
            "panorama": {"bev_size_m": 24.0, "bev_resolution_px": 512},
        }
    )
    cfg = SimpleNamespace(
        scene=SimpleNamespace(scenery=SimpleNamespace(prim_path="/World/Ground")),
        viewer=SimpleNamespace(eye=(0, 0, 6.5), lookat=(0, -4, 0)),
        _robot=SimpleNamespace(name=lambda: "lysd501"),
    )
    sample = _sample_record(0, 1, 0, 60, 1361, export_skeleton=False)

    def capture(*args, **kwargs):
        assert kwargs["station_panorama"] and kwargs["dog_view_directory"] is None
        assert kwargs["panorama_settings"] == scene.panorama
        assert kwargs["station_height_m"] == 6.5
        (tmp_path / sample["pose"]).write_text(
            json.dumps({"robots": [{"position_world_m": [0, -4, 0]}]})
        )

    def encode(output, fps, samples):
        assert output == tmp_path and fps == 12 and samples == [sample]
        return {f: f"{f}.mp4" for f in ("fixed_view", "panorama", "bev")}

    monkeypatch.setattr(agent_runtime, "_capture_snapshot", capture)
    monkeypatch.setattr(agent_snapshot_rocks, "dataset_rocks", lambda *_: nullcontext())
    monkeypatch.setattr(agent_snapshot_video, "encode_paired_videos", encode)
    _capture_fixed_dataset(
        SimpleNamespace(unwrapped=SimpleNamespace(cfg=cfg)),
        None,
        scene=scene,
        output=tmp_path,
        calibration=SimpleNamespace(image_size=size),
        count=1,
        warmup=1,
        prepare_frame=lambda _: None,
        samples=[sample],
        export_skeleton=False,
        render_scale=1,
        surface_detail=None,
        rock_clearings=[],
        apollo_dog_view=False,
        dog_camera_pitch_deg=0,
        dog_camera_hfov_deg=90,
        station_panorama=True,
        sequence_metadata={"fps": 12} if dynamic else None,
    )
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["station_panorama"] == panorama_metadata(size, scene.panorama)
    assert manifest["station_bev"] == bev_metadata(scene.panorama, 6.5)
    assert ("videos" in manifest) is dynamic
    assert "dog_camera" not in manifest
    for view in ("panorama", "bev"):
        assert manifest["samples"][0][f"{view}_pose"] == f"{view}/frame.pose.json"
        assert manifest["samples"][0][f"{view}_image"] == f"{view}/frame.png"
        assert manifest[f"station_{view}"]["valid_mask"] == f"{view}/valid.png"


def _shard(folder, index, *, liftoff=False):
    stem = f"frame_{index:06d}"
    projections = {
        "panorama": {"projection": "equirectangular", "width": 48, "height": 12},
        "bev": {"projection": "ground_plane_ipm", "width": 32, "height": 32},
    }
    sample = {"time_s": index / 12}
    manifest = {"samples": [sample]}
    views = ["", *projections]
    if liftoff:
        views.extend(["dog_view", "launch_view"])
        sample["apollo_ascent"] = {"time_s": sample["time_s"]}
    for view in views:
        (folder / view).mkdir(parents=True, exist_ok=True)
        prefix = f"{view}_" if view else ""
        image = Path(view) / f"{stem}.png"
        pose = Path(view) / f"{stem}.pose.json"
        sample[prefix + "image"] = str(image)
        sample[prefix + "pose"] = str(pose)
        label = {"image": image.name, "robots": [{"T_world_root": [index]}]}
        if liftoff:
            label["apollo_ascent"] = {
                **sample["apollo_ascent"],
                "T_camera_ascent": [view],
            }
        size = (16, 12)
        if view in projections:
            geometry = projections[view]
            geometry["valid_mask"] = f"{view}/valid.png"
            label.update(geometry)
            manifest[f"station_{view}"] = geometry
            size = (geometry["width"], geometry["height"])
            mask = Image.new("L", size, 255)
            mask.putpixel((0, 0), 0)
            mask.save(folder / geometry["valid_mask"])
        (folder / pose).write_text(json.dumps(label))
        Image.new("RGB", size, (index * 100, 0, 0)).save(folder / image)
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return index, index, index + 1, folder


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
@pytest.mark.parametrize("liftoff", [False, True])
def test_merge_panorama_and_encode_videos(tmp_path, liftoff):
    args = SimpleNamespace(
        fps=12,
        export_skeleton=False,
        station_panorama=True,
        apollo_dog_view=liftoff,
        apollo_liftoff_s=0 if liftoff else None,
    )
    shards = [_shard(tmp_path / str(i), i, liftoff=liftoff) for i in range(2)]
    output = tmp_path / "out"
    _merge_group(args, shards, Path("."), output)
    manifest = json.loads((output / "manifest.json").read_text())
    views = ["fixed_view", "panorama", "bev"]
    if liftoff:
        views.extend(["dog_view", "launch_view"])
    assert manifest["videos"] == {
        "fps": 12,
        "frame_count": 2,
        **{view: f"{view}.mp4" for view in views},
    }
    for view in views:
        assert (output / f"{view}.mp4").stat().st_size > 0
    for view in ("panorama", "bev"):
        with Image.open(output / manifest[f"station_{view}"]["valid_mask"]) as mask:
            assert mask.getpixel((0, 0)) == 0
            assert mask.getpixel((0, 1)) == 255
        for i, sample in enumerate(manifest["samples"]):
            assert sample["time_s"] == i / 12
            assert (output / sample[f"{view}_image"]).is_file()
            assert (output / sample[f"{view}_pose"]).is_file()


@pytest.mark.parametrize("view", ["panorama", "bev"])
@pytest.mark.parametrize("field", ["robots", "projection", "width", "image"])
def test_merge_rejects_mismatched_projection_label(tmp_path, field, view):
    args = SimpleNamespace(
        fps=12,
        export_skeleton=False,
        station_panorama=True,
        apollo_dog_view=False,
    )
    shard = _shard(tmp_path / "worker", 0)
    pose = tmp_path / "worker" / view / "frame_000000.pose.json"
    label = json.loads(pose.read_text())
    label[field] = [{"T_world_root": [1]}] if field == "robots" else "wrong"
    pose.write_text(json.dumps(label))
    with pytest.raises(ValueError, match="disagree"):
        _merge_group(args, [shard], Path("."), tmp_path / "out")


@pytest.mark.parametrize("view", ["panorama", "bev"])
@pytest.mark.parametrize("failure", ["missing", "size", "nonbinary", "different"])
def test_merge_rejects_invalid_station_masks(tmp_path, view, failure):
    args = SimpleNamespace(
        fps=12, export_skeleton=False, station_panorama=True, apollo_dog_view=False
    )
    shards = [_shard(tmp_path / str(i), i) for i in range(2)]
    mask = tmp_path / "1" / view / "valid.png"
    if failure == "missing":
        mask.unlink()
    elif failure == "size":
        Image.new("L", (1, 1)).save(mask)
    else:
        with Image.open(mask) as image:
            image.putpixel((0, 0), 127 if failure == "nonbinary" else 255)
            image.save(mask)
    with pytest.raises(ValueError, match="mask"):
        _merge_group(args, shards, Path("."), tmp_path / "out")
