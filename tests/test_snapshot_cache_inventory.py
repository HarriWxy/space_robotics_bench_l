"""A terrain inventory must preserve captured and unpublished scenes."""

import json

import pytest

from analysis.audit_dog_pose_cache import audit, markdown
from srb.utils.publication import GenerationPublication


def _publish(entry):
    def build(staging):
        (staging / "surface_detail").mkdir()
        for member in members:
            (staging / member).write_bytes(b"{}")

    members = [
        "terrain.usdc",
        "surface.json",
        "surface_detail/albedo.png",
        "surface_detail/normal.png",
    ]
    return GenerationPublication(entry).publish(build, required_members=members).path


def test_cache_inventory_distinguishes_replay_links_and_records(tmp_path):
    cache = tmp_path / "dog_pose_terrain"
    logs = tmp_path / "logs"
    logs.mkdir()
    scenes = [_publish(cache / (k * 64)) for k in "abcd"]
    (logs / "manifest.json").write_text(
        json.dumps(
            {
                "lunar_surface_detail": {
                    "cached_terrain_usd": str(scenes[0] / "terrain.usdc")
                }
            }
        )
    )
    (logs / "surface_detail").symlink_to(
        scenes[1] / "surface_detail", target_is_directory=True
    )
    (logs / "trial.txt").write_text(str(scenes[2] / "terrain.usdc"))
    before = {p: p.lstat().st_mtime_ns for p in tmp_path.rglob("*")}
    rows = audit(cache, [logs])
    assert [r["group"] for r in rows] == ["keep", "keep", "recorded", "unused"]
    assert rows[1]["references"]["links"] == [str(logs / "surface_detail")]
    assert str(cache / ("d" * 64)) in markdown(rows)
    assert before == {p: p.lstat().st_mtime_ns for p in tmp_path.rglob("*")}
    with pytest.raises(FileNotFoundError):
        audit(cache, [logs, tmp_path / "missing"])


def test_cache_inventory_excludes_busy_modified_and_symlinked_entries(tmp_path):
    cache = tmp_path / "dog_pose_terrain"
    logs = tmp_path / "logs"
    logs.mkdir()
    a, b, c, d, e, f = (cache / (key * 64) for key in "abcdef")
    _publish(a)
    (cache / f".{a.name}.surface.lock").touch()
    (_publish(b) / "notes.txt").write_text("Keep me")
    c.symlink_to(logs, target_is_directory=True)
    _publish(d)
    (d / "current.json").write_text("{")
    (_publish(e) / "terrain.usdc").write_bytes(b"changed size")
    _publish(f)
    _publish(f)
    assert [r["group"] for r in audit(cache, [logs])] == ["inspect"] * 6
