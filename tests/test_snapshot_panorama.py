"""Check panorama rays, camera order, coverage and all three seams without Kit."""

import numpy as np
import pytest

from srb.cli.commands.agent_snapshot_panorama import StationPanorama, panorama_metadata
from srb.cli.commands.agent_snapshot_settings import PanoramaSettings


def _rig(size=(480, 270), scale=1, **kwargs):
    settings = PanoramaSettings(bev_resolution_px=192, **kwargs)
    rig = StationPanorama((2, 1, 5), (2, -6, 0), size, scale, settings=settings)
    w, h = rig.render_size
    f = w / (2 * np.tan(np.deg2rad(settings.horizontal_fov_deg / 2)))
    assert h % 2 == 0
    assert abs(h - 2 * f * np.tan(np.deg2rad(settings.vertical_fov_deg / 2))) <= 1
    k = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    return rig, [(pose, k) for pose in rig.sources]


def _colors(rays):
    return np.rint(127.5 * (1 + rays)).astype(np.uint8)


@pytest.mark.parametrize("size,scale", [((480, 270), 1), ((320, 100), 2)])
def test_recover_world_direction_at_every_pixel(size, scale):
    rig, cameras = _rig(size, scale)
    w, h = rig.render_size
    rows, cols = np.indices((h, w))
    pixels = np.stack((cols + 0.5, rows + 0.5, np.ones_like(cols)), axis=-1)
    frames = []
    for (pose, k), yaw in zip(cameras, (-120, 0, 120), strict=True):
        np.testing.assert_allclose(np.linalg.inv(pose)[:3, 3], [2, 1, 5])
        x, y, z = pose[2, :3]
        assert np.degrees(np.arctan2(-x, -y)) == pytest.approx(yaw)
        assert np.degrees(np.arcsin(z)) == pytest.approx(-55)
        rays = pixels @ np.linalg.inv(k).T @ pose[:3, :3]
        frames.append(_colors(rays / np.linalg.norm(rays, axis=2, keepdims=True)))
    image = rig.stitch(frames, cameras)
    width = size[0] * 2
    height = 2 * round(width * 70 / 720)
    assert image.shape == (height, width, 3)
    rows, cols = np.indices((height, width))
    az = np.deg2rad(-180 + 360 * (cols + 0.5) / width)
    el = np.deg2rad(-20 - 70 * (rows + 0.5) / height)
    # Facing world -Y: right is -X, and up is +Z.
    expected = np.stack(
        (-np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)), axis=-1
    )
    np.testing.assert_allclose(image, _colors(expected), atol=1)
    assert rig.valid_mask("panorama").min() == 255

    bev = rig.stitch(frames, cameras, view="bev")
    assert rig.valid_mask("bev").min() == 255
    rows, cols = np.indices((192, 192))
    rays = np.stack(
        ((95.5 - cols) * 20 / 192, (rows - 95.5) * 20 / 192, np.full_like(rows, -5)),
        axis=-1,
    )
    expected = rays / np.linalg.norm(rays, axis=2, keepdims=True)
    np.testing.assert_allclose(bev, _colors(expected), atol=1)
    np.testing.assert_allclose(rig.bev_from_world @ [2, -6, 0, 1], [0, -7, 5, 1])


def test_feather_wraps_without_gaps_or_dark_bands():
    rig, cameras = _rig()
    frames = [
        np.full((*rig.render_size[::-1], 4), color, np.uint8)
        for color in [(240, 0, 0, 255), (0, 240, 0, 255), (0, 0, 240, 255)]
    ]
    image = rig.stitch(frames, cameras)
    assert np.all(image.sum(axis=2) == 240)
    np.testing.assert_array_equal(image[0, 160::320], 240 * np.eye(3))
    for seam in (0, 320, 640):
        assert np.count_nonzero(image[0, seam]) == 2
    delta = image.astype(int) - np.roll(image, 1, axis=1)
    assert np.abs(delta).max() < 24
    for frame in frames:
        frame.fill(42)
    assert np.all(rig.stitch(frames, cameras) == 42)


def test_validity_masks_exclude_blind_spots_and_normalize_single_camera():
    rig, cameras = _rig(pitch_up_deg=-27.5)
    frames = [np.full((*rig.render_size[::-1], 3), 187, np.uint8)] * 3
    for view in ("panorama", "bev"):
        image = rig.stitch(frames, cameras, view=view)
        mask = rig.valid_mask(view)
        assert set(np.unique(mask)) == {0, 255}
        assert np.all(image[mask == 0] == 0)
        assert np.all(image[mask == 255] == 187)
    assert mask[96, 96] == 0
    assert mask[24, 96] == 255


def test_independent_fovs_and_scaled_ground_footprint():
    rig, cameras = _rig(horizontal_fov_deg=90, vertical_fov_deg=60, bev_size_m=30)
    assert rig.metadata["elevation_deg_top_to_bottom"] == [-25, -85]
    assert rig.bev["meters_per_pixel"] == 30 / 192
    rig.prepare(cameras)
    mask = rig.valid_mask("bev")
    # The forward camera sees the reference plane from 5/tan(85°) to
    # 5/tan(25°) metres. Closer and farther points must both be invalid.
    assert mask[95, 96] == 0
    assert mask[64, 96] == 255
    assert mask[0, 96] == 0
    assert rig.valid_mask("panorama")[0, 320] == 0


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("horizontal_fov_deg", 180),
        ("vertical_fov_deg", 0),
        ("pitch_up_deg", -91),
        ("bev_size_m", -1),
        ("bev_resolution_px", 0),
    ],
)
def test_invalid_panorama_settings(key, value):
    with pytest.raises(ValueError, match=key):
        PanoramaSettings.model_validate({key: value})


def test_invalid_source_cameras_fail_instead_of_silent_gaps():
    metadata = panorama_metadata((1920, 1080))
    assert (metadata["width"], metadata["height"]) == (3840, 746)
    assert metadata["source_horizontal_fov_deg"] == 120
    assert metadata["source_vertical_fov_deg"] == 70
    rig, cameras = _rig()
    frames = [np.zeros((*rig.render_size[::-1], 3), np.uint8)] * 3
    with pytest.raises(ValueError, match="three"):
        rig.stitch(frames[:2], cameras[:2])
    with pytest.raises(ValueError, match="pose"):
        rig.stitch(frames, cameras[::-1])
    cameras[0][1][0, 0] *= 2
    with pytest.raises(ValueError, match="cover"):
        rig.stitch(frames, cameras)
