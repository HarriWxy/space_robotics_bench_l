"""Check the metric, optical and placement properties of near-field soil detail."""

import cv2
import numpy as np
import pytest

from srb.cli.commands.agent_snapshot_gltf import GroundMaterial, _slopes
from srb.cli.commands.agent_snapshot_measured import MeasuredGroundPatch
from srb.cli.commands.agent_snapshot_regolith import (
    add_soil_texture,
    blend_soil_zones,
    crater_deposit,
)
from srb.cli.commands.agent_snapshot_settings import GroundSettings
from srb.cli.commands.agent_snapshot_surface import _make_detail_maps


def test_crater_zones_change_matched_channels_and_preserve_masked_soil():
    y, x = np.mgrid[-128:128, -128:128].astype(np.float32)
    radius = np.hypot(x, y) / 80
    deposits = crater_deposit(radius, np.clip(0.5 + x / 80, 0, 1))
    ground = GroundSettings(crater_material_strength=1)

    def blend():
        brightness = np.full_like(radius, 120)
        roughness = np.full(radius.shape, 215, dtype=np.uint8)
        material = np.full_like(radius, 0.5)
        cover = material.copy()
        fade = np.ones_like(radius)
        fade[:80] = 0
        zones = blend_soil_zones(
            brightness, roughness, material, cover, deposits, fade, 0.01, ground
        )
        return zones, brightness, roughness, material, cover

    result = blend()
    for image, again, value in zip(
        result, blend(), [0, 120, 215, 0.5, 0.5], strict=True
    ):
        np.testing.assert_array_equal(image, again)
        np.testing.assert_array_equal(image[:80], value)
    zones, brightness, roughness, material, cover = result
    floor = radius < 0.3
    rim = (radius > 0.85) & (radius < 1.2)
    assert zones[floor].mean() < -0.8
    assert zones[rim & (x > 0)].mean() > 2 * zones[rim & (x < 0)].mean()
    for image in (brightness, material, cover):
        assert image[floor].mean() < image[rim].mean()
    assert roughness[floor].mean() > roughness[rim].mean()
    assert np.all((cover >= 0) & (cover <= 1))


def test_ground_normal_encoding_preserves_slope_and_zero_grade(tmp_path):
    """Re-encoding a repeating normal field as sRGB should not tilt a gravel strip."""
    y, x = np.mgrid[:256, :256] * (2 * np.pi / 256)
    normals = np.stack((np.ones_like(x), 0.3 * np.cos(y), 0.4 * np.sin(x)), axis=-1)
    codes = 0.5 + 0.5 * normals / np.linalg.norm(normals, axis=-1, keepdims=True)
    srgb = np.where(
        codes <= 0.0031308, codes * 12.92, 1.055 * codes ** (1 / 2.4) - 0.055
    )
    slopes = []
    for name, image in (("linear", codes), ("srgb", srgb)):
        path = tmp_path / f"{name}.png"
        assert cv2.imwrite(str(path), np.rint(255 * image).astype(np.uint8))
        material = GroundMaterial(name, "debris_belt", 2.4, path, path, path, path)
        slopes.append(_slopes(material, 32))
    np.testing.assert_allclose(slopes[0], slopes[1], atol=0.02)
    np.testing.assert_allclose(np.mean(slopes, axis=(-2, -1)), 0, atol=1e-6)
    np.testing.assert_allclose(
        np.ptp(slopes, axis=(-2, -1)), [[0.8, 0.6]] * 2, atol=0.025
    )


def _sample() -> MeasuredGroundPatch:
    y, x = np.mgrid[:320, :320].astype(np.float32) * 0.006
    pattern = 0.07 * np.sin(35 * x + 12 * y)
    return MeasuredGroundPatch(0.02 * pattern, 0.006, np.zeros(2), "test", 1 + pattern)


def test_zoning_changes_three_optical_maps_but_neither_mesh_grid(monkeypatch):
    from srb.cli.commands import agent_snapshot_fragments

    monkeypatch.setattr(
        agent_snapshot_fragments, "add_embedded_fragments", lambda *_: None
    )

    def bake(**settings):
        return _make_detail_maps(
            np.full((32, 32, 3), 120, np.uint8),
            np.full((32, 32, 3), [255, 128, 128], np.uint8),
            np.zeros(2),
            np.ones(2),
            patch_min_xy=(-12, -12),
            patch_max_xy=(12, 12),
            reference_style=True,
            close_up=True,
            measured_patch=_sample(),
            ground_relief_strength=1,
            ground=GroundSettings(
                resolution_px=1024, patch_grid_spacing_m=0.0625, **settings
            ),
        )

    original, heights, fine = bake()
    for option in ("crater_material_strength", "soil_variation_strength"):
        changed, grid, refinement = bake(**{option: 0.9})
        np.testing.assert_array_equal(heights, grid)
        np.testing.assert_array_equal(fine.delta_m, refinement.delta_m)
        for before, after in zip(original, changed, strict=True):
            assert not np.array_equal(before, after)


def _texture(patches, strength=1.0, seed=5):
    brightness = np.full((260, 310), 120.0, dtype=np.float32)
    slopes = (np.zeros_like(brightness), np.zeros_like(brightness))
    add_soil_texture(
        patches,
        brightness,
        slopes,
        np.zeros_like(brightness),
        0.006,
        strength,
        np.random.default_rng(seed),
    )
    return brightness, *slopes


def test_paired_soil_variation_remains_aligned_across_rotations_and_seams():
    patch = _sample()
    original = patch.height_m.copy()
    texture = _texture([patch])
    np.testing.assert_array_equal(texture, _texture([patch]))
    np.testing.assert_array_equal(original, patch.height_m)
    brightness, dy, dx = texture
    assert brightness.std() > 1
    assert not np.allclose(brightness, _texture([patch], seed=9)[0])
    # A measured sample with reflectance proportional to height must retain
    # that relationship regardless of which rotated crops meet at a pixel.
    ratio = ((brightness + 14.025) / (120 + 14.025)) ** 2.4
    for derivative, slope in zip(np.gradient(ratio, 0.006), (dy, dx), strict=True):
        assert slope.std() > 0.01
        assert np.corrcoef(derivative.ravel(), slope.ravel())[0, 1] > 0.999


@pytest.mark.parametrize("mode", ["disabled", "empty", "height_only", "small"])
def test_unavailable_soil_samples_leave_the_base_material_alone(mode):
    patch = _sample()
    if mode == "height_only":
        patch.relative_reflectance = None
    if mode == "small":
        patch.texel_size_m = 0.001
    result = _texture(
        [] if mode == "empty" else [patch], strength=float(mode != "disabled")
    )
    np.testing.assert_array_equal(result[0], 120)
    np.testing.assert_array_equal(result[1:], 0)


def test_tint_fades_at_corners_without_moving_the_height_field():
    patch = _sample()
    patch.soil_rgb_gain = patch.exposed_rgb_gain = (1.4, 1.0, 0.8)
    relief = np.zeros_like(patch.height_m)
    brightness = np.full_like(relief, 120)
    tint = patch.blend(
        (relief.copy(), relief.copy()),
        brightness,
        np.full_like(relief, 225, dtype=np.uint8),
        west=-0.96,
        north=0.96,
        spacing=0.006,
        relief=relief,
    )
    albedo = np.full((*brightness.shape, 3), 120, dtype=np.uint8)
    tint.apply(albedo)
    np.testing.assert_array_equal(albedo[42, 42], 120)
    assert albedo[160, 160, 2] > albedo[160, 160, 0]
    np.testing.assert_allclose(
        relief[40:-40, 40:-40],
        (patch.height_m - np.median(patch.height_m))[40:-40, 40:-40],
        atol=1e-7,
    )


def _blend_sample(patch, width, seed=17):
    # Centre the 320 px sample inside a 384 px atlas with independent grain.
    rng = np.random.default_rng(42)
    brightness = rng.normal(120, 5, (384, 384)).astype(np.float32)
    roughness = rng.integers(190, 230, brightness.shape, dtype=np.uint8)
    dy, dx, relief = np.zeros((3, *brightness.shape), dtype=np.float32)
    patch.soil_rgb_gain = patch.exposed_rgb_gain = (1.5, 1.0, 1.0)
    tint = patch.blend(
        (dy, dx),
        brightness,
        roughness,
        west=-1.152,
        north=1.152,
        spacing=0.006,
        relief=relief,
        patch_blend_m=width,
        seed=seed,
    )
    weight = np.zeros_like(brightness)
    weight[tint.roi] = 2 * (tint.rgb_gain[..., 0] - 1)
    return relief, weight, brightness, dy, dx, roughness


def test_material_blend_is_local_and_preserves_measured_height_and_core():
    patch = _sample()
    legacy = _blend_sample(patch, 0)
    mixed = _blend_sample(patch, 0.65)
    np.testing.assert_array_equal(mixed[0], legacy[0])
    np.testing.assert_array_equal(mixed, _blend_sample(patch, 0.65))
    outside = np.ones_like(mixed[0], dtype=bool)
    outside[32:-32, 32:-32] = False
    for field, original in zip(mixed, legacy, strict=True):
        np.testing.assert_array_equal(field[outside], original[outside])
        np.testing.assert_array_equal(
            field[160:224, 160:224], original[160:224, 160:224]
        )
    weight = mixed[1]
    assert weight.min() == 0 and weight.max() == 1
    assert weight[50, 50] == 0 and mixed[3][50, 50] == 0
    # Even along a straight side, the mask varies smoothly in both directions.
    for edge in (weight[86, 168:216], weight[168:216, 86]):
        assert np.ptp(edge) > 0.01
        assert np.abs(np.diff(edge)).max() < 0.03
    assert not np.array_equal(weight, _blend_sample(patch, 0.65, seed=10)[1])
    # Very large widths must still leave the centre fully measured.
    np.testing.assert_array_equal(_blend_sample(patch, 10)[1][160:224, 160:224], 1)


def test_blend_keeps_grain_contrast_across_the_transition():
    # Two independent textures with the same standard deviation in sRGB.
    patch = _sample()
    grain = (
        np.random.default_rng(19).normal(0, 5, patch.height_m.shape).astype(np.float32)
    )
    patch.relative_reflectance = (1 + grain / (120 + 0.055 * 255)) ** 2.4
    _, weight, brightness, *_ = _blend_sample(patch, 0.65)
    transition = brightness[(weight > 0.45) & (weight < 0.55)]
    assert transition.size > 1000
    # A conventional linear blend leaves only about 71% of the contrast here.
    assert transition.std() == pytest.approx(5, rel=0.05)


def test_clipping_a_rectangular_patch_keeps_colour_and_brightness_registered():
    patch = _sample()
    patch.height_m = patch.height_m[:200]
    patch.relative_reflectance = np.full_like(patch.height_m, 1.44)
    patch.soil_rgb_gain = patch.exposed_rgb_gain = (1.5, 1.0, 1.0)

    def sample(west, columns):
        gray = np.full((200, columns), 120, dtype=np.float32)
        tint = patch.blend(
            (np.zeros_like(gray), np.zeros_like(gray)),
            gray,
            np.full_like(gray, 220, dtype=np.uint8),
            west=west,
            north=0.6,
            spacing=0.006,
            patch_blend_m=0.65,
        )
        weight = 2 * (tint.rgb_gain[..., 0] - 1)
        delta = (120 + 0.055 * 255) * (1.44 ** (1 / 2.4) - 1)
        np.testing.assert_allclose(gray, 120 + weight * delta, atol=1e-4)
        return weight

    # A clipped atlas must not invent a new transition at the clip line.
    entire = sample(-0.96, 320)
    np.testing.assert_allclose(sample(0.0, 160), entire[:, 160:], atol=1e-6)


def test_visual_pits_are_sparse_and_reproducible_at_atlas_scale():
    from srb.cli.commands.agent_snapshot_surface import _soil_pit_height

    shape = (592, 800)
    marks = _soil_pit_height(shape, 0.006)
    assert 0.001 < np.mean(marks < -0.0003) < 0.05
    assert -0.015 < marks.min() < 0 < marks.max()
    np.testing.assert_array_equal(marks, _soil_pit_height(shape, 0.006))
    np.testing.assert_array_equal(_soil_pit_height(shape, 0.025), 0)


def test_terrain_exposure_is_continuous_and_shared_across_sample_orders():
    from srb.cli.commands.agent_snapshot_gravel import soil_exposure

    y, x = np.mgrid[-12:0:0.02, -6:6:0.02].astype(np.float32)
    cover = soil_exposure(x, y)
    assert 0.40 < cover.mean() < 0.60
    assert cover.min() == 0 and cover.max() == 1
    assert abs(np.diff(cover, axis=1)).max() < 0.2
    np.testing.assert_allclose(
        cover.T, soil_exposure(x.T.ravel(), y.T.ravel()).reshape(x.T.shape)
    )


def test_visual_chips_follow_soil_exposure_without_changing_mean_density():
    from srb.cli.commands.agent_snapshot_chips import _chip_sites
    from srb.cli.commands.agent_snapshot_gravel import soil_exposure

    usd = pytest.importorskip("pxr.Usd")
    geom = pytest.importorskip("pxr.UsdGeom")
    stage = usd.Stage.CreateInMemory()
    mesh = geom.Mesh.Define(stage, "/Terrain")
    # This flat sample lies east of the denser gravel band.
    mesh.CreatePointsAttr([(4, -20, 1), (24, -20, 1), (24, 0, 1), (4, 0, 1)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    bounds = ((4, -20), (24, 0))
    sites = _chip_sites(mesh, bounds, 12.0, 90, np.random.default_rng(24))
    assert len(sites) / 400 == pytest.approx(12.0, rel=0.1)
    assert soil_exposure(sites[:, 0], sites[:, 1]).mean() > 0.60
    np.testing.assert_array_equal(sites[:, 2], 1.0)
    assert not len(_chip_sites(mesh, bounds, 0.0, 90.0, np.random.default_rng(24)))
