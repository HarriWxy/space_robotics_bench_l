"""Exercise lunar scene controls and geometry without starting Kit."""

from math import pi

import numpy as np
import pytest

from srb.cli.commands.agent_snapshot_chips import _chip_sites
from srb.cli.commands.agent_snapshot_gltf import (
    GroundMaterial,
    _read_map,
    blend_ground_materials,
)
from srb.cli.commands.agent_snapshot_ground_mesh import (
    PatchRefinement,
    _sample_offsets,
    displace_ground_mesh,
    midground_weight,
    terrain_ray_distances,
)
from srb.cli.commands.agent_snapshot_measured import MeasuredGroundPatch
from srb.cli.commands.agent_snapshot_settings import (
    DEFAULT_SCENE,
    GroundSettings,
    StationSettings,
    SunSettings,
)
from srb.cli.commands.agent_snapshot_surface import (
    _add_foothills,
    _add_prominent_craters,
    _add_soil_hollows,
    _bind_detail_normal,
    _grid_to_texels,
    _split_ground_relief,
    _stamp_craters,
    _write_distant_detail,
)


def test_sun_channels_use_separate_rates_and_global_seconds():
    sun = SunSettings(
        azimuth_deg=2,
        azimuth_speed_deg_s=-4,
        elevation_rate_rad_s=pi / 4,
        intensity_rate_rad_s=pi / 2,
        phase_rad=0,
    )
    assert sun.sample(0, 72, 1) == (2, 42, 1360)
    assert sun.sample(2, 72, 1) == pytest.approx((354, 62, 800))
    assert sun.sample(4, 72, 1) == pytest.approx((346, 42, 1360))
    fixed = SunSettings(fixed=True, elevation_deg=10, intensity=230)
    assert fixed.sample(18, 363, pi) == (3, 10, 230)


def _survey(x, y):
    return MeasuredGroundPatch(
        height_m=np.zeros((20, 20), dtype=np.float32),
        texel_size_m=0.1,
        center_xy_m=np.array([x, y]),
        source="synthetic test patch",
        relative_reflectance=None,
    )


def test_synthetic_relief_preserves_survey_edges_and_atlas_perimeter():
    low, high = (-24, -32), (24, 16)
    heights = np.zeros((385, 385), dtype=np.float32)
    # Deliberately offset the footprint from the vertex lattice.
    patch = _survey(11.52, -12.57)
    ground = GroundSettings(
        craters=((11.5, -12.5, 1.2, 0.35, 0), (1, -5, 1.4, 0.3, 0), (24, 2, 2, 1, 0))
    )
    _add_foothills(heights, low, high, 0.3, ground.edge_fade_m, [patch])
    assert heights.max() > 0.4
    _add_soil_hollows(heights, low, high, [patch], 1, ground)
    placed = _add_prominent_craters(heights, low, high, [patch], 1, ground)
    assert [p["center_xy_m"] for p in placed] == [[1, -5]]
    assert not heights[[0, -1]].any() and not heights[:, [0, -1]].any()
    edges = np.linspace(*patch.bounds, 51)
    points = np.concatenate((edges, np.c_[edges[:, 0], edges[::-1, 1]]))
    assert not _sample_offsets(heights, points, np.array(low), np.array(high)).any()


def test_fine_height_residual_and_normal_correction_are_local():
    ground = GroundSettings(grid_spacing_m=0.25, patch_grid_spacing_m=0.125)
    heights = np.random.default_rng(12).normal(0, 0.02, (128, 128)).astype(np.float32)
    slopes = np.gradient(heights, 0.0625)
    args = (heights, slopes, 0.0625, 1, ground, (-4, -4), (4, 4))
    base, unused = _split_ground_relief(*args, [])
    assert unused is None
    corrected = np.gradient(heights, 0.0625)
    grid, refinement = _split_ground_relief(
        heights, corrected, *args[2:], [_survey(0, 0)]
    )
    np.testing.assert_array_equal(grid, base)
    assert refinement is not None
    assert refinement.delta_m.shape == (65, 65)
    assert np.any(refinement.delta_m[25:40, 25:40])
    assert not refinement.delta_m[:25].any()
    for after, before in zip(corrected, slopes, strict=True):
        np.testing.assert_array_equal(after[:44], before[:44])
        assert not np.array_equal(after, before)


def test_crater_material_follows_excavation_and_skips_rejected_landmarks():
    patch = _survey(3.1, -3.2)
    ground = GroundSettings(craters=((0, 0, 1, 0.35, 0), (3, -3, 1, 0.3, 0)))
    args = ((-6, -6), (6, 6), [patch], 1, ground)
    grid = np.zeros((97, 97), np.float32)
    deposits = np.zeros_like(grid)
    placed = _add_prominent_craters(grid, *args, deposits=deposits)
    assert len(placed) == 1
    assert deposits[48, 48] < -0.9 and deposits[48, 56] > 0.7
    assert not deposits[60:, 60:].any()
    # Each vertex lies between two texel centres, including the north/south axis.
    texels = _grid_to_texels(deposits, 192)
    assert texels[95, 95] == pytest.approx(
        0.5625 * deposits[48, 48]
        + 0.1875 * (deposits[48, 47] + deposits[47, 48])
        + 0.0625 * deposits[47, 47]
    )
    baseline = np.zeros_like(grid)
    _add_soil_hollows(baseline, *args)
    grid.fill(0)
    deposits.fill(0)
    _add_soil_hollows(grid, *args, deposits=deposits)
    np.testing.assert_array_equal(grid, baseline)
    assert deposits.min() < -0.1 and deposits.max() > 0.1


def test_impact_materials_do_not_resample_craters_or_gravel():
    def stamp(enabled):
        relief = np.zeros((256, 256), np.float32)
        colour, gravel = relief.copy(), relief.copy()
        deposits = relief.copy() if enabled else None
        rng = np.random.default_rng(42)
        _stamp_craters(
            relief,
            colour,
            gravel,
            rng,
            0.02,
            np.array([0.5, 0.35, 0.43]),
            degraded=True,
            deposits=deposits,
        )
        if enabled:
            assert deposits[np.unravel_index(relief.argmin(), relief.shape)] < 0
            assert deposits[np.unravel_index(gravel.argmax(), gravel.shape)] > 0
        return relief, colour, gravel, rng.random()

    for original, enabled in zip(stamp(False), stamp(True), strict=True):
        np.testing.assert_array_equal(original, enabled)


def test_local_mesh_keeps_chip_xy_and_matches_triangle_heights():
    usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdGeom, UsdPhysics

    stage = usd.Stage.CreateInMemory()
    bounds = ((4.0, -4.0), (8.0, 0.0))
    delta = np.zeros((17, 17), dtype=np.float32)
    delta[5:12, 5:12] = 0.1
    refinement = PatchRefinement((_survey(6, -2).bounds,), delta)

    def scatter(name, grid, local=None):
        mesh = UsdGeom.Mesh.Define(stage, name)
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
        mesh.CreatePointsAttr([(4, -4, 0), (8, -4, 0), (8, 0, 0), (4, 0, 0)])
        mesh.CreateFaceVertexCountsAttr([3, 3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
        info = displace_ground_mesh(mesh, grid, bounds, refinement=local)
        sites = _chip_sites(
            mesh, bounds, 12, 12, np.random.default_rng(24), refinement=local
        )
        return mesh, info["refined_faces"], sites

    coarse = np.zeros((9, 9), dtype=np.float32)
    _, coarse_count, original = scatter("/base", coarse)
    mesh, local_count, sites = scatter("/local", coarse, refinement)
    _, uniform_count, _ = scatter("/uniform", delta)
    assert coarse_count < local_count < uniform_count
    np.testing.assert_array_equal(sites[:, :2], original[:, :2])
    assert np.any(sites[:, 2] > 0.05)
    assert not sites[sites[:, 0] < 5, 2].any()
    origins = np.c_[sites[:, :2], np.full(len(sites), 2.0)]
    distances = terrain_ray_distances(mesh, origins, [0, 0, -1])
    np.testing.assert_allclose(sites[:, 2], 2.0 - distances, atol=1e-6)


@pytest.mark.parametrize("half_width", [24, 48])
def test_midground_protects_the_whole_near_atlas_and_fades_at_both_edges(half_width):
    centre = np.array([-4, -8])
    h = half_width
    xy = centre + np.array(
        [
            (h, h),
            (h - 1, h - 1),
            (h, 0),
            (h + 3, h),
            (h + 7, h),
            (85, 0),
            (92.5, 0),
            (100, 0),
            (120, 0),
        ]
    )
    weights = midground_weight(xy, centre - h, centre + h)
    np.testing.assert_allclose(weights, [0, 0, 0, 0.5, 1, 1, 0.5, 0, 0])


def test_terrain_ray_culling_keeps_crossing_faces_without_inside_vertices():
    usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdGeom

    stage = usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Terrain")
    mesh.CreatePointsAttr([(-30, -10, 0), (30, -10, 0), (0, 20, 0)])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    mesh.CreateFaceVertexCountsAttr([3])
    # A diagonal ray ends exactly at the requested range. Its XY bounds
    # overlap the interior of this triangle but contain none of the vertices.
    hits = terrain_ray_distances(mesh, [0, 0, 4], [[3, 0, -4], [0, 0, -2]], 5)
    np.testing.assert_allclose(hits, [5, 4])
    assert np.isinf(terrain_ray_distances(mesh, [0, 0, 4], [3, 0, -4], 4.9)[0])
    assert np.isinf(terrain_ray_distances(mesh, [35, 0, 4], [0, 0, -1])[0])


def test_midground_keeps_dem_posts_and_joins_the_near_and_far_surfaces():
    usd = pytest.importorskip("pxr.Usd")
    from pxr import Sdf, UsdGeom, UsdPhysics

    from srb.cli.commands.agent_snapshot_chips import _midground_sites
    from srb.cli.commands.agent_snapshot_surface import _midground_heights

    # A narrow slice across both edges of the ring, with a sloped datum
    # to expose UV drift, floating rocks and incorrect vertical offsets.
    stage = usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Terrain")
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
    y, x = np.mgrid[-12:0:2, 16:108:2]
    points = np.stack((x, y, x / 8 + y / 16), axis=-1).reshape(-1, 3)
    width = x.shape[1]
    a = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    faces = np.vstack(
        (
            np.column_stack((a, a + 1, a + width)),
            np.column_stack((a + 1, a + 1 + width, a + width)),
        )
    ).astype(np.int32)
    mesh.CreatePointsAttr(points.tolist())
    mesh.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    )
    uv.Set((points[faces.ravel(), :2] / 128).tolist())
    bounds = ((-24, -32), (24, 16))
    hints = np.zeros((49, 49), np.float32)
    settings = GroundSettings(mid_relief_strength=0.8, mid_rock_density=0.12)
    layer = stage.GetRootLayer()
    Sdf.CopySpec(layer, mesh.GetPath(), layer, Sdf.Path("/Base"))
    original = UsdGeom.Mesh.Get(stage, "/Base")
    base_info = displace_ground_mesh(original, hints, bounds)
    assert "synthetic_midground" not in base_info
    assert not _midground_sites(original, bounds, 0, np.random.default_rng(26)).size
    info = displace_ground_mesh(
        mesh, hints, bounds, midground_heights=_midground_heights(settings, 1.0)
    )
    assert info["synthetic_midground"]["displaced_vertices"] > 0
    np.testing.assert_array_equal(
        _chip_sites(original, bounds, 3, 90, np.random.default_rng(24)),
        _chip_sites(mesh, bounds, 3, 90, np.random.default_rng(24)),
    )
    vertices = np.asarray(mesh.GetPointsAttr().Get())
    np.testing.assert_array_equal(vertices[: len(points)], points)
    delta = vertices[:, 2] - vertices[:, 0] / 8 - vertices[:, 1] / 16
    r = np.hypot(vertices[:, 0], vertices[:, 1] + 8)
    assert not delta[(r <= 25) | (r >= 100)].any()
    assert np.std(delta[(r > 35) & (r < 80)]) > 0.01

    # A crack or T-junction leaves an interior edge with a single incident face.
    triangles = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    np.testing.assert_allclose(
        np.asarray(uv.Get()), vertices[triangles.ravel(), :2] / 128, atol=1e-7
    )
    edges = np.stack((triangles, np.roll(triangles, 1, axis=1)), axis=-1)
    unique, counts = np.unique(
        np.sort(edges.reshape(-1, 2)), axis=0, return_counts=True
    )
    border = vertices[unique[counts == 1], :2]
    assert counts.max() == 2
    assert np.all(
        (
            (border == points[:, :2].min(0)).all(1)
            | (border == points[:, :2].max(0)).all(1)
        ).any(1)
    )

    sites = _midground_sites(
        mesh, bounds, settings.mid_rock_density, np.random.default_rng(26)
    )
    assert len(sites) > 10
    radii = np.linalg.norm(sites[:, :2] - [0, -8], axis=1)
    assert np.all((radii > 25) & (radii < 100))
    hits = terrain_ray_distances(
        mesh, np.c_[sites[:, :2], np.full(len(sites), 40)], [0, 0, -1]
    )
    np.testing.assert_allclose(sites[:, 2], 40 - hits, rtol=0, atol=1e-5)


def test_material_decode_preserves_detail_above_one_eighth_resolution(tmp_path):
    import cv2

    # Every eight-pixel average is identical, but a half-size decode must
    # retain the alternating bands used for the fine normal and grain maps.
    stripes = np.tile(np.array([20, 20, 230, 230], np.uint8), (256, 64))
    source = tmp_path / "bands.jpg"
    assert cv2.imwrite(str(source), stripes)
    result = _read_map(source, 128)
    assert result.shape == (128, 128, 3)
    assert result[:, ::2].mean() < 45 and result[:, 1::2].mean() > 200


@pytest.mark.parametrize(
    "role,expected_roughness",
    [("transition", [240, 160, 240]), ("exposed_grit", [240, 220, 160])],
)
def test_new_materials_respect_exposure_without_adding_river_colour(
    tmp_path, role, expected_roughness
):
    import cv2

    diffuse = tmp_path / "diffuse.png"
    rough = tmp_path / "roughness.png"
    normal = tmp_path / "normal.png"
    codes = np.arange(32 * 32, dtype=np.uint8).reshape((32, 32))
    if role != "exposed_grit":
        assert cv2.imwrite(str(diffuse), codes)
    assert cv2.imwrite(str(rough), np.full_like(codes, 80))
    assert cv2.imwrite(str(normal), np.dstack((np.full_like(codes, 255), codes, codes)))
    material = GroundMaterial("test", role, 1.2, tmp_path, diffuse, normal, rough, 0.5)
    exposure = np.tile(np.float32([0.0, 0.5, 1.0]), (16, 1))
    tone = np.full_like(exposure, 115.0)
    slopes = (np.zeros_like(tone), np.zeros_like(tone))
    roughness = np.full(exposure.shape, 240, dtype=np.uint8)
    blend_ground_materials((material,), tone, slopes, roughness, exposure, 0.04, 0, 1)
    np.testing.assert_array_equal(roughness, np.tile(expected_roughness, (16, 1)))
    assert not slopes[0][:, 0].any() and np.any(slopes[0][:, 1])
    if role == "exposed_grit":
        assert np.all(tone == 115.0)
    else:
        assert np.all(tone[:, ::2] == 115.0) and np.any(tone[:, 1] != 115.0)


@pytest.mark.parametrize(
    "width,blend,mid", [(48, None, 0), (48, 6.0, 0.8), (96, 6.0, 0.8)]
)
def test_material_transition_is_metric_and_independent_of_relief(
    tmp_path, width, blend, mid
):
    import cv2

    usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdShade

    stage = usd.Stage.CreateInMemory()
    material = UsdShade.Material.Define(stage, "/Ground")
    ao = tmp_path / "ao.png"
    assert cv2.imwrite(str(ao), np.full((2, 2), 255, dtype=np.uint8))
    ground = GroundSettings(
        edge_fade_m=3,
        material_blend_m=blend,
        mid_detail_strength=mid,
        detail_tile_px=512,
    )
    _bind_detail_normal(
        material,
        tmp_path,
        np.zeros(2),
        np.ones(2),
        width,
        1.0,
        {"distant_ao_texture": ao},
        0.13,
        None,
        ground,
    )
    shader = UsdShade.Shader.Get(stage, "/Ground/RegolithMDL")
    assert shader.GetInput("atlas_width_m").Get() == width
    assert shader.GetInput("atlas_edge_uv").Get() * width == pytest.approx(blend or 3)
    assert shader.GetInput("mid_detail_strength").Get() == pytest.approx(mid)

    def offsets(settings):
        heights = np.ones((64, 64), dtype=np.float32)
        return _split_ground_relief(
            heights,
            np.gradient(heights),
            width / 64,
            1.0,
            settings,
            (0, 0),
            (width, width),
            [],
        )[0]

    np.testing.assert_array_equal(
        offsets(ground), offsets(GroundSettings(edge_fade_m=3))
    )


def test_distant_maps_are_reproducible_and_keep_original_inputs(tmp_path):
    import cv2

    original = tmp_path / "source_normal.png"
    normal = np.full((175, 175, 3), [255, 128, 128], dtype=np.uint8)
    assert cv2.imwrite(str(original), normal)
    gray = np.full(normal.shape[:2], 33, dtype=np.uint8)
    ground = GroundSettings(resolution_px=1024, distant_detail_strength=0.75)

    def generate():
        maps = {"distant_normal_texture": original}
        detail = _write_distant_detail(tmp_path, maps, gray, 348.0, ground)
        assert detail["visual_only"] and detail["texel_size_m"] == 348.0 / 1024
        n = cv2.imread(str(maps["distant_normal_texture"]))
        a = cv2.imread(str(maps["distant_diffuse_texture"]))
        assert n.shape == a.shape == (1024, 1024, 3)
        assert n[..., 1].std() > 1 and a[..., 0].std() > 1
        return n, a

    for first, repeat in zip(generate(), generate(), strict=True):
        np.testing.assert_array_equal(first, repeat)
    np.testing.assert_array_equal(cv2.imread(str(original)), normal)
    assert np.all(gray == 33)


def test_surface_key_tracks_optical_and_local_geometry_inputs(tmp_path, monkeypatch):
    usd = pytest.importorskip("pxr.Usd")
    from srb.cli.commands import agent_snapshot_surface_cache as cache

    path = tmp_path / "empty.usda"
    stage = usd.Stage.CreateNew(str(path))
    stage.DefinePrim("/Terrain", "Xform")
    stage.GetRootLayer().Save()
    # Focus the test on settings, independent of local glTFs and USDZ assets.
    monkeypatch.setattr(cache, "sha256_file", lambda _: "constant")

    def key(ground=DEFAULT_SCENE.ground, station=DEFAULT_SCENE.station):
        return cache._surface_key(path, {"ground": ground, "station": station}, True)

    baseline = key()
    assert key(station=StationSettings(lander_offset_m=4.8)) == baseline
    assert key(station=StationSettings(height_m=8.0)) != baseline
    assert key(GroundSettings(patch_grid_spacing_m=0.0625)) != baseline
    assert key(GroundSettings(patch_blend_m=0.65)) != baseline
    assert key(GroundSettings(crater_material_strength=0.8)) != baseline
    assert key(GroundSettings(soil_variation_strength=0.4)) != baseline
    assert key(GroundSettings(distant_detail_strength=0.75)) != baseline
    assert key(GroundSettings(mid_detail_strength=0.8)) != baseline
    assert key(GroundSettings(mid_relief_strength=0.8)) != baseline
    assert key(GroundSettings(mid_rock_density=0.06)) != baseline
    assert key(GroundSettings(material_blend_m=6)) != baseline
    assert key(GroundSettings(detail_tile_px=2048)) != baseline
    assert key(GroundSettings(foothills_strength=0.25)) != baseline
