"""Check georeferencing and relighting of the distant Apollo 17 material."""

import json

import cv2
import numpy as np
import pytest

from srb.cli.commands.agent_snapshot_dom import (
    _remove_lighting,
    apollo17_orthophotos,
    load_apollo17_ortho,
)
from srb.cli.commands.agent_snapshot_settings import DEFAULT_SCENE, GroundSettings
from srb.cli.commands.agent_snapshot_surface import (
    _make_detail_maps,
    _write_distant_detail,
)


def test_slope_correction_removes_fixed_sun_but_keeps_independent_markings():
    y, x = np.mgrid[:100, :100].astype(np.float32)
    east, south = 0.07 * np.cos(x / 7), 0.12 * np.sin(y / 5)
    # Two different illuminations of a level-albedo bed with a bright outcrop.
    for direction in (1, -1):
        image = 100 + direction * (260 * east - 120 * south)
        image[55:67, 21:45] *= 1.12
        image[12:22, 8:19] = 1
        residual, weight = _remove_lighting(image, east, south)
        assert weight[15, 10] == 0
        assert np.max(np.abs(residual[:10])) < 0.005
        assert residual[60, 33] == pytest.approx(0.12, abs=0.005)


@pytest.fixture
def orbit(tmp_path):
    rio = pytest.importorskip("rasterio")
    crs = rio.crs.CRS.from_epsg(32631)
    meta = tmp_path / "meta.json"
    meta.write_text(
        json.dumps(
            {
                "site": "apollo17",
                "patch_size_m": 62.0,
                "georef": {"patch_center_xy_m": [1000, 2000], "crs": crs.to_wkt()},
            }
        )
    )
    y, x = np.mgrid[30:-31:-2, -30:31:2]
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))).astype(
        np.float32
    )
    # The mesh spans [970,1030] x [1970,2030]. Give the raster an asymmetric
    # margin so reading the whole image, centring or flipping it fails.
    for exposure, level in ((150314689, 100), (150321473, 150)):
        image = np.full((140, 150), level, dtype=np.uint8)
        image[44:50, 85:91] = 0 if level == 100 else 180
        image[100:110, 22:31] = 0
        image[90:96, 60:66] = 80 if level == 100 else 255
        path = tmp_path / f"NAC_DTM_APOLLO17_4_M{exposure}_60CM.TIF"
        with rio.open(
            path,
            "w",
            driver="GTiff",
            crs=crs,
            count=1,
            nodata=0,
            width=image.shape[1],
            height=image.shape[0],
            dtype="uint8",
            transform=rio.transform.from_origin(964, 2048, 0.6, 0.6),
        ) as raster:
            raster.write(image, 1)
    return apollo17_orthophotos(tmp_path), meta, points


def test_dom_only_drape_uses_world_coordinates_and_falls_back_at_holes(tmp_path, orbit):
    files, meta, points = orbit
    original = points.copy()
    first = load_apollo17_ortho(files[:1], meta, points, 1024)
    assert first.confidence[17, 78] == 0
    ortho = load_apollo17_ortho(files, meta, points, 1024)
    np.testing.assert_array_equal(points, original)
    assert ortho.residual.shape == (100, 100)
    assert ortho.residual[17, 78] == pytest.approx(0.2, abs=0.005)
    assert ortho.residual[63, 53] == pytest.approx(-0.2, abs=0.005)
    assert ortho.confidence[75, 16] == 0
    maps = {"distant_normal_texture": tmp_path / "base.png"}
    ground = GroundSettings(resolution_px=1024, apollo17_dom_strength=1)
    _write_distant_detail(
        tmp_path,
        maps,
        np.full((31, 31), 104, np.uint8),
        60,
        ground,
        ortho=ortho,
        center=100,
    )
    gray = cv2.imread(str(maps["distant_diffuse_texture"]), cv2.IMREAD_GRAYSCALE)
    assert gray[179, 803] > 120 and gray[650, 548] < 80
    assert gray[773, 168] == 104
    assert maps["distant_normal_texture"].name == "base.png"


def test_wrong_georeference_is_not_stretched_to_fit(orbit):
    files, meta, points = orbit
    data = json.loads(meta.read_text())
    data["georef"]["patch_center_xy_m"][0] += 1000
    meta.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="does not cover"):
        load_apollo17_ortho(files, meta, points, 1024)


def test_strided_mesh_keeps_northwest_post_when_last_row_is_dropped(orbit):
    files, meta, points = orbit
    # 31 samples at 2 m, taking every fourth, leaves eight posts at 8 m.
    grid = points.reshape(31, 31, 3)[::4, ::4].copy()
    grid[:, :, :2] += (2, -2)  # The mesh re-centres the retained posts.
    ortho = load_apollo17_ortho(files, meta, grid.reshape(-1, 3), 1024)
    assert ortho.metadata["projected_bounds_wsen_m"] == [970, 1974, 1026, 2030]
    assert ortho.residual[16, 78] > 0.15
    assert ortho.residual[63, 52] < -0.15


def test_near_atlas_uses_the_same_markings_without_changing_relief(orbit, monkeypatch):
    from srb.cli.commands import agent_snapshot_fragments

    monkeypatch.setattr(
        agent_snapshot_fragments, "add_embedded_fragments", lambda *_: None
    )
    files, meta, points = orbit
    ortho = load_apollo17_ortho(files, meta, points, 1024)
    ground = GroundSettings(resolution_px=1024, apollo17_dom_strength=1)

    def bake(source):
        return _make_detail_maps(
            np.full((31, 31, 3), 80, dtype=np.uint8),
            np.full((31, 31, 3), [255, 128, 128], dtype=np.uint8),
            np.array([0.1, 0.1]),
            np.array([0.9, 0.9]),
            patch_min_xy=(-24, -24),
            patch_max_xy=(24, 24),
            reference_style=True,
            close_up=True,
            ground=ground,
            ground_relief_strength=1.0,
            ortho=source,
        )

    (a, n, r), z, _ = bake(None)
    (b, m, s), h, _ = bake(ortho)
    # The second exposure fills a hole in the first. The third site has no data.
    delta = b.astype(float) - a
    assert delta[96, 877].mean() > 7
    assert delta[684, 556].mean() < -7
    assert not delta[835, 83].any()
    for original, fused in ((n, m), (r, s), (z, h)):
        np.testing.assert_array_equal(original, fused)


def test_dom_cache_tracks_active_exposures_and_projection(tmp_path, monkeypatch, orbit):
    usd = pytest.importorskip("pxr.Usd")
    from srb.cli.commands import agent_snapshot_surface_cache as cache
    from srb.utils import path

    files, meta, _ = orbit
    source = tmp_path / "terrain.usda"
    stage = usd.Stage.CreateNew(str(source))
    stage.DefinePrim("/Terrain", "Xform")
    stage.GetRootLayer().Save()
    monkeypatch.setattr(path, "SRB_DIR", tmp_path)
    monkeypatch.setattr(path, "SRB_ASSETS_DIR_SRB_OBJECT", tmp_path)
    for i in (1, 3, 5, 9, 18):
        rock = tmp_path / "rock" / f"apollo_sample{i}.usdz"
        rock.parent.mkdir(exist_ok=True)
        rock.touch()
    dest = tmp_path / "dog" / "apollo17"
    dest.mkdir(parents=True)

    def key(strength=1.0):
        return cache._surface_key(
            source,
            {
                "ground": GroundSettings(apollo17_dom_strength=strength),
                "station": DEFAULT_SCENE.station,
            },
            True,
        )

    disabled, missing = key(0), key()
    first = files[0].rename(dest / files[0].name)
    one = key()
    files[1].rename(dest / files[1].name)
    both = key()
    first.write_bytes(first.read_bytes() + b"changed")
    replaced = key()
    meta.write_text(meta.read_text() + "\n")
    assert len({missing, one, both, replaced, key()}) == 5
    assert key(0) == disabled
