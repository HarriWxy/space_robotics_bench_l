"""Add synthetic near-field regolith texture to the Apollo 17 dataset view."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from pxr import UsdGeom, UsdShade

    from srb._typing import AnyEnv
    from srb.cli.commands.agent_snapshot_calibration import SnapshotCalibration
    from srb.cli.commands.agent_snapshot_measured import MeasuredGroundPatch


_RESOLUTION = 4096
_SEED = 17
_DETAIL_NORMAL_STRENGTH = 0.30  # Set to zero for a same-material A/B render.
_DETAIL_TILE_SIZE_M = 1.5
_DETAIL_TILE_PX = 1024
_SMALL_IMPACTS_PER_M2 = 0.43
_PATCH_MIN = (-24.0, -32.0)
_PATCH_MAX = (24.0, 16.0)
_REFERENCE_PATCH_MIN = (-48.0, -80.0)
_REFERENCE_PATCH_MAX = (48.0, 16.0)


def apply_lunar_surface_detail(
    env: AnyEnv,
    output: Path,
    *,
    reference_style: bool = False,
    calibration: SnapshotCalibration | None = None,
    measured_patch: MeasuredGroundPatch | None = None,
) -> dict:
    """Add near-field regolith detail to the live terrain material."""
    import cv2
    import omni.usd
    from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

    stage = omni.usd.get_context().get_stage()
    scenery = Sdf.Path(env.unwrapped.cfg.scene.scenery.prim_path)
    mesh = UsdGeom.Mesh.Get(stage, scenery.AppendChild("geom"))
    if not mesh:
        raise ValueError(f"Expected an Apollo 17 terrain mesh under {scenery}.")
    material, _ = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()
    if not material:
        raise ValueError(f"The lunar mesh at {mesh.GetPath()} has no material.")

    material_path = material.GetPath()
    albedo = UsdShade.Shader.Get(stage, material_path.AppendChild("Albedo"))
    normal = UsdShade.Shader.Get(stage, material_path.AppendChild("Normal"))
    roughness = UsdShade.Shader.Get(stage, material_path.AppendChild("Roughness"))
    occlusion = UsdShade.Shader.Get(stage, material_path.AppendChild("AO"))
    if not all((albedo, normal, roughness, occlusion)):
        raise ValueError(
            f"Expected baked regolith texture shaders under {material_path}."
        )

    close_up = reference_style and calibration is not None
    if measured_patch is not None and not close_up:
        raise ValueError(
            "Measured ground patches require a calibrated reference surface."
        )
    patch_min, patch_max = _PATCH_MIN, _PATCH_MAX
    if reference_style and (
        calibration is None or not _fixed_camera_fits_patch(env, calibration)
    ):
        patch_min, patch_max = _REFERENCE_PATCH_MIN, _REFERENCE_PATCH_MAX
    patch_width_m = patch_max[0] - patch_min[0]
    uv_min, uv_max = _patch_uv_bounds(mesh, patch_min, patch_max)
    source_maps = []
    for shader in (albedo, normal):
        asset = shader.GetInput("file").Get()
        if asset is None or not asset.resolvedPath:
            raise ValueError(
                f"Cannot resolve the terrain texture at {shader.GetPath()}."
            )
        image = cv2.imread(asset.resolvedPath, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read the terrain texture {asset.resolvedPath}.")
        source_maps.append(image)

    detail_maps = _make_detail_maps(
        *source_maps,
        uv_min,
        uv_max,
        patch_min_xy=patch_min,
        patch_max_xy=patch_max,
        reference_style=reference_style,
        close_up=close_up,
        measured_patch=measured_patch,
    )
    folder = output / "surface_detail"
    folder.mkdir(parents=True, exist_ok=True)
    albedo_path = folder / "albedo.png"
    normal_path = folder / "normal.png"
    map_targets = [(albedo, albedo_path), (normal, normal_path)]
    if close_up:
        map_targets.append((roughness, folder / "roughness.png"))
    for (_, path), image in zip(map_targets, detail_maps, strict=True):
        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"Cannot write the terrain detail texture {path}.")

    # Apply the near-field mapping directly to the primary UVs so RTX's
    # preview-surface shader reads them even without a transform node.
    # Preserve the original UVs for any channels still using the coarse bake.
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        if close_up:
            # Use a neutral daylight balance for the photographic reference.
            # The collector still drives the solar direction and intensity per frame.
            sun = UsdLux.DistantLight.Get(
                stage, env.unwrapped.cfg.scene.sunlight.prim_path
            )
            sun.CreateEnableColorTemperatureAttr().Set(False)
        primvars = UsdGeom.PrimvarsAPI(mesh.GetPrim())
        st = primvars.GetPrimvar("st")
        original_st = st.Get()
        coarse_st = primvars.CreatePrimvar(
            "st1", st.GetTypeName(), st.GetInterpolation()
        )
        coarse_st.Set(original_st)
        if st.IsIndexed():
            coarse_st.SetIndices(st.GetIndices())
        detail_st = (np.asarray(original_st) - uv_min) / (uv_max - uv_min)
        st.Set(Vt.Vec2fArray.FromNumpy(detail_st.astype(np.float32)))

        reader = UsdShade.Shader.Define(stage, material_path.AppendChild("CoarseUV"))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st1")
        coarse_uv = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        for shader in (occlusion,) if close_up else (roughness, occlusion):
            shader.GetInput("st").ConnectToSource(coarse_uv)

        for shader, path in map_targets:
            shader.GetInput("file").Set(Sdf.AssetPath(str(path.resolve())))
            for axis in ("wrapS", "wrapT"):
                shader.CreateInput(axis, Sdf.ValueTypeNames.Token).Set("clamp")

        if close_up:
            _bind_detail_normal(material, folder, uv_min, uv_max, patch_width_m)

    metadata = {
        "synthetic_surface_detail": True,
        "source_albedo_size_px": list(source_maps[0].shape[1::-1]),
        "texture_size_px": [_RESOLUTION, _RESOLUTION],
        "patch_bounds_xy_m": [list(patch_min), list(patch_max)],
        "texel_size_m": patch_width_m / _RESOLUTION,
        "seed": _SEED,
        "albedo": albedo_path.relative_to(output).as_posix(),
        "normal": normal_path.relative_to(output).as_posix(),
    }
    if reference_style:
        metadata["style"] = "reference"
        metadata["style_version"] = 5 if close_up else 2
    if close_up:
        metadata["roughness"] = (
            (folder / "roughness.png").relative_to(output).as_posix()
        )
        if measured_patch is not None:
            metadata["measured_ground_patch"] = measured_patch.metadata()
        metadata["detail_normal"] = {
            "shader": "OmniPBR",
            "filename_next_to_normal": "detail_normal.png",
            "tile_size_m": _DETAIL_TILE_SIZE_M,
            "size_px": _DETAIL_TILE_PX,
            "strength": _DETAIL_NORMAL_STRENGTH,
            "seed": _SEED + 1,
        }
        metadata["sun_color_temperature_enabled"] = False
        metadata["patch_selection"] = (
            "fixed_camera" if patch_min == _PATCH_MIN else "wide_fallback"
        )
    return metadata


def _make_detail_normal() -> np.ndarray:
    """Generate a seamless tangent-space tile. Return OpenCV BGR, OpenGL +Y."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(_SEED + 1)
    spacing = _DETAIL_TILE_SIZE_M / _DETAIL_TILE_PX
    shape = (_DETAIL_TILE_PX, _DETAIL_TILE_PX)
    height = np.zeros(shape, dtype=np.float32)
    # Horizontal Gaussian radius and vertical RMS, both in metres.
    for radius, rms_height in ((0.011, 0.0010), (0.0035, 0.00025)):
        noise = rng.standard_normal(shape, dtype=np.float32)
        band = gaussian_filter(noise, sigma=radius / spacing, mode="wrap")
        height += (band - band.mean()) * (rms_height / band.std())

    # PNG rows increase south, whereas tangent +Y points north.
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) / (2 * spacing)
    dr = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) / (2 * spacing)
    bgr = np.stack((np.ones_like(height), dr, -dx), axis=-1)
    bgr /= np.linalg.norm(bgr, axis=-1, keepdims=True)
    return np.rint((bgr + 1) * 127.5).clip(0, 255).astype(np.uint8)


def _bind_detail_normal(
    material: UsdShade.Material,
    folder: Path,
    uv_min: np.ndarray,
    uv_max: np.ndarray,
    patch_width_m: float,
) -> None:
    """Add an RTX MDL output alongside the existing USD Preview Surface."""
    import cv2
    from pxr import Gf, Sdf, UsdShade

    def write_map(path: Path, image: np.ndarray) -> None:
        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"Cannot write {path}.")

    stage = material.GetPrim().GetStage()
    shader = UsdShade.Shader.Define(
        stage, material.GetPath().AppendChild("RegolithMDL")
    )
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    types = Sdf.ValueTypeNames

    def texture(name: str, path: Path, color_space: str = "raw") -> None:
        slot = shader.CreateInput(name, types.Asset)
        slot.Set(Sdf.AssetPath(str(path.resolve())))
        slot.GetAttr().SetColorSpace(color_space)

    detail_path = folder / "detail_normal.png"
    write_map(detail_path, _make_detail_normal())
    texture("diffuse_texture", folder / "albedo.png", "sRGB")
    texture("normalmap_texture", folder / "normal.png")
    texture("detail_normalmap_texture", detail_path)
    shader.CreateInput("project_uvw", types.Bool).Set(False)
    shader.CreateInput("uv_space_index", types.Int).Set(0)
    shader.CreateInput("texture_scale", types.Float2).Set(Gf.Vec2f(1))
    repeat = patch_width_m / _DETAIL_TILE_SIZE_M
    shader.CreateInput("detail_texture_scale", types.Float2).Set(Gf.Vec2f(repeat))
    shader.CreateInput("flip_tangent_v", types.Bool).Set(False)
    shader.CreateInput("bump_factor", types.Float).Set(1.0)
    shader.CreateInput("detail_bump_factor", types.Float).Set(_DETAIL_NORMAL_STRENGTH)
    shader.CreateInput("metallic_constant", types.Float).Set(0.0)

    texture("reflectionroughness_texture", folder / "roughness.png")
    shader.CreateInput("reflection_roughness_texture_influence", types.Float).Set(1.0)

    # MDL uses the near-field UVs for every channel, including the original AO.
    source = UsdShade.Shader.Get(stage, material.GetPath().AppendChild("AO"))
    asset = source.GetInput("file").Get()
    if asset is None or not asset.resolvedPath:
        raise ValueError(f"Cannot resolve {source.GetPath()} texture.")
    image = cv2.imread(asset.resolvedPath, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read {asset.resolvedPath}.")
    crop = (
        image[:1, :1]
        if image.max() == image.min()
        else _crop_texture(image, uv_min, uv_max)
    )
    path = folder / "mdl_ao.png"
    write_map(path, crop)
    texture("ao_texture", path)
    shader.CreateInput("ao_to_diffuse", types.Float).Set(1.0)

    output = shader.CreateOutput("out", types.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(output)


def _fixed_camera_fits_patch(env: AnyEnv, calibration: SnapshotCalibration) -> bool:
    """Check the calibrated field of view against the smaller detail patch."""
    import cv2
    from omni.physx import get_physx_scene_query_interface

    from srb.cli.commands.agent_snapshot_dataset import _configure_fixed_camera

    terrain_path = _configure_fixed_camera(env)
    viewer = env.unwrapped.cfg.viewer
    forward = np.subtract(viewer.lookat, viewer.eye)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    width, height = calibration.image_size
    cols, rows = np.meshgrid(
        np.linspace(0, width - 1, 7), np.linspace(0, height - 1, 7)
    )
    pixels = np.stack((cols, rows), axis=-1).reshape(-1, 1, 2)
    rays = cv2.undistortPointsIter(
        pixels,
        calibration.intrinsics,
        np.asarray(calibration.distortion_coefficients),
        None,
        None,
        (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 240, 1e-7),
    ).reshape(-1, 2)
    if not np.isfinite(rays).all():
        return False

    # Allow two metres around the sampled rays for distortion and terrain relief
    # between samples. Ignore robot hits when finding the nearest terrain surface.
    inner_min = np.add(_PATCH_MIN, 2.0)
    inner_max = np.subtract(_PATCH_MAX, 2.0)
    hits = []

    def collect_terrain(hit) -> bool:
        if hit.collision == terrain_path or hit.collision.startswith(
            terrain_path + "/"
        ):
            hits.append((hit.distance, (hit.position[0], hit.position[1])))
        return True

    query = get_physx_scene_query_interface()
    for x, y in rays:
        direction = forward + x * right + y * down
        direction /= np.linalg.norm(direction)
        hits.clear()
        query.raycast_all(viewer.eye, direction.tolist(), 200.0, collect_terrain)
        if not hits:
            return False
        xy = np.asarray(min(hits, key=lambda hit: hit[0])[1])
        if np.any(xy < inner_min) or np.any(xy > inner_max):
            return False
    return True


def _patch_uv_bounds(
    mesh: UsdGeom.Mesh,
    patch_min_xy: tuple[float, float],
    patch_max_xy: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Map the dataset's world XY bounds into the terrain's baked UVs."""
    from pxr import UsdGeom

    points = np.asarray(mesh.GetPointsAttr().Get())
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
    corners = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    triangles = (points @ matrix[:3, :3] + matrix[3, :3])[corners, :2]
    edges = triangles[:, 1:] - triangles[:, :1]
    # The bake assigns UVs to skirts and the underside as well. Use the
    # upward-facing triangles to recover the mapping for the camera view.
    top = edges[:, 0, 0] * edges[:, 1, 1] > edges[:, 0, 1] * edges[:, 1, 0]
    xy = triangles[top].reshape(-1, 2)
    primvar = UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("st")
    uv = np.asarray(primvar.ComputeFlattened()).reshape(-1, 3, 2)[top].reshape(-1, 2)
    xy_min, xy_range = xy.min(axis=0), np.ptp(xy, axis=0)
    uv_min, uv_range = uv.min(axis=0), np.ptp(uv, axis=0)
    uv_per_meter = uv_range / xy_range
    if not np.allclose(uv, uv_min + (xy - xy_min) * uv_per_meter, atol=1e-5):
        raise ValueError("The terrain UV map must align with world X and Y.")
    patch_min = uv_min + (np.asarray(patch_min_xy) - xy_min) * uv_per_meter
    patch_max = uv_min + (np.asarray(patch_max_xy) - xy_min) * uv_per_meter
    if np.any(patch_min < uv_min) or np.any(patch_max > uv_min + uv_range):
        raise ValueError(
            "The lunar surface detail patch lies outside the terrain mesh."
        )
    return patch_min, patch_max


def _crop_texture(
    image: np.ndarray, uv_min: np.ndarray, uv_max: np.ndarray
) -> np.ndarray:
    import cv2

    height, width = image.shape[:2]
    sx, sy = (uv_max - uv_min) * (width, height) / _RESOLUTION
    # PNG rows increase downwards while the terrain's V coordinate grows north.
    transform = np.array(
        [
            [sx, 0, uv_min[0] * width + (sx - 1) / 2],
            [0, sy, (1.0 - uv_max[1]) * height + (sy - 1) / 2],
        ]
    )
    return cv2.warpAffine(
        image,
        transform,
        (_RESOLUTION, _RESOLUTION),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _make_detail_maps(
    albedo: np.ndarray,
    normal: np.ndarray,
    uv_min: np.ndarray,
    uv_max: np.ndarray,
    *,
    patch_min_xy: tuple[float, float],
    patch_max_xy: tuple[float, float],
    reference_style: bool,
    close_up: bool = False,
    measured_patch: MeasuredGroundPatch | None = None,
) -> tuple[np.ndarray, ...]:
    import cv2

    rng = np.random.default_rng(_SEED)
    patch_width_m = patch_max_xy[0] - patch_min_xy[0]

    def noise(cell_size_m: float) -> np.ndarray:
        cells = max(1, round(patch_width_m / cell_size_m))
        if close_up:
            # Filter white noise on an oversampled grid. Bicubic interpolation
            # of a single random value per cell leaves visible axes in the normals.
            side = min(_RESOLUTION, 4 * cells)
            sigma = max(0.5, 0.40 * side / cells)
            grid = rng.standard_normal((side, side), dtype=np.float32)
            grid = cv2.GaussianBlur(grid, (0, 0), sigma)
            grid *= 1.8 * sigma
            if side == _RESOLUTION:
                return grid
        else:
            grid = rng.random((cells, cells), dtype=np.float32) * 2 - 1
        return cv2.resize(
            grid, (_RESOLUTION, _RESOLUTION), interpolation=cv2.INTER_CUBIC
        )

    layers = (
        (0.67, 0.20, 0.0035),
        (0.25, 0.20, 0.0030),
        (0.089, 0.17, 0.0017),
        (0.033, 0.09, 0.0005),
    )
    pebble_layers = ((0.17, 0.60, 0.038), (0.057, 0.47, 0.015))
    if close_up:
        layers = (
            (9.0, 0.068, 0.090),
            (2.6, 0.040, 0.060),
            (0.64, 0.029, 0.0220),
            (0.15, 0.035, 0.003),
            (0.038, 0.045, 0.0009),
        )
        pebble_layers = ((0.13, 0.24, 0.020), (0.054, 0.18, 0.0075))
    elif reference_style:
        # Broad variations in dust tone are visible across the smooth plains.
        # Keep their slopes gentle so a low Sun does not turn them into hummocks.
        layers = (
            (15.0, 0.065, 0.065),
            (4.6, 0.034, 0.030),
            (0.85, 0.022, 0.006),
            (0.19, 0.033, 0.003),
            (0.052, 0.070, 0.0028),
        )
        pebble_layers = ((0.26, 0.34, 0.062), (0.095, 0.25, 0.026))

    # Modulate the original coarse color with overlapping dust patterns and
    # sparse pebble-shaped spots. The height field feeds shading only.
    color = np.ones((_RESOLUTION, _RESOLUTION), dtype=np.float32)
    relief = np.zeros_like(color)
    fine_soil_relief = None
    for cell_size_m, contrast, height_m in layers:
        layer = noise(cell_size_m)
        color += contrast * layer
        layer_relief = height_m * layer
        relief += layer_relief
        if close_up and cell_size_m == 0.038:
            fine_soil_relief = layer_relief

    texel_size_m = patch_width_m / _RESOLUTION
    band = None
    roughness = None
    if close_up:
        from srb.cli.commands.agent_snapshot_gravel import gravel_band_weight

        # Sample world coordinates at PNG texel centres. Row 0 faces north.
        offset = (np.arange(_RESOLUTION, dtype=np.float32) + 0.5) * texel_size_m
        band = gravel_band_weight(
            patch_min_xy[0] + offset[None, :], patch_max_xy[1] - offset[:, None]
        )
        # Dust infill softens low spots between hummocks. Estimate the local
        # grade at metre scale before stamping impacts and exposed fragments.
        depth = _smooth_ground(relief, 1.2, texel_size_m) - relief
        infill = np.clip(depth / 0.045, 0.0, 1.0) * (1.0 - band)
        relief += 0.45 * infill * depth
        color += infill * (0.028 - 0.35 * (color - 1.0))
        del depth, infill
        # Fine dust has little intrinsic contrast. Broken material has more
        # grain-to-grain variation even at the same illumination.
        color += (0.030 + 0.035 * band) * noise(0.018)
    if reference_style:
        # Broken rock occurs in patches and along exposed sections of crater rims.
        gravel = np.clip(1.8 * (noise(6.4) - 0.10), 0.0, 1.0)
        if band is not None:
            np.maximum(0.20 * gravel, band, out=gravel)
        _add_crater_relief(
            relief, color, gravel, rng, texel_size_m, near_field=close_up
        )
        if band is not None:
            from srb.cli.commands.agent_snapshot_fragments import add_embedded_fragments

            # Round off the exposed shoulder at metre scale.
            shoulder = _smooth_ground(band, 0.34, texel_size_m)
            relief += 0.115 * shoulder
            color += 0.055 * shoulder
            add_embedded_fragments(
                relief, color, gravel, texel_size_m, np.random.default_rng(_SEED + 3)
            )
            # A single material transitions from powder to exposed mineral.
            # Keep both rough; the roughness map is linear (raw) in USD and MDL.
            roughness = np.rint(237.0 - 35.0 * gravel).astype(np.uint8)
        if fine_soil_relief is not None:
            # This layer already contributes at unit strength. Use the raw
            # mask to give dust 0.7x and gravel on exposed rims up to 1.5x.
            relief += fine_soil_relief * (0.8 * gravel - 0.3)
        gravel *= 0.85
        gravel += 0.15

    for cell_size_m, contrast, height_m in pebble_layers:
        pebbles = noise(cell_size_m)
        np.maximum(pebbles - 0.64, 0.0, out=pebbles)
        if reference_style:
            pebbles *= gravel
        color += contrast * pebbles
        relief += height_m * pebbles

    if band is not None:
        # Mineral faces show through an uneven dust cover within the deposit.
        faces = np.clip(0.45 + 1.7 * noise(0.23), 0.0, 1.0) * band
        color += 0.13 * faces
        relief += 0.008 * faces

    dh_drow, dh_dx = np.gradient(relief, texel_size_m)
    detailed_albedo = _crop_texture(albedo, uv_min, uv_max)
    if reference_style:
        coarse_gray = cv2.cvtColor(detailed_albedo, cv2.COLOR_BGR2GRAY).astype(
            np.float32
        )
        coarse_gray -= np.median(coarse_gray[::8, ::8])
        base = 128.0 if close_up else 111.0
        brightness = (base + np.clip(0.45 * coarse_gray, -10, 10)) * color
        if measured_patch is not None:
            measured_patch.blend(
                (dh_drow, dh_dx),
                brightness,
                roughness,
                west=patch_min_xy[0],
                north=patch_max_xy[1],
                spacing=texel_size_m,
            )
        gains = (1.0, 1.0, 1.0) if close_up else (0.975, 0.995, 1.01)
        for channel, gain in enumerate(gains):  # BGR
            detailed_albedo[..., channel] = np.clip(
                brightness * gain + 0.5, 0, 255
            ).astype(np.uint8)
    else:
        for channel in range(3):
            detailed_albedo[..., channel] = np.clip(
                detailed_albedo[..., channel] * color + 0.5, 0, 255
            ).astype(np.uint8)

    # OpenCV decodes BGR. Keep this channel order when adding relief normals.
    detailed_normal = _crop_texture(normal, uv_min, uv_max)
    nx = detailed_normal[..., 2].astype(np.float32) / 127.5 - 1.0 - dh_dx
    ny = detailed_normal[..., 1].astype(np.float32) / 127.5 - 1.0 + dh_drow
    nz = detailed_normal[..., 0].astype(np.float32) / 127.5 - 1.0
    length = np.sqrt(nx * nx + ny * ny + nz * nz)
    for channel, component in enumerate((nz, ny, nx)):
        detailed_normal[..., channel] = np.clip(
            (component / length + 1.0) * 127.5 + 0.5, 0, 255
        ).astype(np.uint8)
    if roughness is not None:
        return detailed_albedo, detailed_normal, roughness
    return detailed_albedo, detailed_normal


def _smooth_ground(
    field: np.ndarray, radius_m: float, texel_size_m: float
) -> np.ndarray:
    """Filter broad terrain features on a reduced grid at a fixed physical scale."""
    import cv2

    reduced = cv2.resize(field, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
    smooth = cv2.GaussianBlur(reduced, (0, 0), radius_m / (8 * texel_size_m))
    return cv2.resize(
        smooth, (field.shape[1], field.shape[0]), interpolation=cv2.INTER_LINEAR
    )


def _add_crater_relief(
    relief: np.ndarray,
    color: np.ndarray,
    gravel: np.ndarray,
    rng: np.random.Generator,
    texel_size_m: float,
    *,
    near_field: bool = False,
) -> None:
    """Stamp shallow bowls and discontinuous ejecta into the material maps."""
    width_m = relief.shape[1] * texel_size_m
    area_ratio = (width_m / (_REFERENCE_PATCH_MAX[0] - _REFERENCE_PATCH_MIN[0])) ** 2
    radii_m = np.concatenate(
        (
            rng.uniform(0.28, 1.25, round(64 * area_ratio)),
            rng.uniform(1.8, 4.5, round(16 * area_ratio)),
        )
    )
    if near_field:
        # Small, partly filled depressions break up broad smooth soil. Sample
        # their sizes in metres, favouring small marks. Draw them independently
        # so adding more marks does not change the user's soil-noise layers.
        impact_rng = np.random.default_rng(_SEED + 2)
        area = relief.size * texel_size_m**2
        u = impact_rng.random(round(_SMALL_IMPACTS_PER_M2 * area))
        small_radii = 0.075 / (1.0 - u * (1.0 - 0.075 / 0.48))
        _stamp_craters(
            relief, color, gravel, impact_rng, texel_size_m, small_radii, degraded=True
        )
    _stamp_craters(relief, color, gravel, rng, texel_size_m, radii_m)


def _stamp_craters(
    relief: np.ndarray,
    color: np.ndarray,
    gravel: np.ndarray,
    rng: np.random.Generator,
    texel_size_m: float,
    radii_m: np.ndarray,
    *,
    degraded: bool = False,
) -> None:
    for radius_m in radii_m:
        radius_px = radius_m / texel_size_m
        border = int(np.ceil(1.7 * radius_px))
        row, col = rng.integers(border, np.subtract(relief.shape, border))
        delta = np.arange(-border, border + 1, dtype=np.float32) / radius_px
        dx, dy = delta[None, :], delta[:, None]
        phase = rng.uniform(0, 2 * np.pi)
        u = dx * np.cos(phase) + dy * np.sin(phase)
        v = (dy * np.cos(phase) - dx * np.sin(phase)) / rng.uniform(0.70, 1.0)
        angle = np.arctan2(v, u)
        outline = 1.0 + 0.055 * np.sin(3 * angle + phase)
        distance = np.hypot(u, v) / outline
        bowl = np.square(np.maximum(1.0 - distance * distance, 0.0))
        rim = np.exp(-np.square((distance - 1.0) / rng.uniform(0.14, 0.25)))
        exposed = np.clip(
            0.38 + 0.55 * np.cos(angle - phase) + 0.22 * np.sin(3 * angle), 0.0, 1.0
        )
        ejecta = exposed * np.exp(-np.square((distance - 1.08) / 0.24))
        region = np.s_[row - border : row + border + 1, col - border : col + border + 1]
        depth = rng.uniform(0.055, 0.14)
        if degraded:
            # An infilled floor and an incomplete lip leave a shallow hollow.
            # Relief casts the directional shading; ejecta has a subtle,
            # direction-independent reflectance change.
            freshness = rng.uniform(0.18, 1.0)
            bowl = np.minimum(bowl, 0.45 + 0.55 * freshness)
            depth *= freshness
            ejecta *= freshness
        relief[region] += radius_m * depth * (0.42 * rim * exposed - bowl)
        color[region] += 0.11 * ejecta
        np.maximum(gravel[region], ejecta, out=gravel[region])
