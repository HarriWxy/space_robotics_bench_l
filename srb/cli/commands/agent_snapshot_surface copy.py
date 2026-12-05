"""Add synthetic near-field regolith texture to the Apollo 17 dataset view."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from pxr import UsdGeom

    from srb._typing import AnyEnv
    from srb.cli.commands.agent_snapshot_calibration import SnapshotCalibration


_RESOLUTION = 4096
_SEED = 17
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
) -> dict:
    """Add synthetic albedo and normal detail to the live terrain material."""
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
        patch_width_m=patch_width_m,
        reference_style=reference_style,
        close_up=close_up,
    )
    folder = output / "surface_detail"
    folder.mkdir(parents=True, exist_ok=True)
    albedo_path = folder / "albedo.png"
    normal_path = folder / "normal.png"
    for path, image in zip((albedo_path, normal_path), detail_maps, strict=True):
        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"Cannot write the terrain detail texture {path}.")

    # Apply the near-field mapping directly to the primary UVs so RTX's
    # preview-surface shader reads them even without a transform node.
    # Preserve the original UVs for the coarse roughness and occlusion maps.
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
        for shader in (roughness, occlusion):
            shader.GetInput("st").ConnectToSource(coarse_uv)

        for shader, path in ((albedo, albedo_path), (normal, normal_path)):
            shader.GetInput("file").Set(Sdf.AssetPath(str(path.resolve())))
            for axis in ("wrapS", "wrapT"):
                shader.CreateInput(axis, Sdf.ValueTypeNames.Token).Set("clamp")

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
        metadata["style_version"] = 3 if close_up else 2
    if close_up:
        metadata["sun_color_temperature_enabled"] = False
        metadata["patch_selection"] = (
            "fixed_camera" if patch_min == _PATCH_MIN else "wide_fallback"
        )
    return metadata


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
    patch_width_m: float,
    reference_style: bool,
    close_up: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    rng = np.random.default_rng(_SEED)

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
            (9.0, 0.068, 0.30),
            (2.6, 0.040, 0.015),
            (0.64, 0.029, 0.010),
            (0.15, 0.035, 0.008),
            (0.038, 0.045, 0.001),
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
    # fine_soil_relief = None
    for cell_size_m, contrast, height_m in layers:
        layer = noise(cell_size_m)
        color += contrast * layer
        relief += height_m * layer
        # relief += layer_relief
        # if close_up and cell_size_m == 0.038:
        #     fine_soil_relief = layer_relief

    texel_size_m = patch_width_m / _RESOLUTION
    if close_up:
        # Grain-to-grain reflectance varies independently of the surface slopes.
        color += 0.011 * noise(0.018)
    if reference_style:
        # Broken rock occurs in patches and along exposed sections of crater rims.
        gravel = np.clip(1.8 * (noise(6.4) - 0.10), 0.0, 1.0)
        _add_crater_relief(relief, color, gravel, rng, texel_size_m)
        
        # if fine_soil_relief is not None:
        #     relief += fine_soil_relief * (0.8 * gravel - 0.3)
        gravel *= 0.85
        gravel += 0.15

    for cell_size_m, contrast, height_m in pebble_layers:
        pebbles = noise(cell_size_m)
        np.maximum(pebbles - 0.64, 0.0, out=pebbles)
        if reference_style:
            pebbles *= gravel
        color += contrast * pebbles
        relief += height_m * pebbles

    detailed_albedo = _crop_texture(albedo, uv_min, uv_max)
    if reference_style:
        coarse_gray = cv2.cvtColor(detailed_albedo, cv2.COLOR_BGR2GRAY).astype(
            np.float32
        )
        coarse_gray -= np.median(coarse_gray[::8, ::8])
        base = 128.0 if close_up else 111.0
        brightness = (base + np.clip(0.45 * coarse_gray, -10, 10)) * color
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
    dh_drow, dh_dx = np.gradient(relief, texel_size_m)
    nx = detailed_normal[..., 2].astype(np.float32) / 127.5 - 1.0 - dh_dx
    ny = detailed_normal[..., 1].astype(np.float32) / 127.5 - 1.0 + dh_drow
    nz = detailed_normal[..., 0].astype(np.float32) / 127.5 - 1.0
    length = np.sqrt(nx * nx + ny * ny + nz * nz)
    for channel, component in enumerate((nz, ny, nx)):
        detailed_normal[..., channel] = np.clip(
            (component / length + 1.0) * 127.5 + 0.5, 0, 255
        ).astype(np.uint8)
    return detailed_albedo, detailed_normal


def _add_crater_relief(
    relief: np.ndarray,
    color: np.ndarray,
    gravel: np.ndarray,
    rng: np.random.Generator,
    texel_size_m: float,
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
    for radius_m in radii_m:
        radius_px = radius_m / texel_size_m
        border = int(np.ceil(1.7 * radius_px))
        row, col = rng.integers(border, _RESOLUTION - border, size=2)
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
        relief[region] += radius_m * depth * (0.42 * rim * exposed - bowl)
        color[region] += 0.11 * ejecta
        np.maximum(gravel[region], ejecta, out=gravel[region])
