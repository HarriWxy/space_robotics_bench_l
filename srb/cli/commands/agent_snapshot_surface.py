"""Add synthetic near-field regolith texture to the Apollo 17 dataset view."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from srb.cli.commands.agent_snapshot_chips import DEFAULT_CHIPS_PER_M2
from srb.cli.commands.agent_snapshot_gltf import (
    GroundMaterial,
    blend_ground_materials,
    discover_ground_materials,
    fine_soil_grain,
)

if TYPE_CHECKING:
    from pxr import UsdGeom, UsdShade

    from srb._typing import AnyEnv
    from srb.cli.commands.agent_snapshot_calibration import SnapshotCalibration
    from srb.cli.commands.agent_snapshot_measured import MeasuredGroundPatch


_RESOLUTION = 8192
_SEED = 17
_DETAIL_NORMAL_STRENGTH = 0.65
_DETAIL_GRAIN_CONTRAST = 0.12  # RMS variation in linear diffuse reflectance.
_DETAIL_TILE_SIZE_M = 1.5
_DETAIL_TILE_PX = 1024
_SMALL_IMPACTS_PER_M2 = 0.43
_GROUND_GRID_SPACING_M = 0.125
_GROUND_EDGE_FADE_M = 2.0
_SOIL_HOLLOWS_PER_M2 = 0.045
_PATCH_MIN = (-24.0, -32.0)
_PATCH_MAX = (24.0, 16.0)
_REFERENCE_PATCH_MIN = (-48.0, -80.0)
_REFERENCE_PATCH_MAX = (48.0, 16.0)


def _patch_sequence(
    patches: MeasuredGroundPatch | Sequence[MeasuredGroundPatch] | None,
) -> Sequence[MeasuredGroundPatch]:
    if patches is None:
        return ()
    return patches if isinstance(patches, Sequence) else (patches,)


def validate_patch_footprints(patches: Sequence[MeasuredGroundPatch]) -> None:
    """Require distinct sample interiors in world XY; shared edges are allowed."""
    for i, j in combinations(range(len(patches)), 2):
        first, second = patches[i].bounds, patches[j].bounds
        overlap = np.minimum(first[1], second[1]) - np.maximum(first[0], second[0])
        if np.all(overlap > 1e-9):
            raise ValueError(
                f"Measured ground patches {i + 1} and {j + 1} overlap in world XY. "
                "Select distinct center_xy_m coordinates for these samples."
            )


@dataclass
class PreparedLunarGround:
    """Near-atlas pixels and map coordinates captured from the original baked DEM."""

    bounds: tuple[tuple[float, float], tuple[float, float]]
    uv: tuple[np.ndarray, np.ndarray]
    images: tuple[np.ndarray, ...]
    source_albedo: np.ndarray
    source_paths: dict[str, Path]
    relief: dict
    patches: tuple[dict, ...]
    ground_materials: tuple[GroundMaterial, ...] = ()


def _terrain_shaders(mesh: UsdGeom.Mesh):
    from pxr import UsdShade

    stage = mesh.GetPrim().GetStage()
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

    return material, albedo, normal, roughness, occlusion


def prepare_lunar_ground_relief(
    mesh: UsdGeom.Mesh,
    *,
    calibration: SnapshotCalibration,
    measured_patch: MeasuredGroundPatch | Sequence[MeasuredGroundPatch] | None = None,
    ground_relief_strength: float = 1.0,
    prominent_craters: bool = False,
) -> PreparedLunarGround:
    """Bake the atlas and author terrain geometry in the current pre-physics edit target."""
    if calibration is None:
        raise ValueError(
            "Geometric lunar relief requires a calibrated reference surface."
        )
    return _prepare_ground(
        mesh,
        True,
        calibration,
        _patch_sequence(measured_patch),
        ground_relief_strength,
        prominent_craters=prominent_craters,
    )


def _prepare_ground(
    mesh: UsdGeom.Mesh,
    reference_style: bool,
    calibration: SnapshotCalibration | None,
    patches: Sequence[MeasuredGroundPatch],
    ground_relief_strength: float,
    *,
    prominent_craters: bool = False,
) -> PreparedLunarGround:
    import cv2

    _, albedo, normal, roughness, occlusion = _terrain_shaders(mesh)
    close_up = reference_style and calibration is not None
    if not np.isfinite(ground_relief_strength) or not 0 <= ground_relief_strength <= 1:
        raise ValueError("Ground relief strength must be between 0 and 1.")
    if prominent_craters and not (close_up and ground_relief_strength > 0):
        raise ValueError(
            "Prominent craters require a calibrated reference surface with geometric relief."
        )
    if patches and not close_up:
        raise ValueError(
            "Measured ground patches require a calibrated reference surface."
        )
    patch_min, patch_max = _PATCH_MIN, _PATCH_MAX
    if reference_style and (
        calibration is None or not _fixed_camera_fits_patch(mesh, calibration)
    ):
        patch_min, patch_max = _REFERENCE_PATCH_MIN, _REFERENCE_PATCH_MAX
    uv_min, uv_max = _patch_uv_bounds(mesh, patch_min, patch_max)
    # Capture the original asset paths before replacing the near-field maps.
    sources = {"distant_diffuse_texture": albedo, "distant_normal_texture": normal}
    if close_up:
        sources.update(
            distant_roughness_texture=roughness, distant_ao_texture=occlusion
        )
    source_paths = {}
    for name, source in sources.items():
        asset = source.GetInput("file").Get()
        if asset is None or not asset.resolvedPath:
            raise ValueError(
                f"Cannot resolve the terrain texture at {source.GetPath()}."
            )
        source_paths[name] = Path(asset.resolvedPath)
    source_maps = []
    for name in ("distant_diffuse_texture", "distant_normal_texture"):
        path = source_paths[name]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read the terrain texture {path}.")
        source_maps.append(image)

    ground_materials = discover_ground_materials() if close_up else ()
    detail_maps = _make_detail_maps(
        *source_maps,
        uv_min,
        uv_max,
        patch_min_xy=patch_min,
        patch_max_xy=patch_max,
        reference_style=reference_style,
        close_up=close_up,
        measured_patch=patches,
        ground_materials=ground_materials,
        ground_relief_strength=ground_relief_strength if close_up else 0.0,
    )
    relief_info = {"strength": ground_relief_strength}
    if close_up and ground_relief_strength > 0:
        from srb.cli.commands.agent_snapshot_ground_mesh import displace_ground_mesh

        detail_maps, height_grid = detail_maps[:-1], detail_maps[-1]
        # relief_info["synthetic_foothills"] = _add_foothills(
        #     height_grid, patch_min, patch_max, ground_relief_strength
        # )
        if prominent_craters:
            relief_info["synthetic_craters"] = _add_prominent_craters(
                height_grid, patch_min, patch_max, patches, ground_relief_strength
            )
        relief_info.update(
            displace_ground_mesh(mesh, height_grid, (patch_min, patch_max)),
            grid_shape=list(height_grid.shape),
            edge_fade_m=_GROUND_EDGE_FADE_M,
            synthetic_hollows_per_m2=_SOIL_HOLLOWS_PER_M2,
        )
    return PreparedLunarGround(
        (patch_min, patch_max),
        (uv_min, uv_max),
        detail_maps,
        source_maps[0],
        source_paths,
        relief_info,
        tuple(
            patch.metadata(visual_only=not ground_relief_strength) for patch in patches
        ),
        ground_materials,
    )


def bake_lunar_surface_usd(
    source_usd: Path,
    directory: Path,
    *,
    reference_style: bool = False,
    calibration: SnapshotCalibration | None = None,
    measured_patch: MeasuredGroundPatch | Sequence[MeasuredGroundPatch] | None = None,
    ground_chip_density: float = DEFAULT_CHIPS_PER_M2,
    ground_band_chip_density: float | None = None,
    ground_grain_strength: float = 1.0,
    ground_relief_strength: float = 1.0,
    prominent_craters: bool = False,
) -> dict:
    """Write a reusable terrain layer and the local textures it references."""
    from pxr import Usd, UsdGeom, UsdUtils

    directory = directory.resolve()
    stage = Usd.Stage.CreateNew(str(directory / "terrain.usdc"))
    layer = stage.GetRootLayer()
    layer.subLayerPaths = [str(source_usd.resolve(strict=True))]
    root = stage.GetPrimAtPath("/Terrain")
    mesh = UsdGeom.Mesh.Get(stage, "/Terrain/geom")
    if not root or not mesh:
        raise ValueError(f"Missing Apollo terrain mesh in {source_usd}")
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    close_up = reference_style and calibration is not None
    prepared = _prepare_ground(
        mesh,
        reference_style,
        calibration,
        _patch_sequence(measured_patch),
        ground_relief_strength if close_up else 0.0,
        prominent_craters=prominent_craters,
    )
    detail = _author_surface_detail(
        mesh,
        directory,
        prepared,
        reference_style=reference_style,
        close_up=close_up,
        ground_chip_density=ground_chip_density,
        ground_band_chip_density=ground_band_chip_density,
        ground_grain_strength=ground_grain_strength,
    )

    # The cache publisher moves the completed directory after this call. Only
    # the generated images move with it. The source DEM and scans stay in place.
    def local_asset_path(asset: str) -> str:
        path = Path(asset)
        return (
            path.relative_to(directory).as_posix()
            if path.is_relative_to(directory / "surface_detail")
            else asset
        )

    UsdUtils.ModifyAssetPaths(layer, local_asset_path)
    layer.Save()
    return detail


def set_lunar_surface_daylight(env: AnyEnv) -> None:
    """Use neutral daylight for calibrated reference captures."""
    import omni.usd
    from pxr import Usd, UsdLux

    stage = omni.usd.get_context().get_stage()
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        sun = UsdLux.DistantLight.Get(stage, env.unwrapped.cfg.scene.sunlight.prim_path)
        sun.CreateEnableColorTemperatureAttr().Set(False)


def apply_lunar_surface_detail(
    env: AnyEnv,
    output: Path,
    *,
    reference_style: bool = False,
    calibration: SnapshotCalibration | None = None,
    measured_patch: MeasuredGroundPatch | Sequence[MeasuredGroundPatch] | None = None,
    ground_chip_density: float = DEFAULT_CHIPS_PER_M2,
    ground_band_chip_density: float | None = None,
    ground_grain_strength: float = 1.0,
    ground_relief_strength: float | None = None,
    prepared_relief: PreparedLunarGround | None = None,
) -> dict:
    """Add near-field regolith detail to the live terrain material."""
    import omni.usd
    from pxr import Sdf, Usd, UsdGeom

    stage = omni.usd.get_context().get_stage()
    scenery = Sdf.Path(env.unwrapped.cfg.scene.scenery.prim_path)
    mesh = UsdGeom.Mesh.Get(stage, scenery.AppendChild("geom"))
    if not mesh:
        raise ValueError(f"Expected an Apollo 17 terrain mesh under {scenery}.")
    close_up = reference_style and calibration is not None
    if prepared_relief is None:
        if close_up and ground_relief_strength:
            raise ValueError("Prepare geometric lunar relief before starting physics.")
        prepared_relief = _prepare_ground(
            mesh, reference_style, calibration, _patch_sequence(measured_patch), 0.0
        )
    elif not close_up or (
        ground_relief_strength is not None
        and prepared_relief.relief["strength"] != ground_relief_strength
    ):
        raise ValueError(
            "The prepared terrain requires matching calibrated reference settings."
        )
    if close_up:
        set_lunar_surface_daylight(env)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        return _author_surface_detail(
            mesh,
            output,
            prepared_relief,
            reference_style=reference_style,
            close_up=close_up,
            ground_chip_density=ground_chip_density,
            ground_band_chip_density=ground_band_chip_density,
            ground_grain_strength=ground_grain_strength,
        )


def _author_surface_detail(
    mesh: UsdGeom.Mesh,
    output: Path,
    prepared_relief: PreparedLunarGround,
    *,
    reference_style: bool,
    close_up: bool,
    ground_chip_density: float,
    ground_band_chip_density: float | None,
    ground_grain_strength: float,
) -> dict:
    """Author the generated maps, UVs, material bindings and chip instances."""
    import cv2
    from pxr import Sdf, UsdGeom, UsdShade, Vt

    stage = mesh.GetPrim().GetStage()
    material, albedo, normal, roughness, occlusion = _terrain_shaders(mesh)
    material_path = material.GetPath()
    patch_min, patch_max = prepared_relief.bounds
    uv_min, uv_max = prepared_relief.uv
    patch_width_m = patch_max[0] - patch_min[0]
    folder = output / "surface_detail"
    folder.mkdir(parents=True, exist_ok=True)
    albedo_path = folder / "albedo.png"
    normal_path = folder / "normal.png"
    map_targets = [(albedo, albedo_path), (normal, normal_path)]
    if close_up:
        map_targets.append((roughness, folder / "roughness.png"))
    for (_, path), image in zip(map_targets, prepared_relief.images, strict=True):
        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"Cannot write the terrain detail texture {path}.")

    # Apply the near-field mapping directly to the primary UVs so RTX's
    # preview-surface shader reads them even without a transform node.
    # Preserve the original UVs for any channels still using the coarse bake.
    primvars = UsdGeom.PrimvarsAPI(mesh.GetPrim())
    st = primvars.GetPrimvar("st")
    original_st = st.Get()
    coarse_st = primvars.CreatePrimvar("st1", st.GetTypeName(), st.GetInterpolation())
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
        original_gray = cv2.cvtColor(prepared_relief.source_albedo, cv2.COLOR_BGR2GRAY)
        h, w = original_gray.shape
        # Use the same local neutral reference as the high-resolution atlas.
        x0, y0 = np.floor((uv_min[0] * w, (1 - uv_max[1]) * h)).astype(int)
        x1, y1 = np.ceil((uv_max[0] * w, (1 - uv_min[1]) * h)).astype(int)
        gray_center = np.median(original_gray[max(0, y0) : y1, max(0, x0) : x1]) / 255.0
        fine_soil = next(
            (m for m in prepared_relief.ground_materials if m.role == "fine_soil"), None
        )
        _bind_detail_normal(
            material,
            folder,
            uv_min,
            uv_max,
            patch_width_m,
            ground_grain_strength,
            prepared_relief.source_paths,
            float(gray_center),
            fine_soil,
        )
        from srb.cli.commands.agent_snapshot_chips import add_ground_chips

        chips = add_ground_chips(
            mesh, (patch_min, patch_max), ground_chip_density, ground_band_chip_density
        )

    metadata = {
        "synthetic_surface_detail": True,
        "source_albedo_size_px": list(prepared_relief.source_albedo.shape[1::-1]),
        "texture_size_px": [_RESOLUTION, _RESOLUTION],
        "patch_bounds_xy_m": [list(patch_min), list(patch_max)],
        "texel_size_m": patch_width_m / _RESOLUTION,
        "seed": _SEED,
        "albedo": albedo_path.relative_to(output).as_posix(),
        "normal": normal_path.relative_to(output).as_posix(),
    }
    if reference_style:
        metadata["style"] = "reference"
        metadata["style_version"] = 7 if close_up else 2
    if close_up:
        metadata["gltf_ground_materials"] = [
            material.metadata() for material in prepared_relief.ground_materials
        ]
        metadata["ground_relief"] = prepared_relief.relief
        if prepared_relief.relief["strength"] > 0:
            metadata["style_version"] = 10
        metadata["embedded_chips"] = chips
        metadata["roughness"] = (
            (folder / "roughness.png").relative_to(output).as_posix()
        )
        if len(prepared_relief.patches) == 1:
            metadata["measured_ground_patch"] = prepared_relief.patches[0]
        elif prepared_relief.patches:
            metadata["measured_ground_patches"] = list(prepared_relief.patches)
        metadata["detail_normal"] = {
            "shader": "LunarRegolith (OmniPBRBase)",
            "filename_next_to_normal": "detail_normal.png",
            "grain_filename_next_to_normal": "detail_grain.png",
            "source": (
                f"high-pass glTF {fine_soil.name} diffuse and tangent normal"
                if fine_soil
                else "synthetic metric grain, shared fine normal and reflectance"
            ),
            "sampling": "hex tiling with shared terrain-UV rotations, offsets and unit scale",
            "linear_grain_contrast": _DETAIL_GRAIN_CONTRAST * ground_grain_strength,
            "tile_size_m": _DETAIL_TILE_SIZE_M,
            "size_px": _DETAIL_TILE_PX,
            "strength": _DETAIL_NORMAL_STRENGTH * ground_grain_strength,
        }
        if fine_soil is None:
            metadata["detail_normal"]["seed"] = _SEED + 1
        metadata["sun_color_temperature_enabled"] = False
        metadata["patch_selection"] = (
            "fixed_camera" if patch_min == _PATCH_MIN else "wide_fallback"
        )
    return metadata


def _make_grain_maps() -> tuple[np.ndarray, np.ndarray]:
    """Generate seamless, aligned tangent normals and linear reflectance variation."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(_SEED + 1)
    spacing = _DETAIL_TILE_SIZE_M / _DETAIL_TILE_PX
    shape = (_DETAIL_TILE_PX, _DETAIL_TILE_PX)
    height = np.zeros(shape, dtype=np.float32)
    # Horizontal Gaussian radius and vertical RMS, both in metres.
    for radius, rms_height in ((0.011, 0.0010), (0.0035, 0.00030)):
        noise = rng.standard_normal(shape, dtype=np.float32)
        band = gaussian_filter(noise, sigma=radius / spacing, mode="wrap")
        band -= band.mean()
        band /= band.std()
        height += rms_height * band

    # Small exposed grains rise from the finer bed. Give them their own tone
    # independently of sun direction; all directional shading comes from normals.
    exposed = np.clip(band - 0.75, 0.0, 2.5)
    height += 0.0012 * exposed
    mineral = gaussian_filter(
        rng.standard_normal(shape, dtype=np.float32), 0.9, mode="wrap"
    )
    grain = 0.8 * mineral / mineral.std() + 0.6 * exposed / exposed.std()
    grain -= grain.mean()
    grain /= grain.std()
    grain_map = np.rint(128.0 + 42.0 * grain).clip(0, 255).astype(np.uint8)

    # PNG rows increase south, whereas tangent +Y points north.
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) / (2 * spacing)
    dr = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) / (2 * spacing)
    bgr = np.stack((np.ones_like(height), dr, -dx), axis=-1)
    bgr /= np.linalg.norm(bgr, axis=-1, keepdims=True)
    normal_map = np.rint((bgr + 1) * 127.5).clip(0, 255).astype(np.uint8)
    return normal_map, grain_map


def _bind_detail_normal(
    material: UsdShade.Material,
    folder: Path,
    uv_min: np.ndarray,
    uv_max: np.ndarray,
    patch_width_m: float,
    grain_strength: float,
    distant_maps: dict[str, Path],
    gray_center: float,
    fine_soil: GroundMaterial | None = None,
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
    mdl = Path(__file__).with_name("LunarRegolith.mdl").resolve()
    shader.SetSourceAsset(Sdf.AssetPath(str(mdl)), "mdl")
    shader.SetSourceAssetSubIdentifier("LunarRegolith", "mdl")
    types = Sdf.ValueTypeNames

    def texture(name: str, path: Path, color_space: str = "raw") -> None:
        slot = shader.CreateInput(name, types.Asset)
        slot.Set(Sdf.AssetPath(str(path.resolve())))
        slot.GetAttr().SetColorSpace(color_space)

    detail_path = folder / "detail_normal.png"
    grain_path = folder / "detail_grain.png"
    normal_map, grain_map = (
        fine_soil_grain(fine_soil, _DETAIL_TILE_PX) if fine_soil else _make_grain_maps()
    )
    write_map(detail_path, normal_map)
    write_map(grain_path, grain_map)
    texture("diffuse_texture", folder / "albedo.png", "sRGB")
    texture("normalmap_texture", folder / "normal.png")
    texture("detail_normalmap_texture", detail_path)
    texture("grain_texture", grain_path)
    repeat = patch_width_m / _DETAIL_TILE_SIZE_M
    shader.CreateInput("detail_texture_scale", types.Float2).Set(Gf.Vec2f(repeat))
    shader.CreateInput("detail_bump_factor", types.Float).Set(
        _DETAIL_NORMAL_STRENGTH * grain_strength
    )
    shader.CreateInput("grain_contrast", types.Float).Set(
        _DETAIL_GRAIN_CONTRAST * grain_strength
    )

    texture("reflectionroughness_texture", folder / "roughness.png")

    # All four original channels use the native full-terrain UVs. The shader
    # reads the diffuse PNG as code values and recenters it into the near
    # atlas's neutral lunar-soil palette before converting to linear light.
    for key, path in distant_maps.items():
        texture(key, path)
    shader.CreateInput("distant_uv_scale", types.Float2).Set(
        Gf.Vec2f(*(uv_max - uv_min).tolist())
    )
    shader.CreateInput("distant_uv_offset", types.Float2).Set(
        Gf.Vec2f(*uv_min.tolist())
    )
    shader.CreateInput("atlas_edge_uv", types.Float).Set(2.0 / patch_width_m)
    shader.CreateInput("distant_gray_center", types.Float).Set(gray_center)

    # MDL uses the near-field UVs for every channel, including the original AO.
    ao_path = distant_maps["distant_ao_texture"]
    image = cv2.imread(str(ao_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read {ao_path}.")
    crop = (
        image[:1, :1]
        if image.max() == image.min()
        else _crop_texture(image, uv_min, uv_max)
    )
    path = folder / "mdl_ao.png"
    write_map(path, crop)
    texture("ao_texture", path)

    output = shader.CreateOutput("out", types.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(output)


def _fixed_camera_fits_patch(
    mesh: UsdGeom.Mesh, calibration: SnapshotCalibration
) -> bool:
    """Select the near atlas from the DEM before PhysX creates the collider."""
    import cv2

    from srb.cli.commands.agent_snapshot_dataset import (
        _CAMERA_HEIGHT_M,
        _CAMERA_LOOK_Y_M,
    )
    from srb.cli.commands.agent_snapshot_ground_mesh import terrain_ray_distances

    origin = np.array([0.0, 0.0, 100.0])
    vertical = terrain_ray_distances(mesh, origin, np.array([[0.0, 0.0, -1.0]]))[0]
    if not np.isfinite(vertical):
        return False
    eye = np.array([0.0, 0.0, origin[2] - vertical + _CAMERA_HEIGHT_M])
    forward = np.array([0.0, _CAMERA_LOOK_Y_M, -_CAMERA_HEIGHT_M])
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
    directions = forward + rays[:, :1] * right + rays[:, 1:] * down
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    distances = terrain_ray_distances(mesh, eye, directions)
    if not np.isfinite(distances).all():
        return False
    xy = eye[:2] + distances[:, None] * directions[:, :2]
    return bool(((xy >= inner_min) & (xy <= inner_max)).all())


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
    measured_patch: MeasuredGroundPatch | Sequence[MeasuredGroundPatch] | None = None,
    ground_relief_strength: float = 0.0,
    ground_materials: tuple[GroundMaterial, ...] = (),
) -> tuple[np.ndarray, ...]:
    import cv2

    patches = _patch_sequence(measured_patch)
    validate_patch_footprints(patches)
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
            (3.0, 0.068, 0.120),
            (1.6, 0.070, 0.090),
            (0.64, 0.065, 0.0420),
            (0.15, 0.055, 0.006),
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
        color += (0.012 + 0.053 * band) * noise(0.018)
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
        # Retain just a trace of pebble relief on the close-up dust plain.
        floor = 0.05 if close_up else 0.15
        gravel *= 1.0 - floor
        gravel += floor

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
        if ground_materials and band is not None:
            # Expose patches of coarser soil on local rises between dust-filled lows.
            rise = relief - _smooth_ground(relief, 0.85, texel_size_m)
            exposed = np.clip((rise - 0.015) / 0.080, 0.0, 1.0)
            material_band = np.maximum(band, 0.75 * exposed)
            brightness += 20.0 * (material_band - band)
            blend_ground_materials(
                ground_materials,
                brightness,
                (dh_drow, dh_dx),
                roughness,
                material_band,
                texel_size_m,
                patch_min_xy[0],
                patch_max_xy[1],
            )
        tints = []
        for patch in patches:
            tint = patch.blend(
                (dh_drow, dh_dx),
                brightness,
                roughness,
                west=patch_min_xy[0],
                north=patch_max_xy[1],
                spacing=texel_size_m,
                relief=relief if ground_relief_strength > 0 else None,
            )
            if tint is not None:
                tints.append(tint)
        gains = (1.0, 1.0, 1.0) if close_up else (0.975, 0.995, 1.01)
        for channel, gain in enumerate(gains):  # BGR
            detailed_albedo[..., channel] = np.clip(
                brightness * gain + 0.5, 0, 255
            ).astype(np.uint8)
        for tint in tints:
            tint.apply(detailed_albedo)
    else:
        for channel in range(3):
            detailed_albedo[..., channel] = np.clip(
                detailed_albedo[..., channel] * color + 0.5, 0, 255
            ).astype(np.uint8)

    # OpenCV decodes BGR. Keep this channel order when adding relief normals.
    height_grid = None
    if close_up and ground_relief_strength > 0:
        height_grid = _split_ground_relief(
            relief, (dh_drow, dh_dx), texel_size_m, ground_relief_strength
        )
        _add_soil_hollows(
            height_grid, patch_min_xy, patch_max_xy, patches, ground_relief_strength
        )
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
        if height_grid is not None:
            return detailed_albedo, detailed_normal, roughness, height_grid
        return detailed_albedo, detailed_normal, roughness
    return detailed_albedo, detailed_normal


def _split_ground_relief(
    relief: np.ndarray,
    slopes: tuple[np.ndarray, np.ndarray],
    texel_size_m: float,
    strength: float,
) -> np.ndarray:
    """Move resolvable wavelengths from the tangent normals to a north-up vertex grid."""
    import cv2

    n = relief.shape[0]
    width_m = n * texel_size_m
    cells = max(2, round(width_m / _GROUND_GRID_SPACING_M))
    spacing = width_m / cells
    # Area samples represent cell centres. Four adjacent cells meet at each
    # vertex; the extra row and column put edge vertices exactly on the bounds.
    means = cv2.resize(relief, (cells, cells), interpolation=cv2.INTER_AREA)
    means = np.pad(means, 1, mode="edge")
    grid = 0.25 * (means[:-1, :-1] + means[1:, :-1] + means[:-1, 1:] + means[1:, 1:])
    boundary = np.arange(cells + 1, dtype=np.float32)
    boundary = np.minimum(boundary, cells - boundary) * spacing
    fade = np.minimum(boundary / _GROUND_EDGE_FADE_M, 1.0)
    fade *= fade * (3.0 - 2.0 * fade)
    grid *= strength * fade[:, None] * fade[None, :]

    # Interpolate vertex slopes to atlas texel centres. North increases opposite
    # the row coordinate in both maps, so the row sign cancels in the subtraction.
    scale = cells / n
    transform = np.float32([[scale, 0, 0.5 * scale], [0, scale, 0.5 * scale]])
    for target, geometry_slope in zip(slopes, np.gradient(grid, spacing), strict=True):
        target -= cv2.warpAffine(
            geometry_slope,
            transform,
            (n, n),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return grid


def _add_foothills(
    heights: np.ndarray,
    low: tuple[float, float],
    high: tuple[float, float],
    strength: float,
) -> list[dict]:
    """Raise two curving spurs around the station's open valley floor, in world metres."""
    x = np.linspace(low[0], high[0], heights.shape[1], dtype=np.float32)[None, :]
    y = np.linspace(high[1], low[1], heights.shape[0], dtype=np.float32)[:, None]
    edge_distance = np.minimum(
        np.minimum(x - low[0], high[0] - x), np.minimum(y - low[1], high[1] - y)
    )
    fade = np.clip(edge_distance / _GROUND_EDGE_FADE_M, 0.0, 1.0)
    fade = fade * fade * (3.0 - 2.0 * fade)
    foothills = []
    # Centre, bearing east of north, half length, half width, crest rise and bend.
    # The taller eastern spur is on the left when looking south along the route.
    for cx, cy, bearing_deg, length, width, rise, bend in (
        (11.5, -12.5, 26.0, 19.0, 10.1, 4.8, 1.2),
        (-7.5, -22.5, -68.0, 12.8, 6.8, 1.7, 0.65),
    ):
        bearing = np.deg2rad(bearing_deg)
        dx, dy = x - cx, y - cy
        along = dx * np.sin(bearing) + dy * np.cos(bearing)
        across = dx * np.cos(bearing) - dy * np.sin(bearing)
        across -= bend * np.sin(along / 5.5)
        # A zero derivative at each toe leaves the valley floor continuous.
        profile = np.maximum(0.0, 1.0 - (along / length) ** 2 - (across / width) ** 2)
        heights += strength * rise * fade * profile**2
        foothills.append(
            {
                "center_xy_m": [cx, cy],
                "bearing_deg_east_of_north": bearing_deg,
                "half_length_m": length,
                "half_width_m": width,
                "crest_rise_m": rise * strength,
            }
        )
    return foothills


def _add_soil_hollows(
    heights: np.ndarray,
    low: tuple[float, float],
    high: tuple[float, float],
    patches: Sequence[MeasuredGroundPatch],
    strength: float,
) -> None:
    """Add irregular bowls and broken rims directly to the unmeasured soil geometry."""
    rng = np.random.default_rng(_SEED + 4)
    width = high[0] - low[0]
    spacing = width / (heights.shape[1] - 1)
    count = round(_SOIL_HOLLOWS_PER_M2 * width * (high[1] - low[1]))
    radii = 0.36 / (1.0 - rng.random(count) * (1.0 - 0.36 / 1.55))
    hollows = np.zeros_like(heights)
    _stamp_craters(
        hollows,
        None,
        None,
        rng,
        spacing,
        radii,
        degraded=True,
        depth_range=(0.14, 0.27),
    )

    x = np.linspace(low[0], high[0], heights.shape[1], dtype=np.float32)[None, :]
    y = np.linspace(high[1], low[1], heights.shape[0], dtype=np.float32)[:, None]
    # Keep measured profiles intact. The added relief reaches full amplitude
    # half a metre outside each sample and tapers off at the outer atlas edge.
    edge = np.minimum(
        np.minimum(x - low[0], high[0] - x), np.minimum(y - low[1], high[1] - y)
    )
    weight = np.clip(edge / _GROUND_EDGE_FADE_M, 0.0, 1.0)
    for patch in patches:
        (west, south), (east, north) = patch.bounds
        dx = np.maximum(np.maximum(west - x, x - east), 0.0)
        dy = np.maximum(np.maximum(south - y, y - north), 0.0)
        np.minimum(weight, np.hypot(dx, dy) / 0.5, out=weight)
    heights += strength * hollows * weight * weight * (3.0 - 2.0 * weight)


def _add_prominent_craters(
    heights: np.ndarray,
    low: tuple[float, float],
    high: tuple[float, float],
    patches: Sequence[MeasuredGroundPatch],
    strength: float,
) -> list[dict]:
    """Sculpt a few fixed landmarks in the Apollo station's near field, in metres."""
    x = np.linspace(low[0], high[0], heights.shape[1], dtype=np.float32)[None, :]
    y = np.linspace(high[1], low[1], heights.shape[0], dtype=np.float32)[:, None]
    placed = []
    # Centre XY, mean rim radius, excavation depth and angular offset (radians).
    for cx, cy, radius, depth, phase in (
        (0.3, -13.4, 1.6, 0.56, 0.3),
        (-4.1, -6.8, 1.05, 0.35, 1.8),
        (-1.0, -1.9, 0.70, 0.24, 3.2),
        (2.75, -11.35, 0.76, 0.20, 4.7),
    ):
        extent = 1.6 * radius
        # Leave each measured height sample and its blend zone intact.
        if any(
            np.hypot(max(west - cx, cx - east, 0), max(south - cy, cy - north, 0))
            <= extent + 0.5
            for (west, south), (east, north) in (patch.bounds for patch in patches)
        ):
            continue
        radial_m = np.hypot(x - cx, y - cy)
        angle = np.arctan2(y - cy, x - cx) - phase
        outline = 1.0 + 0.055 * np.cos(2 * angle) + 0.04 * np.sin(3 * angle)
        distance = radial_m / (radius * outline)
        bowl = np.maximum(1.0 - distance**2, 0.0) ** 1.5
        lip = np.exp(-(((distance - 1.0) / 0.19) ** 2))
        lip *= 0.76 + 0.24 * np.cos(3 * angle + phase)
        offset = depth * strength * (0.32 * lip - bowl)
        heights += np.where(radial_m < extent, offset, 0.0)
        placed.append(
            {
                "center_xy_m": [cx, cy],
                "radius_m": radius,
                "excavation_depth_m": depth * strength,
            }
        )
    return placed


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
    color: np.ndarray | None,
    gravel: np.ndarray | None,
    rng: np.random.Generator,
    texel_size_m: float,
    radii_m: np.ndarray,
    *,
    degraded: bool = False,
    depth_range: tuple[float, float] = (0.055, 0.14),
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
        depth = rng.uniform(*depth_range)
        if degraded:
            # An infilled floor and an incomplete lip leave a shallow hollow.
            # Relief casts the directional shading; ejecta has a subtle,
            # direction-independent reflectance change.
            freshness = rng.uniform(0.18, 1.0)
            bowl = np.minimum(bowl, 0.45 + 0.55 * freshness)
            depth *= freshness
            ejecta *= freshness
        relief[region] += radius_m * depth * (0.42 * rim * exposed - bowl)
        if color is not None:
            color[region] += 0.11 * ejecta
        if gravel is not None:
            np.maximum(gravel[region], ejecta, out=gravel[region])
