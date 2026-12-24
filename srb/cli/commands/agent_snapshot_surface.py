"""Add synthetic near-field regolith texture to the Apollo 17 dataset view."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from srb.cli.commands.agent_snapshot_chips import DEFAULT_CHIPS_PER_M2
from srb.cli.commands.agent_snapshot_dom import (
    ApolloOrtho,
    apollo17_orthophotos,
    load_apollo17_ortho,
)
from srb.cli.commands.agent_snapshot_gltf import (
    GroundMaterial,
    blend_ground_materials,
    discover_ground_materials,
    fine_soil_grain,
)
from srb.cli.commands.agent_snapshot_ground_mesh import PatchRefinement
from srb.cli.commands.agent_snapshot_regolith import (
    add_soil_texture,
    blend_soil_zones,
    crater_deposit,
    texture_sources,
)
from srb.cli.commands.agent_snapshot_settings import (
    DEFAULT_SCENE,
    GroundSettings,
    StationSettings,
)

if TYPE_CHECKING:
    from pxr import UsdGeom, UsdShade

    from srb._typing import AnyEnv
    from srb.cli.commands.agent_snapshot_calibration import SnapshotCalibration
    from srb.cli.commands.agent_snapshot_measured import MeasuredGroundPatch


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
    soil_texture_sources: int = 0
    ground: GroundSettings = DEFAULT_SCENE.ground
    refinement: PatchRefinement | None = None
    ortho: ApolloOrtho | None = None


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
    ground_grain_strength: float = 1.0,
    prominent_craters: bool = False,
    ground: GroundSettings = DEFAULT_SCENE.ground,
    station: StationSettings = DEFAULT_SCENE.station,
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
        ground_grain_strength=ground_grain_strength,
        prominent_craters=prominent_craters,
        ground=ground,
        station=station,
    )


def _prepare_ground(
    mesh: UsdGeom.Mesh,
    reference_style: bool,
    calibration: SnapshotCalibration | None,
    patches: Sequence[MeasuredGroundPatch],
    ground_relief_strength: float,
    *,
    ground_grain_strength: float,
    prominent_craters: bool = False,
    ground: GroundSettings = DEFAULT_SCENE.ground,
    station: StationSettings = DEFAULT_SCENE.station,
) -> PreparedLunarGround:
    import cv2

    _, albedo, normal, roughness, occlusion = _terrain_shaders(mesh)
    close_up = reference_style and calibration is not None
    if not close_up:
        ground = DEFAULT_SCENE.ground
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
        calibration is None or not _fixed_camera_fits_patch(mesh, calibration, station)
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

    ortho = None
    if ground.apollo17_dom_strength and (paths := apollo17_orthophotos()):
        # The original DEM predates the local synthetic and CE-4 relief.
        ortho = load_apollo17_ortho(
            paths,
            source_paths["distant_diffuse_texture"].parents[1] / "meta.json",
            np.asarray(mesh.GetPointsAttr().Get()),
            min(4096, ground.resolution_px),
        )
    ground_materials = (
        discover_ground_materials(settings=ground.materials) if close_up else ()
    )
    # Only landmarks accepted by the geometry pass may leave a material footprint.
    relief_info = {"strength": ground_relief_strength}
    landmarks = deposits = None
    if prominent_craters:
        cells = _ground_cells(patch_max[0] - patch_min[0], ground)
        landmarks = np.zeros((cells + 1, cells + 1), np.float32)
        if ground.crater_material_strength:
            deposits = np.zeros_like(landmarks)
        relief_info["synthetic_craters"] = _add_prominent_craters(
            landmarks,
            patch_min,
            patch_max,
            patches,
            ground_relief_strength,
            ground,
            deposits=deposits,
        )
        relief_info["skipped_craters"] = len(ground.craters) - len(
            relief_info["synthetic_craters"]
        )
    detail_maps, height_grid, refinement = _make_detail_maps(
        *source_maps,
        uv_min,
        uv_max,
        patch_min_xy=patch_min,
        patch_max_xy=patch_max,
        reference_style=reference_style,
        close_up=close_up,
        measured_patch=patches,
        ortho=ortho,
        ground_materials=ground_materials,
        landmark_deposits=deposits,
        ground=ground,
        ground_grain_strength=ground_grain_strength,
        ground_relief_strength=ground_relief_strength if close_up else 0.0,
    )
    if height_grid is not None:
        from srb.cli.commands.agent_snapshot_ground_mesh import displace_ground_mesh

        if ground.foothills_strength:
            relief_info["synthetic_foothills"] = _add_foothills(
                height_grid,
                patch_min,
                patch_max,
                ground_relief_strength * ground.foothills_strength,
                ground.edge_fade_m,
                patches,
            )
        if landmarks is not None:
            height_grid += landmarks
        relief_info.update(
            displace_ground_mesh(
                mesh,
                height_grid,
                (patch_min, patch_max),
                refinement=refinement,
                midground_heights=_midground_heights(ground, ground_relief_strength)
                if ground.mid_relief_strength
                else None,
            ),
            grid_shape=list(height_grid.shape),
            edge_fade_m=ground.edge_fade_m,
            synthetic_hollows_per_m2=ground.soil_hollows_per_m2,
        )
        if "synthetic_midground" in relief_info:
            relief_info["synthetic_midground"].update(
                strength=ground.mid_relief_strength * ground_relief_strength,
                seed=ground.seed + 9,
                method="sub-grid noise and shallow hollows minus their DEM interpolation",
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
        len(
            texture_sources(
                patches, (patch_max[0] - patch_min[0]) / ground.resolution_px
            )
        ),
        ground,
        refinement,
        ortho,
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
    ground: GroundSettings = DEFAULT_SCENE.ground,
    station: StationSettings = DEFAULT_SCENE.station,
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
        ground_grain_strength=ground_grain_strength,
        prominent_craters=prominent_craters,
        ground=ground,
        station=station,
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
    ground: GroundSettings = DEFAULT_SCENE.ground,
    station: StationSettings = DEFAULT_SCENE.station,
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
            mesh,
            reference_style,
            calibration,
            _patch_sequence(measured_patch),
            0.0,
            ground_grain_strength=ground_grain_strength,
            ground=ground,
            station=station,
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


def _write_map(path: Path, image: np.ndarray) -> None:
    import cv2

    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(f"Cannot write the terrain detail texture {path}.")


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
    ground = prepared_relief.ground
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
        _write_map(path, image)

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
        gray_center = float(np.median(original_gray[max(0, y0) : y1, max(0, x0) : x1]))
        distant_maps = prepared_relief.source_paths.copy()
        ortho = prepared_relief.ortho
        if ground.distant_detail_strength or ortho is not None:
            terrain_width_m = patch_width_m / float(uv_max[0] - uv_min[0])
            distant_detail = _write_distant_detail(
                folder,
                distant_maps,
                original_gray,
                terrain_width_m,
                ground,
                ortho=ortho,
                center=gray_center,
            )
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
            distant_maps,
            gray_center / 255.0,
            fine_soil,
            ground,
        )
        from srb.cli.commands.agent_snapshot_chips import (
            add_ground_chips,
            add_midground_rocks,
        )

        chips = add_ground_chips(
            mesh,
            (patch_min, patch_max),
            ground_chip_density,
            ground_band_chip_density,
            chips=ground.chips,
            gravel=ground.gravel,
            refinement=prepared_relief.refinement,
        )
        mid_rocks = add_midground_rocks(
            mesh,
            (patch_min, patch_max),
            ground.mid_rock_density,
            seed=ground.seed + 10,
            gravel=ground.gravel,
        )

    metadata = {
        "synthetic_surface_detail": True,
        "source_albedo_size_px": list(prepared_relief.source_albedo.shape[1::-1]),
        "texture_size_px": [ground.resolution_px, ground.resolution_px],
        "patch_bounds_xy_m": [list(patch_min), list(patch_max)],
        "texel_size_m": patch_width_m / ground.resolution_px,
        "seed": ground.seed,
        "albedo": albedo_path.relative_to(output).as_posix(),
        "normal": normal_path.relative_to(output).as_posix(),
    }
    if reference_style:
        metadata["style"] = "reference"
        metadata["style_version"] = 12 if close_up else 2
    if close_up:
        metadata["ground_settings"] = ground.model_dump(mode="json")
        if ortho is not None:
            metadata["style_version"] = 13
            metadata["apollo17_dom"] = {
                **ortho.metadata,
                "strength": ground.apollo17_dom_strength,
                "near_field": "base tone below measured patches and material detail",
                "near_albedo": metadata["albedo"],
                "albedo": "surface_detail/distant_albedo.png",
                "atlas_size_px": distant_detail["size_px"],
            }
        if ground.distant_detail_strength:
            metadata["synthetic_distant_detail"] = distant_detail
        if ground.mid_detail_strength or ground.material_blend_m is not None:
            metadata["style_version"] = 14
            metadata["material_transition"] = {
                "visual_only": True,
                "blend_width_m": ground.material_blend_m or ground.edge_fade_m,
                "mid_detail_strength": ground.mid_detail_strength,
                "tile_widths_m": [64, 168, 560] if ground.mid_detail_strength else [],
            }
        if mid_rocks or "synthetic_midground" in prepared_relief.relief:
            metadata["style_version"] = 15
        if mid_rocks:
            metadata["midground_rocks"] = mid_rocks
        metadata["gltf_ground_materials"] = [
            material.metadata() for material in prepared_relief.ground_materials
        ]
        metadata["ground_relief"] = prepared_relief.relief
        quilt_strength = ground_grain_strength * ground.soil_texture_strength
        if prepared_relief.soil_texture_sources and quilt_strength:
            metadata["synthetic_soil_texture"] = {
                "source_patch_count": prepared_relief.soil_texture_sources,
                "method": "rotated, overlapping high-pass reflectance and height samples",
                "visual_only": True,
                "strength": quilt_strength,
                "seed": ground.seed + 5,
            }
        if ground_grain_strength:
            metadata["visual_soil_detail"] = {
                "visual_only": True,
                "pits_per_m2": ground.soil_pits_per_m2,
                "fragments": "dust-covered upper faces of Apollo rock scans",
                "strength": ground_grain_strength,
            }
        metadata["embedded_chips"] = chips
        if ground.patch_blend_m and prepared_relief.patches:
            metadata["style_version"] = 16
            metadata["measured_material_blend"] = {
                "visual_only": True,
                "blend_width_m": ground.patch_blend_m,
                "method": "rounded world-space masks, equal-power fine detail",
            }
        if ground.crater_material_strength or ground.soil_variation_strength:
            metadata["style_version"] = 17
            metadata["soil_zones"] = {
                "visual_only": True,
                "crater_strength": ground.crater_material_strength,
                "plain_strength": ground.soil_variation_strength,
                "method": "synthetic dust, broken wall outcrops and ejecta on the near atlas",
                "seed": ground.seed + 11,
            }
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
            "linear_grain_contrast": ground.detail_grain_contrast
            * ground_grain_strength,
            "tile_size_m": ground.materials.ground_grey[0],
            "size_px": ground.detail_tile_px,
            "strength": ground.detail_normal_strength * ground_grain_strength,
        }
        if fine_soil is None:
            metadata["detail_normal"]["seed"] = ground.seed + 1
        metadata["sun_color_temperature_enabled"] = False
        metadata["patch_selection"] = (
            "fixed_camera" if patch_min == _PATCH_MIN else "wide_fallback"
        )
    return metadata


def _make_grain_maps(ground: GroundSettings) -> tuple[np.ndarray, np.ndarray]:
    """Generate seamless, aligned tangent normals and linear reflectance variation."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(ground.seed + 1)
    spacing = ground.materials.ground_grey[0] / ground.detail_tile_px
    shape = (ground.detail_tile_px, ground.detail_tile_px)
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
    fine_soil: GroundMaterial | None,
    ground: GroundSettings,
) -> None:
    """Add an RTX MDL output alongside the existing USD Preview Surface."""
    import cv2
    from pxr import Gf, Sdf, UsdShade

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
        fine_soil_grain(fine_soil, ground.detail_tile_px)
        if fine_soil
        else _make_grain_maps(ground)
    )
    _write_map(detail_path, normal_map)
    _write_map(grain_path, grain_map)
    texture("diffuse_texture", folder / "albedo.png", "sRGB")
    texture("normalmap_texture", folder / "normal.png")
    texture("detail_normalmap_texture", detail_path)
    texture("grain_texture", grain_path)
    repeat = patch_width_m / ground.materials.ground_grey[0]
    shader.CreateInput("detail_texture_scale", types.Float2).Set(Gf.Vec2f(repeat))
    shader.CreateInput("detail_bump_factor", types.Float).Set(
        ground.detail_normal_strength * grain_strength
    )
    shader.CreateInput("grain_contrast", types.Float).Set(
        ground.detail_grain_contrast * grain_strength
    )

    texture("reflectionroughness_texture", folder / "roughness.png")

    # All four distant channels use the native full-terrain UVs. The shader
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
    shader.CreateInput("atlas_edge_uv", types.Float).Set(
        (ground.material_blend_m or ground.edge_fade_m) / patch_width_m
    )
    shader.CreateInput("atlas_width_m", types.Float).Set(patch_width_m)
    shader.CreateInput("mid_detail_strength", types.Float).Set(
        ground.mid_detail_strength
    )
    shader.CreateInput("distant_gray_center", types.Float).Set(gray_center)
    shader.CreateInput("soil_base_gray", types.Float).Set(ground.base_gray / 255.0)
    shader.CreateInput("soil_tint_rgb", types.Float3).Set(Gf.Vec3f(*ground.tint_rgb))

    # MDL uses the near-field UVs for every channel, including the original AO.
    ao_path = distant_maps["distant_ao_texture"]
    image = cv2.imread(str(ao_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read {ao_path}.")
    crop = (
        image[:1, :1]
        if image.max() == image.min()
        else _crop_texture(image, uv_min, uv_max, ground.resolution_px)
    )
    path = folder / "mdl_ao.png"
    _write_map(path, crop)
    texture("ao_texture", path)

    output = shader.CreateOutput("out", types.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(output)


def _fixed_camera_fits_patch(
    mesh: UsdGeom.Mesh, calibration: SnapshotCalibration, station: StationSettings
) -> bool:
    """Select the near atlas from the DEM before PhysX creates the collider."""
    import cv2

    from srb.cli.commands.agent_snapshot_ground_mesh import terrain_ray_distances

    origin = np.array([0.0, 0.0, 100.0])
    vertical = terrain_ray_distances(mesh, origin, np.array([[0.0, 0.0, -1.0]]))[0]
    if not np.isfinite(vertical):
        return False
    eye = np.array([0.0, 0.0, origin[2] - vertical + station.height_m])
    forward = np.array([0.0, station.look_y_m, -station.height_m])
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
    image: np.ndarray, uv_min: np.ndarray, uv_max: np.ndarray, resolution: int
) -> np.ndarray:
    import cv2

    height, width = image.shape[:2]
    sx, sy = (uv_max - uv_min) * (width, height) / resolution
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
        (resolution, resolution),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _midground_heights(ground: GroundSettings, strength: float) -> np.ndarray:
    """Synthetic microtopography sampled separately from the close-up material atlas."""
    from srb.cli.commands.agent_snapshot_ground_mesh import (
        MIDGROUND_RADII_M,
        MIDGROUND_SPACING_M,
    )

    width = 2 * MIDGROUND_RADII_M[1]
    size = round(width / MIDGROUND_SPACING_M) + 1
    rng = np.random.default_rng(ground.seed + 9)
    relief = np.zeros((size, size), np.float32)
    for scale, amplitude in ((2.6, 0.10), (1.15, 0.072), (0.58, 0.035)):
        relief += amplitude * _filtered_noise(rng, round(width / scale), size)
    radii = rng.uniform(2.4**-2, 0.55**-2, round(width**2 * 0.015)) ** -0.5
    _stamp_craters(
        relief,
        None,
        None,
        rng,
        MIDGROUND_SPACING_M,
        radii,
        degraded=True,
        depth_range=(0.10, 0.22),
    )
    return relief * (ground.mid_relief_strength * strength)


def _filtered_noise(rng: np.random.Generator, cells: int, size_px: int) -> np.ndarray:
    """Oversample and filter white noise to keep grid axes out of the normals."""
    import cv2

    side = min(size_px, 4 * cells)
    sigma = max(0.5, 0.40 * side / cells)
    grid = rng.standard_normal((side, side), dtype=np.float32)
    grid = cv2.GaussianBlur(grid, (0, 0), sigma)
    grid *= 1.8 * sigma
    if side == size_px:
        return grid
    return cv2.resize(grid, (size_px, size_px), interpolation=cv2.INTER_CUBIC)


def _write_distant_detail(
    folder: Path,
    maps: dict[str, Path],
    original_gray: np.ndarray,
    terrain_width_m: float,
    ground: GroundSettings,
    *,
    ortho: ApolloOrtho | None = None,
    center: float = 0.0,
) -> dict:
    """Composite orbital albedo and optional optical relief without changing the DEM."""
    import cv2

    size = min(4096, ground.resolution_px)
    spacing = terrain_width_m / size
    strength = ground.distant_detail_strength
    tone = cv2.resize(
        original_gray, (size, size), interpolation=cv2.INTER_CUBIC
    ).astype(np.float32)
    if strength:
        rng = np.random.default_rng(ground.seed + 8)
        relief = np.zeros_like(tone)
        variation = np.zeros_like(tone)
        for width, contrast, height in (
            (12.0, 0.027, 0.19),
            (5.0, 0.036, 0.15),
            (1.7, 0.031, 0.062),
            (0.62, 0.022, 0.021),
        ):
            noise = _filtered_noise(rng, max(1, round(terrain_width_m / width)), size)
            variation += contrast * noise
            relief += height * noise
        _add_crater_relief(relief, variation, None, rng, spacing)
        # LunarRegolithGround compresses distant grayscale differences by 0.45.
        tone += variation * (ground.base_gray * strength / 0.45)
        path = maps["distant_normal_texture"]
        original_normal = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if original_normal is None:
            raise ValueError(f"Cannot read the terrain texture {path}.")
        normal = cv2.resize(
            original_normal, (size, size), interpolation=cv2.INTER_LINEAR
        )
        relief *= strength
        _apply_slopes(normal, *np.gradient(relief, spacing))
        maps["distant_normal_texture"] = folder / "distant_normal.png"
        _write_map(maps["distant_normal_texture"], normal)
    if ortho is not None:
        ortho.blend(
            tone,
            center,
            ground.base_gray,
            ground.apollo17_dom_strength,
            lambda image: cv2.resize(image, (size, size)),
        )
    gray = np.clip(tone + 0.5, 0, 255).astype(np.uint8)
    maps["distant_diffuse_texture"] = folder / "distant_albedo.png"
    _write_map(maps["distant_diffuse_texture"], cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    return {
        "visual_only": True,
        "strength": strength,
        "seed": ground.seed + 8,
        "size_px": size,
        "texel_size_m": spacing,
        "albedo_filename_next_to_normal": maps["distant_diffuse_texture"].name,
        "normal_filename_next_to_normal": maps["distant_normal_texture"].name,
    }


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
    ortho: ApolloOrtho | None = None,
    ground_relief_strength: float = 0.0,
    ground_materials: tuple[GroundMaterial, ...] = (),
    landmark_deposits: np.ndarray | None = None,
    ground: GroundSettings = DEFAULT_SCENE.ground,
    ground_grain_strength: float = 1.0,
) -> tuple[tuple[np.ndarray, ...], np.ndarray | None, PatchRefinement | None]:
    import cv2

    patches = _patch_sequence(measured_patch)
    validate_patch_footprints(patches)
    rng = np.random.default_rng(ground.seed)
    patch_width_m = patch_max_xy[0] - patch_min_xy[0]

    def noise(cell_size_m: float) -> np.ndarray:
        cells = max(1, round(patch_width_m / cell_size_m))
        if close_up:
            return _filtered_noise(rng, cells, ground.resolution_px)
        grid = rng.random((cells, cells), dtype=np.float32) * 2 - 1
        return cv2.resize(
            grid,
            (ground.resolution_px, ground.resolution_px),
            interpolation=cv2.INTER_CUBIC,
        )

    layers = (
        (0.67, 0.20, 0.0035),
        (0.25, 0.20, 0.0030),
        (0.089, 0.17, 0.0017),
        (0.033, 0.09, 0.0005),
    )
    pebble_layers = ((0.17, 0.60, 0.038), (0.057, 0.47, 0.015))
    if close_up:
        layers = ground.layers
        pebble_layers = ground.pebble_layers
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
    color = np.ones((ground.resolution_px, ground.resolution_px), dtype=np.float32)
    relief = np.zeros_like(color)
    fine_soil_relief = None
    finest = min(range(len(layers)), key=lambda i: layers[i][0])
    for index, (cell_size_m, contrast, height_m) in enumerate(layers):
        layer = noise(cell_size_m)
        color += contrast * layer
        layer_relief = height_m * layer
        relief += layer_relief
        if close_up and index == finest:
            fine_soil_relief = layer_relief

    texel_size_m = patch_width_m / ground.resolution_px
    band = None
    roughness = None
    hollows = deposits = fade = None
    if close_up:
        from srb.cli.commands.agent_snapshot_gravel import (
            gravel_band_weight,
            soil_exposure,
        )

        # Sample world coordinates at PNG texel centres. Row 0 faces north.
        offset = (
            np.arange(ground.resolution_px, dtype=np.float32) + 0.5
        ) * texel_size_m
        band = gravel_band_weight(
            patch_min_xy[0] + offset[None, :],
            patch_max_xy[1] - offset[:, None],
            ground.gravel,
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
        # Stamp the hollows once on the vertex grid. Only the signed deposits
        # enter shading here. The mesh receives the heights after slope removal.
        cells = _ground_cells(patch_width_m, ground)
        shape = (cells + 1, cells + 1)
        if ground_relief_strength > 0:
            hollows = np.zeros(shape, np.float32)
            mesh_deposits = (
                np.zeros_like(hollows) if ground.crater_material_strength else None
            )
            fade = _add_soil_hollows(
                hollows,
                patch_min_xy,
                patch_max_xy,
                patches,
                ground_relief_strength,
                ground,
                deposits=mesh_deposits,
            )
            if mesh_deposits is not None:
                if landmark_deposits is not None:
                    mesh_deposits += landmark_deposits
                deposits = _grid_to_texels(mesh_deposits, ground.resolution_px)
        elif ground.crater_material_strength:
            deposits = np.zeros_like(color)
    if reference_style:
        # Broken rock occurs in patches and along exposed sections of crater rims.
        gravel = np.clip(1.8 * (noise(6.4) - 0.10), 0.0, 1.0)
        if band is not None:
            np.maximum(0.20 * gravel, band, out=gravel)
        _add_crater_relief(
            relief,
            color,
            gravel,
            rng,
            texel_size_m,
            near_field=close_up,
            ground=ground,
            deposits=deposits,
        )
        if band is not None:
            from srb.cli.commands.agent_snapshot_fragments import add_embedded_fragments

            # Round off the exposed shoulder at metre scale.
            shoulder = _smooth_ground(band, 0.34, texel_size_m)
            relief += ground.gravel.shoulder_height_m * shoulder
            color += 0.055 * shoulder
            add_embedded_fragments(
                relief,
                color,
                gravel,
                texel_size_m,
                np.random.default_rng(ground.seed + 3),
            )
            # The roughness map is linear (raw) in USD and MDL.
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
    detailed_albedo = _crop_texture(albedo, uv_min, uv_max, ground.resolution_px)
    if reference_style:
        coarse_gray = cv2.cvtColor(detailed_albedo, cv2.COLOR_BGR2GRAY).astype(
            np.float32
        )
        coarse_gray -= np.median(coarse_gray[::8, ::8])
        base = ground.base_gray if close_up else 111.0
        if ortho is not None:
            # Only the metre-scale bed comes from orbit. Sample the same UVs
            # as the distant material, before layering fine soil and CE-4.
            # A small intermediate grid avoids quantized affine resampling
            # steps when expanding ~80 orbital pixels to an 8192 px atlas.
            side = min(1024, ground.resolution_px)
            coarse_gray = cv2.resize(
                coarse_gray, (side, side), interpolation=cv2.INTER_AREA
            )
            ortho.blend(
                coarse_gray,
                0.0,
                base,
                ground.apollo17_dom_strength,
                lambda image: _crop_texture(image, uv_min, uv_max, side),
            )
            coarse_gray = cv2.resize(coarse_gray, color.shape[::-1])
        brightness = (base + np.clip(0.45 * coarse_gray, -10, 10)) * color
        zones = None
        if band is not None:
            # Sample the metre-scale dust cover on a coarser grid. The same
            # field thins the visual fragments on the actual mesh.
            centres = (np.arange(ground.resolution_px // 8, dtype=np.float32) + 0.5) * (
                8 * texel_size_m
            )
            dust_breaks = soil_exposure(
                patch_min_xy[0] + centres[None, :],
                patch_max_xy[1] - centres[:, None],
                ground.gravel.seed,
            )
            cover = cv2.resize(
                dust_breaks, brightness.shape[::-1], interpolation=cv2.INTER_LINEAR
            )
            if ground_grain_strength:
                _add_soil_marks(
                    brightness,
                    (dh_drow, dh_dx),
                    (0.08 + 0.55 * cover**2) * (1.0 - band),
                    texel_size_m,
                    ground_grain_strength,
                    ground,
                )
            # Expose patches of coarser soil on local rises between dust-filled lows.
            rise = relief - _smooth_ground(relief, 0.85, texel_size_m)
            exposed = np.clip((rise - 0.015) / 0.080, 0.0, 1.0)
            material_band = np.maximum(band, (0.20 + 0.60 * exposed) * cover)
            brightness += 12.0 * (cover - 0.5) + 9.0 * (material_band - band)
            np.maximum(cover, band, out=cover)
            if deposits is not None or ground.soil_variation_strength:
                if fade is None:
                    _, _, fade = _synthetic_relief_grid(
                        shape,
                        patch_min_xy,
                        patch_max_xy,
                        ground.edge_fade_m,
                        patches,
                        survey_fade_m=0.5,
                    )
                zones = blend_soil_zones(
                    brightness,
                    roughness,
                    material_band,
                    cover,
                    deposits,
                    _grid_to_texels(fade, ground.resolution_px),
                    texel_size_m,
                    ground,
                )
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
            add_soil_texture(
                patches,
                brightness,
                (dh_drow, dh_dx),
                cover,
                texel_size_m,
                ground_grain_strength * ground.soil_texture_strength,
                np.random.default_rng(ground.seed + 5),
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
                patch_blend_m=ground.patch_blend_m,
                seed=ground.seed,
            )
            if tint is not None:
                tints.append(tint)
        gains = ground.tint_rgb[::-1] if close_up else (0.975, 0.995, 1.01)
        for channel, gain in enumerate(gains):  # BGR
            # Slightly cooler fines and warmer rock. Never colour a measured footprint.
            value = brightness * gain
            if zones is not None:
                value *= 1 + (-0.030, 0.0, 0.022)[channel] * zones
            detailed_albedo[..., channel] = np.clip(value + 0.5, 0, 255).astype(
                np.uint8
            )
        for tint in tints:
            tint.apply(detailed_albedo)
    else:
        for channel in range(3):
            detailed_albedo[..., channel] = np.clip(
                detailed_albedo[..., channel] * color + 0.5, 0, 255
            ).astype(np.uint8)

    # OpenCV decodes BGR. Keep this channel order when adding relief normals.
    height_grid = None
    refinement = None
    if hollows is not None:
        height_grid, refinement = _split_ground_relief(
            relief,
            (dh_drow, dh_dx),
            texel_size_m,
            ground_relief_strength,
            ground,
            patch_min_xy,
            patch_max_xy,
            patches,
        )
        height_grid += hollows
    detailed_normal = _crop_texture(normal, uv_min, uv_max, ground.resolution_px)
    _apply_slopes(detailed_normal, dh_drow, dh_dx)
    images = (detailed_albedo, detailed_normal)
    if roughness is not None:
        images += (roughness,)
    return images, height_grid, refinement


def _apply_slopes(
    detailed_normal: np.ndarray, dh_drow: np.ndarray, dh_dx: np.ndarray
) -> None:
    """Compose height gradients with a tangent normal map stored in BGR order."""
    nx = detailed_normal[..., 2].astype(np.float32) / 127.5 - 1.0 - dh_dx
    ny = detailed_normal[..., 1].astype(np.float32) / 127.5 - 1.0 + dh_drow
    nz = detailed_normal[..., 0].astype(np.float32) / 127.5 - 1.0
    length = np.sqrt(nx * nx + ny * ny + nz * nz)
    for channel, component in enumerate((nz, ny, nx)):
        detailed_normal[..., channel] = np.clip(
            (component / length + 1.0) * 127.5 + 0.5, 0, 255
        ).astype(np.uint8)


def _ground_cells(width_m: float, ground: GroundSettings) -> int:
    return max(2, round(width_m / ground.grid_spacing_m))


def _grid_to_texels(grid: np.ndarray, n: int) -> np.ndarray:
    """Interpolate vertex samples at north-first atlas texel centres."""
    import cv2

    scale = (grid.shape[0] - 1) / n
    return cv2.warpAffine(
        grid,
        np.float32([[scale, 0, 0.5 * scale], [0, scale, 0.5 * scale]]),
        (n, n),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _split_ground_relief(
    relief: np.ndarray,
    slopes: tuple[np.ndarray, np.ndarray],
    texel_size_m: float,
    strength: float,
    ground: GroundSettings,
    low: tuple[float, float],
    high: tuple[float, float],
    patches: Sequence[MeasuredGroundPatch],
) -> tuple[np.ndarray, PatchRefinement | None]:
    """Move resolvable slopes into the collision mesh at one or two resolutions."""
    import cv2

    n = relief.shape[0]
    width_m = n * texel_size_m

    def vertex_grid(cells: int) -> np.ndarray:
        # Four area samples meet at each vertex. Both ends are on atlas boundaries.
        means = cv2.resize(relief, (cells, cells), interpolation=cv2.INTER_AREA)
        means = np.pad(means, 1, mode="edge")
        grid = 0.25 * (
            means[:-1, :-1] + means[1:, :-1] + means[:-1, 1:] + means[1:, 1:]
        )
        boundary = np.arange(cells + 1, dtype=np.float32)
        boundary = np.minimum(boundary, cells - boundary) * (width_m / cells)
        fade = np.minimum(boundary / ground.edge_fade_m, 1.0)
        fade *= fade * (3.0 - 2.0 * fade)
        grid *= strength * fade[:, None] * fade[None, :]
        return grid

    def remove_slopes(grid: np.ndarray) -> None:
        # Row zero faces north both in the normals and in the height field.
        cells = grid.shape[0] - 1
        for target, slope in zip(
            slopes, np.gradient(grid, width_m / cells), strict=True
        ):
            target -= _grid_to_texels(slope, n)

    cells = _ground_cells(width_m, ground)
    grid = vertex_grid(cells)
    remove_slopes(grid)
    local = ground.patch_grid_spacing_m
    if not patches or local is None or round(width_m / local) <= cells:
        return grid, None

    from scipy.ndimage import zoom

    # Keep the original DEM, hollows and chip sampling outside measured sites.
    # Removing only the extra slope prevents shading the local relief twice.
    fine_cells = round(width_m / local)
    delta = vertex_grid(fine_cells)
    delta -= zoom(grid, (fine_cells + 1) / (cells + 1), order=1)
    x = np.linspace(low[0], high[0], fine_cells + 1, dtype=np.float32)
    y = np.linspace(high[1], low[1], fine_cells + 1, dtype=np.float32)
    mask = np.zeros_like(delta)
    bounds = tuple(patch.bounds for patch in patches)
    for (west, south), (east, north) in bounds:
        dx = np.minimum(x - west, east - x)
        dy = np.minimum(y - south, north - y)
        np.maximum(mask, np.minimum(dx[None, :], dy[:, None]), out=mask)
    fade = np.minimum(mask / (2 * width_m / cells), 1.0)
    delta *= fade * fade * (3 - 2 * fade)
    remove_slopes(delta)
    return grid, PatchRefinement(bounds, delta)


def _synthetic_relief_grid(
    shape: tuple[int, int],
    low: tuple[float, float],
    high: tuple[float, float],
    edge_fade_m: float,
    patches: Sequence[MeasuredGroundPatch],
    survey_fade_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World XY and a smooth mask protecting the atlas edge and survey sites."""
    x = np.linspace(low[0], high[0], shape[1], dtype=np.float32)[None, :]
    y = np.linspace(high[1], low[1], shape[0], dtype=np.float32)[:, None]
    edge_distance = np.minimum(
        np.minimum(x - low[0], high[0] - x), np.minimum(y - low[1], high[1] - y)
    )
    fade = np.clip(edge_distance / edge_fade_m, 0.0, 1.0)
    # Keep a grid cell's diagonal clear around survey edges so bilinear
    # sampling cannot lift or excavate the measured soil.
    margin = np.hypot(
        (high[0] - low[0]) / (shape[1] - 1),
        (high[1] - low[1]) / (shape[0] - 1),
    )
    for patch in patches:
        (west, south), (east, north) = patch.bounds
        dx = np.maximum(np.maximum(west - x, x - east), 0.0)
        dy = np.maximum(np.maximum(south - y, y - north), 0.0)
        np.minimum(
            fade, np.maximum(0, np.hypot(dx, dy) - margin) / survey_fade_m, out=fade
        )
    return x, y, fade * fade * (3.0 - 2.0 * fade)


def _add_foothills(
    heights: np.ndarray,
    low: tuple[float, float],
    high: tuple[float, float],
    strength: float,
    edge_fade_m: float,
    patches: Sequence[MeasuredGroundPatch],
) -> list[dict]:
    """Raise two curving spurs around the station's open valley floor, in world metres."""
    x, y, fade = _synthetic_relief_grid(
        heights.shape, low, high, edge_fade_m, patches, survey_fade_m=4.0
    )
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
    ground: GroundSettings,
    *,
    deposits: np.ndarray | None = None,
) -> np.ndarray:
    """Stamp mesh hollows and return the survey and edge fade for their material."""
    rng = np.random.default_rng(ground.seed + 4)
    width = high[0] - low[0]
    spacing = width / (heights.shape[1] - 1)
    count = round(ground.soil_hollows_per_m2 * width * (high[1] - low[1]))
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
        deposits=deposits,
    )

    _, _, weight = _synthetic_relief_grid(
        heights.shape, low, high, ground.edge_fade_m, patches, survey_fade_m=0.5
    )
    heights += strength * hollows * weight
    return weight


def _add_prominent_craters(
    heights: np.ndarray,
    low: tuple[float, float],
    high: tuple[float, float],
    patches: Sequence[MeasuredGroundPatch],
    strength: float,
    ground: GroundSettings = DEFAULT_SCENE.ground,
    *,
    deposits: np.ndarray | None = None,
) -> list[dict]:
    """Sculpt a few fixed landmarks in the Apollo station's near field, in metres."""
    x = np.linspace(low[0], high[0], heights.shape[1], dtype=np.float32)[None, :]
    y = np.linspace(high[1], low[1], heights.shape[0], dtype=np.float32)[:, None]
    placed = []
    margin = max(0.5, np.hypot(x[0, 1] - x[0, 0], y[0, 0] - y[1, 0]))
    # Centre XY, mean rim radius, excavation depth and angular offset (radians).
    for cx, cy, radius, depth, phase in ground.craters:
        extent = 1.6 * radius
        if min(cx - low[0], high[0] - cx, cy - low[1], high[1] - cy) <= extent:
            continue
        # Leave each measured height sample and its blend zone intact.
        if any(
            np.hypot(max(west - cx, cx - east, 0), max(south - cy, cy - north, 0))
            <= extent + margin
            for (west, south), (east, north) in (patch.bounds for patch in patches)
        ):
            continue
        radial_m = np.hypot(x - cx, y - cy)
        angle = np.arctan2(y - cy, x - cx) - phase
        outline = 1.0 + 0.055 * np.cos(2 * angle) + 0.04 * np.sin(3 * angle)
        distance = radial_m / (radius * outline)
        bowl = np.maximum(1.0 - distance**2, 0.0) ** 1.5
        lip = np.exp(-(((distance - 1.0) / 0.19) ** 2))
        exposed = 0.76 + 0.24 * np.cos(3 * angle + phase)
        lip *= exposed
        offset = depth * strength * (0.32 * lip - bowl)
        heights += np.where(radial_m < extent, offset, 0.0)
        if deposits is not None:
            deposits += np.where(
                radial_m < extent, crater_deposit(distance, exposed), 0.0
            )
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


def _add_soil_marks(
    brightness: np.ndarray,
    slopes: tuple[np.ndarray, np.ndarray],
    exposure: np.ndarray,
    spacing: float,
    strength: float,
    ground: GroundSettings,
) -> None:
    """Shade shallow marks and dust-covered scans without moving the ground mesh."""
    from srb.cli.commands.agent_snapshot_fragments import add_embedded_fragments

    marks = _soil_pit_height(brightness.shape, spacing, ground)
    contrast = 0.12 * np.clip(marks / 0.005, -1.0, 0.75)
    add_embedded_fragments(
        marks,
        contrast,
        exposure,
        spacing,
        np.random.default_rng(ground.seed + 7),
    )
    brightness += strength * brightness * contrast
    for axis, slope in enumerate(slopes):
        slope += strength * np.gradient(marks, spacing, axis=axis)


def _soil_pit_height(
    shape: tuple[int, int],
    spacing: float,
    ground: GroundSettings = DEFAULT_SCENE.ground,
) -> np.ndarray:
    """Generate shallow, partly filled marks smaller than the collision mesh cells."""
    pits = np.zeros(shape, dtype=np.float32)
    rng = np.random.default_rng(ground.seed + 6)
    count = round(ground.soil_pits_per_m2 * pits.size * spacing**2)
    minimum = max(0.015, 2.5 * spacing)
    if minimum >= 0.048 or not count:
        return pits
    radii = minimum / (1 - rng.random(count) * (1 - minimum / 0.048))
    _stamp_craters(
        pits,
        None,
        None,
        rng,
        spacing,
        radii,
        degraded=True,
        depth_range=(0.11, 0.29),
    )
    return pits


def _add_crater_relief(
    relief: np.ndarray,
    color: np.ndarray,
    gravel: np.ndarray | None,
    rng: np.random.Generator,
    texel_size_m: float,
    *,
    near_field: bool = False,
    ground: GroundSettings = DEFAULT_SCENE.ground,
    deposits: np.ndarray | None = None,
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
        impact_rng = np.random.default_rng(ground.seed + 2)
        area = relief.size * texel_size_m**2
        u = impact_rng.random(round(ground.small_impacts_per_m2 * area))
        small_radii = 0.075 / (1.0 - u * (1.0 - 0.075 / 0.48))
        _stamp_craters(
            relief,
            color,
            gravel,
            impact_rng,
            texel_size_m,
            small_radii,
            degraded=True,
            deposits=deposits,
        )
    _stamp_craters(relief, color, gravel, rng, texel_size_m, radii_m, deposits=deposits)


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
    deposits: np.ndarray | None = None,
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
        freshness = 1.0
        if degraded:
            # An infilled floor and an incomplete lip leave a shallow hollow.
            # Relief casts the directional shading; ejecta has a subtle,
            # direction-independent reflectance change.
            freshness = rng.uniform(0.18, 1.0)
            bowl = np.minimum(bowl, 0.45 + 0.55 * freshness)
            depth *= freshness
            ejecta *= freshness
        relief[region] += radius_m * depth * (0.42 * rim * exposed - bowl)
        if deposits is not None:
            deposits[region] += freshness * crater_deposit(distance, exposed)
        if color is not None:
            color[region] += 0.11 * ejecta
        if gravel is not None:
            np.maximum(gravel[region], ejecta, out=gravel[region])
