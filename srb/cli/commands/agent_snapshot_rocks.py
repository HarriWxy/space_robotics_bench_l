"""Render-only Apollo rock fragments for lunar snapshot cameras."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from math import hypot
from random import Random
from typing import TYPE_CHECKING

from srb.cli.commands.agent_snapshot_settings import (
    DEFAULT_SCENE,
    GravelSettings,
    RockSettings,
)

if TYPE_CHECKING:
    from pxr import Usd, UsdGeom, UsdShade


def _dataset_rock_sites(
    rocks: RockSettings, gravel: GravelSettings
) -> tuple[list[tuple[float, float]], list[float]]:
    """Sample rock centres and widths against the same world-space mask as the soil."""
    import numpy as np

    from srb.cli.commands.agent_snapshot_gravel import (
        gravel_band_weight,
        gravel_bounds,
    )

    low, high = gravel_bounds(gravel)
    rng = np.random.default_rng(rocks.seed)
    positions: list[tuple[float, float]] = []
    widths: list[float] = []
    # Place the largest exposures first. Their neighbourhoods retain more
    # broken fragments than the gaps between them.
    slab_count = (rocks.band_count + 8) // 17
    slabs: list[tuple[float, float, float]] = []
    for region, count in (
        ("slab", slab_count),
        ("debris", rocks.band_count - slab_count),
        ("plain", rocks.plain_count),
    ):
        if count == 0:
            continue
        # Draw a pool of candidates so the texture mask is evaluated in one pass.
        # The finite pool also bounds work if the band is moved outside the window.
        candidates = rng.uniform(
            low,
            (max(6.0, high[0]), high[1]),
            size=(count * 128, 2),
        )
        exposure = gravel_band_weight(candidates[:, 0], candidates[:, 1], gravel)
        if region == "slab":
            weights = exposure**2
        elif region == "debris":
            nearby = np.zeros_like(exposure)
            for cx, cy, width in slabs:
                dx, dy = (candidates - (cx, cy)).T
                nearby = np.maximum(
                    nearby, np.exp(-(dx * dx + dy * dy) / (2 * width) ** 2)
                )
            weights = exposure * (0.36 + 0.64 * nearby)
        else:
            weights = (1.0 - exposure) ** 2
        target = len(positions) + count
        for x, y in candidates[rng.random(len(candidates)) < weights]:
            width = (
                rng.uniform(*rocks.slab_width_m)
                if region == "slab"
                else rocks.fragment_width_m[0]
                + (rocks.fragment_width_m[1] - rocks.fragment_width_m[0])
                * rng.random() ** 3
            )
            # Allow for rotation of the mesh's horizontal bounding box.
            if any(
                hypot(x - cx, y - cy) < 0.71 * (width + w)
                for (cx, cy), w in zip(positions, widths, strict=True)
            ):
                continue
            positions.append((float(x), float(y)))
            widths.append(width)
            if region == "slab":
                slabs.append((x, y, width))
            if len(positions) == target:
                break
    return positions, widths


def scatter_overview_rocks(
    stage: Usd.Stage,
    terrain_path: str,
    *,
    clearings: tuple[tuple[float, float, float], ...],
) -> None:
    """Add partly buried visual rock fragments to the overview foreground."""
    rng = Random(17)
    # Concentrate the ejecta in short bands, with fewer isolated fragments.
    clusters = ((-11.0, -10.5, 29), (-7.5, -6.5, 24), (-4.5, -2.5, 17))
    positions = [
        (rng.gauss(x, 1.2), rng.gauss(y, 0.65))
        for x, y, count in clusters
        for _ in range(count)
    ]
    positions.extend(
        (rng.uniform(-13.0, 13.0), rng.uniform(-15.0, 3.0)) for _ in range(24)
    )

    _author_rocks(
        stage, terrain_path, "OverviewRocks", positions, rng, (0.06, 0.58), clearings
    )


@contextmanager
def dataset_rocks(
    terrain_path: str,
    surface_detail: dict | None,
    clearings: Sequence[tuple[float, float, float]],
    rocks: RockSettings = DEFAULT_SCENE.rocks,
    gravel: GravelSettings = DEFAULT_SCENE.ground.gravel,
) -> Generator[dict | None]:
    """Keep a fixed scatter visible for a complete reference-style capture."""
    if surface_detail is None or surface_detail.get("style") != "reference":
        yield surface_detail
        return

    import omni.usd
    from pxr import Usd, UsdGeom

    stage = omni.usd.get_context().get_stage()
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        group = UsdGeom.Xform.Get(stage, "/World/DatasetRocks")
        if not group:
            rng = Random(rocks.seed)
            positions, widths = _dataset_rock_sites(rocks, gravel)
            try:
                group = _author_rocks(
                    stage,
                    terrain_path,
                    "DatasetRocks",
                    positions,
                    rng,
                    (rocks.fragment_width_m[0], rocks.slab_width_m[1]),
                    widths=widths,
                    rocks=rocks,
                    gravel=gravel,
                )
            except Exception:
                stage.RemovePrim("/World/DatasetRocks")
                raise

        patches = surface_detail.get("measured_ground_patches", ())
        if "measured_ground_patch" in surface_detail:
            patches = (surface_detail["measured_ground_patch"],)
        _color_dataset_rocks(group, patches, gravel)
        visible = 0
        for prim in group.GetPrim().GetChildren():
            x, y, _ = prim.GetAttribute("xformOp:translate").Get()
            hidden = any(hypot(x - cx, y - cy) < radius for cx, cy, radius in clearings)
            UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(
                UsdGeom.Tokens.invisible if hidden else UsdGeom.Tokens.inherited
            )
            visible += not hidden
        group.MakeVisible()
    try:
        yield {
            **surface_detail,
            "rock_scatter": {
                "source": "apollo_sample",
                "seed": rocks.seed,
                "clearing_radius_m": rocks.clearing_radius_m,
                "placed_instances": len(group.GetPrim().GetChildren()),
                "fragment_width_range_m": list(rocks.fragment_width_m),
                "width_range_m": [rocks.fragment_width_m[0], rocks.slab_width_m[1]],
                "slab_width_range_m": list(rocks.slab_width_m),
                "slab_buried_fraction_range": [0.57, 0.75],
                "placement": "gravel_band",
                "requested_band_instances": rocks.band_count,
                "requested_plain_instances": rocks.plain_count,
                "visible_instances": visible,
                "collision": False,
            },
        }
    finally:
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            group.MakeInvisible()


def _rock_texture(variant: Usd.Prim) -> UsdShade.Shader:
    from pxr import Usd, UsdShade

    surface = next(
        UsdShade.Shader(prim)
        for prim in Usd.PrimRange.AllPrims(variant)
        if prim.IsA(UsdShade.Shader)
        and UsdShade.Shader(prim).GetIdAttr().Get() == "UsdPreviewSurface"
    )
    source, _, _ = surface.GetInput("diffuseColor").GetConnectedSource()
    return UsdShade.Shader(source.GetPrim())


def _color_dataset_rocks(
    group: UsdGeom.Xform, patches: Sequence[dict], gravel: GravelSettings
) -> None:
    """Apply the local regolith palette to both the mineral scan and its dust."""
    from pxr import Gf, Sdf

    stage = group.GetPrim().GetStage()
    library = Sdf.Path("/DatasetRockVariants")
    color_library = library.AppendChild("PatchColors")
    colored = [p for p in patches if "artistic_color_linear_rgb" in p]
    if not colored and not stage.GetPrimAtPath(color_library):
        return
    prepared = set()
    for prim in group.GetPrim().GetChildren():
        current = prim.GetMetadata("references").GetAppliedItems()[0].primPath
        base = library.AppendChild(current.name)
        target = base
        x, y, _ = prim.GetAttribute("xformOp:translate").Get()
        for i, patch in enumerate(colored):
            (west, south), (east, north) = patch["world_bounds_xy_m"]
            distance = min(x - west, east - x, y - south, north - y)
            if distance <= 0:
                continue
            fade = min(1.0, distance / min(0.5, 0.12 * min(east - west, north - south)))
            # Four non-neutral levels bound the number of USD instance prototypes.
            level = round(4 * fade * fade * (3.0 - 2.0 * fade))
            if level:
                target = color_library.AppendChild(
                    f"patch_{i}_level_{level}"
                ).AppendChild(base.name)
                if target not in prepared:
                    variant = stage.GetPrimAtPath(target)
                    if not variant:
                        variant = stage.CreateClassPrim(target)
                        variant.GetReferences().AddInternalReference(base)
                    texture = _rock_texture(variant)
                    palette = patch["artistic_color_linear_rgb"]
                    for slot, original, gains, alpha in (
                        ("scale", gravel.scan_scale_rgb, palette["exposed"], 1.0),
                        ("bias", gravel.dust_bias_rgb, palette["soil"], 0.0),
                    ):
                        rgb = [
                            v * (1.0 + (g - 1.0) * level / 4)
                            for v, g in zip(original, gains, strict=True)
                        ]
                        texture.GetInput(slot).Set(Gf.Vec4f(*rgb, alpha))
                    prepared.add(target)
            break
        if target != current:
            prim.GetReferences().SetReferences([Sdf.Reference(primPath=target)])


def _author_rocks(
    stage: Usd.Stage,
    terrain_path: str,
    group_name: str,
    positions: Sequence[tuple[float, float]],
    rng: Random,
    width_range: tuple[float, float],
    clearings: Sequence[tuple[float, float, float]] = (),
    *,
    widths: Sequence[float] | None = None,
    rocks: RockSettings = DEFAULT_SCENE.rocks,
    gravel: GravelSettings = DEFAULT_SCENE.ground.gravel,
) -> UsdGeom.Xform:
    """Instance the scanned meshes at raycast heights with partial burial."""
    from pxr import Gf, Sdf, Usd, UsdGeom

    from srb.cli.commands.agent_snapshot_dataset import _terrain_height
    from srb.utils.path import SRB_ASSETS_DIR_SRB_OBJECT

    bounds_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    library = stage.CreateClassPrim(f"/{group_name.removesuffix('s')}Variants")
    variants = []
    sample_ids = (1, 3, 5, 9, 18) if widths is None else (1, 2, 3, 5, 7, 9, 14, 18, 21)
    for index in sample_ids:
        asset = SRB_ASSETS_DIR_SRB_OBJECT / "rock" / f"apollo_sample{index}.usdz"
        rock_stage = Usd.Stage.Open(str(asset))
        rock_bounds = bounds_cache.ComputeWorldBound(rock_stage.GetDefaultPrim())
        variant_path = library.GetPath().AppendChild(f"sample_{index}")
        variant = stage.CreateClassPrim(variant_path)
        if not variant.GetReferences().AddReference(str(asset)):
            raise RuntimeError(f"Could not load Apollo rock asset {asset}.")
        texture = _rock_texture(variant)
        # Mix the linear scan color with gray dust and preserve its local variation.
        texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(*gravel.scan_scale_rgb, 1.0)
        )
        texture.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(*gravel.dust_bias_rgb, 0.0)
        )
        variants.append((variant_path, rock_bounds.ComputeAlignedRange()))

    group = UsdGeom.Xform.Define(stage, f"/World/{group_name}")
    for index, (x, y) in enumerate(positions):
        if any(hypot(x - cx, y - cy) < radius for cx, cy, radius in clearings):
            continue
        variant_path, bounds = rng.choice(variants)
        size = bounds.GetSize()
        slab = False
        if widths is None:
            width_m = (
                width_range[0] + (width_range[1] - width_range[0]) * rng.random() ** 3
            )
            scale = width_m / max(size[0], size[1])
            z_scale = scale * rng.uniform(0.48, 0.78)
            burial = bounds.GetMin()[2] + size[2] * rng.uniform(0.42, 0.64)
            z = _terrain_height(terrain_path, x, y) - burial * z_scale
        else:
            width_m = widths[index]
            # Turn scans over or onto one side to expose different faces. The
            # lowest slivers and the larger slabs emerge little above the fines.
            turn = rng.randrange(4)
            vertical, horizontal = (
                (size[1], size[2]) if turn % 2 else (size[2], size[1])
            )
            scale = width_m / max(size[0], horizontal)
            z_scale = scale * rng.uniform(0.48, 0.85)
            burial = rng.uniform(0.40, 0.74)
            slab = width_m >= rocks.slab_width_m[0]
            if slab:
                burial = rng.uniform(0.57, 0.75)
                z_scale *= 0.72
            z = (
                _terrain_height(terrain_path, x, y)
                + (0.5 - burial) * vertical * z_scale
            )

        rock = UsdGeom.Xform.Define(stage, group.GetPath().AppendChild(f"rock_{index}"))
        rock.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
        yaw = rng.uniform(0.0, 360.0)
        x_scale = y_scale = scale
        if slab:
            # Larger faces follow the local ground and share a broad strike
            # along the outcrop. Their short axes and exposure vary by scan.
            radius = width_m / 2
            dx = _terrain_height(terrain_path, x + radius, y) - _terrain_height(
                terrain_path, x - radius, y
            )
            dy = _terrain_height(terrain_path, x, y + radius) - _terrain_height(
                terrain_path, x, y - radius
            )
            normal = Gf.Vec3d(-dx, -dy, width_m).GetNormalized()
            tilt = Gf.Rotation(Gf.Vec3d.ZAxis(), normal)
            rock.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(tilt.GetQuat())
            yaw = 78.0 + rng.uniform(-28.0, 28.0) + 180.0 * rng.randrange(2)
            if size[0] >= horizontal:
                y_scale *= rng.uniform(0.56, 0.84)
            else:
                x_scale *= rng.uniform(0.56, 0.84)
                yaw -= 90
        rock.AddRotateZOp().Set(yaw)
        rock.AddScaleOp().Set(Gf.Vec3f(x_scale, y_scale, z_scale))
        if widths is not None:
            rock.AddRotateXOp().Set(float(turn * 90))
            rock.AddTranslateOp(opSuffix="scanCenter").Set(-bounds.GetMidpoint())
        prim = rock.GetPrim()
        # The packaged meshes carry the visual material. Physics is added only
        # by the normal object spawner, which these references bypass.
        prim.GetReferences().AddInternalReference(variant_path)
        prim.SetInstanceable(True)
    return group
