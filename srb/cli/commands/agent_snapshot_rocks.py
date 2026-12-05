"""Render-only Apollo rock fragments for lunar snapshot cameras."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from math import hypot
from random import Random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pxr import Usd, UsdGeom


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
) -> Iterator[dict | None]:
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
            # Gravel patches at several distances, separated by dusty flats.
            rng = Random(17)
            clusters = (
                (-3.0, -3.2, 19),
                (3.3, -5.0, 32),
                (-4.5, -8.8, 25),
                (1.6, -9.5, 12),
                (-2.9, -1.15, 27),
                (2.6, -1.95, 18),
            )
            positions = [
                (rng.gauss(x, 0.72), rng.gauss(y, 0.41))
                for x, y, count in clusters
                for _ in range(count)
            ]
            positions.extend(
                (rng.uniform(-6.0, 6.0), rng.uniform(-12.0, 0.2)) for _ in range(42)
            )
            try:
                group = _author_rocks(
                    stage, terrain_path, "DatasetRocks", positions, rng, (0.03, 0.24)
                )
            except Exception:
                stage.RemovePrim("/World/DatasetRocks")
                raise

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
                "seed": 17,
                "width_range_m": [0.03, 0.24],
                "visible_instances": visible,
                "collision": False,
            },
        }
    finally:
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            group.MakeInvisible()


def _author_rocks(
    stage: Usd.Stage,
    terrain_path: str,
    group_name: str,
    positions: Sequence[tuple[float, float]],
    rng: Random,
    width_range: tuple[float, float],
    clearings: Sequence[tuple[float, float, float]] = (),
) -> UsdGeom.Xform:
    """Instance the scanned meshes at raycast heights with partial burial."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    from srb.cli.commands.agent_snapshot_dataset import _terrain_height
    from srb.utils.path import SRB_ASSETS_DIR_SRB_OBJECT

    bounds_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    library = stage.CreateClassPrim(f"/{group_name.removesuffix('s')}Variants")
    variants = []
    for index in (1, 3, 5, 9, 18):
        asset = SRB_ASSETS_DIR_SRB_OBJECT / "rock" / f"apollo_sample{index}.usdz"
        rock_stage = Usd.Stage.Open(str(asset))
        rock_bounds = bounds_cache.ComputeWorldBound(rock_stage.GetDefaultPrim())
        variant_path = library.GetPath().AppendChild(f"sample_{index}")
        variant = stage.CreateClassPrim(variant_path)
        if not variant.GetReferences().AddReference(str(asset)):
            raise RuntimeError(f"Could not load Apollo rock asset {asset}.")
        surface = next(
            UsdShade.Shader(prim)
            for prim in Usd.PrimRange.AllPrims(variant)
            if prim.IsA(UsdShade.Shader)
            and UsdShade.Shader(prim).GetIdAttr().Get() == "UsdPreviewSurface"
        )
        source, _, _ = surface.GetInput("diffuseColor").GetConnectedSource()
        texture = UsdShade.Shader(source.GetPrim())
        # Mix the linear scan color with gray dust and preserve its local variation.
        texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(0.48, 0.48, 0.48, 1.0)
        )
        texture.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(0.149, 0.145, 0.137, 0.0)
        )
        variants.append((variant_path, rock_bounds.ComputeAlignedRange()))

    group = UsdGeom.Xform.Define(stage, f"/World/{group_name}")
    for index, (x, y) in enumerate(positions):
        if any(hypot(x - cx, y - cy) < radius for cx, cy, radius in clearings):
            continue
        variant_path, bounds = rng.choice(variants)
        size = bounds.GetSize()
        width_m = width_range[0] + (width_range[1] - width_range[0]) * rng.random() ** 3
        scale = width_m / max(size[0], size[1])
        z_scale = scale * rng.uniform(0.48, 0.78)
        burial = bounds.GetMin()[2] + size[2] * rng.uniform(0.42, 0.64)
        z = _terrain_height(terrain_path, x, y) - burial * z_scale

        rock = UsdGeom.Xform.Define(stage, group.GetPath().AppendChild(f"rock_{index}"))
        rock.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
        rock.AddRotateZOp().Set(rng.uniform(0.0, 360.0))
        rock.AddScaleOp().Set(Gf.Vec3f(scale, scale, z_scale))
        prim = rock.GetPrim()
        # The packaged meshes carry the visual material. Physics is added only
        # by the normal object spawner, which these references bypass.
        prim.GetReferences().AddInternalReference(variant_path)
        prim.SetInstanceable(True)
    return group
