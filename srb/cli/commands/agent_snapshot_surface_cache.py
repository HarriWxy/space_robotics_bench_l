"""Content-addressed, process-safe cache for the Apollo capture terrain."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import fields, is_dataclass
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

import numpy as np
from filelock import FileLock

from srb.cli.commands import agent_snapshot_surface as surface
from srb.cli.commands.agent_snapshot_chips import _SCAN_IDS, DEFAULT_CHIPS_PER_M2
from srb.cli.commands.agent_snapshot_dom import apollo17_orthophotos
from srb.cli.commands.agent_snapshot_settings import (
    DEFAULT_SCENE,
    GroundSettings,
    StationSettings,
)
from srb.utils.publication import (
    GenerationPublication,
    PublicationError,
    PublicationNotFoundError,
    sha256_file,
)

if TYPE_CHECKING:
    from srb.cli.commands.agent_snapshot_calibration import SnapshotCalibration
    from srb.cli.commands.agent_snapshot_measured import MeasuredGroundPatch


def _encode_input(value: object) -> object:
    if isinstance(value, np.ndarray):
        return {
            "dtype": value.dtype.str,
            "shape": value.shape,
            "sha256": hashlib.sha256(np.ascontiguousarray(value)).hexdigest(),
        }
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name) for field in fields(value)}
    raise TypeError(f"Unsupported terrain cache input: {type(value).__name__}")


def _surface_key(source_usd: Path, options: dict, close_up: bool) -> str:
    import cv2
    import scipy
    from pxr import Usd, UsdUtils

    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(source_usd))
    if unresolved:
        raise ValueError(f"Unresolved source terrain dependencies: {unresolved}")
    paths = {source_usd, *(Path(layer.realPath) for layer in layers)}
    paths.update(Path(asset) for asset in assets)
    module_dir = Path(__file__).resolve().parent
    paths.add(module_dir / "agent_snapshot_surface.py")
    options = options.copy()
    ground = options.pop("ground")
    station = options.pop("station")
    if close_up:
        from srb.cli.commands.agent_snapshot_gltf import discover_ground_materials
        from srb.utils.path import SRB_ASSETS_DIR_SRB_OBJECT

        # Motion, sunlight, lander setback and the larger, session-layer rocks
        # do not affect the USD. Only the fixed camera determines atlas coverage.
        options["fixed_camera_geometry"] = (station.height_m, station.look_y_m)
        options["ground"] = ground.model_dump(mode="json")
        paths.update(
            module_dir / filename
            for filename in (
                "agent_snapshot_chips.py",
                "agent_snapshot_fragments.py",
                "agent_snapshot_gltf.py",
                "agent_snapshot_gravel.py",
                "agent_snapshot_ground_mesh.py",
                "agent_snapshot_measured.py",
                "agent_snapshot_regolith.py",
                "agent_snapshot_rocks.py",
                "LunarRegolith.mdl",
                "LunarRegolithGround.mdl",
            )
        )
        for material in discover_ground_materials(settings=ground.materials):
            paths.update(material.source_paths)
        if ground.apollo17_dom_strength and (images := apollo17_orthophotos()):
            import rasterio

            paths.update(images)
            paths.add(source_usd.with_name("meta.json"))
            paths.add(module_dir / "agent_snapshot_dom.py")
            options["rasterio_version"] = rasterio.__version__
        # The embedded atlas fragments also use the scans at zero instance density.
        paths.update(
            SRB_ASSETS_DIR_SRB_OBJECT / "rock" / f"apollo_sample{sample_id}.usdz"
            for sample_id in _SCAN_IDS
        )
    identity = {
        "schema": "srb-lunar-surface/1",
        "source": str(source_usd),
        "files": {str(path): sha256_file(path) for path in paths},
        "options": options,
        "versions": (
            Usd.GetVersion(),
            np.__version__,
            cv2.__version__,
            scipy.__version__,
        ),
    }
    payload = json.dumps(
        identity,
        default=_encode_input,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get_cached_lunar_surface(
    cache_root: Path,
    source_usd: Path,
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
) -> tuple[Path, dict]:
    """Return the published terrain and its original capture metadata."""
    started = monotonic()
    source_usd = Path(source_usd).resolve(strict=True)
    options = {
        "reference_style": reference_style,
        "calibration": calibration,
        "measured_patch": surface._patch_sequence(measured_patch),
        "ground_chip_density": float(ground_chip_density),
        "ground_band_chip_density": ground_band_chip_density,
        "ground_grain_strength": float(ground_grain_strength),
        "ground_relief_strength": float(ground_relief_strength),
        "prominent_craters": prominent_craters,
        "ground": ground,
        "station": station,
    }
    close_up = reference_style and calibration is not None
    key = _surface_key(source_usd, options, close_up)
    publication = GenerationPublication(Path(cache_root) / key, lock_timeout_s=-1)
    textures = ["albedo", "normal"]
    if close_up:
        textures.extend(("roughness", "detail_grain", "detail_normal", "mdl_ao"))
        if ground.distant_detail_strength or (
            ground.apollo17_dom_strength and apollo17_orthophotos()
        ):
            textures.append("distant_albedo")
        if ground.distant_detail_strength:
            textures.append("distant_normal")
    required = [
        "terrain.usdc",
        "surface.json",
        *(f"surface_detail/{t}.png" for t in textures),
    ]

    def build(staging: Path) -> None:
        print(f"[surface cache] Building {key[:12]} from {source_usd}", flush=True)
        detail = surface.bake_lunar_surface_usd(source_usd, staging, **options)
        (staging / "surface.json").write_text(
            json.dumps(detail, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )

    # Serialize the integrity check and repair. Other workers can retain the
    # immutable USD path returned before a damaged generation was replaced.
    entry = publication.root
    entry.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(entry.parent / f".{key}.surface.lock"):
        if entry.is_symlink():
            raise ValueError(f"Lunar surface cache entry is a symlink: {entry}")
        try:
            generation = publication.open(required_members=required)
            for name, digest in generation.member_hashes.items():
                if sha256_file(generation.path / name) != digest:
                    raise PublicationError(
                        f"Changed cache member: {generation.path / name}"
                    )
        except PublicationNotFoundError:
            generation = None
        except PublicationError as exc:
            print(f"[surface cache] Rebuilding damaged entry: {exc}", flush=True)
            generation = None
        built = generation is None
        if generation is None:
            generation = publication.publish(build, required_members=required)
    terrain = generation.path / "terrain.usdc"
    metadata = generation.read_member("surface.json", json.loads)
    print(
        f"[surface cache] {'Built' if built else 'Hit'} in {monotonic() - started:.2f}s: {terrain}",
        flush=True,
    )
    return terrain, metadata
