"""Use locally installed glTF ground materials as neutral visual detail."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from srb.cli.commands.agent_snapshot_settings import DEFAULT_SCENE, MaterialSettings


@dataclass(frozen=True)
class GroundMaterial:
    name: str
    role: str
    tile_m: float
    descriptor: Path
    diffuse: Path
    normal: Path
    roughness: Path
    weight: float = 1.0

    @property
    def source_paths(self) -> tuple[Path, ...]:
        return self.descriptor, self.diffuse, self.normal, self.roughness

    def metadata(self) -> dict:
        return {
            "material": self.name,
            "region": self.role,
            "artistic_tile_width_m": self.tile_m,
            "max_blend_weight": self.weight,
            "source_descriptor": str(self.descriptor),
            "channels": (
                ["tangent_normal", "roughness"]
                if self.role == "exposed_grit"
                else ["relative_luminance", "tangent_normal", "roughness"]
            ),
        }


def discover_ground_materials(
    directory: Path | None = None,
    *,
    settings: MaterialSettings = DEFAULT_SCENE.ground.materials,
) -> tuple[GroundMaterial, ...]:
    """Select installed packs with positive weights, ignoring their preview spheres."""
    if directory is None:
        from srb.utils.path import SRB_DIR

        directory = SRB_DIR / "dog"
    materials = []
    # Coverage is an artistic choice. The preview sphere does not encode scan scale.
    for name, role, (tile_m, weight) in (
        ("ground_grey", "fine_soil", settings.ground_grey),
        ("rocks_ground_09", "debris_belt", settings.rocks_ground_09),
        ("gravel_ground_01", "transition", settings.gravel_ground_01),
        ("river_small_rocks", "exposed_grit", settings.river_small_rocks),
    ):
        if not weight:
            continue
        filename = f"{name}_8k.gltf"
        descriptor = directory / filename / filename
        if not descriptor.is_file():
            continue
        gltf = json.loads(descriptor.read_text(encoding="utf-8"))
        material = gltf["materials"][0]
        pbr = material["pbrMetallicRoughness"]

        paths = [
            descriptor.parent / gltf["images"][texture["source"]]["uri"]
            for texture in gltf["textures"]
        ]
        maps = GroundMaterial(
            name,
            role,
            tile_m,
            descriptor,
            paths[pbr["baseColorTexture"]["index"]],
            paths[material["normalTexture"]["index"]],
            paths[pbr["metallicRoughnessTexture"]["index"]],
            weight,
        )
        if all(path.is_file() for path in maps.source_paths):
            materials.append(maps)
    return tuple(materials)


def _read_map(path: Path, size: int) -> np.ndarray:
    import cv2
    from PIL import Image

    # Decode only as far as the output can use. In particular a 2K or 4K
    # fine-grain tile must not be interpolated from the previous fixed 1K mip.
    with Image.open(path) as source:
        width = min(source.size)
    mode = next(
        (
            flag
            for factor, flag in (
                (8, cv2.IMREAD_REDUCED_COLOR_8),
                (4, cv2.IMREAD_REDUCED_COLOR_4),
                (2, cv2.IMREAD_REDUCED_COLOR_2),
            )
            if width >= factor * size
        ),
        cv2.IMREAD_COLOR,
    )
    image = cv2.imread(str(path), mode)
    if image is None:
        raise ValueError(f"Cannot decode glTF texture {path}.")
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def _linearize(image: np.ndarray) -> np.ndarray:
    codes = np.arange(256, dtype=np.float32) / 255
    linear = np.where(codes <= 0.04045, codes / 12.92, ((codes + 0.055) / 1.055) ** 2.4)
    return linear[image]


def _luminance(material: GroundMaterial, size: int) -> np.ndarray:
    diffuse = _read_map(material.diffuse, size)
    # Preserve relative diffuse variation in linear light without the terrestrial hue.
    return _linearize(diffuse) @ np.float32([0.0722, 0.7152, 0.2126])  # OpenCV: BGR


def _slopes(material: GroundMaterial, size: int) -> tuple[np.ndarray, np.ndarray]:
    image = _read_map(material.normal, size)
    # Some rocks_ground_09 JPEGs encode neutral X/Y near 188 instead of 128.
    # An average of unit normals cannot be longer than one. Check both signs
    # of this encoding error so a valid tilted surface stays in linear space.
    mean = image.mean(axis=(0, 1)) / 127.5 - 1.0
    if np.all(mean[1:] > 0.25) and np.linalg.norm(mean) > 1.04:
        normal = 2.0 * _linearize(image) - 1.0
    else:
        normal = image.astype(np.float32) / 127.5 - 1.0
    z = np.maximum(normal[..., 0], 0.25)
    dx, dy = normal[..., 2] / z, normal[..., 1] / z
    # A repeating height field has zero net grade, including after mip filtering.
    return dx - dx.mean(), dy - dy.mean()


def blend_ground_materials(
    materials: tuple[GroundMaterial, ...],
    brightness: np.ndarray,
    slopes: tuple[np.ndarray, np.ndarray],
    roughness: np.ndarray,
    band: np.ndarray,
    texel_m: float,
    west: float,
    north: float,
) -> None:
    """Bake matched map samples into the local atlas before measured patch overrides."""
    import cv2

    rows, cols = brightness.shape
    x = west + (np.arange(cols, dtype=np.float32) + 0.5) * texel_m
    y = north - (np.arange(rows, dtype=np.float32) + 0.5) * texel_m
    for material in materials:
        size = min(4096, max(2, round(material.tile_m / texel_m)))
        nx, ny = _slopes(material, size)
        if material.role == "exposed_grit":
            # Keep only fine slopes from the smooth river pebbles. Their
            # silhouettes, colour and baked lighting are terrestrial cues.
            from scipy.ndimage import gaussian_filter

            sigma = max(0.5, 0.016 * size / material.tile_m)
            nx -= gaussian_filter(nx, sigma, mode="wrap")
            ny -= gaussian_filter(ny, sigma, mode="wrap")
            ratio = np.ones_like(nx)
        else:
            luminance = _luminance(material, size)
            ratio = np.clip(
                luminance / max(float(np.mean(luminance)), 1e-5), 0.50, 1.85
            )
        # glTF roughness is linear in the green channel, also valid for these grayscale JPEGs.
        raw_roughness = _read_map(material.roughness, size)[..., 1]
        maps = np.stack((ratio, nx, ny, raw_roughness), axis=2).astype(np.float32)
        for start in range(0, rows, 128):
            area = slice(start, min(start + 128, rows))
            u, v = np.meshgrid(x / material.tile_m, -y[area] / material.tile_m)
            # Bend the UVs gently across neighbouring repeats. Every channel samples
            # the same footprint, and the normal slopes follow its local derivative.
            warp_u = 0.14 * np.sin(0.91 * v)
            warp_v = 0.13 * np.sin(0.84 * u)
            detail = cv2.remap(
                maps,
                (u + warp_u) * size - 0.5,
                (v + warp_v) * size - 0.5,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_WRAP,
            )
            exposure = band[area]
            if material.role == "fine_soil":
                weight = material.weight * (1.0 - exposure)
            elif material.role == "transition":
                weight = material.weight * 4 * exposure * (1 - exposure)
            elif material.role == "exposed_grit":
                weight = material.weight * exposure**2
            else:
                weight = material.weight * exposure
            # brightness is in sRGB byte codes. Convert a relative linear gain
            # to the equivalent code multiplier (the working soil is above the toe).
            gain = np.power(1.0 + weight * (detail[..., 0] - 1.0), 1.0 / 2.4)
            brightness[area] += (brightness[area] + 14.025) * (gain - 1.0)
            dx = detail[..., 1] - detail[..., 2] * (0.13 * 0.84 * np.cos(0.84 * u))
            dy = detail[..., 2] - detail[..., 1] * (0.14 * 0.91 * np.cos(0.91 * v))
            slopes[1][area] -= weight * dx
            slopes[0][area] += weight * dy
            roughness[area] = np.rint(
                roughness[area] + weight * (detail[..., 3] - roughness[area])
            )


def fine_soil_grain(
    material: GroundMaterial, size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Extract sub-centimetre soil detail for the existing fine-grain MDL inputs."""
    from scipy.ndimage import gaussian_filter

    luminance = _luminance(material, size)
    # Remove the low frequencies represented in the 48 m atlas.
    sigma = 0.0087890625 * size / material.tile_m  # 6 pixels at 1.5 m / 1024.
    residual = (
        luminance / np.maximum(gaussian_filter(luminance, sigma, mode="wrap"), 1e-5)
        - 1.0
    )
    # LunarRegolith decodes one RMS unit as 42 codes, as in the synthetic fallback.
    grain = np.clip(128 + 42 * residual / max(float(residual.std()), 1e-5), 0, 255)
    nx, ny = _slopes(material, size)
    nx -= gaussian_filter(nx, sigma, mode="wrap")
    ny -= gaussian_filter(ny, sigma, mode="wrap")
    normal = np.stack((np.ones_like(nx), ny, nx), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return np.rint((normal + 1) * 127.5).astype(np.uint8), np.rint(grain).astype(
        np.uint8
    )
