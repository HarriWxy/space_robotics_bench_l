"""Use locally installed glTF ground materials as neutral visual detail."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class GroundMaterial:
    name: str
    role: str
    tile_m: float
    descriptor: Path
    diffuse: Path
    normal: Path
    roughness: Path

    @property
    def source_paths(self) -> tuple[Path, ...]:
        return self.descriptor, self.diffuse, self.normal, self.roughness

    def metadata(self) -> dict:
        return {
            "material": self.name,
            "region": self.role,
            "artistic_tile_width_m": self.tile_m,
            "source_descriptor": str(self.descriptor),
            "channels": ["relative_luminance", "tangent_normal", "roughness"],
        }


def discover_ground_materials(
    directory: Path | None = None,
) -> tuple[GroundMaterial, ...]:
    """Load only the two supported, optional local packs, ignoring their preview spheres."""
    if directory is None:
        from srb.utils.path import SRB_DIR

        directory = SRB_DIR / "dog"
    materials = []
    # Coverage is an artistic choice. The preview sphere does not encode scan scale.
    for name, role, tile_m in (
        ("ground_grey", "fine_soil", 1.5),
        ("rocks_ground_09", "debris_belt", 2.4),
    ):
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
        )
        if all(path.is_file() for path in maps.source_paths):
            materials.append(maps)
    return tuple(materials)


def _read_map(path: Path, size: int) -> np.ndarray:
    import cv2

    # The input JPEGs are 8K. Decode a 1K mip in the JPEG decoder before
    # filtering to the destination resolution; never allocate an entire 8K float map.
    image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_8)
    if image is None:
        raise ValueError(f"Cannot decode glTF texture {path}.")
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def _luminance(material: GroundMaterial, size: int) -> np.ndarray:
    diffuse = _read_map(material.diffuse, size)
    codes = np.arange(256, dtype=np.float32) / 255
    linear = np.where(codes <= 0.04045, codes / 12.92, ((codes + 0.055) / 1.055) ** 2.4)
    # Preserve relative diffuse variation in linear light without the terrestrial hue.
    return linear[diffuse] @ np.float32([0.0722, 0.7152, 0.2126])  # OpenCV: BGR


def _slopes(material: GroundMaterial, size: int) -> tuple[np.ndarray, np.ndarray]:
    normal = _read_map(material.normal, size).astype(np.float32) / 127.5 - 1.0
    z = np.maximum(normal[..., 0], 0.25)
    return normal[..., 2] / z, normal[..., 1] / z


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
        size = max(2, round(material.tile_m / texel_m))
        luminance = _luminance(material, size)
        ratio = np.clip(luminance / max(float(np.mean(luminance)), 1e-5), 0.50, 1.85)
        nx, ny = _slopes(material, size)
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
            weight = (
                0.32 * (1.0 - band[area])
                if material.role == "fine_soil"
                else 0.76 * band[area]
            )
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
    residual = (
        luminance / np.maximum(gaussian_filter(luminance, 6, mode="wrap"), 1e-5) - 1.0
    )
    grain = np.clip(128 + 23 * residual / max(float(residual.std()), 1e-5), 0, 255)
    nx, ny = _slopes(material, size)
    nx -= gaussian_filter(nx, 6, mode="wrap")
    ny -= gaussian_filter(ny, 6, mode="wrap")
    normal = np.stack((np.ones_like(nx), ny, nx), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return np.rint((normal + 1) * 127.5).astype(np.uint8), np.rint(grain).astype(
        np.uint8
    )
