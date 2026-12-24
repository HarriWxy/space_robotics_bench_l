"""Validated, immutable scene settings shared by the collector and its GPU workers."""

from __future__ import annotations

from math import cos, sin
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Positive = Annotated[float, Field(gt=0)]
Nonnegative = Annotated[float, Field(ge=0)]
Fraction = Annotated[float, Field(ge=0, le=1)]
NonnegativeInt = Annotated[int, Field(ge=0)]
Gain = Annotated[float, Field(ge=0, le=4)]
RGB = tuple[Gain, Gain, Gain]
Layer = tuple[Positive, Nonnegative, Nonnegative]
Light = tuple[float, Annotated[float, Field(ge=0, le=90)], Nonnegative]
Crater = tuple[float, float, Positive, Positive, float]


class _Settings(BaseModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, frozen=True, strict=True
    )


class PatchInput(_Settings):
    """One local NPZ and optional overrides in linear RGB."""

    path: Annotated[str, Field(min_length=1)]
    soil_rgb_gain: RGB | None = None
    exposed_rgb_gain: RGB | None = None


class SunSettings(_Settings):
    """Dynamic lighting uses capture time, independent of gait speed and GPU splits."""

    fixed: bool = False
    seed: NonnegativeInt | None = None
    azimuth_deg: float | None = None
    azimuth_speed_deg_s: float = 3.6
    phase_rad: float | None = None
    elevation_deg: float = 42.0
    elevation_amplitude_deg: Nonnegative = 20.0
    elevation_rate_rad_s: float = 0.083
    intensity: Nonnegative = 1080.0
    intensity_amplitude: Nonnegative = 280.0
    intensity_rate_rad_s: float = 0.11
    static: Annotated[tuple[Light, ...], Field(min_length=1)] = (
        (0.0, 60.0, 1361.0),
        (120.0, 35.0, 1100.0),
        (240.0, 20.0, 750.0),
    )
    skydome: Literal[False, "low_res", "high_res"] | None = None
    ambient_intensity: Nonnegative | None = None
    angle_deg: Annotated[float, Field(ge=0, le=180)] | None = None

    @model_validator(mode="after")
    def check_cycle(self) -> Self:
        amplitude = 0.0 if self.fixed else self.elevation_amplitude_deg
        if not amplitude <= self.elevation_deg <= 90 - amplitude:
            raise ValueError("elevation_deg ± amplitude must stay between 0 and 90")
        if not self.fixed and self.intensity < self.intensity_amplitude:
            raise ValueError("intensity must be at least intensity_amplitude")
        return self

    def sample(self, time_s: float, initial_azimuth: float, phase: float) -> Light:
        """Return azimuth, elevation and intensity for a global frame time."""
        azimuth = self.azimuth_deg if self.azimuth_deg is not None else initial_azimuth
        if self.fixed:
            return azimuth % 360.0, self.elevation_deg, self.intensity
        if self.phase_rad is not None:
            phase = self.phase_rad
        return (
            (azimuth + self.azimuth_speed_deg_s * time_s) % 360.0,
            self.elevation_deg
            + self.elevation_amplitude_deg
            * sin(self.elevation_rate_rad_s * time_s + phase),
            self.intensity
            + self.intensity_amplitude
            * cos(self.intensity_rate_rad_s * time_s + phase),
        )


class StationSettings(_Settings):
    """Metric camera geometry and visual lander setback."""

    height_m: Positive = 5.0
    look_y_m: Annotated[float, Field(lt=0)] = -3.47
    lander_offset_m: Nonnegative = 3.9


class PanoramaSettings(_Settings):
    """Three co-located pinhole cameras and their square ground-plane map."""

    horizontal_fov_deg: Annotated[float, Field(gt=0, lt=180)] = 120.0
    vertical_fov_deg: Annotated[float, Field(gt=0, lt=180)] = 70.0
    pitch_up_deg: Annotated[float, Field(ge=-90, le=90)] = -55.0
    bev_size_m: Positive = 20.0
    bev_resolution_px: Annotated[int, Field(ge=2, le=8192)] = 1024


class RockSettings(_Settings):
    """Larger Apollo scans placed after the terrain is loaded."""

    seed: NonnegativeInt = 17
    band_count: NonnegativeInt = 205
    plain_count: NonnegativeInt = 12
    fragment_width_m: tuple[Positive, Positive] = (0.03, 0.28)
    slab_width_m: tuple[Positive, Positive] = (0.40, 0.95)
    clearing_radius_m: Nonnegative = 1.25

    @model_validator(mode="after")
    def check_widths(self) -> Self:
        a, b = self.fragment_width_m
        c, d = self.slab_width_m
        if not a <= b < c <= d:
            raise ValueError(
                "fragment_width_m and slab_width_m must be ordered and disjoint"
            )
        return self


class GravelSettings(_Settings):
    """One exposure field used by soil, centimetre chips and larger rocks."""

    seed: NonnegativeInt = 17
    offset_x_m: float = 0.0
    width_scale: Positive = 1.0
    shoulder_height_m: Nonnegative = 0.115
    scan_scale_rgb: RGB = (0.48, 0.48, 0.48)
    dust_bias_rgb: RGB = (0.149, 0.145, 0.137)


class ChipSettings(_Settings):
    seed: NonnegativeInt = 24
    width_m: tuple[Positive, Positive] = (0.012, 0.055)
    density_variation: Fraction = 0.85

    @model_validator(mode="after")
    def check_widths(self) -> Self:
        if self.width_m[0] > self.width_m[1]:
            raise ValueError("width_m must be ordered from smallest to largest")
        return self


class MaterialSettings(_Settings):
    """Pairs of artistic tile width in metres and maximum blend weight."""

    ground_grey: tuple[Positive, Fraction] = (1.5, 0.32)
    rocks_ground_09: tuple[Positive, Fraction] = (2.4, 0.76)
    gravel_ground_01: tuple[Positive, Fraction] = (1.8, 0.0)
    river_small_rocks: tuple[Positive, Fraction] = (1.2, 0.0)


class GroundSettings(_Settings):
    """Advanced material, relief and scatter inputs for the baked terrain."""

    seed: NonnegativeInt = 17
    resolution_px: Literal[1024, 2048, 4096, 8192] = 8192
    base_gray: Annotated[float, Field(ge=0, le=255)] = 120.0
    tint_rgb: RGB = (1.006, 1.0, 0.988)
    layers: Annotated[tuple[Layer, ...], Field(min_length=1)] = (
        (3.0, 0.043, 0.120),
        (1.6, 0.036, 0.090),
        (0.64, 0.028, 0.042),
        (0.15, 0.026, 0.006),
        (0.038, 0.020, 0.001),
    )
    pebble_layers: tuple[Layer, ...] = ((0.13, 0.24, 0.020), (0.054, 0.18, 0.0075))
    detail_normal_strength: Nonnegative = 0.65
    detail_grain_contrast: Annotated[float, Field(ge=0, le=0.32)] = 0.12
    detail_tile_px: Literal[512, 1024, 2048, 4096] = 1024
    soil_texture_strength: Nonnegative = 1.0
    mid_detail_strength: Fraction = 0.0
    mid_relief_strength: Fraction = 0.0
    mid_rock_density: Nonnegative = 0.0
    distant_detail_strength: Fraction = 0.0
    apollo17_dom_strength: Fraction = 0.0
    small_impacts_per_m2: Nonnegative = 0.43
    soil_pits_per_m2: Nonnegative = 4.5
    soil_hollows_per_m2: Nonnegative = 0.045
    crater_material_strength: Fraction = 0.0
    soil_variation_strength: Fraction = 0.0
    grid_spacing_m: Annotated[float, Field(ge=0.03125, le=1)] = 0.125
    patch_grid_spacing_m: Annotated[float, Field(ge=0.03125, le=1)] | None = None
    patch_blend_m: Nonnegative = 0.0
    edge_fade_m: Positive = 2.0
    material_blend_m: Annotated[float, Field(gt=0, lt=24)] | None = None
    foothills_strength: Fraction = 0.0
    # World centre X/Y, mean rim radius, excavation depth, angular phase in radians.
    craters: tuple[Crater, ...] = (
        (0.3, -13.4, 1.6, 0.56, 0.3),
        (-4.1, -6.8, 1.05, 0.35, 1.8),
        (-1.0, -1.9, 0.70, 0.24, 3.2),
        (2.75, -11.35, 0.76, 0.20, 4.7),
    )
    chips: ChipSettings = ChipSettings()
    gravel: GravelSettings = GravelSettings()
    materials: MaterialSettings = MaterialSettings()


class CaptureScene(_Settings):
    """Calibrated scene options. Legacy CLI invocations use the original settings."""

    ground: GroundSettings = GroundSettings()
    rocks: RockSettings = RockSettings()
    station: StationSettings = StationSettings()
    panorama: PanoramaSettings = PanoramaSettings()
    sun: SunSettings = SunSettings()


DEFAULT_SCENE = CaptureScene()
