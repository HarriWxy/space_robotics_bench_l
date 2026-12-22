"""Deterministic, plume-driven visual ejecta for the Apollo camera station."""

from __future__ import annotations

from collections.abc import Callable
from math import pi
from typing import TYPE_CHECKING

import numpy as np

from srb.core.domain import Domain

if TYPE_CHECKING:
    from pxr import Usd, UsdGeom


_GRAVITY = Domain.MOON.gravity_magnitude
_DECK_Z_M = 3.35
_RIM_M = 2.35
_EMISSION_HZ = 60


def _plume_pressure(height_m: float, thrust_n: float) -> float:
    """Estimate the momentum flux [Pa] escaping around the descent stage."""
    # Most of the exhaust initially impinges on the deck. Use an effective
    # escaping fraction and a widening footprint for this visual approximation.
    radius = _RIM_M + 0.8 * max(0.0, height_m - _DECK_Z_M)
    return 0.3 * max(0.0, thrust_n) / (pi * radius**2)


def _release_sites(
    basis: np.ndarray,
    angle: np.ndarray,
    position: np.ndarray,
    foil: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Locate exposed soil and the tilted octagonal blanket in world axes."""
    radial = np.column_stack((np.cos(angle), np.sin(angle)))
    # The four footpads are centred 4.01 m along the lander's two local axes.
    # Start any dust in their shadow beyond the supporting pad.
    axes = basis[:2, :2]
    axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
    behind_pad = np.abs(radial @ axes.T).max(axis=1) > np.cos(0.145)
    radius = np.where(behind_pad, 4.6, _RIM_M + 0.25) + 1.4 * position

    # In the packaged mesh the blanket shoulder is about 2.12 m from the
    # centre of each flat, at model Z = 3.12–3.22 m. Transform the entire rim,
    # including the lateral offset of the deck on sloping ground.
    phi = angle[foil]
    r = 2.12 / np.cos((phi + pi / 8) % (pi / 4) - pi / 8)
    rim = np.column_stack((radial[foil] * r[:, None], 3.12 + 0.10 * position[foil]))
    offsets = rim @ basis
    radius[foil] = np.linalg.norm(offsets[:, :2], axis=1)
    radial[foil] = offsets[:, :2] / radius[foil, None]
    return radial, radius, offsets[:, 2]


def _ground_intercepts(
    origin: np.ndarray,
    ground_height: Callable[[float, float], float],
    radial: np.ndarray,
    radius: np.ndarray,
    foil: np.ndarray,
    foil_z: np.ndarray,
    nozzle: np.ndarray,
    normal: np.ndarray,
    speed: np.ndarray,
    elevation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve launch velocity and first impact against a radial height grid."""
    # Fine spacing around the descent stage, coarser far downrange. Interpolate
    # between adjacent spokes for every parcel sharing the same range.
    ranges = np.r_[0:2, 2:8:0.5, 8:16:1, 16:32:2, 32:81:6]
    azimuths = np.arange(64) * (2 * pi / 64)
    xy = np.column_stack((np.cos(azimuths), np.sin(azimuths)))
    heights = np.array(
        [
            [ground_height(float(x), float(y)) for x, y in origin[:2] + r * xy]
            for r in ranges
        ]
    )
    sector = (np.arctan2(radial[:, 1], radial[:, 0]) % (2 * pi)) * len(xy) / (2 * pi)
    left = sector.astype(int) % len(xy)
    right = (left + 1) % len(xy)
    blend = sector % 1
    index = np.searchsorted(ranges, radius, side="right") - 1
    frac = (radius - ranges[index]) / (ranges[index + 1] - ranges[index])

    def profile(i: np.ndarray | int) -> np.ndarray:
        return heights[i, left] * (1 - blend) + heights[i, right] * blend

    surface = profile(index) * (1 - frac) + profile(index + 1) * frac
    start_z = surface + 0.025
    start_z[foil] = origin[2] + foil_z
    # Approximate the expanding flux by cos(theta)^2 / distance^2, measured
    # about the deflecting deck normal. Normalize to a 3.3 m soil ring and
    # scale velocity with sqrt(flux). The nozzle's motion offsets the footprint.
    source = np.column_stack((origin[:2] + radius[:, None] * radial, surface))
    delta = nozzle - source
    height = np.maximum(0.1, nozzle[:, 2] - origin[2])
    projection = np.maximum(0, delta @ normal)
    gain = (
        (height**2 + 3.3**2)
        * projection
        / (height * np.maximum(0.1, (delta**2).sum(axis=1)))
    )
    speed = speed * np.where(foil, 1.0, np.minimum(1.5, gain))
    vz = np.where(foil, 0.2 + 3.35 * elevation, speed * (0.045 + 0.13 * elevation))
    velocity = np.column_stack((speed[:, None] * radial, vz))
    # Check each segment of the sampled height profile. The first crossing
    # takes precedence over any subsequent rise out of an intervening hill.
    lifetime = np.full(len(radius), np.inf)
    last = np.zeros(len(radius))
    for i, r in enumerate(ranges):
        ground = profile(i)
        t = np.maximum(0.0, (r - radius) / np.maximum(speed, 1e-6))
        clearance = start_z + vz * t - 0.5 * _GRAVITY * t**2 - ground
        hit = (t > last) & (clearance <= 0) & np.isinf(lifetime)
        if hit.any():
            # Solve the parabola against the linear terrain segment.
            slope = (ground[hit] - surface[hit]) / (t[hit] - last[hit])
            b = vz[hit] - slope
            c = start_z[hit] - surface[hit] + slope * last[hit]
            lifetime[hit] = (
                b + np.sqrt(np.maximum(0, b**2 + 2 * _GRAVITY * c))
            ) / _GRAVITY
        surface = np.where(t > last, ground, surface)
        last = t
    source[:, 2] = start_z
    return source, velocity, np.minimum(lifetime, last)


def _mesh(
    stage: Usd.Stage, path: str, color: tuple[float, float, float], metallic: float
) -> UsdGeom.Mesh:
    """Use one deforming mesh per material to batch the moving fragments."""
    from pxr import Sdf, UsdGeom, UsdShade

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    material = UsdShade.Material.Define(stage, path + "/Material")
    shader = UsdShade.Shader.Define(stage, path + "/Material/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9 - 0.6 * metallic)
    output = shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(output)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def _publish(
    mesh: UsdGeom.Mesh,
    points: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray | None = None,
) -> None:
    from pxr import UsdGeom, Vt

    count, width, _ = points.shape
    if not count:
        mesh.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        return
    offsets = width * np.arange(count, dtype=np.int32)
    indices = (offsets[:, None] + faces.ravel()).ravel()
    vertices = points.reshape(-1, 3).astype(np.float32)
    bounds = np.stack((vertices.min(axis=0), vertices.max(axis=0)))
    mesh.GetFaceVertexCountsAttr().Set(
        Vt.IntArray.FromNumpy(np.full(count * len(faces), 3, np.int32))
    )
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(indices))
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices))
    if normals is not None:
        mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals.reshape(-1, 3)))
    mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(bounds))
    mesh.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited)


class ApolloDust:
    """Precompute plume-driven launches, then evaluate vacuum flight at arbitrary times.

    Dust parcels represent optically visible groups of fines. The launch rates,
    speeds and foil sizes are artistic parameters, with free flight under lunar
    gravity until the local terrain intercept. No particle history is shared
    between camera frames or workers.
    """

    def __init__(
        self,
        stage: Usd.Stage,
        parent_path: str,
        origin: tuple[float, float, float],
        ground_height: Callable[[float, float], float],
        seed: int,
        strength: float,
        *,
        engine_at: Callable[[float], tuple[tuple[float, float, float], float]],
        duration_s: float,
    ):
        from pxr import Usd, UsdGeom
        from scipy.spatial.transform import Rotation

        if not 0 <= strength <= 3:
            raise ValueError("Apollo dust strength must be between 0 and 3.")
        self._origin = np.asarray(origin, dtype=float)
        self._stage = stage
        self._birth = np.empty(0)
        if not strength or duration_s <= 0:
            return
        rng = np.random.default_rng(seed % 2**64)
        # One seeded angular pattern for the whole launch keeps jets coherent.
        jets = rng.uniform(0, 2 * pi, 35)
        packets = []
        for i in range(int(min(6.0, duration_s) * _EMISSION_HZ) + 1):
            t = i / _EMISSION_HZ
            nozzle, thrust = engine_at(t)
            pressure = _plume_pressure(nozzle[2] - origin[2], thrust)
            scale = min(1.5, max(0.0, (pressure - 18) / 250))
            if not scale:
                continue
            count = rng.poisson(510 * strength * scale)
            foil = rng.poisson(4 * strength * scale * max(0.0, 1 - t / 0.65))
            if count + foil:
                packets.append((t, scale, count, foil, *nozzle))
        if not packets:
            return

        packets = np.asarray(packets)
        times, scales, counts, foils = packets[:, :4].T
        repeats = (counts + foils).astype(int)
        self._birth = np.repeat(times, repeats)
        scale = np.repeat(scales, repeats)
        n = len(scale)
        self._foil = np.arange(n) >= np.repeat(np.cumsum(repeats) - foils, repeats)
        # Scatter outwards from the deck edge and from the exposed soil beyond
        # the rim. The deck shields the patch directly beneath the engine.
        # Independent streams make each emitted prefix stable when the capture
        # is extended. Each row describes one parcel, in chronological order.
        generator = np.random.default_rng([seed % 2**64, 1])
        direction, spread, position, size, horizontal, vertical, spin, phase = (
            generator.random((n, 8)).T
        )
        angles = jets[(direction * len(jets)).astype(int)] + 0.28 * (spread - 0.5)
        angles[self._foil] = 2 * pi * direction[self._foil]
        lander = UsdGeom.Xformable(stage.GetPrimAtPath(parent_path))
        basis = np.asarray(lander.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))[
            :3, :3
        ]
        radial, radius, foil_z = _release_sites(basis, angles, position, self._foil)
        self._size = np.where(
            self._foil, 0.026 + 0.11 * size**1.5, 0.002 + 0.0055 * size**1.6
        )
        # A few grains pass close to cam_front. Vary their silhouettes and
        # orientations in 3-D instead of repeating one upright polygon.
        shape_rng = np.random.default_rng([seed % 2**64, 2])
        axes = Rotation.from_quat(shape_rng.normal(size=(n, 4))).as_matrix()
        lengths = np.column_stack(
            (0.9 + 0.45 * spread, 0.55 + 0.36 * phase, 0.5 + 0.52 * spin)
        )
        self._grain_axes = (axes * (self._size[:, None] * lengths)[:, :, None]).astype(
            np.float32
        )
        # For equal impulse per area, smaller particles acquire higher speed.
        speed = np.sqrt(scale) * (4.0 + 7.0 * horizontal + 2.0 * (1 - size))
        self._xyz, self._velocity, self._lifetime = _ground_intercepts(
            self._origin,
            ground_height,
            radial,
            radius,
            self._foil,
            foil_z,
            np.repeat(packets[:, 4:], repeats, axis=0),
            basis[2],
            speed,
            vertical,
        )
        self._spin = 5 + 19 * spin[self._foil]
        self._phase = 2 * pi * phase[self._foil]
        self._heading = radial[self._foil]
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            path = parent_path + "/Ejecta"
            UsdGeom.Xform.Define(stage, path).SetResetXformStack(True)
            self._dust_mesh = _mesh(stage, path + "/Regolith", (0.33, 0.31, 0.29), 0.0)
            self._dust_mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            self._foil_mesh = _mesh(
                stage, path + "/Insulation", (0.84, 0.42, 0.13), 0.76
            )

    def update(
        self,
        elapsed_s: float,
        nozzle_world_m: tuple[float, float, float],
        thrust_n: float,
    ) -> dict:
        """Publish one world-space sample at elapsed seconds relative to ignition."""
        from pxr import Sdf, Usd

        pressure = _plume_pressure(nozzle_world_m[2] - self._origin[2], thrust_n)
        result = {
            "plume_pressure_pa": float(pressure) if elapsed_s >= 0 else 0.0,
            "dust_particles": 0,
            "foil_fragments": 0,
        }
        if not self._birth.size:
            return result
        age = elapsed_s - self._birth
        flying = (age >= 0) & (age < self._lifetime)
        xyz = self._xyz + age[:, None] * self._velocity
        xyz[:, 2] -= 0.5 * _GRAVITY * age**2
        soil = flying & ~self._foil
        foil = flying & self._foil
        axes = self._grain_axes[soil]
        offsets = np.concatenate((axes, -axes), axis=1)
        dust = xyz[soil, None] + offsets
        normals = offsets / np.linalg.norm(offsets, axis=2, keepdims=True)
        # Folded strips spin about a transverse axis. Both facets catch the Sun.
        selected = flying[self._foil]
        a = self._phase[selected] + self._spin[selected] * age[foil]
        h = self._heading[selected]
        u = np.column_stack((np.cos(a)[:, None] * h, np.sin(a)))
        v = np.column_stack((-h[:, 1], h[:, 0], np.zeros(len(h))))
        crease = (0.30 + 0.16 * np.sin(self._phase[selected, None])) * np.cross(u, v)
        half = (0.25 + 0.16 * np.cos(self._phase[selected, None])) * v
        strip = np.stack(
            (
                -u - half,
                -0.7 * u + 1.2 * half,
                crease - 0.75 * half,
                crease + half,
                0.86 * u - 1.3 * half,
                u + 0.61 * half,
            ),
            axis=1,
        )
        strips = xyz[foil, None] + self._size[foil, None, None] * strip
        with (
            Usd.EditContext(self._stage, self._stage.GetSessionLayer()),
            Sdf.ChangeBlock(),
        ):
            _publish(
                self._dust_mesh,
                dust,
                np.array(
                    [
                        [0, 1, 2],
                        [1, 3, 2],
                        [3, 4, 2],
                        [4, 0, 2],
                        [1, 0, 5],
                        [3, 1, 5],
                        [4, 3, 5],
                        [0, 4, 5],
                    ],
                    np.int32,
                ),
                normals,
            )
            _publish(
                self._foil_mesh,
                strips,
                np.array([[0, 2, 1], [1, 2, 3], [2, 4, 3], [3, 4, 5]], np.int32),
            )
        result.update(dust_particles=len(dust), foil_fragments=len(strips))
        return result
