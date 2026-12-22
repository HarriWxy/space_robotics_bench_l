"""Precompute an Apollo ascent in the local, Z-up lunar surface frame.

The rigid body's origin is at the assembled lander's foot plane. Dynamics are
integrated at the ascent stage's centre of mass, then converted to that origin
for USD playback. Capture workers sample the same clock independently of FPS.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite

import numpy as np
from scipy.spatial.transform import Rotation

from srb.core.domain import Domain

# NASA SP-4029, Selected Mission Weights, Apollo 17. The difference between
# lunar liftoff and insertion approximates all usable ascent propellant.
_INITIAL_MASS_KG = 10997 * 0.45359237
_FINAL_MASS_KG = 6042 * 0.45359237
# NASA SP-4545, p. 173, fixed RS-18 at 3500 lbf and 310 s vacuum Isp.
_THRUST_N = 15570.0
_ISP_S = 310.0
_MASS_FLOW_KG_S = _THRUST_N / (_ISP_S * Domain.EARTH.gravity_magnitude)
_BURN_S = (_INITIAL_MASS_KG - _FINAL_MASS_KG) / _MASS_FLOW_KG_S
_GRAVITY = Domain.MOON.gravity_magnitude
_HZ = 120

# Estimated centred mass and uniform box inertia for the cabin. The main
# engine's thrust line goes through the centre, so only RCS produces torque.
_COM = np.array([0.0, 0.0, 4.85])
_DIMENSIONS = np.array([3.1, 3.6, 2.7])
_INERTIA_PER_KG = (np.dot(_DIMENSIONS, _DIMENSIONS) - _DIMENSIONS**2) / 12
_CLEARANCE_S = 1.0
_TORQUE_LIMIT_NM = 2 * 445.0 * 1.7  # One opposing pair at an estimated 1.7 m.


def _rcs_torque(
    attitude: Rotation, omega: np.ndarray, inertia: np.ndarray, time_s: float
) -> np.ndarray:
    """Approximate opposing jet pairs as a bounded continuous body torque."""
    if time_s < _CLEARANCE_S or time_s >= _BURN_S:
        return np.zeros(3)
    # Body +Z crossed with local vertical expressed in the body frame.
    x, y, _ = attitude.as_matrix()[2]
    tilt = np.array([-y, x, 0.0])
    # Critically damped near level at 2 rad/s. Dampen yaw without commanding it.
    torque = inertia * (4 * tilt - 4 * omega)
    return torque / max(1.0, np.linalg.norm(torque) / _TORQUE_LIMIT_NM)


@dataclass(frozen=True)
class _State:
    position: np.ndarray
    velocity: np.ndarray
    attitude: Rotation
    omega: np.ndarray

    def advance(self, start_s: float, dt: float) -> _State:
        """Midpoint Newton-Euler step, with a partial impulse at engine cutoff."""
        burn = min(dt, max(0.0, _BURN_S - start_s))
        mass = _INITIAL_MASS_KG - _MASS_FLOW_KG_S * (min(start_s, _BURN_S) + burn / 2)
        inertia = mass * _INERTIA_PER_KG

        def angular_acceleration(
            attitude: Rotation, omega: np.ndarray, time_s: float
        ) -> np.ndarray:
            torque = _rcs_torque(attitude, omega, inertia, time_s)
            return (torque - np.cross(omega, inertia * omega)) / inertia

        omega_mid = self.omega + 0.5 * dt * angular_acceleration(
            self.attitude, self.omega, start_s
        )
        attitude_mid = self.attitude * Rotation.from_rotvec(0.5 * dt * self.omega)
        omega = self.omega + dt * angular_acceleration(
            attitude_mid, omega_mid, start_s + 0.5 * dt
        )
        attitude = self.attitude * Rotation.from_rotvec(dt * omega_mid)
        delta_v = attitude_mid.as_matrix()[:, 2] * (_THRUST_N * burn / mass)
        delta_v[2] -= _GRAVITY * dt
        position = self.position + (self.velocity + 0.5 * delta_v) * dt
        return _State(position, self.velocity + delta_v, attitude, omega)


@dataclass(frozen=True)
class AscentTrajectory:
    """Random-access states relative to the instant of separation."""

    _states: list[_State]
    _duration_s: float

    @property
    def metadata(self) -> dict:
        return {
            "solver": "newton_euler_6dof_midpoint",
            "integration_hz": _HZ,
            "gravity_m_s2": _GRAVITY,
            "initial_mass_kg": _INITIAL_MASS_KG,
            "burnout_mass_kg": _FINAL_MASS_KG,
            "main_thrust_n": _THRUST_N,
            "specific_impulse_s": _ISP_S,
            "burn_duration_s": _BURN_S,
            "center_of_mass_body_m": _COM.tolist(),
            "inertia_diagonal_kg_m2": (_INITIAL_MASS_KG * _INERTIA_PER_KG).tolist(),
            "rcs_enabled_after_s": _CLEARANCE_S,
            "rcs_torque_limit_nm": _TORQUE_LIMIT_NM,
            "assumptions": (
                "Apollo 17 liftoff and insertion masses (NASA SP-4029), nominal "
                "engine (SP-4545). Instant release, uniform gravity, vertical "
                "ascent, fixed estimated COM, mass-scaled box inertia, "
                "ideal RCS couples with propellant budget pooled into main burn."
            ),
        }

    def sample(self, elapsed_s: float) -> dict:
        """Return USD origin motion, absolute orientation and COM kinematics."""
        if not isfinite(elapsed_s) or elapsed_s > self._duration_s + 1e-9:
            raise ValueError(f"Time outside simulated ascent: {elapsed_s} s")
        time_s = min(self._duration_s, max(0.0, elapsed_s))
        index = int(time_s * _HZ)
        state = self._states[index]
        residual = time_s - index / _HZ
        if residual > 0:
            state = state.advance(index / _HZ, residual)
        locked = elapsed_s < 0
        burning = 0 <= elapsed_s < _BURN_S
        burn = min(time_s, _BURN_S)
        mass = _INITIAL_MASS_KG - _MASS_FLOW_KG_S * burn
        torque = _rcs_torque(
            state.attitude, state.omega, mass * _INERTIA_PER_KG, time_s
        )
        offset_change = self._states[0].attitude.apply(_COM) - state.attitude.apply(
            _COM
        )
        return {
            "elapsed_s": elapsed_s,
            "phase": "locked" if locked else "powered" if burning else "coast",
            "displacement_world_m": (state.position + offset_change).tolist(),
            "orientation_world_wxyz": state.attitude.as_quat()[[3, 0, 1, 2]].tolist(),
            "com_displacement_world_m": state.position.tolist(),
            "velocity_world_m_s": state.velocity.tolist(),
            "angular_velocity_body_rad_s": state.omega.tolist(),
            "rcs_torque_body_nm": torque.tolist(),
            "thrust_n": _THRUST_N if burning else 0.0,
            "main_impulse_n_s": _THRUST_N * burn,
            "mass_kg": mass,
            "remaining_propellant_kg": mass - _FINAL_MASS_KG,
        }


def simulate_ascent(
    orientation_wxyz: tuple[float, float, float, float], duration_s: float
) -> AscentTrajectory:
    """Integrate from a locked, terrain-aligned pose at rest and release at t=0."""
    if not isfinite(duration_s) or duration_s < 0:
        raise ValueError("Ascent duration must be finite and nonnegative.")
    quaternion = np.asarray(orientation_wxyz, dtype=float)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("Expected a finite WXYZ quaternion.")
    attitude = Rotation.from_quat(quaternion[[1, 2, 3, 0]])
    states = [_State(np.zeros(3), np.zeros(3), attitude, np.zeros(3))]
    for step in range(ceil(duration_s * _HZ)):
        states.append(states[-1].advance(step / _HZ, 1 / _HZ))
    return AscentTrajectory(states, duration_s)
