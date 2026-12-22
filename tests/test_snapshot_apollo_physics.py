"""Check launch dynamics against closed-form flight and frame conventions."""

from math import log

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from srb.cli.commands.agent_snapshot_apollo_physics import simulate_ascent


def test_vertical_burn_matches_rocket_equation_at_fractional_frame():
    flight = simulate_ascent((1, 0, 0, 0), 10.0)
    launch = flight.sample(0.0)
    assert launch["phase"] == "powered"
    assert launch["displacement_world_m"] == [0, 0, 0]
    assert launch["main_impulse_n_s"] == 0.0

    # Integral of Tsiolkovsky velocity with constant local lunar gravity.
    t = 9.413
    exhaust = 310 * 9.80665
    initial = 10997 * 0.45359237
    flow = 15570 / exhaust
    mass = initial - flow * t
    velocity = exhaust * log(initial / mass) - 1.62496 * t
    height = exhaust * (t - mass * log(initial / mass) / flow) - 1.62496 * t**2 / 2
    sample = flight.sample(t)
    assert sample["mass_kg"] == pytest.approx(mass)
    assert sample["velocity_world_m_s"] == pytest.approx([0, 0, velocity], abs=1e-7)
    assert sample["displacement_world_m"] == pytest.approx([0, 0, height], abs=1e-6)


def test_tilted_stage_releases_then_levels_about_com_on_each_worker():
    initial = Rotation.from_euler("ZYX", [90, 12, 0], degrees=True)
    q = tuple(initial.as_quat()[[3, 0, 1, 2]])
    flight = simulate_ascent(q, 6.0)
    final = flight.sample(6.0)
    locked = flight.sample(-1)
    assert locked["phase"] == "locked"
    assert locked["thrust_n"] == 0
    assert locked["orientation_world_wxyz"] == pytest.approx(q)
    assert locked["displacement_world_m"] == [0, 0, 0]
    # Pitch about the local Y axis points the thrust towards world +Y.
    early = flight.sample(0.5)
    assert early["velocity_world_m_s"][1] > 0
    assert early["orientation_world_wxyz"] == pytest.approx(q)
    other_worker = simulate_ascent(q, 2.1)
    assert other_worker.sample(1.273) == flight.sample(1.273)

    torque = np.linalg.norm(flight.sample(1.01)["rcs_torque_body_nm"])
    assert 0 < torque <= flight.metadata["rcs_torque_limit_nm"] + 1e-9
    final_q = np.roll(final["orientation_world_wxyz"], -1)
    level = Rotation.from_quat(final_q)
    assert level.apply([0, 0, 1]) == pytest.approx([0, 0, 1], abs=0.001)
    com = flight.metadata["center_of_mass_body_m"]
    com_motion = final["displacement_world_m"] + level.apply(com) - initial.apply(com)
    np.testing.assert_allclose(
        com_motion, final["com_displacement_world_m"], atol=1e-10
    )
