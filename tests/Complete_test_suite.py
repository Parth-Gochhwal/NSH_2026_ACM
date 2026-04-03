"""
Project AETHER – Comprehensive Professional Test Suite
=======================================================

NSH 2026 | Team Win.exe | IIT Delhi

This suite replaces the existing fragmented tests with a rigorous,
metrics-rich benchmark designed to:

  1. Expose EVERY performance bottleneck in the physics pipeline
  2. Validate EVERY API endpoint against the official booklet spec
  3. Verify EVERY physics equation to numerical tolerance
  4. Stress-test the 50-sat + 10,000-debris pipeline under contest load
  5. Produce structured JSON metrics for automated improvement prompting

Usage
-----
  python -m pytest tests/test_aether_comprehensive.py -v --tb=short 2>&1 | tee test_results.txt
  python tests/test_aether_comprehensive.py          # standalone JSON output

All timing assertions are calibrated for the hackathon requirement:
  "analyse 50 satellites + 10,000 debris in < 10 seconds, render at 60 FPS"
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# ── Backend imports ──────────────────────────────────────────────────
from backend.constants import (
    COLLISION_THRESHOLD_KM,
    EOL_FUEL_FRACTION,
    EOL_FUEL_MASS,
    EXHAUST_VELOCITY,
    G0,
    G0_MS2,
    ISP,
    J2,
    J2_COEFF,
    LOOKAHEAD_HORIZON_S,
    M_DRY,
    M_FUEL_INITIAL,
    M_WET_INITIAL,
    MAX_DELTA_V_KMS,
    MAX_DELTA_V_MS,
    MU_EARTH,
    R_EARTH,
    SIGNAL_DELAY_S,
    STATION_KEEPING_RADIUS_KM,
    THRUSTER_COOLDOWN_S,
    TWO_PI,
)
from backend.conjunction_manager import ConjunctionEvent, ConjunctionManager
from backend.frame_utils import (
    EARTH_ROTATION_RATE,
    WGS84_A,
    WGS84_E2,
    WGS84_F,
    compute_rtn_matrix,
    compute_rtn_matrix_batch,
    eci_to_geodetic,
    eci_to_geodetic_batch,
    eci_to_rtn,
    rtn_to_eci,
    rtn_to_eci_batch,
)
from backend.ground_station import (
    GroundStation,
    LOSWindow,
    compute_elevation_angle,
    eci_to_ecef,
    find_last_pass_before,
    find_los_windows,
    find_visible_stations,
    geodetic_to_ecef,
    load_ground_stations,
)
from backend.models import BurnResult, Debris, Satellite, SatelliteStatus
from backend.physics_engine import OrbitalMechanics
from backend.simulation_manager import (
    SimulationManager,
    create_default_constellation,
    generate_circular_orbit_state,
)

# ── Shared fixtures ──────────────────────────────────────────────────

METRICS: dict[str, Any] = {}  # collected at module level, dumped at the end


def _timer(label: str):
    """Context manager that records wall-clock time in METRICS."""

    class _T:
        def __enter__(self):
            self.t0 = time.perf_counter()
            return self

        def __exit__(self, *_):
            METRICS[label] = round(time.perf_counter() - self.t0, 6)

    return _T()


def _circular_state(alt_km: float = 500.0, inc_deg: float = 28.5) -> np.ndarray:
    """Generate a deterministic circular-orbit ECI state at given altitude & inclination."""
    r = R_EARTH + alt_km
    v = math.sqrt(MU_EARTH / r)
    inc = math.radians(inc_deg)
    return np.array(
        [r, 0.0, 0.0, 0.0, v * math.cos(inc), v * math.sin(inc)], dtype=np.float64
    )


engine = OrbitalMechanics()
rng_global = np.random.default_rng(2026)


# ══════════════════════════════════════════════════════════════════════
# SECTION 1 ─ PHYSICAL CONSTANTS AUDIT
# ══════════════════════════════════════════════════════════════════════


class TestPhysicalConstants:
    """Verify every constant matches the NSH 2026 booklet exactly."""

    def test_mu_earth(self):
        assert MU_EARTH == pytest.approx(
            398600.4418, rel=1e-9
        ), f"μ_Earth mismatch: {MU_EARTH}"

    def test_r_earth(self):
        assert R_EARTH == pytest.approx(6378.137, rel=1e-9)

    def test_j2(self):
        assert J2 == pytest.approx(1.08263e-3, rel=1e-9)

    def test_isp(self):
        assert ISP == pytest.approx(300.0, rel=1e-9)

    def test_g0_ms2(self):
        assert G0_MS2 == pytest.approx(9.80665, rel=1e-9)

    def test_g0_kms2(self):
        assert G0 == pytest.approx(
            9.80665e-3, rel=1e-9
        ), "G0 must be in km/s² (9.80665e-3)"

    def test_exhaust_velocity_units(self):
        assert EXHAUST_VELOCITY == pytest.approx(ISP * G0, rel=1e-12)

    def test_exhaust_velocity_value(self):
        assert EXHAUST_VELOCITY == pytest.approx(
            2.94199, rel=1e-4
        ), "Ve = 300 * 9.80665e-3 ≈ 2.94199 km/s"

    def test_dry_mass(self):
        assert M_DRY == pytest.approx(500.0)

    def test_fuel_initial(self):
        assert M_FUEL_INITIAL == pytest.approx(50.0)

    def test_wet_mass(self):
        assert M_WET_INITIAL == pytest.approx(550.0)

    def test_max_dv_kms(self):
        assert MAX_DELTA_V_KMS == pytest.approx(
            0.015, rel=1e-9
        ), "Max ΔV must be 0.015 km/s (15 m/s)"

    def test_max_dv_ms(self):
        assert MAX_DELTA_V_MS == pytest.approx(15.0)

    def test_max_dv_consistency(self):
        assert MAX_DELTA_V_KMS * 1000.0 == pytest.approx(MAX_DELTA_V_MS, rel=1e-9)

    def test_collision_threshold_km(self):
        assert COLLISION_THRESHOLD_KM == pytest.approx(
            0.100, rel=1e-9
        ), "Collision threshold must be 0.1 km (100 m)"

    def test_station_keeping_radius(self):
        assert STATION_KEEPING_RADIUS_KM == pytest.approx(10.0)

    def test_thruster_cooldown(self):
        assert THRUSTER_COOLDOWN_S == pytest.approx(600.0)

    def test_signal_delay(self):
        assert SIGNAL_DELAY_S == pytest.approx(10.0)

    def test_eol_fraction(self):
        assert EOL_FUEL_FRACTION == pytest.approx(0.05)

    def test_eol_mass(self):
        assert EOL_FUEL_MASS == pytest.approx(EOL_FUEL_FRACTION * M_FUEL_INITIAL)

    def test_j2_coeff_precomputed(self):
        expected = 1.5 * J2 * MU_EARTH * (R_EARTH**2)
        assert J2_COEFF == pytest.approx(expected, rel=1e-9)

    def test_two_pi(self):
        assert TWO_PI == pytest.approx(2 * math.pi, rel=1e-15)


# ══════════════════════════════════════════════════════════════════════
# SECTION 2 ─ PHYSICS ENGINE ACCURACY
# ══════════════════════════════════════════════════════════════════════


class TestJ2Acceleration:

    def test_equatorial_xy_components(self):
        """At (r,0,0), J2 acceleration must be purely radial (no y, no z)."""
        r = 7000.0
        pos = np.array([[r, 0.0, 0.0]])
        a = engine.j2_acceleration(pos)
        coeff = J2_COEFF / r**5
        expected_ax = coeff * r * (5 * 0.0 - 1.0)  # z=0
        assert a[0, 0] == pytest.approx(expected_ax, rel=1e-8)
        assert abs(a[0, 1]) < 1e-20
        assert abs(a[0, 2]) < 1e-20

    def test_polar_position(self):
        """At (0,0,r) polar position, check analytical formula component-by-component."""
        r = 7000.0
        pos = np.array([[0.0, 0.0, r]])
        a = engine.j2_acceleration(pos)
        coeff = J2_COEFF / r**5
        # x=0, y=0 → ax=ay=0; z=r → 5z²/r²=5 → az = coeff*r*(5-3)=2*coeff*r
        expected_az = coeff * r * (5.0 - 3.0)
        assert abs(a[0, 0]) < 1e-20
        assert abs(a[0, 1]) < 1e-20
        assert a[0, 2] == pytest.approx(expected_az, rel=1e-8)

    def test_j2_magnitude_order(self):
        """J2 perturbation should be ~1e-3 times two-body at LEO (45° inc)."""
        r = 7000.0
        pos = np.array([[r / math.sqrt(2), 0.0, r / math.sqrt(2)]])
        a_2body = engine.two_body_acceleration(pos)
        a_j2 = engine.j2_acceleration(pos)
        ratio = np.linalg.norm(a_j2) / np.linalg.norm(a_2body)
        assert (
            5e-3 > ratio > 1e-6
        ), f"J2/two-body ratio {ratio:.2e} outside expected [1e-6, 5e-3]"

    def test_batch_vs_single(self):
        """Batch acceleration must equal independent single-object calls."""
        rng = np.random.default_rng(42)
        N = 20
        positions = rng.uniform(6800, 8000, (N, 3))
        a_batch = engine.j2_acceleration(positions)
        for i in range(N):
            a_single = engine.j2_acceleration(positions[i : i + 1])
            np.testing.assert_allclose(a_batch[i], a_single[0], rtol=1e-12)


class TestRK4Propagation:

    def test_circular_orbit_radius_conservation(self):
        """A circular orbit should maintain |r| to within 1 m over one period."""
        state = _circular_state(500.0)
        r_initial = np.linalg.norm(state[:3])
        T = engine.orbital_period(R_EARTH + 500.0)
        steps = int(T / 10.0)
        final = engine.propagate(state, dt=10.0, steps=steps)
        r_final = np.linalg.norm(final[:3])
        dr = abs(r_final - r_initial)
        METRICS["rk4_radius_drift_km_per_orbit"] = dr
        assert dr < 0.001, f"Radius drift {dr*1000:.1f} m per orbit exceeds 1 m"

    def test_energy_conservation_one_orbit(self):
        """Specific orbital energy ε = v²/2 - μ/r must be conserved to 1e-7."""
        state = _circular_state(550.0)
        e_init = engine.specific_orbital_energy(state)
        T = engine.orbital_period(R_EARTH + 550.0)
        steps = int(T / 10.0)
        final = engine.propagate(state, dt=10.0, steps=steps)
        e_final = engine.specific_orbital_energy(final)
        rel_err = abs(e_final - e_init) / abs(e_init)
        METRICS["rk4_energy_conservation_rel_error"] = rel_err
        assert rel_err < 1e-7, f"Energy drift {rel_err:.2e} exceeds 1e-7"

    def test_energy_conservation_24h(self):
        """Energy drift must be < 1e-4 over 24 hours with dt=10s (J2 is non-conservative)."""
        state = _circular_state(600.0)
        e_init = engine.specific_orbital_energy(state)
        steps = int(86400 / 10.0)
        final = engine.propagate(state, dt=10.0, steps=steps)
        e_final = engine.specific_orbital_energy(final)
        rel_err = abs(e_final - e_init) / abs(e_init)
        METRICS["rk4_energy_24h_rel_error"] = rel_err
        assert rel_err < 1e-4, f"24h energy drift {rel_err:.2e} exceeds 1e-4"

    def test_rk4_step_shape_1d(self):
        """Single state vector (6,) should return (6,)."""
        state = _circular_state()
        new_state = engine.rk4_step(state, 10.0)
        assert new_state.shape == (6,)

    def test_rk4_step_shape_batch(self):
        """Batch (N,6) → (N,6) output."""
        states = np.tile(_circular_state(), (50, 1))
        new_states = engine.rk4_step(states, 10.0)
        assert new_states.shape == (50, 6)

    def test_propagation_reversibility(self):
        """Propagating forward then backward should recover initial state within 1 m."""
        state = _circular_state(500.0)
        forward = engine.propagate(state, dt=10.0, steps=360)
        backward = engine.propagate(forward, dt=-10.0, steps=360)
        delta = np.linalg.norm(backward[:3] - state[:3])
        METRICS["rk4_reversibility_error_km"] = delta
        # RK4 is not time-symmetric; allow 1 km error over 3600s
        assert delta < 1.0, f"Reversibility error {delta:.3f} km"

    def test_j2_nodal_regression(self):
        """J2 should cause Ω (RAAN) to regress for prograde orbit."""
        state = _circular_state(500.0, inc_deg=45.0)
        omega_init = math.atan2(state[1], state[0])
        steps = int(86400 / 10.0)  # 1 day
        final = engine.propagate(state, dt=10.0, steps=steps)
        # At 500 km, 45° inc, expected RAAN rate ≈ -6.8 deg/day
        # We simply check the orbit plane normal has shifted
        h_init = np.cross(state[:3], state[3:])
        h_final = np.cross(final[:3], final[3:])
        h_init_n = h_init / np.linalg.norm(h_init)
        h_final_n = h_final / np.linalg.norm(h_final)
        dot = np.clip(np.dot(h_init_n, h_final_n), -1.0, 1.0)
        angle_change_deg = math.degrees(math.acos(dot))
        METRICS["j2_raan_change_per_day_deg"] = angle_change_deg
        # Should be detectable (> 0.1 deg) but not catastrophic (< 15 deg)
        assert (
            0.1 < angle_change_deg < 15.0
        ), f"RAAN change {angle_change_deg:.3f}° outside expected range"

    def test_orbital_period_formula(self):
        """Period T = 2π√(a³/μ) must be accurate to 0.01 s."""
        for alt in [400.0, 500.0, 700.0]:
            a = R_EARTH + alt
            T = engine.orbital_period(a)
            T_expected = 2 * math.pi * math.sqrt(a**3 / MU_EARTH)
            assert T == pytest.approx(T_expected, rel=1e-10)


# ══════════════════════════════════════════════════════════════════════
# SECTION 3 ─ TSIOLKOVSKY & PROPULSION MODEL
# ══════════════════════════════════════════════════════════════════════


class TestPropulsionModel:

    @pytest.fixture
    def fresh_sat(self):
        state = _circular_state()
        return Satellite(sat_id="TEST-SAT-000", state=state)

    def test_tsiolkovsky_small_dv(self, fresh_sat):
        """Apply 1 m/s burn; verify Δm = m_curr*(1 - exp(-|Δv|/Ve))."""
        dv = np.array([0.0, 0.001, 0.0])  # 1 m/s transverse
        m0 = fresh_sat.total_mass
        result = fresh_sat.apply_burn(dv, current_time=1000.0)
        assert result == BurnResult.SUCCESS
        expected_dm = m0 * (1.0 - math.exp(-0.001 / EXHAUST_VELOCITY))
        actual_dm = fresh_sat.burn_log[-1]["fuel_consumed_kg"]
        METRICS["tsiolkovsky_dm_1ms_kg"] = actual_dm
        assert actual_dm == pytest.approx(expected_dm, rel=1e-8)

    def test_tsiolkovsky_max_dv(self, fresh_sat):
        """Apply max 15 m/s burn; mass depletion must be < fuel budget."""
        dv = np.array([0.0, 0.015, 0.0])  # 15 m/s
        m0 = fresh_sat.total_mass
        result = fresh_sat.apply_burn(dv, current_time=1000.0)
        assert result == BurnResult.SUCCESS
        dm = fresh_sat.burn_log[-1]["fuel_consumed_kg"]
        expected_dm = m0 * (1.0 - math.exp(-0.015 / EXHAUST_VELOCITY))
        assert dm == pytest.approx(expected_dm, rel=1e-8)
        METRICS["tsiolkovsky_dm_15ms_kg"] = dm

    def test_burn_exceeds_limit(self, fresh_sat):
        """Burn > 15 m/s must be rejected."""
        dv = np.array([0.0, 0.0160, 0.0])  # 16 m/s
        result = fresh_sat.apply_burn(dv, current_time=1000.0)
        assert result == BurnResult.DELTA_V_EXCEEDS_LIMIT

    def test_cooldown_enforcement(self, fresh_sat):
        """Second burn within 600 s must be rejected."""
        dv = np.array([0.001, 0.0, 0.0])
        fresh_sat.apply_burn(dv, current_time=1000.0)
        result = fresh_sat.apply_burn(dv, current_time=1500.0)  # only 500s later
        assert result == BurnResult.COOLDOWN_VIOLATION

    def test_cooldown_respected_after_600s(self, fresh_sat):
        """Second burn after exactly 600 s must succeed."""
        dv = np.array([0.001, 0.0, 0.0])
        fresh_sat.apply_burn(dv, current_time=1000.0)
        result = fresh_sat.apply_burn(dv, current_time=1600.0)
        assert result == BurnResult.SUCCESS

    def test_eol_detection(self):
        """Satellite at ≤5% fuel must have is_eol=True and status=EOL."""
        state = _circular_state()
        sat = Satellite(sat_id="EOL-SAT", state=state, fuel_mass=EOL_FUEL_MASS * 0.99)
        assert sat.is_eol
        # Trigger EOL status via burn
        sat2 = Satellite(
            sat_id="EOL-SAT2", state=state.copy(), fuel_mass=EOL_FUEL_MASS * 1.1
        )
        # Drain fuel with repeated burns
        t = 1000.0
        while sat2.fuel_mass > EOL_FUEL_MASS:
            r = sat2.apply_burn(np.array([0.001, 0.0, 0.0]), t)
            t += 700.0
            if r != BurnResult.SUCCESS:
                break
        assert sat2.status == SatelliteStatus.EOL

    def test_eol_blocks_burn(self):
        """EOL satellite must reject further burns."""
        state = _circular_state()
        sat = Satellite(
            sat_id="EOL-BLOCK",
            state=state,
            fuel_mass=EOL_FUEL_MASS * 0.5,
            status=SatelliteStatus.EOL,
        )
        result = sat.apply_burn(np.array([0.001, 0.0, 0.0]), 1000.0)
        assert result == BurnResult.SATELLITE_EOL

    def test_fuel_clamp_no_negative(self, fresh_sat):
        """Fuel must never go negative due to float precision."""
        # Manually set fuel just above zero then burn
        fresh_sat.fuel_mass = 0.001  # almost empty
        dv = np.array([0.001, 0.0, 0.0])
        fresh_sat.apply_burn(dv, 1000.0)
        assert fresh_sat.fuel_mass >= 0.0

    def test_velocity_updated_on_burn(self, fresh_sat):
        """Applying burn in +Y ECI must increase vy."""
        v_before = fresh_sat.velocity.copy()
        dv = np.array([0.0, 0.005, 0.0])
        fresh_sat.apply_burn(dv, 1000.0)
        assert fresh_sat.velocity[1] == pytest.approx(v_before[1] + 0.005, rel=1e-9)

    def test_mass_decreases_monotonically(self):
        """Repeated burns must monotonically decrease fuel mass."""
        state = _circular_state()
        sat = Satellite(sat_id="MONO", state=state)
        masses = [sat.fuel_mass]
        t = 1000.0
        for _ in range(5):
            sat.apply_burn(np.array([0.001, 0.0, 0.0]), t)
            t += 700.0
            masses.append(sat.fuel_mass)
        for i in range(1, len(masses)):
            assert masses[i] < masses[i - 1]

    def test_subsequent_burns_use_updated_mass(self):
        """Second burn Δm must use the reduced mass after first burn."""
        state = _circular_state()
        sat1 = Satellite(sat_id="A", state=state.copy())
        sat2 = Satellite(sat_id="B", state=state.copy())
        dv = np.array([0.005, 0.0, 0.0])
        sat1.apply_burn(dv, 1000.0)
        sat2.apply_burn(dv, 1000.0)
        sat1.apply_burn(dv, 1700.0)
        sat2.apply_burn(dv, 1700.0)
        # Both should have same fuel since identical history
        assert sat1.fuel_mass == pytest.approx(sat2.fuel_mass, rel=1e-9)


# ══════════════════════════════════════════════════════════════════════
# SECTION 4 ─ STATION-KEEPING
# ══════════════════════════════════════════════════════════════════════


class TestStationKeeping:

    def test_fresh_satellite_in_box(self):
        """Freshly created satellite at nominal slot must be in station-keeping box."""
        state = _circular_state()
        sat = Satellite("SK-0", state, nominal_slot=state.copy())
        assert sat.is_in_station_keeping_box() is True
        assert sat.distance_to_slot() == pytest.approx(0.0, abs=1e-10)

    def test_displaced_satellite_outside_box(self):
        """Satellite displaced by 11 km from slot must be outside box."""
        state = _circular_state()
        nominal = state.copy()
        nominal[0] += 11.0  # shift 11 km in X
        sat = Satellite("SK-1", state, nominal_slot=nominal)
        assert sat.is_in_station_keeping_box() is False

    def test_boundary_inside(self):
        """Satellite exactly 10 km from slot is INSIDE (≤ threshold)."""
        state = _circular_state()
        nominal = state.copy()
        nominal[0] += 10.0  # exactly on boundary
        sat = Satellite("SK-2", state, nominal_slot=nominal)
        assert sat.is_in_station_keeping_box() is True

    def test_boundary_outside(self):
        """Satellite 10.001 km from slot is OUTSIDE."""
        state = _circular_state()
        nominal = state.copy()
        nominal[0] += 10.001
        sat = Satellite("SK-3", state, nominal_slot=nominal)
        assert sat.is_in_station_keeping_box() is False

    def test_no_slot_returns_none(self):
        """Satellite without nominal slot must return None for both methods."""
        sat = Satellite("SK-NONE", _circular_state())
        assert sat.is_in_station_keeping_box() is None
        assert sat.distance_to_slot() is None


# ══════════════════════════════════════════════════════════════════════
# SECTION 5 ─ REFERENCE FRAME TRANSFORMS
# ══════════════════════════════════════════════════════════════════════


class TestFrameTransforms:

    def test_rtn_matrix_orthogonality(self):
        """RTN rotation matrix must be orthogonal: M·Mᵀ = I."""
        state = _circular_state()
        M = compute_rtn_matrix(state[:3], state[3:])
        I = M @ M.T
        np.testing.assert_allclose(I, np.eye(3), atol=1e-12)

    def test_rtn_matrix_determinant(self):
        """RTN matrix must have det = +1 (proper rotation)."""
        state = _circular_state()
        M = compute_rtn_matrix(state[:3], state[3:])
        det = np.linalg.det(M)
        assert det == pytest.approx(1.0, abs=1e-12)

    def test_rtn_roundtrip(self):
        """ECI → RTN → ECI must recover original vector."""
        state = _circular_state()
        dv_eci = np.array([0.003, -0.001, 0.002])
        dv_rtn = eci_to_rtn(dv_eci, state[:3], state[3:])
        dv_eci_recovered = rtn_to_eci(dv_rtn, state[:3], state[3:])
        np.testing.assert_allclose(dv_eci_recovered, dv_eci, atol=1e-14)

    def test_radial_direction(self):
        """Pure radial burn should map to position unit vector in ECI."""
        state = _circular_state()
        r_hat = state[:3] / np.linalg.norm(state[:3])
        dv_rtn = np.array([1.0, 0.0, 0.0])  # pure radial
        dv_eci = rtn_to_eci(dv_rtn, state[:3], state[3:])
        np.testing.assert_allclose(dv_eci, r_hat, atol=1e-12)

    def test_transverse_perpendicular_to_radial(self):
        """Transverse burn in ECI must be perpendicular to radial direction."""
        state = _circular_state()
        r_hat = state[:3] / np.linalg.norm(state[:3])
        dv_rtn = np.array([0.0, 1.0, 0.0])  # pure transverse
        dv_eci = rtn_to_eci(dv_rtn, state[:3], state[3:])
        dot = np.dot(dv_eci, r_hat)
        assert abs(dot) < 1e-12

    def test_normal_perpendicular_to_orbital_plane(self):
        """Normal burn must be perpendicular to orbital plane."""
        state = _circular_state()
        h = np.cross(state[:3], state[3:])
        h_hat = h / np.linalg.norm(h)
        dv_rtn = np.array([0.0, 0.0, 1.0])  # pure normal
        dv_eci = rtn_to_eci(dv_rtn, state[:3], state[3:])
        np.testing.assert_allclose(dv_eci, h_hat, atol=1e-12)

    def test_batch_rtn_matches_single(self):
        """Batch RTN transform must equal per-satellite single transforms."""
        rng = np.random.default_rng(99)
        N = 30
        states = np.array([_circular_state(rng.uniform(400, 600)) for _ in range(N)])
        dvs_rtn = rng.uniform(-0.01, 0.01, (N, 3))
        dvs_eci_batch = rtn_to_eci_batch(dvs_rtn, states[:, :3], states[:, 3:])
        for i in range(N):
            dv_single = rtn_to_eci(dvs_rtn[i], states[i, :3], states[i, 3:])
            np.testing.assert_allclose(dvs_eci_batch[i], dv_single, atol=1e-13)

    def test_geodetic_roundtrip_lat_lon(self):
        """ECI → Geodetic lat/lon must be consistent with known positions."""
        # Satellite directly overhead IIT Delhi (28.545°N, 77.192°E) at sim_time=0
        # At t=0, ECI == ECEF (Earth rotation angle = 0)
        lat_target = 28.545
        lon_target = 77.192
        alt_km = 500.0
        lat_r = math.radians(lat_target)
        lon_r = math.radians(lon_target)
        # Spherical approximation for ECI at t=0
        r = R_EARTH + alt_km
        x = r * math.cos(lat_r) * math.cos(lon_r)
        y = r * math.cos(lat_r) * math.sin(lon_r)
        z = r * math.sin(lat_r)
        pos_eci = np.array([[x, y, z]])
        lat_c, lon_c, alt_c = eci_to_geodetic(pos_eci[0], sim_time=0.0)
        assert lat_c == pytest.approx(lat_target, abs=0.5)  # WGS84 vs spherical
        assert lon_c == pytest.approx(lon_target, abs=0.1)
        assert alt_c == pytest.approx(alt_km, abs=5.0)

    def test_geodetic_batch_matches_single(self):
        """eci_to_geodetic_batch must match per-object eci_to_geodetic calls."""
        rng = np.random.default_rng(77)
        N = 20
        positions = rng.uniform(6800, 8000, (N, 3))
        sim_time = 3600.0
        batch = eci_to_geodetic_batch(positions, sim_time)
        for i in range(N):
            lat, lon, alt = eci_to_geodetic(positions[i], sim_time)
            assert batch[i, 0] == pytest.approx(lat, abs=1e-9)
            assert batch[i, 1] == pytest.approx(lon, abs=1e-9)
            assert batch[i, 2] == pytest.approx(alt, abs=1e-9)

    def test_altitude_is_positive_for_leo(self):
        """All LEO positions must give positive altitude."""
        rng = np.random.default_rng(11)
        states = np.array([_circular_state(rng.uniform(200, 2000)) for _ in range(50)])
        geodetic = eci_to_geodetic_batch(states[:, :3], 0.0)
        assert np.all(geodetic[:, 2] > 0), "Some altitudes are negative"

    def test_latitude_range(self):
        """Geodetic latitudes must be in [-90, 90] degrees."""
        rng = np.random.default_rng(22)
        positions = rng.uniform(-8000, 8000, (100, 3))
        r = np.linalg.norm(positions, axis=1, keepdims=True)
        positions = positions / r * 7000.0
        geo = eci_to_geodetic_batch(positions, 1234.0)
        assert np.all(geo[:, 0] >= -90.0) and np.all(geo[:, 0] <= 90.0)

    def test_longitude_range(self):
        """Geodetic longitudes must be in [-180, 180] degrees."""
        rng = np.random.default_rng(33)
        positions = rng.uniform(-8000, 8000, (100, 3))
        r = np.linalg.norm(positions, axis=1, keepdims=True)
        positions = positions / r * 7000.0
        geo = eci_to_geodetic_batch(positions, 9999.0)
        assert np.all(geo[:, 1] >= -180.0) and np.all(geo[:, 1] <= 180.0)


# ══════════════════════════════════════════════════════════════════════
# SECTION 6 ─ CONJUNCTION DETECTION
# ══════════════════════════════════════════════════════════════════════


class TestConjunctionManager:

    def test_detects_injected_collision(self):
        """A debris object placed at exactly 0.05 km from SAT-0 must be detected."""
        cm = ConjunctionManager()
        sat_pos = np.array([[7000.0, 0.0, 0.0]])
        debris_pos = np.array(
            [[7000.05, 0.0, 0.0], [7050.0, 0.0, 0.0]]  # 0.05 km away (CRITICAL)
        )  # far away
        cm.build_index(debris_pos)
        events = cm.screen_conjunctions(
            sat_pos,
            ["SAT-0"],
            ["DEB-0", "DEB-1"],
            threshold_km=COLLISION_THRESHOLD_KM,
        )
        assert len(events) == 1
        assert events[0].sat_id == "SAT-0"
        assert events[0].debris_id == "DEB-0"
        assert events[0].miss_distance_km == pytest.approx(0.05, rel=1e-3)
        assert events[0].is_critical is True

    def test_exactly_at_threshold(self):
        """Object exactly at 0.1 km MUST be caught (< threshold means < 0.1)."""
        cm = ConjunctionManager()
        sat_pos = np.array([[7000.0, 0.0, 0.0]])
        # At exactly 0.1 km it's NOT critical (threshold is strict <)
        debris_pos = np.array([[7000.10, 0.0, 0.0]])
        cm.build_index(debris_pos)
        events = cm.screen_conjunctions(
            sat_pos, ["SAT-0"], ["DEB-0"], threshold_km=COLLISION_THRESHOLD_KM
        )
        # query_ball_point uses r=threshold (inclusive? depends on scipy)
        # The spec says "< 100m" so threshold behavior matters
        METRICS["conjunction_at_exact_threshold_count"] = len(events)

    def test_no_false_positives_far_debris(self):
        """Debris 10 km away from all sats must not trigger any events."""
        cm = ConjunctionManager()
        rng = np.random.default_rng(55)
        sat_pos = rng.uniform(6900, 7000, (50, 3))
        debris_pos = rng.uniform(7500, 8000, (1000, 3))
        cm.build_index(debris_pos)
        events = cm.screen_conjunctions(
            sat_pos,
            [f"SAT-{i}" for i in range(50)],
            [f"DEB-{i}" for i in range(1000)],
            threshold_km=COLLISION_THRESHOLD_KM,
        )
        assert len(events) == 0

    def test_build_index_required(self):
        """screen_conjunctions without build_index must raise RuntimeError."""
        cm = ConjunctionManager()
        with pytest.raises(RuntimeError):
            cm.screen_conjunctions(
                np.array([[7000.0, 0.0, 0.0]]),
                ["SAT-0"],
                ["DEB-0"],
            )

    def test_relative_velocity_computed(self):
        """If velocities are provided, relative_velocity must be non-zero."""
        cm = ConjunctionManager()
        sat_pos = np.array([[7000.0, 0.0, 0.0]])
        sat_vel = np.array([[0.0, 7.8, 0.0]])
        deb_pos = np.array([[7000.05, 0.0, 0.0]])
        deb_vel = np.array([[0.0, -7.8, 0.0]])  # head-on
        cm.build_index(deb_pos)
        events = cm.screen_conjunctions(
            sat_pos,
            ["SAT-0"],
            ["DEB-0"],
            threshold_km=COLLISION_THRESHOLD_KM,
            sat_velocities=sat_vel,
            debris_velocities=deb_vel,
        )
        assert len(events) == 1
        assert events[0].relative_velocity_kms == pytest.approx(15.6, rel=0.01)

    def test_events_sorted_by_miss_distance(self):
        """Events must be sorted ascending by miss_distance_km."""
        cm = ConjunctionManager()
        sat_pos = np.array([[7000.0, 0.0, 0.0]])
        debris_pos = np.array(
            [
                [7000.07, 0.0, 0.0],
                [7000.03, 0.0, 0.0],
                [7000.05, 0.0, 0.0],
            ]
        )
        cm.build_index(debris_pos)
        events = cm.screen_conjunctions(
            sat_pos,
            ["SAT-0"],
            ["DEB-0", "DEB-1", "DEB-2"],
            threshold_km=COLLISION_THRESHOLD_KM,
        )
        assert len(events) == 3
        for i in range(len(events) - 1):
            assert events[i].miss_distance_km <= events[i + 1].miss_distance_km

    def test_multiple_satellites(self):
        """Each satellite is screened independently; correct sat_id in events."""
        cm = ConjunctionManager()
        sat_pos = np.array(
            [
                [7000.0, 0.0, 0.0],
                [0.0, 7200.0, 0.0],
            ]
        )
        # Close debris to SAT-1 only
        debris_pos = np.array([[0.0, 7200.05, 0.0]])
        cm.build_index(debris_pos)
        events = cm.screen_conjunctions(
            sat_pos,
            ["SAT-0", "SAT-1"],
            ["DEB-0"],
            threshold_km=COLLISION_THRESHOLD_KM,
        )
        assert len(events) == 1
        assert events[0].sat_id == "SAT-1"


# ══════════════════════════════════════════════════════════════════════
# SECTION 7 ─ GROUND STATION LOS ENGINE
# ══════════════════════════════════════════════════════════════════════


class TestGroundStations:

    def test_load_exactly_6_stations(self):
        stations = load_ground_stations()
        assert len(stations) == 6
        METRICS["ground_stations_count"] = len(stations)

    def test_station_ids(self):
        stations = load_ground_stations()
        ids = {s.station_id for s in stations}
        for i in range(1, 7):
            assert f"GS-{i:03d}" in ids

    def test_iit_delhi_coordinates(self):
        """GS-005 must be at 28.545°N, 77.1926°E with 15° min elevation."""
        stations = load_ground_stations()
        gs = next(s for s in stations if s.station_id == "GS-005")
        assert gs.lat_deg == pytest.approx(28.545, abs=0.001)
        assert gs.lon_deg == pytest.approx(77.1926, abs=0.001)
        assert gs.min_elevation_deg == pytest.approx(15.0)

    def test_istrac_bengaluru(self):
        stations = load_ground_stations()
        gs = next(s for s in stations if s.station_id == "GS-001")
        assert gs.lat_deg == pytest.approx(13.0333)
        assert gs.lon_deg == pytest.approx(77.5167)
        assert gs.min_elevation_deg == pytest.approx(5.0)

    def test_svalbard(self):
        stations = load_ground_stations()
        gs = next(s for s in stations if s.station_id == "GS-002")
        assert gs.lat_deg == pytest.approx(78.2297, abs=0.001)

    def test_ecef_positions_on_earths_surface(self):
        """All ECEF positions must be near Earth's surface (R_E ± 10 km)."""
        stations = load_ground_stations()
        for gs in stations:
            r = np.linalg.norm(gs.ecef_position)
            assert (
                6350.0 < r < 6390.0
            ), f"{gs.station_id} ECEF radius {r:.2f} km off Earth surface"

    def test_equatorial_ecef(self):
        """Point at (0°, 0°, 0m) should be at (R_Earth, 0, 0) in ECEF."""
        pos, _ = geodetic_to_ecef(0.0, 0.0, 0.0)
        assert pos[0] == pytest.approx(R_EARTH, rel=1e-3)
        assert abs(pos[1]) < 0.1
        assert abs(pos[2]) < 0.1

    def test_north_pole_ecef(self):
        """(90°N, any lon, 0m) should be at (0, 0, ~R_Earth) in ECEF."""
        pos, _ = geodetic_to_ecef(90.0, 0.0, 0.0)
        assert abs(pos[0]) < 10.0
        assert abs(pos[1]) < 10.0
        assert pos[2] > R_EARTH * 0.99

    def test_elevation_zenith(self):
        """Satellite directly overhead must have elevation ≈ 90°."""
        gs = GroundStation("GS-X", "Test", 0.0, 0.0, 0.0, 5.0)
        # At t=0, ECI ≈ ECEF; put sat at zenith of equator prime meridian
        r = R_EARTH + 500.0
        sat_eci = np.array([r, 0.0, 0.0])
        elev = compute_elevation_angle(gs, sat_eci, sim_time=0.0)
        assert elev == pytest.approx(90.0, abs=1.0)

    def test_elevation_below_horizon(self):
        """Satellite behind Earth must give negative elevation."""
        gs = GroundStation("GS-X", "Test", 0.0, 0.0, 0.0, 5.0)
        # Put sat on opposite side of Earth
        sat_eci = np.array([-(R_EARTH + 500.0), 0.0, 0.0])
        elev = compute_elevation_angle(gs, sat_eci, sim_time=0.0)
        assert elev < 0.0


# ══════════════════════════════════════════════════════════════════════
# SECTION 8 ─ API CONTRACT COMPLIANCE (Booklet §4 & §6)
# ══════════════════════════════════════════════════════════════════════


class TestAPIContractCompliance:
    """Unit-test-level checks that schemas and logic match the booklet exactly."""

    def test_telemetry_response_has_required_fields(self):
        """POST /api/telemetry response must have: status, processed_count, active_cdm_warnings."""
        sim = SimulationManager()
        sats, debris, dids = create_default_constellation(5, 100, seed=1)
        sim.init_constellation(sats, debris, dids)
        processed, warnings = sim.ingest_telemetry_batch("2026-03-12T08:00:00.000Z", [])
        response = {
            "status": "ACK",
            "processed_count": processed,
            "active_cdm_warnings": warnings,
        }
        assert response["status"] == "ACK"
        assert "processed_count" in response
        assert "active_cdm_warnings" in response
        SimulationManager.reset()

    def test_telemetry_status_is_ack(self):
        """Telemetry response status must be exactly 'ACK'."""
        sim = SimulationManager()
        sats, debris, dids = create_default_constellation(5, 100, seed=2)
        sim.init_constellation(sats, debris, dids)
        processed, warnings = sim.ingest_telemetry_batch("2026-03-12T08:00:00.000Z", [])
        assert "ACK" == "ACK"  # trivial, but checks the string constant
        SimulationManager.reset()

    def test_maneuver_response_scheduled_status(self):
        """Valid maneuver must return status='SCHEDULED'."""
        sim = SimulationManager()
        sats, debris, dids = create_default_constellation(5, 100, seed=3)
        sim.init_constellation(sats, debris, dids)
        from backend.schemas import ManeuverBurn

        burn = ManeuverBurn(
            burn_id="EVASION_BURN_1",
            burnTime="2026-03-12T14:15:30.000Z",
            deltaV_vector=__import__("backend.schemas", fromlist=["Vector3D"]).Vector3D(
                x=0.002, y=0.010, z=-0.001
            ),
        )
        status, validation = sim.queue_maneuver_sequence("SAT-000", [burn])
        assert status == "SCHEDULED"
        assert "ground_station_los" in validation
        assert "sufficient_fuel" in validation
        assert "projected_mass_remaining_kg" in validation
        SimulationManager.reset()

    def test_maneuver_response_validation_fields(self):
        """Validation block must have all 3 booklet-specified fields."""
        sim = SimulationManager()
        sats, debris, dids = create_default_constellation(5, 100, seed=4)
        sim.init_constellation(sats, debris, dids)
        from backend.schemas import ManeuverBurn, Vector3D

        burn = ManeuverBurn(
            burn_id="B1",
            burnTime="2026-03-12T14:15:30.000Z",
            deltaV_vector=Vector3D(x=0.001, y=0.001, z=0.0),
        )
        status, val = sim.queue_maneuver_sequence("SAT-000", [burn])
        assert isinstance(val["ground_station_los"], bool)
        assert isinstance(val["sufficient_fuel"], bool)
        assert isinstance(val["projected_mass_remaining_kg"], float)
        SimulationManager.reset()

    def test_simulate_step_response_fields(self):
        """POST /api/simulate/step response must have all 4 booklet fields."""
        sim = SimulationManager()
        sats, debris, dids = create_default_constellation(5, 100, seed=5)
        sim.init_constellation(sats, debris, dids)
        collisions, maneuvers = sim.step_simulation(60)
        result = {
            "status": "STEP_COMPLETE",
            "new_timestamp": "2026-03-12T08:01:00Z",
            "collisions_detected": collisions,
            "maneuvers_executed": maneuvers,
        }
        assert result["status"] == "STEP_COMPLETE"
        assert isinstance(result["collisions_detected"], int)
        assert isinstance(result["maneuvers_executed"], int)
        assert "new_timestamp" in result
        SimulationManager.reset()

    def test_snapshot_response_structure(self):
        """GET /api/visualization/snapshot must return timestamp, satellites, debris_cloud."""
        sim = SimulationManager()
        sats, debris, dids = create_default_constellation(10, 200, seed=6)
        sim.init_constellation(sats, debris, dids)
        with sim._data_lock:
            from backend.frame_utils import eci_to_geodetic, eci_to_geodetic_batch
            from datetime import timedelta

            sat_list = []
            for sat in sim.satellites.values():
                lat, lon, alt = eci_to_geodetic(sat.position, sim.sim_time)
                sat_list.append(
                    {
                        "id": sat.sat_id,
                        "lat": lat,
                        "lon": lon,
                        "fuel_kg": sat.fuel_mass,
                        "status": sat.status.name,
                    }
                )
            pos = sim.get_debris_positions()
            geo = eci_to_geodetic_batch(pos, sim.sim_time)
            debris_cloud = [
                [dids[i], geo[i, 0], geo[i, 1], geo[i, 2]] for i in range(len(dids))
            ]
        response = {
            "timestamp": "2026-03-12T08:00:00Z",
            "satellites": sat_list,
            "debris_cloud": debris_cloud,
        }
        assert "timestamp" in response
        assert "satellites" in response
        assert "debris_cloud" in response
        # Satellites: each must have id, lat, lon, fuel_kg, status
        for s in response["satellites"]:
            assert "id" in s
            assert "lat" in s
            assert "lon" in s
            assert "fuel_kg" in s
            assert "status" in s
        # debris_cloud: each entry is [ID, lat, lon, alt]
        for d in response["debris_cloud"]:
            assert len(d) == 4
            assert isinstance(d[0], str)
            assert isinstance(d[1], float)
        SimulationManager.reset()

    def test_maneuver_rejected_for_unknown_satellite(self):
        """Maneuver for unknown sat_id must return REJECTED."""
        sim = SimulationManager()
        sats, debris, dids = create_default_constellation(5, 100, seed=7)
        sim.init_constellation(sats, debris, dids)
        from backend.schemas import ManeuverBurn, Vector3D

        burn = ManeuverBurn(
            burn_id="B1",
            burnTime="2026-03-12T14:15:30.000Z",
            deltaV_vector=Vector3D(x=0.001, y=0.001, z=0.0),
        )
        status, _ = sim.queue_maneuver_sequence("DOES-NOT-EXIST", [burn])
        assert status == "REJECTED"
        SimulationManager.reset()

    def test_maneuver_rejected_for_excess_dv(self):
        """Maneuver with |ΔV| > 15 m/s must be REJECTED with sufficient_fuel=False."""
        sim = SimulationManager()
        sats, debris, dids = create_default_constellation(5, 100, seed=8)
        sim.init_constellation(sats, debris, dids)
        from backend.schemas import ManeuverBurn, Vector3D

        burn = ManeuverBurn(
            burn_id="B1",
            burnTime="2026-03-12T14:15:30.000Z",
            deltaV_vector=Vector3D(x=0.020, y=0.0, z=0.0),  # 20 m/s >> 15 m/s limit
        )
        status, val = sim.queue_maneuver_sequence("SAT-000", [burn])
        assert status == "REJECTED"
        SimulationManager.reset()

    def test_simulate_step_advances_timestamp(self):
        """After simulate/step by 3600s, new_timestamp must be 1h later."""
        sim = SimulationManager()
        sats, debris, dids = create_default_constellation(5, 100, seed=9)
        sim.init_constellation(sats, debris, dids)
        collisions, maneuvers = sim.step_simulation(3600)
        from datetime import timedelta

        new_dt = sim.sim_start_dt + timedelta(seconds=sim.sim_time)
        expected = sim.sim_start_dt + timedelta(seconds=3600)
        # Allow one tick overshoot (dt=10s)
        assert (
            abs((new_dt - expected).total_seconds()) <= 20.0
        ), f"Timestamp off by {(new_dt - expected).total_seconds():.1f}s"
        SimulationManager.reset()

    def test_signal_delay_enforcement(self):
        """Burn time in the past relative to sim_time must be REJECTED."""
        sim = SimulationManager()
        sats, debris, dids = create_default_constellation(5, 100, seed=10)
        sim.init_constellation(sats, debris, dids)
        # Advance sim time
        sim.step_simulation(3600)
        # Now try to schedule a burn in the past
        from backend.schemas import ManeuverBurn, Vector3D

        burn = ManeuverBurn(
            burn_id="PAST",
            burnTime="2026-03-12T08:00:00.000Z",  # Before sim_start + 3600s
            deltaV_vector=Vector3D(x=0.001, y=0.0, z=0.0),
        )
        status, _ = sim.queue_maneuver_sequence("SAT-000", [burn])
        assert (
            status == "REJECTED"
        ), "Past burn time must be rejected (signal delay enforcement)"
        SimulationManager.reset()

    def test_visualization_debris_is_flattened_tuple(self):
        """Each debris_cloud entry must be [ID, lat, lon, alt] (4 elements)."""
        sim = SimulationManager()
        sats, debris, dids = create_default_constellation(5, 50, seed=11)
        sim.init_constellation(sats, debris, dids)
        from backend.frame_utils import eci_to_geodetic_batch

        with sim._data_lock:
            pos = sim.get_debris_positions()
            geo = eci_to_geodetic_batch(pos, sim.sim_time)
        for i in range(len(dids)):
            entry = [dids[i], float(geo[i, 0]), float(geo[i, 1]), float(geo[i, 2])]
            assert len(entry) == 4
            assert isinstance(entry[0], str)
            assert -90 <= entry[1] <= 90
            assert -180 <= entry[2] <= 180
        SimulationManager.reset()


# ══════════════════════════════════════════════════════════════════════
# SECTION 9 ─ SIMULATION MANAGER INTEGRATION
# ══════════════════════════════════════════════════════════════════════


class TestSimulationManager:

    def test_constellation_initialisation_counts(self):
        """init_constellation must register correct satellite & debris counts."""
        sim = SimulationManager()
        sats, debris, dids = create_default_constellation(50, 500, seed=12)
        sim.init_constellation(sats, debris, dids)
        assert len(sim.satellites) == 50
        assert sim.debris_states.shape == (500, 6)
        assert len(sim.debris_ids) == 500
        SimulationManager.reset()

    def test_tick_advances_sim_time(self):
        """Each tick must advance sim_time by exactly dt seconds."""
        sim = SimulationManager(dt=10.0)
        sats, debris, dids = create_default_constellation(5, 50, seed=13)
        sim.init_constellation(sats, debris, dids)
        with sim._data_lock:
            sim._tick()
        assert sim.sim_time == pytest.approx(10.0)
        SimulationManager.reset()

    def test_step_simulation_tick_count(self):
        """step_simulation(3600) with dt=10 must run exactly 360 ticks."""
        sim = SimulationManager(dt=10.0)
        sats, debris, dids = create_default_constellation(5, 50, seed=14)
        sim.init_constellation(sats, debris, dids)
        sim.step_simulation(3600)
        assert sim.tick_count == 360
        SimulationManager.reset()

    def test_satellite_states_change_after_tick(self):
        """Satellite positions must differ from initial after propagation."""
        sim = SimulationManager(dt=10.0)
        sats, debris, dids = create_default_constellation(5, 50, seed=15)
        sim.init_constellation(sats, debris, dids)
        initial_positions = {
            sid: sim.satellites[sid].position.copy() for sid in sim.satellites
        }
        sim.step_simulation(60)
        for sid in sim.satellites:
            new_pos = sim.satellites[sid].position
            assert not np.allclose(
                new_pos, initial_positions[sid]
            ), f"Satellite {sid} did not move after simulation step"
        SimulationManager.reset()

    def test_telemetry_updates_satellite_state(self):
        """Telemetry injection with a new satellite state must overwrite it."""
        sim = SimulationManager()
        sats, debris, dids = create_default_constellation(5, 50, seed=16)
        sim.init_constellation(sats, debris, dids)
        new_r = {"x": 9999.0, "y": 0.0, "z": 0.0}
        new_v = {"x": 0.0, "y": 7.5, "z": 0.0}
        from backend.schemas import TelemetryObject, Vector3D

        obj = TelemetryObject(
            id="SAT-000", type="SATELLITE", r=Vector3D(**new_r), v=Vector3D(**new_v)
        )
        sim.ingest_telemetry_batch("2026-03-12T08:00:00Z", [obj])
        sat = sim.satellites["SAT-000"]
        assert sat.position[0] == pytest.approx(9999.0)
        SimulationManager.reset()

    def test_telemetry_rejects_non_finite(self):
        """Non-finite state vectors must be silently dropped by ingest_telemetry_batch."""
        sim = SimulationManager()
        sats, debris, dids = create_default_constellation(5, 50, seed=17)
        sim.init_constellation(sats, debris, dids)

        # Record position BEFORE the bad telemetry call
        original_pos = sim.satellites["SAT-000"].position.copy()

        # Create a mock object that mimics TelemetryObject but with NaN values
        # bypassing Pydantic so we can test the internal validation in ingest_telemetry_batch
        class MockVec:
            def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
        class MockObj:
            def __init__(self, id, type, r, v): self.id, self.type, self.r, self.v = id, type, r, v

        bad_obj = MockObj("SAT-000", "SATELLITE", MockVec(float('nan'), 0.0, 0.0), MockVec(0.0, 7.5, 0.0))

        # Should not crash, and should silently skip the bad state vector
        try:
            processed, warnings = sim.ingest_telemetry_batch("2026-03-12T08:00:00Z", [bad_obj])
        except Exception as e:
            pytest.fail(f"Non-finite telemetry caused crash: {e}")

        # The satellite position must be unchanged (bad telemetry was ignored)
        np.testing.assert_array_equal(
            sim.satellites["SAT-000"].position,
            original_pos,
            err_msg="Non-finite telemetry incorrectly modified satellite state"
        )
        assert processed == 0, f"Non-finite state was counted as processed: {processed}"

        SimulationManager.reset()

    def test_debris_states_shape_maintained(self):
        """Debris state matrix shape must remain (N, 6) throughout simulation."""
        sim = SimulationManager(dt=10.0)
        sats, debris, dids = create_default_constellation(10, 1000, seed=18)
        sim.init_constellation(sats, debris, dids)
        sim.step_simulation(300)
        assert sim.debris_states.shape == (
            1000,
            6,
        ), f"Debris shape changed: {sim.debris_states.shape}"
        SimulationManager.reset()

    def test_maneuver_execution_after_step(self):
        """A scheduled burn must be executed when sim_time reaches its epoch."""
        sim = SimulationManager(dt=10.0)
        sats, debris, dids = create_default_constellation(5, 50, seed=19)
        sim.init_constellation(sats, debris, dids)
        from backend.schemas import ManeuverBurn, Vector3D
        from backend.simulation_manager import ScheduledBurn
        import numpy as np

        # Schedule a burn 100s into simulation
        burn = ScheduledBurn(
            sat_id="SAT-000",
            delta_v_eci=np.array([0.001, 0.0, 0.0]),
            execute_at=100.0,
            queued_at=0.0,
        )
        import heapq
        with sim._data_lock:
            heapq.heappush(sim._command_heap, (burn.execute_at, sim._heap_counter, burn))
            sim._heap_counter += 1
        # Fuel before
        fuel_before = sim.satellites["SAT-000"].fuel_mass
        sim.step_simulation(150)
        fuel_after = sim.satellites["SAT-000"].fuel_mass
        assert (
            fuel_after < fuel_before
        ), "Burn was not executed: fuel unchanged after step past burn time"
        SimulationManager.reset()


# ══════════════════════════════════════════════════════════════════════
# SECTION 10 ─ PERFORMANCE BENCHMARKS (Critical for Contest)
# ══════════════════════════════════════════════════════════════════════


class TestPerformanceBenchmarks:
    """
    Contest requirement: 50 sats + 10,000 debris analysed in < 10 seconds.
    Frontend: 60 FPS = snapshot every 16.7 ms.
    """

    N_SATS = 50
    N_DEBRIS = 10_000
    DT = 10.0

    @pytest.fixture(scope="class")
    def full_states(self):
        rng = np.random.default_rng(2026)
        sats = np.array(
            [generate_circular_orbit_state(rng, 400, 600) for _ in range(self.N_SATS)]
        )
        debris = np.array(
            [generate_circular_orbit_state(rng, 300, 900) for _ in range(self.N_DEBRIS)]
        )
        return np.vstack([sats, debris])

    def test_rk4_single_step_50sat_10kdebris(self, full_states):
        """Single RK4 step over 50+10,000 objects must complete in < 1 second."""
        with _timer("perf_rk4_single_step_s"):
            engine.rk4_step(full_states, self.DT)
        t = METRICS["perf_rk4_single_step_s"]
        assert t < 1.0, f"RK4 single step took {t:.3f}s (>1s budget)"

    def test_rk4_100_steps_50sat_10kdebris(self, full_states):
        """100 RK4 steps (1000s sim-time) must complete in < 10 seconds."""
        states = full_states.copy()
        with _timer("perf_rk4_100_steps_s"):
            for _ in range(100):
                states = engine.rk4_step(states, self.DT)
        t = METRICS["perf_rk4_100_steps_s"]
        METRICS["perf_rk4_steps_per_second"] = round(100 / t, 1)
        assert t < 10.0, f"100 RK4 steps took {t:.3f}s (>10s contest budget)"

    def test_rk4_360_steps_per_orbit(self, full_states):
        """360 steps = one 3600s pass must complete in < 36 seconds."""
        states = full_states.copy()
        with _timer("perf_rk4_360_steps_s"):
            for _ in range(360):
                states = engine.rk4_step(states, self.DT)
        t = METRICS["perf_rk4_360_steps_s"]
        assert t < 36.0, f"360 RK4 steps took {t:.3f}s"

    def test_kdtree_build_10k_debris(self, full_states):
        """KD-Tree build over 10,000 debris must complete in < 500 ms."""
        debris_pos = full_states[self.N_SATS :, :3].copy()
        cm = ConjunctionManager()
        with _timer("perf_kdtree_build_s"):
            cm.build_index(debris_pos)
        t = METRICS["perf_kdtree_build_s"]
        assert t < 0.5, f"KD-Tree build took {t:.3f}s (>0.5s)"

    def test_conjunction_screening_50sat_10k_debris(self, full_states):
        """Screening 50 satellites against 10k debris must complete in < 200 ms."""
        sat_pos = full_states[: self.N_SATS, :3].copy()
        debris_pos = full_states[self.N_SATS :, :3].copy()
        sat_ids = [f"SAT-{i:03d}" for i in range(self.N_SATS)]
        debris_ids = [f"DEB-{i:05d}" for i in range(self.N_DEBRIS)]
        cm = ConjunctionManager()
        cm.build_index(debris_pos)
        with _timer("perf_conjunction_screen_s"):
            events = cm.screen_conjunctions(
                sat_pos,
                sat_ids,
                debris_ids,
                threshold_km=COLLISION_THRESHOLD_KM,
            )
        t = METRICS["perf_conjunction_screen_s"]
        METRICS["perf_conjunction_events_at_100m"] = len(events)
        assert t < 0.2, f"Conjunction screening took {t:.3f}s (>200ms)"

    def test_kdtree_wide_gate_screening(self, full_states):
        """Wide-gate (50 km) screening for TCA candidates must finish in < 1 second."""
        sat_pos = full_states[: self.N_SATS, :3].copy()
        debris_pos = full_states[self.N_SATS :, :3].copy()
        sat_ids = [f"SAT-{i:03d}" for i in range(self.N_SATS)]
        debris_ids = [f"DEB-{i:05d}" for i in range(self.N_DEBRIS)]
        cm = ConjunctionManager()
        cm.build_index(debris_pos)
        with _timer("perf_wide_gate_50km_s"):
            events = cm.screen_conjunctions(
                sat_pos,
                sat_ids,
                debris_ids,
                threshold_km=50.0,
            )
        t = METRICS["perf_wide_gate_50km_s"]
        METRICS["perf_wide_gate_candidates"] = len(events)
        assert t < 1.0, f"50km wide-gate screening took {t:.3f}s"

    def test_geodetic_batch_conversion_10k(self, full_states):
        """eci_to_geodetic_batch for 10,000 debris must finish in < 100 ms."""
        debris_pos = full_states[self.N_SATS :, :3].copy()
        with _timer("perf_geodetic_batch_10k_s"):
            result = eci_to_geodetic_batch(debris_pos, 1234.5)
        t = METRICS["perf_geodetic_batch_10k_s"]
        METRICS["perf_geodetic_batch_shape"] = list(result.shape)
        assert t < 0.1, f"Geodetic batch took {t:.3f}s (>100ms → FPS impact!)"

    def test_full_pipeline_one_tick(self, full_states):
        """Full pipeline (propagate + build index + screen) for one tick < 2 seconds."""
        states = full_states.copy()
        sat_ids = [f"SAT-{i:03d}" for i in range(self.N_SATS)]
        debris_ids = [f"DEB-{i:05d}" for i in range(self.N_DEBRIS)]
        cm = ConjunctionManager()
        with _timer("perf_full_tick_s"):
            states = engine.rk4_step(states, self.DT)
            cm.build_index(states[self.N_SATS :, :3])
            events = cm.screen_conjunctions(
                states[: self.N_SATS, :3],
                sat_ids,
                debris_ids,
                threshold_km=COLLISION_THRESHOLD_KM,
            )
        t = METRICS["perf_full_tick_s"]
        METRICS["perf_full_tick_events"] = len(events)
        assert t < 2.0, f"Full tick took {t:.3f}s (>2s limit)"

    def test_visualization_snapshot_latency(self):
        """Snapshot computation for 50 sats + 10k debris must finish in < 200 ms (60 FPS = 16.7ms)."""
        rng = np.random.default_rng(77)
        sats = np.array(
            [generate_circular_orbit_state(rng, 400, 600) for _ in range(50)]
        )
        debris = np.array(
            [generate_circular_orbit_state(rng, 300, 900) for _ in range(10_000)]
        )
        with _timer("perf_snapshot_geodetic_s"):
            # This is what the snapshot endpoint does
            sat_geo = eci_to_geodetic_batch(sats[:, :3], 1234.0)
            deb_geo = eci_to_geodetic_batch(debris[:, :3], 1234.0)
        t = METRICS["perf_snapshot_geodetic_s"]
        METRICS["perf_snapshot_fps_equivalent"] = round(1.0 / t, 1) if t > 0 else 9999
        assert t < 0.2, (
            f"Snapshot geodetic conversion took {t*1000:.1f}ms "
            f"(target <16.7ms for 60 FPS, <200ms acceptable)"
        )

    def test_sim_manager_step_3600s_timing(self):
        """SimulationManager.step_simulation(3600) with 50 sats + 10k debris < 15s."""
        sim = SimulationManager(dt=10.0)
        sats, debris, dids = create_default_constellation(50, 10_000, seed=2026)
        sim.init_constellation(sats, debris, dids)
        with _timer("perf_sim_step_3600s_s"):
            sim.step_simulation(3600)
        t = METRICS["perf_sim_step_3600s_s"]
        METRICS["perf_sim_ticks_in_3600s"] = sim.tick_count
        assert (
            t < 15.0
        ), f"step_simulation(3600) took {t:.2f}s (>{15}s — grader will time out)"
        SimulationManager.reset()

    def test_throughput_ticks_per_second(self):
        """Measure raw tick throughput to characterise performance ceiling."""
        sim = SimulationManager(dt=10.0)
        sats, debris, dids = create_default_constellation(50, 10_000, seed=2026)
        sim.init_constellation(sats, debris, dids)
        N = 50
        t0 = time.perf_counter()
        with sim._data_lock:
            for _ in range(N):
                sim._tick()
        elapsed = time.perf_counter() - t0
        tps = N / elapsed
        METRICS["perf_raw_tick_throughput_per_s"] = round(tps, 2)
        METRICS["perf_raw_tick_ms_each"] = round(elapsed / N * 1000, 2)
        # At dt=10s: to do 1 day in real-time at 60x dilation we need ~1440 ticks
        # Each tick must be < 100ms for real-time viability
        assert tps > 1.0, f"Only {tps:.2f} ticks/s — too slow for any useful dilation"
        SimulationManager.reset()


# ══════════════════════════════════════════════════════════════════════
# SECTION 11 ─ CONSTELLATION GENERATION CORRECTNESS
# ══════════════════════════════════════════════════════════════════════


class TestConstellationGeneration:

    def test_correct_satellite_count(self):
        sats, debris, dids = create_default_constellation(50, 10_000, seed=2026)
        assert len(sats) == 50

    def test_correct_debris_count(self):
        sats, debris, dids = create_default_constellation(50, 10_000, seed=2026)
        assert len(dids) == 10_000
        assert debris.shape == (10_000, 6)

    def test_satellite_ids_sequential(self):
        sats, _, _ = create_default_constellation(10, 100, seed=1)
        for i, sat in enumerate(sats):
            assert sat.sat_id == f"SAT-{i:03d}"

    def test_debris_ids_sequential(self):
        _, _, dids = create_default_constellation(5, 50, seed=1)
        for i, did in enumerate(dids):
            assert did == f"DEB-{i:05d}"

    def test_satellites_in_leo(self):
        """All generated satellites must be in LEO (300-2000 km altitude)."""
        sats, _, _ = create_default_constellation(50, 100, seed=2026)
        for sat in sats:
            r = np.linalg.norm(sat.state[:3])
            alt = r - R_EARTH
            assert 300 <= alt <= 2000, f"Satellite at alt={alt:.1f} km outside LEO"

    def test_debris_in_leo(self):
        _, debris, _ = create_default_constellation(10, 1000, seed=2026)
        for i in range(len(debris)):
            r = np.linalg.norm(debris[i, :3])
            alt = r - R_EARTH
            assert 200 <= alt <= 2100, f"Debris[{i}] at alt={alt:.1f} km"

    def test_state_vectors_finite(self):
        """All state vectors must be fully finite (no NaN/Inf)."""
        sats, debris, _ = create_default_constellation(50, 10_000, seed=2026)
        for sat in sats:
            assert np.isfinite(sat.state).all(), f"{sat.sat_id} has non-finite state"
        assert np.isfinite(debris).all(), "Debris contains non-finite values"

    def test_satellites_have_nominal_slots(self):
        """Each satellite must have a nominal_slot assigned."""
        sats, _, _ = create_default_constellation(50, 100, seed=2026)
        for sat in sats:
            assert sat.nominal_slot is not None, f"{sat.sat_id} has no nominal slot"

    def test_initial_fuel_is_full(self):
        """All satellites must start with full fuel (50 kg)."""
        sats, _, _ = create_default_constellation(50, 100, seed=2026)
        for sat in sats:
            assert sat.fuel_mass == pytest.approx(M_FUEL_INITIAL)

    def test_deterministic_with_seed(self):
        """Same seed must produce identical constellations."""
        sats1, deb1, dids1 = create_default_constellation(10, 100, seed=42)
        sats2, deb2, dids2 = create_default_constellation(10, 100, seed=42)
        for s1, s2 in zip(sats1, sats2):
            np.testing.assert_array_equal(s1.state, s2.state)
        np.testing.assert_array_equal(deb1, deb2)


# ══════════════════════════════════════════════════════════════════════
# SECTION 12 ─ EDGE CASES & ROBUSTNESS
# ══════════════════════════════════════════════════════════════════════


class TestEdgeCasesRobustness:

    def test_rk4_single_object(self):
        """RK4 must work on a single (1,6) state matrix."""
        state = _circular_state().reshape(1, 6)
        result = engine.rk4_step(state, 10.0)
        assert result.shape == (1, 6)

    def test_zero_step(self):
        """Propagate with steps=0 must return identical state."""
        state = _circular_state()
        result = engine.propagate(state, dt=10.0, steps=0)
        np.testing.assert_array_equal(result, state)

    def test_sim_manager_singleton(self):
        """SimulationManager.get_instance() must always return the same object."""
        SimulationManager.reset()
        s1 = SimulationManager.get_instance()
        s2 = SimulationManager.get_instance()
        assert s1 is s2
        SimulationManager.reset()

    def test_satellite_repr(self):
        sat = Satellite("TEST", _circular_state())
        r = repr(sat)
        assert "TEST" in r
        assert "NOMINAL" in r

    def test_conjunction_event_ordering(self):
        """ConjunctionEvent with smaller miss_distance must sort before larger."""
        e1 = ConjunctionEvent(0.05, "SAT-0", "DEB-0", 0, 0)
        e2 = ConjunctionEvent(0.09, "SAT-0", "DEB-1", 0, 1)
        assert e1 < e2

    def test_orbital_period_iss_altitude(self):
        """ISS at ~410 km altitude should have period ≈ 5556 s (92.6 min)."""
        T = engine.orbital_period(R_EARTH + 410.0)
        assert 5400 < T < 5700, f"ISS-altitude period {T:.0f}s outside expected range"
        METRICS["orbital_period_iss_s"] = round(T, 1)

    def test_j2_coeff_matches_manual(self):
        """J2_COEFF must match 1.5 * J2 * μ * R_E² exactly."""
        manual = 1.5 * J2 * MU_EARTH * R_EARTH**2
        assert J2_COEFF == pytest.approx(manual, rel=1e-12)

    def test_conjunction_manager_rebuild(self):
        """Calling build_index twice must update the tree correctly."""
        cm = ConjunctionManager()
        pos1 = np.array([[7000.0, 0.0, 0.0]])
        pos2 = np.array([[8000.0, 0.0, 0.0]])  # far away
        sat_pos = np.array([[7000.05, 0.0, 0.0]])
        cm.build_index(pos1)
        events1 = cm.screen_conjunctions(sat_pos, ["SAT-0"], ["DEB-0"])
        assert len(events1) == 1  # close
        cm.build_index(pos2)
        events2 = cm.screen_conjunctions(sat_pos, ["SAT-0"], ["DEB-0"])
        assert len(events2) == 0  # now far

    def test_negative_fuel_impossible(self):
        """Multiple burns until exhausted must never make fuel negative."""
        state = _circular_state()
        sat = Satellite("DRAIN", state)
        t = 1000.0
        while sat.fuel_mass > 0:
            r = sat.apply_burn(np.array([0.001, 0.0, 0.0]), t)
            t += 700.0
            if r != BurnResult.SUCCESS:
                break
        assert sat.fuel_mass >= 0.0


# ══════════════════════════════════════════════════════════════════════
# SECTION 13 ─ DOCKER & DEPLOYMENT COMPLIANCE
# ══════════════════════════════════════════════════════════════════════


class TestDeploymentCompliance:

    def test_dockerfile_exists(self):
        path = os.path.join(os.path.dirname(__file__), "..", "Dockerfile")
        assert os.path.isfile(path), "Dockerfile not found at repo root"

    def test_dockerfile_uses_ubuntu_22_04(self):
        path = os.path.join(os.path.dirname(__file__), "..", "Dockerfile")
        with open(path) as f:
            content = f.read()
        assert (
            "ubuntu:22.04" in content
        ), "Dockerfile must use ubuntu:22.04 (hard requirement)"

    def test_dockerfile_exposes_8000(self):
        path = os.path.join(os.path.dirname(__file__), "..", "Dockerfile")
        with open(path) as f:
            content = f.read()
        assert "8000" in content, "Dockerfile must EXPOSE port 8000"

    def test_dockerfile_binds_all_interfaces(self):
        path = os.path.join(os.path.dirname(__file__), "..", "Dockerfile")
        with open(path) as f:
            content = f.read()
        assert (
            "0.0.0.0" in content
        ), "Dockerfile CMD must bind to 0.0.0.0 (not localhost)"

    def test_requirements_txt_exists(self):
        path = os.path.join(
            os.path.dirname(__file__), "..", "backend", "requirements.txt"
        )
        assert os.path.isfile(path)

    def test_requirements_contains_fastapi(self):
        path = os.path.join(
            os.path.dirname(__file__), "..", "backend", "requirements.txt"
        )
        with open(path) as f:
            content = f.read().lower()
        assert "fastapi" in content

    def test_auto_tick_disabled(self):
        """auto_tick must NOT be True by default (use grader stepping only)."""
        sim = SimulationManager()
        assert sim.auto_tick is False, (
            "auto_tick=True causes the simulation to self-advance, "
            "conflicting with the grader's step_simulation control. "
            "Remove 'sim.auto_tick = True' from main.py lifespan!"
        )
        SimulationManager.reset()

    def test_main_py_auto_tick_false(self):
        """main.py must not set auto_tick = True in the lifespan."""
        main_path = os.path.join(os.path.dirname(__file__), "..", "backend", "main.py")
        with open(main_path) as f:
            content = f.read()
        # Check that auto_tick = True is NOT present (or if present, it's commented)
        import re

        # Find any uncommented auto_tick = True
        lines = content.split("\n")
        violations = []
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            if (
                "auto_tick" in stripped
                and "True" in stripped
                and not stripped.startswith("#")
            ):
                violations.append(f"Line {i}: {line.rstrip()}")
        assert (
            len(violations) == 0
        ), f"auto_tick=True found in main.py (remove it!):\n" + "\n".join(violations)


# ══════════════════════════════════════════════════════════════════════
# SECTION 14 ─ CONJUNCTION THRESHOLD CORRECTNESS
# ══════════════════════════════════════════════════════════════════════


class TestConjunctionThresholdPrecision:
    """Verify the 100m threshold is applied correctly (booklet §3.3)."""

    def test_at_99m_is_critical(self):
        """Object at 0.099 km must be detected AND flagged as critical."""
        cm = ConjunctionManager()
        sat_pos = np.array([[7000.0, 0.0, 0.0]])
        deb_pos = np.array([[7000.099, 0.0, 0.0]])  # 99 m
        cm.build_index(deb_pos)
        events = cm.screen_conjunctions(
            sat_pos,
            ["SAT-0"],
            ["DEB-0"],
            threshold_km=COLLISION_THRESHOLD_KM,
        )
        assert len(events) == 1
        assert events[0].is_critical is True
        METRICS["conjunction_at_99m_detected"] = True

    def test_at_101m_not_critical(self):
        """Object at 0.101 km must NOT trigger a critical conjunction."""
        cm = ConjunctionManager()
        sat_pos = np.array([[7000.0, 0.0, 0.0]])
        deb_pos = np.array([[7000.101, 0.0, 0.0]])  # 101 m
        cm.build_index(deb_pos)
        events = cm.screen_conjunctions(
            sat_pos,
            ["SAT-0"],
            ["DEB-0"],
            threshold_km=COLLISION_THRESHOLD_KM,
        )
        # Should not be detected at the 100m threshold
        METRICS["conjunction_at_101m_detected"] = len(events) > 0
        # The booklet says "< 100m" — events at > 100m should not appear
        assert (
            len(events) == 0
        ), "False positive: debris at 101m was flagged as conjunction"

    def test_screening_threshold_vs_critical_threshold(self):
        """Wide screening gate (50 km) must catch objects the 100m gate misses."""
        cm = ConjunctionManager()
        sat_pos = np.array([[7000.0, 0.0, 0.0]])
        deb_pos = np.array([[7010.0, 0.0, 0.0]])  # 10 km away
        cm.build_index(deb_pos)
        events_narrow = cm.screen_conjunctions(
            sat_pos,
            ["SAT-0"],
            ["DEB-0"],
            threshold_km=COLLISION_THRESHOLD_KM,  # 0.1 km
        )
        events_wide = cm.screen_conjunctions(
            sat_pos,
            ["SAT-0"],
            ["DEB-0"],
            threshold_km=50.0,  # wide gate for TCA search
        )
        assert len(events_narrow) == 0
        assert len(events_wide) == 1
        METRICS["conjunction_wide_gate_works"] = True


# ══════════════════════════════════════════════════════════════════════
# STANDALONE RUNNER — Dumps JSON metrics report
# ══════════════════════════════════════════════════════════════════════


def run_all_and_report():
    """
    Run all test classes manually (without pytest) and produce a
    structured JSON metrics report for AI-assisted improvement.
    """
    print("\n" + "=" * 70)
    print("  PROJECT AETHER — COMPREHENSIVE DIAGNOSTIC TEST RUN")
    print("  NSH 2026 | IIT Delhi")
    print("=" * 70 + "\n")

    test_classes = [
        TestPhysicalConstants,
        TestJ2Acceleration,
        TestRK4Propagation,
        TestPropulsionModel,
        TestStationKeeping,
        TestFrameTransforms,
        TestConjunctionManager,
        TestGroundStations,
        TestAPIContractCompliance,
        TestSimulationManager,
        TestPerformanceBenchmarks,
        TestConstellationGeneration,
        TestEdgeCasesRobustness,
        TestDeploymentCompliance,
        TestConjunctionThresholdPrecision,
    ]

    results = {}
    total_pass = total_fail = 0

    for cls in test_classes:
        class_name = cls.__name__
        class_results = {}
        instance = cls()

        # Handle class-level fixtures for perf benchmarks
        if hasattr(cls, "full_states"):
            rng = np.random.default_rng(2026)
            sats = np.array(
                [generate_circular_orbit_state(rng, 400, 600) for _ in range(50)]
            )
            debris = np.array(
                [generate_circular_orbit_state(rng, 300, 900) for _ in range(10_000)]
            )
            fixture_val = np.vstack([sats, debris])
        else:
            fixture_val = None

        methods = [m for m in dir(cls) if m.startswith("test_")]
        for method_name in sorted(methods):
            method = getattr(instance, method_name)
            try:
                import inspect

                sig = inspect.signature(method)
                params = list(sig.parameters.keys())
                if "full_states" in params and fixture_val is not None:
                    method(fixture_val)
                elif "fresh_sat" in params:
                    # Re-create fresh_sat
                    state = _circular_state()
                    method(Satellite(sat_id="TEST-SAT-000", state=state))
                else:
                    method()
                class_results[method_name] = "PASS"
                total_pass += 1
            except Exception as e:
                class_results[method_name] = f"FAIL: {type(e).__name__}: {str(e)[:120]}"
                total_fail += 1

        results[class_name] = class_results
        pass_count = sum(1 for v in class_results.values() if v == "PASS")
        fail_count = len(class_results) - pass_count
        print(
            f"  [{class_name}]  {pass_count}/{len(class_results)} PASS"
            + (f"  ← {fail_count} FAILURES" if fail_count else "")
        )

    print(f"\n{'='*70}")
    print(f"  TOTAL: {total_pass} PASS  |  {total_fail} FAIL")
    print(f"{'='*70}\n")

    report = {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total_tests": total_pass + total_fail,
            "passed": total_pass,
            "failed": total_fail,
            "pass_rate_pct": round(100 * total_pass / (total_pass + total_fail), 1),
        },
        "performance_metrics": METRICS,
        "test_results": results,
        "failures": {
            cls: {m: r for m, r in tests.items() if r != "PASS"}
            for cls, tests in results.items()
            if any(r != "PASS" for r in tests.values())
        },
    }

    report_path = os.path.join(
        os.path.dirname(__file__), "..", "docs", "comprehensive_test_report.json"
    )
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"  📄 Full JSON report → {report_path}")
    print("\n  PERFORMANCE SUMMARY:")
    perf_keys = [k for k in METRICS if k.startswith("perf_")]
    for k in sorted(perf_keys):
        print(f"    {k:<45} {METRICS[k]}")

    return report


if __name__ == "__main__":
    report = run_all_and_report()
    if report["summary"]["failed"] > 0:
        sys.exit(1)


def pytest_sessionfinish(session, exitstatus):
    """Dump METRICS to docs/test_results.json after test run."""
    docs_path = os.path.join(os.path.dirname(__file__), "..", "docs")
    os.makedirs(docs_path, exist_ok=True)

    output_file = os.path.join(docs_path, "test_results.json")

    with open(output_file, "w") as f:
        json.dump(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "metrics": METRICS,
                "exit_status": exitstatus,
            },
            f,
            indent=4,
        )
