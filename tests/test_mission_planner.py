"""
Project AETHER – Mission Planner Verification Suite
=====================================================

Tests covering Phase 5 modules:
  1. Ground Station CSV loading & ECEF positions
  2. Elevation angle computation
  3. LOS window detection
  4. Shadow Propagator (MissionPropagator)
  5. Risk Registry
  6. Mission Planner Δv computation
  7. End-to-end maneuver generation
  8. Performance benchmark

Run:  python -m pytest tests/test_mission_planner.py -v
"""

import math
import os
import sys
import time

import numpy as np
import pytest

# Ensure project root is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.constants import (
    MU_EARTH,
    R_EARTH,
    COLLISION_THRESHOLD_KM,
    MAX_DELTA_V_KMS,
    SIGNAL_DELAY_S,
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
from backend.mission_propagator import MissionPropagator, RiskEntry, RiskRegistry
from backend.mission_planner import MissionPlanner
from backend.physics_engine import OrbitalMechanics


# ──────────────────────────────────────────────────────────────────────
#  1. Ground Station CSV Loading
# ──────────────────────────────────────────────────────────────────────


class TestGroundStationLoading:
    def test_load_count(self):
        """CSV must contain exactly 6 ground stations."""
        stations = load_ground_stations()
        assert len(stations) == 6

    def test_station_ids(self):
        """Station IDs must be GS-001 through GS-006."""
        stations = load_ground_stations()
        ids = [gs.station_id for gs in stations]
        for i in range(1, 7):
            assert f"GS-{i:03d}" in ids

    def test_bengaluru(self):
        """Verify ISTRAC Bengaluru coordinates."""
        stations = load_ground_stations()
        gs = next(s for s in stations if s.station_id == "GS-001")
        assert gs.lat_deg == pytest.approx(13.0333)
        assert gs.lon_deg == pytest.approx(77.5167)
        assert gs.elevation_m == pytest.approx(820.0)
        assert gs.min_elevation_deg == pytest.approx(5.0)

    def test_ecef_positions_nonzero(self):
        """All stations must have non-zero ECEF positions."""
        stations = load_ground_stations()
        for gs in stations:
            assert np.linalg.norm(gs.ecef_position) > 6000.0  # > Earth radius


# ──────────────────────────────────────────────────────────────────────
#  2. ECEF Conversion
# ──────────────────────────────────────────────────────────────────────


class TestGeodeticToECEF:
    def test_equator_prime_meridian(self):
        """A point at (0°, 0°, 0 km) should be on +X axis at ~R_Earth."""
        pos, normal = geodetic_to_ecef(0.0, 0.0, 0.0)
        assert pos[0] == pytest.approx(R_EARTH, rel=1e-3)
        assert abs(pos[1]) < 1.0
        assert abs(pos[2]) < 1.0

    def test_north_pole(self):
        """North pole should be on +Z axis."""
        pos, normal = geodetic_to_ecef(90.0, 0.0, 0.0)
        assert abs(pos[0]) < 1.0
        assert abs(pos[1]) < 1.0
        assert pos[2] > 6300.0  # slightly less than R_Earth due to flattening


# ──────────────────────────────────────────────────────────────────────
#  3. Elevation Angle
# ──────────────────────────────────────────────────────────────────────


class TestElevationAngle:
    def test_satellite_directly_overhead(self):
        """A satellite directly above a station should have ~90° elevation."""
        # Station at equator, prime meridian
        gs = GroundStation(
            station_id="TEST",
            name="Test",
            lat_deg=0.0,
            lon_deg=0.0,
            elevation_m=0.0,
            min_elevation_deg=5.0,
        )
        # Satellite directly above at r = R_Earth + 500 km, sim_time = 0
        # At t=0, ECI X axis aligns with ECEF X axis (no rotation)
        sat_pos = np.array([R_EARTH + 500.0, 0.0, 0.0])
        elev = compute_elevation_angle(gs, sat_pos, sim_time=0.0)
        assert elev > 80.0  # Should be close to 90°

    def test_satellite_below_horizon(self):
        """A satellite on the opposite side of Earth should be below horizon."""
        gs = GroundStation(
            station_id="TEST",
            name="Test",
            lat_deg=0.0,
            lon_deg=0.0,
            elevation_m=0.0,
            min_elevation_deg=5.0,
        )
        # Satellite on opposite side of Earth
        sat_pos = np.array([-(R_EARTH + 500.0), 0.0, 0.0])
        elev = compute_elevation_angle(gs, sat_pos, sim_time=0.0)
        assert elev < 0.0


# ──────────────────────────────────────────────────────────────────────
#  4. Visibility
# ──────────────────────────────────────────────────────────────────────


class TestVisibility:
    def test_overhead_is_visible(self):
        """A satellite overhead should be visible."""
        stations = load_ground_stations()
        # Place satellite above Bengaluru (roughly)
        # Bengaluru lat=13.0333, lon=77.5167
        # At t=0, we need ECI coords that map to ECEF above Bengaluru
        lat, lon = math.radians(13.0333), math.radians(77.5167)
        r = R_EARTH + 500.0
        # ECEF position above Bengaluru
        x_ecef = r * math.cos(lat) * math.cos(lon)
        y_ecef = r * math.cos(lat) * math.sin(lon)
        z_ecef = r * math.sin(lat)
        # At t=0, ECI = ECEF (no rotation)
        sat_eci = np.array([x_ecef, y_ecef, z_ecef])
        visible = find_visible_stations(sat_eci, 0.0, stations)
        # Should see at least Bengaluru (GS-001)
        assert len(visible) >= 1


# ──────────────────────────────────────────────────────────────────────
#  5. Risk Registry
# ──────────────────────────────────────────────────────────────────────


class TestRiskRegistry:
    def test_sorted_by_tca(self):
        """Entries must be sorted by TCA after finalize."""
        reg = RiskRegistry()
        reg.add(RiskEntry(
            tca_epoch=1000.0, sat_id="SAT-001", debris_id="DEB-00001",
            miss_distance_km=0.05, sat_index=0, debris_index=1,
        ))
        reg.add(RiskEntry(
            tca_epoch=500.0, sat_id="SAT-002", debris_id="DEB-00002",
            miss_distance_km=0.08, sat_index=1, debris_index=2,
        ))
        reg.add(RiskEntry(
            tca_epoch=800.0, sat_id="SAT-003", debris_id="DEB-00003",
            miss_distance_km=0.03, sat_index=2, debris_index=3,
        ))
        reg.finalize()

        assert len(reg) == 3
        assert reg.entries[0].tca_epoch == 500.0
        assert reg.entries[1].tca_epoch == 800.0
        assert reg.entries[2].tca_epoch == 1000.0

    def test_dedup(self):
        """Duplicate (sat_id, debris_id) pairs should be ignored."""
        reg = RiskRegistry()
        reg.add(RiskEntry(
            tca_epoch=100.0, sat_id="SAT-001", debris_id="DEB-00001",
            miss_distance_km=0.05, sat_index=0, debris_index=1,
        ))
        reg.add(RiskEntry(
            tca_epoch=200.0, sat_id="SAT-001", debris_id="DEB-00001",
            miss_distance_km=0.03, sat_index=0, debris_index=1,
        ))
        reg.finalize()
        assert len(reg) == 1


# ──────────────────────────────────────────────────────────────────────
#  6. Shadow Propagator Detection
# ──────────────────────────────────────────────────────────────────────


class TestMissionPropagator:
    def test_planted_collision_detected(self):
        """A debris object on an intersecting orbit must be detected."""
        # Create a satellite in circular equatorial orbit
        r_sat = R_EARTH + 500.0
        v_sat = math.sqrt(MU_EARTH / r_sat)
        sat_state = np.array([[r_sat, 0.0, 0.0, 0.0, v_sat, 0.0]])

        # Place debris very close with slightly different velocity
        # This will cause a close approach within a few orbits
        deb_state = np.array([[r_sat + 0.02, 0.005, 0.0, -0.001, v_sat, 0.0]])

        prop = MissionPropagator()
        registry = prop.run_lookahead(
            sat_states=sat_state,
            debris_states=deb_state,
            sat_ids=["SAT-TEST"],
            debris_ids=["DEB-TEST"],
            current_sim_time=0.0,
            horizon_s=600.0,  # short horizon for speed
            step_s=10.0,
        )

        # Should detect at least one close approach
        assert len(registry) >= 1
        assert registry.entries[0].sat_id == "SAT-TEST"
        assert registry.entries[0].debris_id == "DEB-TEST"

    def test_no_false_detection(self):
        """Widely separated objects should not generate risks."""
        r_sat = R_EARTH + 500.0
        v_sat = math.sqrt(MU_EARTH / r_sat)
        sat_state = np.array([[r_sat, 0.0, 0.0, 0.0, v_sat, 0.0]])

        # Debris in a completely different orbit
        r_deb = R_EARTH + 800.0
        v_deb = math.sqrt(MU_EARTH / r_deb)
        deb_state = np.array([[0.0, r_deb, 0.0, -v_deb, 0.0, 0.0]])

        prop = MissionPropagator()
        registry = prop.run_lookahead(
            sat_states=sat_state,
            debris_states=deb_state,
            sat_ids=["SAT-TEST"],
            debris_ids=["DEB-FAR"],
            current_sim_time=0.0,
            horizon_s=600.0,
            step_s=10.0,
        )

        # The 300 km altitude difference should prevent any triggers
        assert len(registry) == 0


# ──────────────────────────────────────────────────────────────────────
#  7. Evasion Δv Computation
# ──────────────────────────────────────────────────────────────────────


class TestEvasionDv:
    def test_dv_within_limits(self):
        """Computed Δv must be within [1 m/s, 10 m/s] range."""
        dv = MissionPlanner._compute_evasion_dv(
            miss_distance_km=0.05,
            r_mag=R_EARTH + 500.0,
            mean_motion=math.sqrt(MU_EARTH / (R_EARTH + 500.0)**3),
            time_to_tca=3600.0,
        )
        # Should be between 0.001 and 0.010 km/s
        assert 0.001 <= dv <= 0.010

    def test_never_exceeds_max(self):
        """Δv must never exceed the per-burn 15 m/s limit."""
        dv = MissionPlanner._compute_evasion_dv(
            miss_distance_km=0.001,
            r_mag=R_EARTH + 500.0,
            mean_motion=math.sqrt(MU_EARTH / (R_EARTH + 500.0)**3),
            time_to_tca=1.0,  # Very short time → high required Δv
        )
        assert dv <= MAX_DELTA_V_KMS


# ──────────────────────────────────────────────────────────────────────
#  8. Blind Zone Strategy
# ──────────────────────────────────────────────────────────────────────


class TestBlindZone:
    def test_find_last_pass(self):
        """Should find the latest window before the target time."""
        windows = [
            LOSWindow(station_id="GS-001", start_time=100.0, end_time=200.0),
            LOSWindow(station_id="GS-002", start_time=400.0, end_time=500.0),
            LOSWindow(station_id="GS-003", start_time=800.0, end_time=900.0),
        ]

        # Target at 850 → last upload window should be GS-002 (ends 500 < 840)
        result = find_last_pass_before(850.0, windows, signal_delay_s=10.0)
        assert result is not None
        assert result.station_id == "GS-003"

    def test_no_window_available(self):
        """Should return None if no window is before the target."""
        windows = [
            LOSWindow(station_id="GS-001", start_time=1000.0, end_time=1100.0),
        ]
        result = find_last_pass_before(500.0, windows, signal_delay_s=10.0)
        assert result is None


# ──────────────────────────────────────────────────────────────────────
#  9. Performance Benchmark
# ──────────────────────────────────────────────────────────────────────


class TestPerformance:
    @pytest.mark.slow
    def test_lookahead_under_10s(self):
        """Full 24h lookahead with 50 sats + 10k debris must complete < 10s."""
        rng = np.random.default_rng(2026)

        # Generate 50 satellite states
        from backend.simulation_manager import generate_circular_orbit_state
        sat_states = np.array(
            [generate_circular_orbit_state(rng, 400, 600) for _ in range(50)],
            dtype=np.float64,
        )
        sat_ids = [f"SAT-{i:03d}" for i in range(50)]

        # Generate 10k debris states
        debris_states = np.array(
            [generate_circular_orbit_state(rng, 300, 900) for _ in range(10_000)],
            dtype=np.float64,
        )
        debris_ids = [f"DEB-{i:05d}" for i in range(10_000)]

        prop = MissionPropagator()

        t_start = time.perf_counter()
        registry = prop.run_lookahead(
            sat_states=sat_states,
            debris_states=debris_states,
            sat_ids=sat_ids,
            debris_ids=debris_ids,
            current_sim_time=0.0,
            horizon_s=86400.0,
            step_s=60.0,
        )
        elapsed = time.perf_counter() - t_start

        print(f"\n    Lookahead: {elapsed:.2f}s, {len(registry)} risks detected")
        assert elapsed < 10.0, f"Lookahead took {elapsed:.2f}s, exceeds 10s target"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
