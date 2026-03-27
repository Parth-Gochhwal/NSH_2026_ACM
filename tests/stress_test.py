"""
Project AETHER – 10,000-Object Stress Test
============================================

Validates that the physics engine can propagate 50 satellites + 10,000
debris objects and run conjunction screening at each step within an
acceptable wall-clock time.

Run:  python tests/stress_test.py
"""

import math
import sys
import os
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.constants import MU_EARTH, COLLISION_THRESHOLD_KM
from backend.physics_engine import OrbitalMechanics
from backend.conjunction_manager import ConjunctionManager


def generate_circular_orbit_state(
    rng: np.random.Generator,
    alt_min_km: float = 400.0,
    alt_max_km: float = 800.0,
    r_earth: float = 6378.137,
) -> np.ndarray:
    """Generate a random circular orbit state vector."""
    alt = rng.uniform(alt_min_km, alt_max_km)
    r = r_earth + alt
    v = math.sqrt(MU_EARTH / r)

    # Random inclination and RAAN
    inc = rng.uniform(0, math.pi)
    raan = rng.uniform(0, 2 * math.pi)
    nu = rng.uniform(0, 2 * math.pi)  # true anomaly

    # Position in orbital plane
    x_orb = r * math.cos(nu)
    y_orb = r * math.sin(nu)

    # Velocity in orbital plane (circular)
    vx_orb = -v * math.sin(nu)
    vy_orb = v * math.cos(nu)

    # Rotation matrices: R3(-RAAN) · R1(-inc)
    ci, si = math.cos(inc), math.sin(inc)
    co, so = math.cos(raan), math.sin(raan)

    # Position in ECI
    x = (co * x_orb - so * ci * y_orb)
    y = (so * x_orb + co * ci * y_orb)
    z = (si * y_orb)

    # Velocity in ECI
    vx = (co * vx_orb - so * ci * vy_orb)
    vy = (so * vx_orb + co * ci * vy_orb)
    vz = (si * vy_orb)

    return np.array([x, y, z, vx, vy, vz])


def main():
    print("=" * 60)
    print("  Project AETHER - Stress Test")
    print("  50 satellites + 10,000 debris objects")
    print("=" * 60)

    rng = np.random.default_rng(2026)

    N_SAT = 50
    N_DEBRIS = 10_000
    N_STEPS = 100
    DT = 10.0  # seconds

    # ── Generate states ──────────────────────────────────────────
    print(f"\n[1/4] Generating {N_SAT} satellite + {N_DEBRIS} debris states...")
    t0 = time.perf_counter()

    sat_states = np.array([
        generate_circular_orbit_state(rng, 400, 600)
        for _ in range(N_SAT)
    ])
    debris_states = np.array([
        generate_circular_orbit_state(rng, 300, 900)
        for _ in range(N_DEBRIS)
    ])

    sat_ids = [f"SAT-{i:03d}" for i in range(N_SAT)]
    debris_ids = [f"DEB-{i:05d}" for i in range(N_DEBRIS)]

    t_gen = time.perf_counter() - t0
    print(f"      Done in {t_gen:.3f}s")

    # ── Propagation benchmark ────────────────────────────────────
    print(f"\n[2/4] Propagating all objects for {N_STEPS} RK4 steps (dt={DT}s)...")
    t0 = time.perf_counter()

    all_states = np.vstack([sat_states, debris_states])  # (N_SAT + N_DEBRIS, 6)
    engine = OrbitalMechanics()

    for step in range(N_STEPS):
        all_states = engine.rk4_step(all_states, DT)

    t_prop = time.perf_counter() - t0
    print(f"      Done in {t_prop:.3f}s  ({N_STEPS * (N_SAT + N_DEBRIS)} state updates)")

    sat_states_final = all_states[:N_SAT]
    debris_states_final = all_states[N_SAT:]

    # ── Conjunction screening benchmark ──────────────────────────
    print(f"\n[3/4] Running conjunction screening (threshold = {COLLISION_THRESHOLD_KM} km)...")
    t0 = time.perf_counter()

    cm = ConjunctionManager()
    cm.build_index(debris_states_final[:, :3])
    events = cm.screen_conjunctions(
        sat_states_final[:, :3],
        sat_ids,
        debris_ids,
        threshold_km=COLLISION_THRESHOLD_KM,
    )

    t_conj = time.perf_counter() - t0
    print(f"      Done in {t_conj:.3f}s  ({len(events)} events detected)")

    # ── Full pipeline benchmark (propagate + screen at each step) ─
    print(f"\n[4/4] Full pipeline: propagate + screen × {N_STEPS} steps...")
    all_states2 = np.vstack([sat_states, debris_states]).copy()
    t0 = time.perf_counter()

    total_events = 0
    for step in range(N_STEPS):
        all_states2 = engine.rk4_step(all_states2, DT)
        cm.build_index(all_states2[N_SAT:, :3])
        evts = cm.screen_conjunctions(
            all_states2[:N_SAT, :3],
            sat_ids,
            debris_ids,
            threshold_km=COLLISION_THRESHOLD_KM,
        )
        total_events += len(evts)

    t_full = time.perf_counter() - t0
    print(f"      Done in {t_full:.3f}s  ({total_events} total events)")

    # ── Summary ──────────────────────────────────────────────────
    total = t_gen + t_prop + t_conj + t_full
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)
    print(f"  State generation      : {t_gen:8.3f}s")
    print(f"  Propagation only      : {t_prop:8.3f}s")
    print(f"  Single screening      : {t_conj:8.3f}s")
    print(f"  Full pipeline (100x)  : {t_full:8.3f}s")
    print(f"  ----------------------------------")
    print(f"  TOTAL                 : {total:8.3f}s")
    print()

    if t_full < 60.0:
        print("  PASS - Full pipeline completed within 60s budget")
    else:
        print("  FAIL - Full pipeline exceeded 60s budget")

    return 0 if t_full < 60.0 else 1


if __name__ == "__main__":
    sys.exit(main())
