"""
Project AETHER Framework – Physical & Operational Constants
============================================================

Central repository of all constants used by the orbital mechanics engine.
All values are in **km / kg / s** unless explicitly noted otherwise.

Reference Frame : Earth-Centered Inertial (ECI), J2000 Epoch
Unit Convention : position → km, velocity → km/s, mass → kg, time → s

Author  : Team Win.exe
Hackathon: National Space Hackathon 2026
"""

from __future__ import annotations

# ──────────────────────────────────────────────────────────────────────
#  Gravitational & Planetary Constants
# ──────────────────────────────────────────────────────────────────────

MU_EARTH: float = 398600.4418
"""Earth's standard gravitational parameter  [km³/s²]."""

R_EARTH: float = 6378.137
"""Earth's equatorial radius (WGS-84)  [km]."""

J2: float = 1.08263e-3
"""Second zonal harmonic coefficient of Earth's gravitational field (dimensionless)."""

# ──────────────────────────────────────────────────────────────────────
#  Propulsion Constants
# ──────────────────────────────────────────────────────────────────────

G0_MS2: float = 9.80665
"""Standard gravitational acceleration at sea level  [m/s²]."""

G0: float = G0_MS2 / 1000.0
"""Standard gravitational acceleration at sea level  [km/s²].
Derived from G0_MS2 for consistent km-based unit system."""

ISP: float = 300.0
"""Specific impulse of the mono-propellant thruster  [s]."""

EXHAUST_VELOCITY: float = ISP * G0
"""Effective exhaust velocity  [km/s].  Ve = Isp · g₀."""

# ──────────────────────────────────────────────────────────────────────
#  Spacecraft Mass Budget
# ──────────────────────────────────────────────────────────────────────

M_DRY: float = 500.0
"""Satellite dry mass (structural + payload)  [kg]."""

M_FUEL_INITIAL: float = 50.0
"""Initial propellant mass at beginning of life  [kg]."""

M_WET_INITIAL: float = M_DRY + M_FUEL_INITIAL
"""Total initial wet mass  [kg]."""

# ──────────────────────────────────────────────────────────────────────
#  Operational Constraints
# ──────────────────────────────────────────────────────────────────────

COLLISION_THRESHOLD_KM: float = 0.1
"""Critical conjunction distance  [km]  (= 100 m).
A conjunction event is flagged when Euclidean distance falls below this."""

STATION_KEEPING_RADIUS_KM: float = 10.0
"""Station-keeping bounding-box radius  [km].
A satellite is 'nominal' if within this distance of its assigned slot."""

THRUSTER_COOLDOWN_S: float = 600.0
"""Mandatory thermal cooldown between consecutive burns  [s]."""

MAX_DELTA_V_KMS: float = 0.015
"""Maximum impulsive Δv per burn  [km/s]  (= 15 m/s)."""

MAX_DELTA_V_MS: float = 15.0
"""Maximum impulsive Δv per burn  [m/s]  (convenience alias)."""

EOL_FUEL_FRACTION: float = 0.05
"""End-of-Life fuel threshold (fraction of initial propellant).
When remaining fuel ≤ this fraction × M_FUEL_INITIAL, the satellite
must be deorbited to a graveyard orbit."""

EOL_FUEL_MASS: float = EOL_FUEL_FRACTION * M_FUEL_INITIAL
"""Absolute EOL fuel threshold  [kg]."""

# ──────────────────────────────────────────────────────────────────────
#  Communication & Signal Constants
# ──────────────────────────────────────────────────────────────────────

SIGNAL_DELAY_S: float = 10.0
"""Hard-coded one-way signal delay for any maneuver command  [s].
A burn cannot be scheduled earlier than sim_time + SIGNAL_DELAY_S."""

# ──────────────────────────────────────────────────────────────────────
#  Mission Planner Constants
# ──────────────────────────────────────────────────────────────────────

LOOKAHEAD_HORIZON_S: float = 86400.0
"""Shadow propagator look-ahead horizon  [s]  (= 24 hours)."""

LOOKAHEAD_STEP_S: float = 60.0
"""Shadow propagator time step  [s]."""

EVASION_MIN_DV_KMS: float = 0.001
"""Minimum Transverse Δv for an evasion burn  [km/s]  (= 1 m/s)."""

EVASION_MAX_DV_KMS: float = 0.010
"""Maximum Transverse Δv for an evasion burn  [km/s]  (= 10 m/s).
Kept below the 15 m/s hard limit to leave margin for recovery."""

# ──────────────────────────────────────────────────────────────────────
#  Convenience Derived Constants
# ──────────────────────────────────────────────────────────────────────

J2_COEFF: float = 1.5 * J2 * MU_EARTH * (R_EARTH**2)
"""Pre-computed coefficient  (3/2)·J₂·μ·Rₑ²  used in J2 acceleration.
Avoids redundant multiplication in hot loops."""

TWO_PI: float = 6.283185307179586
"""2π  (convenience constant)."""
