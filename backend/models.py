"""
Project AETHER Framework – Satellite & Debris Models
======================================================

Domain objects for the Autonomous Constellation Manager.

Satellite
---------
Full-featured object tracking 6-D ECI state, fuel budget, thruster
cooldown, and providing impulsive burn execution with Tsiolkovsky
mass-depletion.

Debris
------
Lightweight container for a single debris object.  In practice the
conjunction manager propagates debris states as a single (N, 6) NumPy
matrix for performance; individual ``Debris`` instances are used for
metadata / telemetry bookkeeping only.

Author  : Team Win.exe
Hackathon: National Space Hackathon 2026
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from backend.constants import (
    EOL_FUEL_FRACTION,
    EXHAUST_VELOCITY,
    ISP,
    G0,
    M_DRY,
    M_FUEL_INITIAL,
    MAX_DELTA_V_KMS,
    STATION_KEEPING_RADIUS_KM,
    THRUSTER_COOLDOWN_S,
)


# ──────────────────────────────────────────────────────────────────────
#  Enumerations
# ──────────────────────────────────────────────────────────────────────


class SatelliteStatus(Enum):
    """Operational status of a satellite in the constellation."""

    NOMINAL = auto()
    """Within station-keeping box, no active conjunction threats."""

    MANEUVERING = auto()
    """Currently executing an evasion or recovery maneuver sequence."""

    DRIFTING = auto()
    """Outside station-keeping box but awaiting recovery burn."""

    EOL = auto()
    """End-of-Life — fuel critically low, pending graveyard deorbit."""

    DEORBITED = auto()
    """Graveyard maneuver complete; satellite is decommissioned."""


class BurnResult(Enum):
    """Outcome of an attempted impulsive burn."""

    SUCCESS = auto()
    COOLDOWN_VIOLATION = auto()
    INSUFFICIENT_FUEL = auto()
    DELTA_V_EXCEEDS_LIMIT = auto()
    SATELLITE_EOL = auto()


# ──────────────────────────────────────────────────────────────────────
#  Satellite
# ──────────────────────────────────────────────────────────────────────


@dataclass
class Satellite:
    """High-fidelity satellite model for Project AETHER.

    Attributes
    ----------
    sat_id : str
        Unique identifier (e.g. ``"SAT-001"``).
    state : ndarray, shape (6,)
        ECI state vector  [x, y, z, vx, vy, vz]  in km & km/s.
    epoch : float
        Simulation epoch of the current state  [s since J2000 or sim start].
    fuel_mass : float
        Current propellant mass  [kg].
    dry_mass : float
        Structural / payload mass  [kg].
    nominal_slot : ndarray, shape (6,) or None
        Assigned orbital slot state for station-keeping reference.
    last_burn_time : float
        Epoch of the most recent burn  [s].  ``-inf`` if no burns yet.
    status : SatelliteStatus
        Current operational status.
    burn_log : list[dict]
        Chronological record of all executed burns.
    """

    sat_id: str
    state: NDArray[np.float64]
    epoch: float = 0.0
    fuel_mass: float = M_FUEL_INITIAL
    dry_mass: float = M_DRY
    nominal_slot: Optional[NDArray[np.float64]] = None
    last_burn_time: float = float("-inf")
    status: SatelliteStatus = SatelliteStatus.NOMINAL
    burn_log: list[dict] = field(default_factory=list)

    def __post_init__(self):
        """Ensure state is a copied NumPy array of proper float64 dtype."""
        self.state = np.array(self.state, copy=True, dtype=np.float64)

    # ---------------------------------------------------------------- #
    #  Properties
    # ---------------------------------------------------------------- #

    @property
    def total_mass(self) -> float:
        """Current wet mass  [kg]."""
        return self.dry_mass + self.fuel_mass

    @property
    def position(self) -> NDArray[np.float64]:
        """Position sub-vector  [km]."""
        return self.state[:3]

    @property
    def velocity(self) -> NDArray[np.float64]:
        """Velocity sub-vector  [km/s]."""
        return self.state[3:]

    @property
    def is_eol(self) -> bool:
        """True when remaining fuel ≤ 5 % of initial propellant mass."""
        return self.fuel_mass <= EOL_FUEL_FRACTION * M_FUEL_INITIAL

    @property
    def fuel_fraction(self) -> float:
        """Remaining fuel as a fraction of initial propellant mass."""
        return self.fuel_mass / M_FUEL_INITIAL

    # ---------------------------------------------------------------- #
    #  Station-keeping
    # ---------------------------------------------------------------- #

    def distance_to_slot(self) -> Optional[float]:
        """Euclidean distance from current position to nominal slot  [km].

        Returns ``None`` if no slot is assigned.
        """
        if self.nominal_slot is None:
            return None
        return float(np.linalg.norm(self.position - self.nominal_slot[:3]))

    def is_in_station_keeping_box(self) -> Optional[bool]:
        """True if the satellite is within *STATION_KEEPING_RADIUS_KM* of
        its assigned orbital slot.  Returns None if no slot is assigned.
        """
        d = self.distance_to_slot()
        if d is None:
            return None
        return d <= STATION_KEEPING_RADIUS_KM

    # ---------------------------------------------------------------- #
    #  Thruster logic
    # ---------------------------------------------------------------- #

    def can_fire(self, current_time: float) -> bool:
        """Check whether the thruster has cleared the thermal cooldown.

        Parameters
        ----------
        current_time : float
            Current simulation time  [s].
        """
        return (current_time - self.last_burn_time) >= THRUSTER_COOLDOWN_S

    def apply_burn(
        self,
        delta_v_eci: NDArray[np.float64],
        current_time: float,
    ) -> BurnResult:
        """Execute an impulsive burn, depleting fuel via Tsiolkovsky.

        Parameters
        ----------
        delta_v_eci : ndarray, shape (3,)
            Desired Δv vector in ECI frame  [km/s].
        current_time : float
            Current simulation epoch  [s].

        Returns
        -------
        BurnResult
            Enum indicating success or the specific constraint violation.

        Notes
        -----
        **Tsiolkovsky mass depletion:**

            Δm = m_current · (1 − exp(−|Δv| / (Isp · g₀)))

        where  Isp  and  g₀  are in consistent km/s units
        (``EXHAUST_VELOCITY = Isp · g₀``  in km/s).

        **Constraints checked (in order):**
        1. Satellite is not EOL / deorbited.
        2. Cooldown ≥ 600 s since last burn.
        3. |Δv| ≤ 15 m/s  (0.015 km/s).
        4. Sufficient fuel to execute the burn.
        """
        # ── Guard: satellite status ──────────────────────────────────
        if self.status in (SatelliteStatus.EOL, SatelliteStatus.DEORBITED):
            return BurnResult.SATELLITE_EOL
            
        # ── Guard: chronological sanity ──────────────────────────────
        if current_time < self.last_burn_time:
            return BurnResult.COOLDOWN_VIOLATION

        # ── Guard: cooldown ──────────────────────────────────────────
        if not self.can_fire(current_time):
            return BurnResult.COOLDOWN_VIOLATION

        # ── Guard: max Δv ────────────────────────────────────────────
        dv_mag = float(np.linalg.norm(delta_v_eci))
        if dv_mag > MAX_DELTA_V_KMS * (1.0 + 1e-9):  # tiny tolerance
            return BurnResult.DELTA_V_EXCEEDS_LIMIT

        # ── Tsiolkovsky mass depletion ───────────────────────────────
        # Δm = m_current * (1 - exp(-|Δv| / Ve))
        # Ve = Isp · g₀  (both in km/s)
        m_current = self.total_mass
        dm = m_current * (1.0 - math.exp(-dv_mag / EXHAUST_VELOCITY))

        if dm > self.fuel_mass:
            return BurnResult.INSUFFICIENT_FUEL

        # ── Apply burn ───────────────────────────────────────────────
        self.state[3:] += delta_v_eci
        self.fuel_mass -= dm
        # Clamp fuel to prevent floating-point negative values
        self.fuel_mass = max(0.0, self.fuel_mass)
        self.last_burn_time = current_time

        # Log the burn
        self.burn_log.append(
            {
                "time": current_time,
                "delta_v_eci": delta_v_eci.copy(),
                "delta_v_mag_kms": dv_mag,
                "fuel_consumed_kg": dm,
                "fuel_remaining_kg": self.fuel_mass,
            }
        )

        # ── Check EOL threshold ──────────────────────────────────────
        if self.is_eol:
            self.status = SatelliteStatus.EOL

        return BurnResult.SUCCESS

    # ---------------------------------------------------------------- #
    #  Serialisation helpers
    # ---------------------------------------------------------------- #

    def to_dict(self) -> dict:
        """Serialise satellite state to a JSON-compatible dictionary."""
        return {
            "sat_id": self.sat_id,
            "state": self.state.tolist(),
            "epoch": self.epoch,
            "fuel_mass_kg": self.fuel_mass,
            "total_mass_kg": self.total_mass,
            "fuel_fraction": self.fuel_fraction,
            "is_eol": self.is_eol,
            "status": self.status.name,
            "last_burn_time": self.last_burn_time,
            "distance_to_slot_km": self.distance_to_slot(),
            "in_station_keeping_box": self.is_in_station_keeping_box(),
            "burns_executed": len(self.burn_log),
        }

    def __repr__(self) -> str:
        return (
            f"Satellite(id={self.sat_id!r}, status={self.status.name}, "
            f"fuel={self.fuel_mass:.2f}kg/{M_FUEL_INITIAL}kg)"
        )


# ──────────────────────────────────────────────────────────────────────
#  Debris
# ──────────────────────────────────────────────────────────────────────


@dataclass
class Debris:
    """Lightweight debris object for catalogue tracking.

    For performance-critical propagation the ``ConjunctionManager``
    works with a batched ``(N, 6)`` state matrix directly.  Individual
    ``Debris`` instances serve as a bookkeeping / telemetry interface.

    Attributes
    ----------
    debris_id : str
        Unique catalogue identifier.
    state : ndarray, shape (6,)
        ECI state vector  [km, km/s].
    epoch : float
        Epoch of the state vector  [s].
    """

    debris_id: str
    state: NDArray[np.float64]
    epoch: float = 0.0

    def __post_init__(self):
        """Ensure state is a copied NumPy array of proper float64 dtype."""
        self.state = np.array(self.state, copy=True, dtype=np.float64)

    @property
    def position(self) -> NDArray[np.float64]:
        return self.state[:3]

    @property
    def velocity(self) -> NDArray[np.float64]:
        return self.state[3:]

    def to_dict(self) -> dict:
        return {
            "debris_id": self.debris_id,
            "state": self.state.tolist(),
            "epoch": self.epoch,
        }

    def __repr__(self) -> str:
        return f"Debris(id={self.debris_id!r})"


# ──────────────────────────────────────────────────────────────────────
#  Batch factory helpers
# ──────────────────────────────────────────────────────────────────────


def create_debris_batch(
    states: NDArray[np.float64],
    epoch: float = 0.0,
    id_prefix: str = "DEB",
) -> tuple[list[Debris], NDArray[np.float64]]:
    """Create a list of Debris objects and the corresponding state matrix.

    Parameters
    ----------
    states : ndarray, shape (N, 6)
        ECI state vectors for all debris objects.
    epoch : float
        Common epoch for all debris.
    id_prefix : str
        Prefix for auto-generated IDs.

    Returns
    -------
    debris_list : list[Debris]
        Individual Debris instances for metadata access.
    state_matrix : ndarray, shape (N, 6)
        Contiguous state matrix for vectorised propagation.
    """
    n = states.shape[0]
    state_matrix = np.ascontiguousarray(states, dtype=np.float64)
    debris_list = [
        Debris(
            debris_id=f"{id_prefix}-{i:05d}",
            state=state_matrix[i],  # view into the matrix
            epoch=epoch,
        )
        for i in range(n)
    ]
    return debris_list, state_matrix
