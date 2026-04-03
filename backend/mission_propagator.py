"""
Project AETHER Framework – Shadow Propagator & Risk Registry
==============================================================

Implements the "Shadow Engine" — a dedicated look-ahead propagator that
fast-forwards the entire constellation and debris field up to 24 hours
into the future **without** moving the live simulation clock.

The propagator uses the same J2-perturbed RK4 integrator as the live
engine but operates on copied state data.  At each time step it builds
a single KD-Tree over debris positions and batch-queries all satellites
for close approaches.

Detected conjunction events are stored in a ``RiskRegistry`` sorted by
Time of Closest Approach (TCA).

Performance
-----------
Vectorised propagation of all 10,050 objects in a single RK4 call per
step, with one KD-Tree build + one batch query per step.  Expected
wall-clock: < 2 seconds on modern hardware for 1440 steps.

Author  : Team Win.exe
Hackathon: National Space Hackathon 2026
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from backend.constants import COLLISION_THRESHOLD_KM
from backend.physics_engine import OrbitalMechanics

logger = logging.getLogger(__name__)
audit_logger = logging.getLogger("aether.audit")


# ──────────────────────────────────────────────────────────────────────
#  Risk Registry
# ──────────────────────────────────────────────────────────────────────


@dataclass(order=True)
class RiskEntry:
    """A predicted conjunction event from the shadow propagator.

    Sorted by ``tca_epoch`` for chronological processing.

    Attributes
    ----------
    tca_epoch : float
        Predicted epoch of closest approach [s since sim start].
    sat_id : str
        Satellite identifier.
    debris_id : str
        Debris object identifier.
    miss_distance_km : float
        Minimum predicted distance at TCA [km].
    sat_index : int
        Index into the satellite array.
    debris_index : int
        Index into the debris state matrix.
    sat_state_at_tca : ndarray, shape (6,)
        Predicted satellite state at TCA (for burn planning).
    """

    tca_epoch: float
    sat_id: str = field(compare=False)
    debris_id: str = field(compare=False)
    miss_distance_km: float = field(compare=False)
    sat_index: int = field(compare=False)
    debris_index: int = field(compare=False)
    sat_state_at_tca: NDArray[np.float64] = field(
        compare=False, default_factory=lambda: np.zeros(6)
    )

    def to_dict(self) -> dict:
        return {
            "sat_id": self.sat_id,
            "debris_id": self.debris_id,
            "tca_epoch": self.tca_epoch,
            "miss_distance_km": self.miss_distance_km,
        }


class RiskRegistry:
    """Chronologically sorted collection of predicted conjunction events.

    Events are maintained sorted by TCA epoch so the mission planner
    can process the most imminent threats first.
    """

    def __init__(self) -> None:
        self._entries: list[RiskEntry] = []
        # Track (sat_id, debris_id) pairs to avoid duplicate entries
        self._seen: set[tuple[str, str]] = set()

    def add(self, entry: RiskEntry) -> None:
        """Add a risk entry if this satellite-debris pair hasn't been seen."""
        # Time-aware deduplication (allows re-collisions > 1h apart)
        key = (entry.sat_id, entry.debris_id, int(entry.tca_epoch / 3600))
        if key in self._seen:
            return
        self._seen.add(key)
        self._entries.append(entry)

    def finalize(self) -> None:
        """Sort all entries by TCA epoch."""
        self._entries.sort()

    @property
    def entries(self) -> list[RiskEntry]:
        return self._entries

    def get_entries_for_sat(self, sat_id: str) -> list[RiskEntry]:
        """Return all risk entries for a specific satellite."""
        return [e for e in self._entries if e.sat_id == sat_id]

    def __len__(self) -> int:
        return len(self._entries)

    def __bool__(self) -> bool:
        return bool(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self._seen.clear()


# ──────────────────────────────────────────────────────────────────────
#  TCA Refinement
# ──────────────────────────────────────────────────────────────────────


def refine_tca(
    sat_state: NDArray[np.float64],
    deb_state: NDArray[np.float64],
    t_start: float,
    t_end: float,
) -> tuple[float, float, NDArray[np.float64]]:
    """Golden Section Search to find exact TCA and min distance."""
    invphi = (math.sqrt(5) - 1.0) / 2.0
    invphi2 = (3.0 - math.sqrt(5)) / 2.0

    a = 0.0
    b = t_end - t_start
    tol = 0.1  # 0.1 second tolerance

    def simulate(dt: float) -> tuple[float, NDArray[np.float64]]:
        if dt <= 1e-6:
            dist = float(np.linalg.norm(sat_state[:3] - deb_state[:3]))
            return dist, sat_state.copy()

        comb = np.vstack([sat_state, deb_state])
        res = OrbitalMechanics.rk4_step(comb, dt)
        dist = float(np.linalg.norm(res[0, :3] - res[1, :3]))
        return dist, res[0]

    h = b - a
    if h <= tol:
        d, s = simulate(0.5 * (a + b))
        return t_start + 0.5 * (a + b), d, s

    c = a + invphi2 * h
    d_pt = a + invphi * h

    yc, sc = simulate(c)
    yd, sd = simulate(d_pt)

    while (b - a) > tol:
        if yc < yd:
            b = d_pt
            d_pt = c
            yd = yc
            sd = sc
            h = b - a
            c = a + invphi2 * h
            yc, sc = simulate(c)
        else:
            a = c
            c = d_pt
            yc = yd
            sc = sd
            h = b - a
            d_pt = a + invphi * h
            yd, sd = simulate(d_pt)

    t_best = 0.5 * (a + b)
    min_dist, best_sat_state = simulate(t_best)
    return t_start + t_best, min_dist, best_sat_state


# ──────────────────────────────────────────────────────────────────────
#  Shadow Propagator (Mission Propagator) — Vectorised
# ──────────────────────────────────────────────────────────────────────


class MissionPropagator:
    """24-hour look-ahead propagator for predictive collision avoidance.

    This is the "shadow engine" — it propagates copies of all objects
    forward in time without affecting the live simulation state.

    Performance-critical design:
    - Single combined RK4 step per timestep for all 10,050 objects
    - One KD-Tree build per step (not per satellite)
    - Batch query all 50 satellites at once
    - TCA refinement only for approaches < 1.0 km

    Usage
    -----
    >>> prop = MissionPropagator()
    >>> registry = prop.run_lookahead(
    ...     sat_states, debris_states, sat_ids, debris_ids,
    ...     current_sim_time=sim.sim_time,
    ... )
    >>> for risk in registry.entries:
    ...     print(risk.sat_id, risk.tca_epoch, risk.miss_distance_km)
    """

    def __init__(self) -> None:
        self.engine = OrbitalMechanics()

    def run_lookahead(
        self,
        sat_states: NDArray[np.float64],
        debris_states: NDArray[np.float64],
        sat_ids: list[str],
        debris_ids: list[str],
        current_sim_time: float = 0.0,
        horizon_s: float = 86400.0,
        step_s: float = 60.0,
        threshold_km: float = COLLISION_THRESHOLD_KM,
    ) -> RiskRegistry:
        """Propagate the constellation 24h ahead and detect conjunctions.

        Vectorised approach:
        1. Combine all sat + debris states into one (M+N, 6) array
        2. At each step: single RK4 call, one KD-Tree, batch sat query
        3. Only refine TCA for approaches < 1.0 km

        Parameters
        ----------
        sat_states : ndarray, shape (M, 6)
            Current satellite ECI states [km, km/s].
        debris_states : ndarray, shape (N, 6)
            Current debris ECI states [km, km/s].
        sat_ids : list[str], length M
        debris_ids : list[str], length N
        current_sim_time : float
            Current simulation epoch [s].
        horizon_s : float
            Look-ahead horizon [s]. Default 86400 (24 hours).
        step_s : float
            Propagation time step [s]. Default 60.
        threshold_km : float
            Conjunction distance threshold [km]. Default 0.1 (100m).

        Returns
        -------
        registry : RiskRegistry
            Populated and sorted risk registry.
        """
        t_start_perf = time.perf_counter()

        n_sats = len(sat_ids)
        n_debris = len(debris_ids)
        n_steps = int(horizon_s / step_s)

        registry = RiskRegistry()

        # Work on copies — shadow engine must not alter live state
        combined = np.vstack(
            [
                sat_states.copy(),
                debris_states.copy(),
            ]
        )  # (M+N, 6)

        deriv = OrbitalMechanics.derivatives

        # Wide gate for KD-Tree query — 50 km catches any approach
        # that could become < threshold_km within one step
        WIDE_GATE_KM = 50.0
        # Narrow gate for TCA refinement — only refine if < 1.0 km
        REFINE_GATE_KM = 1.0

        # Pre-allocate for previous sat/deb states (for TCA refinement)
        prev_sat_states = combined[:n_sats].copy()
        prev_deb_states = combined[n_sats:].copy()

        t_curr = 0.0

        for step in range(n_steps):
            # Single RK4 step for ALL objects at once
            k1 = deriv(combined)
            k2 = deriv(combined + 0.5 * step_s * k1)
            k3 = deriv(combined + 0.5 * step_s * k2)
            k4 = deriv(combined + step_s * k3)
            combined += (step_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

            t_curr += step_s
            epoch = current_sim_time + t_curr

            sat_pos = combined[:n_sats, :3]
            deb_pos = combined[n_sats:, :3]

            # Build ONE KD-Tree per step, query ALL sats at once
            tree = cKDTree(deb_pos)
            hits_per_sat = tree.query_ball_point(sat_pos, r=WIDE_GATE_KM)

            # Check for close approaches
            has_any_hit = False
            for sat_idx, deb_indices in enumerate(hits_per_sat):
                if not deb_indices:
                    continue

                has_any_hit = True
                deb_indices_arr = np.array(deb_indices, dtype=np.intp)
                diffs = deb_pos[deb_indices_arr] - sat_pos[sat_idx]
                dists = np.linalg.norm(diffs, axis=1)

                # Process each debris object within the wide gate
                for local_idx in range(len(deb_indices_arr)):
                    dist = dists[local_idx]
                    deb_idx = int(deb_indices_arr[local_idx])

                    if dist < REFINE_GATE_KM:
                        # Refine TCA using golden-section search
                        tca, mdist, stca = refine_tca(
                            prev_sat_states[sat_idx],
                            prev_deb_states[deb_idx],
                            epoch - step_s,
                            epoch,
                        )

                        if mdist < threshold_km:
                            registry.add(
                                RiskEntry(
                                    tca_epoch=tca,
                                    sat_id=sat_ids[sat_idx],
                                    debris_id=debris_ids[deb_idx],
                                    miss_distance_km=mdist,
                                    sat_index=sat_idx,
                                    debris_index=deb_idx,
                                    sat_state_at_tca=stca,
                                )
                            )
                    elif dist < threshold_km:
                        # Very close but no refinement needed
                        registry.add(
                            RiskEntry(
                                tca_epoch=epoch,
                                sat_id=sat_ids[sat_idx],
                                debris_id=debris_ids[deb_idx],
                                miss_distance_km=dist,
                                sat_index=sat_idx,
                                debris_index=deb_idx,
                                sat_state_at_tca=combined[sat_idx].copy(),
                            )
                        )

            # Save current states for next step's TCA refinement
            # Only copy if there were hits (optimization)
            if has_any_hit or (step % 10 == 0):
                prev_sat_states[:] = combined[:n_sats]
                prev_deb_states[:] = combined[n_sats:]

        registry.finalize()

        elapsed = time.perf_counter() - t_start_perf
        audit_logger.info(
            "SHADOW_PROPAGATOR | horizon=%.0fs | objects=%d | "
            "risks_found=%d | elapsed=%.3fs",
            horizon_s,
            n_sats + n_debris,
            len(registry),
            elapsed,
        )

        if elapsed > 10.0:
            logger.warning("Shadow propagator exceeded 10s target: %.2fs", elapsed)

        return registry
