"""
Project AETHER Framework – Conjunction Assessment Manager
==========================================================

The "brain" module for collision avoidance.  Responsibilities:

1. **Spatial indexing** — builds a ``scipy.spatial.cKDTree`` over the
   debris-field positions for O(N log N) proximity screening.
2. **Conjunction detection** — queries all satellite positions against
   the tree to flag pairs within the critical 100 m threshold.
3. **Time of Closest Approach (TCA)** — propagates individual
   satellite–debris pairs forward with bisection refinement to find
   the precise TCA and miss distance.
4. **Event management** — stores, sorts, and exposes conjunction events
   for the upstream maneuver planner.

Performance
-----------
With ``cKDTree.query_ball_point`` the screening cost is
O(N_sat · log(N_deb) + k)  where *k* is the number of hits — far below
the naïve O(N_sat · N_deb) pairwise check.

Author  : Team Win.exe
Hackathon: National Space Hackathon 2026
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from backend.constants import COLLISION_THRESHOLD_KM
from backend.physics_engine import OrbitalMechanics


# ──────────────────────────────────────────────────────────────────────
#  Data structures
# ──────────────────────────────────────────────────────────────────────


@dataclass(order=True)
class ConjunctionEvent:
    """Record of a predicted close approach between a satellite and debris.

    Instances are orderable by ``miss_distance_km`` so the most
    dangerous events sort first.
    """

    miss_distance_km: float
    """Minimum predicted Euclidean distance at TCA  [km]."""

    sat_id: str = field(compare=False)
    """Satellite identifier."""

    debris_id: str = field(compare=False)
    """Debris catalogue identifier."""

    sat_index: int = field(compare=False)
    """Index of the satellite in the constellation array."""

    debris_index: int = field(compare=False)
    """Index of the debris in the state matrix."""

    tca_epoch: float = field(default=0.0, compare=False)
    """Predicted epoch of closest approach  [s]."""

    relative_velocity_kms: float = field(default=0.0, compare=False)
    """Relative speed at TCA  [km/s]."""

    is_critical: bool = field(default=False, compare=False)
    """True if miss_distance < COLLISION_THRESHOLD_KM."""

    def to_dict(self) -> dict:
        return {
            "sat_id": self.sat_id,
            "debris_id": self.debris_id,
            "miss_distance_km": self.miss_distance_km,
            "tca_epoch": self.tca_epoch,
            "relative_velocity_kms": self.relative_velocity_kms,
            "is_critical": self.is_critical,
        }


# ──────────────────────────────────────────────────────────────────────
#  Conjunction Manager
# ──────────────────────────────────────────────────────────────────────


class ConjunctionManager:
    """Spatial-index-driven conjunction screening engine.

    Typical usage
    -------------
    >>> cm = ConjunctionManager()
    >>> cm.build_index(debris_positions)
    >>> events = cm.screen_conjunctions(
    ...     sat_positions, sat_ids, debris_ids,
    ...     threshold_km=COLLISION_THRESHOLD_KM,
    ... )
    """

    def __init__(self) -> None:
        self._tree: Optional[cKDTree] = None
        self._debris_positions: Optional[NDArray[np.float64]] = None

    # ---------------------------------------------------------------- #
    #  Index management
    # ---------------------------------------------------------------- #

    def build_index(self, debris_positions: NDArray[np.float64]) -> None:
        """Build (or rebuild) the KD-Tree from current debris positions.

        Parameters
        ----------
        debris_positions : ndarray, shape (N, 3)
            ECI position vectors for all tracked debris  [km].

        Notes
        -----
        ``cKDTree`` construction is O(N log N) and the resulting tree
        supports sub-linear ball queries.  Call this method every time
        debris states are propagated to a new epoch.
        """
        self._debris_positions = np.ascontiguousarray(
            debris_positions, dtype=np.float64
        )
        self._tree = cKDTree(self._debris_positions)

    @property
    def is_ready(self) -> bool:
        """True if the spatial index has been built."""
        return self._tree is not None

    # ---------------------------------------------------------------- #
    #  Conjunction screening
    # ---------------------------------------------------------------- #

    def screen_conjunctions(
        self,
        sat_positions: NDArray[np.float64],
        sat_ids: list[str],
        debris_ids: list[str],
        threshold_km: float = COLLISION_THRESHOLD_KM,
        *,
        sat_velocities: Optional[NDArray[np.float64]] = None,
        debris_velocities: Optional[NDArray[np.float64]] = None,
    ) -> list[ConjunctionEvent]:
        """Query every satellite against the debris KD-Tree.

        Parameters
        ----------
        sat_positions : ndarray, shape (M, 3)
            Satellite positions in ECI  [km].
        sat_ids : list[str], length M
            Satellite identifiers (parallel to *sat_positions*).
        debris_ids : list[str], length N
            Debris identifiers (parallel to the positions used in
            :meth:`build_index`).
        threshold_km : float
            Maximum Euclidean distance to flag  [km].
        sat_velocities : ndarray, shape (M, 3), optional
            If provided, relative speed is computed for each event.
        debris_velocities : ndarray, shape (N, 3), optional
            Required alongside *sat_velocities* for relative speed.

        Returns
        -------
        events : list[ConjunctionEvent]
            Conjunction events sorted by miss distance (closest first).

        Raises
        ------
        RuntimeError
            If :meth:`build_index` has not been called.
        """
        if self._tree is None or self._debris_positions is None:
            raise RuntimeError("Spatial index not built. Call build_index() first.")

        # query_ball_point returns a list of arrays of debris indices
        # for each satellite position that are within threshold_km.
        hits_per_sat = self._tree.query_ball_point(sat_positions, r=threshold_km)

        compute_rel_vel = sat_velocities is not None and debris_velocities is not None

        events: list[ConjunctionEvent] = []

        for sat_idx, debris_indices in enumerate(hits_per_sat):
            if len(debris_indices) == 0:
                continue

            debris_indices_arr = np.asarray(debris_indices, dtype=np.intp)
            nearby_pos = self._debris_positions[debris_indices_arr]  # (k, 3)
            diff = nearby_pos - sat_positions[sat_idx]  # (k, 3)
            dists = np.linalg.norm(diff, axis=1)  # (k,)

            for j, deb_idx in enumerate(debris_indices_arr):
                dist = float(dists[j])

                rel_vel = 0.0
                if compute_rel_vel:
                    dv = debris_velocities[deb_idx] - sat_velocities[sat_idx]
                    rel_vel = float(np.linalg.norm(dv))

                events.append(
                    ConjunctionEvent(
                        miss_distance_km=dist,
                        sat_id=sat_ids[sat_idx],
                        debris_id=debris_ids[int(deb_idx)],
                        sat_index=sat_idx,
                        debris_index=int(deb_idx),
                        relative_velocity_kms=rel_vel,
                        is_critical=(dist < COLLISION_THRESHOLD_KM),
                    )
                )

        events.sort()  # sort by miss_distance_km (ascending)
        return events

    # ---------------------------------------------------------------- #
    #  TCA refinement
    # ---------------------------------------------------------------- #

    def find_tca(
        self,
        sat_state: NDArray[np.float64],
        debris_state: NDArray[np.float64],
        dt: float = 10.0,
        horizon_s: float = 86400.0,
        refine_steps: int = 5,
        current_epoch: float = 0.0,
    ) -> tuple[float, float, float]:
        """Find the Time of Closest Approach via propagation + bisection.

        Propagates both objects forward in coarse steps, identifies the
        interval containing the minimum distance, then refines with
        repeated bisection.

        Parameters
        ----------
        sat_state : ndarray, shape (6,)
            Satellite initial state  [km, km/s].
        debris_state : ndarray, shape (6,)
            Debris initial state    [km, km/s].
        dt : float
            Coarse propagation step  [s].
        horizon_s : float
            Look-ahead horizon  [s].
        refine_steps : int
            Number of bisection refinement passes.
        current_epoch : float
            Epoch of the initial states  [s].

        Returns
        -------
        tca : float
            Epoch of closest approach  [s].
        min_dist : float
            Minimum distance at TCA  [km].
        rel_vel : float
            Relative speed at TCA  [km/s].
        """
        engine = OrbitalMechanics

        n_steps = int(horizon_s / dt)

        # 1. Trajectory Caching: Propagate once into a trajectory array
        combined = np.vstack([sat_state.reshape(1, 6), debris_state.reshape(1, 6)])
        _, history = engine.propagate(combined, dt, n_steps, store_history=True)

        # 2. Find minimum distance in the pre-calculated coarse trajectory
        diffs = history[:, 0, :3] - history[:, 1, :3]
        dists = np.linalg.norm(diffs, axis=1)
        best_idx = int(np.argmin(dists))
        best_t_coarse = best_idx * dt
        min_dist = float(dists[best_idx])
        
        # Determine local interval for bisection
        idx_lo = max(0, best_idx - 1)
        idx_hi = min(n_steps, best_idx + 1)
        t_lo = idx_lo * dt
        t_hi = idx_hi * dt

        # 3. Bisection Refinement using the pre-calculated points
        base_state = history[idx_lo]
        best_state = history[best_idx]
        best_t = best_t_coarse

        if t_hi > t_lo:
            # Fixed integration step size to maintain numerical consistency
            fixed_dt = (t_hi - t_lo) / (2 ** refine_steps)
            
            for _ in range(refine_steps):
                t_mid = 0.5 * (t_lo + t_hi)
                
                # Propagate from the pre-calculated base point using fixed_dt
                steps_lo = int(round((t_lo - idx_lo * dt) / fixed_dt))
                steps_mid = int(round((t_mid - idx_lo * dt) / fixed_dt))
                
                state_lo = engine.propagate(base_state, dt=fixed_dt, steps=steps_lo)
                state_mid = engine.propagate(base_state, dt=fixed_dt, steps=steps_mid)
                
                d_lo = float(np.linalg.norm(state_lo[0, :3] - state_lo[1, :3]))
                d_mid = float(np.linalg.norm(state_mid[0, :3] - state_mid[1, :3]))
                
                if d_lo < d_mid:
                    t_hi = t_mid
                    if d_lo < min_dist:
                        min_dist = d_lo
                        best_t = t_lo
                        best_state = state_lo
                else:
                    t_lo = t_mid
                    if d_mid < min_dist:
                        min_dist = d_mid
                        best_t = t_mid
                        best_state = state_mid

        # Compute relative velocity at TCA
        rel_vel = float(np.linalg.norm(best_state[0, 3:] - best_state[1, 3:]))

        return current_epoch + best_t, min_dist, rel_vel

    # ---------------------------------------------------------------- #
    #  Batch screening + TCA pipeline
    # ---------------------------------------------------------------- #

    def full_conjunction_assessment(
        self,
        sat_states: NDArray[np.float64],
        debris_states: NDArray[np.float64],
        sat_ids: list[str],
        debris_ids: list[str],
        screening_threshold_km: float = 50.0,
        critical_threshold_km: float = COLLISION_THRESHOLD_KM,
        tca_dt: float = 30.0,
        tca_horizon_s: float = 86400.0,
        current_epoch: float = 0.0,
    ) -> list[ConjunctionEvent]:
        """End-to-end conjunction assessment pipeline.

        1. Rebuilds the KD-Tree from current debris positions.
        2. Screens satellites against debris with a *wide* threshold
           (default 50 km) to generate candidates.
        3. Refines each candidate with :meth:`find_tca` to determine
           precise miss distance and TCA.
        4. Returns only events where the refined miss distance is below
           *critical_threshold_km*.

        Parameters
        ----------
        sat_states : ndarray, shape (M, 6)
        debris_states : ndarray, shape (N, 6)
        sat_ids, debris_ids : lists of identifiers
        screening_threshold_km : float
            Wide-gate threshold for initial KD-Tree query  [km].
        critical_threshold_km : float
            Threshold below which an event is considered critical  [km].
        tca_dt : float
            Time step for TCA search  [s].
        tca_horizon_s : float
            Look-ahead for TCA search  [s].
        current_epoch : float
            Current simulation epoch  [s].

        Returns
        -------
        critical_events : list[ConjunctionEvent]
            Events with refined miss distance below *critical_threshold_km*.
        """
        # Step 1: build spatial index
        self.build_index(debris_states[:, :3])

        # Step 2: wide-gate screening
        candidates = self.screen_conjunctions(
            sat_states[:, :3],
            sat_ids,
            debris_ids,
            threshold_km=screening_threshold_km,
            sat_velocities=sat_states[:, 3:],
            debris_velocities=debris_states[:, 3:],
        )

        # Step 3: refine with TCA search
        critical: list[ConjunctionEvent] = []
        for event in candidates:
            tca, min_dist, rel_vel = self.find_tca(
                sat_state=sat_states[event.sat_index],
                debris_state=debris_states[event.debris_index],
                dt=tca_dt,
                horizon_s=tca_horizon_s,
                current_epoch=current_epoch,
            )
            if min_dist < critical_threshold_km:
                event.miss_distance_km = min_dist
                event.tca_epoch = tca
                event.relative_velocity_kms = rel_vel
                event.is_critical = True
                critical.append(event)

        critical.sort()
        return critical
