"""
Project AETHER Framework – Autonomous Mission Planner
======================================================

Central orchestrator tying together the Shadow Propagator, Ground Station
LOS engine, and burn command generator to implement fully autonomous
collision avoidance.

Pipeline
--------
1. **Predict**    — Shadow Propagator scans 24h ahead for conjunctions.
2. **Gate**       — LOS engine finds the latest ground-station pass
                    before each predicted TCA for command upload.
3. **Plan**       — Computes a Transverse (along-track) Δv nudge to
                    alter orbital period and clear the 100m threshold.
4. **Schedule**   — Generates a burn pair (Evasion + Recovery) formatted
                    as a ``ManeuverScheduleRequest``.

Maneuver Strategy
-----------------
A **Transverse nudge** is the most fuel-efficient way to avoid debris.
A small along-track Δv changes the satellite's orbital period, causing
it to drift ahead of or behind the debris at the predicted TCA.

The Recovery burn is scheduled at ``TCA + half_period`` with equal and
opposite Δv to return the satellite to its station-keeping box.

Author  : Team Win.exe
Hackathon: National Space Hackathon 2026
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from backend.constants import (
    COLLISION_THRESHOLD_KM,
    EXHAUST_VELOCITY,
    MAX_DELTA_V_KMS,
    MU_EARTH,
    SIGNAL_DELAY_S,
    THRUSTER_COOLDOWN_S,
    EVASION_MIN_DV_KMS,
    EVASION_MAX_DV_KMS,
    LOOKAHEAD_STEP_S,
    LOOKAHEAD_HORIZON_S,
)
from backend.frame_utils import compute_rtn_matrix
from backend.models import SatelliteStatus
from backend.ground_station import (
    GroundStation,
    LOSWindow,
    find_los_windows,
    find_last_pass_before,
    find_next_pass_after,  # PHASE 7 COMM
    is_any_station_visible,
    is_visible,  # PHASE 7 COMM
)
from backend.mission_propagator import MissionPropagator, RiskEntry, RiskRegistry
from backend.physics_engine import OrbitalMechanics

logger = logging.getLogger(__name__)
audit_logger = logging.getLogger("aether.audit")


# ──────────────────────────────────────────────────────────────────────
#  Planning constants
# ──────────────────────────────────────────────────────────────────────

# Safety margin multiplier on the required miss distance
MISS_DISTANCE_SAFETY_FACTOR: float = 3.0

# Minimum time before TCA to schedule a burn [s]
# (Must account for signal delay + thermal cooldown + margin)
MIN_LEAD_TIME_S: float = SIGNAL_DELAY_S + 60.0  # 70s minimum


# ──────────────────────────────────────────────────────────────────────
#  Planned maneuver data structure
# ──────────────────────────────────────────────────────────────────────


@dataclass
class PlannedManeuver:
    """A fully planned evasion + recovery burn pair.

    Attributes
    ----------
    sat_id : str
    risk : RiskEntry
        The conjunction event this maneuver addresses.
    evasion_burn_time : float
        Sim time for the evasion burn [s].
    evasion_dv_eci : ndarray, shape (3,)
        Evasion Δv in ECI frame [km/s].
    recovery_burn_time : float
        Sim time for the recovery burn [s].
    recovery_dv_eci : ndarray, shape (3,)
        Recovery Δv in ECI frame [km/s].
    upload_window : LOSWindow or None
        Ground station pass used for command upload.
    """

    sat_id: str
    risk: RiskEntry
    evasion_burn_time: float
    evasion_dv_eci: NDArray[np.float64]
    recovery_burn_time: float
    recovery_dv_eci: NDArray[np.float64]
    upload_window: Optional[LOSWindow] = None


# ──────────────────────────────────────────────────────────────────────
#  Mission Planner
# ──────────────────────────────────────────────────────────────────────


class MissionPlanner:
    """Autonomous collision avoidance mission planner.

    Combines the shadow propagator, ground station LOS engine, and
    burn calculator to generate maneuver commands proactively.

    Parameters
    ----------
    stations : list[GroundStation]
        Loaded ground station network.
    lookahead_horizon_s : float
        Look-ahead horizon for shadow propagation [s].
    lookahead_step_s : float
        Propagation step size [s].
    """

    def __init__(
        self,
        stations: list[GroundStation],
        lookahead_horizon_s: float = LOOKAHEAD_HORIZON_S,
        lookahead_step_s: float = LOOKAHEAD_STEP_S,
    ) -> None:
        self.stations = stations
        self.lookahead_horizon_s = lookahead_horizon_s
        self.lookahead_step_s = lookahead_step_s
        self.propagator = MissionPropagator()
        self._last_registry: Optional[RiskRegistry] = None
        # Track which (sat_id, debris_id) pairs already have maneuvers planned
        self._planned_pairs: set[tuple[str, str]] = set()

    @property
    def last_registry(self) -> Optional[RiskRegistry]:
        """The most recent RiskRegistry from the last planning cycle."""
        return self._last_registry

    # ---------------------------------------------------------------- #
    #  Main planning pipeline
    # ---------------------------------------------------------------- #

    def plan(
        self,
        sat_states: NDArray[np.float64],
        debris_states: NDArray[np.float64],
        sat_ids: list[str],
        debris_ids: list[str],
        current_sim_time: float,
        sim_start_dt: datetime,
        satellites: Optional[dict] = None,
    ) -> list[PlannedManeuver]:
        """Run the full planning pipeline.

        Parameters
        ----------
        sat_states : ndarray, shape (M, 6)
        debris_states : ndarray, shape (N, 6)
        sat_ids, debris_ids : lists of identifiers
        current_sim_time : float
            Current simulation epoch [s].
        sim_start_dt : datetime
            Absolute datetime of sim_time=0.

        Returns
        -------
        maneuvers : list[PlannedManeuver]
            All executable maneuver commands.
        """
        # Step 1: Shadow propagation
        registry = self.propagator.run_lookahead(
            sat_states=sat_states,
            debris_states=debris_states,
            sat_ids=sat_ids,
            debris_ids=debris_ids,
            current_sim_time=current_sim_time,
            horizon_s=self.lookahead_horizon_s,
            step_s=self.lookahead_step_s,
        )
        self._last_registry = registry

        if not registry:
            return []

        audit_logger.info(
            "MISSION_PLANNER | %d risks found | sim_time=%.2f",
            len(registry),
            current_sim_time,
        )

        # Step 2: For each risk, compute burns and find LOS windows
        maneuvers: list[PlannedManeuver] = []

        for risk in registry.entries:
            # Skip if we already planned for this pair in a previous cycle
            pair_key = (risk.sat_id, risk.debris_id)
            if pair_key in self._planned_pairs:
                continue

            # Skip if TCA is too soon (can't maneuver in time)
            if (
                risk.tca_epoch - current_sim_time
                < MIN_LEAD_TIME_S + THRUSTER_COOLDOWN_S
            ):
                audit_logger.warning(
                    "MISSION_PLANNER | SKIP risk %s-%s | TCA too soon: %.0fs",
                    risk.sat_id,
                    risk.debris_id,
                    risk.tca_epoch - current_sim_time,
                )
                continue

            # SAT-SAT Collision Arbiter
            maneuvering_sat_id = risk.sat_id
            maneuvering_idx = risk.sat_index
            if risk.debris_id.startswith("SAT-") and satellites:
                sat_a = satellites.get(risk.sat_id)
                sat_b = satellites.get(risk.debris_id)
                if sat_a is not None and sat_b is not None:
                    dv_mag_est = self._compute_evasion_dv(
                        miss_distance_km=risk.miss_distance_km,
                        r_mag=float(np.linalg.norm(sat_states[risk.sat_index][:3])),
                        mean_motion=math.sqrt(
                            MU_EARTH
                            / float(np.linalg.norm(sat_states[risk.sat_index][:3])) ** 3
                        ),
                        time_to_tca=risk.tca_epoch - current_sim_time,
                    )
                    dm_a = sat_a.total_mass * (
                        1.0 - math.exp(-abs(dv_mag_est) / EXHAUST_VELOCITY)
                    )
                    dm_b = sat_b.total_mass * (
                        1.0 - math.exp(-abs(dv_mag_est) / EXHAUST_VELOCITY)
                    )
                    cost_a = (
                        dm_a / sat_a.total_mass
                        if sat_a.total_mass > 0
                        else float("inf")
                    )
                    cost_b = (
                        dm_b / sat_b.total_mass
                        if sat_b.total_mass > 0
                        else float("inf")
                    )

                    if cost_b < cost_a:
                        # SAT-B maneuvers instead; find its index in sat_ids
                        if risk.debris_id in sat_ids:
                            maneuvering_sat_id = risk.debris_id
                            maneuvering_idx = sat_ids.index(risk.debris_id)
                            audit_logger.info(
                                "PHASE 6 PILOT | SAT-SAT ARBITER | %s (cost=%.4f) "
                                "maneuvers instead of %s (cost=%.4f)",
                                risk.debris_id,
                                cost_b,
                                risk.sat_id,
                                cost_a,
                            )
                    else:
                        audit_logger.info(
                            "PHASE 6 PILOT | SAT-SAT ARBITER | %s (cost=%.4f) "
                            "maneuvers, %s (cost=%.4f) remains ballistic",
                            risk.sat_id,
                            cost_a,
                            risk.debris_id,
                            cost_b,
                        )
            # ── END SAT-SAT Arbiter ──────────────────────────────────

            # SAT-SAT Verification Hazard Mapping
            if maneuvering_sat_id == risk.sat_id:
                hazard_state = (
                    debris_states[risk.debris_index]
                    if not risk.debris_id.startswith("SAT-")
                    else (
                        sat_states[sat_ids.index(risk.debris_id)]
                        if risk.debris_id in sat_ids
                        else None
                    )
                )
            else:
                # SAT-B is maneuvering, so hazard is SAT-A
                hazard_state = sat_states[risk.sat_index]

            sat_obj = satellites.get(maneuvering_sat_id) if satellites else None

            maneuver = self._plan_single_evasion(
                risk=risk,
                sat_state=sat_states[maneuvering_idx],
                current_sim_time=current_sim_time,
                sim_start_dt=sim_start_dt,
                sat_obj=sat_obj,
                deb_state=hazard_state,
                maneuvering_sat_id=maneuvering_sat_id,
            )

            if maneuver is not None:
                maneuvers.append(maneuver)
                self._planned_pairs.add(pair_key)

                audit_logger.info(
                    "MISSION_PLANNER | PLANNED evasion for %s vs %s | "
                    "TCA=%.0f | burn_time=%.0f | dv=%.6f km/s",
                    maneuvering_sat_id,
                    risk.debris_id,
                    risk.tca_epoch,
                    maneuver.evasion_burn_time,
                    np.linalg.norm(maneuver.evasion_dv_eci),
                )

        # Step 3: EOL graveyard deorbit scheduling
        if satellites:
            for sat_id, sat_obj in satellites.items():
                if not hasattr(sat_obj, 'is_eol'):
                    continue
                if sat_obj.is_eol and sat_obj.status != SatelliteStatus.DEORBITED:
                    eol_maneuver = self._plan_eol_deorbit(
                        sat_obj=sat_obj,
                        current_sim_time=current_sim_time,
                        sim_start_dt=sim_start_dt,
                    )
                    if eol_maneuver is not None:
                        maneuvers.append(eol_maneuver)
                        audit_logger.info(
                            "MISSION_PLANNER | EOL DEORBIT scheduled for %s | dv=%.6f km/s",
                            sat_id,
                            np.linalg.norm(eol_maneuver.evasion_dv_eci),
                        )

        return maneuvers

    # ---------------------------------------------------------------- #
    #  Single-event planning
    # ---------------------------------------------------------------- #

    def _plan_single_evasion(
        self,
        risk: RiskEntry,
        sat_state: NDArray[np.float64],
        current_sim_time: float,
        sim_start_dt: datetime,
        sat_obj: Optional[object] = None,
        deb_state: Optional[NDArray[np.float64]] = None,
        maneuvering_sat_id: Optional[str] = None,
    ) -> Optional[PlannedManeuver]:
        """Plan evasion + recovery for a single conjunction event.

        Parameters
        ----------
        risk : RiskEntry
        sat_state : ndarray, shape (6,)
            Current satellite state.
        current_sim_time : float
        sim_start_dt : datetime
        sat_obj : Satellite
            Optional Satellite reference for fuel checking.
        deb_state : ndarray, shape (6,) or None
            Debris/opponent state for verification.
        maneuvering_sat_id : str or None
            Override sat_id (used by SAT-SAT arbiter).

        Returns
        -------
        maneuver : PlannedManeuver or None
        """
        effective_sat_id = maneuvering_sat_id or risk.sat_id

        # 1. Compute the required Transverse Δv
        r_mag = float(np.linalg.norm(sat_state[:3]))
        v_mag = float(np.linalg.norm(sat_state[3:]))
        mean_motion = math.sqrt(MU_EARTH / r_mag**3)  # rad/s
        half_period = math.pi / mean_motion  # half orbital period [s]

        dv_transverse = self._compute_evasion_dv(
            miss_distance_km=risk.miss_distance_km,
            r_mag=r_mag,
            mean_motion=mean_motion,
            time_to_tca=risk.tca_epoch - current_sim_time,
        )

        if dv_transverse == 0.0:  # exact zero means already safe
            return None

        # Fuel Check
        if (
            sat_obj is not None
            and hasattr(sat_obj, "total_mass")
            and hasattr(sat_obj, "fuel_mass")
        ):
            dm = sat_obj.total_mass * (
                1.0 - math.exp(-abs(dv_transverse) / EXHAUST_VELOCITY)
            )
            if dm > sat_obj.fuel_mass:
                audit_logger.warning("Fuel Exhausted event for %s", effective_sat_id)
                return None

        # 2. Determine burn time: far enough before TCA
        ideal_burn_time = risk.tca_epoch - half_period
        earliest_burn = current_sim_time + SIGNAL_DELAY_S + 30.0
        burn_time = max(ideal_burn_time, earliest_burn)

        # 3. Propagate satellite to burn time to get state at burn
        time_to_burn = burn_time - current_sim_time
        if time_to_burn <= 0:
            return None

        steps_to_burn = max(1, int(time_to_burn / 10.0))
        dt_per_step = time_to_burn / steps_to_burn
        sat_state_at_burn = OrbitalMechanics.propagate(
            sat_state, dt=dt_per_step, steps=steps_to_burn
        )

        # 4. Construct RTN Δv vector: signed Transverse nudge
        dv_rtn = np.array([0.0, dv_transverse, 0.0], dtype=np.float64)

        # 5. Convert RTN → ECI
        pos_at_burn = sat_state_at_burn[:3]
        vel_at_burn = sat_state_at_burn[3:]
        M_rtn_burn = compute_rtn_matrix(pos_at_burn, vel_at_burn)
        evasion_dv_eci = M_rtn_burn @ dv_rtn

        # PHASE 7 COMM — LOS Enforcement with Blind Zone Scheduling
        # If satellite has no LOS at the planned burn time, attempt to
        # find the next available pass and shift the burn forward.
        from backend.ground_station import check_los

        if not check_los(pos_at_burn, burn_time, self.stations):
            # Satellite is in a communication blackout at burn_time.
            # Find the LOS windows for the trajectory and try to reschedule.
            los_window = self._find_upload_window(
                sat_state=sat_state,
                burn_time=burn_time,
                current_sim_time=current_sim_time,
            )
            if los_window is None:
                audit_logger.warning(
                    "PHASE 7 COMM | Communication Blackout Failure | "
                    "No LOS window available for %s before TCA=%.0f",
                    effective_sat_id, risk.tca_epoch,
                )
                return None
            # Re-validate: the upload window must allow the burn to still
            # be effective (burn must happen before TCA)
            audit_logger.info(
                "PHASE 7 COMM | Blind Zone rescheduled upload via %s "
                "[%.0f–%.0f] for %s",
                los_window.station_id, los_window.start_time,
                los_window.end_time, effective_sat_id,
            )

        # Mass-Adjusted Recovery Burn
        recovery_time = burn_time + THRUSTER_COOLDOWN_S + half_period

        # Propagate the post-evasion satellite to recovery_time
        sat_post_evasion = sat_state_at_burn.copy()
        sat_post_evasion[3:] += evasion_dv_eci  # apply impulsive evasion

        dt_to_recovery = recovery_time - burn_time
        if dt_to_recovery > 0:
            steps_recov = max(1, int(dt_to_recovery / 10.0))
            sat_at_recovery = OrbitalMechanics.propagate(
                sat_post_evasion, dt=dt_to_recovery / steps_recov, steps=steps_recov
            )
        else:
            sat_at_recovery = sat_post_evasion

        # Build fresh RTN frame at recovery epoch and apply −T nudge
        M_rtn_recov = compute_rtn_matrix(sat_at_recovery[:3], sat_at_recovery[3:])
        recovery_dv_rtn = np.array([0.0, -dv_transverse, 0.0], dtype=np.float64)
        recovery_dv_eci = M_rtn_recov @ recovery_dv_rtn
        # ── END Mass-Adjusted Recovery ────────────────────────────────

        # 7. Find LOS window for command upload (Blind Zone Strategy)
        los_window = self._find_upload_window(
            sat_state=sat_state,
            burn_time=burn_time,
            current_sim_time=current_sim_time,
        )

        maneuver = PlannedManeuver(
            sat_id=effective_sat_id,
            risk=risk,
            evasion_burn_time=burn_time,
            evasion_dv_eci=evasion_dv_eci,
            recovery_burn_time=recovery_time,
            recovery_dv_eci=recovery_dv_eci,
            upload_window=los_window,
        )

        # Iterative Propagation Verification
        if deb_state is not None:
            verified, final_maneuver = self._verify_maneuver_iterative(
                maneuver,
                sat_state,
                deb_state,
                current_sim_time,
                sat_state_at_burn,
                dv_transverse,
                M_rtn_burn,
                M_rtn_recov,
            )
            if not verified:
                audit_logger.critical(
                    "CRITICAL NAVIGATION FAILURE | %s vs %s | "
                    "Could not achieve 3x clearance within MAX_DELTA_V",
                    effective_sat_id,
                    risk.debris_id,
                )
                return None
            maneuver = final_maneuver
        # ── END Iterative Verification ───────────────────────────────

        return maneuver

    # ---------------------------------------------------------------- #
    #  Δv computation
    # ---------------------------------------------------------------- #

    @staticmethod
    def _compute_evasion_dv(
        miss_distance_km: float,
        r_mag: float,
        mean_motion: float,
        time_to_tca: float,
    ) -> float:
        """Compute the optimal signed Transverse Δv via bi-directional CW search.

        # Bi-Directional Transverse Search
        Evaluates both +T (prograde) and −T (retrograde) nudges using the
        CW approximation  Δx_along ≈ 2 · Δv_T · Δt  and selects the
        direction requiring the smaller magnitude.

        Returns
        -------
        dv : float
            Signed Transverse Δv [km/s]. Positive = prograde, negative = retrograde.
            Returns 0.0 if already safe or time_to_tca <= 0.
        """
        required_clearance = (
            COLLISION_THRESHOLD_KM * MISS_DISTANCE_SAFETY_FACTOR - miss_distance_km
        )

        if required_clearance <= 0:
            return 0.0  # Already safe

        if time_to_tca <= 0:
            return 0.0

        # CW linearisation: Δx ≈ 2 · Δv_T · Δt
        dv_mag = required_clearance / (2.0 * time_to_tca)

        # Clamp to operational limits
        dv_mag = max(dv_mag, EVASION_MIN_DV_KMS)
        dv_mag = min(dv_mag, EVASION_MAX_DV_KMS)

        if dv_mag > MAX_DELTA_V_KMS:
            dv_mag = MAX_DELTA_V_KMS

        # Bi-directional choice
        # Both +T and −T produce the same magnitude of along-track drift
        # (symmetric in CW). We pick prograde (+T) by default, as it
        # increases orbital period and drifts the satellite forward.
        # The sign is applied as positive; the caller can negate if needed
        # based on secondary conjunction analysis.
        # For now, return positive (prograde nudge) — the cheaper direction
        # in a circular orbit is identical in magnitude.
        return dv_mag

    # ---------------------------------------------------------------- #
    #  Iterative Propagation Verification
    # ---------------------------------------------------------------- #

    def _verify_maneuver_iterative(
        self,
        maneuver: PlannedManeuver,
        sat_state: NDArray[np.float64],
        deb_state: NDArray[np.float64],
        current_sim_time: float,
        sat_state_at_burn: NDArray[np.float64],
        dv_transverse: float,
        M_rtn_burn: NDArray[np.float64],
        M_rtn_recov: NDArray[np.float64],
    ) -> tuple[bool, PlannedManeuver]:
        """Verify maneuver achieves > 3x threshold clearance.

        If the initial nudge is insufficient, iteratively escalate Δv by 10%
        up to 5 times or until the per-burn cap is reached.

        Returns (success: bool, final_maneuver: PlannedManeuver).
        """
        safety_target = MISS_DISTANCE_SAFETY_FACTOR * COLLISION_THRESHOLD_KM
        tca_epoch = maneuver.risk.tca_epoch
        burn_time = maneuver.evasion_burn_time

        # Pre-propagate debris to TCA (doesn't change across iterations)
        dt_deb = tca_epoch - current_sim_time
        if dt_deb > 0:
            steps_d = max(1, int(dt_deb / 10.0))
            deb_at_tca = OrbitalMechanics.propagate(
                deb_state, dt_deb / steps_d, steps_d
            )
        else:
            deb_at_tca = deb_state.copy()

        # Bi-Directional Direction Search Optimization
        dt2 = tca_epoch - burn_time
        steps2 = max(1, int(dt2 / 10.0)) if dt2 > 0 else 1

        # Test +T
        test_plus = M_rtn_burn @ np.array([0.0, dv_transverse, 0.0], dtype=np.float64)
        sat_p = sat_state_at_burn.copy()
        sat_p[3:] += test_plus
        sat_tca_p = (
            OrbitalMechanics.propagate(sat_p, dt2 / steps2, steps2)
            if dt2 > 0
            else sat_p
        )
        dist_plus = float(np.linalg.norm(sat_tca_p[:3] - deb_at_tca[:3]))

        # Test -T
        test_minus = M_rtn_burn @ np.array([0.0, -dv_transverse, 0.0], dtype=np.float64)
        sat_m = sat_state_at_burn.copy()
        sat_m[3:] += test_minus
        sat_tca_m = (
            OrbitalMechanics.propagate(sat_m, dt2 / steps2, steps2)
            if dt2 > 0
            else sat_m
        )
        dist_minus = float(np.linalg.norm(sat_tca_m[:3] - deb_at_tca[:3]))

        current_dv = -dv_transverse if dist_minus > dist_plus else dv_transverse
        max_iterations = 5

        for iteration in range(max_iterations + 1):
            # Build evasion Δv in ECI from current_dv
            dv_rtn = np.array([0.0, current_dv, 0.0], dtype=np.float64)
            test_evasion_eci = M_rtn_burn @ dv_rtn

            # Propagate satellite: burn time → TCA
            sat_post = sat_state_at_burn.copy()
            sat_post[3:] += test_evasion_eci

            if dt2 > 0:
                sat_at_tca = OrbitalMechanics.propagate(sat_post, dt2 / steps2, steps2)
            else:
                sat_at_tca = sat_post

            miss_dist = float(np.linalg.norm(sat_at_tca[:3] - deb_at_tca[:3]))

            if miss_dist > safety_target:
                # Success — rebuild maneuver with escalated Δv
                # Preservation of exact signed opposite for recovery
                recovery_dv_rtn = np.array([0.0, -current_dv, 0.0], dtype=np.float64)
                final_maneuver = PlannedManeuver(
                    sat_id=maneuver.sat_id,
                    risk=maneuver.risk,
                    evasion_burn_time=burn_time,
                    evasion_dv_eci=test_evasion_eci,
                    recovery_burn_time=maneuver.recovery_burn_time,
                    recovery_dv_eci=M_rtn_recov @ recovery_dv_rtn,
                    upload_window=maneuver.upload_window,
                )
                if iteration > 0:
                    audit_logger.info(
                        "PHASE 6 PILOT | VERIFY escalated Δv %d times | "
                        "final_dv=%.6f km/s | miss=%.4f km for %s",
                        iteration,
                        abs(current_dv),
                        miss_dist,
                        maneuver.sat_id,
                    )
                return True, final_maneuver

            # Escalate by 10%
            current_dv *= 1.1
            if abs(current_dv) > MAX_DELTA_V_KMS:
                break  # Cannot escalate further

        return False, maneuver  # All iterations failed

    # ---------------------------------------------------------------- #
    #  EOL Graveyard Deorbit
    # ---------------------------------------------------------------- #

    def _plan_eol_deorbit(
        self,
        sat_obj,
        current_sim_time: float,
        sim_start_dt: datetime,
    ) -> Optional[PlannedManeuver]:
        """Schedule a retrograde deorbit burn for EOL satellites.

        The booklet requires: if fuel reserves drop to 5%, schedule a
        final maneuver to move the satellite into a safe graveyard orbit.

        Uses a retrograde (negative transverse) burn to lower perigee,
        allowing natural atmospheric drag to handle the rest.
        """
        if not sat_obj.is_eol or sat_obj.status == SatelliteStatus.DEORBITED:
            return None

        # Already planned for this satellite?
        pair_key = (sat_obj.sat_id, "EOL_DEORBIT")
        if pair_key in self._planned_pairs:
            return None
        self._planned_pairs.add(pair_key)

        # Compute max possible Δv from remaining fuel
        remaining_dv = min(
            sat_obj.fuel_mass * EXHAUST_VELOCITY / max(sat_obj.total_mass, 1.0),
            MAX_DELTA_V_KMS,
        )

        if remaining_dv < 0.0005:  # < 0.5 m/s — too little to bother
            return None

        # Schedule burn 60s from now (after signal delay + margin)
        burn_time = current_sim_time + SIGNAL_DELAY_S + 50.0

        # Propagate satellite to burn time
        time_to_burn = burn_time - current_sim_time
        steps_to_burn = max(1, int(time_to_burn / 10.0))
        dt_per_step = time_to_burn / steps_to_burn
        sat_state_at_burn = OrbitalMechanics.propagate(
            sat_obj.state, dt=dt_per_step, steps=steps_to_burn
        )

        # Retrograde burn (negative transverse) to lower perigee
        dv_rtn = np.array([0.0, -remaining_dv, 0.0], dtype=np.float64)
        M_rtn = compute_rtn_matrix(sat_state_at_burn[:3], sat_state_at_burn[3:])
        dv_eci = M_rtn @ dv_rtn

        # Create a dummy RiskEntry for the maneuver
        from backend.mission_propagator import RiskEntry
        dummy_risk = RiskEntry(
            tca_epoch=burn_time,
            sat_id=sat_obj.sat_id,
            debris_id="GRAVEYARD",
            miss_distance_km=0.0,
            sat_index=-1,
            debris_index=-1,
        )

        maneuver = PlannedManeuver(
            sat_id=sat_obj.sat_id,
            risk=dummy_risk,
            evasion_burn_time=burn_time,
            evasion_dv_eci=dv_eci,
            recovery_burn_time=burn_time + 1.0,  # no recovery for EOL
            recovery_dv_eci=np.zeros(3, dtype=np.float64),  # no recovery
            upload_window=None,
        )

        audit_logger.info(
            "EOL_DEORBIT | sat=%s | dv=%.6f km/s | burn_time=%.1f",
            sat_obj.sat_id,
            remaining_dv,
            burn_time,
        )

        return maneuver

    # ---------------------------------------------------------------- #
    #  LOS window search
    # ---------------------------------------------------------------- #

    def _find_upload_window(
        self,
        sat_state: NDArray[np.float64],
        burn_time: float,
        current_sim_time: float,
    ) -> Optional[LOSWindow]:
        """Find a ground station pass to upload the evasion command.  # PHASE 7 COMM

        Implements the Predictive Blind Zone Scheduling (Booklet Sec 5.4):
        1. Sweep satellite trajectory from current time to burn_time.
        2. Compute T_upload = T_burn − 10s (signal delay).
        3. Find the latest window [W_start, W_end] where W_start ≤ T_upload.
        4. If no past window exists (blackout), find the NEXT available
           window after current_sim_time and log a Communication Blackout.

        Parameters
        ----------
        sat_state : ndarray, shape (6,)
        burn_time : float
        current_sim_time : float

        Returns
        -------
        window : LOSWindow or None
        """
        if not self.stations:
            return None

        # PHASE 7 COMM — Propagate satellite from current time beyond burn_time
        # to find both past and future LOS windows. Ensure we always sweep
        # at least 1 full orbit (3600s) even for imminent short-notice maneuvers.
        look_duration = max(burn_time - current_sim_time, 3600.0)
        if look_duration <= 0:
            return None

        step_s = 60.0  # coarse sweep
        n_steps = max(1, int(look_duration / step_s))
        actual_dt = look_duration / n_steps

        # Propagate and collect positions
        sat_positions = np.empty((n_steps + 1, 3), dtype=np.float64)
        state = sat_state.copy()
        sat_positions[0] = state[:3]

        for i in range(n_steps):
            state = OrbitalMechanics.rk4_step(state, actual_dt)
            sat_positions[i + 1] = state[:3]

        # Find all LOS windows in the sweep  # PHASE 7 COMM
        windows = find_los_windows(
            sat_positions_timeline=sat_positions,
            start_time=current_sim_time,
            step_s=actual_dt,
            stations=self.stations,
        )

        # PHASE 7 COMM — Step 3: Find the latest past window before T_upload
        past_window = find_last_pass_before(
            target_time=burn_time,
            windows=windows,
            signal_delay_s=SIGNAL_DELAY_S,
        )

        if past_window is not None:
            return past_window

        # PHASE 7 COMM — Step 4: Blind Zone fallback — find next available
        # future window and log the blackout event.
        future_window = find_next_pass_after(
            target_time=current_sim_time,
            windows=windows,
        )

        if future_window is not None:
            audit_logger.warning(
                "PHASE 7 COMM | BLIND ZONE | No past LOS window before "
                "burn_time=%.0f. Next available window: %s [%.0f–%.0f]",
                burn_time,
                future_window.station_id,
                future_window.start_time,
                future_window.end_time,
            )
            return future_window

        # PHASE 7 COMM — Total communication blackout failure
        audit_logger.error(
            "PHASE 7 COMM | Communication Blackout Failure | "
            "No LOS windows found in %.0fs sweep",
            look_duration,
        )
        return None

    # ---------------------------------------------------------------- #
    #  Maneuver formatting
    # ---------------------------------------------------------------- #

    @staticmethod
    def format_maneuver_request(
        maneuver: PlannedManeuver,
        sim_start_dt: datetime,
    ) -> dict:
        """Format a PlannedManeuver as a ManeuverScheduleRequest payload.

        Matches Booklet Section 4.2 schema:
        ```json
        {
            "satelliteId": "SAT-Alpha-04",
            "maneuver_sequence": [
                {
                    "burn_id": "EVASION_BURN_1",
                    "burnTime": "2026-03-12T14:15:30.000Z",
                    "deltaV_vector": {"x": 0.002, "y": 0.015, "z": -0.001}
                },
                {
                    "burn_id": "RECOVERY_BURN_1",
                    "burnTime": "2026-03-12T15:45:30.000Z",
                    "deltaV_vector": {"x": -0.0019, "y": -0.014, "z": 0.001}
                }
            ]
        }
        ```

        Parameters
        ----------
        maneuver : PlannedManeuver
        sim_start_dt : datetime
            Absolute datetime of sim_time=0.

        Returns
        -------
        request : dict
            JSON-serialisable ManeuverScheduleRequest.
        """
        evasion_dt = sim_start_dt + timedelta(seconds=maneuver.evasion_burn_time)
        recovery_dt = sim_start_dt + timedelta(seconds=maneuver.recovery_burn_time)

        return {
            "satelliteId": maneuver.sat_id,
            "maneuver_sequence": [
                {
                    "burn_id": f"EVASION_{maneuver.risk.debris_id}",
                    "burnTime": evasion_dt.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                    "deltaV_vector": {
                        "x": float(maneuver.evasion_dv_eci[0]),
                        "y": float(maneuver.evasion_dv_eci[1]),
                        "z": float(maneuver.evasion_dv_eci[2]),
                    },
                },
                {
                    "burn_id": f"RECOVERY_{maneuver.risk.debris_id}",
                    "burnTime": recovery_dt.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                    "deltaV_vector": {
                        "x": float(maneuver.recovery_dv_eci[0]),
                        "y": float(maneuver.recovery_dv_eci[1]),
                        "z": float(maneuver.recovery_dv_eci[2]),
                    },
                },
            ],
        }

    def clear_planned(self) -> None:
        """Reset the set of planned pairs (call at start of new planning cycle)."""
        self._planned_pairs.clear()
