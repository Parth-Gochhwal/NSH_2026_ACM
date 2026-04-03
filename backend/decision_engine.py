"""
Project AETHER Framework – Decision Engine
============================================

Standalone decision engine providing:

  1. **Risk scoring** — quantitative threat assessment per conjunction event
  2. **Global priority queue** — multi-satellite optimization
  3. **Conflict detection** — prevents conflicting maneuvers
  4. **Explainability logging** — structured JSON logs for every decision

This module wraps the existing MissionPlanner and adds a formal
decision-making layer with full auditability.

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

from backend.constants import (
    COLLISION_THRESHOLD_KM,
    EXHAUST_VELOCITY,
    MAX_DELTA_V_KMS,
    THRUSTER_COOLDOWN_S,
    SIGNAL_DELAY_S,
)
from backend.mission_propagator import RiskEntry, RiskRegistry

logger = logging.getLogger(__name__)
audit_logger = logging.getLogger("aether.audit")


# ──────────────────────────────────────────────────────────────────────
#  Risk Score Computation
# ──────────────────────────────────────────────────────────────────────


def compute_risk_score(
    miss_distance_km: float,
    relative_velocity_kms: float = 0.0,
) -> float:
    """Compute quantitative risk score for a conjunction event.

    risk_score = (1 / miss_distance_km) * relative_velocity

    Higher values indicate greater danger.

    Parameters
    ----------
    miss_distance_km : float
        Predicted minimum miss distance [km].
    relative_velocity_kms : float
        Relative velocity at TCA [km/s].

    Returns
    -------
    score : float
        Risk score (dimensionless). Higher = more dangerous.
    """
    if miss_distance_km <= 0:
        return float("inf")
    # Clamp relative velocity to a minimum of 1 km/s for scoring
    # (even slow approaches at very close range are dangerous)
    rel_vel = max(relative_velocity_kms, 1.0)
    return rel_vel / miss_distance_km


# ──────────────────────────────────────────────────────────────────────
#  Decision Record
# ──────────────────────────────────────────────────────────────────────


@dataclass
class DecisionRecord:
    """Structured record of a decision made by the engine.

    Used for explainability logging and dashboard display.
    """

    satellite_id: str
    debris_id: str
    reason: str
    risk_score: float
    tca_time: float
    miss_distance_km: float
    relative_velocity_kms: float
    action: str  # "EVADE", "MONITOR", "SKIP", "EOL_DEORBIT"
    delta_v_kms: float = 0.0
    fuel_used_kg: float = 0.0
    fuel_remaining_kg: float = 0.0
    decision_time: float = 0.0  # sim_time when decision was made
    wall_time_ms: float = 0.0  # wall-clock time for the decision

    def to_dict(self) -> dict:
        return {
            "satellite": self.satellite_id,
            "debris": self.debris_id,
            "reason": self.reason,
            "risk_score": round(self.risk_score, 2),
            "tca_time": round(self.tca_time, 1),
            "miss_distance": round(self.miss_distance_km, 4),
            "relative_velocity": round(self.relative_velocity_kms, 4),
            "action": self.action,
            "delta_v": round(self.delta_v_kms, 6),
            "fuel_used": round(self.fuel_used_kg, 4),
            "fuel_remaining": round(self.fuel_remaining_kg, 2),
            "decision_time": round(self.decision_time, 1),
            "wall_time_ms": round(self.wall_time_ms, 2),
        }


# ──────────────────────────────────────────────────────────────────────
#  Decision Engine
# ──────────────────────────────────────────────────────────────────────


class DecisionEngine:
    """Global decision engine for autonomous constellation management.

    Responsibilities:
    - Score and prioritize conjunction risks globally
    - Decide whether to act (evade) or monitor
    - Detect conflicts between satellite maneuvers
    - Log every decision with full explainability

    Parameters
    ----------
    risk_threshold : float
        Minimum risk score to trigger an evasion maneuver.
    max_concurrent_maneuvers : int
        Maximum simultaneous maneuvers across the constellation.
    """

    # Risk score thresholds
    CRITICAL_THRESHOLD = 100.0   # Immediate evasion required
    WARNING_THRESHOLD = 10.0     # Monitor closely, may need action
    SAFE_THRESHOLD = 1.0         # No action needed

    def __init__(
        self,
        risk_threshold: float = 10.0,
        max_concurrent_maneuvers: int = 10,
    ) -> None:
        self.risk_threshold = risk_threshold
        self.max_concurrent_maneuvers = max_concurrent_maneuvers

        # Decision history (ring buffer, last 500 decisions)
        self._decision_log: list[DecisionRecord] = []
        self._max_log_size = 500

        # Active maneuver tracking (sat_id -> burn_time)
        self._active_maneuvers: dict[str, float] = {}

        # Metrics
        self.total_decisions = 0
        self.total_evasions = 0
        self.total_skips = 0
        self.conjunctions_avoided = 0

    @property
    def decision_log(self) -> list[DecisionRecord]:
        """Return the decision log (most recent first)."""
        return list(reversed(self._decision_log))

    def evaluate_risks(
        self,
        registry: RiskRegistry,
        current_sim_time: float,
        satellites: dict,
    ) -> list[DecisionRecord]:
        """Evaluate all risks in the registry and make decisions.

        Parameters
        ----------
        registry : RiskRegistry
            Predicted conjunction events from the shadow propagator.
        current_sim_time : float
            Current simulation time [s].
        satellites : dict
            Satellite dictionary {sat_id: Satellite}.

        Returns
        -------
        decisions : list[DecisionRecord]
            All decisions made (including skips and monitors).
        """
        t0 = time.perf_counter()
        decisions: list[DecisionRecord] = []

        if not registry:
            return decisions

        # Score and sort all risks by priority
        scored_risks: list[tuple[float, RiskEntry]] = []
        for risk in registry.entries:
            score = compute_risk_score(
                risk.miss_distance_km,
                # Estimate relative velocity from orbital mechanics
                relative_velocity_kms=self._estimate_relative_velocity(risk),
            )
            scored_risks.append((score, risk))

        # Sort by risk score descending (highest priority first)
        scored_risks.sort(key=lambda x: -x[0])

        active_count = len(self._active_maneuvers)

        for score, risk in scored_risks:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            sat = satellites.get(risk.sat_id)

            # Check if satellite exists and is operable
            if sat is None:
                continue

            time_to_tca = risk.tca_epoch - current_sim_time

            # Decision logic
            if time_to_tca < SIGNAL_DELAY_S + 30.0:
                # TCA too soon — can't maneuver in time
                record = DecisionRecord(
                    satellite_id=risk.sat_id,
                    debris_id=risk.debris_id,
                    reason="TCA too imminent for maneuver",
                    risk_score=score,
                    tca_time=risk.tca_epoch,
                    miss_distance_km=risk.miss_distance_km,
                    relative_velocity_kms=self._estimate_relative_velocity(risk),
                    action="SKIP",
                    decision_time=current_sim_time,
                    wall_time_ms=elapsed_ms,
                )
                self.total_skips += 1

            elif score < self.SAFE_THRESHOLD:
                # Risk is negligible
                record = DecisionRecord(
                    satellite_id=risk.sat_id,
                    debris_id=risk.debris_id,
                    reason="Risk below safe threshold",
                    risk_score=score,
                    tca_time=risk.tca_epoch,
                    miss_distance_km=risk.miss_distance_km,
                    relative_velocity_kms=self._estimate_relative_velocity(risk),
                    action="MONITOR",
                    decision_time=current_sim_time,
                    wall_time_ms=elapsed_ms,
                )

            elif score < self.risk_threshold:
                # Moderate risk — monitor
                record = DecisionRecord(
                    satellite_id=risk.sat_id,
                    debris_id=risk.debris_id,
                    reason="Moderate risk — monitoring",
                    risk_score=score,
                    tca_time=risk.tca_epoch,
                    miss_distance_km=risk.miss_distance_km,
                    relative_velocity_kms=self._estimate_relative_velocity(risk),
                    action="MONITOR",
                    decision_time=current_sim_time,
                    wall_time_ms=elapsed_ms,
                )

            elif active_count >= self.max_concurrent_maneuvers:
                # Too many active maneuvers
                record = DecisionRecord(
                    satellite_id=risk.sat_id,
                    debris_id=risk.debris_id,
                    reason="Max concurrent maneuvers reached",
                    risk_score=score,
                    tca_time=risk.tca_epoch,
                    miss_distance_km=risk.miss_distance_km,
                    relative_velocity_kms=self._estimate_relative_velocity(risk),
                    action="SKIP",
                    decision_time=current_sim_time,
                    wall_time_ms=elapsed_ms,
                )
                self.total_skips += 1

            elif self._has_conflict(risk.sat_id, risk.tca_epoch):
                # Conflict with existing maneuver
                record = DecisionRecord(
                    satellite_id=risk.sat_id,
                    debris_id=risk.debris_id,
                    reason="Conflict with existing maneuver (cooldown)",
                    risk_score=score,
                    tca_time=risk.tca_epoch,
                    miss_distance_km=risk.miss_distance_km,
                    relative_velocity_kms=self._estimate_relative_velocity(risk),
                    action="SKIP",
                    decision_time=current_sim_time,
                    wall_time_ms=elapsed_ms,
                )
                self.total_skips += 1

            else:
                # ── EVADE ──
                # Estimate fuel cost
                dv_est = self._estimate_evasion_dv(risk)
                fuel_est = 0.0
                if sat and hasattr(sat, "total_mass"):
                    fuel_est = sat.total_mass * (
                        1.0 - math.exp(-abs(dv_est) / EXHAUST_VELOCITY)
                    )

                record = DecisionRecord(
                    satellite_id=risk.sat_id,
                    debris_id=risk.debris_id,
                    reason="predicted collision",
                    risk_score=score,
                    tca_time=risk.tca_epoch,
                    miss_distance_km=risk.miss_distance_km,
                    relative_velocity_kms=self._estimate_relative_velocity(risk),
                    action="EVADE",
                    delta_v_kms=dv_est,
                    fuel_used_kg=fuel_est,
                    fuel_remaining_kg=sat.fuel_mass - fuel_est if sat else 0,
                    decision_time=current_sim_time,
                    wall_time_ms=elapsed_ms,
                )
                self.total_evasions += 1
                self.conjunctions_avoided += 1
                active_count += 1

                # Track active maneuver
                self._active_maneuvers[risk.sat_id] = risk.tca_epoch

            decisions.append(record)
            self.total_decisions += 1

            # Log the decision
            self._log_decision(record)

        # Prune old active maneuvers
        self._active_maneuvers = {
            sid: tca
            for sid, tca in self._active_maneuvers.items()
            if tca > current_sim_time
        }

        return decisions

    def _has_conflict(self, sat_id: str, tca_epoch: float) -> bool:
        """Check if this satellite already has a maneuver planned near this TCA."""
        existing = self._active_maneuvers.get(sat_id)
        if existing is None:
            return False
        # Conflict if within 2 × cooldown period
        return abs(existing - tca_epoch) < 2 * THRUSTER_COOLDOWN_S

    @staticmethod
    def _estimate_relative_velocity(risk: RiskEntry) -> float:
        """Estimate relative velocity from orbital mechanics.

        For LEO objects in crossing orbits, typical relative velocity
        is 7-15 km/s. We use 10 km/s as a conservative default.
        """
        return 10.0  # Conservative estimate for LEO crossing

    @staticmethod
    def _estimate_evasion_dv(risk: RiskEntry) -> float:
        """Estimate the required Δv for evasion.

        Uses the CW approximation: Δv ≈ clearance / (2 × time_to_tca)
        """
        required_clearance = (
            COLLISION_THRESHOLD_KM * 3.0 - risk.miss_distance_km
        )
        if required_clearance <= 0:
            return 0.0

        # Assume ~half orbit lead time
        time_to_tca = max(risk.tca_epoch - 0, 3600.0)
        dv = required_clearance / (2.0 * time_to_tca)
        return max(0.001, min(dv, MAX_DELTA_V_KMS))

    def _log_decision(self, record: DecisionRecord) -> None:
        """Append decision to log and audit."""
        self._decision_log.append(record)
        if len(self._decision_log) > self._max_log_size:
            self._decision_log = self._decision_log[-self._max_log_size:]

        # Structured audit log
        audit_logger.info(
            "DECISION_ENGINE | sat=%s | debris=%s | action=%s | "
            "risk=%.2f | miss=%.4f km | dv=%.6f km/s | reason=%s",
            record.satellite_id,
            record.debris_id,
            record.action,
            record.risk_score,
            record.miss_distance_km,
            record.delta_v_kms,
            record.reason,
        )

    def get_recent_decisions(self, limit: int = 50) -> list[dict]:
        """Return recent decisions as JSON-serializable dicts."""
        return [d.to_dict() for d in self.decision_log[:limit]]

    def get_metrics(self) -> dict:
        """Return engine metrics summary."""
        return {
            "total_decisions": self.total_decisions,
            "total_evasions": self.total_evasions,
            "total_skips": self.total_skips,
            "conjunctions_avoided": self.conjunctions_avoided,
            "active_maneuvers": len(self._active_maneuvers),
        }
