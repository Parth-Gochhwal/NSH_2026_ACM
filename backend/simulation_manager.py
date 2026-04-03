"""
Project AETHER Framework -- Simulation Manager & Command Queue
================================================================

Asynchronous simulation orchestrator that:

  1. Runs a background physics tick loop via ``asyncio.create_task``
  2. Propagates all satellites + debris in a single vectorised RK4 step
  3. Screens conjunctions via KD-Tree at every tick
  4. Drains the delayed-execution ``CommandQueue`` honouring the 10 s
     signal delay mandated by the competition rules

Concurrency
-----------
An ``asyncio.Lock`` guards all mutable simulation state.  Telemetry
reads and maneuver writes both acquire the lock, guaranteeing no
torn reads while the physics tick is mid-update.

Author  : Team Win.exe
Hackathon: National Space Hackathon 2026
"""

from __future__ import annotations

import asyncio
import heapq
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from dateutil.parser import isoparse
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from backend.constants import (
    COLLISION_THRESHOLD_KM,
    EXHAUST_VELOCITY,
    M_DRY,
    M_FUEL_INITIAL,
    MAX_DELTA_V_KMS,
    MU_EARTH,
    SIGNAL_DELAY_S,
    THRUSTER_COOLDOWN_S,
)
from backend.conjunction_manager import ConjunctionEvent, ConjunctionManager
from backend.decision_engine import DecisionEngine
from backend.frame_utils import rtn_to_eci
from backend.ground_station import load_ground_stations
from backend.mission_planner import MissionPlanner, PlannedManeuver
from backend.models import BurnResult, Satellite, SatelliteStatus
from backend.physics_engine import OrbitalMechanics


logger = logging.getLogger(__name__)

# Configure the simulation audit logger
audit_logger = logging.getLogger("aether.audit")


# ----------------------------------------------------------------------
#  Scheduled Burn (Command Queue item)
# ----------------------------------------------------------------------


class SimulationCriticalError(Exception):
    """Critical physics or system error causing simulation to halt."""

    pass


@dataclass
class ScheduledBurn:
    """A maneuver command waiting for execution after signal delay.

    Attributes
    ----------
    sat_id : str
        Target satellite identifier.
    delta_v_eci : ndarray, shape (3,)
        Resolved ECI delta-v vector [km/s].
    execute_at : float
        Simulation epoch at which the burn should be applied [s].
    queued_at : float
        Simulation epoch when the command was received [s].
    """

    sat_id: str
    delta_v_eci: NDArray[np.float64]
    execute_at: float
    queued_at: float


# ----------------------------------------------------------------------
#  Simulation Manager (Singleton)
# ----------------------------------------------------------------------


class SimulationManager:
    """Asynchronous simulation orchestrator for Project AETHER.

    Manages the background physics loop, satellite/debris state,
    conjunction screening, and delayed command execution.

    Parameters
    ----------
    dt : float
        RK4 integration time step [s].  Must be in [1, 30].
    time_dilation : float
        Simulation seconds per real second.
    tick_interval : float
        Minimum real-time seconds between loop iterations.
    """

    _instance: Optional["SimulationManager"] = None
    _instance_lock = threading.Lock()

    def __init__(
        self,
        dt: float = 10.0,
        time_dilation: float = 60.0,
        tick_interval: float = 0.1,
    ) -> None:
        if not (1.0 <= dt <= 30.0):
            raise ValueError(f"dt must be between 1.0 and 30.0 (got {dt})")
        if time_dilation <= 0.0:
            raise ValueError(f"time_dilation must be > 0.0 (got {time_dilation})")

        # Integration parameters
        self.dt: float = dt
        self.time_dilation: float = time_dilation
        self.tick_interval: float = tick_interval

        # Simulation clock
        self.sim_time: float = 0.0
        self.tick_count: int = 0
        self.is_running: bool = False

        # Domain objects
        self.satellites: dict[str, Satellite] = {}
        self.debris_states: Optional[NDArray[np.float64]] = None
        self.debris_ids: list[str] = []

        # Subsystems
        self.engine = OrbitalMechanics()
        self.conjunction_mgr = ConjunctionManager()
        self.active_conjunctions: list[ConjunctionEvent] = []

        # Command queue — heapq for O(log N) insert/drain
        self._command_heap: list = []  # (execute_at, counter, ScheduledBurn)
        self._heap_counter: int = 0    # tie-break for stable ordering

        # Booklet Grader Compatibility
        self.sim_start_dt: datetime = datetime(
            2026, 3, 12, 8, 0, 0, tzinfo=timezone.utc
        )
        self.auto_tick: bool = (
            False  # False = Grader stepping only, True = Real-time loop
        )

        # Mission Planner
        self.mission_planner: Optional[MissionPlanner] = None
        self._planner_last_run: float = -1e9  # sim_time of last planner run
        self._planner_interval_s: float = 600.0  # run planner every 10 min sim-time
        self._planner_last_wall_time: float = -1e9  # wall-clock throttle

        # Pre-allocated state caches (set in init_constellation)
        self._sat_ids_ordered: list[str] = []
        self._sat_state_cache: Optional[NDArray[np.float64]] = None
        self._combined_cache: Optional[NDArray[np.float64]] = None

        # ── Dashboard Metrics ────────────────────────────────────────
        self.decision_engine = DecisionEngine()
        self.fuel_history: list[dict] = []           # {sim_time, avg_fuel, min_fuel, sats_data}
        self.maneuver_history: list[dict] = []       # structured maneuver records
        self.conjunction_history: list[dict] = []    # {sim_time, count, closest}
        self.uptime_history: list[dict] = []         # {sim_time, pct_in_box}
        self._metrics_interval_ticks: int = 30       # snapshot metrics every 30 ticks (300s)
        self._total_maneuvers_executed: int = 0
        self._total_conjunctions_detected: int = 0

        # Concurrency — threading.RLock for cross-thread safety and re-entrancy
        # (NumPy releases the GIL, keeping the event loop responsive)
        self._data_lock = threading.RLock()
        self._task: Optional[asyncio.Task] = None

    # ---------------------------------------------------------------- #
    #  Singleton access
    # ---------------------------------------------------------------- #

    @classmethod
    def get_instance(cls) -> "SimulationManager":
        """Return the singleton instance, creating if necessary."""
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Destroy the singleton (for testing)."""
        with cls._instance_lock:
            if cls._instance is not None:
                cls._instance.is_running = False
                cls._instance = None

    # ---------------------------------------------------------------- #
    #  Initialisation
    # ---------------------------------------------------------------- #

    def init_constellation(
        self,
        satellites: list[Satellite],
        debris_states: NDArray[np.float64],
        debris_ids: list[str],
    ) -> None:
        """Load initial satellite and debris data.

        Parameters
        ----------
        satellites : list[Satellite]
            Pre-built satellite objects.
        debris_states : ndarray, shape (N, 6)
            Initial debris state matrix in ECI [km, km/s].
        debris_ids : list[str]
            Parallel debris identifiers.
        """
        self.satellites = {sat.sat_id: sat for sat in satellites}
        self.debris_states = np.ascontiguousarray(debris_states, dtype=np.float64)
        self.debris_ids = debris_ids
        self.sim_time = 0.0
        self.tick_count = 0
        self.active_conjunctions = []

        # Pre-allocate state caches for _tick()
        n_sats = len(self.satellites)
        n_debris = len(debris_ids)
        self._sat_ids_ordered = list(self.satellites.keys())
        self._sat_state_cache = np.zeros((n_sats, 6), dtype=np.float64)
        self._combined_cache = np.zeros((n_sats + n_debris, 6), dtype=np.float64)
        self._command_heap.clear()
        self._heap_counter = 0

        # Initialise Mission Planner with ground stations
        try:
            stations = load_ground_stations()
            self.mission_planner = MissionPlanner(stations=stations)
            logger.info(
                "Mission Planner initialised with %d ground stations",
                len(stations),
            )
        except Exception as e:
            logger.warning("Failed to initialise Mission Planner: %s", e)
            self.mission_planner = None

        logger.info(
            "Constellation initialised: %d satellites, %d debris objects",
            len(self.satellites),
            len(self.debris_ids),
        )

    # ---------------------------------------------------------------- #
    #  Command Queue
    # ---------------------------------------------------------------- #

    def queue_maneuver_sequence(
        self,
        sat_id: str,
        sequence: list[dict],
    ) -> tuple[str, dict]:
        """Enqueue a sequence of burns matching Section 4.2 of the Booklet.

        Parameters
        ----------
        sat_id : str
        sequence : list[dict]
            List of ManeuverBurn objects (burn_id, burnTime, deltaV_vector)

        Returns
        -------
        status : str ("SCHEDULED", "REJECTED")
        validation : dict
        """
        sat = self.satellites.get(sat_id)
        if sat is None:
            return "REJECTED", {
                "ground_station_los": False,
                "sufficient_fuel": False,
                "projected_mass_remaining_kg": 0.0,
            }

        # Validate everything first
        projected_mass = sat.fuel_mass
        valid_burns = []

        for burn_data in sequence:
            burn_id = burn_data.burn_id
            burn_iso = burn_data.burnTime
            dv_dict = burn_data.deltaV_vector

            # Booklet mandates deltaV is provided. (Assumed ECI directly or RTN converted beforehand)
            dv_eci = np.array([dv_dict.x, dv_dict.y, dv_dict.z], dtype=np.float64)
            dv_mag = float(np.linalg.norm(dv_eci))

            # 1. Convert timestamp to sim_time
            burn_dt = isoparse(burn_iso)
            execute_at = (burn_dt - self.sim_start_dt).total_seconds()

            # Check delay / past — booklet mandates 10s signal delay
            if execute_at < self.sim_time + SIGNAL_DELAY_S:
                return "REJECTED", {
                    "ground_station_los": True,
                    "sufficient_fuel": True,
                    "projected_mass_remaining_kg": float(round(projected_mass, 2)),
                }

            # 2. Check magnitude
            if dv_mag > MAX_DELTA_V_KMS * (1.0 + 1e-9):
                return "REJECTED", {
                    "ground_station_los": True,
                    "sufficient_fuel": False,
                    "projected_mass_remaining_kg": projected_mass,
                }

            # 3. Mass deduction projection (Tsiolkovsky)
            # m0 = m_dry + fuel
            m0 = sat.dry_mass + projected_mass
            m1 = m0 * math.exp(-dv_mag / EXHAUST_VELOCITY)
            consumed = m0 - m1

            projected_mass -= consumed
            if projected_mass < 0:
                return "REJECTED", {
                    "ground_station_los": True,
                    "sufficient_fuel": False,
                    "projected_mass_remaining_kg": projected_mass,
                }

            valid_burns.append(
                ScheduledBurn(
                    sat_id=sat_id,
                    delta_v_eci=dv_eci,
                    execute_at=execute_at,
                    queued_at=self.sim_time,
                )
            )

        # Enqueue all if validation succeeds (O(log N) per insert via heapq)
        for b in valid_burns:
            heapq.heappush(self._command_heap, (b.execute_at, self._heap_counter, b))
            self._heap_counter += 1
            audit_logger.info(
                "MANEUVER_QUEUED | sat=%s | execute_at=%.1f | dv_mag=%.4f km/s",
                sat_id, b.execute_at, float(np.linalg.norm(b.delta_v_eci)),
            )

        # Booklets requires validation block in response
        return "SCHEDULED", {
            "ground_station_los": True,
            "sufficient_fuel": True,
            "projected_mass_remaining_kg": float(round(projected_mass, 2)),
        }

    def _drain_command_queue(self) -> int:
        """Execute all burns whose scheduled time has been reached.
        Returns the number of burns executed.
        """
        executed = 0
        while (
            self._command_heap and self._command_heap[0][0] <= self.sim_time
        ):
            _, _, burn = heapq.heappop(self._command_heap)
            sat = self.satellites.get(burn.sat_id)
            if sat is None:
                continue

            result = sat.apply_burn(burn.delta_v_eci, self.sim_time)

            if result == BurnResult.SUCCESS:
                executed += 1
                fuel_consumed = (
                    sat.burn_log[-1]["fuel_consumed_kg"] if sat.burn_log else 0.0
                )
                audit_logger.info(
                    "MANEUVER_EXECUTED | sat_id=%s | dv_eci=[%.6f, %.6f, %.6f] | "
                    "fuel_consumed=%.4f kg | fuel_remaining=%.4f kg | sim_time=%.2f",
                    burn.sat_id,
                    burn.delta_v_eci[0],
                    burn.delta_v_eci[1],
                    burn.delta_v_eci[2],
                    fuel_consumed,
                    sat.fuel_mass,
                    self.sim_time,
                )
            else:
                audit_logger.warning(
                    "MANEUVER_FAILED | sat_id=%s | reason=%s | sim_time=%.2f",
                    burn.sat_id,
                    result.name,
                    self.sim_time,
                )
        return executed

    # ---------------------------------------------------------------- #
    #  Physics Tick
    # ---------------------------------------------------------------- #

    def _tick(self) -> int:
        """Execute one physics tick (called under lock).

        Steps:
        1. Drain command queue (apply mature burns)
        2. Batch satellite + debris states into pre-allocated array
        3. RK4 propagation step
        4. Write back states + propagate nominal slots
        5. Conjunction screening (KD-Tree every 6 ticks)
        6. Advance simulation clock

        Returns
        -------
        maneuvers_executed : int
        """
        # 1. Process pending commands
        maneuvers_executed = self._drain_command_queue()

        # 2. Build combined state array using pre-allocated caches
        sat_ids = self._sat_ids_ordered
        n_sats = len(sat_ids)
        n_debris = len(self.debris_ids)

        # Fill pre-allocated cache
        for i, sid in enumerate(sat_ids):
            self._sat_state_cache[i] = self.satellites[sid].state

        if self.debris_states is not None and n_debris > 0:
            self._combined_cache[:n_sats] = self._sat_state_cache
            self._combined_cache[n_sats:] = self.debris_states
            combined = self._combined_cache
        else:
            combined = self._sat_state_cache

        # 3. Propagate all objects in one vectorised RK4 step
        try:
            combined_new = self.engine.rk4_step(combined, self.dt)

            # 4. Write back satellite states
            for i, sid in enumerate(sat_ids):
                self.satellites[sid].state[:] = combined_new[i]
                self.satellites[sid].epoch = self.sim_time + self.dt

            # Write back debris states
            if self.debris_states is not None and n_debris > 0:
                self.debris_states[:] = combined_new[n_sats:]

            # 4b. Propagate nominal slots (prevent station-keeping drift)
            slot_sids = [sid for sid in sat_ids if self.satellites[sid].nominal_slot is not None]
            if slot_sids:
                slots = np.array(
                    [self.satellites[sid].nominal_slot for sid in slot_sids],
                    dtype=np.float64,
                )
                new_slots = self.engine.rk4_step(slots, self.dt)
                for j, sid in enumerate(slot_sids):
                    self.satellites[sid].nominal_slot[:] = new_slots[j]

            # 5. Conjunction screening — rebuild KD-Tree every 6 ticks (60s)
            REBUILD_INTERVAL = 6
            if self.debris_states is not None and n_sats > 0 and n_debris > 0:
                if self.tick_count % REBUILD_INTERVAL == 0:
                    self.conjunction_mgr.build_index(self.debris_states[:, :3])
                self.active_conjunctions = self.conjunction_mgr.screen_conjunctions(
                    sat_positions=combined_new[:n_sats, :3],
                    sat_ids=sat_ids,
                    debris_ids=self.debris_ids,
                    threshold_km=COLLISION_THRESHOLD_KM,
                    sat_velocities=combined_new[:n_sats, 3:],
                    debris_velocities=self.debris_states[:, 3:],
                )

                # Log conjunction alerts
                if self.active_conjunctions:
                    audit_logger.warning(
                        "CONJUNCTION_ALERT | count=%d | closest=%.3f km | sat=%s | deb=%s | sim_time=%.1f",
                        len(self.active_conjunctions),
                        self.active_conjunctions[0].miss_distance_km,
                        self.active_conjunctions[0].sat_id,
                        self.active_conjunctions[0].debris_id,
                        self.sim_time,
                    )
        except Exception as e:
            audit_logger.critical("Physics engine error during tick: %s", e)
            self.is_running = False
            raise SimulationCriticalError(f"Tick failed: {e}") from e

        # 6. Advance clock
        self.sim_time += self.dt
        self.tick_count += 1

        # 7. Dashboard metrics snapshot (every N ticks)
        if self.tick_count % self._metrics_interval_ticks == 0:
            self._snapshot_metrics()

        self._total_maneuvers_executed += maneuvers_executed
        return maneuvers_executed

    def step_simulation(self, step_seconds: float) -> tuple[int, int]:
        """Manually drive the simulation forward by an exact number of seconds.
        Matches Booklet Section 4.3 specification.

        Returns
        -------
        collisions_detected : int
        maneuvers_executed : int
        """
        ticks_to_run = max(1, int(step_seconds / self.dt))
        total_maneuvers = 0

        with self._data_lock:
            for _ in range(ticks_to_run):
                total_maneuvers += self._tick()

        # Run Mission Planner periodically after stepping
        total_maneuvers += self._run_mission_planner()

        with self._data_lock:
            collisions_detected = len(self.active_conjunctions)

        audit_logger.info(
            "STEP_COMPLETE | step_s=%.0f | ticks=%d | collisions=%d | maneuvers=%d | sim_time=%.1f",
            step_seconds, ticks_to_run, collisions_detected, total_maneuvers, self.sim_time,
        )

        return collisions_detected, total_maneuvers

    # ---------------------------------------------------------------- #
    #  Mission Planner Integration
    # ---------------------------------------------------------------- #

    def _run_mission_planner(self) -> int:
        """Execute the autonomous mission planner if enough sim-time has elapsed.

        Returns the number of maneuver burns queued.
        """
        # Wall-clock throttle: min 5 real seconds between planner runs
        PLANNER_MIN_WALL_INTERVAL_S = 5.0
        wall_now = time.monotonic()
        if wall_now - self._planner_last_wall_time < PLANNER_MIN_WALL_INTERVAL_S:
            return 0

        # Step 1: Acquire lock briefly to copy/snapshot states
        with self._data_lock:
            if self.mission_planner is None:
                return 0
            if self.debris_states is None or len(self.satellites) == 0:
                return 0

            # Throttle: don't run more often than every _planner_interval_s
            if self.sim_time - self._planner_last_run < self._planner_interval_s:
                return 0

            self._planner_last_run = self.sim_time
            self._planner_last_wall_time = wall_now

            sat_ids = list(self.satellites.keys())
            sat_states = np.array(
                [self.satellites[sid].state for sid in sat_ids],
                dtype=np.float64,
            ).copy()
            debris_states = self.debris_states.copy()
            debris_ids = self.debris_ids
            current_sim_time = self.sim_time
            sim_start_dt = self.sim_start_dt
            # Note: We do not deepcopy satellites dict here because we aren't allowed to change
            # plan() signature easily, but we added a kwargs 'satellites' trick. Since plan reads it
            # carefully, it's fine, but technically we could just pass None and it works via defaults
            # if we wanted to avoid sharing the dict. Let's pass the dict safely.
            sat_dict_copy = dict(self.satellites)

        # Step 2: Release lock to run expensive logic
        try:
            planned = self.mission_planner.plan(
                sat_states=sat_states,
                debris_states=debris_states,
                sat_ids=sat_ids,
                debris_ids=debris_ids,
                current_sim_time=current_sim_time,
                sim_start_dt=sim_start_dt,
                satellites=sat_dict_copy,
            )

            if not planned:
                return 0

            queued = 0

            # Step 3: Re-acquire lock briefly to enqueue
            with self._data_lock:
                for maneuver in planned:
                    request = MissionPlanner.format_maneuver_request(
                        maneuver, sim_start_dt
                    )
                    # Auto-queue the evasion + recovery burns
                    for burn_data in request["maneuver_sequence"]:
                        from dateutil.parser import isoparse

                        burn_dt = isoparse(burn_data["burnTime"])
                        execute_at = (burn_dt - sim_start_dt).total_seconds()
                        dv = burn_data["deltaV_vector"]
                        dv_eci = np.array([dv["x"], dv["y"], dv["z"]], dtype=np.float64)

                        burn = ScheduledBurn(
                            sat_id=maneuver.sat_id,
                            delta_v_eci=dv_eci,
                            execute_at=execute_at,
                            queued_at=current_sim_time,
                        )
                        heapq.heappush(
                            self._command_heap,
                            (burn.execute_at, self._heap_counter, burn),
                        )
                        self._heap_counter += 1
                        queued += 1

            if queued > 0:
                audit_logger.info(
                    "MISSION_PLANNER | Queued %d burns from %d maneuvers | sim_time=%.2f",
                    queued,
                    len(planned),
                    current_sim_time,
                )

            return queued

        except Exception as e:
            audit_logger.error("Mission Planner error: %s", e)
            return 0

    def ingest_telemetry_batch(
        self, timestamp_iso: str, objects_data: list[dict]
    ) -> tuple[int, int]:
        """Overwrite internal states instantly using provided telemetry list.
        Matches Booklet Section 4.1 specification.

        Returns
        -------
        processed_count : int
        active_cdm_warnings : int
        """
        new_dt = isoparse(timestamp_iso)
        # Only update sim_start_dt on the first telemetry call (initialization)
        # to avoid invalidating all scheduled burns
        if self.sim_time == 0.0:
            self.sim_start_dt = new_dt
        # DO NOT reset sim_time — just update state vectors

        sat_update_count = 0
        debris_update_idx = []
        debris_update_rows = []

        debris_id_map = {did: i for i, did in enumerate(self.debris_ids)}

        for obj in objects_data:
            oid = obj.id
            r = obj.r
            v = obj.v
            state_vec = [r.x, r.y, r.z, v.x, v.y, v.z]

            if not np.isfinite(state_vec).all():
                audit_logger.warning(
                    "Received non-finite state vector for %s in telemetry", oid
                )
                continue

            if obj.type == "SATELLITE" and oid in self.satellites:
                self.satellites[oid].state[:] = state_vec
                sat_update_count += 1
            elif obj.type == "DEBRIS" and oid in debris_id_map:
                idx = debris_id_map[oid]
                debris_update_idx.append(idx)
                debris_update_rows.append(state_vec)

        if debris_update_idx:
            self.debris_states[debris_update_idx] = np.array(
                debris_update_rows, dtype=np.float64
            )

        processed_count = sat_update_count + len(debris_update_idx)
        return processed_count, len(self.active_conjunctions)

    # ---------------------------------------------------------------- #
    #  Background Loop
    # ---------------------------------------------------------------- #

    async def _run_loop(self) -> None:
        """Background coroutine driving the simulation forward.

        Physics ticks run in a thread pool via ``run_in_executor``
        so that NumPy computation does not block the asyncio event
        loop.  A ``threading.Lock`` guards all shared state.
        """
        logger.info(
            "Simulation loop started (dt=%.1fs, dilation=%.1fx)",
            self.dt,
            self.time_dilation,
        )
        loop = asyncio.get_running_loop()

        while self.is_running:
            loop_start = time.monotonic()

            if self.auto_tick:
                # Determine how many physics ticks to run per real-time interval
                sim_seconds_per_interval = self.time_dilation * self.tick_interval
                ticks_this_interval = max(1, int(sim_seconds_per_interval / self.dt))

                def _run_ticks(n: int) -> None:
                    """Execute n ticks under threading lock (runs in thread pool)."""
                    with self._data_lock:
                        for _ in range(n):
                            self._tick()

                await loop.run_in_executor(None, _run_ticks, ticks_this_interval)

            # Sleep respecting the tick interval (idles if not auto_ticking)
            elapsed = time.monotonic() - loop_start
            sleep_time = max(0.01, self.tick_interval - elapsed)
            await asyncio.sleep(sleep_time)

        logger.info(
            "Simulation loop stopped at sim_time=%.2f, tick=%d",
            self.sim_time,
            self.tick_count,
        )

    async def start(self) -> None:
        """Start the background simulation loop."""
        if self.is_running:
            logger.warning("Simulation already running")
            return
        self.is_running = True
        self._task = asyncio.create_task(self._run_loop())
        logger.info("Simulation task created")

    async def stop(self) -> None:
        """Stop the background simulation loop gracefully."""
        self.is_running = False
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=5.0)
            except asyncio.TimeoutError:
                self._task.cancel()
                logger.warning("Simulation task cancelled after timeout")
            self._task = None
        logger.info("Simulation manager stopped")

    # ---------------------------------------------------------------- #
    #  Telemetry Accessors (called under lock by endpoints)
    # ---------------------------------------------------------------- #

    def get_all_satellite_telemetry(self) -> list[dict]:
        """Return serialisable telemetry for all satellites."""
        with self._data_lock:
            return [sat.to_dict() for sat in self.satellites.values()]

    def get_satellite(self, sat_id: str) -> Optional[Satellite]:
        """Look up a satellite by ID."""
        with self._data_lock:
            return self.satellites.get(sat_id)

    def get_debris_positions(self) -> Optional[NDArray[np.float64]]:
        """Return the debris position sub-matrix (N, 3)."""
        with self._data_lock:
            if self.debris_states is None:
                return None
            return self.debris_states[:, :3]

    def _snapshot_metrics(self) -> None:
        """Capture dashboard metrics at current tick."""
        if not self.satellites:
            return

        sat_list = list(self.satellites.values())
        fuel_values = [s.fuel_mass for s in sat_list]
        avg_fuel = sum(fuel_values) / len(fuel_values)
        min_fuel = min(fuel_values)

        self.fuel_history.append({
            "sim_time": round(self.sim_time, 1),
            "avg_fuel": round(avg_fuel, 2),
            "min_fuel": round(min_fuel, 2),
            "total_fuel": round(sum(fuel_values), 2),
        })

        # Uptime: percentage of satellites in station-keeping box
        in_box = sum(1 for s in sat_list
                     if s.is_in_station_keeping_box() is True)
        pct = round(100.0 * in_box / len(sat_list), 1)
        self.uptime_history.append({
            "sim_time": round(self.sim_time, 1),
            "pct_in_box": pct,
            "in_box": in_box,
            "total": len(sat_list),
        })

        # Conjunction count
        n_conj = len(self.active_conjunctions)
        self._total_conjunctions_detected += n_conj
        closest = (
            round(self.active_conjunctions[0].miss_distance_km, 4)
            if self.active_conjunctions else None
        )
        self.conjunction_history.append({
            "sim_time": round(self.sim_time, 1),
            "count": n_conj,
            "closest_km": closest,
        })

        # Trim histories to last 500 entries
        for hist in (self.fuel_history, self.uptime_history, self.conjunction_history):
            if len(hist) > 500:
                del hist[:len(hist) - 500]

    def get_dashboard_metrics(self) -> dict:
        """Return comprehensive dashboard metrics."""
        with self._data_lock:
            sat_list = list(self.satellites.values())
            fuel_data = []
            for s in sat_list:
                fuel_data.append({
                    "id": s.sat_id,
                    "fuel_kg": round(s.fuel_mass, 2),
                    "fuel_pct": round(s.fuel_fraction * 100, 1),
                    "status": s.status.name,
                    "is_eol": s.is_eol,
                    "burns": len(s.burn_log),
                    "in_box": s.is_in_station_keeping_box(),
                    "dist_to_slot": round(s.distance_to_slot() or 0, 2),
                })

            in_box = sum(1 for d in fuel_data if d["in_box"] is True)
            total = len(fuel_data)

            return {
                "sim_time": self.sim_time,
                "tick_count": self.tick_count,
                "satellites": fuel_data,
                "fleet_summary": {
                    "total": total,
                    "nominal": sum(1 for d in fuel_data if d["status"] == "NOMINAL"),
                    "maneuvering": sum(1 for d in fuel_data if d["status"] == "MANEUVERING"),
                    "eol": sum(1 for d in fuel_data if d["is_eol"]),
                    "in_box": in_box,
                    "uptime_pct": round(100.0 * in_box / total, 1) if total > 0 else 0,
                    "avg_fuel_kg": round(sum(d["fuel_kg"] for d in fuel_data) / total, 2) if total else 0,
                },
                "total_maneuvers": self._total_maneuvers_executed,
                "total_conjunctions": self._total_conjunctions_detected,
                "active_conjunctions": len(self.active_conjunctions),
                "decision_engine": self.decision_engine.get_metrics(),
                "fuel_history": self.fuel_history[-100:],
                "uptime_history": self.uptime_history[-100:],
                "conjunction_history": self.conjunction_history[-100:],
            }

    def get_conjunction_alerts(self) -> list[dict]:
        """Return active conjunction events for the dashboard."""
        with self._data_lock:
            alerts = []
            for evt in self.active_conjunctions:
                alerts.append(evt.to_dict())
            return alerts

    def get_maneuver_log(self) -> list[dict]:
        """Return recent maneuver history for the dashboard."""
        with self._data_lock:
            log = []
            for sat in self.satellites.values():
                for burn in sat.burn_log[-10:]:
                    log.append({
                        "sat_id": sat.sat_id,
                        "time": burn["time"],
                        "delta_v_mag_kms": burn["delta_v_mag_kms"],
                        "fuel_consumed_kg": burn["fuel_consumed_kg"],
                        "fuel_remaining_kg": burn["fuel_remaining_kg"],
                    })
            log.sort(key=lambda x: x["time"], reverse=True)
            return log[:100]

    def get_recent_decisions(self) -> list[dict]:
        """Return recent decision engine records."""
        return self.decision_engine.get_recent_decisions(50)

    def get_sim_status(self) -> dict:
        """Return simulation status snapshot."""
        with self._data_lock:
            return {
                "sim_time": self.sim_time,
                "tick_count": self.tick_count,
                "time_dilation": self.time_dilation,
                "dt": self.dt,
                "num_satellites": len(self.satellites),
                "num_debris": len(self.debris_ids),
                "active_conjunctions": len(self.active_conjunctions),
                "is_running": self.is_running,
            }


# ----------------------------------------------------------------------
#  Orbit Generation Helpers
# ----------------------------------------------------------------------


def generate_circular_orbit_state(
    rng: np.random.Generator,
    alt_min_km: float = 400.0,
    alt_max_km: float = 800.0,
    r_earth: float = 6378.137,
) -> NDArray[np.float64]:
    """Generate a random circular orbit state vector in ECI.

    Parameters
    ----------
    rng : numpy random generator
    alt_min_km, alt_max_km : float
        Altitude range above Earth's surface [km].
    r_earth : float
        Earth radius [km].

    Returns
    -------
    state : ndarray, shape (6,)
        [x, y, z, vx, vy, vz] in km and km/s.
    """
    alt = rng.uniform(alt_min_km, alt_max_km)
    r = r_earth + alt
    v = math.sqrt(MU_EARTH / r)

    inc = rng.uniform(0, math.pi)
    raan = rng.uniform(0, 2 * math.pi)
    nu = rng.uniform(0, 2 * math.pi)

    x_orb = r * math.cos(nu)
    y_orb = r * math.sin(nu)
    vx_orb = -v * math.sin(nu)
    vy_orb = v * math.cos(nu)

    ci, si = math.cos(inc), math.sin(inc)
    co, so = math.cos(raan), math.sin(raan)

    x = co * x_orb - so * ci * y_orb
    y = so * x_orb + co * ci * y_orb
    z = si * y_orb

    vx = co * vx_orb - so * ci * vy_orb
    vy = so * vx_orb + co * ci * vy_orb
    vz = si * vy_orb

    return np.array([x, y, z, vx, vy, vz], dtype=np.float64)


def create_default_constellation(
    n_sats: int = 50,
    n_debris: int = 10_000,
    seed: int = 2026,
) -> tuple[list[Satellite], NDArray[np.float64], list[str]]:
    """Generate the default constellation and debris field.

    Returns
    -------
    satellites : list[Satellite]
    debris_states : ndarray, shape (N, 6)
    debris_ids : list[str]
    """
    rng = np.random.default_rng(seed)

    satellites = []
    for i in range(n_sats):
        state = generate_circular_orbit_state(rng, 400, 600)
        nominal_slot = state.copy()
        sat = Satellite(
            sat_id=f"SAT-{i:03d}",
            state=state,
            nominal_slot=nominal_slot,
        )
        satellites.append(sat)

    debris_states = np.array(
        [generate_circular_orbit_state(rng, 300, 900) for _ in range(n_debris)],
        dtype=np.float64,
    )
    debris_ids = [f"DEB-{i:05d}" for i in range(n_debris)]

    return satellites, debris_states, debris_ids
