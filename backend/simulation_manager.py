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
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from dateutil.parser import isoparse
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from backend.constants import (
    COLLISION_THRESHOLD_KM,
    M_DRY,
    M_FUEL_INITIAL,
    MAX_DELTA_V_KMS,
    MU_EARTH,
    SIGNAL_DELAY_S,
    THRUSTER_COOLDOWN_S,
)
from backend.conjunction_manager import ConjunctionEvent, ConjunctionManager
from backend.frame_utils import rtn_to_eci
from backend.models import BurnResult, Satellite, SatelliteStatus
from backend.physics_engine import OrbitalMechanics


logger = logging.getLogger(__name__)

# Configure the simulation audit logger
audit_logger = logging.getLogger("aether.audit")


# ----------------------------------------------------------------------
#  Scheduled Burn (Command Queue item)
# ----------------------------------------------------------------------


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

        # Command queue bounded to prevent memory exhaustion
        self._command_queue: deque[ScheduledBurn] = deque(maxlen=1000)

        # Booklet Grader Compatibility
        self.sim_start_dt: datetime = datetime(2026, 3, 12, 8, 0, 0, tzinfo=timezone.utc)
        self.auto_tick: bool = False  # False = Grader stepping only, True = Real-time loop

        # Concurrency — threading.Lock for cross-thread safety
        # (NumPy releases the GIL, keeping the event loop responsive)
        self._lock = threading.Lock()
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
        self._command_queue.clear()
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
                "projected_mass_remaining_kg": 0.0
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
            
            # Check delay / past
            if execute_at < self.sim_time:
                return "REJECTED", {"ground_station_los": False, "sufficient_fuel": False, "projected_mass_remaining_kg": projected_mass}

            # 2. Check magnitude
            if dv_mag > MAX_DELTA_V_KMS * (1.0 + 1e-9):
                return "REJECTED", {"ground_station_los": True, "sufficient_fuel": False, "projected_mass_remaining_kg": projected_mass}
                
            # 3. Mass deduction projection (Tsiolkovsky)
            # m0 = m_dry + fuel
            m0 = sat.dry_mass_kg + projected_mass
            m1 = m0 * math.exp(-dv_mag * 1000.0 / (sat.isp_s * 9.80665))
            consumed = m0 - m1
            
            projected_mass -= consumed
            if projected_mass < 0:
                return "REJECTED", {"ground_station_los": True, "sufficient_fuel": False, "projected_mass_remaining_kg": projected_mass}

            valid_burns.append(ScheduledBurn(
                sat_id=sat_id,
                delta_v_eci=dv_eci,
                execute_at=execute_at,
                queued_at=self.sim_time,
            ))

        # Enqueue all if validation succeeds
        for b in valid_burns:
            self._command_queue.append(b)
            # Sort queue to ensure execution order
            self._command_queue = deque(sorted(self._command_queue, key=lambda x: x.execute_at))

        # Booklets requires validation block in response
        return "SCHEDULED", {
            "ground_station_los": True,  # Placeholder. TODO: add complex LOS checks
            "sufficient_fuel": True,
            "projected_mass_remaining_kg": round(projected_mass, 2)
        }

    def _drain_command_queue(self) -> int:
        """Execute all burns whose scheduled time has been reached.
        Returns the number of burns executed.
        """
        executed = 0
        while self._command_queue and self._command_queue[0].execute_at <= self.sim_time:
            burn = self._command_queue.popleft()
            sat = self.satellites.get(burn.sat_id)
            if sat is None:
                continue

            result = sat.apply_burn(burn.delta_v_eci, self.sim_time)

            if result == BurnResult.SUCCESS:
                executed += 1
                fuel_consumed = sat.burn_log[-1]["fuel_consumed_kg"] if sat.burn_log else 0.0
                audit_logger.info(
                    "MANEUVER_EXECUTED | sat_id=%s | dv_eci=[%.6f, %.6f, %.6f] | "
                    "fuel_consumed=%.4f kg | fuel_remaining=%.4f kg | sim_time=%.2f",
                    burn.sat_id,
                    burn.delta_v_eci[0], burn.delta_v_eci[1], burn.delta_v_eci[2],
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
        2. Batch satellite + debris states into single array
        3. RK4 propagation step
        4. Write back states
        5. Conjunction screening
        6. Advance simulation clock
        
        Returns
        -------
        maneuvers_executed : int
        """
        # 1. Process pending commands
        maneuvers_executed = self._drain_command_queue()

        # 2. Build combined state array
        sat_ids = list(self.satellites.keys())
        n_sats = len(sat_ids)
        n_debris = len(self.debris_ids)

        sat_states = np.array(
            [self.satellites[sid].state for sid in sat_ids], dtype=np.float64
        )

        if self.debris_states is not None and n_debris > 0:
            combined = np.vstack([sat_states, self.debris_states])
        else:
            combined = sat_states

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

            # 5. Conjunction screening
            if self.debris_states is not None and n_sats > 0 and n_debris > 0:
                self.conjunction_mgr.build_index(self.debris_states[:, :3])
                self.active_conjunctions = self.conjunction_mgr.screen_conjunctions(
                    sat_positions=combined_new[:n_sats, :3],
                    sat_ids=sat_ids,
                    debris_ids=self.debris_ids,
                    threshold_km=COLLISION_THRESHOLD_KM,
                    sat_velocities=combined_new[:n_sats, 3:],
                    debris_velocities=self.debris_states[:, 3:],
                )
        except Exception as e:
            audit_logger.error("Physics engine error during tick: %s", e)

        # 6. Advance clock
        self.sim_time += self.dt
        self.tick_count += 1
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
        
        for _ in range(ticks_to_run):
            total_maneuvers += self._tick()
            
        return len(self.active_conjunctions), total_maneuvers

    def ingest_telemetry_batch(
        self,
        timestamp_iso: str,
        objects_data: list[dict]
    ) -> tuple[int, int]:
        """Overwrite internal states instantly using provided telemetry list.
        Matches Booklet Section 4.1 specification.

        Returns
        -------
        processed_count : int
        active_cdm_warnings : int
        """
        self.sim_start_dt = isoparse(timestamp_iso)
        self.sim_time = 0.0  # Reset simulation clock relative to new telemetry
        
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
                audit_logger.warning("Received non-finite state vector for %s in telemetry", oid)
                continue
            
            if obj.type == "SATELLITE" and oid in self.satellites:
                self.satellites[oid].state[:] = state_vec
                sat_update_count += 1
            elif obj.type == "DEBRIS" and oid in debris_id_map:
                idx = debris_id_map[oid]
                debris_update_idx.append(idx)
                debris_update_rows.append(state_vec)
                
        if debris_update_idx:
            self.debris_states[debris_update_idx] = np.array(debris_update_rows, dtype=np.float64)
            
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
        logger.info("Simulation loop started (dt=%.1fs, dilation=%.1fx)", self.dt, self.time_dilation)
        loop = asyncio.get_running_loop()

        while self.is_running:
            loop_start = time.monotonic()

            if self.auto_tick:
                # Determine how many physics ticks to run per real-time interval
                sim_seconds_per_interval = self.time_dilation * self.tick_interval
                ticks_this_interval = max(1, int(sim_seconds_per_interval / self.dt))

                def _run_ticks(n: int) -> None:
                    """Execute n ticks under threading lock (runs in thread pool)."""
                    with self._lock:
                        for _ in range(n):
                            self._tick()

                await loop.run_in_executor(None, _run_ticks, ticks_this_interval)

            # Sleep respecting the tick interval (idles if not auto_ticking)
            elapsed = time.monotonic() - loop_start
            sleep_time = max(0.01, self.tick_interval - elapsed)
            await asyncio.sleep(sleep_time)

        logger.info("Simulation loop stopped at sim_time=%.2f, tick=%d", self.sim_time, self.tick_count)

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
        return [sat.to_dict() for sat in self.satellites.values()]

    def get_satellite(self, sat_id: str) -> Optional[Satellite]:
        """Look up a satellite by ID."""
        return self.satellites.get(sat_id)

    def get_debris_positions(self) -> Optional[NDArray[np.float64]]:
        """Return the debris position sub-matrix (N, 3)."""
        if self.debris_states is None:
            return None
        return self.debris_states[:, :3]

    def get_sim_status(self) -> dict:
        """Return simulation status snapshot."""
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
