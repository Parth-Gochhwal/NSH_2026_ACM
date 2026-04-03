"""
Project AETHER Framework -- FastAPI Application
=================================================

RESTful API for the Autonomous Constellation Manager providing:

  - ``POST /api/telemetry``           — Telemetry Ingestion API (Sec 4.1)
  - ``POST /api/maneuver/schedule``   — Maneuver Scheduling API (Sec 4.2)
  - ``POST /api/simulate/step``       — Simulation Fast-Forward (Sec 4.3)
  - ``GET  /api/visualization/snapshot`` — Visualization API (Sec 6.3)

  (Plus legacy/debug internal endpoints under /api/*)

Lifecycle
---------
The ``lifespan`` context manager initialises the constellation,
starts the background simulation task, and cancels it on shutdown.
Note: The booklet grader triggers physics updates via /api/simulate/step.

Concurrency
-----------
The ``SimulationManager`` uses a ``threading.Lock`` to protect
shared state. All endpoint data-gathering runs inside
``asyncio.to_thread`` so that lock acquisition never blocks the
asyncio event loop.

Author  : Team Win.exe
Hackathon: National Space Hackathon 2026
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import AsyncIterator
from datetime import timedelta

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from backend.constants import MAX_DELTA_V_KMS, SIGNAL_DELAY_S
from backend.frame_utils import rtn_to_eci, eci_to_geodetic_batch, eci_to_geodetic
from backend.schemas import (
    ErrorResponse,
    TelemetryIngestRequest,
    TelemetryIngestResponse,
    ManeuverScheduleRequest,
    ManeuverScheduleResponse,
    SimulateStepRequest,
    SimulateStepResponse,
    VisualizationSnapshot,
)
from backend.simulation_manager import (
    SimulationManager,
    create_default_constellation,
)


# ----------------------------------------------------------------------
#  Logging Configuration
# ----------------------------------------------------------------------


def _configure_logging() -> None:
    fmt = logging.Formatter(
        "%(asctime)s | %(name)-20s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    console.setLevel(logging.INFO)

    audit_file = logging.FileHandler("simulation_audit.log", mode="a", encoding="utf-8")
    audit_file.setFormatter(fmt)
    audit_file.setLevel(logging.INFO)

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(console)

    audit = logging.getLogger("aether.audit")
    audit.addHandler(audit_file)
    audit.setLevel(logging.INFO)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


_configure_logging()
logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
#  Helpers — run under threading.Lock via asyncio.to_thread
# ----------------------------------------------------------------------


def _safe_burn_time(t: float) -> float:
    return -1.0 if t == float("-inf") else t


# Booklet Section 4.1 Implementation
def _process_telemetry_ingestion(
    sim: SimulationManager, req: TelemetryIngestRequest
) -> dict:
    with sim._data_lock:
        processed, warnings = sim.ingest_telemetry_batch(req.timestamp, req.objects)
        return {
            "status": "ACK",
            "processed_count": processed,
            "active_cdm_warnings": warnings,
        }


# Booklet Section 4.2 Implementation
def _process_maneuver_schedule(
    sim: SimulationManager, req: ManeuverScheduleRequest
) -> dict:
    with sim._data_lock:
        status, validation = sim.queue_maneuver_sequence(
            req.satelliteId, req.maneuver_sequence
        )
        return {"status": status, "validation": validation}


# Booklet Section 4.3 Implementation
def _process_simulate_step(sim: SimulationManager, req: SimulateStepRequest) -> dict:
    collisions, maneuvers = sim.step_simulation(req.step_seconds)
    with sim._data_lock:
        new_dt = sim.sim_start_dt + timedelta(seconds=sim.sim_time)
        return {
            "status": "STEP_COMPLETE",
            "new_timestamp": new_dt.isoformat().replace("+00:00", "Z"),
            "collisions_detected": collisions,
            "maneuvers_executed": maneuvers,
        }


# Booklet Section 6.3 Implementation
def _process_visualization_snapshot(sim: SimulationManager) -> dict:
    with sim._data_lock:
        current_dt = sim.sim_start_dt + timedelta(seconds=sim.sim_time)
        timestamp_str = current_dt.isoformat().replace("+00:00", "Z")

        # Build Satellites — batch geodetic conversion
        sat_list = list(sim.satellites.values())
        if sat_list:
            sat_positions = np.array([s.position for s in sat_list])
            sat_geodetic = eci_to_geodetic_batch(sat_positions, sim.sim_time)
            sats = [
                {
                    "id": sat_list[i].sat_id,
                    "lat": round(float(sat_geodetic[i, 0]), 4),
                    "lon": round(float(sat_geodetic[i, 1]), 4),
                    "fuel_kg": round(sat_list[i].fuel_mass, 2),
                    "status": sat_list[i].status.name,
                }
                for i in range(len(sat_list))
            ]
        else:
            sats = []

        # Build Flattened Debris Cloud
        positions_ecef = sim.get_debris_positions()
        debris_cloud = []
        if positions_ecef is not None and len(positions_ecef) > 0:
            geodetic_batch = eci_to_geodetic_batch(positions_ecef, sim.sim_time)
            ids = list(sim.debris_ids)
            for i in range(len(ids)):
                # [ID, Lat, Lon, Alt]
                debris_cloud.append(
                    [
                        ids[i],
                        round(geodetic_batch[i, 0], 4),
                        round(geodetic_batch[i, 1], 4),
                        round(geodetic_batch[i, 2], 2),
                    ]
                )

        return {
            "timestamp": timestamp_str,
            "satellites": sats,
            "debris_cloud": debris_cloud,
        }


# Legacy implementations preserved for internal metrics
def _snapshot_all_telemetry(sim: SimulationManager) -> list[dict]:
    with sim._data_lock:
        return [
            {
                "sat_id": sat.sat_id,
                "position": sat.position.tolist(),
                "velocity": sat.velocity.tolist(),
                "epoch": sat.epoch,
                "fuel_mass_kg": sat.fuel_mass,
                "fuel_fraction": sat.fuel_fraction,
                "is_eol": sat.is_eol,
                "status": sat.status.name,
                "last_burn_time": _safe_burn_time(sat.last_burn_time),
                "distance_to_slot_km": sat.distance_to_slot(),
                "in_station_keeping_box": sat.is_in_station_keeping_box(),
                "burns_executed": len(sat.burn_log),
            }
            for sat in sim.satellites.values()
        ]


def _snapshot_debris(sim: SimulationManager) -> list[dict]:
    with sim._data_lock:
        positions = sim.get_debris_positions()
        if positions is None:
            return []
        pos_copy = positions.copy()
        ids_copy = list(sim.debris_ids)
    return [
        {"debris_id": ids_copy[i], "position": pos_copy[i].tolist()}
        for i in range(len(ids_copy))
    ]


# ----------------------------------------------------------------------
#  Application Lifespan
# ----------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger.info("=== Project AETHER API starting ===")
    satellites, debris_states, debris_ids = create_default_constellation(
        n_sats=50,
        n_debris=10_000,
        seed=2026,
    )
    sim = SimulationManager.get_instance()
    sim.init_constellation(satellites, debris_states, debris_ids)

    await sim.start()

    logger.info(
        "Simulation running: %d satellites, %d debris, dt=%.1fs, auto_tick=%s",
        len(satellites),
        len(debris_ids),
        sim.dt,
        sim.auto_tick,
    )

    yield  # app runs here

    await sim.stop()
    SimulationManager.reset()
    logger.info("=== Project AETHER API shut down ===")


# ----------------------------------------------------------------------
#  FastAPI App
# ----------------------------------------------------------------------

app = FastAPI(
    title="Project AETHER - Autonomous Constellation Manager",
    description="Official API matching NSH 2026 Booklet Specifications (Sections 4 & 6).",
    version="2.0.0",
    lifespan=lifespan,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=500)

# ======================================================================
#  Booklet API Endpoints
# ======================================================================


@app.post(
    "/api/telemetry",
    response_model=TelemetryIngestResponse,
    summary="Sec 4.1: Telemetry Ingestion",
    tags=["Booklet API"],
)
async def api_telemetry(req: TelemetryIngestRequest):
    """Parses high-frequency state vector updates and synchronously updates the internal physics state."""
    sim = SimulationManager.get_instance()
    out = await asyncio.to_thread(_process_telemetry_ingestion, sim, req)
    return out


@app.post(
    "/api/maneuver/schedule",
    response_model=ManeuverScheduleResponse,
    status_code=202,
    summary="Sec 4.2: Maneuver Scheduling",
    tags=["Booklet API"],
)
async def api_maneuver_schedule(req: ManeuverScheduleRequest):
    """Schedules an evasion or recovery burn sequence, deducts required fuel, validates LOS."""
    sim = SimulationManager.get_instance()
    out = await asyncio.to_thread(_process_maneuver_schedule, sim, req)
    return JSONResponse(status_code=202, content=out)


@app.post(
    "/api/simulate/step",
    response_model=SimulateStepResponse,
    summary="Sec 4.3: Simulation Fast-Forward (Tick)",
    tags=["Booklet API"],
)
async def api_simulate_step(req: SimulateStepRequest):
    """Advances simulation time by arbitrary steps, executing maneuvers scheduled within the window."""
    sim = SimulationManager.get_instance()
    out = await asyncio.to_thread(_process_simulate_step, sim, req)
    return out


@app.get(
    "/api/visualization/snapshot",
    response_model=VisualizationSnapshot,
    summary="Sec 6.3: Visualization API Integration",
    tags=["Booklet API"],
)
async def api_visualization_snapshot():
    """Optimized snapshot endpoint returning fuel status and flattened debris Geodetic coordinates for the dashboard."""
    sim = SimulationManager.get_instance()
    out = await asyncio.to_thread(_process_visualization_snapshot, sim)
    return out


# ======================================================================
#  Internal Legacy Endpoints (For UI / Metrics)
# ======================================================================


@app.get(
    "/api/sim/status", tags=["Dashboard"], summary="Simulation status for dashboard"
)
async def api_sim_status():
    """Return simulation status snapshot for the Orbital Insight Dashboard."""
    sim = SimulationManager.get_instance()
    status = await asyncio.to_thread(lambda: sim.get_sim_status())
    return status


# ======================================================================
#  Dashboard API Endpoints
# ======================================================================


@app.get(
    "/api/dashboard/metrics",
    tags=["Dashboard"],
    summary="Comprehensive dashboard metrics",
)
async def api_dashboard_metrics():
    """Fleet-wide metrics: fuel, uptime, conjunction history, decision engine stats."""
    sim = SimulationManager.get_instance()
    return await asyncio.to_thread(lambda: sim.get_dashboard_metrics())


@app.get(
    "/api/dashboard/conjunctions",
    tags=["Dashboard"],
    summary="Active conjunction alerts",
)
async def api_dashboard_conjunctions():
    """Real-time conjunction events for the alert feed."""
    sim = SimulationManager.get_instance()
    return await asyncio.to_thread(lambda: sim.get_conjunction_alerts())


@app.get(
    "/api/dashboard/maneuvers",
    tags=["Dashboard"],
    summary="Recent maneuver history",
)
async def api_dashboard_maneuvers():
    """Chronological log of executed maneuvers."""
    sim = SimulationManager.get_instance()
    return await asyncio.to_thread(lambda: sim.get_maneuver_log())


@app.get(
    "/api/dashboard/decisions",
    tags=["Dashboard"],
    summary="Decision engine log",
)
async def api_dashboard_decisions():
    """Recent decisions with explainability data."""
    sim = SimulationManager.get_instance()
    return await asyncio.to_thread(lambda: sim.get_recent_decisions())


@app.get(
    "/api/visualization/snapshot3d",
    tags=["Dashboard"],
    summary="Enhanced 3D visualization snapshot with ECI data",
)
async def api_visualization_snapshot3d():
    """Returns ECI positions/velocities for 3D rendering plus dashboard data."""
    sim = SimulationManager.get_instance()

    def _build_3d():
        with sim._data_lock:
            current_dt = sim.sim_start_dt + timedelta(seconds=sim.sim_time)
            timestamp_str = current_dt.isoformat().replace("+00:00", "Z")

            sats = []
            for sat in sim.satellites.values():
                sats.append({
                    "id": sat.sat_id,
                    "pos": [round(float(x), 3) for x in sat.position],
                    "vel": [round(float(x), 6) for x in sat.velocity],
                    "fuel_kg": round(sat.fuel_mass, 2),
                    "fuel_pct": round(sat.fuel_fraction * 100, 1),
                    "status": sat.status.name,
                    "is_eol": sat.is_eol,
                    "in_box": sat.is_in_station_keeping_box(),
                    "burns": len(sat.burn_log),
                    "dist_to_slot": round(sat.distance_to_slot() or 0, 2),
                    "last_burn": round(sat.last_burn_time, 1) if sat.last_burn_time > -1e8 else None,
                })

            # Debris as flat float array for efficient transfer
            debris_positions = []
            if sim.debris_states is not None:
                # Send only positions (3 floats per debris) for 3D rendering
                pos = sim.debris_states[:, :3]
                debris_positions = pos.ravel().tolist()

            conjunctions = [
                evt.to_dict() for evt in sim.active_conjunctions[:20]
            ]

            return {
                "timestamp": timestamp_str,
                "sim_time": round(sim.sim_time, 1),
                "satellites": sats,
                "debris_positions": debris_positions,
                "debris_count": len(sim.debris_ids),
                "conjunctions": conjunctions,
                "active_conjunctions": len(sim.active_conjunctions),
                "tick_count": sim.tick_count,
            }

    return await asyncio.to_thread(_build_3d)


# Mount frontend SPA LAST (catch-all for client-side routing)
frontend_path = os.path.join(os.getcwd(), "frontend", "dist")

if os.path.exists(frontend_path):
    assets_path = os.path.join(frontend_path, "assets")

    if os.path.exists(assets_path):
        app.mount("/assets", StaticFiles(directory=assets_path), name="assets")

    @app.get("/")
    def serve_frontend():
        return FileResponse(os.path.join(frontend_path, "index.html"))

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        return FileResponse(os.path.join(frontend_path, "index.html"))
else:
    @app.get("/", tags=["Health"], summary="Health check")
    async def health_check():
        return {
            "status": "operational",
            "project": "AETHER",
            "team": "Win.exe",
            "version": "Booklet Compliant",
        }
