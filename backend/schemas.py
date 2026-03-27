"""
Project AETHER Framework -- Pydantic V2 API Schemas
=====================================================

Request / response models for the RESTful API layer.
All models use Pydantic V2 with strict type coercion and
``model_config`` for JSON-optimised serialisation.

Includes models strictly matching the NSH 2026 Booklet
Sections 4 and 6.

Author  : Team Win.exe
Hackathon: National Space Hackathon 2026
"""

from __future__ import annotations

from enum import Enum
from typing import Optional, Any

from pydantic import BaseModel, Field


# ----------------------------------------------------------------------
#  Booklet Section 4: Data Types
# ----------------------------------------------------------------------

class Vector3D(BaseModel):
    """Standard 3D vector used in booklet API."""
    x: float = Field(allow_inf_nan=False)
    y: float = Field(allow_inf_nan=False)
    z: float = Field(allow_inf_nan=False)


# ----------------------------------------------------------------------
#  Booklet Section 4.1: Telemetry Ingestion API
# ----------------------------------------------------------------------

class TelemetryObject(BaseModel):
    """State vector for a single object in telemetry injection."""
    id: str
    type: str  # e.g., "DEBRIS" or "SATELLITE"
    r: Vector3D
    v: Vector3D


class TelemetryIngestRequest(BaseModel):
    """Payload for POST /api/telemetry"""
    timestamp: str
    objects: list[TelemetryObject]


class TelemetryIngestResponse(BaseModel):
    """Response for POST /api/telemetry"""
    status: str
    processed_count: int
    active_cdm_warnings: int


# ----------------------------------------------------------------------
#  Booklet Section 4.2: Maneuver Scheduling API
# ----------------------------------------------------------------------

class ManeuverBurn(BaseModel):
    """A single scheduled burn within a maneuver sequence."""
    burn_id: str
    burnTime: str
    deltaV_vector: Vector3D


class ManeuverScheduleRequest(BaseModel):
    """Payload for POST /api/maneuver/schedule"""
    satelliteId: str
    maneuver_sequence: list[ManeuverBurn]


class ManeuverValidation(BaseModel):
    """Constraint validation results for an evasion burn."""
    ground_station_los: bool
    sufficient_fuel: bool
    projected_mass_remaining_kg: float = Field(allow_inf_nan=False)


class ManeuverScheduleResponse(BaseModel):
    """Response for POST /api/maneuver/schedule"""
    status: str
    validation: ManeuverValidation


# ----------------------------------------------------------------------
#  Booklet Section 4.3: Simulation Fast-Forward (Tick) API
# ----------------------------------------------------------------------

class SimulateStepRequest(BaseModel):
    """Payload for POST /api/simulate/step"""
    step_seconds: int


class SimulateStepResponse(BaseModel):
    """Response for POST /api/simulate/step"""
    status: str
    new_timestamp: str
    collisions_detected: int
    maneuvers_executed: int


# ----------------------------------------------------------------------
#  Booklet Section 6.3: Visualization API Integration
# ----------------------------------------------------------------------

class SatSnapshot(BaseModel):
    """Lean satellite geodetic snapshot for the frontend map."""
    id: str
    lat: float = Field(allow_inf_nan=False)
    lon: float = Field(allow_inf_nan=False)
    fuel_kg: float = Field(allow_inf_nan=False)
    status: str


class VisualizationSnapshot(BaseModel):
    """Response for GET /api/visualization/snapshot"""
    timestamp: str
    satellites: list[SatSnapshot]
    debris_cloud: list[Any]  # list of [ID, lat, lon, alt] as a flattened sequence


# ----------------------------------------------------------------------
#  Utility / Internal API (Retained for dashboard features)
# ----------------------------------------------------------------------

class FrameType(str, Enum):
    RTN = "RTN"
    ECI = "ECI"

class DilationRequest(BaseModel):
    time_dilation: float = Field(..., gt=0.0, le=1000.0, allow_inf_nan=False)

class SimStatusOut(BaseModel):
    sim_time: float = Field(allow_inf_nan=False)
    tick_count: int
    time_dilation: float = Field(allow_inf_nan=False)
    dt: float = Field(allow_inf_nan=False)
    num_satellites: int
    num_debris: int
    active_conjunctions: int
    is_running: bool

class ErrorResponse(BaseModel):
    detail: str
