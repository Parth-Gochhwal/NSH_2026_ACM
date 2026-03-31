"""
Project AETHER Framework – Ground Station LOS Engine
======================================================

Implements the Ground Station Network line-of-sight (LOS) logic
required by NSH 2026 Booklet Section 5.4 and 5.5.1.

Responsibilities
----------------
1. Load the 6 booklet-specified ground stations from CSV.
2. Convert station geodetic coordinates to ECEF positions on the WGS84
   ellipsoid.
3. Compute the topocentric elevation angle from a station to a satellite.
4. Determine satellite visibility (elevation ≥ min elevation mask).
5. Sweep a satellite's propagated trajectory to find all ground-station
   pass windows for blind-zone scheduling.

Coordinate System
-----------------
- Satellite positions are provided in ECI (J2000).
- Stations are fixed on Earth's surface (ECEF).
- ECI→ECEF rotation uses the sidereal angle θ = ω_E · t.

Author  : Team Win.exe
Hackathon: National Space Hackathon 2026
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from backend.frame_utils import EARTH_ROTATION_RATE, WGS84_A, WGS84_F, WGS84_E2


# ──────────────────────────────────────────────────────────────────────
#  Data structures
# ──────────────────────────────────────────────────────────────────────


@dataclass
class GroundStation:
    """A ground station in the communication network.

    Attributes
    ----------
    station_id : str
        Unique identifier (e.g. ``"GS-001"``).
    name : str
        Human-readable name.
    lat_deg : float
        Geodetic latitude  [degrees].
    lon_deg : float
        Geodetic longitude [degrees].
    elevation_m : float
        Altitude above mean sea level [m].
    min_elevation_deg : float
        Minimum elevation angle mask [degrees].
    ecef_position : ndarray, shape (3,)
        Pre-computed ECEF position on WGS84 ellipsoid [km].
    station_normal : ndarray, shape (3,)
        Unit vector normal to the ellipsoid at the station (ECEF) —
        used for elevation angle computation.
    """

    station_id: str
    name: str
    lat_deg: float
    lon_deg: float
    elevation_m: float
    min_elevation_deg: float
    ecef_position: NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))
    station_normal: NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        """Compute ECEF position and station normal from geodetic coordinates."""
        self.ecef_position, self.station_normal = geodetic_to_ecef(
            self.lat_deg, self.lon_deg, self.elevation_m / 1000.0  # m → km
        )


@dataclass
class LOSWindow:
    """A ground station pass window for a specific satellite.

    Attributes
    ----------
    station_id : str
        Ground station identifier.
    start_time : float
        Simulation time when satellite rises above min elevation [s].
    end_time : float
        Simulation time when satellite sets below min elevation [s].
    """

    station_id: str
    start_time: float
    end_time: float


# ──────────────────────────────────────────────────────────────────────
#  Coordinate conversions
# ──────────────────────────────────────────────────────────────────────


def geodetic_to_ecef(
    lat_deg: float, lon_deg: float, alt_km: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert geodetic (WGS84) coordinates to ECEF position + normal.

    Parameters
    ----------
    lat_deg : float
        Geodetic latitude  [degrees].
    lon_deg : float
        Geodetic longitude [degrees].
    alt_km : float
        Altitude above WGS84 ellipsoid [km].

    Returns
    -------
    position : ndarray, shape (3,)
        ECEF position [km].
    normal : ndarray, shape (3,)
        Outward-pointing unit normal at the surface point.
    """
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)

    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    sin_lon = math.sin(lon)
    cos_lon = math.cos(lon)

    # Radius of curvature in the prime vertical
    N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat**2)

    x = (N + alt_km) * cos_lat * cos_lon
    y = (N + alt_km) * cos_lat * sin_lon
    z = (N * (1.0 - WGS84_E2) + alt_km) * sin_lat

    position = np.array([x, y, z], dtype=np.float64)

    # Outward normal (geodetic normal — same as [cos_lat·cos_lon, cos_lat·sin_lon, sin_lat])
    normal = np.array([cos_lat * cos_lon, cos_lat * sin_lon, sin_lat], dtype=np.float64)

    return position, normal


def eci_to_ecef(
    position_eci: NDArray[np.float64], sim_time: NDArray[np.float64] | float
) -> NDArray[np.float64]:
    """Rotate an ECI position to ECEF.

    Parameters
    ----------
    position_eci : ndarray, shape (3,) or (N, 3)
        Position(s) in ECI [km].
    sim_time : float or ndarray shape (N,)
        Simulation time since epoch [s].

    Returns
    -------
    position_ecef : ndarray, matching input shape
        Position(s) in ECEF [km].
    """
    theta = (EARTH_ROTATION_RATE * sim_time) % (2.0 * math.pi)

    if isinstance(theta, np.ndarray) or position_eci.ndim > 1:  # FINAL FIX
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        x = position_eci[:, 0]
        y = position_eci[:, 1]
        z = position_eci[:, 2]
        x_ecef = x * cos_t + y * sin_t
        y_ecef = -x * sin_t + y * cos_t
        return np.column_stack((x_ecef, y_ecef, z))
    else:
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        x, y, z = position_eci
        x_ecef = x * cos_t + y * sin_t
        y_ecef = -x * sin_t + y * cos_t
        return np.array([x_ecef, y_ecef, z], dtype=np.float64)


# ──────────────────────────────────────────────────────────────────────
#  Elevation angle computation
# ──────────────────────────────────────────────────────────────────────


def compute_elevation_angle(
    station: GroundStation,
    sat_position_eci: NDArray[np.float64],
    sim_time: NDArray[np.float64] | float,
) -> NDArray[np.float64] | float:
    """Compute the elevation angle of a satellite as seen from a station.

    Uses the dot-product approach:
        sin(elevation) = (sat_ecef - station_ecef) · station_normal / |sat_ecef - station_ecef|

    Parameters
    ----------
    station : GroundStation
    sat_position_eci : ndarray, shape (3,) or (N, 3)
        Satellite position in ECI [km].
    sim_time : float or ndarray (N,)
        Simulation time [s].

    Returns
    -------
    elevation_deg : float or ndarray
        Elevation angle [degrees]. Negative if below horizon.
    """
    sat_ecef = eci_to_ecef(sat_position_eci, sim_time)
    diff = sat_ecef - station.ecef_position  # topocentric vector

    if sat_ecef.ndim == 1:
        dist = max(np.linalg.norm(diff), np.finfo(float).eps)
        sin_elev = np.dot(diff, station.station_normal) / dist
        sin_elev = max(-1.0, min(1.0, sin_elev))
        return math.degrees(math.asin(sin_elev))
    else:  # FINAL FIX
        dist = np.linalg.norm(diff, axis=1)
        dist = np.maximum(dist, np.finfo(float).eps)
        sin_elev = np.dot(diff, station.station_normal) / dist
        sin_elev = np.clip(sin_elev, -1.0, 1.0)
        return np.degrees(np.arcsin(sin_elev))


def find_visible_stations(
    sat_position_eci: NDArray[np.float64],
    sim_time: float,
    stations: list[GroundStation],
) -> list[GroundStation]:
    """Return all stations that have line-of-sight to the satellite.

    Parameters
    ----------
    sat_position_eci : ndarray, shape (3,)
    sim_time : float
    stations : list[GroundStation]

    Returns
    -------
    visible : list[GroundStation]
        Stations where elevation ≥ min_elevation_deg.
    """
    visible = []
    for gs in stations:
        elev = compute_elevation_angle(gs, sat_position_eci, sim_time)
        if elev >= gs.min_elevation_deg:
            visible.append(gs)
    return visible


def is_any_station_visible(
    sat_position_eci: NDArray[np.float64],
    sim_time: float,
    stations: list[GroundStation],
) -> bool:
    """Check if at least one ground station has LOS to the satellite.

    Short-circuits on first visible station for performance.
    """
    for gs in stations:
        elev = compute_elevation_angle(gs, sat_position_eci, sim_time)
        if elev >= gs.min_elevation_deg:
            return True
    return False


def check_los(
    sat_position_eci: NDArray[np.float64],
    sim_time: float,
    stations: list[GroundStation],
) -> bool:
    """Alias for is_any_station_visible for compatibility."""
    return is_any_station_visible(sat_position_eci, sim_time, stations)


# ──────────────────────────────────────────────────────────────────────
#  LOS window detection
# ──────────────────────────────────────────────────────────────────────


def find_los_windows(
    sat_positions_timeline: NDArray[np.float64],
    start_time: float,
    step_s: float,
    stations: list[GroundStation],
) -> list[LOSWindow]:
    """Sweep a satellite trajectory to find all ground station pass windows."""
    n_steps = len(sat_positions_timeline)
    windows: list[LOSWindow] = []
    if n_steps == 0:
        return windows

    times = start_time + np.arange(n_steps) * step_s

    for gs in stations:
        elevs = compute_elevation_angle(gs, sat_positions_timeline, times)
        in_view_mask = elevs >= gs.min_elevation_deg

        # Pad with False to easily find transitions
        padded = np.pad(in_view_mask, (1, 1), mode="constant", constant_values=False)
        diffs = np.diff(padded.astype(int))
        rises = np.where(diffs == 1)[0]
        sets = np.where(diffs == -1)[0]

        for r_idx, s_idx in zip(rises, sets):
            end_t = times[s_idx - 1]
            windows.append(
                LOSWindow(
                    station_id=gs.station_id,
                    start_time=float(times[r_idx]),
                    end_time=float(end_t),
                )
            )

    # Sort by start time
    windows.sort(key=lambda w: w.start_time)
    return windows


def find_last_pass_before(
    target_time: float,
    windows: list[LOSWindow],
    signal_delay_s: float = 10.0,
) -> Optional[LOSWindow]:
    """Find the latest LOS window that ends before `target_time - signal_delay_s`.

    Implements the Blind Zone Strategy (Booklet Section 5.4):
    If a collision is predicted during a communication blackout, find the
    *previous* ground station pass and schedule the command upload there.

    Parameters
    ----------
    target_time : float
        The time by which the command must be effective (TCA or burn time) [s].
    windows : list[LOSWindow]
        Sorted list of LOS windows.
    signal_delay_s : float
        Signal propagation delay [s].

    Returns
    -------
    window : LOSWindow or None
        The latest qualifying window, or None if no window is available.
    """
    # Command must be uploaded before target_time - signal_delay
    upload_deadline = target_time - signal_delay_s

    best: Optional[LOSWindow] = None
    for w in windows:
        # The window must overlap with times before the upload deadline
        if w.start_time <= upload_deadline:
            best = w

    return best


# ──────────────────────────────────────────────────────────────────────
#  PHASE 7 COMM — Hardcoded Ground Station Registry (Booklet Sec 5.5.1)
# ──────────────────────────────────────────────────────────────────────

# Booklet-mandated stations as source of truth.  Used as fallback when
# the CSV file is unavailable (e.g. inside a Docker scratch container).

_BOOKLET_STATIONS: list[dict] = [
    {"station_id": "GS-001", "name": "Bengaluru",      "lat_deg": 13.0333,  "lon_deg": 77.5167,  "elevation_m": 820,  "min_elevation_deg": 5.0},
    {"station_id": "GS-002", "name": "Svalbard",       "lat_deg": 78.2297,  "lon_deg": 15.4077,  "elevation_m": 400,  "min_elevation_deg": 5.0},
    {"station_id": "GS-003", "name": "Goldstone",      "lat_deg": 35.4266,  "lon_deg": -116.8900,"elevation_m": 1000, "min_elevation_deg": 10.0},
    {"station_id": "GS-004", "name": "Punta_Arenas",   "lat_deg": -53.1500, "lon_deg": -70.9167, "elevation_m": 30,   "min_elevation_deg": 5.0},
    {"station_id": "GS-005", "name": "IIT_Delhi",      "lat_deg": 28.5450,  "lon_deg": 77.1926,  "elevation_m": 225,  "min_elevation_deg": 15.0},
    {"station_id": "GS-006", "name": "McMurdo",        "lat_deg": -77.8463, "lon_deg": 166.6682, "elevation_m": 10,   "min_elevation_deg": 5.0},
]


def get_default_stations() -> list[GroundStation]:
    """Return the 6 booklet-mandated ground stations (hardcoded).  # PHASE 7 COMM

    This is the canonical station registry.  ``load_ground_stations``
    tries the CSV first and falls back here automatically.
    """
    return [GroundStation(**cfg) for cfg in _BOOKLET_STATIONS]


# ──────────────────────────────────────────────────────────────────────
#  PHASE 7 COMM — Geometric LOS Gate (single-station)
# ──────────────────────────────────────────────────────────────────────

def is_visible(
    sat_eci: NDArray[np.float64],
    sim_time: float,
    station: GroundStation,
) -> bool:
    """Geometric Line-of-Sight gate for a single station.  # PHASE 7 COMM

    Steps (Booklet Sec 5.4):
    1. Station ECEF → ECI via sidereal rotation.
    2. Topocentric range ρ = r_sat − r_gs.
    3. sin(ε) = (ρ · n_gs) / |ρ|.
    4. Return True iff ε ≥ station.min_elevation_deg.
    """
    elev = compute_elevation_angle(station, sat_eci, sim_time)
    return float(elev) >= station.min_elevation_deg


# ──────────────────────────────────────────────────────────────────────
#  PHASE 7 COMM — Forward-looking pass search for Blind Zone fallback
# ──────────────────────────────────────────────────────────────────────

def find_next_pass_after(
    target_time: float,
    windows: list[LOSWindow],
) -> Optional[LOSWindow]:
    """Find the *earliest* LOS window that starts at or after ``target_time``.  # PHASE 7 COMM

    Used by the Blind Zone scheduler when the satellite is currently in
    a blackout and no *past* window is available.  The planner will
    attempt to use this future window to upload the command, adjusting
    the burn time accordingly.

    Parameters
    ----------
    target_time : float
        Simulation time from which to search forward [s].
    windows : list[LOSWindow]
        Sorted list of LOS windows (ascending by start_time).

    Returns
    -------
    window : LOSWindow or None
        The first qualifying future window, or None.
    """
    for w in windows:
        if w.start_time >= target_time:
            return w
    return None


# ──────────────────────────────────────────────────────────────────────
#  CSV loading (with hardcoded fallback)
# ──────────────────────────────────────────────────────────────────────


def load_ground_stations(csv_path: Optional[str] = None) -> list[GroundStation]:
    """Load ground stations from CSV, falling back to hardcoded registry.

    Parameters
    ----------
    csv_path : str, optional
        Path to CSV. Defaults to ``data/ground_stations.csv`` relative
        to the project root.

    Returns
    -------
    stations : list[GroundStation]
    """
    if csv_path is None:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        csv_path = os.path.join(project_root, "data", "ground_stations.csv")

    try:
        stations: list[GroundStation] = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                gs = GroundStation(
                    station_id=row["Station_ID"].strip(),
                    name=row["Station_Name"].strip(),
                    lat_deg=float(row["Latitude"]),
                    lon_deg=float(row["Longitude"]),
                    elevation_m=float(row["Elevation_m"]),
                    min_elevation_deg=float(row["Min_Elevation_Angle_deg"]),
                )
                stations.append(gs)
        return stations
    except (FileNotFoundError, KeyError):
        # PHASE 7 COMM — fallback to hardcoded booklet stations
        return get_default_stations()
