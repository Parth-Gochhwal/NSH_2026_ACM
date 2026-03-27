"""
Project AETHER Framework – Reference Frame Utilities
======================================================

Coordinate-frame transformations between the global Earth-Centered
Inertial (ECI) frame and the satellite-local **RTN** (Radial–Transverse–
Normal) frame used for maneuver planning.

RTN Definition
--------------
Given a satellite's ECI position **r̄** and velocity **v̄**:

  • **R̂** (Radial)     — unit vector along r̄  (points away from Earth).
  • **N̂** (Normal)     — unit vector along r̄ × v̄  (orbit-normal).
  • **T̂** (Transverse) — N̂ × R̂  (roughly along-track, completing the
    right-handed triad).

The rotation matrix  **M_RTN→ECI** = [R̂ | T̂ | N̂]  (columns) converts a
vector expressed in RTN coordinates to ECI coordinates:

    Δv_ECI  = M · Δv_RTN

and the inverse (transpose):

    Δv_RTN  = Mᵀ · Δv_ECI

Author  : Team Win.exe
Hackathon: National Space Hackathon 2026
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def compute_rtn_matrix(
    position: NDArray[np.float64],
    velocity: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Build the RTN → ECI rotation matrix for a given orbital state.

    Parameters
    ----------
    position : ndarray, shape (3,)
        Satellite position in ECI  [km].
    velocity : ndarray, shape (3,)
        Satellite velocity in ECI  [km/s].

    Returns
    -------
    M : ndarray, shape (3, 3)
        Rotation matrix whose columns are [R̂, T̂, N̂].
        Multiplying  M @ Δv_RTN  yields  Δv_ECI.

    Raises
    ------
    ValueError
        If either vector has zero magnitude (degenerate orbit).
    """
    r = np.asarray(position, dtype=np.float64)
    v = np.asarray(velocity, dtype=np.float64)

    r_mag = np.linalg.norm(r)
    if r_mag < 1e-12:
        raise ValueError(
            "Position vector has near-zero magnitude; cannot define RTN frame."
        )

    # R̂  —  radial (along position)
    r_hat = r / r_mag

    # h̄ = r̄ × v̄  (angular momentum)
    h = np.cross(r, v)
    h_mag = np.linalg.norm(h)
    if h_mag < 1e-12:
        raise ValueError(
            "Angular momentum is near-zero (rectilinear orbit); "
            "cannot define RTN frame."
        )

    # N̂  —  orbit normal
    n_hat = h / h_mag

    # T̂  —  transverse (completes right-handed triad)
    t_hat = np.cross(n_hat, r_hat)
    t_hat = t_hat / np.linalg.norm(t_hat)

    # Columns: [R̂ | T̂ | N̂]
    return np.column_stack((r_hat, t_hat, n_hat))


def rtn_to_eci(
    delta_v_rtn: NDArray[np.float64],
    position: NDArray[np.float64],
    velocity: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Convert a Δv vector from RTN frame to ECI frame.

    Parameters
    ----------
    delta_v_rtn : ndarray, shape (3,)
        Maneuver vector in RTN  [km/s].
    position : ndarray, shape (3,)
        Satellite position in ECI  [km].
    velocity : ndarray, shape (3,)
        Satellite velocity in ECI  [km/s].

    Returns
    -------
    delta_v_eci : ndarray, shape (3,)
        Maneuver vector in ECI  [km/s].
    """
    M = compute_rtn_matrix(position, velocity)
    return M @ np.asarray(delta_v_rtn, dtype=np.float64)


def eci_to_rtn(
    delta_v_eci: NDArray[np.float64],
    position: NDArray[np.float64],
    velocity: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Convert a Δv vector from ECI frame to RTN frame.

    Parameters
    ----------
    delta_v_eci : ndarray, shape (3,)
        Maneuver vector in ECI  [km/s].
    position : ndarray, shape (3,)
        Satellite position in ECI  [km].
    velocity : ndarray, shape (3,)
        Satellite velocity in ECI  [km/s].

    Returns
    -------
    delta_v_rtn : ndarray, shape (3,)
        Maneuver vector in RTN  [km/s].
    """
    M = compute_rtn_matrix(position, velocity)
    # M is orthogonal → M⁻¹ = Mᵀ
    return M.T @ np.asarray(delta_v_eci, dtype=np.float64)


def compute_rtn_matrix_batch(
    positions: NDArray[np.float64],
    velocities: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Vectorised RTN matrix computation for N satellites.

    Parameters
    ----------
    positions : ndarray, shape (N, 3)
    velocities : ndarray, shape (N, 3)

    Returns
    -------
    matrices : ndarray, shape (N, 3, 3)
        Each ``matrices[i]`` is the RTN→ECI rotation matrix for satellite *i*.
    """
    # R̂
    r_mag = np.linalg.norm(positions, axis=1, keepdims=True)  # (N, 1)
    r_hat = positions / r_mag  # (N, 3)

    # h̄ = r̄ × v̄
    h = np.cross(positions, velocities)  # (N, 3)
    h_mag = np.linalg.norm(h, axis=1, keepdims=True)  # (N, 1)
    n_hat = h / h_mag  # (N, 3)

    # T̂ = N̂ × R̂
    t_hat = np.cross(n_hat, r_hat)  # (N, 3)
    t_mag = np.linalg.norm(t_hat, axis=1, keepdims=True)
    t_hat = t_hat / t_mag

    # Stack into (N, 3, 3) — columns [R̂, T̂, N̂]
    matrices = np.stack((r_hat, t_hat, n_hat), axis=-1)  # (N, 3, 3)
    return matrices


def rtn_to_eci_batch(
    delta_v_rtn: NDArray[np.float64],
    positions: NDArray[np.float64],
    velocities: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Batch-convert N Δv vectors from RTN to ECI.

    Parameters
    ----------
    delta_v_rtn : ndarray, shape (N, 3)
    positions   : ndarray, shape (N, 3)
    velocities  : ndarray, shape (N, 3)

    Returns
    -------
    delta_v_eci : ndarray, shape (N, 3)
    """
    M = compute_rtn_matrix_batch(positions, velocities)  # (N, 3, 3)
    # Einstein summation:  ECI_i = M_ij · RTN_j  for each satellite
    return np.einsum("nij,nj->ni", M, delta_v_rtn)
