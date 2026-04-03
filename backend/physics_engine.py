"""
Project AETHER Framework – Orbital Mechanics Engine
=====================================================

High-fidelity, stateless propagation engine implementing:

  • Two-body gravity  +  J2 zonal-harmonic perturbation
  • 4th-order Runge-Kutta (RK4) numerical integrator
  • Fully vectorized with NumPy — all methods operate on (N, 6)
    state matrices so 50 satellites + 10 000 debris objects are
    propagated in a single call without Python-level loops.

Coordinate System
-----------------
Earth-Centered Inertial (ECI), J2000 Epoch.
State vector:  S = [x, y, z, vx, vy, vz]   (km, km/s)

Mathematical Reference
----------------------
  ā_gravity = −(μ / |r|³) · r̄

  ā_J2 = (3 J₂ μ R_E² / 2|r|⁵) · [x(5z²/|r|² − 1),
                                       y(5z²/|r|² − 1),
                                       z(5z²/|r|² − 3)]

  RK4:  k₁ = f(Sₙ)
        k₂ = f(Sₙ + ½Δt·k₁)
        k₃ = f(Sₙ + ½Δt·k₂)
        k₄ = f(Sₙ + Δt·k₃)
        Sₙ₊₁ = Sₙ + (Δt/6)(k₁ + 2k₂ + 2k₃ + k₄)

Author  : Team Win.exe
Hackathon: National Space Hackathon 2026
"""

from __future__ import annotations

import logging
import numpy as np
from numpy.typing import NDArray

from backend.constants import MU_EARTH, R_EARTH, J2, J2_COEFF

logger = logging.getLogger(__name__)


class OrbitalMechanics:
    """Stateless orbital-mechanics toolkit.

    Every public method accepts either a single state vector ``(6,)``
    or a batch ``(N, 6)`` and returns results of matching shape.
    Internal computation always uses 2-D arrays for uniform vectorisation.

    Usage
    -----
    >>> engine = OrbitalMechanics()
    >>> new_states = engine.rk4_step(states, dt=10.0)
    """

    # ------------------------------------------------------------------ #
    #  Acceleration models
    # ------------------------------------------------------------------ #

    @staticmethod
    def _ensure_2d(arr: NDArray[np.float64]) -> tuple[NDArray[np.float64], bool]:
        """Promote a (6,) vector to (1, 6) and flag for later squeeze.

        Parameters
        ----------
        arr : ndarray, shape (6,) or (N, 6)

        Returns
        -------
        arr_2d : ndarray, shape (N, 6)
        was_1d : bool — True if input was (6,) and needs squeezing on output
        """
        if arr.ndim == 1:
            return arr.reshape(1, -1), True
        return arr, False

    @staticmethod
    def two_body_acceleration(
        positions: NDArray[np.float64],
        r_mag: getattr(np, 'ndarray', None) = None,
    ) -> NDArray[np.float64]:
        """Compute Keplerian two-body gravitational acceleration.

        Parameters
        ----------
        positions : ndarray, shape (N, 3)
            Position vectors in ECI  [km].
        r_mag : ndarray, shape (N, 1), optional
            Precomputed magnitude of position vectors.

        Returns
        -------
        accel : ndarray, shape (N, 3)
            Gravitational acceleration  [km/s²].

        Notes
        -----
        ā = −(μ / |r|³) · r̄
        """
        # |r| for each object  →  (N, 1) for broadcasting
        if r_mag is None:
            r_mag = np.linalg.norm(positions, axis=1, keepdims=True)  # (N, 1)
        return -MU_EARTH / (r_mag**3) * positions

    @staticmethod
    def j2_acceleration(
        positions: NDArray[np.float64],
        r_sq: getattr(np, 'ndarray', None) = None,
        r_mag: getattr(np, 'ndarray', None) = None,
    ) -> NDArray[np.float64]:
        """Compute J2 zonal-harmonic perturbation acceleration.

        Parameters
        ----------
        positions : ndarray, shape (N, 3)
            Position vectors in ECI  [km].
        r_sq : ndarray, shape (N,), optional
            Precomputed squared norm of position vectors.
        r_mag : ndarray, shape (N,), optional
            Precomputed magnitude of position vectors.

        Returns
        -------
        accel : ndarray, shape (N, 3)
            J2 perturbation acceleration  [km/s²].

        Notes
        -----
        Uses the standard J2 formulation from Vallado / Bate-Mueller-White:

            ā_J2 = (3 J₂ μ R_E² / 2 |r|⁵) ·
                   [ x (5 z²/|r|² − 1),
                     y (5 z²/|r|² − 1),
                     z (5 z²/|r|² − 3) ]

        The coefficient ``J2_COEFF = 1.5 · J₂ · μ · R_E²`` is pre-computed
        in :pymod:`backend.constants` to avoid redundant multiplication.
        """
        x = positions[:, 0]  # (N,)
        y = positions[:, 1]  # (N,)
        z = positions[:, 2]  # (N,)

        if r_sq is None:
            r_sq = np.sum(positions**2, axis=1)  # (N,)  |r|²
        if r_mag is None:
            r_mag = np.sqrt(r_sq)  # (N,)  |r|
            
        r5 = r_mag**5  # (N,)  |r|⁵

        z_sq_over_r_sq = z**2 / r_sq  # (N,)  z²/|r|²

        coeff = J2_COEFF / r5  # (N,)  pre-factor

        ax = coeff * x * (5.0 * z_sq_over_r_sq - 1.0)
        ay = coeff * y * (5.0 * z_sq_over_r_sq - 1.0)
        az = coeff * z * (5.0 * z_sq_over_r_sq - 3.0)

        return np.column_stack((ax, ay, az))  # (N, 3)

    @staticmethod
    def total_acceleration(positions: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute total acceleration (two-body + J2).

        Parameters
        ----------
        positions : ndarray, shape (N, 3)
            Position vectors in ECI  [km].

        Returns
        -------
        accel : ndarray, shape (N, 3)
            Total acceleration  [km/s²].
        """
        r_sq = np.sum(positions**2, axis=1)
        r_mag_1d = np.sqrt(r_sq)
        r_mag_2d = r_mag_1d.reshape(-1, 1)

        return OrbitalMechanics.two_body_acceleration(
            positions, r_mag=r_mag_2d
        ) + OrbitalMechanics.j2_acceleration(
            positions, r_sq=r_sq, r_mag=r_mag_1d
        )

    # ------------------------------------------------------------------ #
    #  State derivatives
    # ------------------------------------------------------------------ #

    @staticmethod
    def derivatives(states: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute the time-derivative of the state vector.

        Parameters
        ----------
        states : ndarray, shape (N, 6)
            State vectors  [x, y, z, vx, vy, vz]  in km & km/s.

        Returns
        -------
        d_states : ndarray, shape (N, 6)
            Derivative  [vx, vy, vz, ax, ay, az].

        Notes
        -----
        Ṡ = [v̄, ā_total(r̄)]
        """
        positions = states[:, :3]  # (N, 3)
        velocities = states[:, 3:]  # (N, 3)

        accel = OrbitalMechanics.total_acceleration(positions)  # (N, 3)

        return np.hstack((velocities, accel))  # (N, 6)

    # ------------------------------------------------------------------ #
    #  RK4 integrator
    # ------------------------------------------------------------------ #

    @staticmethod
    def rk4_step(
        states: NDArray[np.float64],
        dt: float,
    ) -> NDArray[np.float64]:
        """Advance state vectors by one RK4 step.

        Parameters
        ----------
        states : ndarray, shape (6,) or (N, 6)
            Current state vectors.
        dt : float
            Time step  [s].

        Returns
        -------
        new_states : ndarray, shape matching input
            Propagated state vectors.

        Notes
        -----
        Classical 4th-order Runge-Kutta:
            k₁ = f(Sₙ)
            k₂ = f(Sₙ + ½ Δt k₁)
            k₃ = f(Sₙ + ½ Δt k₂)
            k₄ = f(Sₙ +   Δt k₃)
            Sₙ₊₁ = Sₙ + (Δt / 6) (k₁ + 2k₂ + 2k₃ + k₄)
        """
        s, was_1d = OrbitalMechanics._ensure_2d(states)
        
        assert s.shape[1] == 6, f"Expected state dimension 6, got {s.shape[1]}"
        
        if dt > 30.0:
            logger.warning(f"rk4_step called with dt={dt} > 30.0; this compromises accuracy for J2 perturbations.")

        deriv = OrbitalMechanics.derivatives

        k1 = deriv(s)
        k2 = deriv(s + 0.5 * dt * k1)
        k3 = deriv(s + 0.5 * dt * k2)
        k4 = deriv(s + dt * k3)

        s_new = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        return s_new.squeeze() if was_1d else s_new

    @staticmethod
    def leapfrog_step(
        states: NDArray[np.float64],
        dt: float,
    ) -> NDArray[np.float64]:
        """Advance state vectors by one Störmer-Verlet (leapfrog) step.

        This symplectic integrator preserves energy exactly for conservative
        forces (two-body) and has very low drift with J2, making it ideal
        for long-horizon shadow propagation (24h lookahead).

        Parameters
        ----------
        states : ndarray, shape (6,) or (N, 6)
            Current state vectors.
        dt : float
            Time step [s].

        Returns
        -------
        new_states : ndarray, shape matching input
            Propagated state vectors.

        Notes
        -----
        Störmer-Verlet / Velocity-Verlet:
            v_{n+1/2} = v_n + (dt/2) * a(r_n)
            r_{n+1}   = r_n + dt * v_{n+1/2}
            v_{n+1}   = v_{n+1/2} + (dt/2) * a(r_{n+1})
        """
        s, was_1d = OrbitalMechanics._ensure_2d(states)

        pos = s[:, :3].copy()
        vel = s[:, 3:].copy()

        # Half-step velocity using acceleration at current position
        acc = OrbitalMechanics.total_acceleration(pos)
        vel_half = vel + 0.5 * dt * acc

        # Full-step position
        pos_new = pos + dt * vel_half

        # Full-step velocity using acceleration at new position
        acc_new = OrbitalMechanics.total_acceleration(pos_new)
        vel_new = vel_half + 0.5 * dt * acc_new

        s_new = np.hstack([pos_new, vel_new])
        return s_new.squeeze() if was_1d else s_new

    # ------------------------------------------------------------------ #
    #  Multi-step propagation
    # ------------------------------------------------------------------ #

    @staticmethod
    def propagate(
        states: NDArray[np.float64],
        dt: float,
        steps: int,
        *,
        store_history: bool = False,
    ) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Propagate state vectors forward by *steps* × *dt* seconds.

        Parameters
        ----------
        states : ndarray, shape (6,) or (N, 6)
            Initial state vectors.
        dt : float
            Time step per RK4 integration  [s].
        steps : int
            Number of RK4 steps to perform.
        store_history : bool, default False
            If True, return the full trajectory for every step.

        Returns
        -------
        final_states : ndarray
            State vectors after propagation.
        history : ndarray, shape (steps+1, N, 6)  — *only if store_history=True*
            Full trajectory including the initial state.
        """
        s, was_1d = OrbitalMechanics._ensure_2d(states)

        if store_history:
            history = np.empty((steps + 1, *s.shape), dtype=np.float64)
            history[0] = s

        current = s.copy()
        deriv = OrbitalMechanics.derivatives

        for i in range(steps):
            k1 = deriv(current)
            k2 = deriv(current + 0.5 * dt * k1)
            k3 = deriv(current + 0.5 * dt * k2)
            k4 = deriv(current + dt * k3)
            current += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

            if store_history:
                history[i + 1] = current

        final = current.squeeze() if was_1d else current

        if store_history:
            return final, history
        return final

    # ------------------------------------------------------------------ #
    #  Utility helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def orbital_period(semi_major_axis_km: float) -> float:
        """Keplerian orbital period for a given semi-major axis.

        Parameters
        ----------
        semi_major_axis_km : float
            Semi-major axis  [km].

        Returns
        -------
        period : float
            Orbital period  [s].

        Notes
        -----
        T = 2π √(a³ / μ)
        """
        return 2.0 * np.pi * np.sqrt(semi_major_axis_km**3 / MU_EARTH)

    @staticmethod
    def specific_orbital_energy(state: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute vis-viva specific orbital energy  ε = v²/2 − μ/|r|.

        Parameters
        ----------
        state : ndarray, shape (6,) or (N, 6)

        Returns
        -------
        energy : float or ndarray, shape (N,)
            Specific orbital energy  [km²/s²].
        """
        s, was_1d = OrbitalMechanics._ensure_2d(state)
        r_mag = np.linalg.norm(s[:, :3], axis=1)
        v_mag = np.linalg.norm(s[:, 3:], axis=1)
        energy = 0.5 * v_mag**2 - MU_EARTH / r_mag
        return energy.item() if was_1d else energy
