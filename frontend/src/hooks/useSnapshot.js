/**
 * useSnapshot — Polling hook for visualization data with dead-reckoning state.
 *
 * Fetches /api/visualization/snapshot every `intervalMs`, computes per-object
 * velocity vectors from consecutive snapshots, and exposes interpolation state
 * that the 60 FPS animation loop reads via refs (zero-copy).
 */

import { useState, useEffect, useRef, useCallback } from 'react';
import { fetchSnapshot } from '../api/client';
import {
  createDebrisState,
  updateDebrisState,
  computeVelocity,
} from '../utils/interpolation';

const MAX_TRAIL_POINTS = 200;
const DEBRIS_CAPACITY = 12000; // slightly over 10k for safety

export function useSnapshot(intervalMs = 2000) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);

  // ── Interpolation state (accessed by rAF via refs, not React state) ──
  const interpRef = useRef({
    // Satellite interpolation state: { [id]: { lat, lon, vLat, vLon } }
    satellites: {},
    // Debris interpolation state (typed arrays)
    debris: createDebrisState(DEBRIS_CAPACITY),
    // High-resolution timestamp of last packet arrival
    updateTime: 0,
    // Time between last two packets (seconds), for velocity computation
    packetDt: 2.0,
    // Correction state for packet smoothing
    correctionStart: 0,
  });

  const trailsRef = useRef({}); // { satId: [{lat, lon}] }
  const lastPollTimeRef = useRef(0);

  const poll = useCallback(async () => {
    try {
      const snapshot = await fetchSnapshot();
      const now = performance.now();
      const prevTime = lastPollTimeRef.current;
      const dtMs = prevTime > 0 ? now - prevTime : 0;
      const dtS = dtMs / 1000;
      lastPollTimeRef.current = now;

      const interp = interpRef.current;

      // ── Update satellite interpolation state ──
      if (snapshot.satellites) {
        for (const sat of snapshot.satellites) {
          const prev = interp.satellites[sat.id];
          if (prev && dtS > 0) {
            const [vLat, vLon] = computeVelocity(
              prev.lat, prev.lon, sat.lat, sat.lon, dtS,
            );
            interp.satellites[sat.id] = {
              lat: sat.lat,
              lon: sat.lon,
              vLat,
              vLon,
              fuel_kg: sat.fuel_kg,
              status: sat.status,
              id: sat.id,
            };
          } else {
            interp.satellites[sat.id] = {
              lat: sat.lat,
              lon: sat.lon,
              vLat: 0,
              vLon: 0,
              fuel_kg: sat.fuel_kg,
              status: sat.status,
              id: sat.id,
            };
          }

          // Update trail history
          if (!trailsRef.current[sat.id]) trailsRef.current[sat.id] = [];
          const trail = trailsRef.current[sat.id];
          trail.push({ lat: sat.lat, lon: sat.lon });
          if (trail.length > MAX_TRAIL_POINTS) trail.shift();
        }
      }

      // ── Update debris interpolation state (batch typed arrays) ──
      if (snapshot.debris_cloud && snapshot.debris_cloud.length > 0) {
        updateDebrisState(interp.debris, snapshot.debris_cloud, dtS);
      }

      // ── Update timing ──
      interp.updateTime = now;
      interp.packetDt = dtS > 0 ? dtS : 2.0;
      interp.correctionStart = now; // trigger packet smoothing

      setData({
        ...snapshot,
        trails: { ...trailsRef.current },
      });
      setError(null);
      setLoading(false);
    } catch (err) {
      setError(err.message);
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    poll();
    const id = setInterval(poll, intervalMs);
    return () => clearInterval(id);
  }, [poll, intervalMs]);

  return { data, error, loading, interpRef };
}
