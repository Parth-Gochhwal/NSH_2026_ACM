/**
 * App — Root layout for the AETHER Orbital Insight Visualizer.
 *
 * Full-viewport Three.js 3D scene with floating glassmorphism panels:
 *   - StatusBar (top) — mission clock + telemetry
 *   - FleetPanel (left) — satellite list + conjunction alerts
 *   - SatelliteInfoPanel + MetricsPanel (right)
 *   - BullseyePlot + FuelGauges + ChartsPanel + ManeuverTimeline (bottom)
 */

import React, { useState, useEffect, useCallback, useRef } from 'react';
import { fetchSnapshot3D, fetchDashboardMetrics, fetchManeuvers } from './api/client';
import OrbitalScene from './components/OrbitalScene';
import StatusBar from './components/StatusBar';
import FleetPanel from './components/FleetPanel';
import SatelliteInfoPanel from './components/SatelliteInfoPanel';
import ConjunctionPanel from './components/ConjunctionPanel';
import MetricsPanel from './components/MetricsPanel';
import BullseyePlot from './components/BullseyePlot';
import FuelGauges from './components/FuelGauges';
import ChartsPanel from './components/ChartsPanel';
import ManeuverTimeline from './components/ManeuverTimeline';

const POLL_3D_MS = 2000;
const POLL_METRICS_MS = 5000;

export default function App() {
  const [data, setData] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [maneuvers, setManeuvers] = useState([]);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);
  const [selectedSatId, setSelectedSatId] = useState(null);

  // Poll 3D snapshot
  useEffect(() => {
    let active = true;

    const poll = async () => {
      try {
        const snapshot = await fetchSnapshot3D();
        if (active) {
          setData(snapshot);
          setError(null);
          setLoading(false);
        }
      } catch (err) {
        if (active) {
          setError(err.message);
          setLoading(false);
        }
      }
    };

    poll();
    const id = setInterval(poll, POLL_3D_MS);
    return () => { active = false; clearInterval(id); };
  }, []);

  // Poll dashboard metrics (slower)
  useEffect(() => {
    let active = true;

    const poll = async () => {
      try {
        const [m, mnvr] = await Promise.all([
          fetchDashboardMetrics(),
          fetchManeuvers(),
        ]);
        if (active) {
          setMetrics(m);
          setManeuvers(mnvr);
        }
      } catch {
        // Silently ignore dashboard metric failures
      }
    };

    poll();
    const id = setInterval(poll, POLL_METRICS_MS);
    return () => { active = false; clearInterval(id); };
  }, []);

  const handleSelectSat = useCallback((id) => {
    setSelectedSatId(prev => prev === id ? null : id);
  }, []);

  // Loading screen
  if (loading && !data) {
    return (
      <div className="loading-screen">
        <div className="loading-spinner" />
        <span>AETHER · Establishing Uplink...</span>
      </div>
    );
  }

  // Error screen (but keep trying if we have old data)
  if (error && !data) {
    return (
      <div className="loading-screen" style={{ color: '#FF3D5A' }}>
        <span style={{ fontSize: '28px' }}>⚠</span>
        <span>UPLINK FAILURE: {error}</span>
        <span style={{ color: '#5A6478', fontSize: '11px' }}>
          Ensure backend is running on 127.0.0.1:8000
        </span>
      </div>
    );
  }

  // Find selected satellite data
  const selectedSat = data?.satellites?.find(s => s.id === selectedSatId) || null;

  return (
    <div className="app-root" id="app-root">
      {/* 3D Scene (full viewport behind everything) */}
      <OrbitalScene
        data={data}
        selectedId={selectedSatId}
        onSelect={handleSelectSat}
      />

      {/* Floating overlay panels */}
      <div className="overlay-panels">
        {/* ── Top: Status Bar ── */}
        <StatusBar data={data} metrics={metrics} />

        {/* ── Left: Fleet + Conjunctions ── */}
        <div className="left-panels">
          <FleetPanel
            satellites={data?.satellites}
            selectedId={selectedSatId}
            onSelect={handleSelectSat}
          />
          <ConjunctionPanel
            conjunctions={data?.conjunctions}
          />
        </div>

        {/* ── Center: empty (3D scene shows through) ── */}
        <div style={{ pointerEvents: 'none' }} />

        {/* ── Right: Sat Info + Metrics ── */}
        <div className="right-panels">
          <SatelliteInfoPanel satellite={selectedSat} />
          <MetricsPanel data={data} metrics={metrics} />
        </div>

        {/* ── Bottom: Charts + Bullseye + Fuel + Timeline ── */}
        <div className="bottom-panels">
          <div className="float-panel" style={{ flex: '0 0 200px' }}>
            <div className="panel-header"><span>Bullseye</span></div>
            <div className="panel-body" style={{ padding: 0 }}>
              <BullseyePlot
                conjunctions={data?.conjunctions}
                selectedId={selectedSatId}
              />
            </div>
          </div>

          <div className="float-panel" style={{ flex: '0 0 280px' }}>
            <div className="panel-header"><span>Fuel Gauges</span></div>
            <div className="panel-body" style={{ padding: 0 }}>
              <FuelGauges satellites={data?.satellites} />
            </div>
          </div>

          <div className="float-panel" style={{ flex: 1 }}>
            <div className="panel-header"><span>Evaluation Graphs</span></div>
            <div className="panel-body" style={{ padding: 0 }}>
              <ChartsPanel metrics={metrics} />
            </div>
          </div>

          <ManeuverTimeline maneuvers={maneuvers} />
        </div>
      </div>
    </div>
  );
}
