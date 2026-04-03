/**
 * StatusBar — Top bar with mission branding + real-time telemetry metrics.
 */

import React from 'react';

export default function StatusBar({ data, metrics }) {
  const simTime = data?.sim_time ?? 0;
  const hours = Math.floor(simTime / 3600);
  const minutes = Math.floor((simTime % 3600) / 60);
  const seconds = Math.floor(simTime % 60);
  const timeStr = `T+${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;

  const satCount = data?.satellites?.length ?? 0;
  const debrisCount = data?.debris_count ?? 0;
  const conjCount = data?.active_conjunctions ?? 0;
  const tickCount = data?.tick_count ?? 0;

  return (
    <div className="status-bar" id="status-bar">
      <div className="status-bar__logo">
        <div className="status-bar__logo-dot" />
        AETHER · Orbital Insight
      </div>

      <div className="status-bar__metrics">
        <Metric label="Mission Clock" value={timeStr} className="metric-cyan" />
        <Metric label="Satellites" value={satCount} className="metric-green" />
        <Metric label="Debris Tracked" value={debrisCount.toLocaleString()} className="" />
        <Metric label="Conjunctions" value={conjCount} className={conjCount > 0 ? 'metric-red' : 'metric-green'} />
        <Metric label="Ticks" value={tickCount} className="metric-blue" />
        <Metric label="Timestamp" value={data?.timestamp?.split('T')[1]?.slice(0, 8) || '--:--:--'} className="" />
      </div>
    </div>
  );
}

function Metric({ label, value, className }) {
  return (
    <div className="status-bar__metric">
      <span className="status-bar__metric-label">{label}</span>
      <span className={`status-bar__metric-value ${className}`}>{value}</span>
    </div>
  );
}
