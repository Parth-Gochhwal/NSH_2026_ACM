/**
 * MetricsPanel — Fleet summary cards + system performance metrics.
 */

import React from 'react';

export default function MetricsPanel({ data, metrics }) {
  const sats = data?.satellites || [];
  const total = sats.length;

  // Compute fleet stats from 3D snapshot data
  const nominal = sats.filter(s => s.status === 'NOMINAL').length;
  const maneuvering = sats.filter(s => s.status === 'MANEUVERING').length;
  const drifting = sats.filter(s => !s.in_box && s.status !== 'DEORBITED').length;
  const eol = sats.filter(s => s.is_eol).length;
  const inBox = sats.filter(s => s.in_box).length;
  const avgFuel = total > 0 ? (sats.reduce((s, v) => s + (v.fuel_kg || 0), 0) / total) : 0;
  const uptimePct = total > 0 ? ((inBox / total) * 100) : 0;

  return (
    <div className="float-panel" style={{ flex: '0 0 auto' }}>
      <div className="panel-header">
        <span>Fleet Health</span>
      </div>
      <div className="panel-body" style={{ padding: '6px' }}>
        <div className="summary-grid">
          <SummaryCard
            label="Nominal"
            value={nominal}
            color="var(--accent-green)"
          />
          <SummaryCard
            label="Maneuvering"
            value={maneuvering}
            color="var(--accent-blue)"
          />
          <SummaryCard
            label="Drifting"
            value={drifting}
            color="var(--accent-yellow)"
          />
          <SummaryCard
            label="EOL"
            value={eol}
            color="var(--accent-orange)"
          />
          <SummaryCard
            label="Uptime"
            value={`${uptimePct.toFixed(0)}%`}
            color={uptimePct > 90 ? 'var(--accent-green)' : uptimePct > 70 ? 'var(--accent-yellow)' : 'var(--accent-red)'}
          />
          <SummaryCard
            label="Avg Fuel"
            value={`${avgFuel.toFixed(1)}`}
            color={avgFuel > 30 ? 'var(--accent-green)' : avgFuel > 15 ? 'var(--accent-yellow)' : 'var(--accent-red)'}
          />
        </div>
      </div>
    </div>
  );
}

function SummaryCard({ label, value, color }) {
  return (
    <div className="summary-card">
      <div className="summary-card__value" style={{ color }}>{value}</div>
      <div className="summary-card__label">{label}</div>
    </div>
  );
}
