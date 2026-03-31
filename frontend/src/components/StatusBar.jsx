/**
 * StatusBar — Top bar showing mission clock, tick count, warnings, and FPS.
 */

import React from 'react';

export default function StatusBar({ data, fps }) {
  const timestamp = data?.timestamp ?? '—';
  const satCount = data?.satellites?.length ?? 0;
  const debrisCount = data?.debris_cloud?.length ?? 0;
  const warningCount = data?.satellites?.filter(s => s.status !== 'NOMINAL').length ?? 0;

  return (
    <div className="status-bar">
      <div className="status-bar__logo">
        <span className="status-bar__logo-dot" />
        AETHER · Orbital Insight
      </div>
      <div className="status-bar__metrics">
        <div className="status-bar__metric">
          <span className="status-bar__metric-label">Mission Clock</span>
          <span className="status-bar__metric-value status-bar__metric-value--cyan">
            {timestamp.replace('T', ' ').replace('Z', ' UTC')}
          </span>
        </div>
        <div className="status-bar__metric">
          <span className="status-bar__metric-label">Satellites</span>
          <span className="status-bar__metric-value status-bar__metric-value--green">{satCount}</span>
        </div>
        <div className="status-bar__metric">
          <span className="status-bar__metric-label">Debris Tracked</span>
          <span className="status-bar__metric-value">{debrisCount.toLocaleString()}</span>
        </div>
        <div className="status-bar__metric">
          <span className="status-bar__metric-label">Warnings</span>
          <span className={`status-bar__metric-value ${warningCount > 0 ? 'status-bar__metric-value--yellow' : 'status-bar__metric-value--green'}`}>
            {warningCount}
          </span>
        </div>
        <div className="status-bar__metric">
          <span className="status-bar__metric-label">Update Rate</span>
          <span className="status-bar__metric-value">{fps} Hz</span>
        </div>
      </div>
    </div>
  );
}
