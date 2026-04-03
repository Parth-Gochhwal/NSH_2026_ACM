/**
 * ConjunctionPanel — Real-time conjunction alerts feed with severity indicators.
 */

import React from 'react';

export default function ConjunctionPanel({ conjunctions }) {
  const alerts = conjunctions || [];

  return (
    <div className="float-panel" style={{ flex: '0 0 auto', maxHeight: '240px' }}>
      <div className="panel-header">
        <span>Conjunction Alerts</span>
        <span className="panel-header__badge" style={
          alerts.length > 0 ? { background: 'rgba(255,61,90,0.15)', color: 'var(--accent-red)' } : {}
        }>
          {alerts.length}
        </span>
      </div>
      <div className="panel-body">
        {alerts.length === 0 ? (
          <div className="no-selection" style={{ height: 'auto', padding: '16px' }}>
            <div style={{ color: 'var(--accent-green)', fontSize: '10px', letterSpacing: '1px' }}>
              ✓ NO ACTIVE CONJUNCTIONS
            </div>
          </div>
        ) : (
          alerts.map((alert, i) => {
            const dist = alert.miss_distance_km ?? alert.miss_distance ?? 0;
            const severity =
              dist < 0.05 ? 'critical' :
              dist < 0.1 ? 'warning' : 'safe';

            return (
              <div key={i} className="conj-alert">
                <div className={`conj-alert__indicator conj-alert__indicator--${severity}`} />
                <div className="conj-alert__text">
                  <span style={{ color: 'var(--accent-cyan)', fontFamily: '"JetBrains Mono", monospace' }}>
                    {alert.sat_id}
                  </span>
                  <span style={{ color: 'var(--text-muted)', margin: '0 4px' }}>↔</span>
                  <span style={{ color: 'var(--text-secondary)', fontFamily: '"JetBrains Mono", monospace', fontSize: '9px' }}>
                    {alert.debris_id}
                  </span>
                </div>
                <div className="conj-alert__dist" style={{
                  color: severity === 'critical' ? 'var(--accent-red)' :
                         severity === 'warning' ? 'var(--accent-yellow)' :
                         'var(--accent-green)',
                }}>
                  {(dist * 1000).toFixed(0)}m
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
