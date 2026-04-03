/**
 * ManeuverTimeline — Chronological schedule of past/future maneuvers (Gantt-style).
 */

import React from 'react';

export default function ManeuverTimeline({ maneuvers }) {
  const log = maneuvers || [];

  return (
    <div className="float-panel" style={{ flex: 1 }}>
      <div className="panel-header">
        <span>Maneuver Log</span>
        <span className="panel-header__badge">{log.length}</span>
      </div>
      <div className="panel-body">
        {log.length === 0 ? (
          <div className="no-selection" style={{ height: '100%' }}>
            <div style={{ color: 'var(--text-dim)', fontSize: '10px' }}>
              No maneuvers executed yet
            </div>
          </div>
        ) : (
          log.slice(0, 30).map((m, i) => {
            const time = m.time ?? 0;
            const hours = Math.floor(time / 3600);
            const mins = Math.floor((time % 3600) / 60);
            const timeStr = `T+${String(hours).padStart(2, '0')}:${String(mins).padStart(2, '0')}`;
            const dvMs = ((m.delta_v_mag_kms ?? 0) * 1000).toFixed(2);

            return (
              <div key={i} className="mnvr-row">
                <div className="mnvr-row__time">{timeStr}</div>
                <div className="mnvr-row__sat">{m.sat_id}</div>
                <div className="mnvr-row__dv">{dvMs} m/s</div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
