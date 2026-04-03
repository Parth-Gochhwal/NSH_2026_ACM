/**
 * FleetPanel — Satellite fleet list with status, fuel bars, and click selection.
 */

import React, { useMemo } from 'react';

export default function FleetPanel({ satellites, selectedId, onSelect }) {
  const sorted = useMemo(() => {
    if (!satellites) return [];
    return [...satellites].sort((a, b) => a.id.localeCompare(b.id));
  }, [satellites]);

  return (
    <div className="float-panel" style={{ flex: '1 1 0', minHeight: 0 }}>
      <div className="panel-header">
        <span>Fleet Registry</span>
        <span className="panel-header__badge">{sorted.length}</span>
      </div>
      <div className="panel-body">
        {sorted.map((sat) => {
          const fuelPct = sat.fuel_pct ?? ((sat.fuel_kg / 50) * 100);
          const fuelColor =
            fuelPct > 60 ? 'var(--accent-green)' :
            fuelPct > 30 ? 'var(--accent-yellow)' :
            fuelPct > 10 ? 'var(--accent-orange)' :
            'var(--accent-red)';

          return (
            <div
              key={sat.id}
              id={`fleet-${sat.id}`}
              className={`fleet-row ${sat.id === selectedId ? 'fleet-row--selected' : ''}`}
              onClick={() => onSelect(sat.id)}
            >
              <div>
                <div className="fleet-row__id">{sat.id}</div>
                <div className="fuel-bar">
                  <div
                    className="fuel-bar__fill"
                    style={{
                      width: `${Math.max(0, Math.min(100, fuelPct))}%`,
                      background: fuelColor,
                    }}
                  />
                </div>
              </div>
              <div className="fleet-row__fuel" style={{ color: fuelColor }}>
                {sat.fuel_kg?.toFixed(1)}
              </div>
              <div className={`fleet-row__status status--${sat.status}`}>
                {sat.status}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
