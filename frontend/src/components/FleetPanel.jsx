/**
 * FleetPanel — Right sidebar showing scrollable fleet health table with
 * fuel bars, status badges, and click-to-select interaction.
 */

import React from 'react';

function fuelColor(fuelKg, maxFuel = 50) {
  const frac = fuelKg / maxFuel;
  if (frac > 0.5) return 'var(--accent-green)';
  if (frac > 0.2) return 'var(--accent-yellow)';
  if (frac > 0.05) return 'var(--accent-orange)';
  return 'var(--accent-red)';
}

function statusClass(status) {
  switch (status) {
    case 'NOMINAL': return 'status--nominal';
    case 'WARNING': return 'status--warning';
    case 'CRITICAL': return 'status--critical';
    case 'EOL': return 'status--eol';
    default: return 'status--nominal';
  }
}

export default function FleetPanel({ satellites, selectedId, onSelect }) {
  const sats = satellites ?? [];

  return (
    <div className="sidebar">
      <div className="sidebar__header">Fleet Health · {sats.length} Active</div>
      <div className="sidebar__content">
        {sats.map(sat => (
          <div
            key={sat.id}
            className={`fleet-row ${sat.id === selectedId ? 'fleet-row--selected' : ''}`}
            onClick={() => onSelect(sat.id)}
          >
            <div>
              <div className="fleet-row__id">{sat.id}</div>
              <div className="fuel-bar">
                <div
                  className="fuel-bar__fill"
                  style={{
                    width: `${Math.min(100, (sat.fuel_kg / 50) * 100)}%`,
                    background: fuelColor(sat.fuel_kg),
                  }}
                />
              </div>
            </div>
            <div className="fleet-row__fuel" style={{ color: fuelColor(sat.fuel_kg) }}>
              {sat.fuel_kg.toFixed(1)}kg
            </div>
            <div className={`fleet-row__status ${statusClass(sat.status)}`}>
              {sat.status}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
