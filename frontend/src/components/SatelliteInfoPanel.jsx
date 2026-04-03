/**
 * SatelliteInfoPanel — Detailed info panel for selected satellite.
 */

import React from 'react';

export default function SatelliteInfoPanel({ satellite }) {
  if (!satellite) {
    return (
      <div className="float-panel" style={{ flex: '0 0 auto' }}>
        <div className="panel-header">
          <span>Satellite Detail</span>
        </div>
        <div className="panel-body">
          <div className="no-selection">
            <div className="no-selection__icon">🛰️</div>
            <div className="no-selection__text">
              Click a satellite in the fleet list<br />or the 3D view to inspect
            </div>
          </div>
        </div>
      </div>
    );
  }

  const fuelPct = satellite.fuel_pct ?? ((satellite.fuel_kg / 50) * 100);
  const fuelColor =
    fuelPct > 60 ? 'var(--accent-green)' :
    fuelPct > 30 ? 'var(--accent-yellow)' :
    fuelPct > 10 ? 'var(--accent-orange)' :
    'var(--accent-red)';

  const pos = satellite.pos || [0, 0, 0];
  const vel = satellite.vel || [0, 0, 0];
  const alt = Math.sqrt(pos[0] ** 2 + pos[1] ** 2 + pos[2] ** 2) - 6378.137;
  const speed = Math.sqrt(vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2);

  return (
    <div className="float-panel" style={{ flex: '0 0 auto' }}>
      <div className="panel-header">
        <span>{satellite.id}</span>
        <span className={`fleet-row__status status--${satellite.status}`}>
          {satellite.status}
        </span>
      </div>
      <div className="panel-body" style={{ padding: '6px' }}>
        <div className="sat-info-grid">
          <InfoItem label="Altitude" value={`${alt.toFixed(1)} km`} />
          <InfoItem label="Speed" value={`${speed.toFixed(3)} km/s`} />
          <InfoItem
            label="Fuel Remaining"
            value={`${satellite.fuel_kg?.toFixed(2)} kg`}
            valueColor={fuelColor}
          />
          <InfoItem
            label="Fuel %"
            value={`${fuelPct.toFixed(1)}%`}
            valueColor={fuelColor}
          />
          <InfoItem
            label="Position (ECI)"
            value={`[${pos.map(v => v.toFixed(1)).join(', ')}]`}
            wide
          />
          <InfoItem
            label="Velocity (ECI)"
            value={`[${vel.map(v => v.toFixed(4)).join(', ')}]`}
            wide
          />
          <InfoItem label="Burns" value={satellite.burns ?? 0} />
          <InfoItem
            label="Slot Drift"
            value={`${(satellite.dist_to_slot ?? 0).toFixed(2)} km`}
            valueColor={
              (satellite.dist_to_slot ?? 0) < 5 ? 'var(--accent-green)' :
              (satellite.dist_to_slot ?? 0) < 20 ? 'var(--accent-yellow)' :
              'var(--accent-red)'
            }
          />
          <InfoItem
            label="In SK Box"
            value={satellite.in_box ? 'YES' : 'NO'}
            valueColor={satellite.in_box ? 'var(--accent-green)' : 'var(--accent-red)'}
          />
          <InfoItem
            label="EOL"
            value={satellite.is_eol ? 'YES' : 'NO'}
            valueColor={satellite.is_eol ? 'var(--accent-red)' : 'var(--accent-green)'}
          />
        </div>

        {/* Fuel gauge bar */}
        <div style={{ padding: '8px 4px 4px' }}>
          <div style={{
            height: '6px',
            background: 'rgba(255,255,255,0.06)',
            borderRadius: '3px',
            overflow: 'hidden',
          }}>
            <div style={{
              width: `${Math.max(0, Math.min(100, fuelPct))}%`,
              height: '100%',
              background: `linear-gradient(90deg, ${fuelColor}, ${fuelColor}88)`,
              borderRadius: '3px',
              transition: 'width 0.5s cubic-bezier(0.4, 0, 0.2, 1)',
              boxShadow: `0 0 8px ${fuelColor}44`,
            }} />
          </div>
        </div>
      </div>
    </div>
  );
}

function InfoItem({ label, value, valueColor, wide }) {
  return (
    <div className={`sat-info-item ${wide ? 'sat-info-item--wide' : ''}`}>
      <div className="sat-info-label">{label}</div>
      <div className="sat-info-value" style={valueColor ? { color: valueColor } : {}}>
        {value}
      </div>
    </div>
  );
}
