/**
 * BullseyePlot — Conjunction proximity polar chart.
 * Center: selected satellite. Radial: miss distance. Color: risk level.
 * Shows nearby debris from the snapshot data.
 */

import React, { useRef, useEffect } from 'react';

const RISK_COLORS = {
  safe: '#00E676',
  warning: '#FFD740',
  critical: '#FF3D5A',
};

function getRiskColor(distKm) {
  if (distKm > 5) return RISK_COLORS.safe;
  if (distKm >= 1) return RISK_COLORS.warning;
  return RISK_COLORS.critical;
}

export default function BullseyePlot({ satellites, debrisCloud, selectedId }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const parent = canvas.parentElement;
    const w = parent.clientWidth;
    const h = parent.clientHeight;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.width = w + 'px';
    canvas.style.height = h + 'px';
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Background
    ctx.fillStyle = '#111620';
    ctx.fillRect(0, 0, w, h);

    const cx = w / 2;
    const cy = h / 2;
    const maxR = Math.min(w, h) / 2 - 20;

    // Find selected satellite
    const sat = satellites?.find(s => s.id === selectedId);
    if (!sat) {
      ctx.fillStyle = '#5A6478';
      ctx.font = '11px "JetBrains Mono"';
      ctx.textAlign = 'center';
      ctx.fillText('Select a satellite to view proximity', cx, cy);
      return;
    }

    // Distance rings (logarithmic-ish: 1km, 5km, 10km, 50km)
    const rings = [1, 5, 10, 50];
    const maxDist = 50; // km for ring scale

    for (let i = 0; i < rings.length; i++) {
      const r = (rings[i] / maxDist) * maxR;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.strokeStyle = i === 0 ? 'rgba(255,61,90,0.3)' :
                        i === 1 ? 'rgba(255,215,64,0.2)' :
                        'rgba(42,49,66,0.4)';
      ctx.lineWidth = i === 0 ? 1.5 : 0.8;
      ctx.stroke();

      // Ring labels
      ctx.fillStyle = '#5A6478';
      ctx.font = '9px "JetBrains Mono"';
      ctx.textAlign = 'left';
      ctx.fillText(`${rings[i]}km`, cx + r + 2, cy - 2);
    }

    // Cross-hair
    ctx.strokeStyle = 'rgba(42,49,66,0.4)';
    ctx.lineWidth = 0.5;
    ctx.beginPath(); ctx.moveTo(cx - maxR, cy); ctx.lineTo(cx + maxR, cy); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx, cy - maxR); ctx.lineTo(cx, cy + maxR); ctx.stroke();

    // Center satellite marker
    ctx.beginPath();
    ctx.arc(cx, cy, 4, 0, Math.PI * 2);
    ctx.fillStyle = '#00D4FF';
    ctx.fill();

    ctx.fillStyle = '#E8ECF4';
    ctx.font = '10px "JetBrains Mono"';
    ctx.textAlign = 'center';
    ctx.fillText(selectedId, cx, cy - 10);

    // Plot nearby debris as dots
    if (debrisCloud && debrisCloud.length > 0) {
      let plotCount = 0;
      for (const item of debrisCloud) {
        const dLat = item[1] - sat.lat;
        const dLon = item[2] - sat.lon;
        // Approximate distance in km (rough, for visualization)
        const distKm = Math.sqrt(dLat * dLat + dLon * dLon) * 111.32; // ~1 deg ≈ 111km

        if (distKm > maxDist) continue;
        plotCount++;

        const angle = Math.atan2(dLon, dLat);
        const r = (distKm / maxDist) * maxR;
        const dx = cx + r * Math.sin(angle);
        const dy = cy - r * Math.cos(angle);

        ctx.beginPath();
        ctx.arc(dx, dy, 2, 0, Math.PI * 2);
        ctx.fillStyle = getRiskColor(distKm);
        ctx.globalAlpha = 0.7;
        ctx.fill();
        ctx.globalAlpha = 1.0;
      }

      // Stats
      ctx.fillStyle = '#8892A4';
      ctx.font = '9px "JetBrains Mono"';
      ctx.textAlign = 'left';
      ctx.fillText(`${plotCount} objects in range`, 8, h - 8);
    }
  }, [satellites, debrisCloud, selectedId]);

  return (
    <div className="panel">
      <div className="panel__header">Conjunction Bullseye</div>
      <div className="panel__body">
        <canvas ref={canvasRef} />
      </div>
    </div>
  );
}
