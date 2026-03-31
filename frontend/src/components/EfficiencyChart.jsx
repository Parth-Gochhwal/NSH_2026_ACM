/**
 * EfficiencyChart — Delta-V cost analysis scatter/line chart.
 * Plots cumulative fuel consumed vs simulation time to demonstrate
 * algorithm efficiency. Overlays collision avoidance events.
 */

import React, { useRef, useEffect } from 'react';

// Accumulate data points across renders
const historyRef = { points: [], maxPoints: 200 };

export default function EfficiencyChart({ satellites, timestamp }) {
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

    ctx.fillStyle = '#111620';
    ctx.fillRect(0, 0, w, h);

    if (!satellites || satellites.length === 0) return;

    // Calculate total fuel consumed
    const maxFuel = 50;
    const totalFuelConsumed = satellites.reduce((sum, s) => sum + (maxFuel - s.fuel_kg), 0);
    const avgFuelRemaining = satellites.reduce((sum, s) => sum + s.fuel_kg, 0) / satellites.length;

    // Record data point
    const now = Date.now();
    const pts = historyRef.points;
    if (pts.length === 0 || now - pts[pts.length - 1].t > 1500) {
      pts.push({ t: now, fuelUsed: totalFuelConsumed, avgRemaining: avgFuelRemaining });
      if (pts.length > historyRef.maxPoints) pts.shift();
    }

    const pad = { top: 20, right: 16, bottom: 28, left: 50 };
    const chartW = w - pad.left - pad.right;
    const chartH = h - pad.top - pad.bottom;

    // Axes
    ctx.strokeStyle = 'rgba(42, 49, 66, 0.6)';
    ctx.lineWidth = 0.5;
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top);
    ctx.lineTo(pad.left, pad.top + chartH);
    ctx.lineTo(pad.left + chartW, pad.top + chartH);
    ctx.stroke();

    if (pts.length < 2) return;

    // Scale
    const tMin = pts[0].t;
    const tMax = pts[pts.length - 1].t;
    const tRange = Math.max(tMax - tMin, 1);

    const maxFuelUsed = Math.max(10, ...pts.map(p => p.fuelUsed));

    // Grid lines
    ctx.strokeStyle = 'rgba(42, 49, 66, 0.25)';
    for (let i = 1; i <= 4; i++) {
      const gy = pad.top + chartH - (i / 4) * chartH;
      ctx.beginPath(); ctx.moveTo(pad.left, gy); ctx.lineTo(pad.left + chartW, gy); ctx.stroke();
    }

    // Plot fuel consumed line
    ctx.beginPath();
    ctx.strokeStyle = '#FF9100';
    ctx.lineWidth = 1.5;
    for (let i = 0; i < pts.length; i++) {
      const x = pad.left + ((pts[i].t - tMin) / tRange) * chartW;
      const y = pad.top + chartH - (pts[i].fuelUsed / maxFuelUsed) * chartH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Plot avg remaining line
    ctx.beginPath();
    ctx.strokeStyle = '#00E676';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    for (let i = 0; i < pts.length; i++) {
      const x = pad.left + ((pts[i].t - tMin) / tRange) * chartW;
      const y = pad.top + chartH - (pts[i].avgRemaining / maxFuel) * chartH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    // Labels
    ctx.fillStyle = '#5A6478';
    ctx.font = '9px "JetBrains Mono"';
    ctx.textAlign = 'center';
    ctx.fillText('Time →', pad.left + chartW / 2, h - 4);

    ctx.save();
    ctx.translate(10, pad.top + chartH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('Fuel (kg)', 0, 0);
    ctx.restore();

    // Legend
    ctx.fillStyle = '#FF9100';
    ctx.fillRect(pad.left + 8, pad.top + 2, 12, 2);
    ctx.fillStyle = '#8892A4';
    ctx.textAlign = 'left';
    ctx.fillText('Total Consumed', pad.left + 24, pad.top + 6);

    ctx.fillStyle = '#00E676';
    ctx.fillRect(pad.left + 8, pad.top + 14, 12, 2);
    ctx.fillStyle = '#8892A4';
    ctx.fillText('Avg Remaining', pad.left + 24, pad.top + 18);

    // Current values
    ctx.fillStyle = '#E8ECF4';
    ctx.font = '10px "JetBrains Mono"';
    ctx.textAlign = 'right';
    ctx.fillText(`ΔFuel: ${totalFuelConsumed.toFixed(2)} kg`, w - pad.right, pad.top + 10);
  }, [satellites, timestamp]);

  return (
    <div className="panel">
      <div className="panel__header">ΔV Cost Analysis</div>
      <div className="panel__body">
        <canvas ref={canvasRef} />
      </div>
    </div>
  );
}
