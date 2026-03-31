/**
 * FuelGauges — Compact fleet-wide fuel visualization.
 * Vertical bars for all 50 satellites, color-coded by remaining fuel level.
 */

import React, { useRef, useEffect } from 'react';

export default function FuelGauges({ satellites }) {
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

    const sats = satellites ?? [];
    if (sats.length === 0) return;

    const maxFuel = 50;
    const padding = 12;
    const barAreaW = w - padding * 2;
    const barAreaH = h - padding * 2 - 16; // leave room for label
    const gap = 2;
    const barW = Math.max(2, (barAreaW - gap * (sats.length - 1)) / sats.length);

    // Sort by fuel for visual clarity
    const sorted = [...sats].sort((a, b) => b.fuel_kg - a.fuel_kg);

    for (let i = 0; i < sorted.length; i++) {
      const sat = sorted[i];
      const frac = Math.min(1, sat.fuel_kg / maxFuel);
      const x = padding + i * (barW + gap);
      const fullH = barAreaH;
      const fillH = fullH * frac;

      // Background track
      ctx.fillStyle = 'rgba(42, 49, 66, 0.3)';
      ctx.fillRect(x, padding, barW, fullH);

      // Fuel fill
      const color = frac > 0.5 ? '#00E676' :
                    frac > 0.2 ? '#FFD740' :
                    frac > 0.05 ? '#FF9100' : '#FF3D5A';
      ctx.fillStyle = color;
      ctx.fillRect(x, padding + fullH - fillH, barW, fillH);
    }

    // Labels
    ctx.fillStyle = '#5A6478';
    ctx.font = '9px "JetBrains Mono"';
    ctx.textAlign = 'left';
    ctx.fillText('Fuel Status (sorted by remaining)', padding, h - 4);

    // Scale markers
    ctx.fillStyle = '#5A6478';
    ctx.font = '8px "JetBrains Mono"';
    ctx.textAlign = 'right';
    ctx.fillText('50kg', padding - 2, padding + 8);
    ctx.fillText('0kg', padding - 2, padding + barAreaH);
  }, [satellites]);

  return (
    <div className="panel">
      <div className="panel__header">Fleet Fuel Reserves</div>
      <div className="panel__body">
        <canvas ref={canvasRef} />
      </div>
    </div>
  );
}
