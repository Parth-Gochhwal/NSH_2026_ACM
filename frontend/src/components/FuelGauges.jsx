/**
 * FuelGauges — Visual fuel gauge representing m_fuel for every satellite.
 * PS §6.2 requirement: fleet-wide health monitoring with visual fuel gauges.
 */

import React, { useRef, useEffect, useCallback } from 'react';

export default function FuelGauges({ satellites }) {
  const canvasRef = useRef(null);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const parent = canvas.parentElement;
    const rect = parent.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio, 2);

    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    canvas.style.width = `${rect.width}px`;
    canvas.style.height = `${rect.height}px`;

    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);

    const w = rect.width;
    const h = rect.height;

    // Background
    ctx.fillStyle = 'rgba(17, 22, 32, 0.95)';
    ctx.fillRect(0, 0, w, h);

    // Title
    ctx.font = '700 8px Inter, sans-serif';
    ctx.fillStyle = '#5A6478';
    ctx.textAlign = 'left';
    ctx.fillText('FLEET FUEL GAUGES', 8, 14);

    const sats = satellites || [];
    if (sats.length === 0) {
      ctx.font = '400 9px Inter, sans-serif';
      ctx.fillStyle = '#3A4258';
      ctx.textAlign = 'center';
      ctx.fillText('No satellite data', w / 2, h / 2);
      return;
    }

    // Layout: vertical bars for each satellite
    const padL = 8;
    const padR = 8;
    const padT = 24;
    const padB = 16;
    const chartW = w - padL - padR;
    const chartH = h - padT - padB;

    const barW = Math.max(2, Math.min(12, (chartW / sats.length) - 2));
    const gap = (chartW - barW * sats.length) / Math.max(sats.length - 1, 1);

    for (let i = 0; i < sats.length; i++) {
      const sat = sats[i];
      const fuelPct = sat.fuel_pct ?? ((sat.fuel_kg / 50) * 100);
      const x = padL + i * (barW + gap);
      const barH = (fuelPct / 100) * chartH;

      // Background bar
      ctx.fillStyle = 'rgba(255, 255, 255, 0.04)';
      ctx.fillRect(x, padT, barW, chartH);

      // Fuel bar (gradient based on level)
      let color;
      if (fuelPct > 60) color = '#00E676';
      else if (fuelPct > 30) color = '#FFD740';
      else if (fuelPct > 10) color = '#FF9100';
      else color = '#FF3D5A';

      const grad = ctx.createLinearGradient(0, padT + chartH - barH, 0, padT + chartH);
      grad.addColorStop(0, color);
      grad.addColorStop(1, color + '44');
      ctx.fillStyle = grad;
      ctx.fillRect(x, padT + chartH - barH, barW, barH);

      // Glow effect at top of bar
      if (barH > 2) {
        ctx.fillStyle = color + '33';
        ctx.fillRect(x - 1, padT + chartH - barH - 1, barW + 2, 3);
      }

      // Label (show every 5th satellite ID)
      if (i % Math.max(1, Math.floor(sats.length / 10)) === 0 || sats.length <= 10) {
        ctx.save();
        ctx.translate(x + barW / 2, padT + chartH + 3);
        ctx.rotate(Math.PI / 4);
        ctx.font = '400 6px "JetBrains Mono", monospace';
        ctx.fillStyle = '#5A6478';
        ctx.textAlign = 'left';
        ctx.fillText(sat.id?.replace('SAT-', '') || i, 0, 0);
        ctx.restore();
      }
    }

    // Y-axis labels
    for (let p = 0; p <= 100; p += 25) {
      const y = padT + chartH - (p / 100) * chartH;
      ctx.font = '400 7px "JetBrains Mono", monospace';
      ctx.fillStyle = '#3A4258';
      ctx.textAlign = 'right';
      // Only draw label if we have space
    }
  }, [satellites]);

  useEffect(() => {
    draw();
    const observer = new ResizeObserver(draw);
    if (canvasRef.current?.parentElement) {
      observer.observe(canvasRef.current.parentElement);
    }
    return () => observer.disconnect();
  }, [draw]);

  return <canvas ref={canvasRef} className="chart-canvas" />;
}
