/**
 * BullseyePlot — Conjunction "Bullseye" polar proximity chart.
 *
 * PS §6.2 requirement:
 *   - Center Point: Selected satellite
 *   - Radial Distance: Time of Closest Approach (TCA)
 *   - Angle: Relative approach vector
 *   - Risk Indexing: Color-coded by miss distance
 *     Green = Safe, Yellow = Warning < 5 km, Red = Critical < 1 km
 */

import React, { useRef, useEffect, useCallback } from 'react';

export default function BullseyePlot({ conjunctions, selectedId }) {
  const canvasRef = useRef(null);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const parent = canvas.parentElement;
    const rect = parent.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio, 2);
    const size = Math.min(rect.width, rect.height);

    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    canvas.style.width = `${rect.width}px`;
    canvas.style.height = `${rect.height}px`;

    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);

    const w = rect.width;
    const h = rect.height;
    const cx = w / 2;
    const cy = h / 2;
    const maxR = Math.min(w, h) / 2 - 20;

    // Background
    ctx.fillStyle = 'rgba(17, 22, 32, 0.95)';
    ctx.fillRect(0, 0, w, h);

    // Title
    ctx.font = '700 8px Inter, sans-serif';
    ctx.fillStyle = '#5A6478';
    ctx.textAlign = 'left';
    ctx.fillText('BULLSEYE PROXIMITY', 8, 14);

    if (selectedId) {
      ctx.font = '600 9px "JetBrains Mono", monospace';
      ctx.fillStyle = '#00D4FF';
      ctx.textAlign = 'right';
      ctx.fillText(selectedId, w - 8, 14);
    }

    // Concentric rings (TCA zones)
    const rings = [
      { r: 0.25, label: '< 1 km', color: 'rgba(255, 61, 90, 0.08)' },
      { r: 0.5, label: '< 5 km', color: 'rgba(255, 215, 64, 0.05)' },
      { r: 0.75, label: '< 10 km', color: 'rgba(0, 230, 118, 0.03)' },
      { r: 1.0, label: '> 10 km', color: 'transparent' },
    ];

    // Draw rings
    for (const ring of rings) {
      const r = ring.r * maxR;

      // Fill
      if (ring.color !== 'transparent') {
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.fillStyle = ring.color;
        ctx.fill();
      }

      // Ring border
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(42, 49, 66, 0.4)';
      ctx.lineWidth = 0.5;
      ctx.stroke();

      // Label
      ctx.font = '400 7px "JetBrains Mono", monospace';
      ctx.fillStyle = '#3A4258';
      ctx.textAlign = 'left';
      ctx.fillText(ring.label, cx + 4, cy - r + 8);
    }

    // Cross-hairs
    ctx.strokeStyle = 'rgba(42, 49, 66, 0.25)';
    ctx.lineWidth = 0.5;
    ctx.beginPath();
    ctx.moveTo(cx - maxR, cy);
    ctx.lineTo(cx + maxR, cy);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(cx, cy - maxR);
    ctx.lineTo(cx, cy + maxR);
    ctx.stroke();

    // Center dot (selected satellite)
    ctx.beginPath();
    ctx.arc(cx, cy, 4, 0, Math.PI * 2);
    ctx.fillStyle = '#00D4FF';
    ctx.fill();
    ctx.beginPath();
    ctx.arc(cx, cy, 7, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(0, 212, 255, 0.4)';
    ctx.lineWidth = 1;
    ctx.stroke();

    // Plot conjunction events
    const alerts = conjunctions || [];
    const relevant = selectedId
      ? alerts.filter(a => a.sat_id === selectedId)
      : alerts;

    if (relevant.length === 0 && !selectedId) {
      ctx.font = '400 9px Inter, sans-serif';
      ctx.fillStyle = '#3A4258';
      ctx.textAlign = 'center';
      ctx.fillText('Select a satellite to view proximity', cx, cy + maxR + 14);
    }

    relevant.forEach((alert, i) => {
      const dist = alert.miss_distance_km ?? alert.miss_distance ?? 10;
      // Map distance to radial position (closer = center)
      const normDist = Math.min(dist / 10, 1);
      const r = normDist * maxR;
      // Spread angle by index
      const angle = (i / Math.max(relevant.length, 1)) * Math.PI * 2 - Math.PI / 2;

      const px = cx + r * Math.cos(angle);
      const py = cy + r * Math.sin(angle);

      // Color by risk
      let dotColor;
      if (dist < 0.1) dotColor = '#FF3D5A';      // Critical < 100m
      else if (dist < 1) dotColor = '#FF9100';     // High risk
      else if (dist < 5) dotColor = '#FFD740';     // Warning
      else dotColor = '#00E676';                   // Safe

      // Glow
      ctx.beginPath();
      ctx.arc(px, py, 6, 0, Math.PI * 2);
      ctx.fillStyle = dotColor + '22';
      ctx.fill();

      // Dot
      ctx.beginPath();
      ctx.arc(px, py, 3, 0, Math.PI * 2);
      ctx.fillStyle = dotColor;
      ctx.fill();

      // Label
      ctx.font = '500 7px "JetBrains Mono", monospace';
      ctx.fillStyle = dotColor;
      ctx.textAlign = 'center';
      ctx.fillText(`${(dist * 1000).toFixed(0)}m`, px, py - 8);
    });
  }, [conjunctions, selectedId]);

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
