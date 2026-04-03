/**
 * ChartsPanel — Canvas-based evaluation charts.
 *
 * Renders:
 *   1. Fuel Consumption over time (line chart)
 *   2. Constellation Uptime % (area chart)
 *   3. Conjunctions Avoided (bar chart)
 */

import React, { useRef, useEffect, useCallback } from 'react';

export default function ChartsPanel({ metrics }) {
  const canvasRef = useRef(null);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio, 2);

    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    canvas.style.width = `${rect.width}px`;
    canvas.style.height = `${rect.height}px`;
    ctx.scale(dpr, dpr);

    const w = rect.width;
    const h = rect.height;

    // Background
    ctx.fillStyle = 'rgba(17, 22, 32, 0.95)';
    ctx.fillRect(0, 0, w, h);

    const fuelHistory = metrics?.fuel_history || [];
    const uptimeHistory = metrics?.uptime_history || [];

    // Split into two chart areas
    const chartW = w / 2 - 20;
    const chartH = h - 50;
    const padL = 40;
    const padT = 30;
    const padR = 10;
    const padB = 20;

    // ─── Left Chart: Fuel Over Time ───
    drawLineChart(ctx, {
      x: padL,
      y: padT,
      w: chartW - padL - padR,
      h: chartH - padT - padB,
      data: fuelHistory.map(d => d.avg_fuel),
      label: 'AVG FUEL (kg)',
      color: '#00E676',
      gradientTop: 'rgba(0, 230, 118, 0.15)',
      gradientBot: 'rgba(0, 230, 118, 0.0)',
      maxVal: 50,
      minData: fuelHistory.map(d => d.min_fuel),
      minColor: '#FF9100',
    });

    // ─── Right Chart: Uptime Over Time ───
    drawLineChart(ctx, {
      x: w / 2 + padL / 2,
      y: padT,
      w: chartW - padL - padR,
      h: chartH - padT - padB,
      data: uptimeHistory.map(d => d.pct_in_box),
      label: 'CONSTELLATION UPTIME (%)',
      color: '#4A9EFF',
      gradientTop: 'rgba(74, 158, 255, 0.15)',
      gradientBot: 'rgba(74, 158, 255, 0.0)',
      maxVal: 100,
    });
  }, [metrics]);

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

function drawLineChart(ctx, {
  x, y, w, h, data, label, color, gradientTop, gradientBot,
  maxVal = 0, minData, minColor,
}) {
  if (!data || data.length === 0) {
    // Empty state
    ctx.font = '600 9px Inter, sans-serif';
    ctx.fillStyle = '#5A6478';
    ctx.textAlign = 'center';
    ctx.fillText(label, x + w / 2, y + h / 2 - 6);
    ctx.font = '400 8px Inter, sans-serif';
    ctx.fillText('Awaiting data...', x + w / 2, y + h / 2 + 8);
    return;
  }

  // Title
  ctx.font = '700 8px Inter, sans-serif';
  ctx.fillStyle = '#5A6478';
  ctx.textAlign = 'left';
  ctx.letterSpacing = '1px';
  ctx.fillText(label, x, y - 10);

  // Auto-scale
  const max = maxVal || Math.max(...data, 1);
  const min = 0;
  const range = max - min || 1;

  // Grid lines
  ctx.strokeStyle = 'rgba(42, 49, 66, 0.4)';
  ctx.lineWidth = 0.5;
  for (let i = 0; i <= 4; i++) {
    const gy = y + h - (i / 4) * h;
    ctx.beginPath();
    ctx.moveTo(x, gy);
    ctx.lineTo(x + w, gy);
    ctx.stroke();

    // Y-axis labels
    ctx.font = '400 8px "JetBrains Mono", monospace';
    ctx.fillStyle = '#5A6478';
    ctx.textAlign = 'right';
    ctx.fillText(((i / 4) * max).toFixed(0), x - 4, gy + 3);
  }

  // Gradient fill
  const grad = ctx.createLinearGradient(0, y, 0, y + h);
  grad.addColorStop(0, gradientTop);
  grad.addColorStop(1, gradientBot);

  const n = data.length;
  const stepX = w / Math.max(n - 1, 1);

  // Fill area
  ctx.beginPath();
  ctx.moveTo(x, y + h);
  for (let i = 0; i < n; i++) {
    const px = x + i * stepX;
    const py = y + h - ((data[i] - min) / range) * h;
    ctx.lineTo(px, py);
  }
  ctx.lineTo(x + (n - 1) * stepX, y + h);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  // Line
  ctx.beginPath();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.lineJoin = 'round';
  for (let i = 0; i < n; i++) {
    const px = x + i * stepX;
    const py = y + h - ((data[i] - min) / range) * h;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();

  // Min line (optional)
  if (minData && minData.length > 0) {
    ctx.beginPath();
    ctx.strokeStyle = minColor || '#FF9100';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    for (let i = 0; i < minData.length; i++) {
      const px = x + i * stepX;
      const py = y + h - ((minData[i] - min) / range) * h;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Current value indicator
  if (n > 0) {
    const lastVal = data[n - 1];
    const lastX = x + (n - 1) * stepX;
    const lastY = y + h - ((lastVal - min) / range) * h;

    // Dot
    ctx.beginPath();
    ctx.arc(lastX, lastY, 3, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();

    // Value label
    ctx.font = '600 9px "JetBrains Mono", monospace';
    ctx.fillStyle = color;
    ctx.textAlign = 'right';
    ctx.fillText(lastVal.toFixed(1), x + w, y - 10);
  }
}
