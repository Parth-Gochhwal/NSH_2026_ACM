/**
 * ManeuverTimeline — Horizontal Gantt-style scheduler.
 * Shows simulated maneuver blocks with burn windows, cooldown periods,
 * and blackout zone indicators.
 */

import React, { useRef, useEffect } from 'react';

// Simulated maneuver data (in a real system, this would come from the API)
function generateManeuverBlocks(satellites, timestamp) {
  if (!satellites || satellites.length === 0) return [];

  const blocks = [];
  const now = new Date(timestamp || Date.now()).getTime();

  // Generate representative maneuver blocks for satellites with lower fuel
  // (indicating they've already burned)
  satellites.forEach((sat, idx) => {
    const fuelUsed = 50 - sat.fuel_kg;
    if (fuelUsed > 0.1) {
      const burnCount = Math.ceil(fuelUsed / 2);
      for (let b = 0; b < Math.min(burnCount, 3); b++) {
        const burnStart = now - (burnCount - b) * 1200000; // 20min intervals
        blocks.push({
          satId: sat.id,
          type: 'burn',
          start: burnStart,
          duration: 10000, // 10s burn
          label: `EVA-${b + 1}`,
        });
        blocks.push({
          satId: sat.id,
          type: 'cooldown',
          start: burnStart + 10000,
          duration: 600000, // 600s cooldown
          label: 'COOL',
        });
      }
    }
  });

  return blocks.slice(0, 30); // Limit for display
}

export default function ManeuverTimeline({ satellites, timestamp }) {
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

    const blocks = generateManeuverBlocks(satellites, timestamp);
    if (blocks.length === 0) {
      ctx.fillStyle = '#5A6478';
      ctx.font = '11px "JetBrains Mono"';
      ctx.textAlign = 'center';
      ctx.fillText('No maneuvers scheduled', w / 2, h / 2);
      return;
    }

    const pad = { top: 8, right: 16, bottom: 20, left: 90 };
    const chartW = w - pad.left - pad.right;
    const chartH = h - pad.top - pad.bottom;

    // Get unique satellites with maneuvers
    const satIds = [...new Set(blocks.map(b => b.satId))].slice(0, 8);
    const rowH = Math.min(24, chartH / satIds.length);

    // Time range
    const allTimes = blocks.flatMap(b => [b.start, b.start + b.duration]);
    const tMin = Math.min(...allTimes);
    const tMax = Math.max(...allTimes);
    const tRange = Math.max(tMax - tMin, 60000);

    // Satellite labels
    ctx.fillStyle = '#8892A4';
    ctx.font = '9px "JetBrains Mono"';
    ctx.textAlign = 'right';
    satIds.forEach((id, i) => {
      const y = pad.top + i * rowH + rowH / 2;
      ctx.fillText(id, pad.left - 6, y + 3);

      // Row separator
      ctx.strokeStyle = 'rgba(42,49,66,0.3)';
      ctx.lineWidth = 0.5;
      ctx.beginPath();
      ctx.moveTo(pad.left, pad.top + (i + 1) * rowH);
      ctx.lineTo(w - pad.right, pad.top + (i + 1) * rowH);
      ctx.stroke();
    });

    // Now line
    const now = new Date(timestamp || Date.now()).getTime();
    const nowX = pad.left + ((now - tMin) / tRange) * chartW;
    if (nowX > pad.left && nowX < w - pad.right) {
      ctx.strokeStyle = 'rgba(0, 212, 255, 0.5)';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(nowX, pad.top);
      ctx.lineTo(nowX, pad.top + chartH);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = '#00D4FF';
      ctx.font = '8px "JetBrains Mono"';
      ctx.textAlign = 'center';
      ctx.fillText('NOW', nowX, h - 4);
    }

    // Draw blocks
    for (const block of blocks) {
      const rowIdx = satIds.indexOf(block.satId);
      if (rowIdx === -1) continue;

      const x = pad.left + ((block.start - tMin) / tRange) * chartW;
      const bw = Math.max(2, (block.duration / tRange) * chartW);
      const y = pad.top + rowIdx * rowH + 4;
      const bh = rowH - 8;

      if (block.type === 'burn') {
        ctx.fillStyle = 'rgba(255, 145, 0, 0.7)';
        ctx.fillRect(x, y, bw, bh);
        // Glow
        ctx.shadowColor = '#FF9100';
        ctx.shadowBlur = 4;
        ctx.fillRect(x, y, bw, bh);
        ctx.shadowBlur = 0;
      } else if (block.type === 'cooldown') {
        ctx.fillStyle = 'rgba(74, 158, 255, 0.25)';
        ctx.fillRect(x, y, bw, bh);
        ctx.strokeStyle = 'rgba(74, 158, 255, 0.4)';
        ctx.lineWidth = 0.5;
        ctx.strokeRect(x, y, bw, bh);
      } else if (block.type === 'blackout') {
        ctx.fillStyle = 'rgba(255, 61, 90, 0.15)';
        ctx.fillRect(x, y, bw, bh);
        // Hatching
        ctx.strokeStyle = 'rgba(255, 61, 90, 0.3)';
        ctx.lineWidth = 0.5;
        for (let hx = x; hx < x + bw; hx += 4) {
          ctx.beginPath(); ctx.moveTo(hx, y); ctx.lineTo(hx + bh, y + bh); ctx.stroke();
        }
      }
    }

    // Legend
    ctx.font = '8px "JetBrains Mono"';
    ctx.textAlign = 'left';
    const ly = h - 6;
    ctx.fillStyle = 'rgba(255,145,0,0.7)'; ctx.fillRect(pad.left, ly - 5, 10, 4);
    ctx.fillStyle = '#8892A4'; ctx.fillText('Burn', pad.left + 14, ly);

    ctx.fillStyle = 'rgba(74,158,255,0.25)'; ctx.fillRect(pad.left + 50, ly - 5, 10, 4);
    ctx.fillStyle = '#8892A4'; ctx.fillText('Cooldown', pad.left + 64, ly);

    ctx.fillStyle = 'rgba(255,61,90,0.15)'; ctx.fillRect(pad.left + 130, ly - 5, 10, 4);
    ctx.fillStyle = '#8892A4'; ctx.fillText('Blackout', pad.left + 144, ly);
  }, [satellites, timestamp]);

  return (
    <div className="panel">
      <div className="panel__header">Maneuver Timeline</div>
      <div className="panel__body">
        <canvas ref={canvasRef} />
      </div>
    </div>
  );
}
