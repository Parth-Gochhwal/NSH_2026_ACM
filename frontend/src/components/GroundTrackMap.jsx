/**
 * GroundTrackMap — 60 FPS Ground Track Map
 *
 * Architecture:
 *   Static Canvas (offscreen): Coastlines, grid, ground stations — redrawn only on resize.
 *   Dynamic Canvas (visible):  requestAnimationFrame loop extrapolating 10k debris + 50 sats.
 *
 * Dead Reckoning:  pos_now = last_pos + velocity × elapsed
 * Packet Smoothing: ease-out cubic blend over 300ms when new data arrives.
 */

import React, { useRef, useEffect, useCallback } from 'react';
import { COASTLINES, GROUND_STATIONS } from '../utils/worldData';
import { latLonToPixel } from '../utils/projection';
import { extrapolateDebrisBatch, extrapolate, smoothCorrection } from '../utils/interpolation';

// ── Solar terminator ──
function getTerminatorPoints(timestamp, width, height) {
  const d = new Date(timestamp);
  const dayOfYear = Math.floor((d - new Date(d.getFullYear(), 0, 0)) / 86400000);
  const declination = -23.45 * Math.cos((360 / 365) * (dayOfYear + 10) * (Math.PI / 180));
  const hourAngle = ((d.getUTCHours() + d.getUTCMinutes() / 60) / 24) * 360 - 180;
  const points = [];
  for (let lon = -180; lon <= 180; lon += 2) {
    const latT = Math.atan(
      -Math.cos((lon - hourAngle) * Math.PI / 180) / Math.tan(declination * Math.PI / 180)
    ) * 180 / Math.PI;
    points.push(latLonToPixel(latT, lon, width, height));
  }
  return points;
}

// ── Draw static layer onto an offscreen canvas ──
function drawStaticLayer(ctx, w, h, timestamp) {
  ctx.fillStyle = '#0B0E14';
  ctx.fillRect(0, 0, w, h);

  // Grid
  ctx.strokeStyle = 'rgba(42, 49, 66, 0.4)';
  ctx.lineWidth = 0.5;
  for (let lat = -60; lat <= 60; lat += 30) {
    const [, y] = latLonToPixel(lat, 0, w, h);
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }
  for (let lon = -150; lon <= 150; lon += 30) {
    const [x] = latLonToPixel(0, lon, w, h);
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
  }

  // Coastlines
  ctx.strokeStyle = 'rgba(42, 69, 98, 0.6)';
  ctx.lineWidth = 1;
  for (const coast of COASTLINES) {
    ctx.beginPath();
    for (let i = 0; i < coast.length; i++) {
      const [x, y] = latLonToPixel(coast[i][1], coast[i][0], w, h);
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.fillStyle = 'rgba(26, 38, 52, 0.35)';
    ctx.fill();
  }

  // Terminator
  if (timestamp) {
    const tp = getTerminatorPoints(timestamp, w, h);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    for (const [tx, ty] of tp) ctx.lineTo(tx, ty);
    ctx.lineTo(w, 0);
    ctx.closePath();
    ctx.fillStyle = 'rgba(0, 0, 0, 0.25)';
    ctx.fill();
    ctx.beginPath();
    for (let i = 0; i < tp.length; i++) {
      i === 0 ? ctx.moveTo(tp[i][0], tp[i][1]) : ctx.lineTo(tp[i][0], tp[i][1]);
    }
    ctx.strokeStyle = 'rgba(255, 215, 64, 0.3)';
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  // Ground stations
  for (const [lat, lon, label] of GROUND_STATIONS) {
    const [gx, gy] = latLonToPixel(lat, lon, w, h);
    ctx.save();
    ctx.translate(gx, gy);
    ctx.rotate(Math.PI / 4);
    ctx.fillStyle = 'rgba(180, 122, 255, 0.8)';
    ctx.fillRect(-3, -3, 6, 6);
    ctx.restore();
    ctx.fillStyle = 'rgba(180, 122, 255, 0.6)';
    ctx.font = '9px "JetBrains Mono"';
    ctx.fillText(label, gx + 6, gy - 4);
  }
}

// ── Smoothing constants ──
const CORRECTION_DURATION_MS = 300; // packet smoothing window

export default function GroundTrackMap({ data, selectedId, onSelect, interpRef }) {
  const containerRef = useRef(null);
  const canvasRef = useRef(null);
  const staticCanvasRef = useRef(null);  // offscreen
  const rafIdRef = useRef(null);
  const sizeRef = useRef({ w: 0, h: 0 });

  // ── Rebuild static layer on resize or data change ──
  const rebuildStatic = useCallback(() => {
    if (!containerRef.current) return;
    const w = containerRef.current.clientWidth;
    const h = containerRef.current.clientHeight;
    sizeRef.current = { w, h };
    const dpr = window.devicePixelRatio || 1;

    if (!staticCanvasRef.current) {
      staticCanvasRef.current = document.createElement('canvas');
    }
    const sc = staticCanvasRef.current;
    sc.width = w * dpr;
    sc.height = h * dpr;
    const ctx = sc.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawStaticLayer(ctx, w, h, data?.timestamp);
  }, [data?.timestamp]);

  useEffect(() => {
    rebuildStatic();
    const onResize = () => rebuildStatic();
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, [rebuildStatic]);

  // ── 60 FPS animation loop ──
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const frame = () => {
      const { w, h } = sizeRef.current;
      if (w === 0 || h === 0) {
        rafIdRef.current = requestAnimationFrame(frame);
        return;
      }

      const dpr = window.devicePixelRatio || 1;
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      canvas.style.width = w + 'px';
      canvas.style.height = h + 'px';
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // ── Blit static layer ──
      if (staticCanvasRef.current) {
        ctx.drawImage(staticCanvasRef.current, 0, 0, w, h);
      }

      const interp = interpRef?.current;
      const now = performance.now();

      if (interp && interp.updateTime > 0) {
        const elapsed = (now - interp.updateTime) / 1000;
        const correctionAge = now - interp.correctionStart;

        // ── Debris cloud (batch extrapolation) ──
        const debris = interp.debris;
        if (debris.count > 0) {
          extrapolateDebrisBatch(debris, elapsed);

          // Batch draw by altitude band (3 fillStyle changes for 10k objects)
          const lowAlt = [];
          const midAlt = [];
          const hiAlt = [];

          for (let i = 0; i < debris.count; i++) {
            const lat = debris.interpLat[i];
            const lon = debris.interpLon[i];
            const alt = debris.alt[i];
            const px = ((lon + 180) / 360) * w;
            const py = ((90 - lat) / 180) * h;

            if (alt < 400) lowAlt.push(px, py);
            else if (alt < 600) midAlt.push(px, py);
            else hiAlt.push(px, py);
          }

          // Low altitude — teal
          ctx.fillStyle = 'rgba(0, 160, 120, 0.45)';
          ctx.beginPath();
          for (let i = 0; i < lowAlt.length; i += 2) {
            ctx.rect(lowAlt[i], lowAlt[i + 1], 1.5, 1.5);
          }
          ctx.fill();

          // Mid altitude — cyan
          ctx.fillStyle = 'rgba(20, 120, 160, 0.45)';
          ctx.beginPath();
          for (let i = 0; i < midAlt.length; i += 2) {
            ctx.rect(midAlt[i], midAlt[i + 1], 1.5, 1.5);
          }
          ctx.fill();

          // High altitude — blue
          ctx.fillStyle = 'rgba(30, 80, 180, 0.5)';
          ctx.beginPath();
          for (let i = 0; i < hiAlt.length; i += 2) {
            ctx.rect(hiAlt[i], hiAlt[i + 1], 1.5, 1.5);
          }
          ctx.fill();
        }

        // ── Satellites (extrapolated with packet smoothing) ──
        const satEntries = Object.values(interp.satellites);
        const trails = data?.trails || {};

        for (const sat of satEntries) {
          // Dead reckoning
          const [drLat, drLon] = extrapolate(sat.lat, sat.lon, sat.vLat, sat.vLon, elapsed);
          // Packet smoothing (only matters in first 300ms after update)
          const smoothLat = smoothCorrection(drLat, sat.lat + sat.vLat * elapsed, correctionAge, CORRECTION_DURATION_MS);
          const smoothLon = smoothCorrection(drLon, sat.lon + sat.vLon * elapsed, correctionAge, CORRECTION_DURATION_MS);

          const [sx, sy] = latLonToPixel(smoothLat, smoothLon, w, h);
          const isSelected = sat.id === selectedId;

          // Trail
          const trail = trails[sat.id];
          if (trail && trail.length > 1) {
            ctx.beginPath();
            ctx.strokeStyle = isSelected ? 'rgba(0, 212, 255, 0.6)' : 'rgba(0, 212, 255, 0.15)';
            ctx.lineWidth = isSelected ? 1.5 : 0.8;
            for (let i = 0; i < trail.length; i++) {
              const [tx, ty] = latLonToPixel(trail[i].lat, trail[i].lon, w, h);
              i === 0 ? ctx.moveTo(tx, ty) : ctx.lineTo(tx, ty);
            }
            // Connect trail to current interpolated position
            ctx.lineTo(sx, sy);
            ctx.stroke();
          }

          // Selection ring
          if (isSelected) {
            ctx.beginPath();
            ctx.arc(sx, sy, 12, 0, Math.PI * 2);
            ctx.strokeStyle = 'rgba(0, 212, 255, 0.5)';
            ctx.lineWidth = 1;
            ctx.stroke();
            ctx.beginPath();
            ctx.arc(sx, sy, 6, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(0, 212, 255, 0.3)';
            ctx.fill();
          }

          // Core dot
          const statusColor =
            sat.status === 'NOMINAL' ? '#00E676' :
            sat.status === 'WARNING' ? '#FFD740' :
            sat.status === 'CRITICAL' ? '#FF3D5A' : '#FF9100';

          ctx.beginPath();
          ctx.arc(sx, sy, isSelected ? 4 : 3, 0, Math.PI * 2);
          ctx.fillStyle = statusColor;
          ctx.fill();

          // Label
          if (isSelected) {
            ctx.fillStyle = '#E8ECF4';
            ctx.font = '10px "JetBrains Mono"';
            ctx.fillText(sat.id, sx + 8, sy - 8);
            ctx.fillStyle = '#8892A4';
            ctx.font = '9px "JetBrains Mono"';
            ctx.fillText(
              `${smoothLat.toFixed(2)}°, ${smoothLon.toFixed(2)}° · ${sat.fuel_kg.toFixed(1)}kg`,
              sx + 8, sy + 4,
            );
          }
        }
      }

      rafIdRef.current = requestAnimationFrame(frame);
    };

    rafIdRef.current = requestAnimationFrame(frame);
    return () => {
      if (rafIdRef.current) cancelAnimationFrame(rafIdRef.current);
    };
  }, [data, selectedId, interpRef]);

  // ── Click-to-select ──
  const handleClick = useCallback((e) => {
    const interp = interpRef?.current;
    if (!interp || !containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const { w, h } = sizeRef.current;
    const elapsed = (performance.now() - interp.updateTime) / 1000;

    let closest = null;
    let minDist = 20;
    for (const sat of Object.values(interp.satellites)) {
      const [drLat, drLon] = extrapolate(sat.lat, sat.lon, sat.vLat, sat.vLon, elapsed);
      const [sx, sy] = latLonToPixel(drLat, drLon, w, h);
      const dist = Math.hypot(mx - sx, my - sy);
      if (dist < minDist) {
        minDist = dist;
        closest = sat.id;
      }
    }
    if (closest) onSelect(closest);
  }, [interpRef, onSelect]);

  return (
    <div className="main-area" ref={containerRef} onClick={handleClick}>
      <canvas ref={canvasRef} />
      <div className="map-overlay">
        <div className="map-legend">
          <span className="map-legend__item">
            <span className="map-legend__dot" style={{ background: '#00E676' }} /> Satellite
          </span>
          <span className="map-legend__item">
            <span className="map-legend__dot" style={{ background: 'rgba(20,120,160,0.6)' }} /> Debris
          </span>
          <span className="map-legend__item">
            <span className="map-legend__dot" style={{ background: '#B47AFF', transform: 'rotate(45deg)' }} /> Ground Station
          </span>
        </div>
      </div>
    </div>
  );
}
