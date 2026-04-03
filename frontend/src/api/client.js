/**
 * AETHER API Client
 * Fetch wrapper for all backend endpoints.
 */

const BASE = '';  // Vite proxy handles /api → backend

export async function fetchSnapshot() {
  const res = await fetch(`${BASE}/api/visualization/snapshot`);
  if (!res.ok) throw new Error(`Snapshot failed: ${res.status}`);
  return res.json();
}

export async function fetchSnapshot3D() {
  const res = await fetch(`${BASE}/api/visualization/snapshot3d`);
  if (!res.ok) throw new Error(`Snapshot3D failed: ${res.status}`);
  return res.json();
}

export async function fetchSimStatus() {
  const res = await fetch(`${BASE}/api/sim/status`);
  if (!res.ok) throw new Error(`SimStatus failed: ${res.status}`);
  return res.json();
}

export async function fetchDashboardMetrics() {
  const res = await fetch(`${BASE}/api/dashboard/metrics`);
  if (!res.ok) throw new Error(`Metrics failed: ${res.status}`);
  return res.json();
}

export async function fetchConjunctions() {
  const res = await fetch(`${BASE}/api/dashboard/conjunctions`);
  if (!res.ok) throw new Error(`Conjunctions failed: ${res.status}`);
  return res.json();
}

export async function fetchManeuvers() {
  const res = await fetch(`${BASE}/api/dashboard/maneuvers`);
  if (!res.ok) throw new Error(`Maneuvers failed: ${res.status}`);
  return res.json();
}

export async function fetchDecisions() {
  const res = await fetch(`${BASE}/api/dashboard/decisions`);
  if (!res.ok) throw new Error(`Decisions failed: ${res.status}`);
  return res.json();
}

export async function postSimulateStep(stepSeconds = 60) {
  const res = await fetch(`${BASE}/api/simulate/step`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ step_seconds: stepSeconds }),
  });
  if (!res.ok) throw new Error(`Step failed: ${res.status}`);
  return res.json();
}
