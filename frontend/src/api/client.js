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

export async function fetchSimStatus() {
  const res = await fetch(`${BASE}/api/sim/status`);
  if (!res.ok) throw new Error(`SimStatus failed: ${res.status}`);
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
