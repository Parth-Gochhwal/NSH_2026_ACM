/**
 * Interpolation utilities for dead reckoning and packet smoothing.
 *
 * Dead Reckoning: pos_now = last_pos + velocity × elapsed
 * Packet Smoothing: lerp from extrapolated → ground truth over ~300ms
 */

/** Linear interpolation */
export function lerp(a, b, t) {
  return a + (b - a) * t;
}

/** Smooth easing curve (ease-out cubic) */
export function easeOut(t) {
  return 1 - Math.pow(1 - t, 3);
}

/**
 * Compute velocity from two consecutive positions.
 * Returns [vLat, vLon] in degrees per second.
 */
export function computeVelocity(prevLat, prevLon, currLat, currLon, dtSeconds) {
  if (dtSeconds <= 0) return [0, 0];
  return [
    (currLat - prevLat) / dtSeconds,
    (currLon - prevLon) / dtSeconds,
  ];
}

/**
 * Extrapolate a position using dead reckoning.
 * @param {number} lat - Last known latitude
 * @param {number} lon - Last known longitude
 * @param {number} vLat - Latitude velocity (deg/s)
 * @param {number} vLon - Longitude velocity (deg/s)
 * @param {number} elapsed - Time since last update (seconds)
 * @returns {[number, number]} [extrapolatedLat, extrapolatedLon]
 */
export function extrapolate(lat, lon, vLat, vLon, elapsed) {
  return [
    lat + vLat * elapsed,
    lon + vLon * elapsed,
  ];
}

/**
 * Smooth correction: blend extrapolated position toward ground truth.
 * @param {number} extrapolated - Dead-reckoned position
 * @param {number} groundTruth - Actual server position
 * @param {number} correctionAge - Time since correction started (ms)
 * @param {number} correctionDuration - Duration of smoothing blend (ms)
 * @returns {number} Smoothly corrected position
 */
export function smoothCorrection(extrapolated, groundTruth, correctionAge, correctionDuration = 300) {
  if (correctionAge >= correctionDuration) return groundTruth;
  const t = easeOut(correctionAge / correctionDuration);
  return lerp(extrapolated, groundTruth, t);
}

/**
 * Batch-create typed arrays for debris interpolation state.
 * @param {number} capacity - Maximum number of debris objects
 */
export function createDebrisState(capacity) {
  return {
    count: 0,
    lat:  new Float32Array(capacity),
    lon:  new Float32Array(capacity),
    alt:  new Float32Array(capacity),
    vLat: new Float32Array(capacity),
    vLon: new Float32Array(capacity),
    // Scratch buffer for interpolated positions (avoids allocation in rAF)
    interpLat: new Float32Array(capacity),
    interpLon: new Float32Array(capacity),
  };
}

/**
 * Update debris state from a new snapshot, computing velocities.
 * @param {object} state - Debris state object from createDebrisState()
 * @param {Array} debrisCloud - Raw snapshot [ [id, lat, lon, alt], ... ]
 * @param {number} dtSeconds - Time between this and previous snapshot
 */
export function updateDebrisState(state, debrisCloud, dtSeconds) {
  const count = debrisCloud.length;
  const prevCount = state.count;
  const hasPrev = prevCount === count && dtSeconds > 0;

  for (let i = 0; i < count; i++) {
    const newLat = debrisCloud[i][1];
    const newLon = debrisCloud[i][2];
    const newAlt = debrisCloud[i][3];

    if (hasPrev) {
      state.vLat[i] = (newLat - state.lat[i]) / dtSeconds;
      state.vLon[i] = (newLon - state.lon[i]) / dtSeconds;
    } else {
      state.vLat[i] = 0;
      state.vLon[i] = 0;
    }

    state.lat[i] = newLat;
    state.lon[i] = newLon;
    state.alt[i] = newAlt;
  }

  state.count = count;
}

/**
 * Batch-extrapolate all debris positions into scratch buffers.
 * Runs in ~0.5ms for 10k objects.
 * @param {object} state - Debris state
 * @param {number} elapsed - Seconds since last update
 */
export function extrapolateDebrisBatch(state, elapsed) {
  const n = state.count;
  for (let i = 0; i < n; i++) {
    state.interpLat[i] = state.lat[i] + state.vLat[i] * elapsed;
    state.interpLon[i] = state.lon[i] + state.vLon[i] * elapsed;
  }
}
