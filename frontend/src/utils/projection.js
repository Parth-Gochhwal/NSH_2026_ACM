/**
 * Mercator / Equirectangular Projection Utilities
 */

/**
 * Convert lat/lon to pixel coordinates on a Mercator-ish map.
 * Uses Equirectangular (Plate Carrée) for simplicity and minimal distortion.
 */
export function latLonToPixel(lat, lon, width, height) {
  const x = ((lon + 180) / 360) * width;
  const y = ((90 - lat) / 180) * height;
  return [x, y];
}

/**
 * Convert pixel coordinates back to lat/lon.
 */
export function pixelToLatLon(px, py, width, height) {
  const lon = (px / width) * 360 - 180;
  const lat = 90 - (py / height) * 180;
  return [lat, lon];
}

/**
 * Convert lat/lon to WebGL NDC (-1 to 1) for the debris shader.
 */
export function latLonToNDC(lat, lon) {
  const x = (lon / 180);     // -1 to 1
  const y = (lat / 90);      // -1 to 1
  return [x, y];
}
