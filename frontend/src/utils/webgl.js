/**
 * WebGL utilities for high-performance debris cloud rendering.
 * Renders up to 10,000+ points as GL_POINTS with altitude-based coloring.
 */

const VERT_SHADER = `
  attribute vec2 a_position;
  attribute float a_altitude;
  uniform vec2 u_resolution;
  varying float v_alt;
  void main() {
    // Convert pixel coords to clip space
    vec2 clip = (a_position / u_resolution) * 2.0 - 1.0;
    clip.y = -clip.y;
    gl_Position = vec4(clip, 0.0, 1.0);
    gl_PointSize = 1.5;
    v_alt = a_altitude;
  }
`;

const FRAG_SHADER = `
  precision mediump float;
  varying float v_alt;
  void main() {
    // Altitude color: low=green, mid=cyan, high=blue
    float t = clamp((v_alt - 200.0) / 800.0, 0.0, 1.0);
    vec3 col = mix(vec3(0.0, 0.5, 0.3), vec3(0.1, 0.4, 0.7), t);
    gl_FragColor = vec4(col, 0.45);
  }
`;

function createShader(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    console.error('Shader compile error:', gl.getShaderInfoLog(shader));
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}

function createProgram(gl, vertSrc, fragSrc) {
  const vert = createShader(gl, gl.VERTEX_SHADER, vertSrc);
  const frag = createShader(gl, gl.FRAGMENT_SHADER, fragSrc);
  const program = gl.createProgram();
  gl.attachShader(program, vert);
  gl.attachShader(program, frag);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    console.error('Program link error:', gl.getProgramInfoLog(program));
    return null;
  }
  return program;
}

/**
 * Initialize WebGL debris renderer on a canvas element.
 * Returns an object with `render(debrisCloud, width, height)` method.
 */
export function initDebrisRenderer(canvas) {
  const gl = canvas.getContext('webgl', { alpha: true, premultipliedAlpha: false });
  if (!gl) {
    console.warn('WebGL not available, falling back to Canvas2D');
    return null;
  }

  const program = createProgram(gl, VERT_SHADER, FRAG_SHADER);
  const a_position = gl.getAttribLocation(program, 'a_position');
  const a_altitude = gl.getAttribLocation(program, 'a_altitude');
  const u_resolution = gl.getUniformLocation(program, 'u_resolution');

  const posBuffer = gl.createBuffer();
  const altBuffer = gl.createBuffer();

  // Pre-allocate typed arrays for 10k points
  let posArray = new Float32Array(20000);   // 10k * 2 (x, y)
  let altArray = new Float32Array(10000);   // 10k * 1

  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

  return {
    render(debrisCloud, width, height) {
      const dpr = window.devicePixelRatio || 1;
      const w = width * dpr;
      const h = height * dpr;

      canvas.width = w;
      canvas.height = h;
      gl.viewport(0, 0, w, h);

      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      if (!debrisCloud || debrisCloud.length === 0) return;

      const count = debrisCloud.length;

      // Grow buffers if needed
      if (count * 2 > posArray.length) {
        posArray = new Float32Array(count * 2);
        altArray = new Float32Array(count);
      }

      // Fill position and altitude arrays
      for (let i = 0; i < count; i++) {
        const item = debrisCloud[i];
        // item = [ID, lat, lon, alt]
        const lat = item[1];
        const lon = item[2];
        const alt = item[3];

        const px = ((lon + 180) / 360) * w;
        const py = ((90 - lat) / 180) * h;

        posArray[i * 2] = px;
        posArray[i * 2 + 1] = py;
        altArray[i] = alt;
      }

      gl.useProgram(program);
      gl.uniform2f(u_resolution, w, h);

      // Upload positions
      gl.bindBuffer(gl.ARRAY_BUFFER, posBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, posArray.subarray(0, count * 2), gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(a_position);
      gl.vertexAttribPointer(a_position, 2, gl.FLOAT, false, 0, 0);

      // Upload altitudes
      gl.bindBuffer(gl.ARRAY_BUFFER, altBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, altArray.subarray(0, count), gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(a_altitude);
      gl.vertexAttribPointer(a_altitude, 1, gl.FLOAT, false, 0, 0);

      gl.drawArrays(gl.POINTS, 0, count);
    },

    destroy() {
      gl.deleteBuffer(posBuffer);
      gl.deleteBuffer(altBuffer);
      gl.deleteProgram(program);
    }
  };
}
