// WebGL renderer: four orthographic views of the inflated fsaverage5 cortex,
// each vertex tinted red/blue by predicted activity above a threshold.

const VIEWS = [
  { hemi: "left", eye: [-1, 0, 0] }, // left, outer (lateral)
  { hemi: "left", eye: [1, 0, 0] }, // left, inner (medial)
  { hemi: "right", eye: [-1, 0, 0] }, // right, inner (medial)
  { hemi: "right", eye: [1, 0, 0] }, // right, outer (lateral)
];
const UP = [0, 0, 1];
const HALF_EXTENT = { width: 112, height: 78 }; // mm, inflated fsaverage5
const CAMERA_DISTANCE = 400;
const NEAR = 1;
const FAR = 1000;
const AMBIENT = 0.5;
const MIN_TINT = 0.35; // colour mix at the threshold; 1.0 at the display max
const MAX_PIXEL_RATIO = 2;

const VERTEX_SHADER = `
attribute vec3 aPos;
attribute vec3 aNormal;
attribute vec3 aColor;
uniform mat4 uViewProj;
uniform vec3 uEye;
varying vec3 vColor;
void main() {
  gl_Position = uViewProj * vec4(aPos, 1.0);
  float facing = abs(dot(normalize(aNormal), normalize(uEye)));
  vColor = aColor * (${AMBIENT.toFixed(2)} + ${(1 - AMBIENT).toFixed(2)} * facing);
}`;

const FRAGMENT_SHADER = `
precision mediump float;
varying vec3 vColor;
void main() { gl_FragColor = vec4(vColor, 1.0); }`;

export function decodeBase64(b64) {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

export class BrainView {
  constructor(canvas, mesh) {
    const gl = canvas.getContext("webgl", { antialias: true });
    if (!gl) throw new Error("WebGL is not available in this browser.");
    this.canvas = canvas;
    this.gl = gl;
    this.program = createProgram(gl);
    this.locations = {
      pos: gl.getAttribLocation(this.program, "aPos"),
      normal: gl.getAttribLocation(this.program, "aNormal"),
      color: gl.getAttribLocation(this.program, "aColor"),
      viewProj: gl.getUniformLocation(this.program, "uViewProj"),
      eye: gl.getUniformLocation(this.program, "uEye"),
    };
    this.hemis = {};
    let offset = 0;
    for (const name of ["left", "right"]) {
      this.hemis[name] = createHemisphere(gl, mesh[name], offset);
      offset += this.hemis[name].n;
    }
    this.readTheme();
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(canvas);
    this.resize();
  }

  readTheme() {
    const style = getComputedStyle(this.canvas);
    const color = (name) => hexToRgb(style.getPropertyValue(name));
    this.theme = {
      background: color("--brain-bg"),
      gyrus: color("--cortex-gyrus"),
      sulcus: color("--cortex-sulcus"),
      pos: color("--pos"),
      neg: color("--neg"),
    };
  }

  resize() {
    const ratio = Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO);
    const width = Math.round(this.canvas.clientWidth * ratio);
    const height = Math.round(this.canvas.clientHeight * ratio);
    if (width && height && (width !== this.canvas.width || height !== this.canvas.height)) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    if (this.values) this.draw(this.values, this.threshold);
  }

  // values: one number per vertex, scaled so 1 = the reel's display maximum.
  draw(values, threshold) {
    this.values = values;
    this.threshold = threshold;
    for (const hemi of Object.values(this.hemis)) this.paint(hemi, values, threshold);
    this.render();
  }

  paint(hemi, values, threshold) {
    const { colors, sulc, n, offset } = hemi;
    const { gyrus, sulcus, pos, neg } = this.theme;
    const span = Math.max(1 - threshold, 1e-6);
    for (let i = 0; i < n; i += 1) {
      const base = sulc[i] > 0 ? sulcus : gyrus;
      const value = values[offset + i];
      const magnitude = Math.abs(value);
      let [r, g, b] = base;
      if (magnitude > 0 && magnitude >= threshold) {
        const k = MIN_TINT + (1 - MIN_TINT) * Math.min((magnitude - threshold) / span, 1);
        const pole = value > 0 ? pos : neg;
        r += (pole[0] - r) * k;
        g += (pole[1] - g) * k;
        b += (pole[2] - b) * k;
      }
      colors[i * 3] = r;
      colors[i * 3 + 1] = g;
      colors[i * 3 + 2] = b;
    }
    const { gl } = this;
    gl.bindBuffer(gl.ARRAY_BUFFER, hemi.buffers.color);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, colors);
  }

  render() {
    const { gl, canvas, locations } = this;
    const viewWidth = canvas.width / VIEWS.length;
    gl.useProgram(this.program);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.SCISSOR_TEST);
    gl.clearColor(...this.theme.background, 1);
    VIEWS.forEach((view, index) => {
      const x = Math.round(index * viewWidth);
      const width = Math.round((index + 1) * viewWidth) - x;
      gl.viewport(x, 0, width, canvas.height);
      gl.scissor(x, 0, width, canvas.height);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      const eye = view.eye.map((c) => c * CAMERA_DISTANCE);
      gl.uniformMatrix4fv(locations.viewProj, false, viewProjection(eye, width / canvas.height));
      gl.uniform3fv(locations.eye, eye);
      const hemi = this.hemis[view.hemi];
      bindAttribute(gl, hemi.buffers.pos, locations.pos);
      bindAttribute(gl, hemi.buffers.normal, locations.normal);
      bindAttribute(gl, hemi.buffers.color, locations.color);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, hemi.buffers.index);
      gl.drawElements(gl.TRIANGLES, hemi.indexCount, gl.UNSIGNED_SHORT, 0);
    });
    gl.disable(gl.SCISSOR_TEST);
  }

  destroy() {
    this.observer.disconnect();
    this.gl.getExtension("WEBGL_lose_context")?.loseContext();
  }
}

function createHemisphere(gl, data, offset) {
  const coords = new Float32Array(decodeBase64(data.coords).buffer);
  const faces = new Uint32Array(decodeBase64(data.faces).buffer);
  const sulc = new Float32Array(decodeBase64(data.sulc).buffer);
  const n = coords.length / 3;
  const colors = new Float32Array(n * 3);
  return {
    n,
    offset,
    sulc,
    colors,
    indexCount: faces.length,
    buffers: {
      pos: makeBuffer(gl, gl.ARRAY_BUFFER, coords, gl.STATIC_DRAW),
      normal: makeBuffer(gl, gl.ARRAY_BUFFER, computeNormals(coords, faces), gl.STATIC_DRAW),
      color: makeBuffer(gl, gl.ARRAY_BUFFER, colors, gl.DYNAMIC_DRAW),
      index: makeBuffer(gl, gl.ELEMENT_ARRAY_BUFFER, Uint16Array.from(faces), gl.STATIC_DRAW),
    },
  };
}

function computeNormals(coords, faces) {
  const normals = new Float32Array(coords.length);
  for (let f = 0; f < faces.length; f += 3) {
    const [a, b, c] = [faces[f] * 3, faces[f + 1] * 3, faces[f + 2] * 3];
    const e1 = [coords[b] - coords[a], coords[b + 1] - coords[a + 1], coords[b + 2] - coords[a + 2]];
    const e2 = [coords[c] - coords[a], coords[c + 1] - coords[a + 1], coords[c + 2] - coords[a + 2]];
    const n = cross(e1, e2);
    for (const v of [a, b, c]) {
      normals[v] += n[0];
      normals[v + 1] += n[1];
      normals[v + 2] += n[2];
    }
  }
  for (let i = 0; i < normals.length; i += 3) {
    const length = Math.hypot(normals[i], normals[i + 1], normals[i + 2]) || 1;
    normals[i] /= length;
    normals[i + 1] /= length;
    normals[i + 2] /= length;
  }
  return normals;
}

function viewProjection(eye, aspect) {
  let halfWidth = HALF_EXTENT.height * aspect;
  let halfHeight = HALF_EXTENT.height;
  if (halfWidth < HALF_EXTENT.width) {
    halfWidth = HALF_EXTENT.width;
    halfHeight = halfWidth / aspect;
  }
  const projection = ortho(-halfWidth, halfWidth, -halfHeight, halfHeight, NEAR, FAR);
  return multiply(projection, lookAt(eye, [0, 0, 0], UP));
}

function lookAt(eye, center, up) {
  const f = normalize(center.map((c, i) => c - eye[i]));
  const s = normalize(cross(f, up));
  const u = cross(s, f);
  return new Float32Array([
    s[0], u[0], -f[0], 0,
    s[1], u[1], -f[1], 0,
    s[2], u[2], -f[2], 0,
    -dot(s, eye), -dot(u, eye), dot(f, eye), 1,
  ]);
}

function ortho(left, right, bottom, top, near, far) {
  return new Float32Array([
    2 / (right - left), 0, 0, 0,
    0, 2 / (top - bottom), 0, 0,
    0, 0, -2 / (far - near), 0,
    -(right + left) / (right - left), -(top + bottom) / (top - bottom), -(far + near) / (far - near), 1,
  ]);
}

function multiply(a, b) {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col += 1) {
    for (let row = 0; row < 4; row += 1) {
      let sum = 0;
      for (let k = 0; k < 4; k += 1) sum += a[k * 4 + row] * b[col * 4 + k];
      out[col * 4 + row] = sum;
    }
  }
  return out;
}

const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const normalize = (v) => {
  const length = Math.hypot(...v) || 1;
  return v.map((c) => c / length);
};

function hexToRgb(value) {
  const hex = value.trim().replace("#", "");
  return [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
}

function makeBuffer(gl, target, data, usage) {
  const buffer = gl.createBuffer();
  gl.bindBuffer(target, buffer);
  gl.bufferData(target, data, usage);
  return buffer;
}

function bindAttribute(gl, buffer, location) {
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.enableVertexAttribArray(location);
  gl.vertexAttribPointer(location, 3, gl.FLOAT, false, 0, 0);
}

function createProgram(gl) {
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX_SHADER], [gl.FRAGMENT_SHADER, FRAGMENT_SHADER]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      throw new Error(`Shader failed to compile: ${gl.getShaderInfoLog(shader)}`);
    }
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(`Shader program failed to link: ${gl.getProgramInfoLog(program)}`);
  }
  return program;
}
