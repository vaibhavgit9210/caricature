// WebGL2 renderer. Stylisation happens once per photo, in the photo's own space:
//   pass A  Kuwahara filter (flat, painterly colour)            -> texK (rgb + person mask)
//   pass B  XDoG ink lines (Winnemoller 2012) + silhouette stroke -> texL
// Every slider change is then one pass: the warp mesh texture-maps those layers into
// the portrait and composites them in the chosen style.

// Source-space passes write row 0 = image top, so their output textures line up
// with the uploaded photo (which is not flipped on upload).
const VS_QUAD_SRC = `#version 300 es
in vec2 aPos; out vec2 vUV;
void main(){ vUV = aPos * 0.5 + 0.5; gl_Position = vec4(aPos, 0.0, 1.0); }`;

const FS_KUWAHARA = `#version 300 es
precision highp float;
uniform sampler2D uSrc; uniform sampler2D uMask; uniform vec2 uPx; uniform int uR;
in vec2 vUV; out vec4 o;
void main(){
  vec3 m[4]; vec3 s[4];
  for (int k = 0; k < 4; k++) { m[k] = vec3(0.0); s[k] = vec3(0.0); }
  for (int j = 0; j <= 7; j++) { if (j > uR) break;
    for (int i = 0; i <= 7; i++) { if (i > uR) break;
      vec3 c0 = texture(uSrc, vUV + vec2(-i, -j) * uPx).rgb;
      vec3 c1 = texture(uSrc, vUV + vec2( i, -j) * uPx).rgb;
      vec3 c2 = texture(uSrc, vUV + vec2(-i,  j) * uPx).rgb;
      vec3 c3 = texture(uSrc, vUV + vec2( i,  j) * uPx).rgb;
      m[0] += c0; s[0] += c0 * c0; m[1] += c1; s[1] += c1 * c1;
      m[2] += c2; s[2] += c2 * c2; m[3] += c3; s[3] += c3 * c3;
    }
  }
  float n = float((uR + 1) * (uR + 1));
  float best = 1e9; vec3 col = vec3(0.0);
  for (int k = 0; k < 4; k++) {
    vec3 mu = m[k] / n; vec3 v = abs(s[k] / n - mu * mu);
    float sv = v.r + v.g + v.b;
    if (sv < best) { best = sv; col = mu; }
  }
  o = vec4(col, texture(uMask, vUV).r);
}`;

const FS_LINES = `#version 300 es
precision highp float;
uniform sampler2D uK; uniform vec2 uPx; uniform float uSigma; uniform float uMaskPx;
in vec2 vUV; out vec4 o;
float lum(vec3 c){ return dot(c, vec3(0.299, 0.587, 0.114)); }
void main(){
  // XDoG: difference of Gaussians at sigma and 1.6 sigma, soft-thresholded.
  float s1 = uSigma, s2 = 1.6 * uSigma;
  int R = int(ceil(2.5 * s2));
  float g1 = 0.0, g2 = 0.0, w1 = 0.0, w2 = 0.0;
  for (int j = -9; j <= 9; j++) { if (abs(j) > R) continue;
    for (int i = -9; i <= 9; i++) { if (abs(i) > R) continue;
      float r2 = float(i * i + j * j);
      float l = lum(texture(uK, vUV + vec2(i, j) * uPx).rgb);
      float a = exp(-r2 / (2.0 * s1 * s1)), b = exp(-r2 / (2.0 * s2 * s2));
      g1 += a * l; w1 += a; g2 += b * l; w2 += b;
    }
  }
  float d = g1 / w1 - 0.985 * g2 / w2;
  float ink = 1.0 - smoothstep(-0.012, 0.004, d);
  // Silhouette: gradient of the softened person mask.
  float mL = texture(uK, vUV - vec2(uMaskPx, 0.0) * uPx).a, mR = texture(uK, vUV + vec2(uMaskPx, 0.0) * uPx).a;
  float mU = texture(uK, vUV - vec2(0.0, uMaskPx) * uPx).a, mD = texture(uK, vUV + vec2(0.0, uMaskPx) * uPx).a;
  float edge = clamp(length(vec2(mR - mL, mD - mU)) * 1.6, 0.0, 1.0);
  o = vec4(ink, edge, 0.0, 1.0);
}`;

const VS_MESH = `#version 300 es
in vec2 aPos; in vec2 aUV; uniform vec2 uOut; out vec2 vUV;
void main(){ vUV = aUV; vec2 p = aPos / uOut * 2.0 - 1.0; gl_Position = vec4(p.x, -p.y, 0.0, 1.0); }`;

const FS_COMPOSE = `#version 300 es
precision highp float;
uniform sampler2D uSrc; uniform sampler2D uK; uniform sampler2D uL;
uniform int uStyle; uniform vec3 uPaper; uniform vec3 uBg; uniform vec3 uInk; uniform vec2 uOut;
in vec2 vUV; out vec4 o;
float hash(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float vnoise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
float lum(vec3 c){ return dot(c, vec3(0.299, 0.587, 0.114)); }
vec3 saturate(vec3 c, float s){ return mix(vec3(lum(c)), c, s); }
vec3 posterize(vec3 c, float levels, float amt){
  float l = lum(c); float q = (floor(l * levels) + 0.5) / levels;
  return mix(c, c * (q / max(l, 1e-3)), amt);
}
void main(){
  vec2 frag = gl_FragCoord.xy;
  // Fade out over the last few percent of the photo, so a frame that reaches past the
  // photo's edge shows paper instead of a hard cut.
  float edgeD = min(min(vUV.x, 1.0 - vUV.x), min(vUV.y, 1.0 - vUV.y));
  float inside = smoothstep(0.0, 0.045, edgeD + 0.012 * (vnoise(gl_FragCoord.xy * 0.05) - 0.5));
  vec3 src = texture(uSrc, vUV).rgb;
  vec4 k = texture(uK, vUV);
  vec4 l = texture(uL, vUV);
  float grain = vnoise(frag * 0.9) * 0.5 + vnoise(frag * 0.23) * 0.5;
  float blot = vnoise(frag / uOut.y * 9.0);
  vec3 paper = uPaper * (0.94 + 0.06 * grain) * (0.97 + 0.03 * blot);
  if (uStyle == 3) {                      // photo: the warped photograph, as in the lab studies
    o = vec4(mix(paper, src, inside), 1.0); return;
  }
  if (uStyle == 4) {                      // the warped person cut out onto plain paper: what the AI painter gets
    o = vec4(mix(uPaper, src, smoothstep(0.3, 0.7, k.a) * inside), 1.0); return;
  }
  float mask = k.a * inside;
  float ink = l.r * inside, sil = l.g * inside;
  vec3 col;
  if (uStyle == 2) {                      // pencil
    float L = lum(k.rgb);
    float tone = smoothstep(0.15, 0.95, L);
    float hatch1 = step(fract((frag.x + frag.y) / 7.0), 0.5 + 0.5 * tone);
    float hatch2 = step(fract((frag.x - frag.y) / 7.0), 0.75 + 0.25 * tone);
    float shade = mix(0.55, 1.0, tone) * mix(0.82, 1.0, hatch1) * mix(0.85, 1.0, hatch2);
    col = uPaper * shade;
    col = mix(col, uInk, 0.85 * ink);
  } else if (uStyle == 1) {               // pop: flat colour, bold ink, halftone background
    col = posterize(saturate(k.rgb, 1.45), 4.0, 0.9);
    col = mix(col, col * vec3(1.06, 1.0, 0.94), 0.5);
    col = mix(col, uInk, ink);
  } else {                                // ink & wash
    col = posterize(saturate(k.rgb, 1.12), 7.0, 0.55);
    col = mix(col, col * vec3(1.04, 1.0, 0.95), 0.6);
    col = mix(col, uInk, 0.9 * ink);
  }
  vec3 bg = paper;
  if (uStyle == 1) {
    vec2 cell = mod(frag, 12.0) - 6.0;
    float r = 2.2 + 2.6 * (1.0 - frag.y / uOut.y);
    bg = mix(uBg * 0.82, uBg, smoothstep(r, r + 1.0, length(cell)));
  }
  // Wash-like edge: the colour fades into the paper along a noisy threshold.
  float edgeN = vnoise(frag * 0.06) * 0.25;
  float m = smoothstep(0.32 + edgeN, 0.62 + edgeN, mask);
  if (uStyle == 1) m = smoothstep(0.45, 0.55, mask);
  vec3 outc = mix(bg, col, m);
  float stroke = uStyle == 1 ? 1.0 : 0.8;
  outc = mix(outc, uInk, stroke * smoothstep(0.25, 0.65, sil));
  if (uStyle != 1) outc *= 0.985 + 0.03 * grain;
  o = vec4(outc, 1.0);
}`;

export class Renderer {
  constructor(canvas) {
    const gl = canvas.getContext('webgl2', { antialias: true, premultipliedAlpha: false, preserveDrawingBuffer: true });
    if (!gl) throw new Error('WebGL2 is not available');
    this.gl = gl;
    this.canvas = canvas;
    this.pK = this.program(VS_QUAD_SRC, FS_KUWAHARA);
    this.pL = this.program(VS_QUAD_SRC, FS_LINES);
    this.pC = this.program(VS_MESH, FS_COMPOSE);
    this.quad = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    this.meshPos = gl.createBuffer(); this.meshUV = gl.createBuffer(); this.meshIdx = gl.createBuffer();
  }

  program(vs, fs) {
    const gl = this.gl;
    const sh = (type, src) => {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const p = gl.createProgram();
    gl.attachShader(p, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    p.u = (name) => gl.getUniformLocation(p, name);
    return p;
  }

  texture(w, h, data, format = 'rgba') {
    const gl = this.gl, t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    if (format === 'r8') gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, w, h, 0, gl.RED, gl.UNSIGNED_BYTE, data);
    else if (data instanceof HTMLCanvasElement || data instanceof ImageBitmap) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, data);
    else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }

  passQuad(prog, target, w, h, setup) {
    const gl = this.gl;
    const fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, target, 0);
    gl.viewport(0, 0, w, h);
    gl.useProgram(prog);
    setup();
    const loc = gl.getAttribLocation(prog, 'aPos');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quad);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.disableVertexAttribArray(loc);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(fb);
  }

  bind(prog, unit, name, tex) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.uniform1i(prog.u(name), unit);
  }

  // photo: canvas; mask: Uint8Array (w*h, 0..255, row 0 = top); faceW: face width in px.
  setSource(photo, mask, faceW) {
    const gl = this.gl, w = photo.width, h = photo.height;
    for (const t of [this.tSrc, this.tMask, this.tK, this.tL]) if (t) gl.deleteTexture(t);
    this.tSrc = this.texture(w, h, photo);
    this.tMask = this.texture(w, h, mask, 'r8');
    this.tK = this.texture(w, h, null);
    this.tL = this.texture(w, h, null);
    const px = [1 / w, 1 / h];
    const R = Math.max(2, Math.min(7, Math.round(faceW / 85)));
    this.passQuad(this.pK, this.tK, w, h, () => {
      this.bind(this.pK, 0, 'uSrc', this.tSrc); this.bind(this.pK, 1, 'uMask', this.tMask);
      gl.uniform2fv(this.pK.u('uPx'), px); gl.uniform1i(this.pK.u('uR'), R);
    });
    this.passQuad(this.pL, this.tL, w, h, () => {
      this.bind(this.pL, 0, 'uK', this.tK);
      gl.uniform2fv(this.pL.u('uPx'), px);
      gl.uniform1f(this.pL.u('uSigma'), Math.max(0.8, Math.min(2.4, faceW / 330)));
      gl.uniform1f(this.pL.u('uMaskPx'), Math.max(1.5, faceW / 140));
    });
  }

  // mesh from buildWarp(); style 0 ink, 1 pop, 2 pencil, 3 photo; colours as [r, g, b] 0..1.
  draw(mesh, style, colors) {
    const gl = this.gl, { outW, outH } = mesh;
    if (this.canvas.width !== outW || this.canvas.height !== outH) { this.canvas.width = outW; this.canvas.height = outH; }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, outW, outH);
    gl.useProgram(this.pC);
    const p = this.pC;
    this.bind(p, 0, 'uSrc', this.tSrc); this.bind(p, 1, 'uK', this.tK); this.bind(p, 2, 'uL', this.tL);
    gl.uniform1i(p.u('uStyle'), style);
    gl.uniform3fv(p.u('uPaper'), colors.paper); gl.uniform3fv(p.u('uBg'), colors.bg); gl.uniform3fv(p.u('uInk'), colors.ink);
    gl.uniform2f(p.u('uOut'), outW, outH);
    const aPos = gl.getAttribLocation(p, 'aPos'), aUV = gl.getAttribLocation(p, 'aUV');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshPos); gl.bufferData(gl.ARRAY_BUFFER, mesh.pos, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(aPos); gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshUV); gl.bufferData(gl.ARRAY_BUFFER, mesh.uv, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(aUV); gl.vertexAttribPointer(aUV, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.meshIdx); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.idx, gl.DYNAMIC_DRAW);
    gl.clearColor(colors.paper[0], colors.paper[1], colors.paper[2], 1); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.drawElements(gl.TRIANGLES, mesh.idx.length, gl.UNSIGNED_SHORT, 0);
    gl.disableVertexAttribArray(aPos); gl.disableVertexAttribArray(aUV);
  }
}
