// WebGL2 renderer for the photo carried through the warp mesh: the warped photograph (style 3), or
// the person cut out onto paper (style 4, what the AI painter gets). The drawing is drawing.js.

const VS_MESH = `#version 300 es
in vec2 aPos; in vec2 aUV; uniform vec2 uOut; out vec2 vUV;
void main(){ vUV = aUV; vec2 p = aPos / uOut * 2.0 - 1.0; gl_Position = vec4(p.x, -p.y, 0.0, 1.0); }`;

const FS_COMPOSE = `#version 300 es
precision highp float;
uniform sampler2D uSrc; uniform sampler2D uMask; uniform int uStyle; uniform vec3 uPaper;
in vec2 vUV; out vec4 o;
float hash(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float vnoise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
void main(){
  // Fade out over the last few percent of the photo, so a frame that reaches past the photo's
  // edge shows paper instead of a hard cut.
  float edgeD = min(min(vUV.x, 1.0 - vUV.x), min(vUV.y, 1.0 - vUV.y));
  float inside = smoothstep(0.0, 0.045, edgeD + 0.012 * (vnoise(gl_FragCoord.xy * 0.05) - 0.5));
  vec3 src = texture(uSrc, vUV).rgb;
  if (uStyle == 4) {                      // the warped person cut out onto plain paper
    o = vec4(mix(uPaper, src, smoothstep(0.3, 0.7, texture(uMask, vUV).r) * inside), 1.0); return;
  }
  float grain = vnoise(gl_FragCoord.xy * 0.9) * 0.5 + vnoise(gl_FragCoord.xy * 0.23) * 0.5;
  o = vec4(mix(uPaper * (0.94 + 0.06 * grain), src, inside), 1.0);   // the warped photograph, as in the lab studies
}`;

export class Renderer {
  constructor(canvas) {
    const gl = canvas.getContext('webgl2', { antialias: true, premultipliedAlpha: false, preserveDrawingBuffer: true });
    if (!gl) throw new Error('WebGL2 is not available');
    this.gl = gl;
    this.canvas = canvas;
    this.pC = this.program(VS_MESH, FS_COMPOSE);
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

  bind(prog, unit, name, tex) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.uniform1i(prog.u(name), unit);
  }

  // photo: canvas; mask: Uint8Array (w*h, 0..255, row 0 = top).
  setSource(photo, mask) {
    const gl = this.gl;
    for (const t of [this.tSrc, this.tMask]) if (t) gl.deleteTexture(t);
    this.tSrc = this.texture(photo.width, photo.height, photo);
    this.tMask = this.texture(photo.width, photo.height, mask, 'r8');
  }

  // mesh from buildWarp(); style 3 photo, 4 cut-out; paper as [r, g, b] 0..1.
  draw(mesh, style, paper) {
    const gl = this.gl, { outW, outH } = mesh, p = this.pC;
    this.size(outW, outH);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, outW, outH);
    gl.useProgram(p);
    this.bind(p, 0, 'uSrc', this.tSrc); this.bind(p, 1, 'uMask', this.tMask);
    gl.uniform1i(p.u('uStyle'), style);
    gl.uniform3fv(p.u('uPaper'), paper);
    gl.uniform2f(p.u('uOut'), outW, outH);
    gl.clearColor(paper[0], paper[1], paper[2], 1); gl.clear(gl.COLOR_BUFFER_BIT);
    this.mesh(p, mesh);
  }

  size(w, h) {
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
  }

  // Texture-maps the warp grid with program p, into whatever framebuffer is bound.
  mesh(p, mesh) {
    const gl = this.gl;
    const aPos = gl.getAttribLocation(p, 'aPos'), aUV = gl.getAttribLocation(p, 'aUV');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshPos); gl.bufferData(gl.ARRAY_BUFFER, mesh.pos, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(aPos); gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshUV); gl.bufferData(gl.ARRAY_BUFFER, mesh.uv, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(aUV); gl.vertexAttribPointer(aUV, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.meshIdx); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.idx, gl.DYNAMIC_DRAW);
    gl.drawElements(gl.TRIANGLES, mesh.idx.length, gl.UNSIGNED_SHORT, 0);
    gl.disableVertexAttribArray(aPos); gl.disableVertexAttribArray(aUV);
  }
}
