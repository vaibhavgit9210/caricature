// WebGL2 renderer. Two looks, both through the warp mesh:
//   the drawing   the photo's regions and light carried through the warp, then drawn (passes R, D)
//   the photo     the warped photograph (style 3), or the person cut out onto paper (style 4, what
//                 the AI painter gets)

const VS_QUAD_SRC = `#version 300 es
in vec2 aPos; out vec2 vUV;
void main(){ vUV = aPos * 0.5 + 0.5; gl_Position = vec4(aPos, 0.0, 1.0); }`;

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

// The drawing (drawing.js). Pass R carries the photo's regions (skin, hair, clothes) and its
// simplified light through the warp into the portrait; pass D fills them in two or three tones,
// outlines them in ink (heavier on the side away from the light) and lays a watercolour wash behind.
const FS_REGIONS = `#version 300 es
precision highp float;
uniform sampler2D uReg; uniform sampler2D uShade;
in vec2 vUV; out vec4 o;
void main(){ o = vec4(texture(uReg, vUV).rgb, texture(uShade, vUV).r); }`;

const FS_DRAW = `#version 300 es
precision highp float;
uniform sampler2D uW; uniform vec2 uOut;
uniform vec3 uPaper; uniform vec3 uInk; uniform vec3 uSplash;
uniform vec3 uSkin[3]; uniform vec3 uHair[3]; uniform vec3 uCloth[3];
uniform float uLine; uniform vec2 uLight; uniform vec3 uHead; uniform vec2 uCrown;
out vec4 o;
float hash(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float vnoise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
vec4 at(vec2 f){ return texture(uW, f / uOut); }
// Ink on the 0.5 contour of a smooth mask: distance ~ |v - 0.5| / |gradient|.
float iso(float v, vec2 g, float w){ float d = abs(v - 0.5) / max(length(g), 1e-4); return 1.0 - smoothstep(0.5 * w - 0.8, 0.5 * w + 0.8, d); }
// The photo's light, airbrushed: shadow -> base -> light over wide, soft ramps.
vec3 tone(vec3 c0, vec3 c1, vec3 c2, float s, vec4 r){
  return mix(mix(c0, c1, smoothstep(r.x, r.y, s)), c2, smoothstep(r.z, r.w, s));
}
// Hard partition between regions (anti-aliased): the region that is most present wins.
float wins(float v, float a, float b){ float d = v - max(a, b); float w = max(fwidth(d), 1e-3); return smoothstep(-w, w, d); }
void main(){
  vec2 f = gl_FragCoord.xy;
  vec4 c = at(f);
  vec4 gx = (at(f + vec2(1.5, 0.0)) - at(f - vec2(1.5, 0.0))) / 3.0;
  vec4 gy = (at(f + vec2(0.0, 1.5)) - at(f - vec2(0.0, 1.5))) / 3.0;
  float sk = c.r, ha = c.g, cl = c.b, sh = c.a * 2.0;
  float per = clamp(sk + ha + cl, 0.0, 1.0);
  vec2 gp = vec2(gx.r + gx.g + gx.b, gy.r + gy.g + gy.b);
  float fade = 1.0 - smoothstep(0.8, 0.985, 1.0 - f.y / uOut.y);      // the body fades out at the bottom
  float grain = vnoise(f * 0.9) * 0.5 + vnoise(f * 0.23) * 0.5;
  vec3 paper = uPaper * (0.955 + 0.045 * grain);
  float r = length(f - uHead.xy) / uHead.z + 0.16 * (vnoise(f * 0.006) - 0.5) + 0.06 * (vnoise(f * 0.03) - 0.5);
  float wash = 1.0 - smoothstep(0.9, 0.93, r);
  float rim = smoothstep(0.7, 0.92, r) * wash;                         // pigment pools at a wash's edge
  vec3 bg = paper * mix(vec3(1.0), uSplash, wash * (0.5 + 0.35 * rim - 0.2 * vnoise(f * 0.015)));
  vec3 skinC = tone(uSkin[0], uSkin[1], uSkin[2], sh, vec4(0.62, 0.98, 1.04, 1.3));
  vec2 rel = f - uCrown;                                                // hair: strands fanning from the crown
  float ang = atan(rel.y, rel.x), rad = length(rel);
  float strand = vnoise(vec2(ang * 40.0, rad * 0.02)) * 0.6 + vnoise(vec2(ang * 110.0, rad * 0.05)) * 0.4;
  vec3 hairC = tone(uHair[0], uHair[1], uHair[2], sh, vec4(0.6, 1.0, 1.15, 1.6)) * (0.82 + 0.36 * strand);
  vec3 clothC = tone(uCloth[0], uCloth[1], uCloth[2], sh, vec4(0.65, 0.97, 1.05, 1.3));
  float wS = wins(sk, ha, cl), wH = wins(ha, sk, cl), wC = wins(cl, sk, ha);
  vec3 col = (wS * skinC + wH * hairC + wC * clothC) / max(wS + wH + wC, 1e-3);
  float aw = max(fwidth(per), 1e-3);
  float alpha = smoothstep(0.5 - aw, 0.5 + aw, per) * fade;
  vec2 nrm = -gp / max(length(gp), 1e-4);
  float wSil = uLine * (0.75 + 0.5 * vnoise(f * 0.012)) * (1.0 + 0.7 * max(0.0, -dot(nrm, uLight)));
  float sil = iso(per, gp, wSil) * fade;
  // Inside the figure only the clothes get a line (collar, sleeves); artists never outline a hairline.
  float wIn = uLine * 0.45 * (0.7 + 0.6 * vnoise(f * 0.02 + 7.0));
  float inner = iso(cl, vec2(gx.b, gy.b), wIn) * smoothstep(0.85, 0.97, per) * fade;
  vec3 outc = mix(bg, col, alpha);
  outc = mix(outc, uInk, max(sil, 0.85 * inner));
  o = vec4(outc * (0.985 + 0.03 * grain), 1.0);
}`;

export class Renderer {
  constructor(canvas) {
    const gl = canvas.getContext('webgl2', { antialias: true, premultipliedAlpha: false, preserveDrawingBuffer: true });
    if (!gl) throw new Error('WebGL2 is not available');
    this.gl = gl;
    this.canvas = canvas;
    this.pC = this.program(VS_MESH, FS_COMPOSE);
    this.pR = this.program(VS_MESH, FS_REGIONS);
    this.pD = this.program(VS_QUAD_SRC, FS_DRAW);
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

  // Regions and shading from prepareDrawing(), in photo space (row 0 = top, like the photo).
  setRegions(reg, shade) {
    const gl = this.gl;
    for (const t of [this.tReg, this.tShade]) if (t) gl.deleteTexture(t);
    this.tReg = this.texture(reg.w, reg.h, reg.data);
    this.tShade = this.texture(shade.w, shade.h, shade.data, 'r8');
  }

  // The drawing's base layer (the features are drawn over it in 2D). u: colours as [r, g, b] 0..1,
  // skin / hair / cloth as [shadow, base, light]; line width, light direction, head and crown in
  // portrait pixels (GL's y-up).
  drawDrawing(mesh, u) {
    const gl = this.gl, { outW, outH } = mesh;
    this.size(outW, outH);
    if (!this.tW || this.tWsize !== `${outW}x${outH}`) {
      if (this.tW) gl.deleteTexture(this.tW);
      this.tW = this.texture(outW, outH, null);
      this.tWsize = `${outW}x${outH}`;
    }
    const fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.tW, 0);
    gl.viewport(0, 0, outW, outH);
    gl.clearColor(0, 0, 0, 0.5); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(this.pR);
    this.bind(this.pR, 0, 'uReg', this.tReg); this.bind(this.pR, 1, 'uShade', this.tShade);
    gl.uniform2f(this.pR.u('uOut'), outW, outH);
    this.mesh(this.pR, mesh);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(fb);

    const p = this.pD;
    gl.viewport(0, 0, outW, outH);
    gl.useProgram(p);
    this.bind(p, 0, 'uW', this.tW);
    gl.uniform2f(p.u('uOut'), outW, outH);
    gl.uniform3fv(p.u('uPaper'), u.paper); gl.uniform3fv(p.u('uInk'), u.ink); gl.uniform3fv(p.u('uSplash'), u.splash);
    gl.uniform3fv(p.u('uSkin'), u.skin.flat()); gl.uniform3fv(p.u('uHair'), u.hair.flat()); gl.uniform3fv(p.u('uCloth'), u.cloth.flat());
    gl.uniform1f(p.u('uLine'), u.line); gl.uniform2fv(p.u('uLight'), u.light);
    gl.uniform3fv(p.u('uHead'), u.head); gl.uniform2fv(p.u('uCrown'), u.crown);
    const loc = gl.getAttribLocation(p, 'aPos');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quad);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.disableVertexAttribArray(loc);
  }

  // The warped regions of the last drawDrawing() (RGBA, rows bottom-up as GL stores them).
  readRegions() {
    const gl = this.gl, [w, h] = this.tWsize.split('x').map(Number), fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.tW, 0);
    const px = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(fb);
    return { px, w, h };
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
