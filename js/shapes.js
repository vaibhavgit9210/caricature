// Drawing helpers for the caricature: vectors, smooth curves, tapered strokes, outlines traced
// from a mask. Points are [x, y].
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
export const add = (a, b) => [a[0] + b[0], a[1] + b[1]];
export const mul = (a, k) => [a[0] * k, a[1] * k];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
export const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
export const unit = (a) => { const l = Math.hypot(a[0], a[1]) || 1; return [a[0] / l, a[1] / l]; };
export const lerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
export const mid = (a, b) => lerp(a, b, 0.5);
export const centroid = (ps) => ps.reduce((a, p) => [a[0] + p[0] / ps.length, a[1] + p[1] / ps.length], [0, 0]);
export const clamp = (v, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));
export const smooth = (v, lo, hi) => { const t = clamp((v - lo) / (hi - lo)); return t * t * (3 - 2 * t); };
export const area = (ps) => { let s = 0; ps.forEach((a, i) => { const b = ps[(i + 1) % ps.length]; s += a[0] * b[1] - b[0] * a[1]; }); return Math.abs(s) / 2; };
export function random(seed) { return () => ((seed = (seed * 16807) % 2147483647) / 2147483647); }

// A path through the points: Catmull-Rom as cubic Beziers, so it stays smooth at any size.
export function trace(g, pts, closed = false, move = true) {
  const n = pts.length, at = (i) => (closed ? pts[(i + n) % n] : pts[clamp(i, 0, n - 1)]);
  if (move) g.moveTo(...pts[0]); else g.lineTo(...pts[0]);
  for (let i = 0; i < (closed ? n : n - 1); i++) {
    const [p0, p1, p2, p3] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
    g.bezierCurveTo(p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6, p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6, p2[0], p2[1]);
  }
  if (closed) g.closePath();
}
export function path(g, pts, closed = true) { g.beginPath(); trace(g, pts, closed); }
export function fill(g, pts, color) { g.fillStyle = color; path(g, pts, true); g.fill(); }
export function line(g, pts, w, color) { g.strokeStyle = color; g.lineWidth = w; path(g, pts, false); g.stroke(); }

// Points along the same curve, evenly enough for a tapered stroke.
export function curve(pts, per = 8) {
  const out = [], n = pts.length, at = (i) => pts[clamp(i, 0, n - 1)];
  for (let i = 0; i < n - 1; i++) {
    const [p0, p1, p2, p3] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
    for (let s = 0; s < per; s++) {
      const t = s / per, t2 = t * t, t3 = t2 * t;
      out.push([0, 1].map((k) => 0.5 * (2 * p1[k] + (p2[k] - p0[k]) * t + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2 + (3 * p1[k] - p0[k] - 3 * p2[k] + p3[k]) * t3)));
    }
  }
  out.push(pts[n - 1]);
  return out;
}

// A brush stroke: thin at both ends, `w` thick where it presses hardest (peak, 0..1 along it).
export function brush(g, pts, w, color, { peak = 0.45, from = 0, to = 0, per = 8 } = {}) {
  const c = per ? curve(pts, per) : pts, n = c.length;
  if (n < 2) return;
  const L = [], R = [];
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1), d = unit(sub(c[Math.min(n - 1, i + 1)], c[Math.max(0, i - 1)]));
    const s = t < peak ? from + (1 - from) * Math.sin((t / peak) * Math.PI / 2) : to + (1 - to) * Math.sin(((1 - t) / (1 - peak)) * Math.PI / 2);
    const h = (w * s) / 2;
    L.push([c[i][0] - d[1] * h, c[i][1] + d[0] * h]); R.push([c[i][0] + d[1] * h, c[i][1] - d[0] * h]);
  }
  g.fillStyle = color;
  g.beginPath(); g.moveTo(...L[0]);
  for (let i = 1; i < n; i++) g.lineTo(...L[i]);
  for (let i = n - 1; i >= 0; i--) g.lineTo(...R[i]);
  g.closePath(); g.fill();
}

// Closed outlines of f >= 0.5 on a w x h grid (marching squares), longest first.
export function outlines(f, w, h) {
  const next = new Map();                                        // by the grid edge a crossing lies on
  const v = (x, y) => (x < 0 || y < 0 || x >= w || y >= h ? 0 : f[y * w + x]);
  const cut = (x0, y0, x1, y1) => { const a = v(x0, y0), b = v(x1, y1), t = (0.5 - a) / (b - a); return [x0 + (x1 - x0) * t, y0 + (y1 - y0) * t]; };
  for (let y = -1; y < h; y++) {
    for (let x = -1; x < w; x++) {
      const c = (v(x, y) >= 0.5 ? 8 : 0) | (v(x + 1, y) >= 0.5 ? 4 : 0) | (v(x + 1, y + 1) >= 0.5 ? 2 : 0) | (v(x, y + 1) >= 0.5 ? 1 : 0);
      if (!c || c === 15) continue;
      const edge = (ex, ey, up) => ({ k: ((ey + 1) * (w + 2) + ex + 1) * 2 + up, p: up ? cut(ex, ey, ex, ey + 1) : cut(ex, ey, ex + 1, ey) });
      const T = () => edge(x, y, 0), R = () => edge(x + 1, y, 1), B = () => edge(x, y + 1, 0), L = () => edge(x, y, 1);
      const seg = { 1: [[L, B]], 2: [[B, R]], 3: [[L, R]], 4: [[R, T]], 5: [[L, T], [R, B]], 6: [[B, T]], 7: [[L, T]],
        8: [[T, L]], 9: [[T, B]], 10: [[T, R], [B, L]], 11: [[T, R]], 12: [[R, L]], 13: [[R, B]], 14: [[B, L]] }[c];
      for (const [a, b] of seg) { next.set(a().k, b()); }
    }
  }
  const out = [];
  while (next.size) {
    const [k0, e0] = next.entries().next().value, ring = [e0.p];
    next.delete(k0);
    for (let e = next.get(e0.k), k = e0.k; e; e = next.get(k)) { next.delete(k); ring.push(e.p); k = e.k; }
    if (ring.length > 8) out.push(ring);
  }
  return out.sort((a, b) => area(b) - area(a));
}

// A closed outline resampled every `step` and smoothed, so it reads as a drawn line, not a mask edge.
export function relax(ring, step, passes = 2) {
  let len = 0;
  const cum = ring.map((p, i) => (i ? (len += dist(p, ring[i - 1])) : 0));
  len += dist(ring[ring.length - 1], ring[0]);
  const n = Math.max(8, Math.round(len / step));
  let out = [], j = 0;
  for (let i = 0; i < n; i++) {
    const s = (i / n) * len;
    while (j < ring.length - 1 && cum[j + 1] <= s) j++;
    const a = ring[j], b = ring[(j + 1) % ring.length], d = dist(a, b) || 1;
    out.push(lerp(a, b, clamp((s - cum[j]) / d)));
  }
  for (let p = 0; p < passes; p++) out = out.map((c, i) => { const a = out[(i + n - 1) % n], b = out[(i + 1) % n]; return [(a[0] + 2 * c[0] + b[0]) / 4, (a[1] + 2 * c[1] + b[1]) / 4]; });
  return out;
}

// Running-sum box blur, `passes` times (three passes ~ a Gaussian).
export function blur(a, w, h, r, passes = 2) {
  r = Math.max(1, Math.round(r));
  const tmp = new Float32Array(Math.max(w, h));
  const run = (o, step, len) => {
    let s = 0;
    for (let i = -r; i <= r; i++) s += a[o + clamp(i, 0, len - 1) * step];
    for (let i = 0; i < len; i++) { tmp[i] = s / (2 * r + 1); s += a[o + Math.min(len - 1, i + r + 1) * step] - a[o + Math.max(0, i - r) * step]; }
    for (let i = 0; i < len; i++) a[o + i * step] = tmp[i];
  };
  for (let p = 0; p < passes; p++) { for (let y = 0; y < h; y++) run(y * w, 1, w); for (let x = 0; x < w; x++) run(x, w, h); }
  return a;
}
