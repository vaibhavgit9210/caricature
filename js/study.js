// What the caricaturist looks at in the photo before drawing: the colours of the skin, hair, eyes,
// lips and clothes, the outline of the hair and which way it falls, which lines the face has, the
// ears, a beard, glasses, the neckline and where the light comes from. No pixel of the photo is
// drawn; drawing.js builds every shape from these notes and the exaggerated landmarks.
import { lab } from './color.js';
import { add, sub, mul, dot, dist, unit, lerp, mid, centroid, clamp, smooth, area, random, outlines, relax, blur } from './shapes.js';
import { OVAL, EYES, LIP_UP, LIP_LO, IN_UP, IN_LO, FOLDS, foreheadRow } from './landmarks.js';

const median = (v) => { const s = Float32Array.from(v).sort(); return s.length ? s[s.length >> 1] : 0; };
const dE = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);

// photo: canvas; mask, hairMask: 0..255 per photo pixel (person, hair); pts: landmarks [x, y, z].
export function study(photo, mask, hairMask, pts) {
  const W = photo.width, H = photo.height, faceH = dist(pts[10], pts[152]);
  const k = Math.min(240 / faceH, 1100 / Math.max(W, H)), fh = faceH * k;
  const m = Math.round(fh * 0.5);                                // room for hair the photo cuts off
  const pw = Math.round(W * k), ph = Math.round(H * k), w = pw + 2 * m, h = ph + 2 * m, n = w * h;
  const c = Object.assign(document.createElement('canvas'), { width: w, height: h }), g = c.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingQuality = 'high';
  g.drawImage(photo, m, m, pw, ph);
  const px = g.getImageData(0, 0, w, h).data;
  const L = new Float32Array(n), A = new Float32Array(n), B = new Float32Array(n), person = new Uint8Array(n), hair = new Float32Array(n);
  for (let y = 0; y < ph; y++) {
    const sy = Math.min(H - 1, Math.floor((y + 0.5) / k)) * W;
    for (let x = 0; x < pw; x++) {
      const i = (y + m) * w + x + m, s = sy + Math.min(W - 1, Math.floor((x + 0.5) / k));
      [L[i], A[i], B[i]] = lab(px[i * 4], px[i * 4 + 1], px[i * 4 + 2]);
      person[i] = mask[s]; hair[i] = hairMask[s] / 255;
    }
  }
  const P = pts.map((p) => [p[0] * k + m, p[1] * k + m]);
  const toPhoto = (p) => [(p[0] - m) / k, (p[1] - m) / k];
  const inPhoto = (p) => p[0] >= m && p[1] >= m && p[0] < m + pw && p[1] < m + ph;
  const at = (p) => Math.min(m + ph - 1, Math.max(m, Math.round(p[1]))) * w + Math.min(m + pw - 1, Math.max(m, Math.round(p[0])));
  const down = unit(sub(P[152], P[10])), right = [down[1], -down[0]], fw = dist(P[234], P[454]);
  const go = (p, r, d) => add(p, add(mul(right, r * fh), mul(down, d * fh)));
  const patch = (p, r) => { const o = []; for (let y = -r; y <= r; y++) for (let x = -r; x <= r; x++) o.push(at([p[0] + x, p[1] + y])); return o; };
  const colour = (idx) => [median(idx.map((i) => L[i])), median(idx.map((i) => A[i])), median(idx.map((i) => B[i]))];
  const r2 = Math.max(2, Math.round(fh * 0.014));

  // ---- skin and light
  const cheeks = [50, 280, 101, 330, 151, 205, 425].flatMap((l) => patch(P[l], r2));
  const skinMid = colour(cheeks), lit = cheeks.map((i) => L[i]).sort((a, b) => a - b);
  const skin = [clamp(lit[Math.floor(lit.length * 0.88)], skinMid[0], skinMid[0] + 16), skinMid[1], skinMid[2]];
  const cheekL = (ls) => median(ls.flatMap((l) => patch(P[l], r2)).map((i) => L[i]));
  const dl = cheekL([280, 330, 425]) - cheekL([50, 101, 205]);
  const light = Math.abs(dl) < 2 ? -1 : Math.sign(dl);            // +1: from the image's right

  // ---- exposure: how much brighter the scene really was, judged by the whites of the eyes (a room
  // photographed dim makes everyone's skin, hair and clothes darker than they look). Only ever up.
  const whites = EYES.flatMap((e) => [e.up[0], e.up[8]].flatMap((l) => patch(lerp(P[e.iris], P[l], 0.62), 1))).map((i) => L[i]).sort((a, b) => b - a);
  const open = Math.min(...EYES.map((e) => dist(P[e.up[4]], P[e.lo[4]]) / dist(P[e.up[0]], P[e.up[8]])));
  const Y = (l) => (l > 8 ? ((l + 16) / 116) ** 3 : l / 903.3), whiteL = whites[Math.floor(whites.length * 0.15)];
  const gain = open > 0.17 && whiteL > skin[0] - 6 ? clamp(0.6 / Y(whiteL), 1, 1.9) : 1.25;
  const expose = (c) => { if (!c) return c; const f = gain ** (1 / 3), l = clamp(116 * Math.cbrt(Y(c[0]) * gain) - 16, 0, 90); return [Math.max(l, c[0]), c[1] * f, c[2] * f]; };

  // ---- hair: the segmentation, kept to the person and to one connected mass, and drawn on past
  // the photo's edge where the photo cuts it off.
  let sure = [];
  for (let i = 0; i < n; i++) if (hair[i] > 0.9 && person[i] > 150) sure.push(i);
  const hasHair = sure.length > 0.02 * fh * fh;
  if (sure.length > 6000) { const s = Math.ceil(sure.length / 6000); sure = sure.filter((_, i) => i % s === 0); }
  const hairC = hasHair ? colour(sure) : null;
  let hairPolys = [], back = [], locks = [], strays = [], tucked = [false, false], fall = 0, shown = hair, combed = null;
  if (hasHair) {
    for (let i = 0; i < n; i++) {
      if (!hair[i]) continue;
      let v = hair[i] * smooth(person[i], 40, 130);
      if (v < 0.92) v *= Math.exp(-((dE([L[i] * 0.7, A[i], B[i]], [hairC[0] * 0.7, hairC[1], hairC[2]]) / 26) ** 2));   // unsure: only if it has the hair's colour
      hair[i] = v;
    }
    extend(hair, w, h, m, pw, ph, fh, P[10][0]);
    blur(hair, w, h, fh * 0.012, 2);
    keepHead(hair, w, h, P[10], fh);
    shown = Float32Array.from(hair);
    tucked = [-1, 1].map(tuck);
    fall = groom();
    const rings = outlines(hair, w, h).filter((r) => area(r) > 0.004 * fh * fh);
    hairPolys = rings.map((r) => relax(r, fh * 0.03, 3).map(toPhoto));
    back = behind();
    ({ locks, strays } = combHair({ hair, L, w, h, P, fh, down, right, inPhoto, combed }));
    for (const s of [...locks, ...strays]) s.pts = s.pts.map(toPhoto);
  }
  // Hair that falls below the mouth also hangs behind the head and neck: fill what lies between.
  function behind() {
    let low = 0; for (const i of sure) if (dot(sub([i % w, (i / w) | 0], P[14]), down) > 0) low++;
    if (low < 0.025 * sure.length) return [];
    const f = Float32Array.from(hair), g2 = Object.assign(document.createElement('canvas'), { width: w, height: h }).getContext('2d');
    for (const ring of [OVAL.map((l) => P[l]), [P[172], P[397], go(P[397], 0, combed ? 0.8 : 0.42), go(P[172], 0, combed ? 0.8 : 0.42)]]) { g2.beginPath(); ring.forEach((p, i) => (i ? g2.lineTo(...p) : g2.moveTo(...p))); g2.fill(); }
    const d = g2.getImageData(0, 0, w, h).data;
    for (let i = 0; i < n; i++) if (d[i * 4 + 3] > 127) f[i] = 1;
    blur(f, w, h, fh * 0.085, 2);
    return outlines(f, w, h).filter((r) => area(r) > 0.05 * fh * fh).map((r) => relax(r, fh * 0.04, 3).map(toPhoto));
  }
  // Long hair tucked behind an ear is one fall of hair, though the ear splits what the photo shows of
  // it. Close the gap in its outer edge and fill in behind the ear; the drawing puts the ear in front.
  function tuck(s) {
    const y0 = Math.round(P[s < 0 ? 105 : 334][1]), y1 = Math.min(h - 1, Math.round(P[152][1] + 0.1 * fh)), n1 = y1 - y0 + 1, oval = OVAL.map((l) => P[l]), cx = P[1][0];
    const rim = (y) => { let x = cx; oval.forEach((a, i) => { const b = oval[(i + 1) % oval.length]; if ((a[1] - y) * (b[1] - y) <= 0 && a[1] !== b[1]) { const q = a[0] + ((b[0] - a[0]) * (y - a[1])) / (b[1] - a[1]); if (s * (q - x) > 0) x = q; } }); return x; };
    const jaw = rim(P[14][1]), edge = [], face = [];
    for (let y = y0; y <= y1; y++) {
      const f0 = y > P[14][1] ? jaw : rim(y); let far = 0;
      for (let d = 0; d < 0.5 * fh; d++) { const x = Math.round(f0 + s * d); if (x > 0 && x < w && hair[y * w + x] > 0.5) far = d; }
      edge.push(far); face.push(f0);
    }
    const r = Math.round(0.26 * fh), thin = 0.03 * fh, out = edge.slice(); let filled = 0;
    for (let i = 0; i < n1; i++) {
      if (edge[i] > thin) continue;
      let a = i, b = i; while (a >= 0 && edge[a] <= thin) a--; while (b < n1 && edge[b] <= thin) b++;
      if (a < 0 || b >= n1 || b - a > 2 * r) continue;
      const reach = (from, dir) => { let m = 0; for (let j = 0; j < 0.12 * fh; j++) m = Math.max(m, edge[from + dir * j] || 0); return m; };
      const ea = reach(a, -1), eb = reach(b, 1), t = (i - a) / (b - a);
      out[i] = ea + (eb - ea) * t; filled++;
    }
    if (filled < 0.06 * fh) return false;
    // Smooth the closed edge, never inside what was there.
    const q = Math.round(0.07 * fh), soft = out.map((_, i) => { let m = 0, c = 0; for (let j = -q; j <= q; j++) if (out[i + j] !== undefined) { m += out[i + j]; c++; } return m / c; });
    for (let i = 0; i < n1; i++) for (let d = Math.round(0.03 * fh); d <= Math.max(out[i], soft[i]); d++) {
      const x = Math.round(face[i] + s * d), k2 = (y0 + i) * w + x;
      if (x > 0 && x < w && hair[k2] < 0.5 && (edge[i] <= thin || d > edge[i] * 0.5)) { hair[k2] = 1; L[k2] = hairC[0]; }
    }
    blur(hair, w, h, fh * 0.012, 1);
    return true;
  }
  // Hair that falls well past the chin is redrawn there: on each side a full, tapering fall as wide
  // and as long as the photo's (a photo's loose hair, shrunk to fit under a big head, is a ragged
  // slab), with a slow wave and tips of different lengths. Returns how far below the chin it goes.
  function groom() {
    const row = (s, d) => {                                      // the hair on one side at height d: its near and far edge, in face heights from the chin's axis
      let a = -1, b = -1;
      for (let u = 0.1; u < 1.5; u += 0.01) { const p = go(P[152], s * u, d), x = Math.round(p[0]), y = Math.round(p[1]); if (x > 0 && y > 0 && x < w && y < h && hair[y * w + x] > 0.5) { if (a < 0) a = u; b = u; } else if (a >= 0 && u - b > 0.06) break; }
      return a < 0 || b - a < 0.03 ? null : [a, b];
    };
    const med = (v) => v.sort((p, q) => p - q)[v.length >> 1], falls = [];
    let far = 0; for (let d = 0; d < 2.5; d += 0.04) { let c = 0; for (let u = -1.6; u <= 1.6; u += 0.02) { const p = go(P[152], u, d), x = Math.round(p[0]), y = Math.round(p[1]); if (x > 0 && y > 0 && x < w && y < h && hair[y * w + x] > 0.5) c++; } if (c > 2) far = d; }
    if (far < 0.35) return far;
    for (const s of [-1, 1]) {
      const rows = [-0.12, -0.08, -0.04, 0, 0.04, 0.08, 0.12].map((d) => row(s, d)).filter(Boolean);
      if (rows.length < 4) continue;
      const near = med(rows.map((q) => q[0])), out = clamp(med(rows.map((q) => q[1])), near + 0.17, near + 0.4);
      const above = [-0.36, -0.32, -0.28, -0.24].map((d) => row(s, d)).filter(Boolean), top = above.length ? clamp(med(above.map((q) => q[1])), near + 0.15, out) : out;
      falls.push({ s, near, rim: above.length ? clamp(med(above.map((q) => q[0])), near, near + 0.2) : near, top, out: Math.min(out, top + 0.07) });
    }
    if (!falls.length) return far;
    const len = Math.min(far, 0.8), cut = -0.03;
    const inner = (f, d) => f.rim + (f.near - f.rim) * smooth(d, -0.2, 0.22);
    for (let i = 0; i < n; i++) if (hair[i]) {
      const q = sub([i % w, (i / w) | 0], P[152]), d = dot(q, down) / fh, u = dot(q, right) / fh, f = falls.find((x) => x.s * u > 0);
      if (d > cut || (f && d > -0.3 && f.s * u < inner(f, d))) hair[i] = 0;
    }
    // t: 0 at the neck, 1 at the outer edge; the fall swells a little, swings in and out, and gathers to its tips.
    const edge = (f, t, d) => { const q = clamp((d + 0.15) / (len + 0.15)), in0 = inner(f, d), wd = Math.max(0.14, f.top + (f.out - f.top) * smooth(d, -0.15, 0.3) - in0), wave = 0.035 * Math.sin(q * 5.2 + (f.s < 0 ? 0 : 0.7)), pinch = 1 - 0.55 * smooth(q, 0.45, 1), c = in0 + wd / 2 + 0.03 * q; return f.s * (c + wave + (t - 0.5) * wd * pinch * (1 + 0.16 * Math.sin(q * Math.PI))); };
    const g2 = Object.assign(document.createElement('canvas'), { width: w, height: h }).getContext('2d');
    for (const f of falls) for (const [a, b, l] of [[0, 0.5, 0.8], [0.22, 0.82, 1], [0.55, 1, 0.88]]) {
      const top = -0.14, end = len * l, tip = (a + b) / 2 + 0.12, L0 = [], R0 = [];
      for (let i = 0; i <= 24; i++) { const d = top + ((end - top) * i) / 24, k2 = smooth(i / 24, 0.62, 1) ** 1.3; L0.push(go(P[152], edge(f, a + (tip - a) * k2, d), d)); R0.push(go(P[152], edge(f, b + (tip - b) * k2, d), d)); }
      g2.beginPath(); [...L0, ...R0.reverse()].forEach((p, i) => (i ? g2.lineTo(...p) : g2.moveTo(...p))); g2.fill();
    }
    const d2 = g2.getImageData(0, 0, w, h).data;
    for (let i = 0; i < n; i++) if (d2[i * 4 + 3] > 20) {
      const p = [i % w, (i / w) | 0], d = dot(sub(p, P[152]), down) / fh;
      hair[i] = Math.max(hair[i], d2[i * 4 + 3] / 255);
      if (d > cut - 0.05) { const u = dot(sub(p, P[152]), right) / fh; L[i] = hairC[0] + 7 * Math.sin(u * 61) * Math.sin(u * 23 + 1) + 9 * Math.exp(-(((d - 0.16) / 0.1) ** 2)) - 3; }
    }
    combed = (p) => {
      const q = sub(p, P[152]), d = dot(q, down) / fh, u = dot(q, right) / fh;
      if (d < cut - 0.08) return null;
      const f = falls.find((x) => x.s * u > 0) || falls[0], e0 = edge(f, 0, d), e1 = edge(f, 1, d), t = clamp((u - e0) / (e1 - e0));
      return unit(add(down, mul(right, (edge(f, t, d + 0.05) - edge(f, t, d - 0.05)) / 0.1)));
    };
    return len;
  }
  const isHair = (p) => shown[at(p)] > 0.4;

  // ---- head top, for a bald or shaved head: how far the person goes on above the forehead
  let top = 0;
  while (top < 0.6 && inPhoto(go(P[10], 0, -top)) && person[at(go(P[10], 0, -top))] > 127) top += 0.01;

  // ---- ears: how much skin sticks out beside the cheeks, between the brows and the mouth
  const ears = [[127, 234, 93, 132], [356, 454, 323, 361]].map((ids, side) => {
    const s = side ? 1 : -1, wide = [];
    for (let t = 0; t <= 1; t += 0.1) {
      const j = t * (ids.length - 1), a = lerp(P[ids[Math.floor(j)]], P[ids[Math.min(ids.length - 1, Math.floor(j) + 1)]], j % 1);
      let e = 0;
      while (e < 0.2 && inPhoto(go(a, s * (e + 0.01), 0)) && person[at(go(a, s * (e + 0.01), 0))] > 127 && !isHair(go(a, s * (e + 0.01), 0))) e += 0.01;
      wide.push(e);
    }
    const seen = wide.filter((e) => e > 0.025);
    return seen.length >= 4 ? clamp(median(seen), 0.05, 0.13) : 0;
  });

  // ---- clothes: their colour, and how deep the neckline goes
  const box = (r0, r1, d0, d1, keep) => {
    const o = [];
    for (let r = r0; r <= r1; r += 0.03) for (let d = d0; d <= d1; d += 0.03) { const p = go(P[152], r, d); if (inPhoto(p) && keep(at(p))) o.push(at(p)); }
    return o;
  };
  const worn = (i) => person[i] > 160 && hair[i] < 0.3 && Math.hypot((L[i] - skinMid[0]) * 0.5, A[i] - skinMid[1], B[i] - skinMid[2]) > 9;
  let cl = box(-0.75, 0.75, 0.55, 1.3, worn);
  if (cl.length < 60) cl = box(-0.8, 0.8, 0.2, 0.9, worn);
  const cloth = cl.length >= 60 ? colour(cl) : null;                // the cloth's own colour: where the light falls on it
  if (cloth) cloth[0] = cl.map((i) => L[i]).sort((a, b) => a - b)[Math.floor(cl.length * 0.8)];
  let neckline = 0.3;
  if (cloth) {
    let d = 0.12;
    const bare = (p) => Math.hypot((L[at(p)] - skinMid[0]) * 0.35, A[at(p)] - skinMid[1], B[at(p)] - skinMid[2]) < Math.hypot((L[at(p)] - cloth[0]) * 0.35, A[at(p)] - cloth[1], B[at(p)] - cloth[2]);
    for (let miss = 0; d < 0.95 && miss < 4 && inPhoto(go(P[152], 0, d)); d += 0.02) miss = bare(go(P[152], 0, d)) ? 0 : miss + 1;
    neckline = d - 0.08;
  }

  // ---- lips, eyes, teeth
  const lips = colour([[0, 13], [17, 14], [37, 82], [267, 312], [84, 87], [314, 317], [40, 80], [270, 310]].flatMap(([a, b]) => patch(lerp(P[a], P[b], 0.5), 1)));
  const irisR = (l) => [1, 2, 3, 4].reduce((s, j) => s + dist(P[l], P[l + j]), 0) / 4;
  const ip = EYES.flatMap((e) => patch(P[e.iris], Math.max(1, Math.round(irisR(e.iris) * 0.7)))).filter((i) => L[i] < 62).sort((a, b) => L[a] - L[b]);
  const iris = ip.length > 6 ? colour(ip.slice(Math.floor(ip.length * 0.3), Math.ceil(ip.length * 0.85))) : [22, 8, 10];
  const mouth = [...IN_UP, ...[...IN_LO].reverse().slice(1, -1)].map((l) => P[l]);
  let inMouth = 0, white = 0;
  const [mx, my] = [mouth.map((p) => p[0]), mouth.map((p) => p[1])];
  const ring = new Path2D(); mouth.forEach((p, i) => (i ? ring.lineTo(...p) : ring.moveTo(...p))); ring.closePath();
  for (let y = Math.min(...my); y <= Math.max(...my); y++) for (let x = Math.min(...mx); x <= Math.max(...mx); x++) {
    if (!g.isPointInPath(ring, x, y)) continue;
    const i = at([x, y]); inMouth++;
    if (L[i] > Math.max(48, skinMid[0] - 6) && Math.hypot(A[i], B[i]) < 24) white++;
  }

  // ---- the lines this face has: how much darker the skin is along each fold than beside it
  const crease = (line, wide = 0.03) => Math.max(...[-0.022, 0, 0.022].map((o) => creaseAt(line, wide, o)));
  const creaseAt = (line, wide, off) => {
    const v = [];
    for (let j = 0; j < line.length - 1; j++) for (let t = 0; t < 1; t += 0.2) {
      const d = unit(sub(line[j + 1], line[j])), nn = [-d[1], d[0]], p = add(lerp(line[j], line[j + 1], t), mul(nn, off * fh));
      if (isHair(p)) continue;
      const l = (o) => L[at(add(p, mul(nn, o * fh)))];
      let dark = Infinity; for (let o = -wide * 0.8; o <= wide * 0.8; o += wide * 0.2) dark = Math.min(dark, l(o));
      v.push(Math.min((l(-wide * 1.3) + l(-wide * 1.6)) / 2, (l(wide * 1.3) + l(wide * 1.6)) / 2) - dark);
    }
    return v.length > 3 ? median(v) / (0.35 + skinMid[0] / 100) : 0;
  };
  const lines = Object.fromEntries(Object.entries(FOLDS).map(([name, sides]) => [name, sides.map((ids) => crease(ids.map((l) => P[l])))]));
  lines.forehead = [0.3, 0.5, 0.7].map((t) => Math.max(...[-0.07, 0, 0.07].map((o) => crease(foreheadRow(P, t + o), 0.02))));

  const opens = EYES.map((e) => dist(P[e.up[4]], P[e.lo[4]]) / dist(P[e.up[0]], P[e.up[8]]));
  return { opens, tucked, fall, frame: { chin: pts[152], down, fh: faceH }, hair: hairPolys, back, locks, strays, ears, top, neckline, lines, light, teeth: inMouth > 12 ? white / inMouth : 0,
    beard: beardOf(), glasses: glassesOf(),
    gain, whiteL,
    colours: { skin: expose(skin), skinMid: expose(skinMid), hair: expose(hairC && (hairC[0] > 40 && Math.hypot(hairC[1], hairC[2]) < 12 ? [hairC[0], hairC[1] * 0.3, hairC[2] * 0.3] : hairC)), cloth: expose(cloth), lips: expose(lips), iris } };

  // A beard: the chin, jaw and upper lip take on the hair's colour instead of the cheeks'.
  function beardOf() {
    const zone = (ps) => { const i = ps.filter((p) => inPhoto(p)).flatMap((p) => patch(p, r2)); return i.length ? colour(i) : skinMid; };
    const dark = hairC && hairC[0] < skinMid[0] - 18 ? hairC : [12, 3, 4];
    const v = [0.7 * (dark[0] - skinMid[0]), dark[1] - skinMid[1], dark[2] - skinMid[2]], vv = v[0] ** 2 + v[1] ** 2 + v[2] ** 2;
    const share = (q) => (0.7 * (q[0] - skinMid[0]) * v[0] + (q[1] - skinMid[1]) * v[1] + (q[2] - skinMid[2]) * v[2]) / vv;
    const inset = (l, t) => lerp(P[l], P[13], t);
    const chin = zone([199, 200, 208, 428, 175].map((l) => P[l])), lip = zone([[2, 0], [98, 37], [327, 267], [98, 39], [327, 269]].map(([a, b]) => lerp(P[a], P[b], 0.5)));
    const jaw = zone([172, 136, 150, 397, 365, 379].map((l) => inset(l, 0.16)));
    const [c1, l1, j1] = [chin, lip, jaw].map((q) => clamp(share(q)));
    return { chin: c1, lip: l1, jaw: j1, colour: [chin, lip, jaw].sort((a, b) => a[0] - b[0])[0] };
  }

  // Glasses: a dark or bright bar across the bridge, and a rim under both eyes. Both or none.
  function glassesOf() {
    const eyeW = dist(P[33], P[133]), bar = (a, b, reach) => {
      let hit = 0, tot = 0, col = [];
      for (let t = 0.12; t <= 0.88; t += 0.08) {
        const p = lerp(a, b, t); let best = 0, bi = 0;
        for (let o = -reach; o <= reach; o += 1 / fh) {
          const l = (q) => L[at(go(p, 0, q))], v = Math.min(Math.abs(l(o) - l(o - 0.022)), Math.abs(l(o) - l(o + 0.022)));
          if (v > best && Math.sign(l(o) - l(o - 0.022)) === Math.sign(l(o) - l(o + 0.022))) { best = v; bi = at(go(p, 0, o)); }
        }
        tot++; if (best > 13) { hit++; col.push(bi); }
      }
      return { share: hit / tot, col };
    };
    const bridge = bar(lerp(P[133], P[362], 0.25), lerp(P[133], P[362], 0.75), 0.07);
    const under = [[33, 133, 145], [263, 362, 374]].map(([o, i, lo]) => { const d = mul(sub(P[lo], mid(P[o], P[i])), 1); const s = add(mul(down, eyeW * 0.55), mul(d, 0.3)); return bar(add(P[o], s), add(P[i], s), 0.05); });
    const seen = bridge.share > 0.75 && Math.max(under[0].share, under[1].share) > 0.7 && Math.min(under[0].share, under[1].share) > 0.4;
    return seen ? { colour: colour([bridge, ...under].flatMap((b) => b.col)) } : null;
  }
}

// Hair touching the photo's edge goes on past it: a dome over the top, the same fall at the bottom.
function extend(f, w, h, m, pw, ph, fh, crown) {
  const runs = [];
  for (let x = m, s = -1; x <= m + pw; x++) { const on = x < m + pw && f[(m + 1) * w + x] > 0.5; if (on && s < 0) s = x; if (!on && s >= 0) { if (x - s > fh * 0.12) runs.push([s, x]); s = -1; } }
  // Cut off at the forehead: the hair on both sides of it is one head of hair.
  for (let i = 0; i + 1 < runs.length; i++) if (runs[i][1] < crown && runs[i + 1][0] > crown) runs.splice(i, 2, [runs[i][0], runs[i + 1][1]]);
  for (const [a, b] of runs) {
    const r = (b - a) / 2, c = (a + b) / 2, up = Math.min(m - 2, r * 0.5);
    for (let y = 0; y < up; y++) for (let x = a; x < b; x++) if (((x - c) / r) ** 2 + (y / up) ** 2 < 1) f[(m - y) * w + x] = 1;
  }
  for (let y = 0; y < m * 0.9; y++) for (let x = m; x < m + pw; x++) f[(m + ph + y) * w + x] = f[(m + ph - 2) * w + x];
  for (let y = m; y < m + ph; y++) for (let x = 0; x < m * 0.25; x++) { f[y * w + m - 1 - x] = f[y * w + m + 1]; f[y * w + m + pw + x] = f[y * w + m + pw - 2]; }
}

// Only the hair on this head: connected pieces that are big enough and start near its top.
function keepHead(f, w, h, crown, fh) {
  const id = new Int32Array(f.length), parts = [], q = [];
  for (let s = 0; s < f.length; s++) {
    if (id[s] || f[s] < 0.5) continue;
    const no = parts.length + 1; let size = 0, near = Infinity;
    id[s] = no; q.push(s);
    while (q.length) {
      const i = q.pop(), x = i % w, y = (i / w) | 0; size++;
      near = Math.min(near, Math.hypot(x - crown[0], y - crown[1]));
      for (const [j, ok] of [[i - 1, x > 0], [i + 1, x < w - 1], [i - w, y > 0], [i + w, y < h - 1]]) if (ok && !id[j] && f[j] >= 0.5) { id[j] = no; q.push(j); }
    }
    parts.push({ size, near });
  }
  const big = Math.max(0, ...parts.map((p) => p.size));
  for (let i = 0; i < f.length; i++) if (id[i]) { const p = parts[id[i] - 1]; if (p.size < 0.03 * big || p.near > 1.1 * fh) f[i] = 0; }
}

// Which way the hair falls, read from the photo (the direction of its streaks, by the structure
// tensor) and, where the photo shows none, combed from the crown; then locks drawn along it.
function combHair({ hair, L, w, h, P, fh, down, right, inPhoto, combed }) {
  const n = w * h, jx = new Float32Array(n), jy = new Float32Array(n), je = new Float32Array(n), Ls = Float32Array.from(L);
  blur(Ls, w, h, 1, 1);
  for (let y = 2; y < h - 2; y++) for (let x = 2; x < w - 2; x++) {
    const i = y * w + x;
    if (hair[i] < 0.75 || hair[i - 2] < 0.7 || hair[i + 2] < 0.7 || hair[i - 2 * w] < 0.7 || hair[i + 2 * w] < 0.7) continue;
    const gx = Ls[i + 1] - Ls[i - 1], gy = Ls[i + w] - Ls[i - w], e = Math.hypot(gx, gy);
    if (e < 0.05) continue;
    jx[i] = (gx * gx - gy * gy) / e; jy[i] = (2 * gx * gy) / e; je[i] = e;
  }
  const r = fh * 0.032;
  for (const a of [jx, jy, je]) blur(a, w, h, r, 2);
  const crown = add(P[10], mul(down, -0.2 * fh)), face = mid(P[10], P[152]);
  const comb = (p) => {
    const o = sub(p, crown), low = smooth(dot(sub(p, face), down) / fh, -0.45, 0.1);
    return unit(add(mul(unit(o), 1 - low * 0.9), mul(down, 0.35 + low)));
  };
  const flow = (p, ref) => {
    const c = combed && combed(p); if (c) return ref && dot(c, ref) < 0 ? mul(c, -1) : c;
    const i = Math.round(p[1]) * w + Math.round(p[0]), d = comb(p), coh = je[i] ? Math.hypot(jx[i], jy[i]) / je[i] : 0;
    const u = smooth(coh, 0.12, 0.5) * 1.6, e = Math.hypot(jx[i], jy[i]) || 1;
    const cx = (-jx[i] / e) * u + 0.55 * (d[0] * d[0] - d[1] * d[1]), cy = (-jy[i] / e) * u + 0.55 * 2 * d[0] * d[1];
    const t = Math.atan2(cy, cx) / 2, v = [Math.cos(t), Math.sin(t)];
    return dot(v, ref || d) < 0 ? mul(v, -1) : v;
  };
  const inside = (p, th = 0.5) => p[0] > 1 && p[1] > 1 && p[0] < w - 2 && p[1] < h - 2 && hair[Math.round(p[1]) * w + Math.round(p[0])] >= th;
  const tone = Float32Array.from(L); blur(tone, w, h, fh * 0.01, 1);
  const vals = [];
  for (let i = 0; i < n; i += 5) if (hair[i] > 0.8 && L[i]) vals.push(tone[i]);
  vals.sort((a, b) => a - b);
  const rank = (v) => { let a = 0, b = vals.length; while (a < b) { const c = (a + b) >> 1; if (vals[c] < v) a = c + 1; else b = c; } return a / Math.max(1, vals.length); };
  const rnd = random(7), step = fh * 0.022, locks = [], strays = [];
  const walk = (p0, len, sign, over = 0) => {
    const out = []; let p = p0, d = mul(flow(p0), sign), past = 0;
    for (let i = 0; i < len; i++) {
      if (inside(p)) { const f = flow(p, d); d = unit(add(mul(d, 0.45), f)); } else { past++; if (past > over) break; d = unit(add(d, mul(down, 0.06))); }
      p = add(p, mul(d, step)); out.push(p);
    }
    return out;
  };
  // Three layers, as a painter works: broad locks, narrower ones over them, single strands on top.
  const big = Math.sqrt(Math.max(1, (vals.length * 5) / (0.42 * fh * fh)));       // a lot of hair: the same number of locks, larger
  [[0.055, 24, 0.06], [0.042, 22, 0.026], [0.036, 20, 0.008]].forEach(([gap, len, wide], layer) => {
    const s = gap * fh * big;
    for (let y = s; y < h; y += s) for (let x = s; x < w; x += s) {
      const p = [x + (rnd() - 0.5) * s, y + (rnd() - 0.5) * s];
      if (!inside(p, 0.6)) { rnd(); continue; }
      const l = Math.round(len * (0.6 + 0.8 * rnd())), pts = [...walk(p, l >> 1, -1).reverse(), p, ...walk(p, l - (l >> 1), 1)];
      if (pts.length < (combed && combed(p) ? 15 : 9)) continue;
      const seen = pts.filter(inPhoto), t = seen.length ? seen.reduce((a, q) => a + rank(tone[Math.round(q[1]) * w + Math.round(q[0])]), 0) / seen.length : 0.45;
      locks.push({ pts, wide: wide * big * (0.7 + 0.6 * rnd()), tone: t, layer, r: rnd() });
    }
  });
  // Locks whose tips run past the edge, so the outline is hair and not the edge of a mask.
  const gap = fh * 0.03;
  for (let y = 2; y < h - 2; y += gap) for (let x = 2; x < w - 2; x += gap) {
    const p = [x + rnd() * gap, y + rnd() * gap];
    if (!inside(p, 0.5) || rnd() > (combed ? 0.25 : 0.7) || (combed && combed(p))) continue;
    const f = flow(p), away = unit(sub(p, face)), end = dot(f, away) > 0.55 && dot(sub(p, face), down) > 0, ahead = add(p, mul(unit(add(f, mul(away, end ? 0 : 0.2))), step * 3));
    if (inside(ahead, 0.5) || (dist(ahead, face) < 0.62 * fh && dot(sub(ahead, face), down) > -0.4 * fh)) continue;   // at the outer edge, not over the face
    const back = walk(p, 8, -1).reverse(), d = unit(add(f, mul(away, end ? 0 : 0.08))), n = (end ? 4 : 2) + Math.floor(rnd() * (end ? 4 : 2)), turn = (rnd() - 0.5) * (end ? 0.12 : 0.4);
    const tip = Array.from({ length: n }, (_, j) => add(p, add(mul(d, step * (j + 1)), mul([-d[1], d[0]], step * turn * (j + 1) ** 2 * 0.4))));
    strays.push({ pts: [...back, p, ...tip], wide: !combed && !end && rnd() > 0.35 ? 0.02 + 0.016 * rnd() : 0.006, r: rnd() });
  }
  return { locks, strays };
}
