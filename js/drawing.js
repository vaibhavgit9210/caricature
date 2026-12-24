// The caricaturist's drawing: every shape is built here, in the portrait, from the exaggerated
// landmarks and from study.js's notes on the photo (colours, how the hair falls, which lines the
// face has). Nothing is traced or filtered from the photo, so it is sharp at any size.
import { rgbFromLab, hex } from './color.js';
import { add, sub, mul, dot, dist, unit, lerp, mid, centroid, clamp, smooth, random, trace, path, fill, line, brush, curve } from './shapes.js';
import { JAW, EYES, BROWS, LIP_UP, LIP_LO, IN_UP, IN_LO, FOLDS, foreheadRow } from './landmarks.js';

const css = (c, a = 1) => { const [r, g, b] = rgbFromLab(...c).map((v) => Math.round(clamp(v, 0, 255))); return a < 1 ? `rgba(${r},${g},${b},${a})` : hex([r, g, b]); };
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
const tone = (c, dL, kC = 1, da = 0, db = 0) => [clamp(c[0] + dL, 3, 98), c[1] * kC + da, c[2] * kC + db];
const INK = [13, 7, 6];

function palette({ colours: c, light, beard }) {
  const s = c.skin, deep = s[0] < 50;                            // dark skin: shadows go down less, light goes up more
  const hair = c.hair || tone(c.skinMid, -34, 0.6);
  // Hair photographed in a dim room is darker than hair looks; lift it a little so its form shows.
  const h = [Math.max(hair[0], 13), clamp(hair[1], -6, 40), clamp(hair[2], -10, 50)];
  const cl = c.cloth || [46, -4, -14];
  return {
    light, skin: s, deep,
    shade: tone(s, deep ? -9 : -11, 1.1, 4, 4), core: tone(s, deep ? -17 : -23, 1.1, 8, 5), line: tone(s, deep ? -30 : -50, 0.75, 9, 4),
    glow: tone(s, deep ? 10 : 7, 0.95, 0, 3), shine: tone(s, deep ? 30 : 20, 0.45, 1, 2), red: tone(s, -7, 1, 19, 6),
    hair: h, hairs: [tone(h, -Math.min(12, h[0] * 0.6), 0.9), tone(h, -4), tone(h, 5), tone(h, 17, 0.9), tone(h, 34, 0.7, 0, h[0] < 25 ? -5 : 0)],
    brow: mix(tone(h, -8, 0.8), tone(s, -52, 0.6), h[0] > 45 ? 0.62 : 0.12),
    cloth: cl, cloths: [tone(cl, -22, 1.05), tone(cl, -11, 1.04), cl, tone(cl, 9, 0.95), tone(cl, 20, 0.85)],
    lips: [clamp(c.lips[0], s[0] - 32, s[0] - 7), clamp(c.lips[1] * 1.1, s[1] + 9, 42), clamp(c.lips[2], 4, 26)],
    iris: [clamp(c.iris[0] + 6, 14, 58), c.iris[1] * 1.25, c.iris[2] * 1.35],
    beard: beard.colour && mix(beard.colour, h, h[0] < s[0] - 18 ? 0.4 : 0),
  };
}

// How strongly to draw each line the photo shows. A face is symmetrical enough that a fold lost in
// the light on one side is drawn from the other.
function notes(st) {
  const k = (v, lo, hi) => smooth(v, lo, hi), pair = ([a, b], lo, hi) => [k(Math.max(a, 0.75 * b), lo, hi), k(Math.max(b, 0.75 * a), lo, hi)];
  return { ...st, lines: { smile: pair(st.lines.smile, 3, 13), corner: pair(st.lines.corner, 3, 12), bag: pair(st.lines.bag, 2.5, 9), forehead: st.lines.forehead.map((v) => k(v, 2, 7)) } };
}

// o: { study, mesh, irises, aus, push, tint, paper }. push: { emotion, weight } when the caricature
// adds that emotion's textbook cues (app.js CUES); tint: the backdrop's colour as #rrggbb.
export function drawCaricature(g, o) {
  const { mesh } = o, st = notes(o.study), C = palette(st), bold = o.bold ?? 1, W = mesh.outW, H = mesh.outH;
  const { P, place, wild } = remodel(expressive(mesh.outAfter, o.push, st.opens, bold), { ...o, bold, st, W, H });
  const down = unit(sub(P[152], P[10])), right = [down[1], -down[0]], fh = dist(P[10], P[152]), fw = dist(P[234], P[454]);
  const away = -C.light;                                         // the shadow side
  const go = (p, r, d) => add(p, add(mul(right, r * fh), mul(down, d * fh)));
  const pushAU = { Anger: { AU4: 0.9, AU7: 0.4 }, Surprise: { AU1: 0.8, AU2: 0.8 }, Fear: { AU1: 0.8 }, Sadness: { AU1: 0.75, AU15: 0.6 }, Happiness: { 'AU6/7': 0.6, AU12: 0.8 }, Disgust: { AU10: 0.8, AU4: 0.45 } }[o.push?.emotion] || {};
  const au = (id) => Math.max(o.aus?.[id]?.intensity ?? 0, (pushAU[id] ?? 0) * (o.push?.weight ?? 0));
  const eyes = o.irises.map((m, i) => { const [a, b] = [EYES[i].up[0], EYES[i].up[8]]; return { c: place.iris(m.c, i), r: m.r * eyeScale(bold) * (dist(P[a], P[b]) / (eyeScale(bold) * dist(mesh.outAfter[a], mesh.outAfter[b]))) }; });
  const lw = fh * 0.0085, ink = (pts, w = 1, a = 1, opt) => brush(g, pts, lw * w, css(C.line, a), opt);
  const pt = (ids) => ids.map((l) => P[l]);
  g.save();
  g.lineJoin = g.lineCap = 'round';

  backdrop();
  // Hair goes with the head. Below the mouth, where the portrait shrinks the body, it hangs straight
  // down instead of shrinking with the shoulders, and long hair ends in its tips above the picture's edge.
  const { chin: chin0, down: down0, fh: fh0 } = st.frame, hangs = -0.32, room = clamp((H * 0.985 - P[152][1]) / fh + 0.26, 0.4, 1.3);
  const long = st.fall - hangs, k0 = st.fall > 0.35 && long > room ? room / long : 1;
  const toOut = (p) => {
    const d = dot(sub(p, chin0), down0) / fh0 - hangs;
    if (d <= 0) return place(mesh.toPortrait(p));
    return add(place(mesh.toPortrait(sub(p, mul(down0, d * fh0)))), [0, d * fh * 0.92 * k0]);
  };
  const hair = st.hair.map((r) => r.map(toOut));
  const skull = head();
  if (st.back.length) { const c = css(C.hairs[0]); for (const r of st.back) fill(g, r.map(toOut), c); }
  body();
  st.ears.forEach((w, side) => { if (w && !st.tucked[side]) ear(side, w); });
  face();
  if (st.glasses) glasses();
  if (hair.length) hairdo();
  // Hair tucked behind an ear: the ear goes in front of it, up to the edge of the face.
  st.ears.forEach((w, side) => {
    if (!w || !st.tucked[side]) return;
    g.save(); g.beginPath(); g.rect(0, 0, W, H); trace(g, skull, true); g.clip('evenodd'); ear(side, w); g.restore();
  });
  g.restore();

  // ---------------------------------------------------------------- soft shading
  // Soft shapes are painted small and enlarged: their edges are meant to be soft, and it is quick.
  function soften(paint, clip, K = 4) {
    const c = Object.assign(document.createElement('canvas'), { width: Math.ceil(W / K), height: Math.ceil(H / K) }), q = c.getContext('2d', { willReadFrequently: true });
    q.scale(1 / K, 1 / K); q.lineCap = q.lineJoin = 'round';
    const FAR = W * 3;
    const blob = (pts, color, r) => { q.save(); q.shadowColor = color; q.shadowBlur = (r * 2) / K; q.shadowOffsetX = FAR / K; q.translate(-FAR, 0); fill(q, pts, '#000'); q.restore(); };
    const stroke = (pts, w, color, r) => { q.save(); q.shadowColor = color; q.shadowBlur = (r * 2) / K; q.shadowOffsetX = FAR / K; q.translate(-FAR, 0); brush(q, pts, w, '#000', { from: 0.3, to: 0.3 }); q.restore(); };
    paint(blob, stroke);
    g.save();
    if (clip) { g.beginPath(); for (const r of clip) trace(g, r, true); g.clip('evenodd'); }
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
    g.drawImage(c, 0, 0, c.width * K, c.height * K);
    g.restore();
  }
  function oval(c, rx, ry, turn = 0, n = 12) {
    return Array.from({ length: n }, (_, i) => { const a = (i / n) * Math.PI * 2, x = Math.cos(a) * rx, y = Math.sin(a) * ry; return go(c, (x * Math.cos(turn) - y * Math.sin(turn)) / fh, (x * Math.sin(turn) + y * Math.cos(turn)) / fh); });
  }

  // ---------------------------------------------------------------- behind the figure
  function backdrop() {
    g.fillStyle = o.paper; g.fillRect(0, 0, W, H);
    // One loose round of paint in the colour of the reading, brushed on: broad curved strokes, ragged
    // only where the brush lifts.
    const c = go(mid(P[10], P[152]), 0, 0.04), R = Math.min(W * 0.455, fh * 0.84), rnd = random(23);
    fill(g, Array.from({ length: 14 }, (_, i) => { const a = (i / 14) * Math.PI * 2, r = R * (0.985 + 0.03 * Math.sin(i * 2.3)); return [c[0] + Math.cos(a) * r, c[1] + Math.sin(a) * r]; }), o.tint);
    const sweep = (r, a, b, w, color, opt) => brush(g, Array.from({ length: 9 }, (_, i) => { const t = a + ((b - a) * i) / 8; return [c[0] + Math.cos(t) * r, c[1] + Math.sin(t) * r]; }), w, color, opt);
    for (let i = 0; i < 26; i++) { const a = rnd() * 6.28; sweep(R * (0.55 + 0.46 * rnd()), a, a + 0.5 + rnd(), R * (0.012 + 0.04 * rnd()), i % 2 ? `rgba(255,255,255,${0.05 + 0.1 * rnd()})` : `rgba(40,20,40,${0.02 + 0.04 * rnd()})`, { peak: 0.3 }); }
    for (const [a, l, d, w] of [[-2.6, 0.9, 1.05, 0.05], [-0.4, 0.75, 1.055, 0.045], [2.5, 0.6, 1.04, 0.035], [0.5, 0.35, 1.085, 0.02], [-1.75, 0.3, 1.075, 0.016]]) sweep(R * d, a, a + l, R * w, o.tint, { peak: 0.25, from: 0.5 });
  }

  // ---------------------------------------------------------------- body
  function body() {
    const chin = P[152], jw = dist(P[172], P[397]), nx = chin[0], base = Math.min(H * 0.86, chin[1] + fh * 0.2);
    const nw = clamp(jw * 0.33, fh * 0.15, fh * 0.26) * (1 - 0.3 * wild), sh = clamp(fw * (0.78 - 0.07 * bold) * (1 - 0.2 * wild), fh * (0.4 - 0.1 * wild), W * 0.43), top = chin[1] - fh * 0.2;
    // Neck: a column that widens into the shoulders, in the shade of the head.
    const neck = [[nx - nw, top], [nx - nw * 0.97, base - fh * 0.06], [nx - nw * 1.35, base + fh * 0.06], [nx - nw * 1.4, H], [nx + nw * 1.4, H], [nx + nw * 1.35, base + fh * 0.06], [nx + nw * 0.97, base - fh * 0.06], [nx + nw, top]];
    fill(g, neck, css(C.shade));
    soften((blob, stroke) => {
      blob([[nx - nw * 1.4, top], [nx + nw * 1.4, top], [nx + nw * 1.3, chin[1] + fh * 0.05], [nx, chin[1] + fh * 0.1], [nx - nw * 1.3, chin[1] + fh * 0.05]], css(C.core), fh * 0.025);
      stroke([[nx + away * nw * 0.95, chin[1]], [nx + away * nw * 1.1, H]], nw * 0.7, css(C.core, 0.8), fh * 0.03);
      stroke([[nx - away * nw * 0.55, chin[1] + fh * 0.1], [nx - away * nw * 0.4, base + fh * 0.05]], nw * 0.3, css(C.skin, 0.8), fh * 0.02);
    }, [neck]);
    for (const s of [-1, 1]) ink([[nx + s * nw * 0.72, base - fh * 0.09], [nx + s * nw * 0.5, base], [nx + s * nw * 0.16, base + fh * 0.07]], 0.9, 0.5);   // the two cords of the neck
    ink([[nx - nw, top], [nx - nw * 0.97, base - fh * 0.06], [nx - nw * 1.3, base + fh * 0.05]], 1.2, 0.9);
    ink([[nx + nw, top], [nx + nw * 0.97, base - fh * 0.06], [nx + nw * 1.3, base + fh * 0.05]], 1.2, 0.9);

    const deepV = st.neckline > 0.4, k = [...C.cloths], sy = base + fh * 0.1;
    const vy = deepV ? Math.min(H + 20, base + fh * clamp((st.neckline - 0.2) * 0.75, 0.2, 0.42)) : base + fh * 0.075, cw = nw * 1.28;
    const shoulder = (s) => [[nx + s * cw, base - fh * 0.035], [nx + s * (cw + (sh - cw) * 0.45), base + fh * 0.025], [nx + s * sh * 0.9, sy], [nx + s * sh * 1.04, sy + fh * 0.13], [nx + s * sh * 1.06, H + 60]];
    const neckCurve = deepV ? [[nx - cw, base - fh * 0.035], [nx - cw * 0.62, base + (vy - base) * 0.4], [nx, vy], [nx + cw * 0.62, base + (vy - base) * 0.4], [nx + cw, base - fh * 0.035]]
      : [[nx - cw, base - fh * 0.035], [nx - cw * 0.72, base + fh * 0.04], [nx, vy], [nx + cw * 0.72, base + fh * 0.04], [nx + cw, base - fh * 0.035]];
    const build = (q) => { q.beginPath(); trace(q, shoulder(-1).reverse(), false); if (deepV) neckCurve.forEach((p) => q.lineTo(...p)); else trace(q, neckCurve, false, false); trace(q, shoulder(1), false, false); q.closePath(); };
    build(g);
    const lg = g.createLinearGradient(nx - C.light * -sh, 0, nx + C.light * -sh, 0);
    lg.addColorStop(0, css(k[3])); lg.addColorStop(0.45, css(k[2])); lg.addColorStop(1, css(k[1]));
    g.fillStyle = lg; g.fill();
    g.save(); build(g); g.clip();
    soften((blob, stroke) => {
      stroke([[nx + away * sh * 1.02, sy], [nx + away * sh * 0.98, H]], sh * 0.42, css(k[0], 0.75), fh * 0.035);
      blob([[nx - nw * 1.9, base - fh * 0.05], [nx + nw * 1.9, base - fh * 0.05], [nx + nw * 1.5 + away * fh * 0.05, base + fh * 0.14], [nx, vy + fh * 0.07], [nx - nw * 1.5 + away * fh * 0.05, base + fh * 0.14]], css(k[0], 0.7), fh * 0.03);
      stroke([[nx - away * cw * 1.3, base + fh * 0.03], [nx - away * sh * 0.86, sy + fh * 0.02]], fh * 0.05, css(k[4], 0.75), fh * 0.018);
    });
    // Folds: from the armpits and the collar.
    for (const s of [-1, 1]) {
      const f = (a, b, c, w, col, al) => brush(g, [[nx + s * a[0] * sh, base + a[1] * fh], [nx + s * b[0] * sh, base + b[1] * fh], [nx + s * c[0] * sh, base + c[1] * fh]], fh * w, css(col, al));
      f([0.86, 0.56], [0.76, 0.34], [0.8, 0.19], 0.02, k[0], 0.9); f([0.7, 0.42], [0.72, 0.3], [0.79, 0.22], 0.012, k[0], 0.6);
      f([0.77, 0.3], [0.73, 0.6], [0.74, 1.1], 0.016, k[0], 0.85);
      f([0.5, 0.1], [0.42, 0.2], [0.24, 0.27], 0.012, k[0], 0.45);
    }
    g.restore();
    for (const s of [-1, 1]) brush(g, shoulder(s), lw * 1.5, css(tone(C.cloth, -42, 0.9)), { from: 0.5, to: 1 });
    // Collar.
    if (deepV) {
      for (const s of [-1, 1]) {
        const a = [nx + s * cw * 0.9, base - fh * 0.075], tip = [nx + s * cw * 1.28, base + fh * 0.17], in0 = [nx + s * cw * 0.3, base + (vy - base) * 0.72];
        const flap = [a, [nx + s * cw * 1.45, base - fh * 0.005], tip, in0];
        g.beginPath(); g.moveTo(...a); g.quadraticCurveTo(nx + s * cw * 1.35, base - fh * 0.05, ...flap[1]); g.lineTo(...tip); g.lineTo(...in0); g.quadraticCurveTo(nx + s * cw * 0.72, base + fh * 0.03, ...a); g.closePath();
        g.fillStyle = css(s === C.light ? k[4] : k[2]); g.fill();
        g.strokeStyle = css(tone(C.cloth, -42, 0.8)); g.lineWidth = lw * 0.8; g.stroke();
      }
      brush(g, [[nx, vy], [nx + 2, H + 40]], lw * 0.9, css(tone(C.cloth, -38, 0.8)), { from: 1, to: 1, per: 0 });
    } else {
      const band = fh * 0.048, low = neckCurve.map((p, i) => add(p, [[-0.35, 0.5], [-0.35, 0.85], [0, 1], [0.35, 0.85], [0.35, 0.5]][i].map((v) => v * band)));
      g.beginPath(); trace(g, neckCurve, false); trace(g, [...low].reverse(), false, false); g.closePath(); g.fillStyle = css(k[1]); g.fill();
      const a = curve(neckCurve, 9), b = curve(low, 9);
      a.forEach((p, i) => brush(g, [p, b[i]], lw * 0.55, css(i % 2 ? k[0] : k[3], 0.7), { from: 0.8, to: 0.8, per: 0 }));
      brush(g, low, lw * 0.9, css(tone(C.cloth, -36, 0.9)), { from: 0.4, to: 0.4 });
      brush(g, neckCurve, lw * 1.1, css(tone(C.cloth, -40, 0.9)), { from: 0.5, to: 0.5 });
    }
  }

  // ---------------------------------------------------------------- head
  // The jaw and cheeks from the landmarks, closed over the top by the skull (under the hair, or bare).
  function head() {
    const top = [356, 389, 251, 284, 332, 297, 338, 10, 109, 67, 103, 54, 21, 162, 127], c = mid(P[234], P[454]);
    const up = hair.length ? clamp(st.top * 0.6, 0.17, 0.2) : clamp(st.top, 0.06, 0.4) * 1.05;
    const dirs = top.map((l, i) => { const s = Math.sin(((i + 1) / 16) * Math.PI); return add(mul(unit(sub(P[l], c)), 0.035 * s), mul(down, -up * s * s)); });
    let reach = dirs.map((d) => Math.hypot(...d));
    if (hair.length) {                                           // as far as the middle of the hair above each point, so neither shows a gap or a bald rim
      const q = new Path2D(); for (const r of hair) { r.forEach((p, i) => (i ? q.lineTo(...p) : q.moveTo(...p))); q.closePath(); }
      const found = top.map((l, i) => { const d = unit(dirs[i]); let a = -1, b = -1; for (let s = 0; s < 0.75; s += 0.01) { const on = g.isPointInPath(q, ...add(P[l], mul(d, s * fh)), 'evenodd'); if (on && a < 0) a = s; if (a >= 0 && !on) { b = s; break; } } return a < 0 || b < 0 ? null : a + 0.5 * (b - a); });
      reach = reach.map((v, i) => { const near = [found[i - 1], found[i], found[i], found[i + 1]].filter((x) => x != null); return found[i] == null ? v : near.reduce((s, x) => s + x, 0) / near.length; });
    }
    return [...pt(JAW), ...top.map((l, i) => add(P[l], mul(unit(dirs[i]), reach[i] * fh)))];
  }

  function ear(side, w) {
    const s = side ? 1 : -1, top = P[side ? 356 : 127], bot = P[side ? 361 : 132], full = w * fh * (1.35 + 0.3 * bold + 0.5 * wild);
    let wide = full;
    const e = (x, y) => add(lerp(top, bot, y), mul(right, s * x * wide));
    // Behind hanging hair, an ear stays behind it: no sliver on the far side.
    if (hair.length && !st.tucked[side]) {
      const q = new Path2D(); for (const r of hair) { r.forEach((p, i) => (i ? q.lineTo(...p) : q.moveTo(...p))); q.closePath(); }
      const under = (p) => g.isPointInPath(q, ...p, 'evenodd');
      if ([0.4, 0.6, 0.8].some((x) => under(e(x, 0.2)))) while (wide > full * 0.55 && ![[0.9, -0.1], [1.16, 0.14], [1.04, 0.45]].every(([x, y]) => under(e(x, y)) || y > 0.3 && !under(e(0.6, y)))) wide *= 0.94;
    }
    const rim = [e(-0.5, 0.02), e(0.25, -0.12), e(0.85, -0.1), e(1.12, 0.14), e(1.0, 0.45), e(0.72, 0.72), e(0.5, 0.98), e(0.12, 1.02), e(-0.5, 0.86)];
    fill(g, rim, css(s === C.light ? mix(C.skin, C.red, 0.35) : mix(C.shade, C.red, 0.4)));
    soften((blob, stroke) => {
      blob([e(0.1, 0.12), e(0.7, 0.06), e(0.82, 0.3), e(0.55, 0.6), e(0.1, 0.7)], css(C.core, 0.75), fh * 0.012);
      stroke([e(0.35, -0.04), e(0.95, 0.02), e(0.98, 0.34)], fh * 0.014, css(C.glow, s === C.light ? 0.9 : 0.4), fh * 0.004);
      blob([e(0.2, 0.84), e(0.48, 0.82), e(0.4, 0.95), e(0.18, 0.97)], css(C.glow, 0.6), fh * 0.008);
    }, [rim]);
    ink([e(0.15, 0.1), e(0.62, 0.05), e(0.82, 0.22), e(0.66, 0.5), e(0.42, 0.68)], 1.1, 0.8);
    ink([e(0.12, 0.34), e(0.42, 0.28), e(0.45, 0.5), e(0.16, 0.62)], 1.3, 0.75);
    ink(rim.slice(0, -1), 1.5, 1, { from: 0.4, to: 0.3 });
  }

  function face() {
    const c = mid(P[234], P[454]);
    path(g, skull);
    const lg = g.createLinearGradient(...go(c, C.light * 0.42, -0.35), ...go(c, -C.light * 0.42, 0.35));
    lg.addColorStop(0, css(C.glow)); lg.addColorStop(0.42, css(C.skin)); lg.addColorStop(1, css(mix(C.skin, C.shade, 0.5)));
    g.fillStyle = lg; g.fill();

    const smile = clamp(Math.max(au('AU12'), au('AU14') * 0.4)), squint = au('AU6/7'), frown = au('AU4') * (1 - smooth(smile, 0.25, 0.6)), open = dist(P[13], P[14]) / dist(P[61], P[291]);
    const A = away < 0 ? 0 : 1, sgn = (i) => (i ? 1 : -1);
    const rimAt = (l, t) => lerp(P[l], P[4], t);                 // a point t of the way from the outline to the nose
    soften((blob, stroke) => {
      // The side plane of the head turns away from the light: temple, cheekbone, hollow, jaw.
      const S = A ? [251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 152] : [21, 162, 127, 234, 93, 132, 58, 172, 136, 150, 149, 176, 152];
      const depth = [0.22, 0.23, 0.2, 0.13, 0.17, 0.27, 0.32, 0.3, 0.26, 0.22, 0.18, 0.14, 0.06];
      blob([...S.map((l) => rimAt(l, -0.15)), ...S.map((l, i) => rimAt(l, depth[i])).reverse()], css(C.shade), fh * 0.028);
      blob([...S.slice(3).map((l) => rimAt(l, -0.15)), ...S.slice(3).map((l, i) => rimAt(l, depth[i + 3] * 0.42)).reverse()], css(C.core, 0.8), fh * 0.024);
      const Q = A ? [127, 234, 93, 132, 58, 172, 136, 150, 149, 176, 152] : [356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 152];
      blob([...Q.map((l) => rimAt(l, -0.1)), ...Q.map((l, i) => rimAt(l, [0.05, 0.03, 0.05, 0.09, 0.12, 0.13, 0.12, 0.1, 0.09, 0.07, 0.04][i])).reverse()], css(C.shade, 0.85), fh * 0.02);
      // Forehead, turning up into the hair.
      stroke([go(P[54], 0, -0.04), go(P[67], 0, -0.05), go(P[10], 0, -0.05), go(P[297], 0, -0.05), go(P[284], 0, -0.04)], fh * 0.1, css(C.shade, 0.75), fh * 0.035);
      // Blood under the skin: cheeks, nose, chin.
      for (const l of [50, 280]) blob(oval(lerp(P[l], P[l === 50 ? 205 : 425], 0.55), fh * 0.1, fh * 0.07), css(C.red, 0.5 + 0.25 * smile), fh * 0.035);
      blob(oval(P[4], fh * 0.075, fh * 0.055), css(C.red, 0.55), fh * 0.025);
      blob(oval(P[199], fh * 0.06, fh * 0.035), css(C.red, 0.3), fh * 0.025);
      // Eye sockets: under the brow, deepest beside the nose.
      EYES.forEach((e, i) => {
        const f = pt(e.fold), b = pt(BROWS[i][1]);
        blob([...b.map((p, j) => lerp(p, f[j * 2], 0.3)), ...[...f].reverse()], css(C.shade, i === A ? 1 : 0.85), fh * 0.014);
        blob([lerp(P[i ? 285 : 55], P[6], 0.12), lerp(P[e.up[8]], P[6], 0.55), P[e.up[8]], f[7], b[4]], css(C.core, 0.7 + 0.3 * frown), fh * 0.014);
        const bag = pt(e.bag), t = Math.max(st.lines.bag[i], 0.25);
        blob([...pt(e.lo).slice(1), ...bag.slice(1).reverse()], css(C.shade, 0.35 + 0.6 * t), fh * 0.01);
      });
      // Nose: the plane away from the light, the wings, the shadow it drops on the lip.
      const al = [129, 358], ba = [98, 327];
      blob([lerp(P[168], P[A ? 362 : 133], 0.35), lerp(P[6], P[al[A]], 0.12), lerp(P[5], P[al[A]], 0.42), P[al[A]], go(P[al[A]], sgn(A) * 0.02, -0.03), lerp(P[A ? 362 : 133], P[6], 0.25)], css(C.shade), fh * 0.012);
      blob([lerp(P[5], P[al[A]], 0.5), lerp(P[4], P[al[A]], 0.55), P[ba[A]], go(P[al[A]], sgn(A) * 0.012, 0), go(P[al[A]], 0, -0.045)], css(C.core, 0.7), fh * 0.01);
      blob([P[ba[0]], P[2], P[ba[1]], go(P[al[1]], 0.01, 0.01), lerp(P[2], P[0], 0.55), go(P[al[0]], -0.01, 0.01)], css(C.core, 0.7), fh * 0.012);
      // Around the mouth.
      stroke([lerp(P[164], P[0], 0.1), lerp(P[164], P[0], 0.8)], fh * 0.03, css(C.shade, 0.7), fh * 0.008);
      const u = P[17], lipH = Math.max(dist(P[14], P[17]), fh * 0.03);
      blob([go(P[84], -0.02, 0.008), go(u, 0, 0.004), go(P[314], 0.02, 0.008), go(u, 0.04, lipH / fh * 0.8), go(u, 0, lipH / fh * 1.05), go(u, -0.04, lipH / fh * 0.8)], css(C.core, 0.7), fh * 0.012);
      // Smile lines.
      FOLDS.smile.forEach((ids, i) => {
        const k = clamp(Math.max(st.lines.smile[i] * 0.9, smile * 0.95, au('AU10') * 0.8));
        if (k > 0.1) stroke(pt(ids).slice(0, 4).map((p) => go(p, sgn(i) * -0.012, 0.004)), fh * 0.05, css(C.core, 0.75 * k), fh * 0.012);
      });
      // Light: forehead, cheekbones, bridge, chin.
      const hi = (p, rx, ry, a, r, t) => blob(oval(p, fh * rx, fh * ry, t), css(C.shine, a), fh * r);
      hi(go(lerp(P[151], P[C.light > 0 ? 299 : 69], 0.5), 0, -0.01), 0.1, 0.035, 0.55, 0.03, C.light * 0.15);
      hi(P[C.light > 0 ? 347 : 118], 0.05, 0.022, 0.75, 0.014, -C.light * 0.45);
      hi(P[C.light > 0 ? 118 : 347], 0.035, 0.016, 0.35, 0.014, C.light * 0.45);
      hi(go(P[199], C.light * 0.015, -0.01), 0.035, 0.018, 0.45, 0.014);
      if (smile > 0.3) for (const l of [205, 425]) hi(go(P[l], C.light * 0.015, -0.045), 0.04, 0.022, 0.6 * smile, 0.014);
    }, [skull]);

    paintOver(skull);
    if (Math.max(st.beard.jaw, st.beard.chin) > 0.4) beard();
    g.save(); path(g, skull); g.clip(); wrinkles(smile, squint, frown); g.restore();   // no crease runs off the face
    nose();
    lips(open, smile);
    EYES.forEach((e, i) => eye(e, i));
    BROWS.forEach((b, i) => brow(b, i));

    // The outline: heavy under the chin and on the shadow side, thin where the light is.
    const jaw = pt(JAW);
    for (const side of [[454, 356, 389, 251], [234, 127, 162, 21]]) ink(side.map((l) => (l === 454 || l === 234 ? P[l] : skull[JAW.length + [356, 389, 251, 284, 332, 297, 338, 10, 109, 67, 103, 54, 21, 162, 127].indexOf(l)])), 1.5, 1, { from: 0.7, to: 0.7 });
    ink(jaw, 2.5, 1, { from: 0.3, to: 0.3, peak: A ? 0.6 : 0.4 });
    if (!hair.length) ink([P[454], ...skull.slice(JAW.length), P[234]], 1.6, 1, { from: 0.6, to: 0.6 });
  }

  // Brush marks: short strokes that follow the form, each in the colour already under it, a touch
  // lighter or darker. They turn smooth shading into paint.
  function paintOver(ring) {
    const K = 6, c = Object.assign(document.createElement('canvas'), { width: Math.ceil(W / K), height: Math.ceil(H / K) }), q = c.getContext('2d', { willReadFrequently: true });
    q.drawImage(g.canvas, 0, 0, c.width, c.height);
    const d = q.getImageData(0, 0, c.width, c.height).data, rnd = random(77), xs = ring.map((p) => p[0]), ys = ring.map((p) => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), o0 = P[5];
    const q0 = new Path2D(); ring.forEach((p, i) => (i ? q0.lineTo(...p) : q0.moveTo(...p))); q0.closePath();
    g.save(); path(g, ring); g.clip();
    for (let i = 0; i < 520; i++) {
      const p = [x0 + rnd() * (x1 - x0), y0 + rnd() * (y1 - y0)], k = ((Math.floor(p[1] / K) * c.width) + Math.floor(p[0] / K)) * 4;
      if (d[k + 3] < 255) continue;
      const r = sub(p, o0), t = unit(add([-r[1], r[0]], mul(down, fh * 0.12 * (rnd() - 0.3)))), inFace = g.isPointInPath(q0, ...add(p, mul(unit(r), K * 2))), len = fh * (0.035 + 0.05 * rnd()), j = (rnd() - 0.5) * 20;
      const bend = mul(unit(r), len * 0.12);
      if (inFace) brush(g, [sub(p, mul(t, len)), add(p, bend), add(p, mul(t, len))], fh * (0.012 + 0.022 * rnd()), `rgba(${[0, 1, 2].map((v) => Math.round(clamp(d[k + v] + j, 0, 255))).join()},${0.35 + 0.3 * rnd()})`, { from: 0.5, to: 0.2, per: 4 });
    }
    g.restore();
  }

  function wrinkles(smile, squint, frown) {
    // Forehead: from the photo's own lines, or raised brows.
    const lift = Math.max(au('AU1'), au('AU2'));
    [0.3, 0.5, 0.7].forEach((t, j) => {
      const k = clamp(Math.max(st.lines.forehead[j] * 0.9, (lift - 0.35) * 1.3 * (1 - j * 0.15)));
      if (k < 0.15) return;
      const row = foreheadRow(P, t).map((p, i) => go(p, 0, 0.006 * Math.sin(i * 2.1 + j * 1.3) + (au('AU1') > au('AU2') + 0.15 ? -0.012 * (3 - Math.abs(i - 3)) : 0)));
      brush(g, row.slice(j ? 1 : 0, j ? 6 : 7).map((p) => go(p, 0, 0.007)), lw * 1.6, css(C.glow, 0.5 * k), {});
      ink(row.slice(j ? 1 : 0, j ? 6 : 7), 1.25, 0.65 * k);
    });
    // Frown: two furrows between the brows and a fold across the bridge.
    if (frown > 0.25) {
      for (const s of [-1, 1]) {
        const b = P[s > 0 ? 285 : 55];
        ink([go(b, -s * 0.004, 0.022), go(lerp(b, P[9], 0.4), 0, -0.012), go(lerp(b, P[9], 0.45), s * 0.004, -0.065)], 1.9, clamp(frown * 1.1), { peak: 0.35 });
        ink([go(P[9], s * 0.012, 0.01), go(P[9], s * 0.01, -0.035)], 1, frown * 0.6);
      }
      if (frown > 0.5) ink([lerp(P[168], P[133], 0.42), go(P[168], 0, 0.006), lerp(P[168], P[362], 0.42)], 1.1, 0.7);
    }
    if (au('AU10') > 0.35 && smile < 0.3) for (const s of [-1, 1]) ink([lerp(P[6], P[s > 0 ? 362 : 133], 0.5), go(P[6], s * 0.012, 0.012), go(P[197], s * 0.02, -0.005)], 1, 0.7);
    FOLDS.smile.forEach((ids, i) => {
      const k = clamp(Math.max(st.lines.smile[i] * 0.95, smile * 0.9, au('AU10') * 0.8));
      if (k < 0.18) return;
      const s = i ? 1 : -1, end = k > 0.55 ? 4 : 3, corner = P[i ? 291 : 61];
      let f = pt(ids);
      const wing = P[ids[0]], out = (p, q) => (s * dot(sub(p, q), right)) / fh, far = dot(sub(corner, wing), down) / fh;
      if (out(f[1], wing) < 0.025 || f.slice(2).some((p) => out(p, corner) < 0.03)) {   // pushed into the nose or the mouth: drawn around them instead
        const side = JAW.filter((l) => (P[l][0] - P[4][0]) * s > 0), h = (l) => Math.abs(dot(sub(P[l], corner), down)), rim = P[side.reduce((x, l) => (h(l) < h(x) ? l : x))];
        const room = clamp(out(rim, corner) * 0.5, 0.012, 0.045), a = go(wing, s * 0.03, -0.01), e = go(corner, s * room, -0.015);
        f = far < 0.1 ? [wing, a, add(lerp(a, e, 0.28), mul(down, -0.012 * fh)), lerp(a, e, 0.5)] : [wing, a, go(lerp(a, e, 0.5), s * 0.016, -0.012), e, go(corner, s * room * 0.95, 0.05)];
      }
      ink([go(f[0], s * 0.008, -0.022), ...f.slice(1, end + 1)], 2.1 * k + 0.4, 0.35 + 0.6 * k, { peak: 0.4 });
      if (smile > 0.6 && wild < 0.5) ink([go(corner, s * 0.045, -0.035), go(corner, s * 0.058, 0), go(corner, s * 0.045, 0.04)], 1.1, 0.6);
    });
    FOLDS.corner.forEach((ids, i) => {
      const k = clamp(Math.max(st.lines.corner[i] * 0.9, (au('AU15') - 0.2) * 1.1));
      if (k > 0.2 && smile < 0.4) { const s = i ? 1 : -1, c = P[ids[0]]; ink([go(c, s * 0.03, 0.03), go(c, s * 0.046, 0.062), go(c, s * 0.04, 0.1)], 1.6 * k + 0.3, 0.7 * k, { peak: 0.4 }); }
    });
    EYES.forEach((e, i) => {
      const s = i ? 1 : -1, k = st.lines.bag[i], b = pt(e.bag), c = P[e.up[0]];
      if (k > 0.25) { ink(b.slice(1, 8).reverse(), 1.3 * k + 0.4, 0.7 * k, { peak: 0.35 }); if (k > 0.6) ink(b.slice(2, 7).reverse().map((p, j) => go(p, 0, -0.014 - 0.002 * j)), 0.9, 0.45 * k, { peak: 0.35 }); }
      if (squint > 0.45) for (const a of [-0.42, -0.05, 0.34]) ink([go(c, s * 0.03, a * 0.03), go(c, s * 0.055, a * 0.055 - 0.004), go(c, s * (0.088 - Math.abs(a) * 0.02), a * 0.11)], 1.1, clamp(squint) * 0.8);
    });
  }

  function nose() {
    const A = away < 0 ? 0 : 1, wing = [129, 358], base = [98, 327], tip = P[4], s = A ? 1 : -1, w = dist(P[129], P[358]);
    // The bridge: one stroke on the shadow side, from the brow, fading before the wing.
    const lined = clamp(Math.max(au('AU12'), au('AU6/7'))) > 0.45;   // a laugh has its own lines up here
    ink([...(lined ? [] : [lerp(P[168], P[A ? 362 : 133], 0.38)]), lerp(P[6], P[wing[A]], 0.26), lerp(P[195], P[wing[A]], 0.3), lerp(P[5], P[wing[A]], 0.4)], lined ? 1 : 1.4, lined ? 0.45 : 0.65, { peak: lined ? 0.5 : 0.25 });
    // Ball of the nose.
    ink([lerp(P[5], P[wing[A]], 0.52), lerp(tip, P[wing[A]], 0.52), lerp(P[1], P[base[A]], 0.62), lerp(P[1], P[2], 0.75), lerp(P[1], P[base[1 - A]], 0.4)], 1.2, 0.55, { peak: 0.6 });
    for (const i of [0, 1]) {
      const q = i ? 1 : -1, W0 = P[wing[i]], B0 = P[base[i]];
      const nc = lerp(B0, P[2], 0.42), nr = dist(B0, P[2]) * 0.36;
      g.fillStyle = css(mix(C.line, INK, 0.55)); path(g, [go(nc, (-q * nr) / fh, 0.002), go(nc, (-q * nr * 0.2) / fh, (-nr * 0.42) / fh), go(nc, (q * nr * 0.95) / fh, (-nr * 0.3) / fh), go(nc, (q * nr * 0.7) / fh, (nr * 0.16) / fh)]); g.fill();
      ink([go(lerp(P[i ? 279 : 49], W0, 0.8), q * 0.02, -0.03), go(W0, q * 0.026, -0.004), go(lerp(W0, B0, 0.5), q * 0.026, 0.012), go(B0, q * 0.006, 0.01), lerp(B0, P[2], 0.3)], 1.8, 0.9, { peak: 0.5 });
    }
    // Light on the tip and down the bridge.
    const L = C.light, br = [lerp(P[168], P[6], 0.5), P[197], P[5]].map((p) => go(p, L * 0.006, 0));
    brush(g, br, w * 0.1, css(C.shine, 0.5));
    const t = go(tip, L * 0.018, -0.008);
    g.fillStyle = css(C.shine, 0.55); path(g, oval(t, w * 0.13, w * 0.09, -L * 0.3)); g.fill();
    g.fillStyle = css([97, 0, 3], 0.85); path(g, oval(go(t, L * 0.004, -0.003), w * 0.055, w * 0.035, -L * 0.3)); g.fill();
  }

  function lips(open, smile) {
    const up = pt(LIP_UP), lo = pt(LIP_LO), iu = pt(IN_UP), il = pt(IN_LO), mw = dist(P[61], P[291]), gap = dist(P[13], P[14]);
    const Lp = C.lips, dark = tone(Lp, -13, 1.05, 2), hi = tone(Lp, 16, 0.8);
    const vg = (a, b, stops) => { const q = g.createLinearGradient(...a, ...b); stops.forEach(([t, c]) => q.addColorStop(t, css(c))); return q; };
    if (open > 0.05) {
      const hole = [...iu, ...[...il].reverse().slice(1, -1)];
      g.save(); path(g, hole); g.clip();
      g.fillStyle = vg(P[13], P[14], [[0, [10, 16, 9]], [1, [24, 30, 16]]]); g.fillRect(0, 0, W, H);
      if (gap > mw * 0.22) {                                     // tongue
        const t = go(P[14], 0, (-gap * 0.12) / fh);
        fill(g, oval(go(t, 0, (gap * 0.14) / fh), mw * 0.27, gap * 0.32), css([46, 38, 20])); fill(g, oval(go(t, -0.015 * away, (gap * 0.04) / fh), mw * 0.15, gap * 0.1), css([62, 32, 17], 0.7));
        brush(g, [go(t, 0, (-gap * 0.1) / fh), go(t, 0, (gap * 0.3) / fh)], lw * 0.9, css([34, 34, 18], 0.8));
      }
      if (st.teeth > 0.12 || smile > 0.6) {
        teeth(iu, 1, Math.min(gap * 0.52, mw * 0.17), 8);
        if (gap > mw * 0.34 && st.teeth > 0.3) teeth(il, -1, Math.min(gap * 0.17, mw * 0.07), 8);
      }
      g.lineWidth = gap * 0.16; g.strokeStyle = css([8, 14, 8], 0.4); path(g, iu, false); g.stroke();
      g.restore();
    }
    fill(g, [...lo, ...[...il].reverse()], vg(P[14], P[17], [[0, dark], [0.45, Lp], [0.8, tone(Lp, 4)], [1, dark]]));
    fill(g, [...up, ...[...iu].reverse()], vg(P[0], P[13], [[0, tone(Lp, -4)], [1, dark]]));
    // Shine on the lower lip, broken by its creases.
    const lh = dist(P[14], P[17]);
    if (lh > fh * 0.018) {
      const y = 0.45, a = lerp(P[178], P[181], y), m0 = lerp(P[14], P[17], y), b = lerp(P[402], P[405], y);
      brush(g, [a, m0, b], lh * 0.36, css(hi, 0.75)); brush(g, [lerp(a, m0, C.light > 0 ? 0.9 : 0.25), lerp(m0, b, C.light > 0 ? 0.75 : 0.1)], lh * 0.17, css([95, 6, 5], 0.75));
      for (const t of [0.3, 0.42, 0.58, 0.7]) { const i = Math.round(t * 10); brush(g, [lerp(il[i], lo[i], 0.12), lerp(il[i], lo[i], 0.8)], lw * 0.45, css(dark, 0.6), { per: 0 }); }
    }
    ink([...up], 0.9, 0.55, { from: 0.3, to: 0.3 });
    ink(lo.slice(2, 9), 1.3, 0.6);
    const seam = css(mix(C.line, INK, 0.5));
    if (open > 0.05) { brush(g, iu, lw * 1.2, seam, { from: 0.6, to: 0.6 }); brush(g, il, lw * 0.9, seam, { from: 0.6, to: 0.6 }); } else brush(g, iu.map((p, i) => lerp(p, il[i], 0.5)), lw * 2, seam, { from: 0.5, to: 0.5 });
    // Corners tuck up in a smile, down in a frown.
    const turn = clamp((smile - au('AU15')) * 1.5, -1, 1);
    for (const s of [-1, 1]) { const p = P[s > 0 ? 291 : 61]; ink([lerp(p, P[s > 0 ? 308 : 78], 0.5), p, go(p, s * 0.02, -0.016 * turn), go(p, s * 0.026, -0.034 * turn)], 1.5, 0.85, { from: 0.4, peak: 0.3 }); }
  }

  // A row of teeth along the lip `edge`: one light shape, notched between the teeth.
  function teeth(edge, dir, tall, n) {
    const e = curve(edge, 6), at = (t) => { const x = clamp(t) * (e.length - 1), i = Math.min(e.length - 2, Math.floor(x)); return lerp(e[i], e[i + 1], x - i); }, big = [0.62, 0.72, 0.86, 1, 1, 0.86, 0.72, 0.62], sum = big.reduce((a, b) => a + b);
    g.save();
    fill(g, [at(0.06), ...Array.from({ length: 7 }, (_, i) => go(at(0.12 + (0.76 * i) / 6), 0, (dir * tall * 0.7) / fh)), at(0.94), go(at(0.5), 0, -0.05 * dir)], css([50, 12, 14]));
    let x = 0.09;
    for (let i = 0; i < n; i++) {
      const w = (0.82 * big[i]) / sum, y = (dir * tall * (0.6 + 0.4 * big[i])) / fh, a = at(x + w * 0.04), b = at(x + w * 0.96), side = Math.abs(i - (n - 1) / 2) / n;
      const q = g.createLinearGradient(...a, ...go(a, 0, y));
      q.addColorStop(0, css([84 - 34 * side, 2 + 6 * side, 9])); q.addColorStop(0.45, css([95 - 30 * side, 0, 5 + 8 * side])); q.addColorStop(1, css([91 - 30 * side, 1, 6 + 8 * side]));
      g.fillStyle = q; g.beginPath();
      const p = [go(a, 0, -0.03 * dir), go(a, 0, y * 0.72), go(a, 0, y), go(lerp(a, b, 0.5), 0, y * 1.02), go(b, 0, y), go(b, 0, y * 0.72), go(b, 0, -0.03 * dir)];
      g.moveTo(...p[0]); g.lineTo(...p[1]); g.quadraticCurveTo(...p[2], ...p[3]); g.quadraticCurveTo(...p[4], ...p[5]); g.lineTo(...p[6]); g.closePath(); g.fill();
      x += w;
    }
    g.restore();
  }

  function eye(e, i) {
    const up = pt(e.up), lo = pt(e.lo), shape = [...up, ...[...lo].reverse().slice(1, -1)], ew = dist(up[0], up[8]), h = dist(P[e.up[4]], P[e.lo[4]]), s = i ? 1 : -1;
    const shutEye = h < ew * 0.07;
    if (!shutEye) {
      g.save(); path(g, shape); g.clip();
      const wg = g.createLinearGradient(...up[4], ...lo[4]);
      wg.addColorStop(0, css([66, 3, 6])); wg.addColorStop(0.4, css([90, 1, 4])); wg.addColorStop(1, css([84, 4, 5]));
      g.fillStyle = wg; g.fillRect(0, 0, W, H);
      fill(g, oval(go(up[8], s * 0.004, 0.002), ew * 0.075, ew * 0.05), css([62, 24, 14]));   // tear duct
      const m = eyes[i], r = m.r * 1.1, c = add(m.c, mul(down, -r * 0.06));
      const ig = g.createRadialGradient(...add(c, [0, r * 0.35]), r * 0.1, ...c, r);
      ig.addColorStop(0, css(tone(C.iris, 24, 1.25))); ig.addColorStop(0.55, css(tone(C.iris, 8, 1.15))); ig.addColorStop(0.86, css(tone(C.iris, -6))); ig.addColorStop(1, css([8, 2, 2]));
      g.fillStyle = ig; g.beginPath(); g.arc(...c, r, 0, 7); g.fill();
      for (let a = 0.3; a < 6.2; a += 0.33) brush(g, [add(c, mul([Math.cos(a), Math.sin(a)], r * 0.42)), add(c, mul([Math.cos(a + 0.05), Math.sin(a + 0.05)], r * 0.84))], r * 0.07, css(tone(C.iris, 34, 1.1), a < Math.PI ? 0.55 : 0.15), { per: 0 });
      g.fillStyle = '#0a0605'; g.beginPath(); g.arc(...c, r * 0.43, 0, 7); g.fill();
      g.lineWidth = Math.max(h * 0.42, ew * 0.07); g.strokeStyle = 'rgba(30,12,8,.32)'; path(g, up, false); g.stroke();   // the lid's shadow
      g.fillStyle = 'rgba(255,255,255,.95)'; g.beginPath(); g.ellipse(...add(c, [C.light * r * 0.36, -r * 0.34]), r * 0.23, r * 0.19, 0, 0, 7); g.fill();
      g.fillStyle = 'rgba(255,255,255,.45)'; g.beginPath(); g.arc(...add(c, [-C.light * r * 0.4, r * 0.42]), r * 0.1, 0, 7); g.fill();
      g.restore();
      brush(g, lo.map((p) => go(p, 0, 0.004)), lw * 0.9, css(C.glow, 0.8), {});            // the wet edge of the lower lid
      ink(lo.map((p) => go(p, 0, 0.001)), 1, 0.75, { from: 0.8, to: 0.2, peak: 0.3 });
    }
    // Lids: a heavy line that thickens outwards and flicks past the corner, and the fold above.
    const lash = css(mix(C.line, INK, 0.75)), tail = go(add(up[0], mul(unit(sub(up[0], up[3])), ew * 0.08)), 0, 0.003);
    brush(g, [tail, ...up], lw * (shutEye ? 2.6 : 3.1), lash, { from: 0.1, to: 0.25, peak: 0.3 });
    const fold = pt(e.fold).slice(1, 8).map((p, j) => lerp(p, up[j + 1], 0.42));
    ink(fold, 1.25, 0.8, { from: 0.2, to: 0.2 });
    for (let j = 0; j < 5; j++) { const p = lerp(up[j === 0 ? 0 : j], up[j + 1], 0.3), d = ew * (0.085 - j * 0.011); brush(g, [p, add(p, [s * d * 0.5, -d * 0.35]), add(p, [s * d * (1 - j * 0.16), -d * 0.95])], lw * 0.75, lash, { from: 1, peak: 0.05 }); }
  }

  function brow([u, l], i) {
    const up = pt(u), lo = pt(l), n = 60, rnd = random(5 + i), cu = curve(up, 16), cl = curve(lo, 16), thick = 1.12 + 0.3 * wild;
    const at = (t, v) => { const j = Math.round(t * (cu.length - 1)); return lerp(cl[j], cu[j], 0.5 + (v - 0.5) * thick * (0.2 + 0.8 * smooth(t, 0, 0.45))); };
    const edge = (v) => Array.from({ length: 9 }, (_, j) => at(j / 8, v));
    const body = [...edge(1), ...edge(0).reverse()];
    fill(g, body, css(C.brow, 0.86));
    for (let j = 0; j < n; j++) {                                  // hairs, combed up at the inner end and along the brow to the tail
      const t = 1 - 0.97 * (j / n), v = 0.12 + rnd() * 0.72, p = at(t, v), len = fh * (0.034 + 0.02 * rnd());
      const along = unit(sub(at(Math.max(0, t - 0.12), v), at(Math.min(1, t + 0.02), v))), d = unit(add(along, mul(down, -(0.75 * smooth(t, 0.45, 1) + 0.12 - 0.3 * v * (1 - t)))));
      brush(g, [p, add(p, mul(unit(add(d, mul(down, -0.12))), len * 0.5)), add(p, mul(d, len))], lw * (0.45 + 0.5 * rnd()), css(j % 4 ? tone(C.brow, -5) : tone(C.brow, 15), j % 4 ? 0.95 : 0.6), { from: 0.5, peak: 0.3 });
    }
  }

  // ---------------------------------------------------------------- beard, glasses
  function beard() {
    const b = st.beard, full = smooth(Math.max(b.jaw, b.chin), 0.42, 0.62), rnd = random(31), jawIn = [93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323];
    const k = clamp(Math.max(b.jaw, b.chin) * 1.2), out = pt(jawIn).map((p, j) => add(p, mul(sub(p, P[13]), 0.03 * full * Math.sin((j / 18) * Math.PI))));
    const inner = [323, 361, 435, 432, 422, 424, 418, 421, 200, 201, 194, 204, 202, 212, 215, 132, 93].map((l) => P[l]);
    const lip = [[216, 0], [92, 0], [98, 0.55], [2, 0.35], [327, 0.55], [322, 0], [436, 0], [291, -0.05], [270, 0.1], [0, 0.12], [40, 0.1], [61, -0.05]].map(([l, t]) => lerp(P[l], P[l === 2 || l === 98 || l === 327 ? 0 : 13], t));
    const zones = [];
    if (b.jaw > 0.3 || b.chin > 0.3) zones.push([...out, ...inner]);
    if (b.lip > 0.3) zones.push(lip);
    soften((blob) => { for (const z of zones) blob(z, css(C.beard, 0.25 * k + 0.65 * full), fh * (0.02 - 0.012 * full)); }, [out.length ? [...skull] : skull]);
    if (!full) return;
    for (const z of zones) {
      const xs = z.map((p) => p[0]), ys = z.map((p) => p[1]), q = new Path2D(); z.forEach((p, j) => (j ? q.lineTo(...p) : q.moveTo(...p))); q.closePath();
      const st0 = fh * 0.012;
      for (let y = Math.min(...ys); y < Math.max(...ys); y += st0) for (let x = Math.min(...xs); x < Math.max(...xs); x += st0) {
        const p = [x + rnd() * st0, y + rnd() * st0];
        if (!g.isPointInPath(q, ...p)) continue;
        const o2 = unit(sub(p, P[z === lip ? 2 : 13])), d = unit(add(mul(o2, 0.7), mul(down, 0.6))), len = fh * (0.022 + 0.022 * rnd());
        brush(g, [p, add(p, mul(add(d, mul(right, (rnd() - 0.5) * 0.5)), len * 0.5)), add(p, mul(d, len))], lw * (0.5 + 0.5 * rnd()), css(tone(C.beard, rnd() > 0.75 ? 18 : -6), 0.85 * full), { peak: 0.25 });
      }
    }
  }

  function glasses() {
    const col = st.glasses.colour[0] > 45 ? tone(st.glasses.colour, -8) : [Math.max(8, st.glasses.colour[0] - 6), st.glasses.colour[1] * 0.7, st.glasses.colour[2] * 0.7];
    const eyes2 = EYES.map((e) => mid(P[e.up[0]], P[e.up[8]])), most = dist(...eyes2) * 0.455;
    const rims = EYES.map((e, i) => {
      const s = i ? 1 : -1, c = mid(P[e.up[0]], P[e.up[8]]), ew = dist(P[e.up[0]], P[e.up[8]]), rx = Math.min(ew * 0.82, most), ry = ew * 0.66, cc = go(c, s * 0.008, 0.02);
      const p = Array.from({ length: 16 }, (_, j) => { const a = (j / 16) * Math.PI * 2, f = (v) => Math.sign(v) * Math.abs(v) ** 0.72; return go(cc, (f(Math.cos(a)) * rx) / fh, (f(Math.sin(a)) * ry) / fh); });
      return { p, cc, rx, ry, s };
    });
    for (const { p, cc, rx, ry, s } of rims) {
      g.save(); path(g, p); g.clip(); g.fillStyle = 'rgba(255,255,255,.07)'; g.fillRect(0, 0, W, H);
      brush(g, [go(cc, (-rx * 0.75) / fh, (ry * 0.3) / fh), go(cc, (-rx * 0.1) / fh, (-ry * 0.95) / fh)], rx * 0.2, 'rgba(255,255,255,.22)', { from: 1, to: 1, per: 0 }); g.restore();
      line(g, p.map((q) => go(q, 0, 0.008)).concat([go(p[0], 0, 0.008)]), lw * 2, css(C.core, 0.4));
      path(g, p); g.lineWidth = lw * 2.5; g.strokeStyle = css(col); g.stroke();
      path(g, p.map((q) => go(q, 0, -0.0015))); g.lineWidth = lw * 0.5; g.strokeStyle = css(tone(col, 40, 0.5), 0.6); g.stroke();
      const e = go(cc, (s * rx) / fh, (-ry * 0.4) / fh); brush(g, [e, lerp(e, P[s > 0 ? 356 : 127], 1.02)], lw * 2.4, css(col), { from: 1, to: 1, per: 0 });
    }
    const [a, b] = rims, l = go(a.cc, a.rx / fh, (-a.ry * 0.25) / fh), r = go(b.cc, -b.rx / fh, (-b.ry * 0.25) / fh);
    brush(g, [l, go(mid(l, r), 0, -0.016), r], lw * 2.6, css(col), { from: 1, to: 1 });
  }

  // ---------------------------------------------------------------- hair
  function hairdo() {
    const crown = go(P[10], 0, -0.2), inHair = () => { g.beginPath(); for (const r of hair) trace(g, r, true); };
    // Its shadow on the forehead and temples.
    soften((blob) => { for (const r of hair) blob(r.map((p) => add(p, [away * fh * 0.012, fh * 0.03])), css(C.core, 0.75), fh * 0.014); }, [skull]);
    const lift = (p) => dot(sub(p, crown), unit([C.light * 0.75, -0.6])) / fh;
    const blend = (a, b, q) => a + (b - a) * q;
    const colourAt = (t) => { const x = clamp(t) * 4, i = Math.min(3, Math.floor(x)); return css(mix(C.hairs[i], C.hairs[i + 1], x - i)); };
    for (const s of st.strays) brush(g, s.pts.map(toOut), s.wide * fh * 1.1, colourAt(0.1 + 0.35 * s.r), { from: 0.15, peak: 0.45, per: 3 });
    inHair();
    const q = g.createRadialGradient(...go(crown, C.light * 0.16, -0.02), fh * 0.05, ...go(crown, 0, 0.25), fh * 0.95);
    q.addColorStop(0, css(C.hairs[2])); q.addColorStop(0.35, css(C.hairs[1])); q.addColorStop(1, css(C.hairs[0]));
    g.fillStyle = q; g.fill('evenodd');
    // Locks, dark to light within each layer. Light: the photo's own light and dark, a sheen where
    // the hair turns over the head, and the lit side.
    const locks = st.locks.map((k) => {
      const pts = k.pts.map(toOut), m = pts[pts.length >> 1], len = dist(pts[0], m) + dist(m, pts[pts.length - 1]), d = dist(m, crown) / fh;
      const low1 = dot(sub(m, P[152]), down) / fh, low = smooth(low1, -0.2, 0.05);
      const sheen = Math.exp(-(((d - 0.3) / 0.1) ** 2)) * 0.35 + 0.12 * clamp(lift(m) * 2, -1, 1) + (low > 0 && st.fall > 0.35 ? low * (0.1 + 0.34 * Math.exp(-(((low1 - 0.2) / 0.1) ** 2))) : 0);
      return { ...k, pts, low: st.fall > 0.35 ? Math.max(low, 0.6) : 0, wide: Math.min(k.wide, (0.13 * len) / fh), t: 0.62 * k.tone + sheen + 0.24 * (k.r - 0.5) };
    });
    // On a sheet of its own, then trimmed to the hair: much quicker than clipping every lock.
    const paper = g, sheet = Object.assign(document.createElement('canvas'), { width: W, height: H });
    g = sheet.getContext('2d', { willReadFrequently: true });   // drawn by the processor: hundreds of thin shapes are slow for a weak graphics chip
    for (const layer of [0, 1, 2]) for (const k of locks.filter((l) => l.layer === layer).sort((a, b) => a.t - b.t)) {
      if (layer === 0 && k.low < 0.5) brush(g, k.pts.map((p) => add(p, [away * fh * 0.006, fh * 0.004])), k.wide * fh * 1.25, css(C.hairs[0], 0.5), { per: 3 });
      brush(g, k.pts, k.wide * fh, colourAt(blend([0.12, 0.2, 0.3][layer], [0.2, 0.22, 0.26][layer], k.low) + k.t * blend([0.55, 0.75, 0.85][layer], [0.6, 0.6, 0.75][layer], k.low)), { from: 0.15, peak: 0.4, per: 3 });
    }
    g.globalCompositeOperation = 'destination-in'; g.fillStyle = '#000'; inHair(); g.fill('evenodd');
    g = paper; g.drawImage(sheet, 0, 0);

    // Edge: a dark line where the hair meets the paper and the face, broken so it stays light.
    g.strokeStyle = css(tone(C.hair, -Math.min(20, C.hair[0] * 0.8), 0.8)); g.lineWidth = lw * 1.1; g.globalAlpha = 0.75;
    for (const r of hair) { path(g, r); g.stroke(); }
    g.globalAlpha = 1;
    for (const k of locks) if (k.layer === 1 && k.r > 0.72) brush(g, k.pts.slice(-6), k.wide * fh * 0.6, colourAt(0.2 + 0.5 * k.t), { from: 0.4, peak: 0.3, per: 3 });
  }
}

// Each iris rides with its eye: the photo's iris placed in the portrait as the eye's outline was
// before the push, then moved and scaled with the outline after it.
export function irises(pts, mesh) {
  const k = dist(mesh.outBefore[33], mesh.outBefore[263]) / dist(pts[33], pts[263]);
  return EYES.map((e) => {
    const ids = [...e.up, ...e.lo];
    const cb = centroid(ids.map((l) => mesh.outBefore[l])), ca = centroid(ids.map((l) => mesh.outAfter[l]));
    const s = dist(mesh.outAfter[e.up[0]], mesh.outAfter[e.up[8]]) / dist(mesh.outBefore[e.up[0]], mesh.outBefore[e.up[8]]);
    const ib = add(mesh.outBefore[33], mul(sub(pts[e.iris], pts[33]), k));
    const r = ([1, 2, 3, 4].reduce((acc, j) => acc + dist(pts[e.iris], pts[e.iris + j]), 0) / 4) * k * s;
    return { c: add(ca, mul(sub(ib, cb), s)), r };
  });
}

// The expression, drawn the way cartoonists make one unmistakable: brows tilted (inner ends down in
// anger, up in sadness and fear), lids set (a glare, smiling eyes, a droop, wide eyes) and the mouth
// corners turned, scaled by how clearly the emotion is read.
const EXPRESS = {   // brow tilt, brow lift, upper lid (+ lowers), lower lid (+ raises), outer droop, corners (+ up), lip press
  Anger: [0.3, 0, 0.2, 0.14, 0, -0.06, 0.3], Disgust: [0.13, 0, 0.1, 0.12, 0, -0.03, 0],
  Sadness: [-0.3, 0.02, 0, 0, 0.24, -0.09, 0], Fear: [-0.18, 0.06, -0.22, 0, 0, -0.02, 0],
  Surprise: [0, 0.13, -0.25, 0, 0, 0, 0], Happiness: [0, 0.03, 0, 0.18, 0, 0.09, 0],
};
// ------------------------------------------------------------------ Wild
// Classic draws the face as the warp pushed it. Past it, the head itself is remodelled, the way a
// caricaturist goes from a likeness to a cartoon: what was measured as this person's own (a tapered
// jaw, a long face, a big nose) sets where the head swells and shrinks, the expression takes the rest
// of it over, the head outgrows the body and tips. `place` carries any portrait point (hair) along.
const HEADS = {   // heights: above the brows, to the nose, to the mouth, to the chin; widths: skull, cheeks, jaw, chin; eyes; mouth; nose; tip
  Happiness: [[0.72, 0.9, 1.05, 1.3], [0.84, 1.08, 1.24, 1.14], 0.95, 1.12, 1.2, 5],
  Anger: [[0.95, 0.88, 1, 1], [1.02, 1, 1.06, 1.04], 1.12, 1.45, 1.15, 0],
  Sadness: [[1.05, 1.02, 1.15, 1.05], [0.95, 1, 1.12, 1.08], 1.3, 0.92, 1.15, -5],
  Contempt: [[1.02, 1, 1.05, 1.1], [1.04, 1.04, 1.02, 0.95], 1.16, 1.22, 1.2, 6],
  Surprise: [[1.15, 1.02, 1, 1.25], [1.05, 1, 0.94, 0.86], 1.32, 1.05, 1.1, -3],
  Fear: [[1.12, 1, 1, 1.1], [1.08, 1, 0.9, 0.82], 1.35, 1.1, 1.05, 3],
  Disgust: [[0.85, 0.92, 1.1, 1.1], [0.92, 1.05, 1.14, 1.05], 0.95, 1.2, 1.3, 5],
  Neutral: [[1.05, 1, 1.02, 1.05], [1.02, 1, 1.02, 1], 1.15, 1.1, 1.28, 4],
};
function remodel(P0, { bold, st, W, H, hooks = [], push: emo, mesh }) {
  const w = clamp(bold - 1, 0, 1.2), same = (p) => p;
  if (w < 0.02) { same.iris = (p) => p; const Q = tidy(P0, 0); return { P: Q, place: same, wild: 0 }; }
  const amount = (id) => hooks.find((x) => x.id === id)?.amount ?? 0, P = P0.map((p) => p.slice());
  const e = emo?.weight || 0, N = HEADS.Neutral, E = HEADS[emo?.emotion] || N, to = (a, b) => 1 + (a + (b - a) * e - 1) * w;
  const jaw = clamp(amount('jawWidth') / 0.5, -1, 1), len = clamp(amount('faceLength') / 0.5, -1, 1), chin = clamp(amount('chinLength') / 0.6, -1, 1);
  const taper = Math.max(0, -jaw), square = Math.max(0, jaw);
  const high = [0, 1, 2, 3].map((i) => to(N[0][i], E[0][i]) * (1 + w * (0.16 * len + [0.3, -0.04, -0.08, -0.14][i] * taper + [-0.2, 0, 0.05, 0.12][i] * square + (i === 3 ? 0.35 * chin : 0))));
  const wide = [0, 1, 2, 3].map((i) => to(N[1][i], E[1][i]) * (1 + w * (-0.12 * len + [0.2, 0.05, -0.12, -0.2][i] * taper + [-0.14, 0, 0.22, 0.26][i] * square)));
  const down = unit(sub(P[152], P[10])), right = [down[1], -down[0]], top = P[10], fh = dist(P[10], P[152]), mx = mid(P[234], P[454]);
  const V = (p) => dot(sub(p, top), down) / fh, U = (p) => dot(sub(p, mx), right), at = (u, v) => add(add(top, mul(down, v * fh)), mul(right, u + dot(sub(mx, top), right)));

  // The features first, each about its own centre.
  const scale = (ids, c, kx, ky = kx) => { for (const l of new Set(ids)) { const d = sub(P[l], c); P[l] = add(c, add(mul(right, dot(d, right) * kx), mul(down, dot(d, down) * ky))); } };
  const iris = [];
  EYES.forEach((q, i) => {
    const own = clamp(amount('eyeSize') / 0.5, -1, 1), gap = dist(P[133], P[362]), ew = dist(P[q.up[0]], P[q.up[8]]), k = Math.min(to(N[2], E[2]) * (1 + 0.2 * w * own), 1 + (gap * (st.glasses ? 0.2 : 0.45)) / ew);
    const c = mid(P[q.up[0]], P[q.up[8]]); iris[i] = [c, k];
    scale([...q.up, ...q.lo, ...q.fold, ...q.bag], c, k);
  });
  const nl = clamp(amount('noseLength') / 0.6, -1, 1), nw = clamp(amount('noseWidth') / 0.5, -1, 1), nk = to(N[4], E[4]);
  scale([1, 2, 4, 5, 129, 358, 98, 327, 49, 279, 97, 326, 19, 94], lerp(P[195], P[4], 0.2), Math.min(1 + (nk - 1) * (1 + 0.8 * nw), Math.max(0.6, (0.44 * dist(P[234], P[454])) / dist(P[129], P[358]))), 1 + (nk - 1) * (0.6 + 0.8 * nl + 0.5 * Math.max(0, -nw)));
  const mw = Math.min(to(N[3], E[3]) * (1 + 0.15 * w * clamp(amount('mouthWidth') / 0.5, -1, 1)), Math.max(0.9, (0.8 * dist(P[58], P[288])) / dist(P[61], P[291]))), lips = [...LIP_UP, ...LIP_LO, ...IN_UP, ...IN_LO, ...FOLDS.corner.flat()];
  scale(lips, mid(P[13], P[14]), mw, 1 + (mw - 1) * 0.35);
  if (emo?.emotion === 'Contempt') {   // one corner climbs the cheek, and the other brow goes up
    const s = V(P[61]) < V(P[291]) ? -1 : 1, c = P[0], half = dist(P[61], P[291]) / 2;
    for (const l of new Set(lips)) { const u = (s * dot(sub(P[l], c), right)) / half; P[l] = sub(P[l], mul(down, 0.075 * w * e * fh * Math.max(0, u) ** 2)); }
    BROWS[s < 0 ? 1 : 0].flat().forEach((l) => { P[l] = sub(P[l], mul(down, 0.085 * w * e * fh)); });
  }

  // Then the head: heights add up from the top, widths change smoothly on the way down.
  const vb = [0, 0.5 * (V(P0[105]) + V(P0[334])) + 0.02, V(P0[2]), V(P0[14]), 1];
  const height = (v) => { if (v <= 0) return v * high[0] ; let s = 0; for (let i = 0; i < 4; i++) s += (clamp(v, vb[i], vb[i + 1]) - vb[i]) * high[i]; return s + Math.max(0, v - 1) * high[3]; };
  const vs = [vb[1] * 0.5, 0.55, 0.84, 1], width = (v) => { if (v <= vs[0]) return wide[0]; for (let i = 0; i < 3; i++) if (v < vs[i + 1]) return wide[i] + (wide[i + 1] - wide[i]) * smooth(v, vs[i], vs[i + 1]); return wide[3]; };
  const model = (p) => { const v = V(p); return at(U(p) * width(v), height(v)); };
  // Tip it, and fill the picture with it.
  const tilt0 = Math.asin(clamp(down[0], -1, 1)), dir = Math.abs(tilt0) > 0.03 ? Math.sign(tilt0) : -st.light, a = (Math.abs(tilt0) > 0.12 ? 0 : (to(N[5] + 1, E[5] + 1) - 1) * (Math.PI / 180)) * dir;
  const ca = Math.cos(-a), sa = Math.sin(-a), turn = (p) => { const d = sub(p, P[152]); return add(P[152], [d[0] * ca - d[1] * sa, d[0] * sa + d[1] * ca]); };
  const probe = [...P.map(model).map(turn), ...st.hair.flat().filter((p) => dot(sub(p, st.frame.chin), st.frame.down) < 0).map((p) => turn(model(mesh.toPortrait(p))))];
  if (!st.hair.length) { const a = turn(model(P[10])), b = turn(model(P[152])); probe.push(add(a, mul(sub(a, b), clamp(st.top, 0.06, 0.4) * 1.05))); }   // a bare skull
  const xs = probe.map((p) => p[0]), ys = probe.map((p) => p[1]), box = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
  const k = clamp(Math.min((H * 0.7) / (box[3] - box[1]), (W * 0.74) / (box[2] - box[0])), 0.8, 1.35), cx = (box[0] + box[2]) / 2, shift = [W / 2 + (cx - W / 2) * 0.3 - cx * k, H * 0.075 - box[1] * k];
  const place = (p) => add(mul(turn(model(p)), k), shift);
  place.iris = (p, i) => place(add(iris[i][0], mul(sub(p, iris[i][0]), iris[i][1])));
  return { P: tidy(P.map(place), w), place, wild: w };
}

// What pushing must not break: the lip stays clear of the nostrils, the brow clear of the lid.
function tidy(Q, w) {
  const P = Q.map((p) => p.slice()), down = unit(sub(P[152], P[10])), right = [down[1], -down[0]], fh = dist(P[10], P[152]), V = (l) => dot(P[l], down), U = (l) => dot(P[l], right);
  const base = Math.max(...[2, 97, 326, 98, 327].map(V)), lip = Math.min(...[37, 0, 267].map(V)), short = Math.max(0, 0.058 * fh - (lip - base));
  if (short > 0) {
    const m = V(14), c = V(152), jaw = new Set(JAW), lips = new Set([...LIP_UP, ...LIP_LO, ...IN_UP, ...IN_LO]), v = P.map((_, l) => V(l));
    v.forEach((q, l) => { P[l] = add(P[l], mul(down, short * (lips.has(l) ? 1 : jaw.has(l) ? 0.7 * smooth(q, m - 0.05 * fh, c) : q > base - 0.005 * fh && ![2, 97, 326, 98, 327, 129, 358, 1, 19, 94].includes(l) ? smooth(q, base - 0.03 * fh, Math.max(lip, base + 0.01 * fh)) * (1 - 0.3 * smooth(q, m, c)) : 0))); });
  }
  BROWS.forEach(([up, lo], i) => {
    const lid = EYES[i].up, s = i ? 1 : -1, us = lid.map((l) => s * U(l));   // us falls from the outer corner to the inner
    const lidV = (u) => { for (let j = 0; j < 8; j++) if (u <= us[j] && u >= us[j + 1]) return V(lid[j]) + (V(lid[j + 1]) - V(lid[j])) * ((us[j] - u) / (us[j] - us[j + 1] || 1)); return u > us[0] ? V(lid[0]) : V(lid[8]); };
    const need = lo.map((l) => Math.max(0, V(l) + (0.03 + 0.008 * w) * fh - lidV(s * U(l))));
    const lift = need.map((_, j) => Math.max(need[j], 0.7 * (need[j - 1] || 0), 0.7 * (need[j + 1] || 0)));
    lo.forEach((l, j) => { P[l] = sub(P[l], mul(down, lift[j])); P[up[j]] = sub(P[up[j]], mul(down, lift[j])); });
  });
  return P;
}

const eyeScale = (bold) => 1.1 + 0.14 * bold;
function expressive(P, push, opens, bold) {
  const x = (push && EXPRESS[push.emotion]) || [0, 0, 0, 0, 0, 0, 0];
  const [tilt, lift, lidUp, lidLo, droop, corner, press] = x.map((v) => v * (push?.weight || 0) * (0.75 + 0.3 * bold));
  const Q = P.map((p) => p.slice()), down = unit(sub(P[152], P[10])), right = [down[1], -down[0]], fh = dist(P[10], P[152]);
  const move = (l, k) => { Q[l] = add(Q[l], mul(down, k)); };
  BROWS.forEach(([up, lo], side) => {
    const len = dist(P[up[0]], P[up[4]]), inward = side ? -1 : 1;   // the image-left brow's inner end is to its right
    for (const row of [up, lo]) row.forEach((l, j) => {
      const t = (j / 4) ** 1.5;
      move(l, tilt * t * len - lift * fh);
      Q[l] = add(Q[l], mul(right, inward * Math.max(0, tilt) * 0.25 * t * len));
    });
  });
  EYES.forEach((e) => {
    const open = dist(P[e.up[4]], P[e.lo[4]]);
    e.up.forEach((l, j) => { if (j && j < 8) move(l, open * (lidUp * Math.sin((j / 8) * Math.PI) + droop * Math.max(0, 1 - j / 4))); });
    e.lo.forEach((l, j) => { if (j && j < 8) move(l, -open * lidLo * Math.sin((j / 8) * Math.PI)); });
  });
  // Eyes a little larger than life, as caricaturists draw them.
  EYES.forEach((e) => {
    const c = lerp(Q[e.up[0]], Q[e.up[8]], 0.5);
    for (const l of new Set([...e.up, ...e.lo, ...e.fold, ...e.bag])) Q[l] = lerp(c, Q[l], eyeScale(bold));
  });
  // A little bone at the corners of the jaw, so a narrow face doesn't end in a point.
  [[58, 288, 0.3], [172, 397, 0.8], [136, 365, 1], [150, 379, 1], [149, 378, 0.75], [176, 400, 0.4]].forEach(([a, b, k]) => {
    const narrow = 1 - smooth(dist(P[172], P[397]) / dist(P[234], P[454]), 0.72, 0.84), d = mul(unit(sub(Q[b], Q[a])), 0.042 * narrow * k * dist(P[234], P[454])); Q[a] = sub(Q[a], d); Q[b] = add(Q[b], d);
  });
  // And the nose, from the bridge down.
  for (const l of [1, 2, 4, 5, 195, 129, 358, 98, 327, 49, 279, 97, 326, 19, 94]) { const c = lerp(Q[195], Q[4], 0.45), v = sub(Q[l], c); Q[l] = add(Q[l], add(mul(right, dot(v, right) * (0.06 + 0.12 * bold)), mul(down, dot(v, down) * 0.05))); }
  // A laugh or a gasp is mostly mouth: the wider it is open, the further it goes, and the chin makes room.
  const ajar = smooth(dist(P[13], P[14]) / dist(P[61], P[291]), 0.1, 0.4) * bold;
  if (ajar > 0) {
    const top = Q[0], grow = (l) => { const v = sub(Q[l], top); Q[l] = add(top, add(mul(right, dot(v, right) * (1 + 0.13 * ajar)), mul(down, dot(v, down) * (1 + 0.16 * ajar)))); };
    const h = dot(sub(Q[17], Q[0]), down) * 0.16 * ajar;
    for (const l of new Set([...LIP_UP, ...LIP_LO, ...IN_UP, ...IN_LO, 146, 185, 375, 409, 95, 191, 324, 415])) grow(l);
    for (const [l, k] of [[152, 1], [148, 1], [377, 1], [176, 0.95], [400, 0.95], [149, 0.85], [378, 0.85], [150, 0.7], [379, 0.7], [136, 0.5], [365, 0.5], [172, 0.3], [397, 0.3], [199, 1], [200, 1], [208, 1], [428, 1], [175, 1]]) move(l, h * k);
  }
  // Eyes open in the photo stay open: at least most of the opening it shows.
  EYES.forEach((e, i) => {
    const a = Q[e.up[4]], b = Q[e.lo[4]], need = Math.max(0, Math.max(0.9 * opens[i], Math.min(0.19, opens[i] * 1.7)) * dist(Q[e.up[0]], Q[e.up[8]]) - dot(sub(b, a), down));
    if (opens[i] < 0.07) return;
    e.up.forEach((l, j) => { if (j && j < 8) move(l, -0.6 * need * Math.sin((j / 8) * Math.PI)); });
    e.lo.forEach((l, j) => { if (j && j < 8) move(l, 0.4 * need * Math.sin((j / 8) * Math.PI)); });
  });
  const mw = dist(P[61], P[291]);
  for (const [c, n1, n2] of [[61, 146, 185], [291, 375, 409], [78, 95, 191], [308, 324, 415]]) {
    move(c, -corner * mw); move(n1, -corner * mw * 0.45); move(n2, -corner * mw * 0.45);
  }
  if (press) {   // lips pressed thin: each lip pulled towards the line between them
    LIP_UP.forEach((l, j) => { if (j && j < 10) Q[l] = lerp(Q[l], Q[IN_UP[j]], press); });
    LIP_LO.forEach((l, j) => { if (j && j < 10) Q[l] = lerp(Q[l], Q[IN_LO[j]], press); });
  }
  return Q;
}
