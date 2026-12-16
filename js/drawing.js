// The caricaturist's drawing. A caricature is drawn, not filtered: ink lines where an artist would
// put them, flat colour, and the light of the photo simplified into two or three tones. So no pixel
// of the photo reaches the drawing. The photo gives the colours of the skin, hair, clothes, lips and
// eyes, where each of them is, and where the light falls; the measured caricature gives every
// line's position.
//   prepareDrawing()  once per photo, in photo space: colours, regions (skin / hair / clothes) and
//                     shading, which the renderer carries through the warp (render.js drawDrawing)
//   drawFace()        each frame, in the portrait: brows, eyes, nose, mouth, jaw, expression lines
import { lab, rgbFromLab, hex } from './color.js';

const OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
  377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
// Image-left eye (MediaPipe's "right" eye, iris 468) first; corners outer -> inner.
const EYES = [
  { up: [33, 246, 161, 160, 159, 158, 157, 173, 133], lo: [33, 7, 163, 144, 145, 153, 154, 155, 133], iris: 468 },
  { up: [263, 466, 388, 387, 386, 385, 384, 398, 362], lo: [263, 249, 390, 373, 374, 380, 381, 382, 362], iris: 473 },
];
// Brows outer -> inner: upper edge, lower edge.
const BROWS = [[[70, 63, 105, 66, 107], [46, 53, 52, 65, 55]], [[300, 293, 334, 296, 336], [276, 283, 282, 295, 285]]];
const LIP_UP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291], LIP_LO = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291];
const IN_UP = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308], IN_LO = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308];
// Cheek to cheek under the chin, and the zone a beard or stubble covers.
const JAW = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454];
const BEARD_JAW = [132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361];

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const lerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
const median = (v) => { const s = Float32Array.from(v).sort(); return s.length ? s[s.length >> 1] : 0; };
const dE = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
const canvas = (w, h) => Object.assign(document.createElement('canvas'), { width: w, height: h });
const rgb01 = (L) => rgbFromLab(...L).map((v) => v / 255);
const css = (L, a = 1) => { const [r, g, b] = rgbFromLab(...L).map(Math.round); return a < 1 ? `rgba(${r},${g},${b},${a})` : hex([r, g, b]); };
const shift = (L, dL, kC = 1, da = 0, db = 0) => [Math.max(2, Math.min(98, L[0] + dL)), L[1] * kC + da, L[2] * kC + db];

// ---------------------------------------------------------------- the photo, once
// photo: canvas; mask: Uint8Array person confidence (0..255, photo size); pts: landmarks [x, y, z].
export function prepareDrawing(photo, mask, pts) {
  const W = photo.width, H = photo.height;
  const faceH = dist(pts[10], pts[152]), faceW = dist(pts[234], pts[454]);
  const k = Math.min(1, 190 / faceH, 640 / Math.max(W, H));
  const w = Math.max(8, Math.round(W * k)), h = Math.max(8, Math.round(H * k)), n = w * h;
  const c = canvas(w, h), g = c.getContext('2d', { willReadFrequently: true });
  g.drawImage(photo, 0, 0, w, h);
  const px = g.getImageData(0, 0, w, h).data;
  const P = pts.map((p) => [p[0] * k, p[1] * k]);
  const fh = faceH * k, fw = faceW * k;

  const person = new Uint8Array(n), Lc = new Float32Array(n), Ac = new Float32Array(n), Bc = new Float32Array(n);
  for (let y = 0; y < h; y++) {
    const sy = Math.min(H - 1, Math.floor(y / k));
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      person[i] = mask[sy * W + Math.min(W - 1, Math.floor(x / k))] >= 128 ? 1 : 0;
      const [L, A, B] = lab(px[i * 4], px[i * 4 + 1], px[i * 4 + 2]);
      Lc[i] = L; Ac[i] = A; Bc[i] = B;
    }
  }
  const at = (x, y) => Math.min(h - 1, Math.max(0, Math.round(y))) * w + Math.min(w - 1, Math.max(0, Math.round(x)));
  const medLab = (idx) => [median(idx.map((i) => Lc[i])), median(idx.map((i) => Ac[i])), median(idx.map((i) => Bc[i]))];
  const patch = (p, r) => { const o = []; for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) o.push(at(p[0] + dx, p[1] + dy)); return o; };
  const box = (x0, y0, x1, y1, keep) => {
    const o = [];
    for (let y = Math.max(0, Math.floor(y0)); y < Math.min(h, y1); y++) for (let x = Math.max(0, Math.floor(x0)); x < Math.min(w, x1); x++) if (keep(y * w + x)) o.push(y * w + x);
    return o;
  };
  const r2 = Math.max(1, Math.round(fh * 0.012));

  // Colours are the photo's own, measured as they are: never lightened or darkened.
  const skin = medLab([50, 280, 101, 330, 151, 205, 425].flatMap((l) => patch(P[l], r2)));
  const top = P[10], chin = P[152];
  let hair = box(top[0] - 0.3 * fw, top[1] - 0.45 * fh, top[0] + 0.3 * fw, top[1] - 0.05 * fh, (i) => person[i]);
  hair = hair.length > 30 ? medLab(hair) : null;
  if (hair && dE(hair, skin) < 12) hair = null;               // bald, or hair the colour of skin: no hair shape
  // Clothes: well below the chin, or (a close crop) whatever of the person below the chin is not skin.
  let cloth = box(chin[0] - 0.7 * fw, chin[1] + 0.55 * fh, chin[0] + 0.7 * fw, chin[1] + 1.4 * fh, (i) => person[i]);
  if (cloth.length < 50) cloth = box(chin[0] - fw, chin[1] + 0.15 * fh, chin[0] + fw, h, (i) => person[i] && dE([Lc[i], Ac[i], Bc[i]], skin) > 20);
  cloth = cloth.length > 50 ? medLab(cloth) : null;
  if (cloth && dE(cloth, skin) < 10) cloth = null;             // bare shoulders: skin, not clothes
  const lips = medLab([[0, 13], [17, 14], [37, 82], [267, 312], [84, 87], [314, 317], [40, 80], [270, 310]]
    .flatMap(([a, b]) => patch(lerp(P[a], P[b], 0.5), 1)));
  const irisR = (c0) => [1, 2, 3, 4].reduce((s, j) => s + dist(P[c0], P[c0 + j]), 0) / 4;
  const irisPx = EYES.flatMap((e) => patch(P[e.iris], Math.max(1, Math.round(irisR(e.iris) * 0.6))));
  const irisDark = irisPx.sort((a, b) => Lc[a] - Lc[b]).slice(0, Math.max(1, irisPx.length >> 1));
  const iris = medLab(irisDark);
  // Which side the light comes from: the brighter cheek.
  const cheek = (ls) => median(ls.flatMap((l) => patch(P[l], r2)).map((i) => Lc[i]));
  const dl = cheek([280, 330, 425]) - cheek([50, 101, 205]);
  const light = Math.abs(dl) < 3 ? 0 : Math.sign(dl);         // +1: from the image's right
  // Stubble and moustache: how much darker the beard zone is than the cheek above it, on the lit side
  // (on the shadow side the jaw is dark anyway).
  const zone = (ps) => median(ps.flatMap((p) => patch(p, r2)).map((i) => Lc[i]));
  const clamp01 = (x) => Math.max(0, Math.min(1, x));
  const side = light > 0 ? [[377, 397, 152, 175], [280, 425]] : light < 0 ? [[148, 172, 152, 175], [50, 205]] : [[152, 175, 199, 148, 377], [50, 280, 205, 425]];
  const stubble = clamp01((cheek(side[1]) - zone(side[0].map((l) => P[l])) - 6) / 18);
  const moustache = clamp01((skin[0] - zone([lerp(P[2], P[0], 0.5), lerp(P[98], P[61], 0.5), lerp(P[327], P[291], 0.5)]) - 8) / 16);

  // Polygons, rasterised: the face (always skin below the brows), the features (left out of the shading).
  const raster = (polys, grow = 0) => {
    const m = canvas(w, h), q = m.getContext('2d', { willReadFrequently: true });
    q.fillStyle = q.strokeStyle = '#fff'; q.lineWidth = grow * 2; q.lineJoin = 'round';
    for (const poly of polys) {
      q.beginPath(); poly.forEach((l, j) => (j ? q.lineTo(P[l][0], P[l][1]) : q.moveTo(P[l][0], P[l][1]))); q.closePath(); q.fill();
      if (grow) q.stroke();
    }
    const d = q.getImageData(0, 0, w, h).data, o = new Uint8Array(n);
    for (let i = 0; i < n; i++) o[i] = d[i * 4 + 3] > 127 ? 1 : 0;
    return o;
  };
  const face = raster([OVAL]);
  const band = raster([OVAL], fw * 0.13);                      // the face and a band round it: ears, temples
  const jawY = Math.max(P[172][1], P[397][1]);
  const feat = raster([...EYES.map((e) => [...e.up, ...e.lo.slice(1, -1).reverse()]),
    ...BROWS.map(([u, l]) => [...u, ...[...l].reverse()]), [...LIP_UP, ...[...LIP_LO].reverse().slice(1, -1)]], Math.max(1, fh * 0.015));
  const browY = Math.min(P[105][1], P[334][1]);

  // Every pixel of the person becomes skin, hair or clothes: nearest colour, with sense about where
  // each can be (no clothes above the chin, the face is skin below the brows, the neck is skin).
  const d3 = (i, q) => Math.sqrt(0.35 * (Lc[i] - q[0]) ** 2 + (Ac[i] - q[1]) ** 2 + (Bc[i] - q[2]) ** 2);
  const cx = (P[234][0] + P[454][0]) / 2;
  let cls = new Uint8Array(n);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (!person[i]) continue;
      const below = (y - chin[1]) / fh;
      if (face[i] && y > browY) { cls[i] = 1; continue; }
      // Shadowed skin beside the face (ears, temples) is as dark as hair; between brows and jaw it is skin.
      const ear = band[i] && !face[i] && y > browY && y < jawY;
      let best = 1, dBest = d3(i, skin) - (face[i] ? 10 : 0) - (ear ? 14 : 0) - (below > 0 && below < 0.5 && Math.abs(x - cx) < 0.42 * fw ? 8 : 0);
      if (hair) { const d = d3(i, hair) + (below > 0.25 ? 10 : 0); if (d < dBest) { dBest = d; best = 2; } }
      if (cloth) { const d = d3(i, cloth) + (below < 0.1 ? 40 : 0); if (d < dBest) { dBest = d; best = 3; } }
      cls[i] = best;
    }
  }
  for (let pass = 0; pass < 2; pass++) cls = majority(cls, w, h);
  // The skin's colour where the light falls (its 75th percentile of lightness on the face): an artist
  // paints a skin's own colour and lays the shadows over it. The median, half of it in shade, made
  // every face in the drawing darker than in its photo.
  const lit = [];
  for (let i = 0; i < n; i++) if (face[i] && cls[i] === 1 && !feat[i]) lit.push(Lc[i]);
  lit.sort((a, b) => a - b);
  const skinLit = lit.length > 50 ? [Math.max(skin[0], lit[Math.floor(lit.length * 0.75)]), skin[1], skin[2]] : skin;

  const reg = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) { const v = cls[i]; reg[i * 4] = v === 1 ? 255 : 0; reg[i * 4 + 1] = v === 2 ? 255 : 0; reg[i * 4 + 2] = v === 3 ? 255 : 0; reg[i * 4 + 3] = 255; }
  for (let ch = 0; ch < 3; ch++) blurChannel(reg, w, h, ch, Math.max(1, Math.round(fh * 0.008)));

  // The light, simplified: each region's lightness blurred within that region only (features left
  // out), relative to the region's own colour. The renderer turns it into two or three tones.
  const shade = new Uint8Array(n).fill(128);
  const rad = Math.max(3, Math.round(fh * 0.045));
  [[1, skin], [2, hair], [3, cloth]].forEach(([v, col]) => {
    if (!col) return;
    const num = new Float32Array(n), den = new Float32Array(n);
    for (let i = 0; i < n; i++) if (cls[i] === v && !feat[i]) { num[i] = Lc[i]; den[i] = 1; }
    boxBlur(num, w, h, rad, 3); boxBlur(den, w, h, rad, 3);
    const vals = [];
    for (let i = 0; i < n; i += 3) if (cls[i] === v && den[i] > 0.02) vals.push(num[i] / den[i]);
    const ref = Math.max(8, median(vals));                    // the region's typical lightness is its base tone
    for (let i = 0; i < n; i++) if (cls[i] === v && den[i] > 0.02) shade[i] = Math.max(0, Math.min(255, Math.round((num[i] / den[i] / ref) * 128)));
  });

  // The palette. Shadows go darker and a little warmer; lights lighter and a little paler.
  const ink = [14, 4, 6];
  const sk = skinLit, hairL = hair || shift(sk, -30, 0.6), clothL = cloth || [72, 0, 0];
  const lipL = [0.6 * lips[0] + 0.4 * skin[0], 0.75 * lips[1] + 0.25 * skin[1], 0.75 * lips[2] + 0.25 * skin[2]];
  const irisL = iris;
  const look = {
    hasHair: !!hair, hasCloth: !!cloth, light, stubble, moustache,
    skin: [shift(sk, -13, 1.12, 3, 2), sk, shift(sk, 9, 0.9, 0, 2)].map(rgb01),
    hair: [shift(hairL, -9, 0.9), hairL, shift(hairL, 20, 0.8, -1, -5)].map(rgb01),
    cloth: [shift(clothL, -15, 1.05), clothL, shift(clothL, 10, 0.92)].map(rgb01),
    ink: rgb01(ink),
    css: {
      ink: css(ink), hairDark: css(shift(hairL, -14, 0.9)), hairLight: css(shift(hairL, 26, 0.7, -1, -6)), shadow: css(shift(sk, -22, 1.2, 4, 2), 0.5),
      light: css(shift(sk, 24, 0.5), 0.55), blush: css([sk[0] - 4, sk[1] + 16, sk[2] + 4], 0.16),
      brow: css(shift(hair || shift(sk, -40, 0.5), -6, 0.8)), stubble: css(shift(hair || shift(sk, -35, 0.6), -4), 0.2),
      white: css([Math.max(88, sk[0] + 30), 1, 5]), iris: css(shift(irisL, 4, 1.25)), irisDark: css(shift(irisL, -14, 1.1)),
      lips: css(lipL), lipsDark: css(shift(lipL, -9, 1.1, 2)), mouth: css([16, 22, 10]), teeth: css([93, 1, 6]),
    },
  };
  return { reg: { data: reg, w, h }, shade: { data: shade, w, h }, look, open: mouthOpen(P), teeth: teethShowing(P, Lc, Ac, Bc, w, h, raster, skin) };
}

function mouthOpen(P) {
  const area = (idx) => { let s = 0; for (let i = 0; i < idx.length; i++) { const a = P[idx[i]], b = P[idx[(i + 1) % idx.length]]; s += a[0] * b[1] - b[0] * a[1]; } return Math.abs(s) / 2; };
  return area([...IN_UP, ...[...IN_LO].reverse().slice(1, -1)]) / Math.max(1, area([...LIP_UP, ...[...LIP_LO].reverse().slice(1, -1)]));
}

// Share of the open mouth that is bright and colourless: teeth.
function teethShowing(P, Lc, Ac, Bc, w, h, raster, skin) {
  const m = raster([[...IN_UP, ...[...IN_LO].reverse().slice(1, -1)]]);
  let tot = 0, bright = 0;
  for (let i = 0; i < m.length; i++) {
    if (!m[i]) continue;
    tot++;
    if (Lc[i] > Math.max(55, skin[0] + 6) && Math.hypot(Ac[i], Bc[i]) < 22) bright++;
  }
  return tot > 6 ? bright / tot : 0;
}

function majority(cls, w, h) {
  const out = new Uint8Array(cls.length), cnt = new Uint8Array(4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      cnt.fill(0);
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) cnt[cls[Math.min(h - 1, Math.max(0, y + dy)) * w + Math.min(w - 1, Math.max(0, x + dx))]]++;
      let best = cls[y * w + x];
      for (let v = 0; v < 4; v++) if (cnt[v] > cnt[best]) best = v;
      out[y * w + x] = cnt[best] >= 5 ? best : cls[y * w + x];
    }
  }
  return out;
}

// Separable running-sum box blur, `passes` times (three passes ~ a Gaussian).
function boxBlur(a, w, h, r, passes) {
  const tmp = new Float32Array(Math.max(w, h));
  for (let p = 0; p < passes; p++) {
    for (let y = 0; y < h; y++) blur1(a, y * w, 1, w, r, tmp);
    for (let x = 0; x < w; x++) blur1(a, x, w, h, r, tmp);
  }
}
function blur1(a, o, step, len, r, tmp) {
  let s = 0;
  for (let i = -r; i <= r; i++) s += a[o + Math.min(len - 1, Math.max(0, i)) * step];
  for (let i = 0; i < len; i++) {
    tmp[i] = s / (2 * r + 1);
    s += a[o + Math.min(len - 1, i + r + 1) * step] - a[o + Math.max(0, i - r) * step];
  }
  for (let i = 0; i < len; i++) a[o + i * step] = tmp[i];
}
function blurChannel(rgba, w, h, ch, r) {
  const a = new Float32Array(w * h);
  for (let i = 0; i < a.length; i++) a[i] = rgba[i * 4 + ch];
  boxBlur(a, w, h, r, 2);
  for (let i = 0; i < a.length; i++) rgba[i * 4 + ch] = Math.round(a[i]);
}

// ---------------------------------------------------------------- the features, every frame
// P: the caricature's 468 landmarks in the portrait; irises: [{ c: [x, y], r }] for the image-left
// and image-right eye; prep: prepareDrawing()'s result; aus: Action Units { id: { intensity } }.
// push: { emotion, weight } when the caricature adds that emotion's textbook cues (app.js CUES), so
// the lines that go with them are drawn too.
const PUSHED_AU = { Anger: { AU4: 0.7 }, Surprise: { AU1: 0.7, AU2: 0.7 }, Fear: { AU1: 0.6 }, Sadness: { AU1: 0.5 },
  Happiness: { 'AU6/7': 0.45, AU12: 0.6 }, Disgust: { AU10: 0.6, AU4: 0.35 } };
export function drawFace(g, P0, irises, prep, aus, push = null) {
  const P = expressive(P0, push);
  const C = prep.look.css, lw = dist(P[234], P[454]) * 0.011;
  const au = (id) => Math.max(aus?.[id]?.intensity ?? 0, (PUSHED_AU[push?.emotion]?.[id] ?? 0) * (push?.weight ?? 0));
  const down = unit(sub(P[152], P[10])), right = [-down[1], down[0]];
  const fh = dist(P[10], P[152]);
  const lightX = prep.look.light || 0.4;                       // the light is up and to one side
  g.save();
  g.lineJoin = g.lineCap = 'round';

  // Skin: a little colour in the cheeks.
  softDot(g, P[205], fh * 0.085, C.blush); softDot(g, P[425], fh * 0.085, C.blush);

  // Stubble and moustache, as a light stipple: they change a likeness more than any line.
  if (prep.look.stubble > 0.15) {
    const zone = [...BEARD_JAW.map((l) => P[l]), lerp(P[291], P[361], 0.25), P[2], lerp(P[61], P[132], 0.25)];
    stipple(g, zone, [...LIP_UP, ...[...LIP_LO].reverse()].map((l) => P[l]), Math.round(prep.look.stubble * 2600), lw * 0.17, C.stubble);
  }
  if (prep.look.moustache > 0.25) {
    const mo = [P[61], lerp(P[129], P[61], 0.4), lerp(P[2], P[0], 0.25), lerp(P[358], P[291], 0.4), P[291], P[267], P[0], P[37]];
    stipple(g, mo, [], Math.round(prep.look.moustache * 1500), lw * 0.2, C.stubble);
  }

  // Expression lines, drawn from the Action Units: the cues viewers read the expression by.
  const ink = (pts, w0, w1, a = 1, o) => { g.globalAlpha = a; g.fillStyle = C.ink; inkLine(g, pts, w0, w1, o); g.globalAlpha = 1; };
  const smile = au('AU12'), squint = au('AU6/7');
  // No lines round the mouth (they age a face); crow's feet only in a real laugh.
  if (squint > 0.6) {
    for (const [corner, s] of [[33, -1], [263, 1]]) {
      for (const ang of [-0.35, 0, 0.35]) {
        const d0 = [s * Math.cos(ang), Math.sin(ang)];
        const a = add(P[corner], mul(rot(right, down, d0), fh * 0.02)), b = add(P[corner], mul(rot(right, down, d0), fh * 0.065));
        ink([a, b], lw * 0.35, lw * 0.15, 0.7);
      }
    }
  }
  const lift = Math.max(au('AU1'), au('AU2'));
  if (lift > 0.55) {
    for (let j = 1; j <= 3; j++) {
      const off = mul(down, -fh * (0.05 + 0.05 * j));
      const row = [P[105], P[66], P[9], P[296], P[334]].map((p, i) => add(add(p, off), mul(down, fh * 0.012 * Math.sin(i * 1.7 + j))));
      ink(row, lw * 0.4, lw * 0.4, Math.min(0.8, lift) * (1 - j * 0.15));
    }
  }
  if (au('AU4') > 0.35) {
    for (const s of [-1, 1]) {
      const a = add(P[9], mul(right, s * fh * 0.018));
      ink([add(a, mul(down, -fh * 0.03)), add(a, mul(down, fh * 0.03))], lw * 0.45, lw * 0.3, Math.min(0.9, au('AU4')));
    }
  }
  if (au('AU10') > 0.4) {
    for (const s of [-1, 1]) {
      const a = add(P[6], mul(right, s * fh * 0.025));
      ink([a, add(a, add(mul(right, s * fh * 0.03), mul(down, -fh * 0.01)))], lw * 0.35, lw * 0.2, 0.7);
    }
  }

  // Brows: solid shapes in the hair's colour, with a few hairs along them.
  for (const [up, lo] of BROWS) {
    g.fillStyle = C.brow;
    fillSpline(g, [...up, ...[...lo].reverse()].map((l) => P[l]), true);
  }

  // Eyes: the white, the iris clipped by the lids, then the lids in ink.
  EYES.forEach((e, k) => {
    const up = e.up.map((l) => P[l]), lo = e.lo.map((l) => P[l]);
    const shape = [...up, ...[...lo].reverse().slice(1, -1)];
    const ew = dist(up[0], up[up.length - 1]), open = dist(P[e.up[4]], P[e.lo[4]]);
    g.save();
    pathSpline(g, shape, true); g.clip();
    g.fillStyle = C.white; g.fill();
    // The iris a little larger than measured and tucked under the upper lid, as artists draw it:
    // white showing above the iris reads as alarm.
    const ir0 = irises[k], ir = ir0 && { c: add(ir0.c, mul(down, -ir0.r * 0.12)), r: ir0.r * 1.12 };
    if (ir && open > ew * 0.06) {
      g.fillStyle = C.irisDark; g.beginPath(); g.arc(ir.c[0], ir.c[1], ir.r, 0, Math.PI * 2); g.fill();
      g.fillStyle = C.iris; g.beginPath(); g.arc(ir.c[0], ir.c[1], ir.r * 0.78, 0, Math.PI * 2); g.fill();
      g.fillStyle = '#120b08'; g.beginPath(); g.arc(ir.c[0], ir.c[1], ir.r * 0.42, 0, Math.PI * 2); g.fill();
    }
    g.lineWidth = Math.max(1, open * 0.55); g.strokeStyle = 'rgba(40,20,10,.18)';       // the lid's shadow on the eyeball
    strokeSpline(g, up);
    g.restore();
    if (ir && open > ew * 0.06) {
      g.fillStyle = 'rgba(255,255,255,.92)';
      g.beginPath(); g.arc(ir.c[0] + ir.r * 0.32 * lightX, ir.c[1] - ir.r * 0.35, ir.r * 0.2, 0, Math.PI * 2); g.fill();
    }
    const outer = add(up[0], mul(unit(sub(up[0], up[2])), ew * 0.12));
    ink([[...up].reverse(), [outer]].flat(), lw * 0.55, lw * 1.45, 1, { t0: 0.1, t1: 0.06 });
    ink(lo.slice(0, 6), lw * 0.45, lw * 0.2, 0.75);
    const crease = up.slice(1, 8).map((p, j) => add(p, mul(down, -(open * 0.5 + ew * 0.05) * Math.sin(((j + 1) / 8) * Math.PI))));
    ink(crease, lw * 0.4, lw * 0.25, 0.55);
    ink(lo.slice(1, 7).map((p) => add(p, mul(down, open * 0.45 + ew * 0.03))), lw * 0.3, lw * 0.3, 0.3);
  });

  // Nose, the way an illustrator draws one: one line down the side away from the light that turns
  // under the tip (so its length and width read at a glance), the wings, the nostrils, a soft shadow
  // beside and under it and a little light on the tip.
  const away = lightX > 0 ? -1 : 1;
  const wA = away < 0 ? 129 : 358, wB = away < 0 ? 358 : 129;
  softStroke(g, [lerp(P[168], P[away < 0 ? 133 : 362], 0.5), lerp(P[6], P[wA], 0.4), lerp(P[4], P[wA], 0.55), P[wA]], fh * 0.028, C.shadow);
  softEllipse(g, lerp(P[2], P[0], 0.4), dist(P[98], P[327]) * 0.5, dist(P[2], P[0]) * 0.38, C.shadow);
  softEllipse(g, add(P[4], mul(right, -away * fh * 0.012)), fh * 0.028, fh * 0.02, C.light);
  ink([lerp(P[168], P[away < 0 ? 133 : 362], 0.32), lerp(P[197], P[wA], 0.22), lerp(P[5], P[wA], 0.4), lerp(P[1], P[wA], 0.55),
    lerp(P[1], P[2], 0.65), lerp(P[1], P[wB], 0.45)], lw * 0.25, lw * 0.95, 1, { t0: 0.35, t1: 0.12 });
  for (const [top, wing, base, s] of [[48, 129, 98, -1], [278, 358, 327, 1]]) {
    const bulge = mul(right, s * dist(P[wing], P[base]) * 0.25);
    ink([lerp(P[top], P[wing], 0.6), P[wing], add(lerp(P[wing], P[base], 0.5), bulge), P[base], lerp(P[base], P[2], 0.3)], lw * 0.35, lw * 0.75, 0.9);
    const nc = add(lerp(P[base], P[2], 0.5), mul(down, -dist(P[base], P[2]) * 0.08)), nr = dist(P[base], P[2]) * 0.17;
    g.fillStyle = C.ink; g.globalAlpha = 0.7;
    g.beginPath(); g.ellipse(nc[0], nc[1], nr, nr * 0.55, Math.atan2(P[2][1] - P[base][1], P[2][0] - P[base][0]) + s * 0.25, 0, Math.PI * 2); g.fill();
    g.globalAlpha = 1;
  }

  // Mouth: lips in their colour; an open mouth dark, with teeth if the photo shows them.
  const lipsAll = [...LIP_UP, ...[...LIP_LO].reverse().slice(1, -1)].map((l) => P[l]);
  const inner = [...IN_UP, ...[...IN_LO].reverse().slice(1, -1)].map((l) => P[l]);
  g.fillStyle = C.lips; fillSpline(g, lipsAll, true);
  g.fillStyle = C.lipsDark; fillSpline(g, [...LIP_UP.map((l) => P[l]), ...[...IN_UP].reverse().map((l) => P[l])], true);
  const gap = dist(P[13], P[14]), mw = dist(P[61], P[291]);
  if (gap > mw * 0.06) {
    g.save();
    pathSpline(g, inner, true); g.clip();
    g.fillStyle = C.mouth; g.fill();
    if (prep.teeth > 0.15) {
      g.fillStyle = C.teeth;
      const tUp = IN_UP.map((l) => P[l]), drop = mul(down, Math.min(gap * 0.62, mw * 0.16));
      fillSpline(g, [...tUp, ...[...tUp].reverse().map((p) => add(p, drop))], true);
      if (gap > mw * 0.28) fillSpline(g, [...IN_LO.map((l) => P[l]), ...[...IN_LO].reverse().map((l) => add(P[l], mul(drop, -0.45)))], true);
      g.strokeStyle = 'rgba(60,40,30,.14)'; g.lineWidth = lw * 0.15;
      for (let j = -3; j <= 3; j++) {
        const p = add(lerp(P[78], P[308], 0.5 + j * 0.085), mul(down, -gap * 0.2));
        g.beginPath(); g.moveTo(...p); g.lineTo(...add(p, drop)); g.stroke();
      }
    }
    g.restore();
    ink([...IN_UP.map((l) => P[l])], lw * 0.4, lw * 0.4, 0.9);
    ink([...IN_LO.map((l) => P[l])], lw * 0.3, lw * 0.3, 0.7);
  } else {
    ink(IN_UP.map((l) => P[l]), lw * 0.5, lw * 0.5, 1, { t0: 0.08, t1: 0.08 });
  }
  // Mouth corners tuck up in a smile, down in a frown.
  const curl = Math.max(-1, Math.min(1, (smile - au('AU15')) * 1.6));
  for (const [c0, s] of [[61, -1], [291, 1]]) {
    const a = P[c0], b = add(add(a, mul(right, s * mw * 0.07)), mul(down, -curl * mw * 0.06));
    ink([lerp(a, P[c0 === 61 ? 78 : 308], 0.4), a, b], lw * 0.55, lw * 0.25, 0.9);
  }
  softEllipse(g, add(P[17], mul(down, dist(P[14], P[17]) * 0.35)), mw * 0.28, dist(P[14], P[17]) * 0.4, C.shadow);

  // The jaw: heaviest under the chin, where the head meets the neck.
  const jaw = JAW.map((l) => P[l]), mid = JAW.indexOf(152);
  ink(jaw.slice(0, mid + 1), lw * 0.4, lw * 1.5, 1, { t0: 0.3, t1: 0.02 });
  ink(jaw.slice(mid), lw * 1.5, lw * 0.4, 1, { t0: 0.02, t1: 0.3 });
  ink([P[148], P[152], P[377]].map((p) => add(p, mul(down, -fh * 0.06))), lw * 0.25, lw * 0.25, 0.35);
  g.restore();
}

// Hair the way an illustrator finishes it over the flat mass: locks in a darker tone fanning out from
// the crown, lighter ones on the lit side, and a few strays past the outline. map: the warped regions
// (render.js readRegions); crown: the top of the head in the portrait.
export function drawHair(g, map, crown, prep, fh) {
  const { px, w, h } = map, C = prep.look.css;
  if (!prep.look.hasHair) return;
  const cls = (x, y) => {
    x = Math.round(x); y = Math.round(y);
    if (x < 0 || y < 0 || x >= w || y >= h) return 0;
    const i = ((h - 1 - y) * w + x) * 4, r = px[i], gg = px[i + 1], b = px[i + 2];
    return gg > 127 && gg >= r && gg >= b ? 2 : r + gg + b > 127 ? 1 : 0;   // 2 hair, 1 rest of the person, 0 paper
  };
  let seed = 11;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const lw = fh * 0.011, step = Math.max(3, fh * 0.012), gap = fh * 0.035;
  const flow = (p) => {
    const d = unit(sub(p, crown)), curl = 0.35 * Math.sin(p[0] * 0.011 + p[1] * 0.007);
    return [d[0] * Math.cos(curl) - d[1] * Math.sin(curl), d[0] * Math.sin(curl) + d[1] * Math.cos(curl)];
  };
  const locks = [];
  for (let y = gap / 2; y < h; y += gap) {
    for (let x = gap / 2; x < w; x += gap) {
      let p = [x + (rnd() - 0.5) * gap, y + (rnd() - 0.5) * gap];
      if (cls(p[0], p[1]) !== 2) continue;
      const pts = [p], n = 5 + Math.floor(rnd() * 9);
      for (let k = 0; k < n; k++) {
        p = add(p, mul(flow(p), step));
        if (cls(p[0], p[1]) !== 2) break;
        pts.push(p);
      }
      if (pts.length >= 3) locks.push(pts);
    }
  }
  const lightX = prep.look.light || 0.4;
  g.save();
  locks.forEach((pts, i) => {
    const lit = (pts[0][0] - crown[0]) * lightX > 0 && pts[0][1] < crown[1] + fh * 0.35 && i % 3 === 0;
    g.fillStyle = lit ? C.hairLight : C.hairDark;
    g.globalAlpha = lit ? 0.5 : 0.6;
    inkLine(g, pts, lw * (lit ? 0.45 : 0.7), lw * 0.12, { t0: 0.1, t1: 0.5 });
  });
  // Strays: from just inside the outline, outward, on the top half of the head.
  g.fillStyle = C.hairDark; g.globalAlpha = 0.75;
  for (let k = 0; k < 900; k++) {
    const a = -Math.PI * (0.08 + 0.84 * rnd()), d = [Math.cos(a), Math.sin(a)];
    let r = fh * 0.2, inside = false;
    for (; r < fh * 1.2; r += step * 0.5) { const c = cls(crown[0] + d[0] * r, crown[1] + fh * 0.25 + d[1] * r); if (c === 2) inside = true; else if (inside && c === 0) break; }
    if (!inside || r >= fh * 1.2 || rnd() > 0.02) continue;
    const base = [crown[0] + d[0] * (r - step), crown[1] + fh * 0.25 + d[1] * (r - step)];
    const tip = add(base, mul(rotate(d, (rnd() - 0.5) * 1.4), fh * (0.02 + rnd() * 0.07)));
    inkLine(g, [base, add(lerp(base, tip, 0.5), mul([-d[1], d[0]], fh * 0.025 * (rnd() - 0.5))), tip], lw * 0.3, lw * 0.05, { t0: 0.05, t1: 0.6 });
  }
  g.restore();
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
// corners turned, scaled by how clearly the emotion is read. A drawing loses the small creases and
// tension a photo carries; measured on the drawing, a scowl read 25% angry without these.
const EXPRESS = {   // brow tilt, brow lift, upper lid (+ lowers), lower lid (+ raises), outer droop, corners (+ up), lip press
  Anger: [0.24, 0, 0.22, 0.14, 0, -0.03, 0.35], Disgust: [0.13, 0, 0.1, 0.12, 0, -0.02, 0],
  Sadness: [-0.22, 0.02, 0, 0, 0.22, -0.07, 0], Fear: [-0.16, 0.06, -0.22, 0, 0, -0.02, 0],
  Surprise: [0, 0.12, -0.25, 0, 0, 0, 0], Happiness: [0, 0.02, 0, 0.18, 0, 0.09, 0],
};
function expressive(P, push) {
  const x = push && EXPRESS[push.emotion];
  if (!x || !push.weight) return P;
  const [tilt, lift, lidUp, lidLo, droop, corner, press] = x.map((v) => v * push.weight);
  const Q = P.map((p) => p.slice()), down = unit(sub(P[152], P[10])), right = [-down[1], down[0]], fh = dist(P[10], P[152]);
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

// ---------------------------------------------------------------- strokes
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1]];
const mul = (a, k) => [a[0] * k, a[1] * k];
const unit = (a) => { const l = Math.hypot(a[0], a[1]) || 1; return [a[0] / l, a[1] / l]; };
const rot = (right, down, d) => add(mul(right, d[0]), mul(down, d[1]));
const rotate = (d, a) => [d[0] * Math.cos(a) - d[1] * Math.sin(a), d[0] * Math.sin(a) + d[1] * Math.cos(a)];
const centroid = (ps) => ps.reduce((a, p) => [a[0] + p[0] / ps.length, a[1] + p[1] / ps.length], [0, 0]);

// Catmull-Rom through the points, `per` samples per segment.
function spline(pts, closed, per = 6) {
  const n = pts.length;
  if (n < 3) return pts.slice();
  const get = (i) => (closed ? pts[(i + n) % n] : pts[Math.max(0, Math.min(n - 1, i))]);
  const out = [];
  const segs = closed ? n : n - 1;
  for (let i = 0; i < segs; i++) {
    const p0 = get(i - 1), p1 = get(i), p2 = get(i + 1), p3 = get(i + 2);
    for (let s = 0; s < per; s++) {
      const t = s / per, t2 = t * t, t3 = t2 * t;
      out.push([0, 1].map((k) => 0.5 * (2 * p1[k] + (-p0[k] + p2[k]) * t + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2 + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3)));
    }
  }
  if (!closed) out.push(pts[n - 1]);
  return out;
}
function pathSpline(g, pts, closed) {
  const s = spline(pts, closed);
  g.beginPath(); s.forEach((p, i) => (i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])));
  if (closed) g.closePath();
}
function fillSpline(g, pts, closed) { pathSpline(g, pts, closed); g.fill(); }
function strokeSpline(g, pts) { pathSpline(g, pts, false); g.stroke(); }

// A brush stroke: width from w0 to w1 along the line, tapered at both ends, with a slight wobble.
function inkLine(g, pts, w0, w1, { t0 = 0.18, t1 = 0.18 } = {}) {
  const s = spline(pts, false);
  if (s.length < 2) return;
  const L = [0];
  for (let i = 1; i < s.length; i++) L.push(L[i - 1] + dist(s[i - 1], s[i]));
  const total = L[L.length - 1] || 1, left = [], right = [];
  const seed = s[0][0] * 0.013 + s[0][1] * 0.007;
  for (let i = 0; i < s.length; i++) {
    const t = L[i] / total, a = s[Math.max(0, i - 1)], b = s[Math.min(s.length - 1, i + 1)];
    const nrm = unit([-(b[1] - a[1]), b[0] - a[0]]);
    const taper = Math.min(1, t / t0, (1 - t) / t1);
    const wv = (w0 + (w1 - w0) * t) * (0.2 + 0.8 * Math.sqrt(Math.max(0, taper))) * (1 + 0.12 * Math.sin(t * 13 + seed));
    left.push(add(s[i], mul(nrm, wv / 2))); right.push(add(s[i], mul(nrm, -wv / 2)));
  }
  g.beginPath();
  left.forEach((p, i) => (i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])));
  for (let i = right.length - 1; i >= 0; i--) g.lineTo(right[i][0], right[i][1]);
  g.closePath(); g.fill();
}

function softEllipse(g, c, rx, ry, color) {
  g.save(); g.translate(c[0], c[1]); g.scale(1, ry / Math.max(1e-3, rx));
  softDot(g, [0, 0], rx, color); g.restore();
}
// A soft, wide stroke: overlapping soft dots along the line.
function softStroke(g, pts, r, color) {
  const s = spline(pts, false, 10);
  g.save(); g.globalAlpha = 0.35;
  for (let i = 0; i < s.length; i += 2) softDot(g, s[i], r, color);
  g.restore();
}
function softDot(g, c, r, color) {
  const gr = g.createRadialGradient(c[0], c[1], 0, c[0], c[1], r);
  gr.addColorStop(0, color); gr.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = gr; g.beginPath(); g.arc(c[0], c[1], r, 0, Math.PI * 2); g.fill();
}

// Dots scattered inside `zone` but outside `hole`, from a fixed seed so a redraw does not shimmer.
function stipple(g, zone, hole, count, r, color) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const p of zone) { x0 = Math.min(x0, p[0]); y0 = Math.min(y0, p[1]); x1 = Math.max(x1, p[0]); y1 = Math.max(y1, p[1]); }
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  g.fillStyle = color;
  for (let i = 0; i < count; i++) {
    const p = [x0 + rnd() * (x1 - x0), y0 + rnd() * (y1 - y0)], s = r * (0.6 + rnd() * 0.8);
    if (!inside(p, zone) || inside(p, hole)) continue;
    g.fillRect(p[0] - s / 2, p[1] - s / 2, s, s);
  }
}
function inside(p, poly) {
  let c = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i], b = poly[j];
    if ((a[1] > p[1]) !== (b[1] > p[1]) && p[0] < ((b[0] - a[0]) * (p[1] - a[1])) / (b[1] - a[1]) + a[0]) c = !c;
  }
  return c;
}
