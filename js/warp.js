// From landmarks to pixels: a thin-plate spline (Bookstein 1989) fitted from the
// caricature's control points back to the photo's, evaluated on a grid so the GPU
// only has to texture-map triangles. Also handles the "big head" proportion and
// the portrait framing.

const OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
  377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
const CONTROL = [...new Set([
  ...OVAL,
  70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276,
  33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
  263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
  168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327, 129, 358, 49, 279, 64, 294, 115, 344,
  61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
  78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
  50, 280, 205, 425, 117, 346, 123, 352, 187, 411, 147, 376, 192, 416, 214, 434, 212, 432,
  151, 9, 8, 108, 337, 69, 299, 104, 333, 199, 175, 200,
])];

const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1]];
const mul = (a, k) => [a[0] * k, a[1] * k];

// Face frame in the photo: centre, height, "down" unit vector and pivot under the chin.
export function faceFrame(src) {
  let c = [0, 0];
  for (const i of OVAL) c = add(c, mul(src[i], 1 / OVAL.length));
  const top = src[10], chin = src[152];
  const h = Math.hypot(chin[0] - top[0], chin[1] - top[1]);
  const down = mul(sub(chin, top), 1 / h);
  const right = [-down[1], down[0]];
  const pivot = add(chin, mul(down, 0.14 * h));
  return { c, h, down, right, pivot };
}

// head: head-size factor (1 = unchanged). Returns everything the renderer needs.
export function buildWarp({ src, dst, imgW, imgH, outW, outH, head = 1.25, gridW = 96, gridH = 120 }) {
  const F = faceFrame(src);
  const H = (p) => add(F.pivot, mul(sub(p, F.pivot), head));
  // Caricature proportions: as the head grows, the body shrinks and the neck stretches,
  // so the head reads big against the body (framing alone would undo a plain head scale).
  const body = Math.max(0.5, 1 - 0.75 * (head - 1));
  const neck = mul(F.down, 0.3 * F.h * Math.max(0, head - 1));
  const B = (p) => add(add(F.pivot, mul(sub(p, F.pivot), body)), neck);
  // Output -> photo for the frame border: the head's scale around the head, blending into
  // the body's below the chin. Using the body's everywhere sets a magnified head against a
  // shrunken background and the spline folds (a band of forehead above the hair).
  const toPhoto = (q) => {
    const v = ((q[0] - F.pivot[0]) * F.down[0] + (q[1] - F.pivot[1]) * F.down[1]) / (F.h * head);
    const t = Math.min(1, Math.max(0, (v + 0.2) / 0.8)), w = t * t * (3 - 2 * t);
    const a = add(F.pivot, mul(sub(q, F.pivot), 1 / head));
    const b = add(F.pivot, mul(sub(sub(q, neck), F.pivot), 1 / body));
    return add(a, mul(sub(b, a), w));
  };

  // Control pairs: [caricature-space point, photo point].
  const pairs = [];
  for (const l of CONTROL) pairs.push([H(dst[l]), src[l]]);
  // Two rings around the face carry the hair, ears and forehead with the face:
  // a near ring that follows the outline's exaggeration, and a far one for hair volume.
  for (const k of OVAL) {
    const off = sub(src[k], F.c);
    const len = Math.hypot(off[0], off[1]) || 1;
    const up = -(off[0] * F.down[0] + off[1] * F.down[1]) / len;      // +1 at the top of the head
    const shift = sub(dst[k], src[k]);
    // Beside and below the jaw the ring would push the neck out while the shoulders
    // pull in, which smears the collar into "wings"; the jaw outline alone anchors it.
    if (up < -0.25) continue;
    const f1 = 1.16 + 0.22 * Math.max(0, up);
    const p1 = add(F.c, mul(off, f1));
    pairs.push([H(add(p1, mul(shift, 0.8))), p1]);
    if (up > -0.35) {
      const f2 = 1.5 + 0.4 * Math.max(0, up);
      const p2 = add(F.c, mul(off, f2));
      pairs.push([H(add(p2, mul(shift, 0.45))), p2]);
    }
  }
  // Framing: the (scaled) head, hair included, fills ~62% of the portrait's height.
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const [q] of pairs) {
    x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]); y0 = Math.min(y0, q[1]); y1 = Math.max(y1, q[1]);
  }
  // Neck and shoulders shrink a little, so the head reads bigger.
  for (const dy of [0.6, 1.1, 1.6]) {
    for (const dx of [-1.8, -0.9, 0, 0.9, 1.8]) {
      if (dy < 0.7 && Math.abs(dx) > 1) continue;
      const p = add(F.pivot, add(mul(F.down, dy * F.h), mul(F.right, dx * F.h * 0.75)));
      pairs.push([B(p), p]);
    }
  }
  const chinY = H(src[152])[1];
  const top = Math.min(y0, H(add(F.c, mul(F.down, -0.95 * F.h)))[1]);
  const sigma = Math.min((0.62 * outH) / (chinY - top), (0.92 * outW) / (x1 - x0));
  const tau = [outW / 2 - sigma * (x0 + x1) / 2, 0.07 * outH - sigma * top];
  const toOut = (p) => [sigma * p[0] + tau[0], sigma * p[1] + tau[1]];
  const fromOut = (p) => [(p[0] - tau[0]) / sigma, (p[1] - tau[1]) / sigma];

  const ctl = pairs.map(([q, p]) => [toOut(q), p]);
  const nb = 8;
  for (let i = 0; i <= nb; i++) {
    for (const b of [[(i / nb) * outW, 0], [(i / nb) * outW, outH], [0, (i / nb) * outH], [outW, (i / nb) * outH]]) {
      ctl.push([b, toPhoto(fromOut(b))]);
    }
  }
  const kept = dedupe(ctl, 0.75);
  const tps = fitTPS(kept, outH);
  // The same warp the other way round, photo -> portrait, for shapes traced in the photo (the hair).
  // Every third pair is enough for hair, and a table of it makes thousands of points cheap.
  let table = null;
  const toPortrait = (p) => {
    const N = 48, M = 0.5;                                       // cells, and the margin around the photo as a share of it
    if (!table) {
      const f = fitTPS(dedupe(kept.filter((_, i) => i % 3 === 0).map(([q, s]) => [s, q]), 0.75), outH);
      table = Array.from({ length: (N + 1) ** 2 }, (_, i) => f(((i % (N + 1)) / N * (1 + 2 * M) - M) * imgW, (Math.floor(i / (N + 1)) / N * (1 + 2 * M) - M) * imgH));
    }
    const x = Math.min(N - 1e-6, Math.max(0, ((p[0] / imgW + M) / (1 + 2 * M)) * N)), y = Math.min(N - 1e-6, Math.max(0, ((p[1] / imgH + M) / (1 + 2 * M)) * N));
    const i = Math.floor(x), j = Math.floor(y), u = x - i, v = y - j, a = table[j * (N + 1) + i], b = table[j * (N + 1) + i + 1], c = table[(j + 1) * (N + 1) + i], d = table[(j + 1) * (N + 1) + i + 1];
    return [0, 1].map((k) => (a[k] * (1 - u) + b[k] * u) * (1 - v) + (c[k] * (1 - u) + d[k] * u) * v);
  };

  // Grid: positions in output pixels, uv in the photo (0..1, may fall outside).
  const nv = (gridW + 1) * (gridH + 1);
  const pos = new Float32Array(nv * 2), uv = new Float32Array(nv * 2);
  let v = 0;
  for (let j = 0; j <= gridH; j++) {
    for (let i = 0; i <= gridW; i++, v++) {
      const x = (i / gridW) * outW, y = (j / gridH) * outH;
      const [sx, sy] = tps(x, y);
      pos[v * 2] = x; pos[v * 2 + 1] = y;
      uv[v * 2] = sx / imgW; uv[v * 2 + 1] = sy / imgH;
    }
  }
  const idx = new Uint16Array(gridW * gridH * 6);
  let k = 0;
  for (let j = 0; j < gridH; j++) {
    for (let i = 0; i < gridW; i++) {
      const a = j * (gridW + 1) + i, b = a + 1, c = a + gridW + 1, d = c + 1;
      idx[k++] = a; idx[k++] = c; idx[k++] = b; idx[k++] = b; idx[k++] = c; idx[k++] = d;
    }
  }
  return {
    pos, uv, idx, outW, outH, toPortrait,
    // Landmarks in the output, before and after the face changes (both with the head scaling).
    outBefore: src.map((p) => toOut(H(p))),
    outAfter: dst.map((p) => toOut(H(p))),
    faceH: F.h * head * sigma,
  };
}

function dedupe(ctl, minDist) {
  const kept = [];
  for (const c of ctl) {
    if (!kept.some((k) => Math.hypot(k[0][0] - c[0][0], k[0][1] - c[0][1]) < minDist)) kept.push(c);
  }
  return kept;
}

// Thin-plate spline f: R^2 -> R^2 through pairs [from, to]; coordinates are scaled
// by `scale` for conditioning. Returns (x, y) => [u, v].
export function fitTPS(pairs, scale) {
  const n = pairs.length, m = n + 3;
  const px = new Float64Array(n), py = new Float64Array(n);
  for (let i = 0; i < n; i++) { px[i] = pairs[i][0][0] / scale; py[i] = pairs[i][0][1] / scale; }
  const U = (r2) => (r2 > 1e-20 ? r2 * Math.log(r2) * 0.5 : 0);
  const A = new Float64Array(m * m), rhs = new Float64Array(m * 2);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const dx = px[i] - px[j], dy = py[i] - py[j];
      A[i * m + j] = U(dx * dx + dy * dy);
    }
    A[i * m + i] += 1e-6;
    A[i * m + n] = A[n * m + i] = 1;
    A[i * m + n + 1] = A[(n + 1) * m + i] = px[i];
    A[i * m + n + 2] = A[(n + 2) * m + i] = py[i];
    rhs[i * 2] = pairs[i][1][0] / scale;
    rhs[i * 2 + 1] = pairs[i][1][1] / scale;
  }
  solve(A, rhs, m);
  const w = rhs;
  return (x, y) => {
    x /= scale; y /= scale;
    let u = w[n * 2] + w[(n + 1) * 2] * x + w[(n + 2) * 2] * y;
    let v = w[n * 2 + 1] + w[(n + 1) * 2 + 1] * x + w[(n + 2) * 2 + 1] * y;
    for (let i = 0; i < n; i++) {
      const dx = x - px[i], dy = y - py[i], k = U(dx * dx + dy * dy);
      u += w[i * 2] * k; v += w[i * 2 + 1] * k;
    }
    return [u * scale, v * scale];
  };
}

// In-place Gaussian elimination with partial pivoting; rhs has 2 columns.
function solve(A, rhs, m) {
  for (let c = 0; c < m; c++) {
    let p = c, best = Math.abs(A[c * m + c]);
    for (let r = c + 1; r < m; r++) { const v = Math.abs(A[r * m + c]); if (v > best) { best = v; p = r; } }
    if (p !== c) {
      for (let k = 0; k < m; k++) { const t = A[c * m + k]; A[c * m + k] = A[p * m + k]; A[p * m + k] = t; }
      for (let k = 0; k < 2; k++) { const t = rhs[c * 2 + k]; rhs[c * 2 + k] = rhs[p * 2 + k]; rhs[p * 2 + k] = t; }
    }
    const piv = A[c * m + c];
    for (let r = c + 1; r < m; r++) {
      const f = A[r * m + c] / piv;
      if (!f) continue;
      for (let k = c; k < m; k++) A[r * m + k] -= f * A[c * m + k];
      rhs[r * 2] -= f * rhs[c * 2]; rhs[r * 2 + 1] -= f * rhs[c * 2 + 1];
    }
  }
  for (let r = m - 1; r >= 0; r--) {
    for (let k = 0; k < 2; k++) {
      let s = rhs[r * 2 + k];
      for (let c = r + 1; c < m; c++) s -= A[r * m + c] * rhs[c * 2 + k];
      rhs[r * 2 + k] = s / A[r * m + r];
    }
  }
}
