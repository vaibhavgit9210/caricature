// The face space fitted on 45k FairFace faces by tools/fit_facespace.py.
// Mirrors that script: align a face to the average, split its shape into
// identity + expression + head pose, measure named features against the
// population, and build the caricature shape (exaggerate the difference
// from the average, Brennan 1985; exaggerate the expression, Calder 1997).

export const N = 468;

const REGIONS = {
  outline: [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
    377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109],
  eyes: [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
  brows: [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
  nose: [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327, 129, 358, 49, 279, 64, 294, 48, 278, 115, 344],
  mouth: [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191],
  chin: [152, 148, 176, 377, 400, 175, 199, 200, 18, 201, 421, 208, 428, 171, 396],
};

// Which region a caricaturist would push harder when a named feature stands out.
export const FEATURE_REGION = {
  faceLength: 'outline', jawWidth: 'outline', eyeSpacing: 'eyes', eyeSize: 'eyes', eyeOpen: 'eyes',
  eyeTilt: 'eyes', browHeight: 'brows', noseLength: 'nose', noseWidth: 'nose', mouthWidth: 'mouth',
  lipFullness: 'mouth', philtrum: 'mouth', chinLength: 'chin',
};

// Never amplified: gaze is not expression, and MediaPipe never outputs these two.
const NOT_AMPLIFIED = /^eyeLook|^cheekSquint|^noseSneer/;

// The features a caricaturist leans on: the most distinctive ones, one per region so nothing
// contradicts, and never eye openness, which viewers read as expression (wide eyes look surprised).
export function hookFeatures(feats) {
  const seen = new Set();
  return feats.filter((f) => f.reliable && f.id !== 'eyeOpen').sort((x, y) => Math.abs(y.z) - Math.abs(x.z))
    .filter((f) => !seen.has(FEATURE_REGION[f.id]) && seen.add(FEATURE_REGION[f.id])).slice(0, 3);
}

// How far the caricaturist's push goes, as a share of the feature itself. A feature's spread
// across faces is only 3-8% of its size, so a share of the difference stays under the ~10% change
// people notice; artists push to a size instead. At Classic (hook 1) the first feature changes by
// 50%, the second and third by 28%, each times min(1, |z| / 1.5), the first never under 20% so a
// plain face still reads; Wild doubles it. HOOK_SCALE turns that share into each feature's own
// geometry (a longer face also narrows; eyes are never enlarged much on their own).
const HOOK_RANK = [0.5, 0.28, 0.28];
const HOOK_SCALE = { faceLength: 0.67, jawWidth: 0.5, eyeSpacing: 1, eyeSize: 0.6, eyeTilt: 1, browHeight: 1,
  noseLength: 1, noseWidth: 1, mouthWidth: 1, lipFullness: 1, philtrum: 1, chinLength: 1 };
// How far each can go before the face stops working (eyes into the nose, a jaw of no width).
const HOOK_LIMIT = { faceLength: [-0.4, 0.7], jawWidth: [-0.55, 1], eyeSpacing: [-0.5, 0.6], eyeSize: [-0.4, 0.5], eyeTilt: [-1, 1],
  browHeight: [-0.5, 0.8], noseLength: [-0.45, 1], noseWidth: [-0.5, 0.9], mouthWidth: [-0.4, 0.8], lipFullness: [-0.6, 1],
  philtrum: [-0.6, 1], chinLength: [-0.5, 1] };
const EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
const EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466];

export async function loadFaceSpace(base) {
  const [meta, buf] = await Promise.all([
    fetch(base + 'facespace.json').then((r) => r.json()),
    fetch(base + 'facespace.bin').then((r) => r.arrayBuffer()),
  ]);
  return new FaceSpace(meta, buf);
}

export class FaceSpace {
  constructor(meta, buf) {
    this.meta = meta;
    const L = meta.layout;
    const size = (k) => L[k].shape.reduce((a, b) => a * b, 1);
    const f32 = (k) => new Float32Array(buf, L[k].offset, size(k));
    this.mean = f32('mean');
    this.B = f32('B');
    this.P = f32('P');
    this.pcs = f32('pcs');
    this.K = L.pcs.shape[0];
    this.sd = meta.pcaSd;
    this.names = meta.blendshapeNames;
    this.exprIdx = meta.exprIdx;
    this.exprNames = this.exprIdx.map((j) => this.names[j]);
    this.amplifiable = this.exprNames.map((n) => !NOT_AMPLIFIED.test(n));
    this.b0 = meta.b0;
    this.rigid = meta.rigid;
    this.features = meta.features;

    // Look-alike sample: int8 PCA coefficients -> z-scores.
    const [ns, K] = L.sample.shape;
    const q = new Int8Array(buf, L.sample.offset, ns * K);
    this.sampleZ = new Float32Array(ns * K);
    this.sampleDist = new Float64Array(ns);
    for (let i = 0; i < ns; i++) {
      let s2 = 0;
      for (let k = 0; k < K; k++) {
        const z = (q[i * K + k] * meta.sampleScale[k]) / this.sd[k];
        this.sampleZ[i * K + k] = z;
        s2 += z * z;
      }
      this.sampleDist[i] = Math.sqrt(s2);
    }
    this.nSample = ns;
    this.sortedDist = Float64Array.from(this.sampleDist).sort();

    // Soft region masks on the average face (sigma 0.07 eye-corner units).
    this.regionW = {};
    for (const [r, idx] of Object.entries(REGIONS)) {
      const w = new Float32Array(N);
      for (let l = 0; l < N; l++) {
        let best = Infinity;
        for (const j of idx) {
          const dx = this.mean[l * 3] - this.mean[j * 3], dy = this.mean[l * 3 + 1] - this.mean[j * 3 + 1];
          best = Math.min(best, dx * dx + dy * dy);
        }
        w[l] = Math.exp(-best / (0.07 * 0.07));
      }
      this.regionW[r] = w;
    }
  }

  // Similarity transform (scale s, rotation R row-major, translation t) taking the
  // face's rigid points onto the average face's: aligned = s R x + t.
  align(X) {
    const n = this.rigid.length, a = [], b = [];
    for (const j of this.rigid) {
      a.push([X[j * 3], X[j * 3 + 1], X[j * 3 + 2]]);
      b.push([this.mean[j * 3], this.mean[j * 3 + 1], this.mean[j * 3 + 2]]);
    }
    return similarity(a, b, n);
  }

  // points: 478 (or 468) landmarks as [x, y, z] in pixels (z scaled like x).
  // blend: object name -> score (MediaPipe's 52 blendshapes).
  analyze(points, blend) {
    const X = new Float64Array(N * 3);
    for (let l = 0; l < N; l++) {
      X[l * 3] = points[l][0]; X[l * 3 + 1] = points[l][1]; X[l * 3 + 2] = points[l][2];
    }
    const { s, R, t } = this.align(X);
    const S = new Float64Array(N * 3);
    for (let l = 0; l < N; l++) {
      const x = X[l * 3], y = X[l * 3 + 1], z = X[l * 3 + 2];
      for (let r = 0; r < 3; r++) S[l * 3 + r] = s * (R[r * 3] * x + R[r * 3 + 1] * y + R[r * 3 + 2] * z) + t[r];
    }
    // Head pose, exactly as in the fitting script (R^T is the head's rotation).
    const yaw = Math.asin(Math.max(-1, Math.min(1, R[6])));
    const pitch = Math.atan2(-R[7], R[8]);
    const pose = [yaw, pitch, yaw * yaw, pitch * pitch, yaw * pitch];

    // Expression displacement relative to the neutral reference b0.
    const D3 = N * 3, nE = this.exprIdx.length;
    const bx = new Float64Array(nE);
    for (let k = 0; k < nE; k++) {
      const name = this.exprNames[k];
      const v = blend[name] ?? 0;
      bx[k] = Math.max(-0.5, Math.min(1, v - this.b0[this.exprIdx[k]]));
    }
    const E = new Float64Array(D3), Pp = new Float64Array(D3);
    for (let k = 0; k < nE; k++) {
      if (!bx[k]) continue;
      const row = this.B.subarray(k * D3, (k + 1) * D3);
      for (let d = 0; d < D3; d++) E[d] += bx[k] * row[d];
    }
    for (let p = 0; p < 5; p++) {
      const row = this.P.subarray(p * D3, (p + 1) * D3);
      for (let d = 0; d < D3; d++) Pp[d] += pose[p] * row[d];
    }
    // Neutral, frontal identity shape and its deviation from the average face.
    const Nn = new Float64Array(D3), D = new Float64Array(D3);
    for (let d = 0; d < D3; d++) Nn[d] = S[d] - E[d] - Pp[d];
    // Camera distance, like pose, is not identity: a close selfie magnifies the nose and
    // shrinks the face's edges along G = z * (x, y). Least-squares kappa along G, as in
    // tools/fit_facespace.py, moves the face to the dataset's average viewing distance.
    let gd = 0, gg = 0;
    for (const l of this.meta.perspPoints) {
      for (let r = 0; r < 2; r++) {
        const g = S[l * 3 + 2] * S[l * 3 + r];
        gd += g * (Nn[l * 3 + r] - this.mean[l * 3 + r]); gg += g * g;
      }
    }
    const kappa = -gd / gg;
    for (let l = 0; l < N; l++) {
      Nn[l * 3] += kappa * S[l * 3 + 2] * S[l * 3];
      Nn[l * 3 + 1] += kappa * S[l * 3 + 2] * S[l * 3 + 1];
    }
    for (let d = 0; d < D3; d++) D[d] = Nn[d] - this.mean[d];
    const c = new Float64Array(this.K), z = new Float64Array(this.K);
    for (let k = 0; k < this.K; k++) {
      const row = this.pcs.subarray(k * D3, (k + 1) * D3);
      let acc = 0;
      for (let d = 0; d < D3; d++) acc += row[d] * D[d];
      c[k] = acc;
      z[k] = acc / this.sd[k];
    }
    const dist = Math.hypot(...z);
    const distinctPct = percentileOf(this.sortedDist, dist);

    // Where the expression moves the face a lot, the linear model can't fully take it
    // out (MediaPipe's scores saturate at 1 while a laugh keeps stretching), so the
    // identity estimate there is less trustworthy and gets pushed less.
    const conf = new Float32Array(N);
    for (let l = 0; l < N; l++) {
      const m = Math.hypot(E[l * 3], E[l * 3 + 1]) / 0.035;
      conf[l] = 1 / (1 + m * m);
    }

    // Look-alike norm: the 40 sample faces nearest in face space.
    const K = this.K, nn = [];
    for (let i = 0; i < this.nSample; i++) {
      let d2 = 0;
      for (let k = 0; k < K; k++) { const e = this.sampleZ[i * K + k] - z[k]; d2 += e * e; }
      nn.push([d2, i]);
    }
    nn.sort((a, b) => a[0] - b[0]);
    const cLocal = new Float64Array(K);
    for (let m = 0; m < 40; m++) {
      const i = nn[m][1];
      for (let k = 0; k < K; k++) cLocal[k] += (this.sampleZ[i * K + k] * this.sd[k]) / 40;
    }
    const Dhat = new Float64Array(D3), DhatLocal = new Float64Array(D3);
    for (let k = 0; k < K; k++) {
      const row = this.pcs.subarray(k * D3, (k + 1) * D3);
      const ck = c[k], cl = c[k] - cLocal[k];
      for (let d = 0; d < D3; d++) { Dhat[d] += ck * row[d]; DhatLocal[d] += cl * row[d]; }
    }

    // Named measurements on the neutral shape, as percentiles of the population.
    // `reliable` is false when the expression is moving the points the measure uses.
    const feats = this.features.map((f) => {
      const value = FEATURE_FN[f.id](Nn);
      const pct = percentileFromQuantiles(f.q, value);
      const pts = FEATURE_POINTS[f.id];
      const reliable = Math.min(...pts.map((l) => conf[l])) > 0.5;
      return { id: f.id, label: f.label, low: f.low, high: f.high, value, pct, z: probit(pct), reliable };
    });
    const focus = this.regionBoost(feats.filter((f) => f.reliable));

    return { X, S, s, R, t, yaw, pitch, kappa, bx, E, Nn, Dhat, DhatLocal, c, z, dist, distinctPct, feats, focus, conf };
  }

  // Per-landmark extra push for the regions of the three most distinctive features,
  // the way an artist leans on a person's "hook": 0.15-0.6, more for rarer features,
  // less for the second and third. caricature()'s `focus` scales it.
  regionBoost(feats) {
    const top = [...feats].sort((x, y) => Math.abs(y.z) - Math.abs(x.z)).slice(0, 3);
    const m = new Float32Array(N);
    top.forEach((f, rank) => {
      const extra = (0.15 + 0.3 * Math.min(1.5, Math.max(0, Math.abs(f.z) - 0.5))) * [1, 0.8, 0.6][rank];
      const w = this.regionW[FEATURE_REGION[f.id]];
      for (let l = 0; l < N; l++) m[l] = Math.max(m[l], w[l] * extra);
    });
    return m;
  }

  // The caricature: image-space [x, y] for all 468 landmarks.
  //   identity   - exaggeration of the difference from the norm (1 = photo)
  //   expression - exaggeration of the expression (1 = photo)
  //   weights    - optional per-blendshape multipliers (emphasise the cues of one emotion)
  //   norm       - 'everyone' (balanced average) or 'lookalikes' (40 nearest faces)
  //   focus      - how much harder the most distinctive features are pushed (0 = uniform)
  //   hook       - the caricaturist's push on the top three features (0 = off, as in the lab)
  //   reach      - how far past its full range a movement may be pushed (1.3 = 30%)
  //   cues       - optional extra activation per movement (exprNames order): the textbook cues
  //                of the emotion people read, added even where the photo barely shows them
  caricature(a, { identity = 1, expression = 1, weights = null, norm = 'everyone', focus = 1, hook = 0, reach = 1.3, cues = null } = {}) {
    const D3 = N * 3, nE = this.exprIdx.length;
    // Extra activation per movement, softly capped: no movement goes more than `reach` past
    // its full range (and not below -0.3), so a big grin stays a grin, not a grimace.
    const Eamp = new Float64Array(D3);
    for (let k = 0; k < nE; k++) {
      if (!this.amplifiable[k]) continue;
      const want = (expression - 1) * a.bx[k] * (weights ? weights[k] : 1) + (cues ? cues[k] : 0);
      if (!want) continue;
      const now = this.b0[this.exprIdx[k]] + a.bx[k];
      const room = want > 0 ? Math.max(0, reach - now) : Math.max(0, now + 0.3);
      const extra = room > 1e-6 ? Math.sign(want) * room * (1 - Math.exp(-Math.abs(want) / room)) : 0;
      if (!extra) continue;
      const row = this.B.subarray(k * D3, (k + 1) * D3);
      for (let d = 0; d < D3; d++) Eamp[d] += extra * row[d];
    }
    const id = norm === 'lookalikes' ? a.DhatLocal : a.Dhat;
    const out = new Array(N);
    const { s, R, t } = a;
    for (let l = 0; l < N; l++) {
      const v = [0, 0, 0], wl = (identity - 1) * (1 + focus * a.focus[l]) * a.conf[l];
      for (let r = 0; r < 3; r++) {
        const d = l * 3 + r;
        v[r] = a.S[d] + wl * id[d] + Eamp[d] - t[r];
      }
      // Back to the image: x = R^T (S - t) / s
      out[l] = [
        (R[0] * v[0] + R[3] * v[1] + R[6] * v[2]) / s,
        (R[1] * v[0] + R[4] * v[1] + R[7] * v[2]) / s,
      ];
    }
    if (hook) out.pushed = this.hooks(out, a, hook);
    keepAnatomy(out, a.X);
    return out;
  }

  // The caricaturist's push (Redman 1984; Richmond 2011). The statistical push above moves a
  // feature by a share of its difference from the average, which for a 97th-percentile nose is a
  // few pixels: true, but invisible. Artists pick the one to three features that make the face
  // theirs and push those by a visible share of the feature itself, in the measured direction.
  // Moves `out` (image-space points) in place; returns what was pushed and by how much.
  hooks(out, a, hook) {
    const feats = hookFeatures(a.feats);
    const o = out[168], top = out[10], chin = out[152];
    const h = Math.hypot(chin[0] - top[0], chin[1] - top[1]);
    const dn = [(chin[0] - top[0]) / h, (chin[1] - top[1]) / h], rt = [dn[1], -dn[0]];
    // u across the face, v down it, in face heights, from between the eyes.
    const U = out.map((p) => ((p[0] - o[0]) * rt[0] + (p[1] - o[1]) * rt[1]) / h);
    const V = out.map((p) => ((p[0] - o[0]) * dn[0] + (p[1] - o[1]) * dn[1]) / h);
    const du = new Float64Array(N), dv = new Float64Array(N);
    const avg = (idx, A) => idx.reduce((s, l) => s + A[l], 0) / idx.length;
    const clamp01 = (x) => Math.min(1, Math.max(0, x));
    const W = this.regionW;
    const pushed = feats.map((f, rank) => {
      const [lo, hi] = HOOK_LIMIT[f.id];
      const m = Math.min(hi, Math.max(lo, Math.sign(f.z) * Math.max(rank ? 0 : 0.2, HOOK_RANK[rank] * Math.min(1, Math.abs(f.z) / 1.5)) * HOOK_SCALE[f.id] * hook));
      for (let l = 0; l < N; l++) {
        switch (f.id) {
          // A longer nose (or upper lip) pushes the mouth down, and the chin gives back half of it, as
          // in Richmond's string-and-pulleys: a face that simply got longer below the eyes reads as a
          // dropped jaw (surprise, fear) rather than as a nose.
          // The stretch starts below the lower lids: starting between the eyes it opened them, and wide
          // eyes read as fear.
          case 'noseLength': case 'philtrum': {
            const [a0, a1] = f.id === 'noseLength' ? [168, 2] : [2, 0], v0 = Math.max(V[a0], V[145], V[374]);
            const t = clamp01((V[l] - v0) / (V[a1] - v0)), give = clamp01((V[l] - V[14]) / (V[152] - V[14]));
            const shift = m * (V[a1] - V[a0]), back = Math.sign(m) * Math.min(0.5 * Math.abs(shift), 0.3 * (V[152] - V[14]));
            dv[l] += shift * t - back * give; break;
          }
          case 'chinLength':     // below the lower lip, stretched or squashed
            if (V[l] > V[17]) dv[l] += m * (V[l] - V[17]);
            break;
          case 'eyeSpacing': {   // each eye, with its brow, slides out or in; the bridge stays put
            const w = Math.max(W.eyes[l], 0.85 * W.brows[l]) * clamp01((Math.abs(U[l]) - 0.01) / 0.02);
            du[l] += Math.sign(U[l]) * m * ((U[362] - U[133]) / 2) * w; break;
          }
          case 'eyeSize': case 'eyeTilt': {
            const c = U[l] < 0 ? EYE_R : EYE_L, uc = avg(c, U), vc = avg(c, V), w = W.eyes[l];
            if (f.id === 'eyeSize') { du[l] += m * w * (U[l] - uc); dv[l] += m * w * (V[l] - vc); }
            else dv[l] -= m * 0.35 * w * (Math.abs(U[l]) - Math.abs(uc));   // up-turned: outer corners up
            break;
          }
          case 'browHeight':     // higher brows, or lower and heavier ones (never into the eyes)
            dv[l] -= m * ((V[159] - V[105] + V[386] - V[334]) / 2) * W.brows[l];
            break;
          case 'noseWidth':
            du[l] += m * W.nose[l] * (U[l] - (U[129] + U[358]) / 2); break;
          case 'mouthWidth':
            du[l] += m * W.mouth[l] * (U[l] - (U[61] + U[291]) / 2); break;
          case 'lipFullness':
            dv[l] += m * W.mouth[l] * (V[l] - (V[13] + V[14]) / 2); break;
          case 'faceLength':     // longer and narrower, or rounder and wider
            dv[l] += m * (V[l] - V[6]); du[l] -= 0.5 * m * U[l]; break;
          case 'jawWidth': {     // the jaw flares out or draws in; the chin follows less, or the face ends in a point
            const t = clamp01((V[l] - V[2]) / (V[152] - V[2])), c = clamp01((t - 0.45) / 0.45);
            du[l] += m * U[l] * t * t * (3 - 2 * t) * (1 - 0.45 * c * c * (3 - 2 * c)); break;
          }
        }
      }
      return { id: f.id, word: f.pct >= 0.5 ? f.high : f.low, amount: m };
    });
    // However the pushes combine, the nose stays above the mouth and the mouth above the chin: each
    // gap keeps at least 40% of its height (Wild once put the mouth on the nose).
    for (const [a, b] of [[2, 0], [17, 152]]) {
      const lack = 0.4 * (V[b] - V[a]) - (V[b] + dv[b] - V[a] - dv[a]);
      if (lack > 0) for (let l = 0; l < N; l++) if (V[l] >= V[b] - 1e-9) dv[l] += lack;
    }
    for (let l = 0; l < N; l++) {
      out[l] = [out[l][0] + (du[l] * rt[0] + dv[l] * dn[0]) * h, out[l][1] + (du[l] * rt[1] + dv[l] * dn[1]) * h];
    }
    return pushed;
  }
}

// Eyelids keep at least 45% of the photo's opening, and lips never cross.
const LIDS = [[159, 145], [158, 153], [160, 144], [157, 154], [161, 163],
  [386, 374], [385, 380], [387, 373], [384, 381], [388, 390]];
const LIPS = [[13, 14], [82, 87], [81, 178], [80, 88], [312, 317], [311, 402], [310, 318]];
function keepAnatomy(out, X) {
  const p = (l) => [X[l * 3], X[l * 3 + 1]];
  const top = p(10), chin = p(152);
  const h = Math.hypot(chin[0] - top[0], chin[1] - top[1]);
  const down = [(chin[0] - top[0]) / h, (chin[1] - top[1]) / h];
  const along = (u, v) => (v[0] - u[0]) * down[0] + (v[1] - u[1]) * down[1];
  const separate = (a, b, min) => {
    const gap = along(out[a], out[b]);
    if (gap >= min) return;
    const push = (min - gap) / 2;
    out[a] = [out[a][0] - down[0] * push, out[a][1] - down[1] * push];
    out[b] = [out[b][0] + down[0] * push, out[b][1] + down[1] * push];
  };
  for (const [u, l] of LIDS) { const g = along(p(u), p(l)); separate(u, l, g < 0 ? g : 0.45 * g); }
  for (const [u, l] of LIPS) separate(u, l, Math.min(0, along(p(u), p(l))));
}

// ---- named measurements (same formulas as tools/fit_facespace.py) ----
const P = (S, i) => [S[i * 3], S[i * 3 + 1]];
const dd = (S, a, b) => Math.hypot(S[a * 3] - S[b * 3], S[a * 3 + 1] - S[b * 3 + 1]);
const faceH = (S) => dd(S, 10, 152);
const eyeW = (S) => (dd(S, 33, 133) + dd(S, 362, 263)) / 2;
const FEATURE_FN = {
  faceLength: (S) => faceH(S) / dd(S, 234, 454),
  jawWidth: (S) => dd(S, 172, 397) / dd(S, 234, 454),
  eyeSpacing: (S) => dd(S, 133, 362) / eyeW(S),
  eyeSize: (S) => eyeW(S) / dd(S, 234, 454),
  eyeOpen: (S) => (dd(S, 159, 145) / dd(S, 33, 133) + dd(S, 386, 374) / dd(S, 362, 263)) / 2,
  eyeTilt: (S) => {
    const [a, b, c, d] = [P(S, 33), P(S, 133), P(S, 362), P(S, 263)];
    return ((Math.atan2(b[1] - a[1], b[0] - a[0]) + Math.atan2(c[1] - d[1], d[0] - c[0])) * 90) / Math.PI;
  },
  browHeight: (S) => ((S[159 * 3 + 1] - S[105 * 3 + 1]) + (S[386 * 3 + 1] - S[334 * 3 + 1])) / 2 / faceH(S),
  noseLength: (S) => dd(S, 168, 2) / faceH(S),
  noseWidth: (S) => dd(S, 129, 358) / dd(S, 133, 362),
  mouthWidth: (S) => dd(S, 61, 291) / dd(S, 234, 454),
  lipFullness: (S) => (dd(S, 0, 13) + dd(S, 14, 17)) / dd(S, 61, 291),
  philtrum: (S) => dd(S, 2, 0) / faceH(S),
  chinLength: (S) => dd(S, 17, 152) / faceH(S),
};

const FEATURE_POINTS = {
  faceLength: [10, 152, 234, 454], jawWidth: [172, 397, 234, 454], eyeSpacing: [133, 362, 33, 263],
  eyeSize: [33, 133, 362, 263, 234, 454], eyeOpen: [159, 145, 386, 374, 33, 133, 362, 263],
  eyeTilt: [33, 133, 362, 263], browHeight: [159, 105, 386, 334, 10, 152], noseLength: [168, 2, 10, 152],
  noseWidth: [129, 358, 133, 362], mouthWidth: [61, 291, 234, 454], lipFullness: [0, 13, 14, 17, 61, 291],
  philtrum: [2, 0, 10, 152], chinLength: [17, 152, 10],
};

// ---- small numerics ----

// Percentile (0..1) of v given the 1st..99th percentiles q[0..98].
export function percentileFromQuantiles(q, v) {
  if (v <= q[0]) return Math.max(0.002, 0.01 * Math.exp((v - q[0]) / Math.max(1e-9, q[1] - q[0])));
  if (v >= q[98]) return Math.min(0.998, 1 - 0.01 * Math.exp(-(v - q[98]) / Math.max(1e-9, q[98] - q[97])));
  let i = 0;
  while (q[i + 1] < v) i++;
  const f = (v - q[i]) / Math.max(1e-12, q[i + 1] - q[i]);
  return 0.01 * (i + 1 + f);
}

function percentileOf(sorted, v) {
  let lo = 0, hi = sorted.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (sorted[m] < v) lo = m + 1; else hi = m; }
  return Math.min(0.998, Math.max(0.002, lo / sorted.length));
}

// Inverse standard normal CDF (Acklam's rational approximation).
export function probit(p) {
  p = Math.min(1 - 1e-6, Math.max(1e-6, p));
  const a = [-39.6968302866538, 220.946098424521, -275.928510446969, 138.357751867269, -30.6647980661472, 2.50662827745924];
  const b = [-54.4760987982241, 161.585836858041, -155.698979859887, 66.8013118877197, -13.2806815528857];
  const c = [-0.00778489400243029, -0.322396458041136, -2.40075827716184, -2.54973253934373, 4.37466414146497, 2.93816398269878];
  const d = [0.00778469570904146, 0.32246712907004, 2.445134137143, 3.75440866190742];
  const lo = 0.02425;
  if (p < lo) {
    const q = Math.sqrt(-2 * Math.log(p));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  if (p > 1 - lo) return -probit(1 - p);
  const q = p - 0.5, r = q * q;
  return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
    (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}

// Least-squares similarity b ~ s R a + t (Horn 1987, unit quaternions).
export function similarity(a, b, n) {
  const ma = [0, 0, 0], mb = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { ma[k] += a[i][k] / n; mb[k] += b[i][k] / n; }
  const S = new Float64Array(9);
  let va = 0;
  for (let i = 0; i < n; i++) {
    const p = [a[i][0] - ma[0], a[i][1] - ma[1], a[i][2] - ma[2]];
    const q = [b[i][0] - mb[0], b[i][1] - mb[1], b[i][2] - mb[2]];
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) S[r * 3 + c] += p[r] * q[c];
    va += p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
  }
  const [xx, xy, xz, yx, yy, yz, zx, zy, zz] = S;
  const Nm = [
    [xx + yy + zz, yz - zy, zx - xz, xy - yx],
    [yz - zy, xx - yy - zz, xy + yx, zx + xz],
    [zx - xz, xy + yx, -xx + yy - zz, yz + zy],
    [xy - yx, zx + xz, yz + zy, -xx - yy + zz],
  ];
  const { values, vectors } = jacobiEigen(Nm);
  let best = 0;
  for (let i = 1; i < 4; i++) if (values[i] > values[best]) best = i;
  const [w, x, y, z] = vectors.map((row) => row[best]);
  const R = [
    w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (y * x + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
    2 * (z * x - w * y), 2 * (z * y + w * x), w * w - x * x - y * y + z * z,
  ];
  let num = 0;
  for (let i = 0; i < n; i++) {
    const p = [a[i][0] - ma[0], a[i][1] - ma[1], a[i][2] - ma[2]];
    const q = [b[i][0] - mb[0], b[i][1] - mb[1], b[i][2] - mb[2]];
    for (let r = 0; r < 3; r++) num += q[r] * (R[r * 3] * p[0] + R[r * 3 + 1] * p[1] + R[r * 3 + 2] * p[2]);
  }
  const s = num / va;
  const t = [0, 1, 2].map((r) => mb[r] - s * (R[r * 3] * ma[0] + R[r * 3 + 1] * ma[1] + R[r * 3 + 2] * ma[2]));
  return { s, R, t };
}

// Cyclic Jacobi eigen-decomposition of a small symmetric matrix (columns = eigenvectors).
function jacobiEigen(A0) {
  const n = A0.length, A = A0.map((r) => r.slice());
  const V = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
    if (off < 1e-22) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(A[p][q]) < 1e-300) continue;
        const theta = (A[q][q] - A[p][p]) / (2 * A[p][q]);
        const tt = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(tt * tt + 1), s = tt * c;
        for (let k = 0; k < n; k++) {
          const akp = A[k][p], akq = A[k][q];
          A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p][k], aqk = A[q][k];
          A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  return { values: A.map((r, i) => r[i]), vectors: V };
}
