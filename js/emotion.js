// Reading the face: FACS Action Units from MediaPipe blendshapes, EMFACS-style
// evidence for each basic emotion, and an AffectNet-trained CNN (HSEmotion /
// EmotiEffLib enet_b0_8_va_mtl, Apache-2.0) that predicts how people would label
// the face, plus valence and arousal.

export const EMOTIONS = ['Anger', 'Contempt', 'Disgust', 'Fear', 'Happiness', 'Neutral', 'Sadness', 'Surprise'];

export const EMOTION_INFO = {
  Anger: { word: 'angry', color: '#d64933', v: -0.62, a: 0.62, cues: 'brows pulled down and together, a hard stare, lips pressed or squared' },
  Contempt: { word: 'contemptuous', color: '#8e5cc4', v: -0.48, a: 0.2, cues: 'one mouth corner tightened or raised, not the other' },
  Disgust: { word: 'disgusted', color: '#6b8f2a', v: -0.7, a: 0.32, cues: 'upper lip raised, nose wrinkled, brows lowered' },
  Fear: { word: 'afraid', color: '#2a9d8f', v: -0.62, a: 0.78, cues: 'brows raised and drawn together, upper lids up, lips stretched sideways' },
  Happiness: { word: 'happy', color: '#f2a516', v: 0.82, a: 0.45, cues: 'mouth corners pulled up and out; in a felt smile the cheeks lift and the eyes narrow' },
  Neutral: { word: 'calm', color: '#8a8173', v: 0.0, a: -0.12, cues: 'no strong muscle action' },
  Sadness: { word: 'sad', color: '#3d6fb6', v: -0.7, a: -0.38, cues: 'inner brows lifted, mouth corners pulled down, chin pushed up' },
  Surprise: { word: 'surprised', color: '#e07a2e', v: 0.2, a: 0.85, cues: 'brows raised, eyes wide open, jaw dropped' },
};

// FACS Action Units read from blendshapes. MediaPipe never outputs cheekSquint or
// noseSneer, so AU6 is read from eyeSquint (it cannot be told apart from AU7) and
// AU9 is not measurable here.
export const AUS = [
  { id: 'AU1', name: 'Inner brow raiser', muscle: 'frontalis, medial part', bs: ['browInnerUp'], says: 'lifts the inner ends of the brows: worry, sadness, surprise' },
  { id: 'AU2', name: 'Outer brow raiser', muscle: 'frontalis, lateral part', bs: ['browOuterUpLeft', 'browOuterUpRight'], says: 'arches the outer brows: surprise, interest' },
  { id: 'AU4', name: 'Brow lowerer', muscle: 'corrugator, procerus', bs: ['browDownLeft', 'browDownRight'], says: 'pulls the brows down and together: anger, effort, confusion' },
  { id: 'AU5', name: 'Upper lid raiser', muscle: 'levator palpebrae', bs: ['eyeWideLeft', 'eyeWideRight'], says: 'widens the eyes: surprise, fear, a hard stare' },
  { id: 'AU6/7', name: 'Cheek raiser / lid tightener', muscle: 'orbicularis oculi', bs: ['eyeSquintLeft', 'eyeSquintRight'], says: 'narrows the eyes from below; with a smile it is the mark of a felt (Duchenne) smile' },
  { id: 'AU10', name: 'Upper lip raiser', muscle: 'levator labii superioris', bs: ['mouthUpperUpLeft', 'mouthUpperUpRight'], says: 'raises the upper lip: disgust (it also rises in a broad grin)' },
  { id: 'AU12', name: 'Lip corner puller', muscle: 'zygomaticus major', bs: ['mouthSmileLeft', 'mouthSmileRight'], says: 'the smile muscle: pulls the mouth corners up and out' },
  { id: 'AU14', name: 'Dimpler', muscle: 'buccinator', bs: ['mouthDimpleLeft', 'mouthDimpleRight'], says: 'tightens the mouth corners; on one side only it reads as contempt' },
  { id: 'AU15', name: 'Lip corner depressor', muscle: 'depressor anguli oris', bs: ['mouthFrownLeft', 'mouthFrownRight'], says: 'pulls the mouth corners down: sadness, disgust, doubt' },
  { id: 'AU16', name: 'Lower lip depressor', muscle: 'depressor labii inferioris', bs: ['mouthLowerDownLeft', 'mouthLowerDownRight'], says: 'pulls the lower lip down' },
  { id: 'AU17', name: 'Chin raiser', muscle: 'mentalis', bs: ['mouthShrugLower'], says: 'pushes the chin and lower lip up: doubt, sadness, a pout' },
  { id: 'AU18', name: 'Lip pucker', muscle: 'orbicularis oris', bs: ['mouthPucker'], says: 'purses the lips forward' },
  { id: 'AU20', name: 'Lip stretcher', muscle: 'risorius', bs: ['mouthStretchLeft', 'mouthStretchRight'], says: 'stretches the lips sideways: fear, a grimace' },
  { id: 'AU24', name: 'Lip pressor', muscle: 'orbicularis oris', bs: ['mouthPressLeft', 'mouthPressRight'], says: 'presses the lips together: anger, holding something back' },
  { id: 'AU26', name: 'Jaw drop', muscle: 'jaw relaxed, digastric', bs: ['jawOpen'], says: 'opens the mouth: surprise, fear, laughter' },
  { id: 'AU43', name: 'Eyes closing', muscle: 'levator relaxed', bs: ['eyeBlinkLeft', 'eyeBlinkRight'], says: 'eyelids drooping or shut' },
];

// Blendshapes to push harder when emphasising each emotion ("clarity").
const DIAGNOSTIC = {
  Happiness: { mouthSmileLeft: 1, mouthSmileRight: 1, eyeSquintLeft: 0.7, eyeSquintRight: 0.7, mouthUpperUpLeft: 0.3, mouthUpperUpRight: 0.3 },
  Sadness: { browInnerUp: 1, mouthFrownLeft: 1, mouthFrownRight: 1, mouthShrugLower: 0.7, mouthPressLeft: 0.3, mouthPressRight: 0.3 },
  Surprise: { browInnerUp: 1, browOuterUpLeft: 1, browOuterUpRight: 1, eyeWideLeft: 1, eyeWideRight: 1, jawOpen: 1 },
  Fear: { browInnerUp: 1, browOuterUpLeft: 0.6, browOuterUpRight: 0.6, eyeWideLeft: 1, eyeWideRight: 1, mouthStretchLeft: 1, mouthStretchRight: 1, jawOpen: 0.5, browDownLeft: 0.4, browDownRight: 0.4 },
  Anger: { browDownLeft: 1, browDownRight: 1, eyeSquintLeft: 0.6, eyeSquintRight: 0.6, mouthPressLeft: 0.8, mouthPressRight: 0.8, eyeWideLeft: 0.4, eyeWideRight: 0.4, mouthRollLower: 0.4, mouthRollUpper: 0.4 },
  Disgust: { mouthUpperUpLeft: 1, mouthUpperUpRight: 1, browDownLeft: 0.6, browDownRight: 0.6, mouthShrugLower: 0.6, mouthFrownLeft: 0.5, mouthFrownRight: 0.5, mouthLowerDownLeft: 0.4, mouthLowerDownRight: 0.4 },
  Contempt: { mouthSmileLeft: 1, mouthSmileRight: 1, mouthDimpleLeft: 1, mouthDimpleRight: 1, mouthLeft: 0.6, mouthRight: 0.6 },
  Neutral: {},
};

// Population-relative intensity: 0 at the median photo, 1 at the 99th percentile.
function norm(name, v, bsq) {
  const q = bsq[name];
  if (!q) return Math.max(0, Math.min(1, v));
  const lo = q[49], hi = Math.max(q[98], lo + 0.05);
  return Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
}

export function actionUnits(blend, bsq) {
  const out = {};
  for (const au of AUS) {
    const vals = au.bs.map((n) => norm(n, blend[n] ?? 0, bsq));
    const raw = au.bs.map((n) => blend[n] ?? 0);
    out[au.id] = { ...au, intensity: vals.reduce((a, b) => a + b, 0) / vals.length, raw: Math.max(...raw), sides: vals };
  }
  const smile = out.AU12, dimple = out.AU14;
  out.asym = Math.min(1, Math.abs(smile.sides[0] - smile.sides[1]) * 1.4 + Math.abs(dimple.sides[0] - dimple.sides[1]) * 0.8 +
    0.5 * Math.abs((blend.mouthLeft ?? 0) - (blend.mouthRight ?? 0)));
  return out;
}

// EMFACS-style prototypes (Ekman & Friesen; Matsumoto & Ekman), as soft rules on
// the AU intensities. Returns a probability-like distribution over EMOTIONS.
export function ruleEvidence(au) {
  const I = (k) => au[k].intensity;
  const [a1, a2, a4, a5, a6, a10, a12, a15, a17, a20, a24, a26] =
    ['AU1', 'AU2', 'AU4', 'AU5', 'AU6/7', 'AU10', 'AU12', 'AU15', 'AU17', 'AU20', 'AU24', 'AU26'].map(I);
  const noSmile = 1 - a12;
  const score = {
    Happiness: a12 * (0.75 + 0.25 * a6),
    Sadness: Math.max(a15 * (0.45 + 0.55 * Math.max(a1, a17)), 1.2 * a1 * a4) * noSmile,
    Surprise: Math.min(1, 0.6 * (a1 + a2)) * (0.35 + 0.65 * Math.max(a5, a26)) * (1 - 0.6 * a4),
    Fear: Math.min(1, 1.6 * a1 * a4 * (0.4 + 0.6 * Math.max(a5, a20)) + 0.6 * a20 * a5),
    Anger: a4 * (0.35 + 0.65 * Math.max(a24, a5, 0.6 * a6)) * noSmile * (1 - 0.5 * a1),
    Disgust: a10 * noSmile * (0.45 + 0.55 * Math.max(a4, a17, a15)),
    Contempt: au.asym * (1 - 0.6 * Math.min(a12, 1 - au.asym)),
  };
  const strongest = Math.max(...Object.values(score));
  score.Neutral = Math.max(0.05, 1 - 1.4 * strongest);
  const sum = EMOTIONS.reduce((s, e) => s + score[e] ** 2, 0);
  return EMOTIONS.map((e) => score[e] ** 2 / sum);
}

// Per-expression-blendshape multipliers for the caricature: base 1, plus up to
// `clarity` for the cues of the emotions the face is read as (weighted by probability).
export function clarityWeights(exprNames, probs, clarity) {
  const top = EMOTIONS[probs.indexOf(Math.max(...probs))];
  return exprNames.map((n) => {
    let w = 0;
    EMOTIONS.forEach((e, i) => { w += probs[i] * (DIAGNOSTIC[e][n] ?? 0); });
    // A movement that signals some other emotion, and not the one people read, is pushed less:
    // amplified, it muddies the reading (raised inner brows turn a smile anxious).
    const off = DIAGNOSTIC[top][n] ? 0 : Math.max(0, ...EMOTIONS.map((e) => (e === top ? 0 : DIAGNOSTIC[e][n] ?? 0)));
    return Math.max(0, 1 + clarity * w - 0.8 * off);
  });
}

export function circumplex(probs) {
  let v = 0, a = 0;
  EMOTIONS.forEach((e, i) => { v += probs[i] * EMOTION_INFO[e].v; a += probs[i] * EMOTION_INFO[e].a; });
  return { valence: v, arousal: a };
}

// ---- the CNN ----

let ort = null, session = null, loading = null;

export function loadEmotionModel(modelUrl, ortUrl, wasmUrl, onProgress) {
  if (!loading) {
    loading = (async () => {
      ort = await import(ortUrl);
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.wasmPaths = { wasm: wasmUrl };
      const bytes = await fetchWithProgress(modelUrl, onProgress);
      session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      return session;
    })().catch((e) => { loading = null; throw e; });
  }
  return loading;
}

async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`model ${res.status}`);
  const total = +res.headers.get('content-length') || 0;
  if (!res.body || !total || !onProgress) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length; onProgress(got / total);
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

// Square crop around the landmarks (1.15x their extent), as validated against the
// Python reference on FairFace. pts: [[x, y], ...] in the source's pixel space.
export function cropFace(source, pts, size = 224) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let l = 0; l < 468; l++) {
    const [x, y] = pts[l];
    x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y);
  }
  const side = Math.max(x1 - x0, y1 - y0) * 1.15, cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.fillStyle = '#000'; g.fillRect(0, 0, size, size);
  g.imageSmoothingQuality = 'high';
  g.drawImage(source, cx - side / 2, cy - side / 2, side, side, 0, 0, size, size);
  return c;
}

const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

export async function classify(faceCanvas) {
  if (!session) throw new Error('emotion model not loaded');
  const n = faceCanvas.width;
  const px = faceCanvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, n, n).data;
  const x = new Float32Array(3 * n * n);
  for (let i = 0; i < n * n; i++) {
    for (let ch = 0; ch < 3; ch++) x[ch * n * n + i] = (px[i * 4 + ch] / 255 - MEAN[ch]) / STD[ch];
  }
  const out = await session.run({ input: new ort.Tensor('float32', x, [1, 3, n, n]) });
  const y = out[session.outputNames[0]].data;
  const lg = Array.from(y.slice(0, 8)), m = Math.max(...lg);
  const e = lg.map((v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
  return { probs: e.map((v) => v / s), valence: y[8], arousal: y[9] };
}

// The network learned from people's labels; the rules are a coarse sketch of FACS
// prototypes that MediaPipe's blendshapes only partly cover. So the rules get a say
// (up to 30%) only when the network itself is unsure.
export function ruleWeight(cnn) {
  return cnn ? 0.05 + 0.25 * (1 - Math.max(...cnn)) ** 2 : 1;
}

export function fuse(cnn, rule) {
  if (!cnn) return rule.slice();
  const w = ruleWeight(cnn);
  const p = cnn.map((v, i) => (1 - w) * v + w * rule[i]);
  const s = p.reduce((a, b) => a + b, 0);
  return p.map((v) => v / s);
}
