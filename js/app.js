import { FilesetResolver, FaceLandmarker, ImageSegmenter } from '../vendor/mediapipe/vision_bundle.mjs';
import { loadFaceSpace, hookFeatures } from './facespace.js';
import {
  EMOTIONS, EMOTION_INFO, actionUnits, ruleEvidence, clarityWeights, circumplex,
  loadEmotionModel, cropFace, classify, fuse, ruleWeight,
} from './emotion.js';
import { buildWarp } from './warp.js';
import { LIN, unlin, lab, rgbFromLab, hex } from './color.js';
import { study } from './study.js';
import { drawCaricature, irises } from './drawing.js';
import { Renderer } from './render.js';

const ROOT = new URL('../', import.meta.url);
const at = (p) => new URL(p, ROOT).href;
const NOTES_URL = 'https://caricature-brain.vaibhavpro9210.workers.dev/notes';
// A local test server may stand in for the painter, but only on a local page: anywhere else a
// crafted link could send someone's photo to another host.
const PAINT_URL = (/^(localhost|127\.0\.0\.1)$/.test(location.hostname) && new URLSearchParams(location.search).get('paintUrl'))
  || 'https://caricature-brain.vaibhavpro9210.workers.dev/paint';
const PAINT_STYLES = { painted: 'oil paint', gouache: 'gouache', ink: 'ink and wash', pop: 'pop art' };
const STRENGTH_WORDS = { likeness: 'keep the likeness exactly', bold: 'push a little further', wild: 'push much further' };
// How the drawing pushed each feature, in words: [more, less] (facespace.js hooks).
const PUSH_WORDS = { faceLength: ['longer and narrower', 'rounder and wider'], jawWidth: ['broader', 'narrower'],
  eyeSpacing: ['further apart', 'closer together'], eyeSize: ['bigger', 'smaller'], eyeTilt: ['more up-turned', 'more down-turned'],
  browHeight: ['higher', 'lower'], noseLength: ['longer', 'shorter'], noseWidth: ['wider', 'narrower'], mouthWidth: ['wider', 'narrower'],
  lipFullness: ['fuller', 'thinner'], philtrum: ['longer', 'shorter'], chinLength: ['longer', 'shorter'] };
const OUT_W = 1080, OUT_H = 1350, MAX_SIDE = 1600;
const PAPER = [0.961, 0.937, 0.894];

// focus: how much harder the three most distinctive features are pushed (0 = uniform, as in the lab).
// hook: the caricaturist's push on those features (facespace.js hooks); null = follow the Features
// slider. Style 5 is the drawing, 3 the warped photo.
const PRESETS = {
  lab: { identity: 1.25, expression: 1.5, head: 1.0, focus: 0, hook: 0, cue: 0, style: 3 },   // the strengths used in the lab studies
  classic: { identity: 1.6, expression: 2.1, head: 1.6, focus: 1.5, hook: null, cue: null, reach: 1.45, style: 5 },
  wild: { identity: 2.2, expression: 2.8, head: 1.85, focus: 3, hook: null, cue: null, reach: 1.6, style: 5 },
};
const hookOf = (s) => s.hook ?? 1.2 * (Math.max(0, s.identity - 1) / 0.6) ** 0.8;   // Classic 1.2, Wild 2.1
const cueOf = (s) => s.cue ?? Math.max(0, s.expression - 1) * 0.75;     // Classic's +110% = 0.8
// The textbook movements of each emotion (EMFACS-style, as MediaPipe names them), added in the
// caricature when the face is clearly read that way: a caricaturist makes the reading unmistakable.
const CUES = {
  Happiness: { mouthSmileLeft: 0.6, mouthSmileRight: 0.6, eyeSquintLeft: 0.35, eyeSquintRight: 0.35, mouthUpperUpLeft: 0.2, mouthUpperUpRight: 0.2 },
  Sadness: { browInnerUp: 0.6, browDownLeft: 0.15, browDownRight: 0.15, mouthFrownLeft: 0.6, mouthFrownRight: 0.6, mouthShrugLower: 0.3 },
  Anger: { browDownLeft: 0.7, browDownRight: 0.7, eyeSquintLeft: 0.3, eyeSquintRight: 0.3, eyeWideLeft: 0.15, eyeWideRight: 0.15, mouthPressLeft: 0.5, mouthPressRight: 0.5 },
  Surprise: { browInnerUp: 0.6, browOuterUpLeft: 0.7, browOuterUpRight: 0.7, eyeWideLeft: 0.5, eyeWideRight: 0.5, jawOpen: 0.45 },
  Fear: { browInnerUp: 0.6, browOuterUpLeft: 0.3, browOuterUpRight: 0.3, eyeWideLeft: 0.6, eyeWideRight: 0.6, mouthStretchLeft: 0.5, mouthStretchRight: 0.5, jawOpen: 0.15 },
  Disgust: { mouthUpperUpLeft: 0.6, mouthUpperUpRight: 0.6, browDownLeft: 0.35, browDownRight: 0.35, eyeSquintLeft: 0.3, eyeSquintRight: 0.3, mouthFrownLeft: 0.2, mouthFrownRight: 0.2 },
};
const TITLES = {
  Happiness: 'All smiles', Surprise: 'Wait, what?!', Anger: 'Not amused', Sadness: 'A heavy heart',
  Fear: 'Uh-oh', Disgust: 'Ew.', Contempt: 'Unimpressed', Neutral: 'Poker face', Mixed: "It's complicated",
};
// Landmarks whose movement the "pushes" overlay draws.
const PUSH_POINTS = [10, 105, 334, 70, 300, 159, 145, 386, 374, 33, 263, 1, 129, 358, 2, 61, 291, 0, 17, 152, 172, 397, 234, 454];

const $ = (s) => document.querySelector(s);
const el = {
  app: $('#app'), stage: $('#stage'), video: $('#video'), out: $('#out'), file: $('#file'),
  steps: $('#steps'), busyNote: $('#busyNote'), errMsg: $('#errMsg'), live: $('#live'), guide: $('#guide'),
  camDock: $('#camDock'), far: $('#far'), chip: $('#photoChip'), resDock: $('#resDock'), resHint: $('#resHint'), tune: $('#tune'), insights: $('#insights'),
  devsel: $('#devsel'), flip: $('#flip'), share: $('#share'), samples: $('#samples'),
  paint: $('#paint'), paintRow: $('#paintRow'), paintMsg: $('#paintMsg'), showSeg: $('#showSeg'), paintStep: $('#paintStep'),
};

const state = {
  view: 'intro', stream: null, facing: 'user', deviceId: null, mirror: true,
  photo: null, mask: null, pts: null, blend: null, a: null, aus: null, rule: null, cnn: null, probs: null,
  cari: null, mesh: null, pushes: false, comparing: false, notes: null,
  paint: null, show: 'warp',   // the painting ({ img, brief, read, a, ... }) and which one the stage shows
  settings: { ...PRESETS.classic, clarity: true, norm: 'everyone', preset: 'classic', paintStyle: 'painted' },
};
window.__cari = state;

// ---------------------------------------------------------------- models
let vision = null;
function ensureVision() {
  if (!vision) {
    vision = (async () => {
      const fileset = await FilesetResolver.forVisionTasks(at('vendor/mediapipe'));
      const make = (delegate) => FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: at('models/face_landmarker.task'), delegate },
        runningMode: 'IMAGE', numFaces: 1, outputFaceBlendshapes: true,
        minFaceDetectionConfidence: 0.4, minFacePresenceConfidence: 0.4,
      });
      let landmarker;
      try { landmarker = await make('GPU'); } catch { landmarker = await make('CPU'); }
      const masks = (file) => ImageSegmenter.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: at(`models/${file}`), delegate: 'CPU' },
        runningMode: 'IMAGE', outputConfidenceMasks: true, outputCategoryMask: false,
      });
      const [segmenter, hair, fs] = await Promise.all([
        masks('selfie_segmenter.tflite'), masks('hair_segmenter.tflite'), loadFaceSpace(at('data/'))]);
      return { landmarker, segmenter, hair, fs, mode: 'IMAGE' };
    })().catch((e) => { vision = null; throw e; });
  }
  return vision;
}
async function setMode(mode) {
  const v = await ensureVision();
  if (v.mode !== mode) { await v.landmarker.setOptions({ runningMode: mode }); v.mode = mode; }
  return v;
}
let modelPct = 0;
function ensureEmotionModel() {
  return loadEmotionModel(at('models/enet_b0_8_va_mtl.onnx'), at('vendor/ort/ort.wasm.bundle.min.mjs'),
    at('vendor/ort/ort-wasm-simd-threaded.wasm'), (f) => { modelPct = f; });
}

let renderer = null;
function getRenderer() {
  if (!renderer) renderer = new Renderer(document.createElement('canvas'));
  return renderer;
}

// ---------------------------------------------------------------- views
function setView(view) {
  state.view = view;
  el.stage.className = `stage ${view}${view === 'camera' && state.mirror ? ' mirror' : ''}`;
  el.camDock.classList.toggle('show', view === 'camera');
  const result = view === 'result';
  el.resDock.classList.toggle('show', result);
  el.paintRow.classList.toggle('show', result);
  el.far.classList.toggle('show', result);
  el.resHint.hidden = !result;
  el.tune.classList.toggle('show', result);
  el.insights.classList.toggle('show', result);
  el.app.classList.toggle('has-result', result);
}

function fail(msg) {
  el.errMsg.textContent = msg;
  setView('error');
}

const STEPS = ['Finding 478 points on your face', 'Splitting expression from face shape',
  'Comparing with 38,327 faces', 'Reading the expression', 'Drawing the caricature'];
function step(i) {
  el.steps.innerHTML = STEPS.map((s, k) => `<li class="${k < i ? 'done' : k === i ? 'on' : ''}"><i></i>${s}</li>`).join('');
}

// ---------------------------------------------------------------- camera
async function openCamera() {
  stopCamera();
  if (!navigator.mediaDevices?.getUserMedia) return fail('This browser cannot open the camera here. Upload a photo instead.');
  ensureVision().catch(() => {});
  ensureEmotionModel().catch(() => {});
  const video = { width: { ideal: 1920 }, height: { ideal: 1440 } };
  if (state.deviceId) video.deviceId = { exact: state.deviceId };
  else video.facingMode = { ideal: state.facing };
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ audio: false, video });
  } catch (e) {
    return fail(e.name === 'NotAllowedError'
      ? 'Camera access was blocked. Allow it in your browser settings, or upload a photo instead.'
      : 'No camera could be opened. Upload a photo instead.');
  }
  const track = state.stream.getVideoTracks()[0];
  const set = track.getSettings();
  const label = track.label || '';
  state.mirror = set.facingMode ? set.facingMode !== 'environment' : !/back|rear|environment/i.test(label);
  el.video.srcObject = state.stream;
  await el.video.play().catch(() => {});
  setView('camera');
  listCameras(set.deviceId);
  liveLoop();
}

async function listCameras(currentId) {
  const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
  el.flip.hidden = cams.length < 2;
  const desktop = matchMedia('(pointer: fine)').matches;
  el.devsel.hidden = !(desktop && cams.length > 1);
  el.devsel.innerHTML = cams.map((c, i) => `<option value="${c.deviceId}" ${c.deviceId === currentId ? 'selected' : ''}>${esc(c.label || `Camera ${i + 1}`)}</option>`).join('');
}

function stopCamera() {
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = null;
  el.video.srcObject = null;
}

async function liveLoop() {
  let last = 0;
  const tick = async (now) => {
    if (state.view !== 'camera') return;
    if (now - last > 100 && el.video.readyState >= 2) {
      last = now;
      try {
        const v = await setMode('VIDEO');
        if (state.view !== 'camera') return;
        const r = v.landmarker.detectForVideo(el.video, now);
        showLive(r, v.fs);
      } catch { /* models still loading */ }
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function showLive(r, fs) {
  const found = !!r.faceLandmarks?.length;
  el.guide.classList.toggle('found', found);
  if (!found) { el.live.textContent = 'Looking for a face…'; return; }
  const blend = Object.fromEntries(r.faceBlendshapes[0].categories.map((c) => [c.categoryName, c.score]));
  const aus = actionUnits(blend, fs.meta.bsQuantiles);
  const ev = ruleEvidence(aus);
  const top = EMOTIONS[argmax(ev)];
  const strong = Object.values(aus).filter((u) => u.id && u.intensity > 0.3).sort((x, y) => y.intensity - x.intensity).slice(0, 2);
  el.live.textContent = top === 'Neutral' || !strong.length
    ? 'Face found · try an expression, then tap the shutter'
    : `Signalling ${EMOTION_INFO[top].word} · ${strong.map((u) => u.id).join(' + ')}`;
}

function capture() {
  const v = el.video, w = v.videoWidth, h = v.videoHeight;
  if (!w) return;
  const k = Math.min(1, MAX_SIDE / Math.max(w, h));
  const c = document.createElement('canvas');
  c.width = Math.round(w * k); c.height = Math.round(h * k);
  const g = c.getContext('2d');
  if (state.mirror) { g.translate(c.width, 0); g.scale(-1, 1); }
  g.drawImage(v, 0, 0, c.width, c.height);
  stopCamera();
  process(c);
}

async function fromFile(file) {
  if (!file) return;
  let img;
  try { img = await createImageBitmap(file, { imageOrientation: 'from-image' }); } catch {
    img = await new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = URL.createObjectURL(file); });
  }
  stopCamera();
  process(toCanvas(img));
}

async function fromUrl(src) {
  const img = await new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });
  return process(toCanvas(img));
}

function toCanvas(img) {
  const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
  const k = Math.min(1, MAX_SIDE / Math.max(w, h));
  const c = document.createElement('canvas');
  c.width = Math.round(w * k); c.height = Math.round(h * k);
  c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
  return c;
}

// ---------------------------------------------------------------- pipeline
async function process(photo) {
  setView('busy');
  step(0);
  el.busyNote.textContent = '';
  try {
    const v = await setMode('IMAGE');
    const res = v.landmarker.detect(photo);
    if (!res.faceLandmarks?.length) return fail('No face found. Face the camera in good light, with your whole face in the frame.');
    const W = photo.width, H = photo.height;
    const pts = res.faceLandmarks[0].map((p) => [p.x * W, p.y * H, p.z * W]);
    const blend = Object.fromEntries(res.faceBlendshapes[0].categories.map((c) => [c.categoryName, c.score]));
    await tick();
    step(1);
    const mask = maskOf(v.segmenter, photo), hair = maskOf(v.hair, photo);
    const a = v.fs.analyze(pts, blend);
    const draw = study(photo, mask, hair, pts);
    await tick();
    step(2);
    const aus = actionUnits(blend, v.fs.meta.bsQuantiles);
    const rule = ruleEvidence(aus);
    await tick();
    step(3);
    let cnn = null;
    try {
      const wait = setInterval(() => { el.busyNote.textContent = modelPct < 1 ? `Downloading the expression model (16 MB, once): ${Math.round(modelPct * 100)}%` : ''; }, 200);
      await ensureEmotionModel().finally(() => clearInterval(wait));
      el.busyNote.textContent = '';
      cnn = await classify(cropFace(photo, pts));
    } catch (e) {
      console.warn('expression model unavailable', e);
      el.busyNote.textContent = 'Expression model unavailable; using the muscle-movement reading only.';
    }
    step(4);
    await tick();
    Object.assign(state, { photo, mask, hair, pts, blend, a, aus, rule, cnn, probs: fuse(cnn?.probs, rule), cari: null, notes: null, fs: v.fs,
      draw, paint: null, show: 'warp' });
    showPaintMsg(PAINT_NOTE);
    state.top = EMOTIONS[argmax(state.probs)];
    getRenderer().setSource(photo, mask);
    setView('result');
    syncControls();
    photoChip();
    redraw();
    renderInsights();
    measure();
    return true;
  } catch (e) {
    console.error(e);
    fail(`Something went wrong: ${e.message || e}. Try another photo.`);
  }
}

// A segmenter's last class (person, or hair) as 0..255 at the photo's size.
function maskOf(segmenter, photo) {
  const W = photo.width, H = photo.height, seg = segmenter.segment(photo);
  const cm = seg.confidenceMasks[seg.confidenceMasks.length - 1], f = cm.getAsFloat32Array(), mw = cm.width, mh = cm.height;
  const mask = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    const sy = Math.min(mh - 1, Math.floor((y * mh) / H));
    for (let x = 0; x < W; x++) mask[y * W + x] = Math.round(255 * f[sy * mw + Math.min(mw - 1, Math.floor((x * mw) / W))]);
  }
  seg.close();
  return mask;
}

const tick = () => new Promise((r) => setTimeout(r, 0));

function caricaturePoints(s = state.settings) {
  const fs = state.fs;
  // Clarity only sharpens a reading people already agree on; it never picks a side
  // in a mixed or neutral face.
  const clear = s.clarity && state.top !== 'Neutral' && !mixedInfo().mixed;
  const weights = clear ? clarityWeights(fs.exprNames, state.probs, 0.6) : null;
  return fs.caricature(state.a, { identity: s.identity, expression: s.expression, weights, norm: s.norm, focus: s.focus ?? 1,
    hook: hookOf(s), reach: s.reach ?? 1.3, cues: clear ? cuesFor(cueOf(s)) : null });
}

// Which emotion the caricature pushes, and how hard (0..1), for the lines the drawing adds.
function pushedEmotion(s = state.settings) {
  if (!s.clarity || state.top === 'Neutral' || mixedInfo().mixed) return null;
  const p = state.probs[EMOTIONS.indexOf(state.top)];
  return { emotion: state.top, weight: Math.min(1, cueOf(s) * clearness(p) / 0.8) };
}

// How clearly the top reading wins: 0 at 25%, full from 60%. (Mixed and neutral faces get no cues.)
const clearness = (p) => Math.min(1, Math.max(0, (p - 0.25) / 0.35));

// The read emotion's textbook movements, scaled by how clearly it is read.
// A smirk is one-sided: on the side the photo already lifts.
function cuesFor(k) {
  const w = k * clearness(state.probs[EMOTIONS.indexOf(state.top)]);
  if (!w) return null;
  let cue = CUES[state.top];
  if (state.top === 'Contempt') {
    const side = (state.blend.mouthSmileLeft ?? 0) >= (state.blend.mouthSmileRight ?? 0) ? 'Left' : 'Right';
    cue = { [`mouthSmile${side}`]: 0.45, [`mouthDimple${side}`]: 0.45 };
  }
  return cue ? state.fs.exprNames.map((n) => (cue[n] ?? 0) * w) : null;
}

function meshFor(s, plain = false) {
  const src = state.pts.map((p) => [p[0], p[1]]);
  const dst = plain ? src : caricaturePoints(s);
  if (!plain) state.pushed = dst.pushed || [];
  return buildWarp({ src, dst, imgW: state.photo.width, imgH: state.photo.height, outW: OUT_W, outH: OUT_H, head: plain ? 1 : s.head });
}

function redraw() {
  if (!state.a) return;
  const s = state.settings;
  state.mesh = meshFor(s);
  if (state.show === 'paint' && state.paint?.img) composePainting();
  else compose(state.mesh);
  if (!state.paint) renderPaint();   // the pushes change with the sliders
}

// A mesh in a style, onto g: the drawing (style 5), or the warped photo.
function paintMesh(g, mesh, style) {
  if (style === 5) {
    drawCaricature(g, { study: state.draw, mesh, irises: irises(state.pts, mesh), aus: state.aus, push: pushedEmotion(), tint: backdrop(), paper: '#f5efe4', bold: boldness(), hooks: state.pushed });
    return;
  }
  const r = getRenderer();
  r.draw(mesh, style, PAPER);
  g.drawImage(r.canvas, 0, 0, OUT_W, OUT_H);
}

// The photo in the corner of the picture, framed on the face, so the likeness can be judged at once.
function photoChip() {
  const c = el.chip.firstElementChild, g = c.getContext('2d'), [cx, cy] = state.pts[1], h = Math.hypot(state.pts[10][0] - state.pts[152][0], state.pts[10][1] - state.pts[152][1]) * 1.9, w = h * 0.8;
  g.fillStyle = '#e9e0d0'; g.fillRect(0, 0, c.width, c.height);
  g.imageSmoothingQuality = 'high';
  g.drawImage(state.photo, cx - w / 2, cy - h * 0.55, w, h, 0, 0, c.width, c.height);
}

// How far the drawing itself goes (eyes, nose, mouth, neck): 1 at Classic, 2 at Wild.
const boldness = () => Math.min(2.2, Math.max(0.4, (state.settings.identity - 1) / 0.6));

// The patch of colour behind the head: the colour of the reading, or of both in a mixed one.
function backdrop() {
  const m = mixedInfo(), col = (e) => hexRgb(e === 'Neutral' ? '#7fa6c9' : EMOTION_INFO[e].color);
  const c = m.mixed ? col(m.first).map((v, i) => (v + col(m.second)[i]) / 2) : col(state.top);
  return hex(c.map((v) => 255 * (0.3 + 0.7 * v)));
}

// The painter works at 768 x 960; enlarged to the picture's size it looks soft, so its edges are
// brought back: each pixel moves away from the mean of its neighbours (an unsharp mask on lightness).
function crisp(im, w, h, amount = 0.9, r = 2) {
  const c = Object.assign(document.createElement('canvas'), { width: w, height: h }), g = c.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingQuality = 'high';
  g.drawImage(im, 0, 0, w, h);
  const px = g.getImageData(0, 0, w, h), d = px.data, n = w * h, y = new Float32Array(n), t = new Float32Array(n), k = 2 * r + 1;
  for (let i = 0; i < n; i++) y[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
  const lim = (v, m) => (v < 0 ? 0 : v > m ? m : v);
  for (let j = 0; j < h; j++) { let s = 0; for (let i = -r; i <= r; i++) s += y[j * w + lim(i, w - 1)]; for (let i = 0; i < w; i++) { t[j * w + i] = s / k; s += y[j * w + lim(i + r + 1, w - 1)] - y[j * w + lim(i - r, w - 1)]; } }
  for (let i = 0; i < w; i++) { let s = 0; for (let j = -r; j <= r; j++) s += t[lim(j, h - 1) * w + i]; for (let j = 0; j < h; j++) { const p = j * w + i, v = Math.max(-22, Math.min(22, (y[p] - s / k) * amount)); d[p * 4] += v; d[p * 4 + 1] += v; d[p * 4 + 2] += v; s += t[lim(j + r + 1, h - 1) * w + i] - t[lim(j - r, h - 1) * w + i]; } }
  g.putImageData(px, 0, 0);
  return c;
}

function composePainting() {
  const g = el.out.getContext('2d'), im = state.paint.img;
  const k = Math.max(OUT_W / im.width, OUT_H / im.height), w = im.width * k, h = im.height * k;
  g.fillStyle = '#f5efe4'; g.fillRect(0, 0, OUT_W, OUT_H);
  g.imageSmoothingQuality = 'high';
  g.drawImage(state.paint.crisp ??= crisp(im, Math.round(w), Math.round(h)), (OUT_W - w) / 2, (OUT_H - h) / 2);
  drawCaption(g, false);
}

function compose(mesh, { before = false } = {}) {
  const g = el.out.getContext('2d');
  paintMesh(g, mesh, before ? 3 : state.settings.style);
  if (state.pushes && !before) drawPushes(g, mesh);
  drawCaption(g, before);
}

function drawPushes(g, mesh) {
  g.save();
  g.lineCap = 'round';
  for (const l of PUSH_POINTS) {
    const [x0, y0] = mesh.outBefore[l], [x1, y1] = mesh.outAfter[l];
    const len = Math.hypot(x1 - x0, y1 - y0);
    if (len < 4) continue;
    const ang = Math.atan2(y1 - y0, x1 - x0), hd = Math.min(16, 6 + len * 0.25);
    for (const [w, c] of [[7, 'rgba(255,255,255,.9)'], [3.5, '#e4572e']]) {
      g.strokeStyle = c; g.lineWidth = w;
      g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1);
      g.moveTo(x1, y1); g.lineTo(x1 - hd * Math.cos(ang - 0.45), y1 - hd * Math.sin(ang - 0.45));
      g.moveTo(x1, y1); g.lineTo(x1 - hd * Math.cos(ang + 0.45), y1 - hd * Math.sin(ang + 0.45));
      g.stroke();
    }
    g.fillStyle = '#fff'; g.beginPath(); g.arc(x0, y0, 4, 0, Math.PI * 2); g.fill();
  }
  g.restore();
}

function drawCaption(g, before) {
  const title = before ? 'The photo' : (state.notes?.title || TITLES[mixedInfo().mixed ? 'Mixed' : state.top]);
  const font = getComputedStyle(document.documentElement).getPropertyValue('--hand');
  g.save();
  g.font = `700 60px ${font}`;
  const tw = Math.min(g.measureText(title).width, OUT_W - 140);
  const x = 48, y = OUT_H - 64, padX = 28;
  g.fillStyle = 'rgba(255,250,242,.93)';
  g.strokeStyle = '#1f1b16'; g.lineWidth = 4;
  roundRect(g, x - padX, y - 70, tw + padX * 2, 96, 22);
  g.fill(); g.stroke();
  g.fillStyle = before ? '#6d6457' : '#1f1b16';
  g.fillText(title, x, y, OUT_W - 140);
  if (before) { g.restore(); return; }
  // The address, in the clear paper at the top: at the bottom it ran over the clothes.
  g.font = '600 22px -apple-system, system-ui, sans-serif';
  g.textAlign = 'right';
  g.lineWidth = 5; g.lineJoin = 'round'; g.strokeStyle = 'rgba(245,239,228,.85)';
  g.strokeText('vaibhavkumar.is-a.dev/caricature', OUT_W - 36, 46);
  g.fillStyle = 'rgba(31,27,22,.6)';
  g.fillText('vaibhavkumar.is-a.dev/caricature', OUT_W - 36, 46);
  g.restore();
}

function roundRect(g, x, y, w, h, r) {
  g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
}

// How the caricature itself reads: the same network on what is shown, the drawing (without the
// caption or the pushes) or the warped photo.
let measureTimer = 0;
function measure() {
  clearTimeout(measureTimer);
  measureTimer = setTimeout(async () => {
    if (!state.cnn || !state.mesh) return;
    const drawn = state.settings.style === 5;
    const src = Object.assign(document.createElement('canvas'), { width: OUT_W, height: OUT_H });
    paintMesh(src.getContext('2d'), state.mesh, drawn ? 5 : 3);
    try {
      const res = await classify(cropFace(src, state.mesh.outAfter));
      state.cari = { ...res, drawn };
      renderReading();
      renderCompass();
      renderNotes();
    } catch (e) { console.warn(e); }
  }, 350);
}

let raf = 0;
function scheduleRedraw() {
  cancelAnimationFrame(raf);
  raf = requestAnimationFrame(() => { redraw(); measure(); });
}

// ---------------------------------------------------------------- painting
// Only on request, the painter gets two JPEGs of at most 512 px, framed alike: the measured warp
// cut out onto paper, and the unexaggerated photo for the likeness. The worker builds the brief
// from the numbers in paintFacts(); then the painting is measured with the same tools as the photo.
let painting = false;
const PAINT_NOTE = el.paintMsg.textContent;
const loadImage =(src) => new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });

function snapshot(mesh, w = 410, h = 512) {
  const r = getRenderer();
  r.draw(mesh, 4, PAPER);
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const g = c.getContext('2d');
  g.imageSmoothingQuality = 'high';
  g.drawImage(r.canvas, 0, 0, w, h);
  return new Promise((res) => c.toBlob(res, 'image/jpeg', 0.9));
}

// Median colour of small cheek and forehead patches, as [r, g, b].
function skinAt(canvas, pts) {
  const g = canvas.getContext('2d'), px = [];
  for (const l of [50, 280, 101, 330, 151]) {
    const [x, y] = pts[l];
    const d = g.getImageData(Math.round(x) - 4, Math.round(y) - 4, 9, 9).data;
    for (let i = 0; i < d.length; i += 4) px.push([d[i], d[i + 1], d[i + 2]]);
  }
  return [0, 1, 2].map((k) => px.map((c) => c[k]).sort((a, b) => a - b)[px.length >> 1]);
}
const skinTone = () => hex(skinAt(state.photo, state.pts));


// The whites of the eyes as a white reference, in linear RGB: the brightest quarter of small patches
// between each iris and its eye corners. Null when the eyes are too closed to show them.
function scleraAt(canvas, pts) {
  const open = (u, l, a, b) => Math.hypot(pts[u][0] - pts[l][0], pts[u][1] - pts[l][1]) / Math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1]);
  if (Math.min(open(159, 145, 33, 133), open(386, 374, 263, 362)) < 0.18) return null;
  const g = canvas.getContext('2d'), px = [];
  for (const [iris, corners] of [[468, [33, 133]], [473, [263, 362]]]) {
    for (const k of corners) {
      const x = pts[iris][0] + 0.65 * (pts[k][0] - pts[iris][0]), y = pts[iris][1] + 0.65 * (pts[k][1] - pts[iris][1]);
      const d = g.getImageData(Math.round(x) - 2, Math.round(y) - 2, 5, 5).data;
      for (let i = 0; i < d.length; i += 4) px.push([LIN[d[i]], LIN[d[i + 1]], LIN[d[i + 2]]]);
    }
  }
  px.sort((a, b) => b[0] + b[1] + b[2] - (a[0] + a[1] + a[2]));
  const top = px.slice(0, Math.max(1, px.length >> 2));
  const w = [0, 1, 2].map((k) => top.reduce((s, v) => s + v[k], 0) / top.length);
  return w[0] + w[1] + w[2] > 0.3 ? w : null;   // too dark to be a usable white
}

// Image models lighten skin when they paint caricatures: on the test faces by 24-36 L* (raw), even
// when told the colour. So the painting's skin, measured at the same landmarks as the photo's, is
// mapped back to the photo's. Raw photo colour includes the room's light (a fair face in a dim room
// measures dark), so both are taken relative to the whites of the eyes, like a white balance;
// without them the correction goes half way. Inside the person (segmentation mask), pixels close in
// colour to the painting's skin are moved in CIELAB: lightness scaled, colour shifted, so the painted
// shading survives and light areas do not turn orange (scaling RGB channels did that). Returns null
// when the two already match.
function matchSkin(c, pts, photo, photoPts, mask) {
  const srcRgb = skinAt(c, pts), skinRgb = skinAt(photo, photoPts), L0 = lab(...srcRgb), P = lab(...skinRgb);
  const wPaint = scleraAt(c, pts), wPhoto = scleraAt(photo, photoPts);
  let L1;
  if (wPaint && wPhoto) {
    // Lightness from luminance relative to the eye whites; colour with the photo's colour cast (the
    // tint of its eye whites) swapped for the painting's. Dividing each channel by the whites instead
    // amplified any tint in them and gave orange skin.
    const Y = (v) => 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
    const y = Math.min(1, (Y(skinRgb.map((v) => LIN[v])) / Y(wPhoto)) * Y(wPaint));
    const wp = lab(...wPhoto.map(unlin).map(Math.round)), wq = lab(...wPaint.map(unlin).map(Math.round));
    L1 = [116 * (y > 0.008856 ? Math.cbrt(y) : 7.787 * y + 16 / 116) - 16, P[1] - wp[1] + wq[1], P[2] - wp[2] + wq[2]];
  } else L1 = [0, 1, 2].map((k) => (P[k] + L0[k]) / 2);
  const C = Math.hypot(L1[1], L1[2]);
  if (C > 32) { L1[1] *= 32 / C; L1[2] *= 32 / C; }   // stay within skin's range of colourfulness
  const targetRgb = rgbFromLab(...L1);
  if (Math.hypot(L0[0] - L1[0], L0[1] - L1[1], L0[2] - L1[2]) < 6) return null;
  const kL = Math.min(1.6, Math.max(0.4, L1[0] / Math.max(1, L0[0]))), dA = L1[1] - L0[1], dB = L1[2] - L0[2];
  const W = c.width, H = c.height, g = c.getContext('2d'), im = g.getImageData(0, 0, W, H), d = im.data;
  const sab = mask ? 512 : 200;   // colour tolerance (2 sigma^2): wider when the background is masked out
  for (let i = 0, p = 0; i < d.length; i += 4, p++) {
    const m = mask ? mask.f[Math.floor((Math.floor(p / W) * mask.h) / H) * mask.w + Math.floor(((p % W) * mask.w) / W)] : 1;
    if (m < 0.05) continue;
    const [L, A, B] = lab(d[i], d[i + 1], d[i + 2]);
    const w = m * Math.exp(-((A - L0[1]) ** 2 + (B - L0[2]) ** 2) / sab - (L - L0[0]) ** 2 / 2450);
    if (w < 0.02) continue;
    const rgb = rgbFromLab(L * (1 + w * (kL - 1)), A + w * dA, B + w * dB);
    d[i] = rgb[0]; d[i + 1] = rgb[1]; d[i + 2] = rgb[2];
  }
  g.putImageData(im, 0, 0);
  return { from: Math.round(L0[0]), to: Math.round(L1[0]), whites: !!(wPaint && wPhoto), painted: hex(srcRgb), yours: hex(targetRgb) };
}

// How far the painter goes: Lab keeps the likeness exactly, Classic a little further, Wild much further.
function strengthFor(s) {
  if (s.preset === 'lab') return 'likeness';
  if (s.preset === 'classic') return 'bold';
  if (s.preset === 'wild') return 'wild';
  return s.identity < 1.4 ? 'likeness' : s.identity < 2 ? 'bold' : 'wild';
}

function paintFacts() {
  return {
    emotion: { top: state.top, mixed: mixedInfo().mixed },
    aus: Object.values(state.aus).filter((u) => u.id && u.intensity >= 0.18).map((u) => ({ id: u.id, intensity: round(u.intensity) })),
    features: hookFeatures(state.a.feats).map((f) => ({ label: f.label, word: f.pct >= 0.5 ? f.high : f.low, percentile: Math.round(f.pct * 100) })),
    skin: skinTone(), style: state.settings.paintStyle, strength: strengthFor(state.settings),
  };
}

async function paintIt() {
  if (!state.a || painting) return;
  painting = true;
  syncPaintUI();
  setPaintBusy('Sending the brief…');
  try {
    const facts = paintFacts();
    const warp = await snapshot(state.mesh);
    const photo = await snapshot(meshFor(state.settings, true));
    redraw();
    const fd = new FormData();
    fd.append('facts', JSON.stringify(facts));
    fd.append('warp', warp, 'warp.jpg');
    fd.append('photo', photo, 'photo.jpg');
    setPaintBusy('The artist is painting…');
    const r = await fetch(PAINT_URL, { method: 'POST', body: fd });
    const j = await r.json().catch(() => ({}));
    if (!r.ok || !j.image) throw Object.assign(new Error(`paint ${r.status}`), { status: r.status });
    const img = await loadImage(`data:image/${j.image.startsWith('iVBOR') ? 'png' : 'jpeg'};base64,${j.image}`);
    showPaintMsg(`Painted in ${(j.ms / 1000).toFixed(1)} s. Tap Paint again for another take, or try another style below.`);
    await adoptPainting(img, j.brief);
  } catch (e) {
    console.warn('paint', e);
    showPaintMsg(e.status === 429 ? "Today's paintings are used up (8 per person, 70 for the whole site). The drawing and the readings still work; try again tomorrow."
      : e.status === 422 ? 'The painter declined this photo. Try another one.'
        : 'The painter could not be reached. Try again in a minute.', true);
  } finally {
    painting = false;
    setPaintBusy(null);
    syncPaintUI();
  }
}

// The painting gets the photo's treatment: landmarks, its skin colour put back, then the same
// expression network and its face shape placed in the same face space. show: false keeps the
// drawing on the stage (the painting is one tap away).
async function adoptPainting(img, brief, { show = true } = {}) {
  const c = document.createElement('canvas');
  c.width = img.naturalWidth || img.width; c.height = img.naturalHeight || img.height;
  c.getContext('2d').drawImage(img, 0, 0);
  const p = { img: c, brief, read: null, a: null, skin: null, measured: false };
  let pts = null, blend = null;
  try {
    const v = await setMode('IMAGE');
    const res = v.landmarker.detect(c);
    if (res.faceLandmarks?.length) {
      pts = res.faceLandmarks[0].map((q) => [q.x * c.width, q.y * c.height, q.z * c.width]);
      blend = Object.fromEntries(res.faceBlendshapes[0].categories.map((x) => [x.categoryName, x.score]));
      let mask = null;
      try {
        const seg = v.segmenter.segment(c), cm = seg.confidenceMasks[0];
        mask = { f: cm.getAsFloat32Array().slice(), w: cm.width, h: cm.height };
        seg.close();
      } catch { /* correct by colour alone */ }
      p.skin = matchSkin(c, pts, state.photo, state.pts, mask);
    }
  } catch (e) { console.warn('measuring the painting', e); }
  state.paint = p;
  if (show) state.show = 'paint';
  syncPaintUI();
  redraw();
  renderPaint();
  if (pts) {
    p.a = state.fs.analyze(pts, blend);
    if (state.cnn) p.read = await classify(cropFace(c, pts)).catch(() => null);
  }
  p.measured = true;
  if (state.paint === p) { renderReading(); renderCompass(); renderPaint(); }
}

// A caricature moves a face further from the average along its own direction (Benson & Perrett
// 1991). How well the painting's face-shape direction matches the photo's, against 4,000 other faces.
function likeness(zPhoto, zPaint) {
  const fs = state.fs, K = zPhoto.length;
  const len = (v, o = 0) => { let s = 0; for (let k = 0; k < K; k++) s += v[o + k] ** 2; return Math.sqrt(s); };
  const cos = (v, o = 0) => { let s = 0; for (let k = 0; k < K; k++) s += zPhoto[k] * v[o + k]; return s / (len(zPhoto) * len(v, o) || 1); };
  const c = cos(zPaint);
  let below = 0;
  for (let i = 0; i < fs.nSample; i++) if (cos(fs.sampleZ, i * K) < c) below++;
  return { cos: c, rank: below / fs.nSample, further: len(zPaint) / (len(zPhoto) || 1) };
}

function setPaintBusy(text) {
  el.stage.classList.toggle('painting', !!text);
  if (text) el.paintStep.textContent = text;
}

function showPaintMsg(text, warn = false) {
  el.paintMsg.textContent = text;
  el.paintMsg.classList.toggle('warn', warn);
}

function syncPaintUI() {
  const has = !!state.paint?.img;
  el.showSeg.hidden = !has;
  el.showSeg.querySelectorAll('[data-show]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.show === state.show));
  el.paint.disabled = painting;
  el.paint.querySelector('span').textContent = painting ? 'Painting…' : has ? 'Paint again' : 'Paint it like a caricaturist';
  document.querySelectorAll('[data-paint-style]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.paintStyle === state.settings.paintStyle));
}

// Any change to the warp shows the warp again; the last painting stays one tap away.
function showWarp() {
  if (state.show !== 'warp') { state.show = 'warp'; syncPaintUI(); }
}

// ---------------------------------------------------------------- insights
// "Mixed" when no single reading clearly wins: the top two are within 12 points, or
// the top one is under 40%.
function mixedInfo() {
  const p = state.probs, order = p.map((v, i) => [v, i]).sort((x, y) => y[0] - x[0]);
  const [a, b] = order;
  return { mixed: a[0] - b[0] < 0.12 || a[0] < 0.4, first: EMOTIONS[a[1]], second: EMOTIONS[b[1]] };
}

function renderInsights() {
  el.insights.innerHTML = `
    <article class="card" id="cReading"></article>
    <article class="card" id="cPaint"></article>
    <article class="card" id="cEvidence"></article>
    <article class="card" id="cCompass"></article>
    <article class="card" id="cFeatures"></article>
    <article class="card notes" id="cNotes"></article>`;
  renderReading(); renderPaint(); renderEvidence(); renderCompass(); renderFeatures(); renderNotes();
}

// Percentile on the side of the photo's word ("broad nose": how many faces are narrower).
const sidePct = (photoFeat, f) => {
  const v = Math.min(99.9, (photoFeat.pct >= 0.5 ? f.pct : 1 - f.pct) * 100);
  return v >= 99 ? v.toFixed(1) : String(Math.round(v));
};

function renderPaint() {
  const box = $('#cPaint');
  if (!box) return;
  const p = state.paint, feats = hookFeatures(state.a.feats), m = mixedInfo();
  if (!p) {
    const push = pushedEmotion(), cues = push && EMOTION_INFO[push.emotion].cues;
    const expr = m.mixed ? 'The mixed expression is kept as it is: a caricaturist would not pick a side'
      : state.top === 'Neutral' ? 'A calm face: the head and the features carry the drawing'
        : push ? `The ${EMOTION_INFO[state.top].word} expression is pushed through its textbook cues: ${cues}`
          : `The ${EMOTION_INFO[state.top].word} expression is turned up as measured`;
    const how = (f) => {
      const q = (state.pushed || []).find((x) => x.id === f.id), w = q && PUSH_WORDS[f.id][q.amount > 0 ? 0 : 1];
      if (!q || Math.abs(q.amount) < 0.02) return 'kept as measured';
      return f.id === 'eyeTilt' ? `drawn ${w}` : `drawn ${Math.round(Math.abs(q.amount) * 100)}% ${w}`;
    };
    box.innerHTML = `
      <h2>The caricaturist's choices</h2>
      <p class="sub">What the drawing pushes, from the measurements: the features that most set your face apart, by a share of the feature itself, as an artist would.</p>
      <ul class="brief">${feats.map((f) => `<li>The <b>${f.pct >= 0.5 ? f.high : f.low}</b> (more so than ${sidePct(f, f)}% of faces): ${how(f)}</li>`).join('')
        || '<li>No single feature stands out reliably, so the head size and the expression carry it</li>'}
        <li>${expr}</li></ul>
      <p class="note">Tap <b>Paint it</b> and an AI painter gets the same choices, the warped photo and your photo for the likeness. <b>Classic</b> goes as far as a caricaturist usually would, <b>Wild</b> about twice that (the likeness may drift).</p>`;
    return;
  }
  const b = p.brief || { features: [], expression: '' };
  let measured = '<p class="note">Measuring the painting…</p>';
  if (p.measured && !p.a) measured = '<p class="note">The face in this painting is too stylised for the landmark model to measure.</p>';
  if (p.a) {
    const lk = likeness(state.a.z, p.a.z);
    const rows = feats.map((f) => {
      const g = p.a.feats.find((x) => x.id === f.id);
      return `<span>${cap(f.pct >= 0.5 ? f.high : f.low)}</span><span>${g?.reliable
        ? `${sidePct(f, f)}% → ${sidePct(f, g)}% of faces` : `${sidePct(f, f)}% → not measurable (the expression moves it)`}</span>`;
    }).join('');
    const others = lk.rank >= 0.9995 ? 'all 4,000 other faces' : `${Math.round(lk.rank * 100)}% of 4,000 other faces`;
    const verdict = lk.rank >= 0.9 && lk.further > 1.05
      ? `That is a caricature by the textbook definition: the painting sits ${lk.further.toFixed(1)}× as far from the average face as your photo, in your own direction. Its face shape points your way more closely than ${others} do.`
      : lk.rank >= 0.9
        ? `The painting kept your direction in face space (closer to it than ${others}) but is not further from the average than your photo, so it is more portrait than caricature.`
        : `The painting drifted from your face shape: it points your way more closely than only ${others}. Classic keeps more of the likeness.`;
    measured = `
      <h3 class="mini">What the painting did, measured</h3>
      ${rows ? `<div class="delta">${rows}</div>` : ''}
      <p class="callout">${verdict}</p>`;
  }
  const skin = p.skin
    ? `<p class="note">Skin colour put back: the painter drew it ${p.skin.from > p.skin.to ? 'lighter' : 'darker'} <i class="sw" style="background:${p.skin.painted}"></i> than your photo shows <i class="sw" style="background:${p.skin.yours}"></i> (lightness ${p.skin.from} instead of ${p.skin.to} on the CIELAB scale), so the app corrected it, ${p.skin.whites
      ? 'judging both against the whites of the eyes so the room\'s lighting does not count'
      : 'half way, because the whites of the eyes were not visible to judge the lighting by'}. Image models tend to lighten skin.</p>`
    : '';
  box.innerHTML = `
    <h2>The artist's brief</h2>
    <p class="sub">${cap(PAINT_STYLES[b.style] || 'painting')}, told to ${STRENGTH_WORDS[b.strength] || 'push a little further'}:</p>
    <ul class="brief">${b.features.map((t) => `<li>${esc(cap(t))}</li>`).join('')}${b.expression ? `<li>${esc(b.expression)}</li>` : ''}</ul>
    ${measured}
    ${skin}
    <p class="note">Painted by FLUX.2 [klein] on Cloudflare Workers AI from the measured warp and your photo. Measurements of a painting are approximate: the landmark model was trained on photos.</p>`;
}

function renderReading() {
  const box = $('#cReading');
  if (!box) return;
  const p = state.probs, top = state.top, info = EMOTION_INFO[top], m = mixedInfo();
  const au = state.aus;
  let extra = '';
  if (top === 'Happiness' && au.AU12.intensity > 0.3) {
    extra = au['AU6/7'].intensity > 0.3
      ? 'The eyes narrow along with the mouth (AU6 with AU12): the "Duchenne" pattern people read as a felt smile.'
      : 'The mouth smiles but the eyes barely join in: people often read that as a polite or social smile.';
  }
  const cp = state.cari?.probs, pp = state.paint?.read?.probs;
  const i = EMOTIONS.indexOf(top);
  const pct = (v) => `${Math.round(v * 100)}%`;
  const read = cp ? `
    <div class="read" style="--emo:${info.color}">
      <span>Photo</span><div class="meter ghost"><i style="width:${pct(p[i])}"></i></div><b>${pct(p[i])}</b>
      <span>${state.cari?.drawn ? 'Drawing' : 'Warp'}</span><div class="meter"><i style="width:${pct(cp[i])}"></i></div><b>${pct(cp[i])}</b>
      ${pp ? `<span>Painting</span><div class="meter"><i style="width:${pct(pp[i])}"></i></div><b>${pct(pp[i])}</b>` : ''}
    </div>
    <p class="sub">${pp
      ? (pp[i] > p[i] + 0.02 ? `The painting reads as ${info.word} more clearly than the photo: ${Math.round((pp[i] - p[i]) * 100)} points more.`
        : pp[i] < p[i] - 0.02 ? `The painting reads as ${info.word} less clearly than the photo (${Math.round((p[i] - pp[i]) * 100)} points less).` : 'The painting reads about as clearly as the photo.')
      : cp[i] > p[i] + 0.02
        ? `Turned up, the expression reads as ${info.word} more clearly: ${Math.round((cp[i] - p[i]) * 100)} points more.`
        : cp[i] < p[i] - 0.02 ? 'This setting makes the expression harder to read. Try more Expression, or Lab strength.' : 'About as readable as the photo at this setting.'}</p>`
    : (state.cnn ? '<p class="sub">Measuring how the caricature reads…</p>' : '');
  const order = EMOTIONS.map((e, k) => [e, k]).sort((x, y) => (cp ? cp[y[1]] + p[y[1]] : p[y[1]]) - (cp ? cp[x[1]] + p[x[1]] : p[x[1]]));
  box.style.setProperty('--emo', info.color);
  box.innerHTML = `
    <h2>How people would likely read it</h2>
    <p class="headline">${m.mixed
      ? `Mixed signals: <em style="color:${EMOTION_INFO[m.first].color}">${EMOTION_INFO[m.first].word}</em> or <em style="color:${EMOTION_INFO[m.second].color}">${EMOTION_INFO[m.second].word}</em>`
      : `<em>${cap(info.word)}</em>`}</p>
    <p class="sub">${cap(info.cues)}.</p>
    ${extra ? `<p class="callout">${extra}</p>` : ''}
    ${read}
    <div class="bars">${order.map(([e, k]) => `
      <div class="bar" style="--c:${EMOTION_INFO[e].color}"><span>${e}</span>
        <div class="track"><i class="p" style="width:${pct(p[k])}"></i>${cp ? `<i class="c" style="width:${pct(cp[k])}"></i>` : ''}</div>
        <b>${pct(cp ? cp[k] : p[k])}</b></div>`).join('')}</div>
    <div class="legend"><span><i style="box-shadow:inset 0 0 0 1.5px var(--ink)"></i>photo</span>${cp ? `<span><i style="background:var(--ink)"></i>${state.cari?.drawn ? 'drawing' : 'warp'}</span>` : ''}</div>
    <p class="note">${state.cnn
      ? `Scores blend a neural network trained on how people labelled faces in AffectNet (${Math.round(100 - 100 * ruleWeight(state.cnn.probs))}%) with the muscle-movement rules below (${Math.round(100 * ruleWeight(state.cnn.probs))}%; they count for more when the network is unsure). AffectNet's own annotators agreed only about 61% of the time, so treat this as a likely reading, not a verdict on how you feel.`
      : 'From the muscle-movement rules alone (the expression network did not load).'}</p>`;
}

function renderEvidence() {
  const box = $('#cEvidence');
  const list = Object.values(state.aus).filter((u) => u.id && u.intensity >= 0.18).sort((x, y) => y.intensity - x.intensity).slice(0, 7);
  const asym = state.aus.asym > 0.35
    ? '<p class="callout">One side of the mouth is doing more than the other. A one-sided smile or dimple is what people read as a smirk or contempt.</p>' : '';
  box.innerHTML = `
    <h2>The evidence: muscle movements</h2>
    <p class="sub">Facial Action Coding System units, scored against 38,327 everyday photos (0 = a typical photo, full bar = top 1%).</p>
    ${list.length ? list.map((u) => `
      <div class="au"><code>${u.id}</code><div>${u.name} <small>${u.muscle} · ${u.says}</small></div>
        <div class="meter"><i style="width:${Math.round(u.intensity * 100)}%"></i></div></div>`).join('')
      : '<p>No strong muscle action: a relaxed, neutral face. The caricature can only push what is there, so it will mostly exaggerate your features.</p>'}
    ${asym}
    <p class="note">AU9 (nose wrinkle) can't be measured, because this face model never reports it, and AU6 and AU7 are read together. The caricature pushes the movements that are there and, when the reading is clear, adds the textbook cues of that emotion so it reads at a glance (the last switch under the sliders turns that off).</p>`;
}

function renderCompass() {
  const box = $('#cCompass');
  if (!box) return;
  const S = 340, C = S / 2, R = 122;
  const clamp = (v) => Math.max(-1, Math.min(1, v));
  const P = (v, a) => [C + clamp(v) * R, C - clamp(a) * R];
  const photo = state.cnn ? { valence: state.cnn.valence, arousal: state.cnn.arousal } : circumplex(state.probs);
  const cari = state.cari ? { valence: state.cari.valence, arousal: state.cari.arousal } : null;
  const [px, py] = P(photo.valence, photo.arousal);
  // Labels sit just outside each emotion's dot, pushed away from the centre.
  const dots = EMOTIONS.map((e) => {
    const { v, a } = EMOTION_INFO[e];
    const [x, y] = P(v, a);
    const len = Math.hypot(v, a) || 1, ux = e === 'Neutral' ? 0 : v / len, uy = e === 'Neutral' ? 1 : -a / len;
    const tx = x + ux * 14, ty = y + uy * 14 + 4;
    const anchor = ux > 0.35 ? 'start' : ux < -0.35 ? 'end' : 'middle';
    return `<circle cx="${x}" cy="${y}" r="4" fill="${EMOTION_INFO[e].color}"/><text x="${tx}" y="${ty}" text-anchor="${anchor}" font-size="11" fill="#6d6457">${e}</text>`;
  }).join('');
  let arrow = '';
  if (cari) {
    const [cx, cy] = P(cari.valence, cari.arousal);
    arrow = `<line x1="${px}" y1="${py}" x2="${cx}" y2="${cy}" stroke="#1f1b16" stroke-width="2" marker-end="url(#ah)"/><circle cx="${cx}" cy="${cy}" r="7" fill="#1f1b16"/>`;
  }
  const painted = state.paint?.read;
  if (painted) {
    const [qx, qy] = P(painted.valence, painted.arousal);
    arrow += `<line x1="${px}" y1="${py}" x2="${qx}" y2="${qy}" stroke="#e4572e" stroke-width="2" stroke-dasharray="4 4"/><circle cx="${qx}" cy="${qy}" r="7" fill="#e4572e"/>`;
  }
  box.innerHTML = `
    <h2>Emotion compass</h2>
    <p class="sub">Russell's circumplex: pleasant ↔ unpleasant across, calm ↔ activated up the middle. Valence and arousal come from the same network.</p>
    <svg class="compass" viewBox="0 0 ${S} ${S}" role="img" aria-label="Valence and arousal of the photo and the caricature">
      <defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#1f1b16"/></marker></defs>
      <circle cx="${C}" cy="${C}" r="${R}" fill="#fff" stroke="rgba(31,27,22,.18)"/>
      <line x1="${C - R}" y1="${C}" x2="${C + R}" y2="${C}" stroke="rgba(31,27,22,.14)"/><line x1="${C}" y1="${C - R}" x2="${C}" y2="${C + R}" stroke="rgba(31,27,22,.14)"/>
      <text x="${C}" y="${C - R - 10}" text-anchor="middle" font-size="11" font-weight="600" fill="#1f1b16">activated</text>
      <text x="${C}" y="${C + R + 20}" text-anchor="middle" font-size="11" font-weight="600" fill="#1f1b16">calm</text>
      <text x="${C + R + 6}" y="${C + 22}" text-anchor="end" font-size="11" font-weight="600" fill="#1f1b16">pleasant</text>
      <text x="${C - R - 6}" y="${C + 22}" font-size="11" font-weight="600" fill="#1f1b16">unpleasant</text>
      ${dots}
      <circle cx="${px}" cy="${py}" r="7" fill="#fff" stroke="#1f1b16" stroke-width="2.5"/>
      ${arrow}
    </svg>
    <div class="legend"><span><i style="box-shadow:inset 0 0 0 2px var(--ink)"></i>photo</span>${cari ? `<span><i style="background:var(--ink)"></i>${state.cari?.drawn ? 'drawing' : 'warp'}</span>` : ''}${painted ? '<span><i style="background:#e4572e"></i>painting</span>' : ''}</div>`;
}

function renderFeatures() {
  const box = $('#cFeatures');
  const a = state.a;
  const feats = a.feats.filter((f) => f.reliable).sort((x, y) => Math.abs(y.z) - Math.abs(x.z)).slice(0, 4);
  const hidden = a.feats.length - a.feats.filter((f) => f.reliable).length;
  box.innerHTML = `
    <h2>What makes your face yours</h2>
    <p class="sub">Your neutral face shape (expression removed) measured against the balanced average of 38,327 faces. A caricaturist pushes the biggest differences hardest, and so does this.</p>
    ${feats.map((f) => {
      const hi = f.pct >= 0.5, share = Math.round((hi ? f.pct : 1 - f.pct) * 100);
      return `<div class="feat"><div class="t"><b>${cap(hi ? f.high : f.low)}</b><span>more so than ${share}% of faces</span></div>
        <div class="scale"><i style="left:${(f.pct * 100).toFixed(1)}%"></i></div><small><span>${f.low}</span><span>${f.high}</span></small></div>`;
    }).join('')}
    ${hidden ? `<p class="note">${hidden} measurement${hidden > 1 ? 's are' : ' is'} left out because your expression is moving those points; a neutral photo measures them better.</p>` : ''}
    <p class="note">Overall your face is more distinctive than ${Math.round(a.distinctPct * 100)}% of faces in the set. Distinctive faces tend to be easier to recognise, which is part of why caricatures work (Valentine 1991). Switch the norm to <b>Your look-alikes</b> to push only what is unusual even among faces like yours.</p>`;
}

function notesPayload() {
  const s = state.settings, m = mixedInfo();
  return {
    emotion: { top: state.top, mixed: m.mixed, second: m.second, probs: Object.fromEntries(EMOTIONS.map((e, i) => [e, round(state.probs[i])])) },
    caricature: state.cari ? { probs: Object.fromEntries(EMOTIONS.map((e, i) => [e, round(state.cari.probs[i])])), valence: round(state.cari.valence), arousal: round(state.cari.arousal) } : null,
    valence: round(state.cnn?.valence ?? circumplex(state.probs).valence), arousal: round(state.cnn?.arousal ?? circumplex(state.probs).arousal),
    aus: Object.values(state.aus).filter((u) => u.id && u.intensity >= 0.18).map((u) => ({ id: u.id, name: u.name, intensity: round(u.intensity) })),
    asymmetry: round(state.aus.asym),
    features: state.a.feats.filter((f) => f.reliable).sort((x, y) => Math.abs(y.z) - Math.abs(x.z)).slice(0, 4)
      .map((f) => ({ label: f.label, word: f.pct >= 0.5 ? f.high : f.low, percentile: Math.round(f.pct * 100) })),
    distinctiveness: Math.round(state.a.distinctPct * 100),
    head: { yaw: Math.round((state.a.yaw * 180) / Math.PI), pitch: Math.round((state.a.pitch * 180) / Math.PI) },
    settings: { features: s.identity, expression: s.expression, head: s.head },
  };
}

function localNotes() {
  const top = state.top, info = EMOTION_INFO[top], m = mixedInfo();
  const feats = state.a.feats.filter((f) => f.reliable).sort((x, y) => Math.abs(y.z) - Math.abs(x.z)).slice(0, 2);
  const aus = Object.values(state.aus).filter((u) => u.id && u.intensity >= 0.25).sort((x, y) => y.intensity - x.intensity).slice(0, 3);
  const paras = [
    `What a caricaturist would grab first: ${feats.map((f) => (f.pct >= 0.5 ? f.high : f.low)).join(' and ')}. Those get the biggest push in the drawing.`,
    m.mixed
      ? `Your face is sending mixed signals, somewhere between ${EMOTION_INFO[m.first].word} and ${EMOTION_INFO[m.second].word}. Viewers would lean on context to decide.`
      : top === 'Neutral'
        ? 'Your face is resting: no strong muscle action, so most people would read it as calm. Make an expression for a bolder caricature.'
        : `Your face is signalling ${info.word}${aus.length ? `, mostly through ${aus.map((u) => u.name.toLowerCase()).join(', ')}` : ''}.`,
  ];
  if (state.cari && !m.mixed && top !== 'Neutral') {
    const i = EMOTIONS.indexOf(top);
    const d = Math.round((state.cari.probs[i] - state.probs[i]) * 100);
    if (d > 2) paras.push(`Turned up, the drawing reads as ${info.word} ${d} points more clearly than the photo. That is the effect Calder and colleagues measured in 1997.`);
  }
  return { title: TITLES[m.mixed ? 'Mixed' : top], paras };
}

function renderNotes() {
  const box = $('#cNotes');
  if (!box) return;
  const n = state.notes || localNotes();
  box.innerHTML = `
    <h2>Caricaturist's notes</h2>
    <p class="title">${esc(n.title)}</p>
    ${n.paras.map((p) => `<p>${esc(p)}</p>`).join('')}
    ${n.tip ? `<p class="callout">${esc(n.tip)}</p>` : ''}
    <div class="actions"><button class="btn alt" type="button" id="askAI">${state.notes ? 'Ask again' : 'Ask the AI for a fresh take'}</button></div>
    <p class="note">The AI only receives the numbers on this page (scores and percentiles), never your photo.</p>`;
  $('#askAI').onclick = askAI;
}

async function askAI() {
  const btn = $('#askAI');
  btn.disabled = true; btn.textContent = 'Thinking…';
  try {
    const r = await fetch(NOTES_URL, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(notesPayload()) });
    if (!r.ok) throw new Error(`${r.status}`);
    const j = await r.json();
    if (!j.title || !j.read) throw new Error('empty');
    state.notes = { title: j.title, paras: [j.read].concat(j.more ? [j.more] : []), tip: j.tip };
    renderNotes();
    redraw();
  } catch (e) {
    console.warn('notes', e);
    btn.disabled = false; btn.textContent = 'The AI is resting; try again later';
  }
}

// ---------------------------------------------------------------- controls
function syncControls() {
  const s = state.settings;
  $('#sId').value = s.identity; $('#oId').textContent = `+${Math.round((s.identity - 1) * 100)}%`;
  $('#sEx').value = s.expression; $('#oEx').textContent = `+${Math.round((s.expression - 1) * 100)}%`;
  $('#sHead').value = s.head; $('#oHead').textContent = `×${(+s.head).toFixed(2)}`;
  document.querySelectorAll('[data-preset]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.preset === s.preset));
  document.querySelectorAll('[data-style]').forEach((b) => b.setAttribute('aria-pressed', +b.dataset.style === s.style));
  document.querySelectorAll('[data-norm]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.norm === s.norm));
  $('#clarity').checked = s.clarity;
  syncPaintUI();
}

function wire() {
  $('#openCam').onclick = openCamera;
  $('#shutter').onclick = capture;
  $('#closeCam').onclick = () => { stopCamera(); setView('intro'); };
  $('#errRetry').onclick = () => setView('intro');
  $('#again').onclick = () => { setView('intro'); window.scrollTo({ top: 0, behavior: 'smooth' }); };
  el.flip.onclick = () => { state.deviceId = null; state.facing = state.facing === 'user' ? 'environment' : 'user'; openCamera(); };
  el.devsel.onchange = () => { state.deviceId = el.devsel.value; openCamera(); };
  el.file.onchange = () => { fromFile(el.file.files[0]); el.file.value = ''; };

  const slide = (id, key) => {
    $(id).oninput = (e) => {
      state.settings[key] = +e.target.value; state.settings.preset = null;
      if (key === 'identity') state.settings.hook = null;   // the sliders set the caricaturist's push too
      if (key === 'expression') state.settings.cue = null;
      showWarp(); syncControls(); scheduleRedraw();
    };
  };
  slide('#sId', 'identity'); slide('#sEx', 'expression'); slide('#sHead', 'head');
  document.querySelectorAll('[data-preset]').forEach((b) => b.onclick = () => {
    Object.assign(state.settings, PRESETS[b.dataset.preset], { preset: b.dataset.preset });
    showWarp(); syncControls(); scheduleRedraw();
  });
  document.querySelectorAll('[data-style]').forEach((b) => b.onclick = () => { state.settings.style = +b.dataset.style; showWarp(); syncControls(); scheduleRedraw(); });
  document.querySelectorAll('[data-norm]').forEach((b) => b.onclick = () => { state.settings.norm = b.dataset.norm; showWarp(); syncControls(); scheduleRedraw(); });
  $('#clarity').onchange = (e) => { state.settings.clarity = e.target.checked; showWarp(); scheduleRedraw(); };
  document.querySelectorAll('[data-paint-style]').forEach((b) => b.onclick = () => { state.settings.paintStyle = b.dataset.paintStyle; syncPaintUI(); });
  el.paint.onclick = paintIt;
  el.showSeg.querySelectorAll('[data-show]').forEach((b) => b.onclick = () => { state.show = b.dataset.show; syncPaintUI(); redraw(); });

  // Hold either one to see the photo, framed like the picture.
  for (const b of [$('#compare'), el.chip]) {
    const down = (e) => {
      e.preventDefault();
      if (!state.a || state.comparing) return;
      state.comparing = true; b.setAttribute('aria-pressed', 'true');
      compose(meshFor(state.settings, true), { before: true });
    };
    const up = () => { if (!state.comparing) return; state.comparing = false; b.setAttribute('aria-pressed', 'false'); redraw(); };
    b.addEventListener('pointerdown', down);
    ['pointerup', 'pointerleave', 'pointercancel', 'blur'].forEach((ev) => b.addEventListener(ev, up));
    b.addEventListener('keydown', (e) => { if (e.key === ' ' || e.key === 'Enter') down(e); });
    b.addEventListener('keyup', up);
    b.addEventListener('contextmenu', (e) => e.preventDefault());
  }

  $('#pushes').onclick = (e) => { state.pushes = !state.pushes; e.currentTarget.setAttribute('aria-pressed', state.pushes); if (state.pushes) showWarp(); redraw(); };
  $('#save').onclick = () => el.out.toBlob((b) => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(b); a.download = 'caricature.png'; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }, 'image/png');
  if (navigator.canShare) {
    el.share.hidden = false;
    el.share.onclick = () => el.out.toBlob(async (b) => {
      const f = new File([b], 'caricature.png', { type: 'image/png' });
      if (navigator.canShare({ files: [f] })) navigator.share({ files: [f], title: 'My caricature' }).catch(() => {});
    }, 'image/png');
  }
}

async function samples() {
  try {
    const list = await fetch(at('samples/samples.json')).then((r) => r.json());
    if (!list.length) return;
    el.samples.hidden = false;
    for (const s of list) {
      const b = document.createElement('button');
      b.type = 'button'; b.title = s.title; b.setAttribute('aria-label', `Try the sample: ${s.title}`);
      b.innerHTML = `<img src="${at(`samples/${s.thumb}`)}" alt="">`;
      // Samples come with a painting made earlier from the Classic preset: the drawing shows first,
      // the painting is one tap away without spending one.
      b.onclick = async () => {
        ensureEmotionModel().catch(() => {});
        if (await fromUrl(at(`samples/${s.file}`)) && s.painted) {
          await adoptPainting(await loadImage(at(`samples/${s.painted}`)), s.brief, { show: false });
          showPaintMsg('This sample was painted ahead of time: tap Painting to see it, or Paint again for a fresh take.');
        }
      };
      el.samples.append(b);
    }
  } catch { /* no samples */ }
}

// ---------------------------------------------------------------- utils
function argmax(a) { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; }
function round(v) { return Math.round(v * 1000) / 1000; }
function cap(s) { return s.charAt(0).toUpperCase() + s.slice(1); }
function esc(s) { return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }
function hexRgb(h) { const n = parseInt(h.slice(1), 16); return [(n >> 16) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255]; }

// Beside the readings the picture's column sticks to the window: by its top, or by its bottom when taller.
const column = el.stage.parentElement;
const stick = () => column.style.setProperty('--stick', `${Math.min(12, innerHeight - column.offsetHeight - 16)}px`);
new ResizeObserver(stick).observe(column);
addEventListener('resize', stick);

wire();
syncControls();
samples();
// Test hook: ?demo=<image url>&preset=wild&style=1&pushes=1, plus &paint=1 (ask for a painting,
// &paintStyle=pop) or &painted=<image url> (adopt a finished painting without calling the painter).
const q = new URLSearchParams(location.search);
if (q.get('demo')) {
  if (PRESETS[q.get('preset')]) Object.assign(state.settings, PRESETS[q.get('preset')], { preset: q.get('preset') });
  if (q.has('style')) state.settings.style = +q.get('style');
  for (const [k, key] of [['id', 'identity'], ['ex', 'expression'], ['head', 'head'], ['focus', 'focus']]) if (q.has(k)) state.settings[key] = +q.get(k);
  if (q.get('norm')) state.settings.norm = q.get('norm');
  if (PAINT_STYLES[q.get('paintStyle')]) state.settings.paintStyle = q.get('paintStyle');
  state.pushes = q.get('pushes') === '1';
  fromUrl(q.get('demo')).then(async (ok) => {
    if (!ok) return;
    if (q.get('paint') === '1') await paintIt();
    else if (q.get('painted')) await adoptPainting(await loadImage(q.get('painted')), { style: 'gouache', strength: 'bold', features: [], expression: '' });
  }).catch((e) => fail(String(e)));
}
