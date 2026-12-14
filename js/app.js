import { FilesetResolver, FaceLandmarker, ImageSegmenter } from '../vendor/mediapipe/vision_bundle.mjs';
import { loadFaceSpace } from './facespace.js';
import {
  EMOTIONS, EMOTION_INFO, actionUnits, ruleEvidence, clarityWeights, circumplex,
  loadEmotionModel, cropFace, classify, fuse, ruleWeight,
} from './emotion.js';
import { buildWarp } from './warp.js';
import { Renderer } from './render.js';

const ROOT = new URL('../', import.meta.url);
const at = (p) => new URL(p, ROOT).href;
const NOTES_URL = 'https://caricature-brain.vaibhavpro9210.workers.dev/notes';
const OUT_W = 1080, OUT_H = 1350, MAX_SIDE = 1600;
const PAPER = [0.961, 0.937, 0.894], INK = [0.122, 0.106, 0.086];

const PRESETS = {
  lab: { identity: 1.25, expression: 1.5, head: 1.0, style: 3 },   // the strengths used in the lab studies
  classic: { identity: 1.5, expression: 1.7, head: 1.2 },
  wild: { identity: 2.1, expression: 2.4, head: 1.38 },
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
  camDock: $('#camDock'), resDock: $('#resDock'), resHint: $('#resHint'), tune: $('#tune'), insights: $('#insights'),
  devsel: $('#devsel'), flip: $('#flip'), share: $('#share'), samples: $('#samples'),
};

const state = {
  view: 'intro', stream: null, facing: 'user', deviceId: null, mirror: true,
  photo: null, mask: null, pts: null, blend: null, a: null, aus: null, rule: null, cnn: null, probs: null,
  cari: null, mesh: null, pushes: false, comparing: false, notes: null,
  settings: { ...PRESETS.classic, style: 0, clarity: true, norm: 'everyone', preset: 'classic' },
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
      const [segmenter, fs] = await Promise.all([
        ImageSegmenter.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: at('models/selfie_segmenter.tflite'), delegate: 'CPU' },
          runningMode: 'IMAGE', outputConfidenceMasks: true, outputCategoryMask: false,
        }),
        loadFaceSpace(at('data/')),
      ]);
      return { landmarker, segmenter, fs, mode: 'IMAGE' };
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
  process(toCanvas(img));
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
    const seg = v.segmenter.segment(photo);
    const cm = seg.confidenceMasks[0];
    const mf = cm.getAsFloat32Array(), mw = cm.width, mh = cm.height;
    const mask = new Uint8Array(W * H);
    for (let y = 0; y < H; y++) {
      const sy = Math.min(mh - 1, Math.floor((y * mh) / H));
      for (let x = 0; x < W; x++) mask[y * W + x] = Math.round(255 * mf[sy * mw + Math.min(mw - 1, Math.floor((x * mw) / W))]);
    }
    seg.close();
    const a = v.fs.analyze(pts, blend);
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
    Object.assign(state, { photo, mask, pts, blend, a, aus, rule, cnn, probs: fuse(cnn?.probs, rule), cari: null, notes: null, fs: v.fs });
    state.top = EMOTIONS[argmax(state.probs)];
    const faceW = Math.hypot(pts[454][0] - pts[234][0], pts[454][1] - pts[234][1]);
    getRenderer().setSource(photo, mask, faceW);
    setView('result');
    syncControls();
    redraw();
    renderInsights();
    measure();
  } catch (e) {
    console.error(e);
    fail(`Something went wrong: ${e.message || e}. Try another photo.`);
  }
}

const tick = () => new Promise((r) => setTimeout(r, 0));

function colors(style) {
  const bg = hexRgb(EMOTION_INFO[state.top]?.color ?? '#e4572e').map((c) => 0.55 + 0.45 * c);
  return { paper: PAPER, ink: INK, bg: style === 1 ? bg : PAPER };
}

function caricaturePoints(s = state.settings) {
  const fs = state.fs;
  // Clarity only sharpens a reading people already agree on; it never picks a side
  // in a mixed or neutral face.
  const clear = s.clarity && state.top !== 'Neutral' && !mixedInfo().mixed;
  const weights = clear ? clarityWeights(fs.exprNames, state.probs, 0.6) : null;
  return fs.caricature(state.a, { identity: s.identity, expression: s.expression, weights, norm: s.norm });
}

function meshFor(s, plain = false) {
  const src = state.pts.map((p) => [p[0], p[1]]);
  return buildWarp({
    src, dst: plain ? src : caricaturePoints(s), imgW: state.photo.width, imgH: state.photo.height,
    outW: OUT_W, outH: OUT_H, head: plain ? 1 : s.head,
  });
}

function redraw() {
  if (!state.a) return;
  const s = state.settings;
  state.mesh = meshFor(s);
  const r = getRenderer();
  r.draw(state.mesh, s.style, colors(s.style));
  compose(r.canvas, state.mesh);
}

function compose(src, mesh, { before = false } = {}) {
  const g = el.out.getContext('2d');
  g.drawImage(src, 0, 0, OUT_W, OUT_H);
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
  const title = before ? 'Before: your photo, framed' : (state.notes?.title || TITLES[mixedInfo().mixed ? 'Mixed' : state.top]);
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
  g.font = '600 22px -apple-system, system-ui, sans-serif';
  g.fillStyle = 'rgba(31,27,22,.6)';
  g.textAlign = 'right';
  g.fillText('caricature · vaibhavkumar.is-a.dev', OUT_W - 36, OUT_H - 28);
  g.restore();
}

function roundRect(g, x, y, w, h, r) {
  g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
}

// How the caricature itself reads: render it as a photo, run the same network on it.
let measureTimer = 0;
function measure() {
  clearTimeout(measureTimer);
  measureTimer = setTimeout(async () => {
    if (!state.cnn || !state.mesh) return;
    const r = getRenderer();
    r.draw(state.mesh, 3, colors(3));
    try {
      const res = await classify(cropFace(r.canvas, state.mesh.outAfter));
      state.cari = res;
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
    <article class="card" id="cEvidence"></article>
    <article class="card" id="cCompass"></article>
    <article class="card" id="cFeatures"></article>
    <article class="card notes" id="cNotes"></article>`;
  renderReading(); renderEvidence(); renderCompass(); renderFeatures(); renderNotes();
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
  const cp = state.cari?.probs;
  const i = EMOTIONS.indexOf(top);
  const pct = (v) => `${Math.round(v * 100)}%`;
  const read = cp ? `
    <div class="read" style="--emo:${info.color}">
      <span>Photo</span><div class="meter ghost"><i style="width:${pct(p[i])}"></i></div><b>${pct(p[i])}</b>
      <span>Caricature</span><div class="meter"><i style="width:${pct(cp[i])}"></i></div><b>${pct(cp[i])}</b>
    </div>
    <p class="sub">${cp[i] > p[i] + 0.02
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
    <div class="legend"><span><i style="box-shadow:inset 0 0 0 1.5px var(--ink)"></i>photo</span>${cp ? '<span><i style="background:var(--ink)"></i>caricature</span>' : ''}</div>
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
    <p class="note">AU9 (nose wrinkle) can't be measured, because this face model never reports it, and AU6 and AU7 are read together. The caricature pushes only movements that are actually there; it never adds new ones.</p>`;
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
    <div class="legend"><span><i style="box-shadow:inset 0 0 0 2px var(--ink)"></i>photo</span>${cari ? '<span><i style="background:var(--ink)"></i>caricature</span>' : ''}</div>`;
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
    $(id).oninput = (e) => { state.settings[key] = +e.target.value; state.settings.preset = null; syncControls(); scheduleRedraw(); };
  };
  slide('#sId', 'identity'); slide('#sEx', 'expression'); slide('#sHead', 'head');
  document.querySelectorAll('[data-preset]').forEach((b) => b.onclick = () => {
    Object.assign(state.settings, PRESETS[b.dataset.preset], { preset: b.dataset.preset });
    syncControls(); scheduleRedraw();
  });
  document.querySelectorAll('[data-style]').forEach((b) => b.onclick = () => { state.settings.style = +b.dataset.style; syncControls(); redraw(); });
  document.querySelectorAll('[data-norm]').forEach((b) => b.onclick = () => { state.settings.norm = b.dataset.norm; syncControls(); scheduleRedraw(); });
  $('#clarity').onchange = (e) => { state.settings.clarity = e.target.checked; scheduleRedraw(); };

  const cmp = $('#compare');
  const down = (e) => {
    e.preventDefault();
    if (!state.a) return;
    state.comparing = true; cmp.setAttribute('aria-pressed', 'true');
    const mesh = meshFor(state.settings, true);
    const r = getRenderer();
    r.draw(mesh, state.settings.style, colors(state.settings.style));
    compose(r.canvas, mesh, { before: true });
  };
  const up = () => { if (!state.comparing) return; state.comparing = false; cmp.setAttribute('aria-pressed', 'false'); redraw(); };
  cmp.addEventListener('pointerdown', down);
  ['pointerup', 'pointerleave', 'pointercancel'].forEach((ev) => cmp.addEventListener(ev, up));
  cmp.addEventListener('keydown', (e) => { if (e.key === ' ' || e.key === 'Enter') down(e); });
  cmp.addEventListener('keyup', up);

  $('#pushes').onclick = (e) => { state.pushes = !state.pushes; e.currentTarget.setAttribute('aria-pressed', state.pushes); redraw(); };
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
      b.onclick = () => { ensureEmotionModel().catch(() => {}); fromUrl(at(`samples/${s.file}`)); };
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

wire();
syncControls();
samples();
// Test hook: ?demo=<image url>&preset=wild&style=1&pushes=1
const q = new URLSearchParams(location.search);
if (q.get('demo')) {
  if (PRESETS[q.get('preset')]) Object.assign(state.settings, PRESETS[q.get('preset')], { preset: q.get('preset') });
  if (q.has('style')) state.settings.style = +q.get('style');
  if (q.get('norm')) state.settings.norm = q.get('norm');
  state.pushes = q.get('pushes') === '1';
  fromUrl(q.get('demo')).catch((e) => fail(String(e)));
}
