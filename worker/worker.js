/*
 * caricature-brain — the caricature app's server side. Two jobs:
 *
 * POST /notes  writes the "caricaturist's notes" from NUMBERS ONLY (emotion scores, Action Unit
 *   intensities, feature percentiles). Everything is checked against fixed lists here and the
 *   facts are rebuilt server-side, so no free text from the request reaches the model.
 *   Cascade: Groq llama-3.3-70b (if key) -> Gemini flash (if key)
 *   -> Workers AI llama-3.3-70b -> llama-4-scout -> llama-3.1-8b (no key needed).
 * POST /paint  paints the caricature, only when the visitor taps Paint: two JPEGs of at most
 *   512 px (the measured warp and the photo, framed alike) plus the same kind of numbers. The
 *   prompt is assembled here from fixed phrases, FLUX.2 [klein] 4B on Workers AI paints it
 *   (zero data retention), and nothing is stored.
 * Rate limits: salted-hash per IP + a global daily cap, in KV, 2-day expiry.
 */

const PER_IP_PER_DAY = 30;
const GLOBAL_PER_DAY = 400; // KV free tier: 1k writes/day account-wide; 2 writes/request
const MAX_TOKENS = 420;

// ~120 neurons a painting: 70 a day fit the 10,000-neuron free allocation alongside the notes.
const PAINT_MODEL = '@cf/black-forest-labs/flux-2-klein-4b';
const PAINT_PER_IP = 8, PAINT_GLOBAL = 70;
const PAINT_W = 768, PAINT_H = 960, MAX_JPEG = 200000;
const PAINT_ORIGIN = /^(https:\/\/vaibhavkumar\.is-a\.dev|http:\/\/(localhost|127\.0\.0\.1)(:\d+)?)$/;

const EMOTIONS = ['Anger', 'Contempt', 'Disgust', 'Fear', 'Happiness', 'Neutral', 'Sadness', 'Surprise'];
const WORD = { Anger: 'angry', Contempt: 'contemptuous', Disgust: 'disgusted', Fear: 'afraid', Happiness: 'happy',
  Neutral: 'calm', Sadness: 'sad', Surprise: 'surprised' };
const AUS = {
  AU1: 'inner brow raiser', AU2: 'outer brow raiser', AU4: 'brow lowerer', AU5: 'upper lid raiser',
  'AU6/7': 'cheek raiser / lid tightener', AU10: 'upper lip raiser', AU12: 'lip corner puller (smile)',
  AU14: 'dimpler', AU15: 'lip corner depressor', AU16: 'lower lip depressor', AU17: 'chin raiser',
  AU18: 'lip pucker', AU20: 'lip stretcher', AU24: 'lip pressor', AU26: 'jaw drop', AU43: 'eyes closing',
};
const FEATURES = {
  'Face length': ['round, wide face', 'long, narrow face'], 'Jaw width': ['tapered jaw', 'broad, square jaw'],
  'Eye spacing': ['close-set eyes', 'wide-set eyes'], 'Eye size': ['small eyes', 'large eyes'],
  'Eye openness': ['narrow, hooded eyes', 'round, open eyes'], 'Eye tilt': ['down-turned eyes', 'up-turned eyes'],
  'Brow height': ['low, heavy brows', 'high-set brows'], 'Nose length': ['short nose', 'long nose'],
  'Nose width': ['narrow nose', 'broad nose'], 'Mouth width': ['small mouth', 'wide mouth'],
  'Lip fullness': ['thin lips', 'full lips'], 'Nose-to-lip gap': ['short upper lip', 'long upper lip'],
  'Chin length': ['short chin', 'long chin'],
};

// ---- painting: every phrase the painter can be told is in these tables ----
const STYLES = {
  painted: 'a detailed hand-painted magazine caricature in oils, soft realistic modelling and rich colour, plain pale background',
  gouache: 'gouache and coloured pencil, loose expressive brush strokes, soft painted shading, plain light grey background',
  ink: 'confident black ink lines with loose watercolour washes on white paper',
  pop: 'bold pop-art comic style: thick black outlines, flat bright colours and halftone dots, plain bright background',
};
// Each measured feature word -> [what it is, how a caricaturist pushes it].
const PUSH = {
  'round, wide face': ['the round, wide face', 'rounder and wider'], 'long, narrow face': ['the long, narrow face', 'longer and narrower'],
  'tapered jaw': ['the tapered jaw', 'narrower, almost to a point'], 'broad, square jaw': ['the broad, square jaw', 'broader and squarer'],
  'close-set eyes': ['the close-set eyes', 'closer together'], 'wide-set eyes': ['the wide-set eyes', 'further apart'],
  'small eyes': ['the small eyes', 'smaller'], 'large eyes': ['the large eyes', 'bigger'],
  'narrow, hooded eyes': ['the hooded eyes', 'heavier and narrower'], 'round, open eyes': ['the round, open eyes', 'rounder and wider open'],
  'down-turned eyes': ['the down-turned eyes', 'more down-turned'], 'up-turned eyes': ['the up-turned eyes', 'more up-turned'],
  'low, heavy brows': ['the low, heavy brows', 'lower and heavier'], 'high-set brows': ['the high-set brows', 'higher, with a taller forehead'],
  'short nose': ['the short nose', 'shorter, button-like'], 'long nose': ['the long nose', 'longer'],
  'narrow nose': ['the narrow nose', 'thinner and sharper'], 'broad nose': ['the broad nose', 'wider and fleshier'],
  'small mouth': ['the small mouth', 'smaller'], 'wide mouth': ['the wide mouth', 'wider'],
  'thin lips': ['the thin lips', 'thinner'], 'full lips': ['the full lips', 'fuller'],
  'short upper lip': ['the short upper lip', 'shorter, the nose closer to the mouth'], 'long upper lip': ['the long upper lip', 'longer'],
  'short chin': ['the short chin', 'smaller, almost tucked away'], 'long chin': ['the long chin', 'longer'],
};
// How hard the painter pushes; the page picks it from the preset (Lab / Classic / Wild).
const STRENGTH = {
  likeness: { lead: 'Repaint image 0 as a hand-painted caricature by a top caricature artist', more: '', expr: '' },
  bold: { lead: 'Repaint image 0 as a hand-painted caricature by a top caricature artist', more: '', expr: 'a little further' },
  wild: { lead: 'Repaint image 0 as an extreme caricature by a top caricature painter', more: 'much ', expr: 'much further' },
};
const EXPR = {
  // The cues that tell an emotion from its usual confusion: a laugh's corners go UP (a wide-open
  // mouth alone reads as surprise), surprise has round raised brows and a slack jaw (brows drawn
  // together and a stretched mouth read as fear).
  Happiness: ['the smile', (au) => [au.AU26 >= 0.4 ? 'a wide laughing grin with the mouth corners pulled up high' : 'a bigger, toothier grin with the corners pulled up',
    au['AU6/7'] >= 0.5 ? 'cheeks bunched up and eyes squeezed into crescents' : 'cheeks lifted', 'brows relaxed']],
  Surprise: ['the surprise', () => ['eyebrows lifted high in smooth arches, the forehead wrinkled', 'the jaw hanging loose in a round, amazed O', 'an amazed look']],
  Anger: ['the anger', () => ['brows slammed down and together', 'a hard glare', 'lips pressed tight']],
  Sadness: ['the sadness', () => ['inner brows raised and pinched', 'mouth corners pulled down', 'heavy eyelids']],
  Fear: ['the fear', () => ['eyes stretched wide', 'brows raised and drawn together', 'mouth stretched sideways']],
  Disgust: ['the disgust', () => ['nose wrinkled', 'upper lip curled up']],
  // No "not a smile": image models tend to draw whatever a prompt names, negated or not.
  Contempt: ['the smirk', () => ['a lopsided mouth with only one corner tucked up and back, the other corner flat', 'a sly, sceptical, unimpressed look']],
};
// The faint signals of a calm face (Action Units at 0.3 or more), sharpened rather than replaced.
const FAINT = {
  AU4: 'brows drawn slightly lower', AU24: 'lips pressed together', AU12: 'a faint half-smile', AU14: 'a wry, dimpled mouth corner',
  AU1: 'inner brows slightly raised', AU2: 'brows slightly raised', AU15: 'mouth corners turned slightly down',
  AU43: 'heavy-lidded eyes', 'AU6/7': 'a slight squint',
};

// The painter's brief: the prompt, and the same choices in plain words for the page.
function paintBrief(b) {
  const style = STYLES[b?.style] ? b.style : 'gouache';
  const strength = STRENGTH[b?.strength] ? b.strength : 'bold';
  const S = STRENGTH[strength];
  const top = EMOTIONS.includes(b?.emotion?.top) ? b.emotion.top : 'Neutral';
  const mixed = b?.emotion?.mixed === true;
  const au = {};
  for (const u of Array.isArray(b?.aus) ? b.aus : []) if (AUS[u?.id] && num(u.intensity, 0, 1) !== null) au[u.id] = u.intensity;
  const feats = (Array.isArray(b?.features) ? b.features : [])
    .filter((f) => FEATURES[f?.label]?.includes(f.word) && PUSH[f.word]).slice(0, 3)
    .map((f) => `${PUSH[f.word][0]} ${S.more}${PUSH[f.word][1]}`);
  const skin = /^#[0-9a-f]{6}$/i.test(b?.skin || '') ? b.skin.toLowerCase() : null;

  let shape, expression;
  if (strength === 'likeness') {
    shape = 'Keep every proportion of image 0 exactly: the big head on the small body, the face shape, the size and position of the eyes, nose and mouth.';
    expression = 'Keep the expression exactly as in image 0. Draw it with the confident, playful lines of a caricaturist.';
  } else {
    shape = strength === 'wild'
      ? `Keep the big head on the small body from image 0 and exaggerate even more, like a professional caricaturist${feats.length ? `: ${feats.join(', ')}` : ''}.`
      : `Keep the proportions of image 0, the big head on the small body, and push the same exaggerations a little further${feats.length ? `: ${feats.join(', ')}` : ''}.`;
    if (mixed) expression = 'Keep the ambiguous expression exactly as it is.';
    else if (EXPR[top]) expression = `Push ${EXPR[top][0]} ${S.expr}: ${EXPR[top][1](au).join(', ')}.`;
    else {
      const faint = Object.keys(FAINT).filter((k) => au[k] >= 0.3).sort((x, y) => au[y] - au[x]).slice(0, 2).map((k) => FAINT[k]);
      expression = faint.length ? `Keep the calm expression and sharpen its faint signals: ${faint.join(', ')}.` : 'Keep the calm expression.';
    }
  }
  const likeness = `The person must look exactly like image 1: the same skin colour (${skin ? `${skin}, ` : ''}never lighter), hair, facial hair, eyes and clothing.`;
  const prompt = [`${S.lead}: ${STYLES[style]}, no text, no signature.`, shape, expression, likeness].join(' ');
  return { prompt, shown: { style, strength, features: strength === 'likeness' ? [] : feats, expression } };
}

// Width and height from a baseline or progressive JPEG's frame header; null if it is not a JPEG.
function jpegSize(u8) {
  if (u8[0] !== 0xff || u8[1] !== 0xd8) return null;
  for (let i = 2; i + 9 < u8.length;) {
    if (u8[i] !== 0xff) return null;
    const m = u8[i + 1], len = (u8[i + 2] << 8) | u8[i + 3];
    if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) return { h: (u8[i + 5] << 8) | u8[i + 6], w: (u8[i + 7] << 8) | u8[i + 8] };
    i += 2 + len;
  }
  return null;
}

const SYSTEM = `You are the voice of a caricature app: a warm, witty caricaturist who also knows the science of facial expression (FACS, Ekman; Calder's expression caricatures; Barrett et al. 2019).

You get measurements of one face. Write short notes for the person in the photo, in the second person ("your").

Rules:
- Describe what the face SIGNALS and how people would likely READ it. Never claim to know what the person feels.
- Name the muscle movements (Action Units) that carry the expression, in plain words.
- Treat distinctive features as what a caricaturist would exaggerate, said kindly. Never call a feature good or bad, attractive or ugly.
- Mention only the movements and features listed in the measurements; never invent others. If no features are listed, say the drawing mostly pushes the expression.
- Never mention or guess race, ethnicity, nationality, age, gender, health or personality.
- If the reading is mixed, say what context would decide it.
- Plain modern English in short sentences, each ending with a full stop. No emoji, no markdown, no quotation marks inside values.

Reply with ONLY a JSON object with exactly these keys:
{"title": "a playful 2-5 word caption for the caricature, like a cartoon title",
 "read": "2-3 sentences: what the face is signalling, which movements carry it, how viewers would likely read it",
 "more": "1-2 sentences: which features the drawing pushed and why that keeps the likeness",
 "tip": "1 sentence: a practical observation about reading or showing this expression"}`;

const num = (v, lo, hi) => (typeof v === 'number' && Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : null);
const pct = (v) => `${Math.round(v * 100)}%`;

// Turn the request into plain facts, keeping only values from the lists above.
function facts(b) {
  const lines = [];
  const probs = (o) => EMOTIONS.map((e) => [e, num(o?.[e], 0, 1)]).filter(([, v]) => v !== null).sort((x, y) => y[1] - x[1]);
  const photo = probs(b?.emotion?.probs);
  if (!photo.length) return null;
  const mixed = b?.emotion?.mixed === true;
  lines.push(`Likely reading of the photo: ${photo.slice(0, 3).map(([e, v]) => `${WORD[e]} ${pct(v)}`).join(', ')}${mixed ? ' (mixed signals)' : ''}.`);
  const cari = probs(b?.caricature?.probs);
  if (cari.length) {
    const top = photo[0][0], before = photo[0][1], after = num(b.caricature.probs[top], 0, 1);
    lines.push(`Reading of the caricature: ${cari.slice(0, 3).map(([e, v]) => `${WORD[e]} ${pct(v)}`).join(', ')}` +
      (after === null ? '.' : `; "${WORD[top]}" went from ${pct(before)} to ${pct(after)}.`));
  }
  const v = num(b?.valence, -1.5, 1.5), a = num(b?.arousal, -1.5, 1.5);
  if (v !== null && a !== null) lines.push(`Valence ${v.toFixed(2)} (pleasant if positive), arousal ${a.toFixed(2)} (activated if positive).`);
  const aus = (Array.isArray(b?.aus) ? b.aus : []).filter((u) => AUS[u?.id] && num(u.intensity, 0, 1) !== null).slice(0, 8);
  if (aus.length) lines.push(`Active muscle movements (0-1, relative to everyday photos): ${aus.map((u) => `${u.id} ${AUS[u.id]} ${u.intensity.toFixed(2)}`).join('; ')}.`);
  else lines.push('No strong muscle movements: a relaxed face.');
  const asym = num(b?.asymmetry, 0, 1);
  if (asym !== null && asym > 0.35) lines.push('One side of the mouth is moving more than the other.');
  const feats = (Array.isArray(b?.features) ? b.features : [])
    .filter((f) => FEATURES[f?.label] && FEATURES[f.label].includes(f.word) && num(f.percentile, 0, 100) !== null).slice(0, 4);
  if (feats.length) lines.push(`Most distinctive features vs 38,327 faces: ${feats.map((f) => `${f.word} (${f.percentile >= 50 ? `more so than ${Math.round(f.percentile)}%` : `more so than ${100 - Math.round(f.percentile)}%`} of faces)`).join('; ')}.`);
  else lines.push('No single feature stands out reliably in this photo, so the drawing mostly pushes the expression.');
  const d = num(b?.distinctiveness, 0, 100);
  if (d !== null) lines.push(`Overall distinctiveness: more than ${Math.round(d)}% of faces.`);
  const s = b?.settings || {};
  const fx = num(s.features, 1, 3), ex = num(s.expression, 1, 3);
  if (fx !== null && ex !== null) lines.push(`The caricature pushes features +${Math.round((fx - 1) * 100)}% and the expression +${Math.round((ex - 1) * 100)}%.`);
  return lines.join('\n');
}

async function ipKey(req, salt) {
  const ip = req.headers.get('cf-connecting-ip') || '0';
  const buf = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(salt + ip));
  return [...new Uint8Array(buf)].slice(0, 12).map((x) => x.toString(16).padStart(2, '0')).join('');
}

async function bump(env, key, max) {
  const cur = parseInt((await env.LIMITS.get(key)) || '0', 10);
  if (cur >= max) return false;
  await env.LIMITS.put(key, String(cur + 1), { expirationTtl: 172800 });
  return true;
}

async function askGroq(env, model, user) {
  const r = await fetch('https://api.groq.com/openai/v1/chat/completions', {
    method: 'POST',
    headers: { authorization: `Bearer ${env.GROQ_API_KEY}`, 'content-type': 'application/json' },
    body: JSON.stringify({ model, messages: [{ role: 'system', content: SYSTEM }, { role: 'user', content: user }],
      max_tokens: MAX_TOKENS, temperature: 0.7, response_format: { type: 'json_object' } }),
  });
  if (!r.ok) throw new Error(`groq ${r.status}`);
  return (await r.json()).choices[0].message.content;
}

async function askGemini(env, model, user) {
  const r = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`, {
    method: 'POST',
    headers: { 'x-goog-api-key': env.GEMINI_API_KEY, 'content-type': 'application/json' },
    body: JSON.stringify({ systemInstruction: { parts: [{ text: SYSTEM }] }, contents: [{ role: 'user', parts: [{ text: user }] }],
      generationConfig: { maxOutputTokens: MAX_TOKENS, temperature: 0.7, responseMimeType: 'application/json' } }),
  });
  if (!r.ok) throw new Error(`gemini ${r.status}`);
  return (await r.json()).candidates[0].content.parts.map((p) => p.text || '').join('');
}

async function askWorkersAI(env, model, user) {
  const j = await env.AI.run(model, { messages: [{ role: 'system', content: SYSTEM }, { role: 'user', content: user }],
    max_tokens: MAX_TOKENS, temperature: 0.6 });
  const text = typeof j === 'string' ? j : typeof j.response === 'string' ? j.response : JSON.stringify(j.response ?? '');
  if (!text) throw new Error(`${model} empty`);
  return text;
}

// Pull the JSON object out of the reply and keep it short and plain.
function parse(text) {
  const m = text.match(/\{[\s\S]*\}/);
  if (!m) throw new Error('no json');
  const o = JSON.parse(m[0]);
  const clean = (s, max) => (typeof s === 'string' ? s.replace(/https?:\/\/\S+/g, '').replace(/[*_#`]/g, '').replace(/\s+/g, ' ').trim().slice(0, max) : '');
  const out = { title: clean(o.title, 48), read: clean(o.read, 520), more: clean(o.more, 320), tip: clean(o.tip, 240) };
  if (!out.title || !out.read) throw new Error('missing fields');
  if (/[^\x00-\x7F‐-‧‘-”…—–]/.test(out.title + out.read)) throw new Error('garbled');
  return out;
}

function cors(origin) {
  return { 'access-control-allow-origin': origin || '*', 'access-control-allow-methods': 'POST, OPTIONS',
    'access-control-allow-headers': 'content-type', 'content-type': 'application/json' };
}

const reply = (obj, status, headers) => new Response(JSON.stringify(obj), { status, headers });

async function paint(req, env) {
  const origin = req.headers.get('origin');
  // Browsers always send Origin on a cross-site POST: only the app's own pages may spend paintings.
  if (origin && !PAINT_ORIGIN.test(origin)) return reply({ error: 'origin not allowed' }, 403, { 'content-type': 'application/json' });
  const headers = cors(origin);
  if (+(req.headers.get('content-length') || 0) > 2 * MAX_JPEG + 10000) return reply({ error: 'too big' }, 413, headers);
  let form, b;
  try { form = await req.formData(); b = JSON.parse(form.get('facts') || ''); } catch { return reply({ error: 'bad request' }, 400, headers); }
  const imgs = [];
  for (const f of [form.get('warp'), form.get('photo')]) {
    if (!f || typeof f.arrayBuffer !== 'function' || f.size > MAX_JPEG) return reply({ error: 'bad image' }, 400, headers);
    const u8 = new Uint8Array(await f.arrayBuffer()), size = jpegSize(u8);
    if (!size || size.w > 512 || size.h > 512) return reply({ error: 'bad image' }, 400, headers);
    imgs.push(new Blob([u8], { type: 'image/jpeg' }));
  }
  const brief = paintBrief(b);

  const day = new Date().toISOString().slice(0, 10);
  const ip = await ipKey(req, env.IP_SALT || 'caricature');
  if (!(await bump(env, `paint:ip:${ip}:${day}`, PAINT_PER_IP)) || !(await bump(env, `paint:global:${day}`, PAINT_GLOBAL)))
    return reply({ busy: true, limit: true }, 429, headers);

  const fd = new FormData();
  fd.append('prompt', brief.prompt);
  fd.append('input_image_0', imgs[0], 'warp.jpg');
  fd.append('input_image_1', imgs[1], 'photo.jpg');
  fd.append('width', String(PAINT_W));
  fd.append('height', String(PAINT_H));
  const body = new Request('http://paint', { method: 'POST', body: fd });   // serialises the form with its boundary
  const t0 = Date.now();
  try {
    const out = await env.AI.run(PAINT_MODEL, { multipart: { body: body.body, contentType: body.headers.get('content-type') } });
    if (!out?.image) throw new Error('no image');
    return reply({ image: out.image, brief: brief.shown, model: PAINT_MODEL, ms: Date.now() - t0 }, 200, headers);
  } catch (e) {
    console.log('paint failed: ' + String(e).slice(0, 300));
    const refused = /nsfw|safety|moderat|flagged|policy/i.test(String(e));
    return reply(refused ? { error: 'refused' } : { busy: true }, refused ? 422 : 503, headers);
  }
}

export default {
  async fetch(req, env) {
    const headers = cors(req.headers.get('origin'));
    if (req.method === 'OPTIONS') return new Response(null, { headers });
    const url = new URL(req.url);
    if (req.method === 'GET') return new Response(JSON.stringify({ ok: true, service: 'caricature-brain' }), { headers });
    if (req.method === 'POST' && url.pathname === '/paint') return paint(req, env);
    if (req.method !== 'POST' || url.pathname !== '/notes') return new Response(JSON.stringify({ error: 'not found' }), { status: 404, headers });
    if (+(req.headers.get('content-length') || 0) > 8000) return new Response(JSON.stringify({ error: 'too big' }), { status: 413, headers });

    let body;
    try { body = await req.json(); } catch { return new Response(JSON.stringify({ error: 'bad json' }), { status: 400, headers }); }
    const user = facts(body);
    if (!user) return new Response(JSON.stringify({ error: 'no reading' }), { status: 400, headers });

    const day = new Date().toISOString().slice(0, 10);
    const ip = await ipKey(req, env.IP_SALT || 'caricature');
    if (!(await bump(env, `ip:${ip}:${day}`, PER_IP_PER_DAY)) || !(await bump(env, `global:${day}`, GLOBAL_PER_DAY)))
      return new Response(JSON.stringify({ busy: true, limit: true }), { status: 429, headers });

    const chain = [];
    if (env.GROQ_API_KEY) chain.push(['groq', 'llama-3.3-70b-versatile']);
    if (env.GEMINI_API_KEY) chain.push(['gemini', 'gemini-3.5-flash']);
    chain.push(['cf', '@cf/meta/llama-3.3-70b-instruct-fp8-fast'], ['cf', '@cf/meta/llama-4-scout-17b-16e-instruct'], ['cf', '@cf/meta/llama-3.1-8b-instruct']);
    const errs = [];
    for (const [kind, model] of chain) {
      try {
        const text = kind === 'groq' ? await askGroq(env, model, user) : kind === 'gemini' ? await askGemini(env, model, user) : await askWorkersAI(env, model, user);
        return new Response(JSON.stringify({ ...parse(text), model }), { headers });
      } catch (e) { errs.push(String(e)); }
    }
    console.log(errs.join(' | '));
    return new Response(JSON.stringify({ busy: true }), { status: 503, headers });
  },
};
