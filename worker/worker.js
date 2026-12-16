/*
 * caricature-brain — writes the "caricaturist's notes" for the caricature app.
 *
 * The page POSTs /notes with NUMBERS ONLY (emotion scores, Action Unit
 * intensities, feature percentiles); the photo never leaves the browser.
 * Everything is checked against fixed lists here and the facts are rebuilt
 * server-side, so no free text from the request reaches the model.
 * Cascade: Groq llama-3.3-70b (if key) -> Gemini flash (if key)
 *   -> Workers AI llama-3.3-70b -> llama-4-scout -> llama-3.1-8b (no key needed).
 * Rate limits: salted-hash per IP + a global daily cap, in KV, 2-day expiry.
 */

const PER_IP_PER_DAY = 30;
const GLOBAL_PER_DAY = 400; // KV free tier: 1k writes/day account-wide; 2 writes/request
const MAX_TOKENS = 420;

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

export default {
  async fetch(req, env) {
    const headers = cors(req.headers.get('origin'));
    if (req.method === 'OPTIONS') return new Response(null, { headers });
    const url = new URL(req.url);
    if (req.method === 'GET') return new Response(JSON.stringify({ ok: true, service: 'caricature-brain' }), { headers });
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
