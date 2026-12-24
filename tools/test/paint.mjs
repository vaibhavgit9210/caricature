// End-to-end check of the painting step in headless Chrome: serves the site, runs each test photo
// through ?demo=...&paint=1, waits until the painting has been measured, saves the stage + a page
// screenshot, prints the brief and the measurements. Spends one real painting per photo.
//   node tools/test/paint.mjs [imgDir] [name ...]
// Env: PAINT_URL (default http://127.0.0.1:8787/paint, i.e. `wrangler dev` in worker/),
//      QS (extra query, e.g. '&preset=wild&paintStyle=pop'), TAG (file-name suffix).
import http from 'node:http';
import { readFileSync, readdirSync, writeFileSync, mkdirSync, existsSync, statSync } from 'node:fs';
import { join, extname, resolve } from 'node:path';
import puppeteer from 'puppeteer-core';

const ROOT = resolve(new URL('../..', import.meta.url).pathname);
const IMG = resolve(process.argv[2] || join(ROOT, 'tools/.cache/testimgs'));
const OUT = join(ROOT, 'tools/.cache/shots');
const PAINT_URL = process.env.PAINT_URL || 'http://127.0.0.1:8787/paint';
mkdirSync(OUT, { recursive: true });
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm',
  '.json': 'application/json', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png', '.css': 'text/css', '.svg': 'image/svg+xml' };

const server = http.createServer((req, res) => {
  const url = decodeURIComponent(req.url.split('?')[0]);
  const file = url.startsWith('/__test/') ? join(IMG, url.slice(8)) : join(ROOT, url === '/' ? 'index.html' : url);
  if (!existsSync(file) || statSync(file).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'content-type': MIME[extname(file)] || 'application/octet-stream' });
  res.end(readFileSync(file));
}).listen(0);
const port = server.address().port;

const names = process.argv.slice(3).length ? process.argv.slice(3)
  : readdirSync(IMG).filter((f) => /\.(jpe?g|png)$/i.test(f));
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: 'new',
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--window-size=1280,900'],
});
let failed = 0;
for (const name of names) {
  const page = await browser.newPage();
  await page.setViewport({ width: 1280, height: 900 });
  const logs = [];
  page.on('console', (m) => { if (m.type() === 'error' && !/XNNPACK/.test(m.text())) logs.push(`error: ${m.text()}`); });
  page.on('pageerror', (e) => logs.push(`pageerror: ${e.message}`));
  let rawPainting = null;   // the painter's own output, before the page corrects the skin colour
  page.on('response', async (r) => { if (r.url() === PAINT_URL && r.ok()) rawPainting = (await r.json().catch(() => ({}))).image || null; });
  const t0 = Date.now();
  // PAINTED=<url with {name}> adopts an existing painting instead of asking the painter (costs nothing).
  const stem = name.replace(/\.\w+$/, '');
  const how = process.env.PAINTED ? `&painted=${encodeURIComponent(process.env.PAINTED.replace('{name}', stem))}`
    : `&paint=1&paintUrl=${encodeURIComponent(PAINT_URL)}`;
  await page.goto(`http://localhost:${port}/?demo=/__test/${name}${how}${process.env.QS || ''}`);
  try {
    await page.waitForFunction(() => window.__cari?.paint?.measured || document.querySelector('#paintMsg.warn') || window.__cari?.view === 'error',
      { timeout: 240000, polling: 500 });
  } catch { logs.push('TIMEOUT'); }
  const info = await page.evaluate(() => {
    const s = window.__cari, p = s.paint, E = ['Anger', 'Contempt', 'Disgust', 'Fear', 'Happiness', 'Neutral', 'Sadness', 'Surprise'];
    const top = (r) => r && E.map((e, i) => [e, Math.round(r.probs[i] * 100)]).sort((x, y) => y[1] - x[1]).slice(0, 2).join(' ');
    return {
      view: s.view, msg: document.querySelector('#paintMsg').textContent, warn: document.querySelector('#paintMsg').classList.contains('warn'),
      top: s.top, photo: top({ probs: s.probs }), warp: top(s.cari), painting: top(p?.read),
      brief: p?.brief, measuredFace: !!p?.a, skin: p?.skin, card: document.querySelector('#cPaint')?.innerText.slice(0, 900),
      // Same formula as likeness() in js/app.js: direction rank against the sample faces, distance ratio.
      likeness: p?.a ? (() => {
        const z0 = s.a.z, z1 = p.a.z, K = z0.length, Z = s.fs.sampleZ;
        const len = (v, o = 0) => Math.sqrt(Array.from({ length: K }, (_, k) => v[o + k] ** 2).reduce((x, y) => x + y));
        const cos = (v, o = 0) => Array.from({ length: K }, (_, k) => z0[k] * v[o + k]).reduce((x, y) => x + y) / (len(z0) * len(v, o));
        const c = cos(z1); let below = 0;
        for (let i = 0; i < s.fs.nSample; i++) if (cos(Z, i * K) < c) below++;
        return { rank: +(below / s.fs.nSample).toFixed(4), further: +(len(z1) / len(z0)).toFixed(2) };
      })() : null,
      png: p?.img ? document.querySelector('#out').toDataURL('image/jpeg', 0.9) : null,
      raw: p?.img ? (p.img.src || p.img.toDataURL('image/jpeg', 0.92)) : null,
    };
  });
  const base = name.replace(/\.\w+$/, '') + (process.env.TAG || '');
  if (info.png) writeFileSync(join(OUT, `${base}-painted.jpg`), Buffer.from(info.png.split(',')[1], 'base64'));
  // The painting itself (no caption, skin not yet corrected) and its brief, e.g. to ship as a
  // sample's painting; with PAINTED the adopted (corrected) painting instead.
  const raw = rawPainting || info.raw?.split(',')[1];
  if (raw) writeFileSync(join(OUT, `${base}-painting.jpg`), Buffer.from(raw, 'base64'));
  if (info.brief) writeFileSync(join(OUT, `${base}-brief.json`), JSON.stringify(info.brief));
  delete info.raw;
  await page.screenshot({ path: join(OUT, `${base}-painted-page.png`), fullPage: true });
  const ok = !!info.png && !info.warn && !logs.length;
  delete info.png;
  console.log(`\n== ${name} (${((Date.now() - t0) / 1000).toFixed(1)}s) ${ok ? 'OK' : 'FAIL'}`, JSON.stringify(info, null, 1));
  if (logs.length) console.log(logs.slice(0, 12).join('\n'));
  if (!ok) failed++;
  await page.close();
}
await browser.close();
server.close();
process.exit(failed ? 1 : 0);
