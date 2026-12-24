// End-to-end check in headless Chrome: serves the site, runs each test photo through
// ?demo=, saves the caricature canvas + a page screenshot, prints the readings.
//   node tools/test/run.mjs [imgDir] [name ...]   (defaults: tools/.cache/testimgs, all)
// Extra query string via env QS, e.g. QS='&preset=wild&style=1'.
import http from 'node:http';
import { readFileSync, readdirSync, writeFileSync, mkdirSync, existsSync, statSync } from 'node:fs';
import { join, extname, resolve } from 'node:path';
import puppeteer from 'puppeteer-core';

const ROOT = resolve(new URL('../..', import.meta.url).pathname);
const IMG = resolve(process.argv[2] || join(ROOT, 'tools/.cache/testimgs'));
const OUT = join(ROOT, 'tools/.cache/shots');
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
  : readdirSync(IMG).filter((f) => /\.(jpe?g|png)$/i.test(f)).map((f) => f);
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
  page.on('console', (m) => { if (['error', 'warning'].includes(m.type())) logs.push(`${m.type()}: ${m.text()}`); });
  page.on('pageerror', (e) => logs.push(`pageerror: ${e.message}`));
  const t0 = Date.now();
  await page.goto(`http://localhost:${port}/?demo=/__test/${name}${process.env.QS || ''}`, { timeout: 120000 });
  try {
    await page.waitForFunction(() => window.__cari && ((window.__cari.view === 'result' && window.__cari.cari) || window.__cari.view === 'error'), { timeout: 180000, polling: 500 });
  } catch { logs.push('TIMEOUT'); }
  const info = await page.evaluate(() => {
    const s = window.__cari, E = ['Anger', 'Contempt', 'Disgust', 'Fear', 'Happiness', 'Neutral', 'Sadness', 'Surprise'];
    if (s.view !== 'result') return { view: s.view, err: document.querySelector('#errMsg').textContent, step: document.querySelector('#steps li.on')?.textContent };
    const fmt = (p) => p && Object.fromEntries(E.map((e, i) => [e, Math.round(p[i] * 100)]).filter(([, v]) => v >= 5));
    return {
      view: s.view, top: s.top, photo: fmt(s.probs), cnn: fmt(s.cnn?.probs), rule: fmt(s.rule), caricature: fmt(s.cari?.probs),
      va: s.cnn && [s.cnn.valence.toFixed(2), s.cnn.arousal.toFixed(2)], vaCari: s.cari && [s.cari.valence.toFixed(2), s.cari.arousal.toFixed(2)],
      feats: [...s.a.feats].sort((x, y) => Math.abs(y.z) - Math.abs(x.z)).slice(0, 3).map((f) => `${f.label} ${Math.round(f.pct * 100)}%`),
      distinct: Math.round(s.a.distinctPct * 100),
      aus: Object.values(s.aus).filter((u) => u.id && u.intensity > 0.2).map((u) => `${u.id}:${u.intensity.toFixed(2)}`),
      png: document.querySelector('#out').toDataURL('image/png'),
    };
  });
  const base = name.replace(/\.\w+$/, '') + (process.env.TAG || '');
  if (info.png) writeFileSync(join(OUT, `${base}.png`), Buffer.from(info.png.split(',')[1], 'base64'));
  await page.screenshot({ path: join(OUT, `${base}-page.png`), fullPage: true });
  delete info.png;
  console.log(`\n== ${name} (${((Date.now() - t0) / 1000).toFixed(1)}s)`, JSON.stringify(info));
  if (logs.length) console.log(logs.slice(0, 12).join('\n'));
  if (info.view !== 'result') failed++;
  await page.close();
}
await browser.close();
server.close();
process.exit(failed ? 1 : 0);
