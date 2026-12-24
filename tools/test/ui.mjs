// Landing page (desktop + phone) and the live camera flow with Chrome's fake camera.
//   node tools/test/ui.mjs
import http from 'node:http';
import { readFileSync, existsSync, statSync, mkdirSync } from 'node:fs';
import { join, extname, resolve } from 'node:path';
import puppeteer, { KnownDevices } from 'puppeteer-core';

const ROOT = resolve(new URL('../..', import.meta.url).pathname);
const OUT = join(ROOT, 'tools/.cache/shots');
mkdirSync(OUT, { recursive: true });
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json', '.jpg': 'image/jpeg', '.png': 'image/png' };
const server = http.createServer((req, res) => {
  const url = decodeURIComponent(req.url.split('?')[0]);
  const file = join(ROOT, url === '/' ? 'index.html' : url);
  if (!existsSync(file) || statSync(file).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'content-type': MIME[extname(file)] || 'application/octet-stream' }); res.end(readFileSync(file));
}).listen(0);
const base = `http://localhost:${server.address().port}/`;
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: 'new', protocolTimeout: 600000,
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--use-fake-ui-for-media-stream',
    '--use-fake-device-for-media-stream', `--use-file-for-fake-video-capture=${join(ROOT, 'tools/.cache/fakecam.y4m')}`],
});
const errors = [];
const watch = (p) => { p.on('pageerror', (e) => errors.push(e.message)); p.on('console', (m) => { if (m.type() === 'error' && !/XNNPACK|404/.test(m.text())) errors.push(m.text()); }); };

let page = await browser.newPage(); watch(page);
await page.setViewport({ width: 1280, height: 860 });
await page.goto(base); await page.waitForSelector('#samples button');
await page.screenshot({ path: join(OUT, 'landing-desktop.png') });
await page.close();

page = await browser.newPage(); watch(page);
await page.emulate(KnownDevices['iPhone 13']);
await page.goto(base); await page.waitForSelector('#samples button');
await page.screenshot({ path: join(OUT, 'landing-phone.png') });
// Camera flow on the phone layout.
await page.click('#openCam');
await page.waitForFunction(() => window.__cari.view === 'camera', { timeout: 30000 });
await page.waitForFunction(() => /Signalling|Face found/.test(document.querySelector('#live').textContent), { timeout: 120000, polling: 500 });
const live = await page.$eval('#live', (e) => e.textContent);
await page.screenshot({ path: join(OUT, 'camera-phone.png') });
await page.click('#shutter');
await page.waitForFunction(() => window.__cari.view === 'result' && window.__cari.cari, { timeout: 180000, polling: 500 });
const res = await page.evaluate(() => ({ top: window.__cari.top, mirror: window.__cari.mirror, size: [window.__cari.photo.width, window.__cari.photo.height] }));
await page.screenshot({ path: join(OUT, 'result-phone.png') });
await page.screenshot({ path: join(OUT, 'result-phone-full.png'), fullPage: true });
console.log('live chip:', live, '| result:', JSON.stringify(res));
await page.close();

// A sample on the phone layout: analysed, then its ready-made painting adopted and measured (no painter call).
page = await browser.newPage(); watch(page);
await page.emulate(KnownDevices['iPhone 13']);
await page.goto(base); await page.waitForSelector('#samples button');
await page.click('#samples button:nth-of-type(2)');
await page.waitForFunction(() => window.__cari.paint?.measured, { timeout: 180000, polling: 500 });
const sample = await page.evaluate(() => ({ show: window.__cari.show, segVisible: !document.querySelector('#showSeg').hidden,
  button: document.querySelector('#paint').textContent.trim(), measuredFace: !!window.__cari.paint.a, skin: window.__cari.paint.skin }));
await page.screenshot({ path: join(OUT, 'sample-phone.png') });
await page.screenshot({ path: join(OUT, 'sample-phone-full.png'), fullPage: true });
console.log('sample:', JSON.stringify(sample));
console.log(errors.length ? 'ERRORS:\n' + errors.join('\n') : 'no page errors');
await browser.close(); server.close();
