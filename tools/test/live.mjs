import puppeteer from 'puppeteer-core';
const b = await puppeteer.launch({ executablePath: process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: 'new', args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
const p = await b.newPage(); const errs = [];
p.on('pageerror', (e) => errs.push(e.message)); p.on('console', (m) => { if (m.type() === 'error' && !/XNNPACK/.test(m.text())) errs.push(m.text()); });
const t0 = Date.now();
await p.goto('https://vaibhavkumar.is-a.dev/caricature/?demo=samples/laugh.jpg&style=1');
await p.waitForFunction(() => window.__cari && window.__cari.view === 'result' && window.__cari.cari, { timeout: 180000, polling: 500 });
const r = await p.evaluate(() => ({ top: window.__cari.top, photo: Math.round(Math.max(...window.__cari.probs) * 100), cari: Math.round(Math.max(...window.__cari.cari.probs) * 100) }));
console.log('live result', JSON.stringify(r), `${((Date.now() - t0) / 1000).toFixed(1)}s`, errs.length ? errs : 'no errors');
// "Ask the AI" goes through the caricature-brain worker (counts against its daily limit).
await p.click('#askAI');
await p.waitForFunction(() => window.__cari.notes || /resting/.test(document.querySelector('#askAI').textContent), { timeout: 90000, polling: 500 });
const notes = await p.evaluate(() => window.__cari.notes);
console.log('ai notes', notes ? JSON.stringify(notes) : 'FAILED: the page says the AI is resting', errs.length ? errs : 'no errors');
// "Paint it" spends one real painting from the daily allowance.
await p.click('#paint');
await p.waitForFunction(() => window.__cari.paint?.measured || document.querySelector('#paintMsg.warn'), { timeout: 120000, polling: 500 });
const painted = await p.evaluate(() => {
  const s = window.__cari, pr = s.paint?.read?.probs, E = ['Anger', 'Contempt', 'Disgust', 'Fear', 'Happiness', 'Neutral', 'Sadness', 'Surprise'];
  return { msg: document.querySelector('#paintMsg').textContent, brief: s.paint?.brief, skin: s.paint?.skin,
    reads: pr && E.map((e, i) => [e, Math.round(pr[i] * 100)]).sort((x, y) => y[1] - x[1]).slice(0, 2).join(' ') };
});
await p.screenshot({ path: new URL('../.cache/shots/live-painted.png', import.meta.url).pathname });
console.log('painting', JSON.stringify(painted), errs.length ? errs : 'no errors');
await b.close();
