import puppeteer from 'puppeteer-core';
const b = await puppeteer.launch({ executablePath: process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: 'new', args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
const p = await b.newPage();
await p.setViewport({ width: 1280, height: 800, deviceScaleFactor: 1 });
await p.goto('https://vaibhavkumar.is-a.dev/caricature/?demo=samples/laugh.jpg&style=1');
await p.waitForFunction(() => window.__cari && window.__cari.view === 'result' && window.__cari.cari, { timeout: 180000, polling: 500 });
await new Promise((r) => setTimeout(r, 800));
await p.screenshot({ path: process.argv[2], clip: { x: 0, y: 0, width: 1280, height: 800 } });
await b.close();
