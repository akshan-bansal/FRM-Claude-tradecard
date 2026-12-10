// Desk Panel read-only cases for scripts/portos_beta.py: drives the built panel, served by a running WebHUD,
// in headless Chromium, and records every request it sends.
//
//   node scripts/desk_readonly.cjs <WebHUD base url> <token> <cases> <seed>
//
// Prints one JSON object: {cases: [{case, inputs, problems, writes}]}. Each case opens a fresh browser
// context, unlocks /desk with the token, then takes a seeded walk of clicks, typing and keys over every tab:
// meter tiles and their window buttons, the chart query and its examples, the basket forms, the demo
// prompt, any visible button. `writes` lists every request that is not a GET, as [method, path]; the
// Python side holds them to the declared list. Problems: a page error, a request to another origin, the
// token in any URL, or a request to a route that answers or registers for the card.
const { chromium } = require('playwright');

function rng(seed) {                       // mulberry32: the same walk on every run
  let a = seed >>> 0;
  return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const CARD_WIRE = [/^\/(v1\/)?intents\/[^/]+\/response$/, /^\/(v1\/)?card\/register$/, /^\/(v1\/)?card\/[^/]+$/,
                   /^\/(v1\/)?intents$/];
const ASKS = ['drawdown over the last 6 hours', 'nav and cash', 'fills per hour', 'accepted vs declined today',
              'meter 9 and meter 10', 'max exposure last 3 hours', 'the moon', 'risk controls', 'queue as a table',
              'p&l since 2026-12-01', 'win rate', 'display and cpu', ''];
const SYMBOLS = ['BTC/USD', 'ETH/USD', 'XIC.TO', 'VFV.TO', 'AAPL', 'GC', 'nope!!'];

(async () => {
  const [base, token, nCases, seed] = process.argv.slice(2);
  const origin = new URL(base).origin;
  const browser = await chromium.launch();
  const out = [];
  for (let i = 0; i < Number(nCases); i++) {
    const r = rng(Number(seed) + i * 7919);
    const pick = (xs) => xs[Math.floor(r() * xs.length)];
    const ctx = await browser.newContext({ viewport: { width: 1280, height: 900 } });
    const page = await ctx.newPage();
    page.setDefaultTimeout(1500);
    const problems = [], writes = [], steps = [];
    let gets = 0;
    await page.route('**/*', (route) => {
      const u = new URL(route.request().url());
      return u.origin === origin ? route.continue() : route.abort();   // offline: no font or CDN fetch
    });
    page.on('request', (q) => {
      const u = new URL(q.url());
      if (u.origin !== origin) {
        if (!/fonts\.(googleapis|gstatic)\.com$/.test(u.hostname)) problems.push(`request to another origin: ${u.origin}`);
        return;
      }
      if (q.url().includes(token)) problems.push(`token in a URL: ${u.pathname}`);
      if (CARD_WIRE.some((rx) => rx.test(u.pathname)) && q.method() !== 'GET') problems.push(`card-wire write: ${q.method()} ${u.pathname}`);
      if (q.method() === 'GET') gets += 1; else writes.push([q.method(), u.pathname]);
    });
    page.on('pageerror', (e) => problems.push(`page error: ${e.message}`));
    try {
      await page.goto(base + '/desk');
      await page.waitForSelector('#t', { state: 'visible', timeout: 10000 });
      await page.fill('#t', token);
      await page.click('#f button');
      await page.waitForSelector('#tab-atlas', { timeout: 10000 });
    } catch (e) {
      problems.push(`could not unlock the panel: ${e.message.split('\n')[0]}`);
      out.push({ case: i, inputs: { steps }, problems, writes });
      await ctx.close();
      continue;
    }
    const tabs = await page.$$eval('[role="tab"]', (els) => els.map((e) => '#' + e.id));
    const n = 8 + Math.floor(r() * 10);
    for (let k = 0; k < n; k++) {
      const act = pick(['tab', 'tab', 'tile', 'ask', 'example', 'search', 'basket', 'key', 'button', 'demo']);
      steps.push(act);
      try {
        if (await page.$eval('#takeover', (e) => !e.hidden).catch(() => false)) {
          await page.keyboard.press('Escape');               // a prompt on screen: the page owns it
          await page.waitForTimeout(100);
        }
        if (act === 'tab') {
          await page.click(pick(tabs));
        } else if (act === 'tile') {
          await page.click('#tab-atlas');
          const tiles = await page.$$('.mt-tile');
          if (tiles.length) {
            await pick(tiles).click();
            await page.waitForTimeout(250);
            const wins = await page.$$('#mt-dbi [data-win]');
            if (wins.length && r() < 0.6) { await pick(wins).click(); await page.waitForTimeout(200); }
            const tog = await page.$('#mt-dbi .bi-tog');
            if (tog && r() < 0.4) await tog.click();
            await page.click('#mt-close');
          }
        } else if (act === 'ask') {
          await page.click('#tab-atlas');
          await page.fill('#mt-q', pick(ASKS));
          await page.press('#mt-q', 'Enter');
          await page.waitForTimeout(250);
          const cand = await page.$$('#mt-answer [data-q]');
          if (cand.length && r() < 0.5) await pick(cand).click();
        } else if (act === 'example') {
          await page.click('#tab-atlas');
          const eg = await page.$$('#mt-eg [data-q]');
          if (eg.length) await pick(eg).click();
          await page.waitForTimeout(250);
        } else if (act === 'search') {
          await page.click('#tab-atlas');
          await page.fill('#mt-search', pick(['dd', 'nav', 'risk', 'zzz', '']));
        } else if (act === 'basket') {
          await page.click('#tab-basket');
          const boxes = await page.$$('#v-basket textarea');
          if (boxes.length) {
            const box = pick(boxes);
            await box.fill([pick(SYMBOLS), pick(SYMBOLS)].join(', '));
            const btns = await page.$$('#v-basket button');
            if (btns.length) await pick(btns).click();
            await page.waitForTimeout(300);
          }
        } else if (act === 'key') {
          await page.keyboard.press(pick(['Tab', 'Enter', ' ', 'Escape', 'ArrowRight', 'ArrowLeft']));
        } else if (act === 'demo') {
          const demo = await page.$("#show-prompt");
          if (demo) {
            await demo.click();
            const acts = await page.$$('#tk-acts button');
            if (acts.length) await pick(acts).click();
            await page.keyboard.press('Escape');
          }
        } else {
          const btns = await page.$$('button:visible');
          if (btns.length) await pick(btns).click();
        }
      } catch (e) {
        steps.push(`(skipped: ${e.message.split('\n')[0].slice(0, 60)})`);
      }
    }
    await page.waitForTimeout(300);
    out.push({ case: i, inputs: { steps: steps.slice(0, 24), gets }, problems: [...new Set(problems)], writes });
    await ctx.close();
  }
  await browser.close();
  process.stdout.write(JSON.stringify({ cases: out }));
})();
