// Port.os keyboard cases for scripts/portos_beta.py: drives the HUD page in headless Chromium.
//
//   node scripts/portos_keyboard.cjs "<Port.os Desktop.html>" <reach cases> <no-decision cases> <seed>
//
// Prints one JSON object: {reach: [{case, inputs, problems}], decide: [...]}. A case with no problems passed.
// "reach": every control (12 app tiles, Settings, Power, Home) opens and closes from the keyboard alone,
// and focus goes into the sheet and back to the control that opened it.
// "decide": no key, on any surface, approves, declines or clears anything, or sends a request.
const { chromium } = require('playwright');

function rng(seed) {                       // mulberry32: the same cases on every run
  let a = seed >>> 0;
  return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

(async () => {
  const [file, nReach, nDecide, seed] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1400, height: 1000 }, deviceScaleFactor: 1 });
  const requests = [];
  const errors = [];
  // Offline: only the page itself loads. Fonts fall back to the system stack; any other request is
  // blocked and still recorded, so the no-request check below sees it.
  await page.route('**/*', (route) => (route.request().url().startsWith('file:') ? route.continue() : route.abort()));
  page.on('request', (r) => { if (!r.url().startsWith('file:') && !r.url().includes('fonts.g')) requests.push(r.url()); });
  page.on('pageerror', (e) => errors.push(e.message));
  const url = 'file://' + file;
  let base = '';
  const fresh = async () => { await page.goto(url); await page.waitForSelector('.tile'); requests.length = 0; base = page.url(); };
  await fresh();
  const controls = await page.$$eval('.tile, [data-sheet], #homeBtn',
    (els) => els.map((e) => e.dataset.app ? `[data-app="${e.dataset.app}"]`
      : e.dataset.sheet ? `[data-sheet="${e.dataset.sheet}"]` : '#homeBtn'));
  const sheetOpen = () => page.$eval('#sheet', (s) => !s.hidden);
  const focused = (sel) => page.$eval(sel, (e) => document.activeElement === e);
  const inSheet = () => page.evaluate(() => document.getElementById('sheet').contains(document.activeElement));

  const reach = [];
  const methods = ['tab', 'Enter', 'Space', 'Escape'];
  for (let i = 0; i < Number(nReach); i++) {
    const sel = controls[i % controls.length];
    const how = methods[Math.floor(i / controls.length) % methods.length];
    const problems = [];
    await fresh();
    const home = sel === '#homeBtn';
    if (how === 'tab') {
      await page.focus('body');
      let hit = false;
      for (let k = 0; k < controls.length + 4 && !hit; k++) { await page.keyboard.press('Tab'); hit = await focused(sel); }
      if (!hit) problems.push('not reachable with Tab');
      const ring = await page.$eval(sel, (e) => getComputedStyle(e).outlineStyle);
      if (hit && ring === 'none') problems.push('no visible focus ring');
    } else if (home) {
      await page.click('[data-sheet="settings"]');          // something for Home to close
      await page.focus(sel);
      await page.keyboard.press(how === 'Space' ? ' ' : how);
      if (how !== 'Escape' && await sheetOpen()) problems.push(`${how} on Home left the sheet open`);
      if (how === 'Escape' && await sheetOpen()) problems.push('Escape left the sheet open');
    } else {
      await page.focus(sel);
      await page.keyboard.press(how === 'Space' ? ' ' : 'Enter');
      if (!await sheetOpen()) problems.push(`${how === 'Escape' ? 'Enter' : how} did not open it`);
      else if (!await inSheet()) problems.push('focus did not move into the sheet');
      if (how === 'Escape') {
        await page.keyboard.press('Escape');
        if (await sheetOpen()) problems.push('Escape did not close it');
        if (!await focused(sel)) problems.push('focus did not return to the control that opened it');
      }
    }
    if (errors.length) problems.push(`page error: ${errors.splice(0).join('; ')}`);
    reach.push({ case: i, inputs: { control: sel, method: how }, problems });
  }

  const decide = [];
  const r = rng(Number(seed) || 1);
  const keys = ['Enter', ' ', 'ArrowRight', 'ArrowLeft', 'ArrowUp', 'ArrowDown', 'Tab', 'a', 'y', 'n', 'Escape'];
  const surfaces = controls.filter((c) => c !== '#homeBtn').concat(['home']);
  for (let i = 0; i < Number(nDecide); i++) {
    const surface = surfaces[i % surfaces.length];
    const seq = Array.from({ length: 10 }, () => keys[Math.floor(r() * keys.length)]);
    const problems = [];
    await fresh();
    if (surface !== 'home') { await page.focus(surface); await page.keyboard.press('Enter'); }
    for (const k of seq) await page.keyboard.press(k);
    const deciding = await page.$$eval('button, [role="button"], a',
      (els) => els.filter((e) => /\b(approve|accept|decline|reject|clear|sign)\b/i.test(e.textContent || e.getAttribute('aria-label') || ''))
        .map((e) => (e.textContent || e.getAttribute('aria-label')).trim()));
    if (deciding.length) problems.push(`decision controls present: ${deciding.join(', ')}`);
    if (requests.length) problems.push(`keys sent requests: ${requests.join(', ')}`);
    const msg = await page.$eval('#powerMsg', (e) => e.textContent).catch(() => '');
    if (msg && !/disabled/.test(msg)) problems.push(`power acted: ${msg}`);
    if (page.url() !== base) problems.push(`navigated to ${page.url()}`);
    if (errors.length) problems.push(`page error: ${errors.splice(0).join('; ')}`);
    decide.push({ case: i, inputs: { surface, keys: seq }, problems });
  }
  await browser.close();
  process.stdout.write(JSON.stringify({ reach, decide }));
})().catch((e) => { process.stderr.write(String(e.stack || e)); process.exit(1); });
