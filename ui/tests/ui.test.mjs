// Browser tests. They start the mock API themselves, so no backend or key is needed.
//   cd ui/tests && npm install && npx playwright install chromium && npm test
// Set UI_URL to run the same checks against the real server.
import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { setTimeout as wait } from "node:timers/promises";
const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const axe = readFileSync(require.resolve("axe-core/axe.min.js"), "utf8");

const REAL = process.env.UI_URL, PORT = 8191;
let browser, servers = [];
const plain = REAL || `http://127.0.0.1:${PORT}`, keyed = REAL || `http://127.0.0.1:${PORT + 1}`;
const start = (port, env) => servers.push(spawn(process.platform === "win32" ? "python" : "python3", [new URL("mock_server.py", import.meta.url).pathname.replace(/^\/(\w:)/, "$1"), String(port)], { env: { ...process.env, ...env } }));

before(async () => {
  if (!REAL) {
    start(PORT, {}); start(PORT + 1, { MOCK_KEY: "1" });
    for (const u of [plain, keyed]) for (let i = 0; i < 50; i++) { if (await fetch(u).then(() => 1, () => 0)) break; await wait(100); }
  }
  browser = await chromium.launch();
});
after(async () => { await browser?.close(); servers.forEach((s) => s.kill()); });

async function open(url, opts = {}) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, ...opts });
  page.errors = []; page.on("pageerror", (e) => page.errors.push(e.message));
  await page.goto(url); await page.waitForSelector("#sample optgroup", { state: "attached" });
  return page;
}
async function check(page, where) {
  await page.evaluate(axe);
  const bad = await page.evaluate(async () => (await axe.run(document, { runOnly: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa", "best-practice"] })).violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target + " " + (n.any[0]?.message || "")).join(" | ")}`));
  assert.deepEqual(bad, [], where);
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${where}: page scrolls sideways`);
}
const run = async (page) => { await page.click("#run"); await page.waitForSelector(".scene"); };

for (const width of [1280, 320]) for (const url of new Set([plain, keyed])) test(`no accessibility violations or sideways scroll, ${width}px, ${url === plain ? "offline" : "with key"}`, async () => {
  const page = await open(url, { viewport: { width, height: 800 }, reducedMotion: "reduce" });
  await check(page, "start");
  await page.check("input[value=own]", { force: true }); await page.click("#run"); await check(page, "own ticket with error");
  await page.check("input[value=sample]", { force: true });
  if (await page.locator("input[value=hybrid]").isEnabled()) await page.check("input[value=hybrid]");
  await run(page);
  for (let i = 0; i < 6; i++) { await check(page, `step ${i + 1}`); await page.click("#next"); }
  await page.waitForSelector("#answer h2"); await check(page, "answer");
  await page.click("nav a[data-view=compare]"); await page.click("#compare-run"); await page.waitForSelector("#compare-out ol"); await check(page, "compare");
  await page.click("nav a[data-view=scores]"); await page.waitForSelector("#scores-out > *"); 
  for (const d of await page.locator("#scores-out summary").all()) await d.click();
  await check(page, "scores");
  assert.deepEqual(page.errors, []); await page.close();
});

test("plays by itself, pauses, and reaches the answer", async () => {
  const page = await open(plain); await page.selectOption("#speed", "2", { force: true }).catch(() => {});
  await run(page);
  assert.equal(await page.textContent("#play"), "Pause");
  await page.waitForFunction(() => document.querySelector("#stage-title").textContent.startsWith("Check"), null, { timeout: 15000 });
  await page.click("#play");
  const at = await page.textContent("#stage-title"); await wait(4000);
  assert.equal(await page.textContent("#stage-title"), at, "stays put when paused");
  assert.equal(await page.locator("#stage-body .cue:not(.on)").count(), 0, "pausing shows the whole step");
  await page.click("#finish"); await page.waitForSelector("#answer h2");
  assert.equal(await page.evaluate(() => document.activeElement.closest("#answer") !== null), true, "focus moves to the answer");
  await page.close();
});

test("reduced motion: nothing advances by itself", async () => {
  const page = await open(plain, { reducedMotion: "reduce" }); await run(page);
  assert.equal(await page.locator("#stage-body .cue:not(.on)").count(), 0);
  await wait(6000); assert.match(await page.textContent("#stage-title"), /^Read/); await page.close();
});

test("own ticket: empty is refused with a message, text runs, HTML stays text", async () => {
  const page = await open(plain, { reducedMotion: "reduce" });
  await page.check("input[value=own]", { force: true }); await page.click("#run");
  assert.equal(await page.isVisible("#issue-err"), true);
  assert.equal(await page.evaluate(() => document.activeElement.id), "issue");
  await page.fill("#issue", "My Visa card was stolen <img src=x onerror=window.hacked=1>"); await run(page);
  assert.equal(await page.isVisible("#issue-err"), false);
  assert.equal(await page.evaluate(() => window.hacked), undefined);
  await page.click("#rail li:nth-child(3) button"); assert.match(await page.textContent("#stage-body"), /point to Visa/); await page.close();
});

test("keyboard only: skip link, run, and walk to the end", async () => {
  const page = await open(plain, { reducedMotion: "reduce" });
  await page.keyboard.press("Tab"); assert.match(await page.evaluate(() => document.activeElement.className), /skip/);
  await page.keyboard.press("Enter"); assert.equal(await page.evaluate(() => document.activeElement.id), "main");
  for (let i = 0; i < 15 && (await page.evaluate(() => document.activeElement.id)) !== "run"; i++) await page.keyboard.press("Tab");
  await page.keyboard.press("Enter"); await page.waitForSelector(".scene");
  for (let i = 0; i < 25 && (await page.evaluate(() => document.activeElement.id)) !== "next"; i++) await page.keyboard.press("Tab");
  for (let i = 0; i < 6; i++) await page.keyboard.press("Enter");
  await page.waitForSelector("#answer h2"); await page.close();
});

test("server problems are explained", async () => {
  const page = await open(plain, { reducedMotion: "reduce" });
  await page.route("**/api/triage", (r) => r.fulfill({ status: 503, json: { detail: "no key" } })); await page.click("#run");
  await page.waitForSelector("#stage-body .bad"); assert.match(await page.textContent("#stage-body"), /no key/);
  await page.unroute("**/api/triage"); await page.route("**/api/triage", (r) => r.abort()); await page.click("#run");
  await page.waitForFunction(() => /can't reach/.test(document.querySelector("#stage-body").textContent)); await page.close();
});

test("offline results are always labelled", async () => {
  const page = await open(plain, { reducedMotion: "reduce" });
  if (!/Offline/.test(await page.textContent("#mode"))) return page.close();
  await run(page); await page.click("#finish"); assert.match(await page.textContent("#answer"), /Offline (answer|result)/); await page.close();
});
