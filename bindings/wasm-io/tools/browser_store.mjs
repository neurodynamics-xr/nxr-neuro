// THE BROWSER STORE IN CHROME, AND THE SAME BYTES READ NATIVELY: the scenario of test/store_scenario.mjs run in a real page on the origin-private file system
// (navigator.storage.getDirectory(): the same FileSystemDirectoryHandle interface as a folder the user grants), read back by a second page (a new module
// instance), then the folder copied out of the browser and read by the Python face (nxr_neuro, native SQLite and files): the same objects, the same values.
//
//   NXR_WASM_PACKAGE=<the built package folder> node bindings/wasm-io/tools/browser_store.mjs
//   PLAYWRIGHT_CORE  where `playwright-core` is (default: resolved from the working folder)
//   CHROME           Chrome 137+ (default: the macOS application); NXR_PYTHON: a Python with nxr_neuro (default python3)
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { mkdtempSync, mkdirSync, readFileSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, extname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { execFileSync } from 'node:child_process';

const here = dirname(fileURLToPath(import.meta.url));
const PACKAGE = process.env.NXR_WASM_PACKAGE;
if (!PACKAGE) throw new Error('NXR_WASM_PACKAGE: the built package folder (web.mjs, nxr_session.mjs, nxr_session.wasm)');
const where = process.env.PLAYWRIGHT_CORE ?? createRequire(join(process.cwd(), 'x.js')).resolve('playwright-core');
const playwright = await import(pathToFileURL(where.endsWith('.js') || where.endsWith('.mjs') ? where : join(where, 'index.js')).href);
const chromium = playwright.chromium ?? playwright.default.chromium;
const CHROME = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

// the package at /pkg/, the scenario at /test/, a blank page at /
const TYPES = { '.mjs': 'text/javascript', '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html' };
const server = createServer((rq, rs) => {
  const url = new URL(rq.url, 'http://x').pathname;
  const file = url === '/' ? null : url.startsWith('/pkg/') ? join(PACKAGE, url.slice(5)) : url.startsWith('/test/') ? join(here, '..', 'test', url.slice(6)) : null;
  try {
    const body = file ? readFileSync(file) : '<!doctype html><title>nxr browser store</title>';
    rs.writeHead(200, { 'content-type': file ? TYPES[extname(file)] ?? 'application/octet-stream' : 'text/html' });
    rs.end(body);
  } catch { rs.writeHead(404); rs.end(); }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const origin = `http://127.0.0.1:${server.address().port}`;
const browser = await chromium.launch({ executablePath: CHROME, headless: true });
const context = await browser.newContext();   // one origin's storage for every page
const out = mkdtempSync(join(process.env.NXR_TEST_TMP ?? tmpdir(), 'nxr-browser-store-'));
const failures = [];
try {
  const page = async () => {
    const p = await context.newPage();
    p.on('pageerror', (e) => failures.push(`page error: ${e.message}`));
    await p.goto(origin);
    return p;
  };
  const folder = `demo-${Date.now()}`;
  // 1. a page stores (a standalone sequencer) to a folder of the origin-private file system
  const first = await page();
  const ids = await first.evaluate(async (folder) => {
    const { nxrSession } = await import('/pkg/web.mjs');
    const { store } = await import('/test/store_scenario.mjs');
    const nxr = await nxrSession();
    const dir = await (await navigator.storage.getDirectory()).getDirectoryHandle(folder, { create: true });
    const g = await nxr.grant(dir);
    if (g.mode !== 'write') throw new Error(`the grant is ${g.mode}: ${g.reason}`);
    const notes = [];
    const ids = await store(nxr, g.root, (ok, what) => { if (!ok) throw new Error(what); notes.push(what); });
    await g.release();
    return { ...ids, notes };
  }, folder);
  console.log(`stored in Chrome (${ids.notes.length} checks): ${ids.notes.join('; ')}`);
  await first.close();
  // 2. another page (a new module instance) reads them back
  const second = await page();
  const back = await second.evaluate(async ({ folder, ids }) => {
    const { nxrSession } = await import('/pkg/web.mjs');
    const { read } = await import('/test/store_scenario.mjs');
    const nxr = await nxrSession();
    const g = await nxr.grant(await (await navigator.storage.getDirectory()).getDirectoryHandle(folder), { mode: 'read' });
    return read(nxr, g.root, ids, (ok, what) => { if (!ok) throw new Error(what); });
  }, { folder, ids });
  console.log(`read back in Chrome: values ${back.values.join(', ')}; measurements ${back.measured.join(', ')}`);
  // 3. the folder's bytes, copied out of the browser
  const files = await second.evaluate(async (folder) => {
    const out = {};
    const walk = async (dir, at) => {
      for await (const [name, h] of dir.entries()) {
        if (h.kind === 'directory') await walk(h, `${at}${name}/`);
        else {
          const bytes = new Uint8Array(await (await h.getFile()).arrayBuffer());
          let s = ''; for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
          out[`${at}${name}`] = btoa(s);
        }
      }
    };
    const root = await navigator.storage.getDirectory();
    await walk(await root.getDirectoryHandle(folder), '');
    await root.removeEntry(folder, { recursive: true });
    return out;
  }, folder);
  const left = Object.keys(files).filter((f) => f.endsWith('-journal') || f.endsWith('.writer.lock'));
  if (left.length) failures.push(`left behind after the stores: ${left}`);   // every commit finished, every lock released
  const dataset = join(out, 'demo');
  for (const [path, b64] of Object.entries(files)) {
    mkdirSync(dirname(join(dataset, path)), { recursive: true });
    writeFileSync(join(dataset, path), Buffer.from(b64, 'base64'));
  }
  console.log(`copied out: ${Object.keys(files).length} files (${Object.keys(files).filter((f) => !f.includes('/')).join(', ')} at the top)`);
  // 4. the Python face (native) reads the same objects
  const python = `
import json, sys, numpy as np, nxr_neuro as nn
ids = json.loads(sys.argv[2])
subject = nn.open_dataset(sys.argv[1]).subject('S1')
surface = subject.manifold(ids['surface'])
field = subject.field(ids['field'])
lobes = subject.selection(ids['lobes'])
area = subject.measurements(lobes, 'test_area')
print(json.dumps({'n_vertices': int(surface.n_vertices), 'values': np.asarray(field.array('values')).tolist(),
                  'measured': np.asarray(area.array('values')).tolist(), 'area_id': area.id}))`;
  const native = JSON.parse(execFileSync(process.env.NXR_PYTHON ?? 'python3', ['-c', python, dataset, JSON.stringify(ids)], { encoding: 'utf8' }).trim().split('\n').pop());
  console.log(`read natively (Python nxr_neuro): ${JSON.stringify(native)}`);
  if (native.n_vertices !== 6) failures.push(`native manifold: ${native.n_vertices} vertices`);
  if (native.values.join() !== back.values.join()) failures.push(`native field values differ: ${native.values} vs ${back.values}`);
  if (native.measured.join() !== back.measured.join() || native.area_id !== ids.area) failures.push(`native measurements differ: ${native.measured} vs ${back.measured}`);
} finally {
  await browser.close();
  server.close();
  rmSync(out, { recursive: true, force: true });
}
if (failures.length) { console.error(`FAILED:\n${failures.join('\n')}`); process.exit(1); }
console.log('the browser stored, and the native reader read the same values: the same format');
