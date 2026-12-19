// OBJECT FILES in the Node module (save_object, open_object, open_object_folder) and over HTTP in the browser module (httpFolder, grant_http): a field saved to
// a file of its own, opened again, an object folder's index; then the same folder served by a static server with Range support and read through `_io` calls,
// counting what the server was asked for (no listing, only ranges). Synthetic objects only.
import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { mkdtempSync, rmSync, readFileSync, statSync, existsSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, normalize, sep } from 'node:path';
import { skip, load, loadWeb } from './helpers.mjs';
import { P, F, VALUES, FRAME } from './store_scenario.mjs';

/** a static file server with Range support over `root` at /files/<name>/...; `log` collects `METHOD path range` for each request */
function serve(root, log) {
  const server = http.createServer((req, res) => {
    const url = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    log.push(`${req.method} ${url}${req.headers.range ? ` ${req.headers.range}` : ''}`);
    const file = normalize(join(root, url.replace(/^\/files\//, '')));
    if (!file.startsWith(root + sep) && file !== root) { res.writeHead(403).end(); return; }
    if (!url.startsWith('/files/') || !existsSync(file)) { res.writeHead(404).end(); return; }
    const st = statSync(file);
    if (st.isDirectory()) {
      if (!url.endsWith('/')) { res.writeHead(301, { Location: `${url}/` }).end(); return; }
      res.writeHead(200, { 'Content-Type': 'text/html' }).end('<html></html>');   // a directory has an answer, never its listing
      return;
    }
    const m = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range ?? '');
    if (!m) { res.writeHead(200, { 'Content-Length': st.size, 'Accept-Ranges': 'bytes' }); res.end(req.method === 'HEAD' ? undefined : readFileSync(file)); return; }
    const a = Number(m[1]), b = m[2] === '' ? st.size - 1 : Math.min(Number(m[2]), st.size - 1);
    if (a >= st.size) { res.writeHead(416, { 'Content-Range': `bytes */${st.size}` }).end(); return; }
    res.writeHead(206, { 'Content-Range': `bytes ${a}-${b}/${st.size}`, 'Content-Length': b - a + 1, 'Accept-Ranges': 'bytes' });
    res.end(readFileSync(file).subarray(a, b + 1));
  });
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve({ server, base: `http://127.0.0.1:${server.address().port}` })));
}

test('object files round trip in the Node module, and a folder of them is indexed', { skip }, async () => {
  const { nxr } = await load();
  const dir = mkdtempSync(join(process.env.NXR_TEST_TMP ?? tmpdir(), 'nxr-objects-'));
  try {
    const surface = nxr.Manifold.surface(nxr.array(P, [6, 3]), nxr.array(F, [8, 3]), 'octahedron', null, FRAME);
    const field = nxr.Field.made(surface, VALUES, 'cosine');
    const attributes = nxr.save_object(field, join(dir, 'cosine.field.zarr'), { labels: { subject: 's1' } });
    assert.equal(attributes.class, 'field');
    assert.equal(attributes.id, field.id);
    assert.throws(() => nxr.save_object(field, join(dir, 'cosine.field.zarr')), /exists/);   // an existing file is refused without replace
    nxr.save_object(field, join(dir, 'cosine.field.zarr'), { labels: { subject: 's1' }, replace: true });
    nxr.save_object(surface, join(dir, 'octahedron.manifold.zarr'));
    const index = JSON.parse(readFileSync(join(dir, 'index.json'), 'utf8'));
    assert.deepEqual(index.entries.map((e) => e.name), ['cosine.field.zarr', 'octahedron.manifold.zarr']);
    assert.equal(existsSync(join(dir, 'cosine.field.zarr', 'index.json')), false);           // only the folder holds one, not an object file inside it
    assert.deepEqual(readdirSync(join(dir, 'cosine.field.zarr')).includes('manifold'), true); // embedded

    const alone = nxr.open_object(join(dir, 'cosine.field.zarr'));
    assert.equal(alone.class_name, 'field');
    assert.equal(alone.id, field.id);
    assert.deepEqual(Array.from(alone.array('values')), Array.from(VALUES));
    const folder = nxr.open_object_folder(dir);
    assert.equal(folder.rows().length, 2);
    assert.deepEqual(folder.list('field', { subject: 's1' }).map((r) => r.name), ['cosine']);
    assert.deepEqual(folder.list('field', { subject: 'other' }), []);
    assert.equal(folder.find('cosine').id, field.id);
    assert.equal(folder.find('nothing'), null);
    const opened = folder.open_object('cosine');
    assert.equal(opened.id, field.id);
    assert.equal(folder.open_object(field.id), opened);                                        // one instance an id
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('a product manifold saves with its factors and opens as their product; replace rewrites an object opened from the same file', { skip }, async () => {
  const { nxr } = await load();
  const dir = mkdtempSync(join(process.env.NXR_TEST_TMP ?? tmpdir(), 'nxr-product-'));
  try {
    const first = nxr.Manifold.line(6, 0.5, 's', 0, 'clock', 'time'), second = nxr.Manifold.line(4, 2, 'mm', 1, 'ruler', 'x');
    const grid = nxr.product(first, second);
    const file = join(dir, 'grid.manifold.zarr');
    const attributes = nxr.save_object(grid, file);
    assert.deepEqual(Object.keys(attributes.references).sort(), ['factor0', 'factor1']);
    const opened = nxr.open_object(file);
    assert.equal(opened.id, grid.id);
    assert.deepEqual(opened.made_by.of.map((m) => m.id), [first.id, second.id]);
    assert.equal(opened.n_vertices, 24);
    // replace: the object opened from the file, saved onto that file
    const field = nxr.Field.made(first, Float64Array.from({ length: 6 }, (_, k) => k), 'ramp');
    const fieldFile = join(dir, 'ramp.field.zarr');
    nxr.save_object(field, fieldFile);
    const back = nxr.open_object(fieldFile);
    nxr.save_object(back, fieldFile, { replace: true });
    assert.deepEqual(Array.from(back.array('values')), [0, 1, 2, 3, 4, 5]);
    assert.deepEqual(Array.from(nxr.open_object(fieldFile).array('values')), [0, 1, 2, 3, 4, 5]);
    assert.equal(existsSync(`${fieldFile}.replacing`), false);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('an object folder, an object file and a dataset are read over HTTP with byte ranges, read only, with no listing', { skip }, async () => {
  const kernel = (await load()).nxr, page = (await loadWeb()).nxr;
  const dir = mkdtempSync(join(process.env.NXR_TEST_TMP ?? tmpdir(), 'nxr-http-'));
  const log = [];
  const { server, base } = await serve(dir, log);
  try {
    const surface = kernel.Manifold.surface(kernel.array(P, [6, 3]), kernel.array(F, [8, 3]), 'octahedron', null, FRAME);
    const field = kernel.Field.made(surface, VALUES, 'cosine');
    kernel.save_object(field, join(dir, 'objects', 'cosine.field.zarr'), { labels: { subject: 's1' } });
    kernel.save_object(surface, join(dir, 'objects', 'octahedron.manifold.zarr'));
    const ds = join(dir, 'demo');
    await kernel.create.dataset({ dataset: ds });
    await kernel.create.subject({ dataset: ds, name: 'S1' });
    await kernel.add.surface({ dataset: ds, subject: 'S1', name: 'helmet', vertices: kernel.array(P, [6, 3]), faces: kernel.array(F, [8, 3]) });

    // the object folder: its index from each object's zarr.json
    const g = await page.grant_http(`${base}/files/objects/`);
    assert.equal(g.mode, 'read');
    const folder = await page.open_object_folder_io(g.root);
    assert.deepEqual(folder.rows().map((r) => r.name), ['cosine', 'octahedron']);
    assert.deepEqual(folder.list('field', { subject: 's1' }).map((r) => r.id), [field.id]);
    const before = log.length;
    const opened = await folder.open_object_io('cosine');
    assert.equal(opened.id, field.id);
    assert.deepEqual(Array.from(await opened.array_io('values')), Array.from(VALUES));
    assert.ok(log.slice(before).some((l) => /^GET .*values.* bytes=\d+-\d+$/.test(l)), `an array is read by a range:\n${log.slice(before).join('\n')}`);
    // an object file alone
    const alone = await page.open_object_io(`${g.root}/cosine.field.zarr`);
    assert.equal(alone.id, field.id);
    // nothing is written, nothing listed: no request is a directory listing and none writes
    assert.ok(log.every((l) => /^(GET|HEAD) /.test(l)), 'only reads');
    assert.ok(log.every((l) => !/\/$/.test(l.split(' ')[1]) || l.startsWith('HEAD')), 'a directory is only probed with HEAD, never read');
    await assert.rejects(() => page.save_object_io(opened, `${g.root}/again.field.zarr`), /I\/O error|read only/i);

    // a dataset: a subject's manifold and its arrays
    const gd = await page.grant_http(`${base}/files/demo`);
    const subject = await (await page.open_dataset_io(gd.root)).subject_io('S1');
    const helmet = await subject.manifold_io('helmet');
    assert.equal(helmet.n_vertices, 6);
    assert.deepEqual((await subject.manifolds_io()).map((m) => m.name), ['helmet']);
    const [array] = helmet.array_names();
    assert.equal((await helmet.array_io(array)).length > 0, true);
  } finally { server.closeAllConnections(); server.close(); rmSync(dir, { recursive: true, force: true }); }
});
