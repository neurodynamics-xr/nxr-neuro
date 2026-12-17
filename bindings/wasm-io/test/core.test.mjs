// The core's objects and session in WebAssembly (js/core.mjs over src/core.cpp): the Python face's scenarios (bindings/python/tests/test_session.py,
// test_core_objects.py) on synthetic data, and the native answers (test/goldens/core-native.json, written by tools/core_golden.py through the Python face):
// a made surface's grid and filterbank, and a session's operations ending in the same state and log. Synthetic data only.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { skip, load } from './helpers.mjs';
import { generate, TYPES_FILE, SCHEMA } from '../tools/session_types.mjs';

const here = dirname(fileURLToPath(import.meta.url));
// Python writes an infinite filter edge as the bare token Infinity, which JSON lacks: read as a string, then revived
const GOLDEN = JSON.parse(readFileSync(join(here, 'goldens', 'core-native.json'), 'utf8').replace(/([:,[])(-?)Infinity\b/g, '$1"$2Infinity"'),
  (_k, v) => (v === 'Infinity' ? Infinity : v === '-Infinity' ? -Infinity : v));
const scratch = () => mkdtempSync(join(process.env.NXR_TEST_TMP ?? tmpdir(), 'nxr-core-'));
const UUID = /[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/g;
function normalised(value, folder) {   // as tools/core_golden.py: ids by first appearance, the dataset's folder as <dataset>
  const seen = new Map();
  const text = JSON.stringify(value).replaceAll(folder, '<dataset>').replace(UUID, (id) => { if (!seen.has(id)) seen.set(id, `<id ${seen.size}>`); return seen.get(id); });
  return JSON.parse(text);
}
/** equal, numbers within a relative 1e-12 of the larger (the native build and WebAssembly may round a last digit apart) */
function close(a, b, path = '') {
  if (typeof a === 'number' && typeof b === 'number' && !Number.isFinite(a)) return assert.equal(a, b, path);
  if (typeof a === 'number' && typeof b === 'number') return assert.ok(Math.abs(a - b) <= 1e-12 * Math.max(1, Math.abs(a), Math.abs(b)), `${path}: ${a} != ${b}`);
  if (Array.isArray(a) || ArrayBuffer.isView(a)) {
    assert.equal(a.length, b.length, `${path}: length`);
    for (let i = 0; i < a.length; ++i) close(a[i], b[i], `${path}[${i}]`);
    return;
  }
  if (a && typeof a === 'object') {
    assert.deepEqual(Object.keys(a).sort(), Object.keys(b).sort(), `${path}: keys`);
    for (const k of Object.keys(a)) close(a[k], b[k], `${path}.${k}`);
    return;
  }
  assert.equal(a, b, path);
}
const mesh = (nxr) => [nxr.array(Float64Array.from(GOLDEN.mesh.positions), [GOLDEN.mesh.positions.length / 3, 3]),
  nxr.array(Int32Array.from(GOLDEN.mesh.faces), [GOLDEN.mesh.faces.length / 3, 3])];

test('a made surface: its grid and filterbank are the native ones', { skip }, async () => {
  const { nxr } = await load();
  const sphere = nxr.Manifold.surface(...mesh(nxr), 'sphere');
  assert.equal(sphere.stored, false);
  assert.equal(sphere.kind, 'surface');
  const g = sphere.grid();
  assert.ok(g instanceof nxr.FactorGrid);
  assert.deepEqual(g.levels, GOLDEN.grid.levels);
  assert.deepEqual(g.levels.map((k) => g.cells(k)), GOLDEN.grid.cells);
  for (const [i, k] of g.levels.entries()) assert.deepEqual(Array.from(g.cell_of(k)), GOLDEN.grid.cell_of[i], `cell_of(${k})`);
  assert.deepEqual(Array.from(g.order.order), GOLDEN.grid.order);
  close(sphere.grid_structure(), GOLDEN.grid.structure, 'structure');
  const b = sphere.filterbank();
  assert.equal(b.size, GOLDEN.filterbank.size);
  close(b.factors, GOLDEN.filterbank.factors, 'factors');
  const gains = b.gains([GOLDEN.filterbank.at]);
  assert.deepEqual(gains.shape, [GOLDEN.filterbank.at.length, b.size]);
  close(Array.from(gains), GOLDEN.filterbank.gains.flat(), 'gains');
  close(Array.from(b.gains([GOLDEN.filterbank.at], [2, 0])), GOLDEN.filterbank.gains.flatMap((row) => [row[2], row[0]]), 'gains of two filters');
  {   // the spectral form: analysis by every filter, synthesis by the duals, back where the bank covers
    const at = GOLDEN.filterbank.at, n = at.length, re = Float64Array.from({ length: n }, (_, k) => Math.cos(k)), im = Float64Array.from({ length: n }, (_, k) => Math.sin(2 * k));
    const blocks = b.analysis([at], { re, im, shape: [n, 1] }), back = b.synthesis([at], blocks), cover = b.gains([at]);
    const covered = (k) => { let s = 0; for (let m = 0; m < b.size; ++m) s += cover[k * b.size + m] ** 2; return s > 1e-12; };
    assert.equal(blocks.length, b.size);
    for (let k = 0; k < n; ++k) if (covered(k)) { assert.ok(Math.abs(back.re[k] - re[k]) < 1e-12 && Math.abs(back.im[k] - im[k]) < 1e-12, 'analysis then synthesis is the identity where the bank covers'); }
  }
});

test("a made surface given its grid tree (made elsewhere, e.g. a worker's copy of the module): its grid is read from it, the same cells", { skip }, async () => {
  const { nxr } = await load();
  const made = nxr.Manifold.surface(...mesh(nxr), 'made').grid(), tree = made.tree();
  assert.equal(tree.codes.length, GOLDEN.mesh.positions.length / 3);
  assert.equal(tree.record.version, 1);
  const given = nxr.Manifold.surface(...mesh(nxr), 'given', tree).grid();
  assert.deepEqual(given.levels, made.levels);
  for (const j of made.levels) assert.deepEqual(Array.from(given.cell_of(j)), Array.from(made.cell_of(j)));
  assert.throws(() => nxr.Manifold.surface(...mesh(nxr), 'old', { codes: tree.codes, record: { ...tree.record, version: 99 } }).grid(), /another method or version/);
  assert.throws(() => nxr.Manifold.surface(...mesh(nxr), 'short', { codes: tree.codes.subarray(0, 3), record: tree.record }), /grid tree/);
});

test("a session's operations: the native state and log", { skip }, async () => {
  const { nxr } = await load();
  const dir = scratch();
  try {
    const [P, F] = mesh(nxr);
    const ds = join(dir, 'demo');
    await nxr.create.dataset({ dataset: ds });
    await nxr.create.subject({ dataset: ds, name: 'S1' });
    await nxr.add.surface({ dataset: ds, subject: 'S1', name: 'helmet', vertices: P, faces: F });
    await nxr.add.line({ dataset: ds, subject: 'S1', name: 'clock', n: 1000, spacing: 0.001, unit: 's' });
    await nxr.add.product({ dataset: ds, subject: 'S1', name: 'helmet x clock', factors: ['helmet', 'clock'] });
    const subject = nxr.open_dataset(ds).subject('S1');
    const helmet = subject.manifold('helmet'), product = subject.manifold('helmet x clock');

    const s = new nxr.Session();
    const seen = [];
    const stop = s.subscribe((op) => seen.push(op.name));
    assert.equal(s.open_subject(ds, 'S1').result, 'applied');
    const upper = [];
    for (let v = 0; v < P.length / 3; ++v) if (P[3 * v + 2] > 0) upper.push(v);
    const a = s.make_selection(helmet, upper, 'upper').arguments.id;
    const b = s.make_selection(helmet, [0, 1, 2], 'first three').arguments.id;
    const u = s.combine('union', a, b).arguments.id;
    assert.match(s.combine('union', a, 'not-an-id').result, /^refused: both selections must be in play/);
    const obj = s.object(a);
    assert.ok(obj instanceof nxr.Selection && obj.stored === false);
    assert.equal(s.store(a).result, 'applied');
    assert.ok(s.object(a) === obj && obj.stored === true);                     // the same object, stored under its id
    assert.equal(nxr.open_dataset(ds).subject('S1').selection(a).name, 'upper');
    s.set_address(product, { vertex: 10, space_level: 2, time_level: 6 });
    s.coarser('space');
    s.move('time', s.state.address.time_cell + 5);
    s.seek(0.5);
    s.set_grid_mode('dyadic', 4);
    s.finer('space');
    const layer = s.add_display_layer('selection', { object: u }).arguments.id;
    for (let k = 0; k < 3; ++k) s.set_look(layer, { width: 1 + k }, null, 'drag-1');
    s.undo(); s.redo(); s.undo();
    s.play();
    s.pause(0.25);
    const cell = s.cell();
    const ours = normalised({ state: s.state, log: s.log.map(({ sequence, name, result, note }) => ({ sequence, name, result, note })),
      cell: [cell.space_level, cell.space_cell, cell.time_level, cell.time_cell], value: Array.from(s.value(u)) }, ds);
    assert.deepEqual(ours, GOLDEN.session);
    assert.deepEqual(seen, s.log.map((op) => op.name));
    stop();
    s.play();
    assert.equal(seen.length, s.log.length - 1);
    assert.deepEqual(s.extent(), [0, 1]);                                     // the time lines in play: the address's
    s.seek(9);                                                                // absolute time, never clamped: outside the line, no time cell
    assert.ok(s.state.clock.time === 9 && s.state.address.time_cell === null);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('made objects: arrays without a copy, the algebra, operators, measurements, stored and read back', { skip }, async () => {
  const { nxr, NxrError } = await load();
  const dir = scratch();
  try {
    const ds = join(dir, 'demo');
    await nxr.create.dataset({ dataset: ds });
    await nxr.create.subject({ dataset: ds, name: 'S1' });
    const [P, F] = mesh(nxr);
    await nxr.add.surface({ dataset: ds, subject: 'S1', name: 'sphere', vertices: P, faces: F });
    const s = new nxr.Session();
    assert.equal(s.open_subject(ds, 'S1').result, 'applied');
    const S1 = nxr.open_dataset(ds).subject('S1');
    const sphere = S1.manifold('sphere');
    assert.equal(S1.manifold(sphere.id), sphere);   // one object an id, by name or id, while it is held
    const nv = sphere.n_vertices;

    const sensors = nxr.Manifold.points(nxr.array(new Float64Array([0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, -1]), [4, 3]), 'sensors');
    assert.equal(sensors.kind, 'points');
    // a complex field in the module's heap: the field holds that memory, and its values are a view of it (no copy either way)
    const z = nxr.alloc('complex64', [4]);
    for (let i = 0; i < 4; ++i) { z[2 * i] = i; z[2 * i + 1] = -0.5 * i; }
    const phase = nxr.Field.made(sensors, z, 'phase');
    assert.equal(phase.value_type, 'complex');
    const v = phase.values;
    assert.equal(v.dtype, 'complex64');
    assert.deepEqual(v.shape, [4]);
    assert.equal(v.copied, false);
    assert.ok(v.buffer === z.view().buffer && v.byteOffset === z.view().byteOffset);
    // a JavaScript-owned array is copied once; the object's view is of its own copy
    const owned = new Float64Array(nv).map((_, i) => Math.cos(0.1 * i));
    const source = nxr.Field.made(sphere, owned, 'source');
    assert.notEqual(source.values.buffer, owned.buffer);
    assert.deepEqual(Array.from(source.values), Array.from(owned));

    const front = nxr.Selection.cells(sphere, new Int32Array([3, 1, 2]), 0, 'front');
    const back = nxr.Selection.cells(sphere, new Int32Array([2, 5]), 0, 'back');
    const values = (sel) => Array.from(sel.array('values'), Number);
    assert.deepEqual(values(front.union(back)), [1, 2, 3, 5]);
    assert.deepEqual(values(front.intersection(back)), [2]);
    assert.deepEqual(values(front.difference(back)), [1, 3]);
    assert.deepEqual(values(front.toggle(back)), [1, 3, 5]);
    const lobes = nxr.Selection.labelling(sphere, Int32Array.from({ length: nv }, (_, i) => i % 3), ['a', 'b', 'c'], 0, 'lobes');
    assert.deepEqual(lobes.names, ['a', 'b', 'c']);
    assert.equal(lobes.n_members, 3);
    assert.throws(() => lobes.union(front), (e) => e instanceof NxrError && e.code === 'invalid_argument');
    const clock = nxr.Manifold.line(1000, 0.004, 's', 0, 'clock');
    const early = nxr.Selection.spans(clock, nxr.array(new Float64Array([0, 1, 2, 3]), [2, 2]), [], 'early');
    const late = nxr.Selection.spans(clock, nxr.array(new Float64Array([0.5, 2.5]), [1, 2]), [], 'late');
    assert.deepEqual(Array.from(early.union(late).array('values')), [0, 3]);

    // a dense operator and a sparse one, applied
    const lead = Float64Array.from({ length: 4 * nv }, (_, i) => Math.sin(0.37 * i));
    const forward = nxr.Operator.made(sphere, sensors, nxr.array(lead, [4, nv]), 'forward');
    const y = forward.apply(source);
    assert.equal(y.manifold, sensors);
    const want = [0, 1, 2, 3].map((r) => owned.reduce((acc, x, c) => acc + lead[r * nv + c] * x, 0));
    y.values.forEach((x, r) => assert.ok(Math.abs(x - want[r]) < 1e-9));
    const pick = nxr.Operator.csr(sphere, sensors, new Float64Array([2, 3]), new BigInt64Array([5n, 7n]), new BigInt64Array([0n, 1n, 1n, 2n, 2n]), 'pick');
    assert.deepEqual(Array.from(pick.apply(source).values), [2 * owned[5], 0, 3 * owned[7], 0]);

    const area = nxr.Measurements.made(lobes, 'test_area', new Int32Array([2, 0, 1]), new Float64Array([30, 10, 20]), 'm2', null, 'sum');
    assert.deepEqual(Array.from(area.members, Number), [2, 0, 1]);
    for (const made of [phase, front, lobes, early, forward, area]) assert.equal(s.store(made).result, 'applied', made.name);
    const again = nxr.open_dataset(ds).subject('S1');
    assert.equal(again.manifold(sensors.id).kind, 'points');
    const stored = again.field(phase.id);
    assert.equal(stored.values.dtype, 'complex64');
    assert.equal(stored.values.copied, true);   // read from the store
    assert.deepEqual(Array.from(stored.values), Array.from(z));
    assert.deepEqual(Array.from(stored.array('values', 1, 3)), Array.from(z.subarray(2, 6)));   // a region, read lazily
    const measures = again.measurements(again.selection(lobes.id), 'test_area');
    assert.equal(measures.id, area.id);
    assert.deepEqual(Array.from(measures.values), [10, 20, 30]);

    // a recording made on sensors x a line, its rate from rows
    const rec = nxr.Field.made(nxr.product(sensors, nxr.Manifold.line(64, 1 / 128, 's', 0, 'rec clock')), new Float32Array(4 * 64).fill(1), 'rec');
    assert.equal(s.store(rec).result, 'applied');
    const storedRec = nxr.open_dataset(ds).subject('S1').field(rec.id);
    assert.deepEqual([storedRec.rate, storedRec.n_samples, storedRec.n_channels], [128, 64, 4]);
    assert.equal(storedRec.channels().id, sensors.id);
    assert.equal(phase.rate, null);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('the GPU source: a device array read by region, prepared when its readback is asynchronous, stored with one copy down', { skip }, async () => {
  const { nxr } = await load();
  const line = nxr.Manifold.line(8, 1, 's', 0, 'line');
  const data = Float32Array.from({ length: 8 }, (_, i) => i * i);
  const reads = [];
  const gpu = { label: 'a GPUBuffer' };   // the executor's own object, given back by array_source
  const f = nxr.Field.made(line, nxr.device('webgpu', 'float32', [8], { owner: gpu, read: (start, stop) => { reads.push([start, stop]); return new Uint8Array(data.buffer, start[0] * 4, (stop[0] - start[0]) * 4).slice(); } }), 'elsewhere');
  const where = f.array_source('values');
  assert.deepEqual([where.device, where.layout, where.in_memory, where.owner], ['webgpu', 'C', false, gpu]);
  assert.deepEqual(Array.from(f.array('values', 2, 5)), [4, 9, 16]);
  assert.deepEqual(reads, [[[2], [5]]]);   // only the region crossed
  assert.equal(f.values.copied, true);

  // an asynchronous readback (mapAsync): a read before prepare is refused; prepared, the whole array serves any region with no second readback
  let readbacks = 0;
  const lazy = nxr.device('webgpu', 'float32', [8], { owner: gpu, readback: async (start, stop) => { readbacks += 1; return new Uint8Array(data.buffer.slice(start[0] * 4, stop[0] * 4)); } });
  const g = nxr.Field.made(line, lazy, 'read back');
  assert.throws(() => g.values, /not prepared/);
  await lazy.prepare();
  assert.deepEqual(Array.from(g.array('values', 1, 3)), [1, 4]);
  assert.deepEqual(Array.from(g.values), Array.from(data));
  assert.equal(readbacks, 1);

  // the device memory plan, and a store: one copy down under the same id, then out of the plan
  const dir = scratch();
  try {
    const ds = join(dir, 'scratch');
    await nxr.create.dataset({ dataset: ds });
    await nxr.create.subject({ dataset: ds, name: 'S1' });
    const s = new nxr.Session();
    assert.equal(s.open_subject(ds, 'S1').result, 'applied');
    s.set_device_budget('webgpu', 40);
    s.put_made(g);
    assert.deepEqual(s.device_plan.webgpu, { resident: 32, budget: 40, objects: { [g.id]: 32 } });
    assert.throws(() => s.put_made(f), /over budget/);
    assert.equal(s.store(g).result, 'applied');
    assert.equal(readbacks, 1);   // the prepared bytes were written: no second readback
    assert.equal(s.device_plan.webgpu.resident, 0);
    assert.equal(g.array_source('values').device, undefined);
    assert.deepEqual(Array.from(nxr.open_dataset(ds).subject('S1').field(g.id).values), Array.from(data));
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('the linear operator: tutorial 25 joint wavelet built, applied by the core, described with its uniforms; Operator.linear()', { skip }, async () => {
  const { nxr } = await load();
  const Op = nxr.LinearOperator;
  const V = 12, K = 6, N = 32, rate = 64;
  const modes = { manifold: 'eigenvalue', size: K }, vertices = { manifold: 'sensors', size: V }, time = { manifold: 'time', size: N };
  // orthonormal columns by Gram-Schmidt (C order [V x K])
  const syn = new Float64Array(V * K);
  for (let k = 0; k < K; ++k) {
    const col = Array.from({ length: V }, (_, i) => Math.sin(0.7 * (i + 1) * (k + 1)) + 0.1 * (i === k));
    for (let j = 0; j < k; ++j) { const d = col.reduce((a, x, i) => a + x * syn[i * K + j], 0); col.forEach((_, i) => { col[i] -= d * syn[i * K + j]; }); }
    const n = Math.hypot(...col);
    col.forEach((x, i) => { syn[i * K + k] = x / n; });
  }
  const ana = new Float64Array(K * V);
  for (let i = 0; i < V; ++i) for (let k = 0; k < K; ++k) ana[k * V + i] = syn[i * K + k];
  const lam = Float64Array.from({ length: K }, (_, k) => 100 * k * k), freq = Float64Array.from({ length: N / 2 + 1 }, (_, f) => (rate * f) / N);
  const fourier = Op.fourier(time, 'frequency');
  const spatial = Op.compose([Op.dense(nxr.array(syn, [V, K]), modes, vertices), Op.filter(modes, lam, 'meyer', 900, 2), Op.dense(nxr.array(ana, [K, V]), vertices, modes)]);
  const temporal = Op.compose([fourier.inverse(), Op.filter(fourier.codomain, freq, 'meyer', 8, 1), fourier]);
  const wavelet = Op.compose([Op.kronecker(spatial, Op.compose([Op.restriction(time, [8, 9, 10, 11, 12, 13, 14, 15], 'time cell'), temporal])),
    Op.kronecker(Op.embedding(vertices, [3], 'centre vertex'), Op.embedding(time, [10], 'centre sample'))]);
  assert.deepEqual([wavelet.domain.size, wavelet.codomain.size, wavelet.form], [1, V * 8, 'composition']);
  const u = wavelet.apply(new Float64Array([1]));
  assert.equal(u.dtype, 'float64');
  assert.ok(u.length === V * 8 && Math.max(...u.map(Math.abs)) > 0);
  const { document, arrays } = wavelet.describe({ result_name: 'joint wavelet' });
  assert.deepEqual(Object.keys(arrays).sort(), Object.keys(document.arrays).sort());
  assert.equal(document.uniforms['frequency.centre'].value, 8);
  assert.deepEqual(document.uniforms['centre vertex.start'], { kind: 'point', value: 3, count: 1, full: V });
  const matrix = Object.entries(document.arrays).find(([, a]) => a.shape[0] === V && a.shape[1] === K);
  assert.equal(matrix[1].layout, 'F');
  assert.equal(arrays[matrix[0]][3 * V + 5], syn[5 * K + 3]);   // column-major: element (5, 3)

  // a selection made from a labelling: the codes bound once, the chosen code a uniform (one for the restriction and its embedding)
  const labels = Array.from({ length: N }, (_, i) => (i * 7) % 4);
  const stripes = Op.compose([Op.embeddingOfCodes(time, labels, [2], 'stripes'), Op.restrictionOfCodes(time, labels, [2], 'stripes')]);
  const masked = stripes.apply(Float64Array.from({ length: N }, (_, i) => i + 1));
  assert.deepEqual(Array.from(masked), labels.map((c, i) => (c === 2 ? i + 1 : 0)));
  const coded = stripes.describe({}).document;
  assert.deepEqual(coded.uniforms, { 'stripes.code': { kind: 'code', value: 2, count: N / 4, full: N } });
  assert.equal(Object.keys(coded.arrays).length, 1);   // the labelling once, no members
  // the arrays are the description's own copies: values intact after more work in the module (they were views of freed memory)
  const kept = stripes.describe({}).arrays;
  for (let k = 0; k < 50; ++k) Op.compose([stripes, Op.identity(time)]).apply(new Float64Array(N));
  assert.deepEqual(Array.from(Object.values(kept)[0], Number), labels);

  // sparse (compressed rows), low rank, stacks: applied as their dense equivalents; a sparse matrix described in compressed rows
  const sq = { manifold: 'q', size: 3 }, two = { manifold: 'p', size: 2 };
  const sp = Op.sparse([0, 2, 3], [0, 2, 1], new Float64Array([1.5, -2, 4]), sq, two);
  assert.deepEqual(Array.from(sp.apply(new Float64Array([1, 2, 3]))), [1.5 - 6, 8]);
  const spd = sp.describe({}).document, spn = spd.operator;
  assert.equal(spn.words.layout, 'csr');
  assert.deepEqual(['values', 'inner', 'outer'].map((k) => spd.arrays[spn.arrays[k]].shape[0]), [3, 3, 3]);
  const lr = Op.lowRank(new Float64Array([1, 2]), new Float64Array([1, 0, -1]), sq, two);   // [1 2]ᵀ [1 0 -1]
  assert.deepEqual(Array.from(lr.apply(new Float64Array([1, 2, 3]))), [-2, -4]);
  assert.equal(Op.verticalStack([sp, lr]).codomain.size, 4);
  assert.deepEqual(Array.from(Op.horizontalStack([sp, sp]).apply(new Float64Array([1, 2, 3, 1, 2, 3]))), [2 * (1.5 - 6), 16]);

  // a made Operator's linear(): the same values as its apply
  const sensors = nxr.Manifold.points(nxr.array(new Float64Array(9), [3, 3]), 'three');
  const line = nxr.Manifold.line(2, 1, 's', 0, 'two');
  const made = nxr.Operator.made(line, sensors, nxr.array(new Float64Array([1, 2, 3, 4, 5, 6]), [3, 2]), 'm');
  const lin = made.linear();
  assert.deepEqual([lin.form, lin.domain.size, lin.codomain.size], ['dense', 2, 3]);
  assert.deepEqual(Array.from(lin.apply(new Float64Array([1, -1]))), [-1, -1, -1]);
});

test('the session types are what the schema gives', { skip: false }, () => {
  assert.equal(readFileSync(TYPES_FILE, 'utf8'), generate());
  const schema = JSON.parse(readFileSync(SCHEMA, 'utf8')).$defs;
  const types = readFileSync(TYPES_FILE, 'utf8');
  const state = types.slice(types.indexOf('export interface SessionState'));
  for (const key of Object.keys(schema.session_state.properties)) assert.match(state, new RegExp(`\\n  ${key}\\??:`), `SessionState.${key}`);
});

test('a made volume, a device field on it released through the session, a compute graph admitted on its bytes', { skip }, async () => {
  const { nxr } = await load();
  const vol = nxr.Manifold.volume([4, 3, 2], { voxel_to_mm: [2, 0, 0, -10, 0, 2, 0, -20, 0, 0, 3, 5, 0, 0, 0, 1], name: 'grid' });
  assert.deepEqual([vol.kind, vol.shape, vol.axes, vol.voxel_to_mm[0][3]], ['volume', [4, 3, 2], ['i', 'j', 'k'], -10]);
  let freed = 0;
  const data = new Float32Array(24 * 3);
  const f = nxr.Field.made(vol, nxr.device('webgpu', 'float32', [24, 3], { owner: {}, read: (a, b) => new Uint8Array(data.buffer).slice(0, (b[0] - a[0]) * 12), free: () => { freed += 1; } }), 'tissue');
  const s = new nxr.Session();
  s.put_made(vol);
  s.put_made(f);
  assert.equal(s.device_plan.webgpu.resident, 24 * 3 * 4);
  assert.equal(s.release(f).result, 'applied');
  assert.equal(freed, 1);
  assert.equal(s.release(vol).result, 'applied');
  const d = nxr.compute_graph.describe({ arrays: [], fields: [{ id: 'x', name: 'x', manifold: { kind: 'points', count: 4 }, channels: 1, value_type: 'scalar' }],
    nodes: [{ id: 'y', form: 'maximum', inputs: { x: 'x' }, params: { c: 0 }, output: 'y' }], held: ['y'] });
  assert.equal(d.nodes[0].library, 'L-P02');
  assert.equal(d.bytes.peak, 32);
  s.set_device_budget('webgpu', 16);
  assert.throws(() => s.admit_run('webgpu', d), /over budget/);
});
