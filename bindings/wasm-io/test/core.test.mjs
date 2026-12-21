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
  const b = sphere.filterbank(null, 1 / 3);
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

    const sensors = nxr.Manifold.points(nxr.array(new Float64Array([0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, -1]), [4, 3]), 'sensors', { name: 'scs', unit: 'm' });
    assert.equal(sensors.kind, 'points');
    assert.equal(sensors.property('coordinate_system').axes, 'ALS');   // filled from the known name
    assert.equal(nxr.Manifold.points(nxr.array(new Float64Array([0, 0, 1, 0, 1, 0]), [2, 3]), 'own', { name: 'device', unit: 'm', axes: 'RAS' }).property('coordinate_system').axes, 'RAS');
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
    const lobes = nxr.Field.labelling(sphere, Int32Array.from({ length: nv }, (_, i) => i % 3), ['a', 'b', 'c'], 0, 'lobes');
    assert.deepEqual(lobes.names, ['a', 'b', 'c']);
    assert.equal(lobes.value_type, 'integer');
    assert.deepEqual(lobes.parts.names, ['a', 'b', 'c']);
    assert.equal(lobes.union, undefined);   // a labelling is a field: no selection algebra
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

    const area = nxr.Field.made(lobes.parts, new Float64Array([10, 20, 30]), 'lobes/test_area', 'scalar', 'm2');   // a measurement: one value a part
    assert.deepEqual(area.factors, [lobes.parts.id]);
    for (const made of [phase, front, lobes, early, forward, area]) assert.equal(s.store(made).result, 'applied', made.name);
    const again = nxr.open_dataset(ds).subject('S1');
    assert.equal(again.manifold(sensors.id).kind, 'points');
    const stored = again.field(phase.id);
    assert.equal(stored.values.dtype, 'complex64');
    assert.equal(stored.values.copied, true);   // read from the store
    assert.deepEqual(Array.from(stored.values), Array.from(z));
    assert.deepEqual(Array.from(stored.array('values', 1, 3)), Array.from(z.subarray(2, 6)));   // a region, read lazily
    const measures = again.field(area.id);
    assert.deepEqual(measures.factors, [again.field(lobes.id).parts.id]);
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

test('the one Operator class: a declared form made with its attributes, an undeclared one refused, two dense composed into one', { skip }, async () => {
  const { nxr } = await load();
  const pts = nxr.Manifold.points({ data: new Float64Array([0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, -1]), shape: [4, 3] }, 'points');
  const relu = nxr.Operator.function('maximum', pts, pts, { c: 0 });
  assert.deepEqual([relu.property('form'), relu.property('library'), relu.property('linear')], ['maximum', 'L-P02', false]);
  assert.throws(() => nxr.Operator.function('softmax', pts, pts), /declares the form 'softmax'/);
  const a = nxr.Operator.function('dense', pts, pts, { over: 'channels' }, { values: { dtype: 'float64', shape: [2, 3], data: new Float64Array([1, 0, 0, 0, 1, 0]) } });
  const b = nxr.Operator.function('dense', pts, pts, { over: 'channels' }, { values: { dtype: 'float64', shape: [1, 2], data: new Float64Array([2, 3]) } });
  const ab = nxr.operations.compose(b, a);
  assert.deepEqual(Array.from(ab.array('values')), [2, 3, 0]);
  assert.throws(() => nxr.operations.compose(relu, a), /not linear/);
});

test('described: two dense Operators applied in turn are composed into one, and its array comes with the document (no object holds it)', { skip }, async () => {
  const { nxr } = await load();
  const pts = nxr.Manifold.points({ data: new Float64Array([0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, -1]), shape: [4, 3] }, 'points');
  const a = nxr.Operator.function('dense', pts, pts, { over: 'channels' }, { values: { dtype: 'float64', shape: [2, 3], data: new Float64Array([1, 0, 0, 0, 1, 0]) } });
  const b = nxr.Operator.function('dense', pts, pts, { over: 'channels' }, { values: { dtype: 'float64', shape: [1, 2], data: new Float64Array([2, 3]) } });
  const x = nxr.Field.made(pts, { data: new Float32Array(4 * 3), shape: [4, 3] }, 'x');
  const { document, arrays } = nxr.operations.described({ fields: [x], steps: [{ operator: a, inputs: { x: x.id }, output: 'y' }, { operator: b, inputs: { x: 'y' }, output: 'z' }], held: ['z'] });
  assert.equal(document.composed.length, 1);
  const one = document.composed[0].operator;
  const named = document.arrays.map((r) => r.id).filter((id) => id.startsWith(one + '/'));
  assert.ok(named.length > 0);
  assert.deepEqual(Object.keys(arrays).sort(), named.sort());   // exactly the composed Operator's arrays: every other one is its object's own
  assert.deepEqual(Array.from(arrays[one + '/values']), [2, 3, 0]);
  assert.equal(arrays[one + '/values'].copied, true);
});

test('a convolution\'s output volume from the core (operations.convolution_grid): torch\'s shape, placed where its windows are centred, accepted by check_fits', { skip }, async () => {
  const { nxr } = await load();
  const vol = nxr.Manifold.volume([6, 5, 4], { voxel_to_mm: [2, 0, 0, -10, 0, 2, 0, -20, 0, 0, 2, 5, 0, 0, 0, 1], name: 'in' });
  const down = nxr.operations.convolution_grid(vol, 3, 2, 1, false, 'down');   // o -> 2 o: spacing 4 mm, the same origin
  assert.deepEqual([down.kind, down.shape, down.name], ['volume', [3, 3, 2], 'down']);
  assert.deepEqual([down.voxel_to_mm[0][0], down.voxel_to_mm[0][3], down.voxel_to_mm[1][3], down.voxel_to_mm[2][3]], [4, -10, -20, 5]);
  const up = nxr.operations.convolution_grid(vol, 2, 2, 0, true);   // the input's index (o - 0.5) / 2: spacing 1 mm, a quarter of an input voxel before
  assert.deepEqual(up.shape, [12, 10, 8]);
  assert.deepEqual([up.voxel_to_mm[0][0], up.voxel_to_mm[0][3]], [1, -10.5]);
  const x = nxr.Field.made(vol, { data: new Float32Array(6 * 5 * 4 * 2), shape: [120, 2] }, 'x');
  const conv = nxr.Operator.function('convolution', vol, down, { kernel: 3, stride: 2, pad: 1 }, { weights: { data: new Float32Array(3 * 2 * 27), shape: [3, 2, 3, 3, 3] } }, 'conv');
  const fits = nxr.operations.check_fits({ fields: [x], steps: [{ operator: conv, inputs: { x: x.id }, output: 'y' }], held: ['y'] });
  assert.equal(fits.at(-1).channels, 3);
  assert.throws(() => nxr.operations.convolution_grid(nxr.Manifold.volume([2, 2, 2], { voxel_to_mm: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], name: 'tiny' }), 5), /smaller than a kernel of 5/);
});

test('the analytic route: a formula field on a line, run by the C++ engine (operations.execute), made and not stored', { skip }, async () => {
  const { nxr } = await load();
  const clock = nxr.Manifold.line(1000, 0.001, 's', 0, 'clock', 'time');
  const wave = nxr.Operator.function('expression', clock, clock, { expression: 'sin(2*pi*10*time)' }, {}, 'wave');
  assert.deepEqual([wave.property('library'), wave.property('linear')], ['L-P11', false]);
  const composition = { steps: [{ operator: wave, output: 'w', name: 'wave' }], held: ['w'] };
  assert.equal(nxr.operations.describe(composition).kind, 'description');
  const out = nxr.operations.execute(composition);
  assert.deepEqual(Object.keys(out), ['w']);
  assert.ok(out.w instanceof nxr.Field && out.w.stored === false);
  const values = out.w.array('values');
  assert.equal(values.length, 1000);
  let worst = 0;
  for (let k = 0; k < values.length; ++k) worst = Math.max(worst, Math.abs(values[k] - Math.sin(2 * Math.PI * 10 * 0.001 * k)));
  assert.ok(worst < 1e-6, `the formula's values differ by ${worst}`);
  // a formula in a coordinate the line does not offer is refused, naming what it offers
  const wrong = nxr.Operator.function('expression', clock, clock, { expression: 'sin(x)' }, {}, 'wrong');
  assert.throws(() => nxr.operations.execute({ steps: [{ operator: wrong, output: 'w' }], held: ['w'] }), /reads 'x'.*"time"/s);
});

test('the session types are what the schema gives', { skip: false }, () => {
  assert.equal(readFileSync(TYPES_FILE, 'utf8'), generate());
  const schema = JSON.parse(readFileSync(SCHEMA, 'utf8')).$defs;
  const types = readFileSync(TYPES_FILE, 'utf8');
  const state = types.slice(types.indexOf('export interface SessionState'));
  for (const key of Object.keys(schema.session_state.properties)) assert.match(state, new RegExp(`\\n  ${key}\\??:`), `SessionState.${key}`);
});

test('a volume\'s slice: a restriction run as a gather, the same ids for the same parameters, the refusals', { skip }, async () => {
  const { nxr } = await load();
  const vol = nxr.Manifold.volume([4, 3, 5], { voxel_to_mm: [2, 0, 0, -10, 0, 3, 0, -20, 0, 0, 4, 5, 0, 0, 0, 1], name: 'grid' });
  const cube = Float32Array.from({ length: 60 }, (_, n) => 100 * Math.floor(n / 15) + 10 * (Math.floor(n / 5) % 3) + (n % 5));   // (i, j, k): the last fastest
  const field = nxr.Field.made(vol, cube, 'intensity');
  const s = new nxr.Session();
  s.put_made(vol);
  s.put_made(field);
  const made = s.slice(vol, 'k', 2).arguments.made;
  const plane = s.object(made.manifold);
  assert.deepEqual(plane.slice_of, { volume: vol.id, axis: 'k', axis_position: 2, index: 2 });
  assert.deepEqual([plane.placement.first, plane.placement.second], [[0, 3, 0], [2, 0, 0]]);   // the later remaining axis (j) is the first factor, the earlier (i) the second
  const out = nxr.operations.execute({ fields: [field], steps: [{ operator: s.object(made.operator), inputs: { x: field.id }, output: 'slice' }], held: ['slice'] });
  const expected = Float32Array.from({ length: 12 }, (_, n) => cube[n * 5 + 2]);   // i, then j (the later fastest), at k = 2
  assert.deepEqual(Array.from(out.slice.values), Array.from(expected));
  assert.deepEqual(s.slice(vol, 'k', 2).arguments.made, made);
  assert.match(s.slice(vol, 'w', 0).result, /not an axis/);
  assert.match(s.slice(vol, 'k', 5).result, /not a voxel of axis k/);
});

test('a made volume, a device field on it released through the session, a description admitted on its bytes', { skip }, async () => {
  const { nxr } = await load();
  const vol = nxr.Manifold.volume([4, 3, 2], { voxel_to_mm: [2, 0, 0, -10, 0, 2, 0, -20, 0, 0, 3, 5, 0, 0, 0, 1], name: 'grid' });
  assert.deepEqual([vol.kind, vol.shape, vol.axes, vol.voxel_to_mm[0][3]], ['volume', [4, 3, 2], ['i', 'j', 'k'], -10]);
  const lines = vol.factor_manifolds();   // a volume's factors: three lines from its attributes, the volume's id and the axis as their ids
  assert.deepEqual(lines.map((l) => [l.id, l.kind, l.n_vertices, l.spacing]), [[`${vol.id}#i`, 'line', 4, 2], [`${vol.id}#j`, 'line', 3, 2], [`${vol.id}#k`, 'line', 2, 3]]);
  assert.deepEqual(vol.factors, lines.map((l) => l.id));
  assert.throws(() => lines[0].factor_manifolds(), /no volume/);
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
  const pts = nxr.Manifold.points({ data: new Float64Array([0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, -1]), shape: [4, 3] }, 'points');
  const x = nxr.Field.made(pts, new Float32Array(4), 'x');
  const relu = nxr.Operator.function('maximum', pts, pts, { c: 0 });
  const d = nxr.operations.describe({ fields: [x], steps: [{ operator: relu, inputs: { x: x.id }, output: 'y' }], held: ['y'] });
  assert.equal(d.kind, 'description');
  assert.equal(d.operators[0].library, 'L-P02');
  assert.equal(d.bytes.peak, 32);
  s.set_device_budget('webgpu', 16);
  assert.throws(() => s.admit_run('webgpu', d), /over budget/);
});

test("a product's cells above rank 3 are named by their bidegree: a selection, a labelling, a field, make_selection", { skip }, async () => {
  const { nxr } = await load();
  const box = nxr.Manifold.volume([3, 4, 5]);
  const clock = nxr.Manifold.line(6, 0.001, 's', 0, 'clock', 'time');
  const spacetime = nxr.product(box, clock);   // 24 cubes x 5 steps = 120 cells of bidegree (3, 1)
  const picked = nxr.Selection.cells(spacetime, new Int32Array([0, 5, 119]), 0, 'tesseracts', [3, 1]);
  assert.equal(picked.cell_parts.key, '3,1');
  assert.throws(() => nxr.Selection.cells(spacetime, new Int32Array([120]), 0, 'past the end', [3, 1]));
  const regions = nxr.Field.labelling(spacetime, new Int32Array(120), ['quiet'], 0, 'regions', [3, 1]);
  assert.equal(regions.cells.key, '3,1');
  assert.equal(nxr.Field.made(spacetime, new Float32Array(120), 'density', 'scalar', '', 0, [3, 1]).cells.key, '3,1');
  const s = new nxr.Session();
  s.put_made(spacetime);
  const made = s.make_selection(spacetime, [0, 5, 119], 'tesseracts', '', 0, [3, 1]);
  assert.equal(made.result, 'applied');
  assert.notEqual(s.make_selection(spacetime, [120], 'past', '', 0, [3, 1]).result, 'applied');
});

test('interpolate_sensors: one operator from the sensors to a surface (the spherical spline), refused across coordinate systems', { skip }, async () => {
  const { nxr } = await load();
  const s = new nxr.Session();
  const frame = { name: 'head', unit: 'm' };
  const made = s.parametric({ icosahedral: { subdivisions: 2 } }, ['0.09*x', '0.09*y', '0.09*z'], frame, 'ball');
  const ball = s.object(made.arguments.made.surface);
  const positions = new Float64Array(24 * 3);
  for (let i = 0; i < 24; ++i) {
    const z = 0.1 + 0.9 * (i + 0.5) / 24, r = Math.sqrt(1 - z * z), phi = i * 2.399963229728653;
    positions.set([0.09 * r * Math.cos(phi), 0.09 * r * Math.sin(phi), 0.09 * z], 3 * i);
  }
  const sensors = nxr.Manifold.points(nxr.array(positions, [24, 3]), 'sensors', frame);
  s.put_made(sensors);
  const applied = s.interpolate_sensors(sensors, ball);
  assert.equal(applied.result, 'applied');
  const operator = s.object(applied.arguments.made.interpolation);
  const w = operator.array('values');
  assert.deepEqual(Array.from(w.shape), [ball.n_vertices, 24]);
  const row = Array.from(w.data ?? w).slice(0, 24).reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(row - 1) < 1e-9);
  const elsewhere = nxr.Manifold.points(nxr.array(positions, [24, 3]), 'elsewhere', { name: 'scanner', unit: 'm' });
  s.put_made(elsewhere);
  assert.match(s.interpolate_sensors(elsewhere, ball).result, /different coordinate systems/);
});

test("mode_power: a band's cross-spectrum on the sensors read as power on a surface's modes (L-ME06), A = R T composed once; Parseval with the mass on a complete basis", { skip }, async (context) => {
  const { nxr } = await load();
  const s = new nxr.Session();
  const frame = { name: 'head', unit: 'm' };
  const made = s.parametric({ icosahedral: { subdivisions: 2 } }, ['0.09*x', '0.09*y', '0.09*z'], frame, 'ball');
  const ball = s.object(made.arguments.made.surface);
  const S = 24, positions = new Float64Array(S * 3);
  for (let i = 0; i < S; ++i) {
    const z = 0.1 + 0.9 * (i + 0.5) / S, r = Math.sqrt(1 - z * z), phi = i * 2.399963229728653;
    positions.set([0.09 * r * Math.cos(phi), 0.09 * r * Math.sin(phi), 0.09 * z], 3 * i);
  }
  const sensors = nxr.Manifold.points(nxr.array(positions, [S, 3]), 'sensors', frame);
  s.put_made(sensors);
  const spline = s.object(s.interpolate_sensors(sensors, ball).arguments.made.interpolation);
  const V = ball.n_vertices, E = V + ball.n_faces - 2;
  const solve = s.eigensolve(ball, { modes: E });   // every mode: the complete basis
  const calculus = s.exterior_calculus(ball, { mesh: 'intrinsic' });
  assert.equal(solve.result, 'applied');
  assert.equal(calculus.result, 'applied');
  // two draws on the sensors: a smooth field (the height) with two phases
  const draws = nxr.alloc('complex128', [S, 2]);
  for (let i = 0; i < S; ++i) {
    const h = positions[3 * i + 2] / 0.09, x = positions[3 * i] / 0.09;
    draws[4 * i] = h; draws[4 * i + 1] = 0.3 * h; draws[4 * i + 2] = 0.5 * x; draws[4 * i + 3] = -0.2 * h;
  }
  const field = nxr.Field.made(sensors, draws, 'draws', 'complex', 'fT');
  s.put_made(field);
  const spectrum = s.object(s.cross_spectrum(field).arguments.made.spectrum);
  const m = solve.arguments.made, hodge0 = calculus.arguments.made.hodge0;
  const applied = s.mode_power(spectrum, spline, m.eigenvalues, m.kinds, m.eigenvectors, hodge0);
  assert.equal(applied.result, 'applied');
  const power = Array.from(s.object(applied.arguments.made.power).values.data ?? s.object(applied.arguments.made.power).values);
  const lambda = Array.from(s.object(applied.arguments.made.eigenvalues).values.data ?? s.object(applied.arguments.made.eigenvalues).values);
  assert.equal(power.length, V);   // the constant and the V - 1 exact modes of a closed surface
  assert.equal(lambda[0], 0);
  for (let k = 1; k < V; ++k) assert.ok(lambda[k] >= lambda[k - 1] - 1e-9, `eigenvalues in order at ${k}`);
  // Parseval with the mass: sum_k p_k = tr(T C T^H M) = sum over draws and vertices of m_v |(T z)_v|^2
  const T = spline.array('values'), t = T.data ?? T;
  const mass = s.object(hodge0).array('data'), mv = mass.data ?? mass;
  let trace = 0;
  for (let d = 0; d < 2; ++d)
    for (let v = 0; v < V; ++v) {
      let re = 0, im = 0;
      for (let i = 0; i < S; ++i) { re += t[v * S + i] * draws[4 * i + 2 * d]; im += t[v * S + i] * draws[4 * i + 2 * d + 1]; }
      trace += mv[v] * (re * re + im * im);
    }
  const sum = power.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - trace) < 1e-8 * trace, `sum ${sum}, trace ${trace}`);
  // a smooth field: most of its power in the constant and the three first exact modes (degree 0 and 1 on the sphere)
  const low = power.slice(0, 4).reduce((a, b) => a + b, 0) / sum;
  assert.ok(low > 0.8, `the lowest four modes hold ${low}`);
  context.diagnostic(`mode_power: sum ${sum}, trace ${trace}, the lowest four modes hold ${low}`);
  // refused: a map from another manifold
  assert.match(s.mode_power(spectrum, s.object(m.eigenvectors), m.eigenvalues, m.kinds, m.eigenvectors, hodge0).result, /^refused: .*another manifold/);
});

test("standing_patterns: the standing part Re C analysed apart (L-M04): a pattern oscillating in phase is all standing, its first pattern the planted one; a turning one is two standing patterns", { skip }, async () => {
  const { nxr } = await load();
  const s = new nxr.Session();
  const S = 20, D = 4, positions = new Float64Array(S * 3), planted = new Float64Array(S);
  for (let i = 0; i < S; ++i) {
    const z = 0.1 + 0.9 * (i + 0.5) / S, r = Math.sqrt(1 - z * z), phi = i * 2.399963229728653;
    positions.set([r * Math.cos(phi), r * Math.sin(phi), z], 3 * i);
    planted[i] = r * Math.cos(phi) + 0.3 * z;
  }
  const sensors = nxr.Manifold.points(nxr.array(positions, [S, 3]), 'sensors', { name: 'head', unit: 'm' });
  s.put_made(sensors);
  const spectrumOf = (value, name) => {
    const draws = nxr.alloc('complex128', [S, D]);
    for (let i = 0; i < S; ++i) for (let d = 0; d < D; ++d) { const [re, im] = value(i, d); draws[2 * (i * D + d)] = re; draws[2 * (i * D + d) + 1] = im; }
    const field = nxr.Field.made(sensors, draws, name, 'complex', 'fT');
    s.put_made(field);
    return s.object(s.cross_spectrum(field).arguments.made.spectrum);
  };
  const read = (id) => { const o = s.object(id); return Array.from(o.values.data ?? o.values); };
  // a standing source: the planted pattern times a complex amplitude a draw
  const standing = s.standing_patterns(spectrumOf((i, d) => [Math.cos(0.9 * d) * (1 + 0.3 * d) * planted[i], Math.sin(0.9 * d) * (1 + 0.3 * d) * planted[i]], 'standing'), 3);
  assert.equal(standing.result, 'applied');
  const made = standing.arguments.made, patterns = read(made.patterns), balance = read(made.balance), shares = read(made.shares);
  const norm = Math.hypot(...planted);
  let corr = 0;
  for (let i = 0; i < S; ++i) corr += patterns[3 * i] * planted[i] / norm;
  assert.ok(Math.abs(balance[0] - 1) < 1e-12 && balance[1] < 1e-12, `balance ${balance}`);
  assert.ok(Math.abs(shares[0] - 1) < 1e-12 && Math.abs(corr - 1) < 1e-12, `share ${shares[0]}, correlation ${corr}`);
  // a turning source z = x - i y: the standing part x x^T + y y^T holds two patterns (their shares sum to 1); the travelling part is not zero
  const turning = s.standing_patterns(spectrumOf((i, d) => [positions[3 * i] * Math.cos(0.9 * d) + positions[3 * i + 1] * Math.sin(0.9 * d), positions[3 * i] * Math.sin(0.9 * d) - positions[3 * i + 1] * Math.cos(0.9 * d)], 'turning'), 3);
  assert.equal(turning.result, 'applied');
  const ts = read(turning.arguments.made.shares), tb = read(turning.arguments.made.balance);
  assert.ok(Math.abs(ts[0] + ts[1] - 1) < 1e-12 && ts[2] < 1e-12 && tb[1] > 0.1, `shares ${ts}, balance ${tb}`);
  // no default count
  const refused = s.standing_patterns(spectrumOf((i) => [planted[i], 0], 'again'));
  assert.notEqual(refused.result, 'applied');
  assert.match(JSON.stringify(refused), /count/);
});

test("the event-resolved split (cross_spectrum_band's events, read by standing_patterns): a dipole turning one way, then the other: each event travels, the travelling energy cancels between them", { skip }, async (context) => {
  const { nxr } = await load();
  const s = new nxr.Session();
  const S = 16, T = 1024, rate = 128, f = 16, positions = new Float64Array(S * 3);
  for (let i = 0; i < S; ++i) {
    const z = 0.1 + 0.9 * (i + 0.5) / S, r = Math.sqrt(1 - z * z), phi = i * 2.399963229728653;
    positions.set([r * Math.cos(phi), r * Math.sin(phi), z], 3 * i);
  }
  const sensors = nxr.Manifold.points(nxr.array(positions, [S, 3]), 'sensors', { name: 'head', unit: 'm' });
  const time = nxr.Manifold.line(T, 1 / rate, 's', 0, 'time', 'time');
  s.put_made(sensors); s.put_made(time);
  const values = new Float64Array(T * S);
  for (let t = 0; t < T; ++t) {
    const x = t / rate, c = Math.cos(2 * Math.PI * f * x), sn = Math.sin(2 * Math.PI * f * x), one = Math.exp(-((x - 2) ** 2) / 0.125), two = Math.exp(-((x - 6) ** 2) / 0.125);
    for (let i = 0; i < S; ++i) values[t * S + i] = one * (c * positions[3 * i] + sn * positions[3 * i + 1]) + two * (c * positions[3 * i] - sn * positions[3 * i + 1]);
  }
  const recording = nxr.Field.made(nxr.product(sensors, time), nxr.array(values, [T * S]), 'reversing', 'scalar', 'fT');
  s.put_made(recording);
  const spectrum = s.run('recording_spectrum', { field: recording.id, samples_a_chunk: 128, overlap_samples: 64, transform_samples: 256 }).arguments.made.spectrum;
  const events = nxr.Selection.spans(time, nxr.array(new Float64Array([1, 3, 5, 7]), [2, 2]), [], 'bursts');
  s.put_made(events);
  const banded = s.cross_spectrum_band(spectrum, { shape: 'morlet_band', parameters: { lo: 12, hi: 20 }, events: events.id, event_chunks: 'centre' });
  assert.equal(banded.result, 'applied');
  const split = s.standing_patterns(banded.arguments.made.band, 2);
  assert.equal(split.result, 'applied');
  const read = (id) => { const o = s.object(id); return Array.from(o.values.data ?? o.values); };
  const balance = read(split.arguments.made.event_balance), sums = read(split.arguments.made.travelling_energies), energies = read(split.arguments.made.event_energies);
  context.diagnostic(`event shares ${balance}; travelling energy summed ${sums[0]}, net ${sums[1]}; one event's ${energies[1]}`);
  assert.ok(Math.abs(balance[1] - balance[3]) < 1e-6 && balance[1] > 0.3, `shares ${balance}`);
  assert.ok(Math.abs(sums[0] - 2 * energies[1]) < 1e-6 * sums[0] && sums[1] < 1e-9 * sums[0], `sums ${sums}`);
  // no default for which chunks an event holds
  assert.match(JSON.stringify(s.cross_spectrum_band(spectrum, { shape: 'morlet_band', parameters: { lo: 12, hi: 20 }, events: events.id })), /no default/);
});

test("flow_split: a field whose phase turns round the pole of a spherical cap (z = x - i y on the sensors) carried to the cap is a rotational current (L-D12 through T, L-E10)", { skip }, async (context) => {
  const { nxr } = await load();
  const s = new nxr.Session();
  const frame = { name: 'head', unit: 'm' }, R = 0.09, cap = 1.0;
  // the cap: a square lattice mapped onto the disc, then onto the sphere of radius R within `cap` rad of the pole (no vertex at the pole)
  const X = '(u*sqrt(1-v*v/2))', Y = '(v*sqrt(1-u*u/2))', r = `sqrt(${X}*${X}+${Y}*${Y})`, side = 16;
  const made = s.parametric({ lattice: { vertices: [side, side], origin: [-1, -1], spacing: [2 / (side - 1), 2 / (side - 1)] } },
    [`${R}*sin(${cap}*${r})*${X}/${r}`, `${R}*sin(${cap}*${r})*${Y}/${r}`, `${R}*cos(${cap}*${r})`], frame, 'cap');
  const surface = s.object(made.arguments.made.surface);
  const S = 40, positions = new Float64Array(S * 3);
  for (let i = 0; i < S; ++i) {
    const z = Math.cos(cap) + (1 - Math.cos(cap)) * (i + 0.5) / S, w = Math.sqrt(1 - z * z), phi = i * 2.399963229728653;
    positions.set([R * w * Math.cos(phi), R * w * Math.sin(phi), R * z], 3 * i);
  }
  const sensors = nxr.Manifold.points(nxr.array(positions, [S, 3]), 'sensors', frame);
  s.put_made(sensors);
  const spline = s.object(s.interpolate_sensors(sensors, surface, { centre: [0, 0, 0] }).arguments.made.interpolation);
  const solve = s.eigensolve(surface, { modes: 60 });
  assert.equal(solve.result, 'applied', solve.result);
  const m = solve.arguments.made, triangulation = s.object(m.triangulation);
  // one draw: z = (x - i y) / R, a field whose phase turns once round the pole (the positive-frequency coefficient of x cos(w t) + y sin(w t))
  const draws = nxr.alloc('complex128', [S, 1]);
  for (let i = 0; i < S; ++i) { draws[2 * i] = positions[3 * i] / R; draws[2 * i + 1] = -positions[3 * i + 1] / R; }
  const field = nxr.Field.made(sensors, draws, 'draws', 'complex', 'fT');
  s.put_made(field);
  const spectrum = s.object(s.cross_spectrum(field).arguments.made.spectrum);
  const carried = s.phase_current(spectrum, spline, triangulation);
  assert.equal(carried.result, 'applied', carried.result);
  const split = s.flow_split(carried.arguments.made.current, surface, m.eigenvalues, m.kinds, m.eigenvectors);
  assert.equal(split.result, 'applied', split.result);
  const read = (id) => { const o = s.object(id); const v = o.values ?? o.array('values'); return Array.from(v.data ?? v); };
  const grad = read(split.arguments.made.gradient_part), rot = read(split.arguments.made.rotational_part), psi = read(split.arguments.made.stream), mag = read(split.arguments.made.magnitude);
  const calculus = s.exterior_calculus(surface, { mesh: 'intrinsic' });
  const star1 = (() => { const a = s.object(calculus.arguments.made.hodge1).array('data'); return a.data ?? a; })();
  let eg = 0, er = 0;
  for (let e = 0; e < grad.length; ++e) { eg += star1[e] * grad[e] ** 2; er += star1[e] * rot[e] ** 2; }
  // the rotational stream function follows the height (a turn round the pole: psi = c (z - z_rim)) and the magnitude the distance from the axis
  const p = triangulation.array('positions'), P = p.data ?? p, V = psi.length;
  const corr = (a, b) => { const n = a.length, ma = a.reduce((x, y) => x + y, 0) / n, mb = b.reduce((x, y) => x + y, 0) / n; let ab = 0, aa = 0, bb = 0; for (let k = 0; k < n; ++k) { ab += (a[k] - ma) * (b[k] - mb); aa += (a[k] - ma) ** 2; bb += (b[k] - mb) ** 2; } return ab / Math.sqrt(aa * bb); };
  const height = Array.from({ length: V }, (_, v) => P[3 * v + 2]), axis = Array.from({ length: V }, (_, v) => Math.hypot(P[3 * v], P[3 * v + 1]));
  const share = er / (eg + er), cz = corr(psi, height), ca = corr(mag, axis);
  context.diagnostic(`flow_split on the cap: rotational share of the energy ${share}, corr(stream, height) ${cz}, corr(|P|, distance from the axis) ${ca}`);
  assert.ok(share > 0.95, `rotational share ${share}`);
  assert.ok(Math.abs(cz) > 0.95, `corr(stream, height) ${cz}`);
  assert.ok(ca > 0.95, `corr(|P|, distance from the axis) ${ca}`);
  // refused: half of the carried current's inputs
  assert.match(s.phase_current(spectrum, spline).result, /^refused: .*triangulation/);
});

test('fit_sphere: the sphere points lie on, answered in the note (nothing made); too few points and an unknown cost refused', { skip }, async () => {
  const { nxr } = await load();
  const s = new nxr.Session();
  const frame = { name: 'head', unit: 'm' }, centre = [0.004, -0.012, 0.041], radius = 0.093;
  const positions = new Float64Array(30 * 3);
  for (let i = 0; i < 30; ++i) {   // a cap of points (the upper part of the sphere only, as a helmet's), off the origin
    const z = 0.1 + 0.9 * (i + 0.5) / 30, r = Math.sqrt(1 - z * z), phi = i * 2.399963229728653;
    positions.set([centre[0] + radius * r * Math.cos(phi), centre[1] + radius * r * Math.sin(phi), centre[2] + radius * z], 3 * i);
  }
  const cap = nxr.Manifold.points(nxr.array(positions, [30, 3]), 'cap', frame);
  s.put_made(cap);
  const answer = (args) => s.apply(s.propose('fit_sphere', args));
  for (const cost of ['geometric', 'algebraic']) {
    const done = answer({ points: cap.id, cost });
    assert.equal(done.result, 'applied');
    assert.deepEqual(Object.keys(done.arguments.made ?? {}), []);
    const sphere = JSON.parse(String(done.note));
    assert.equal(sphere.cost, cost);
    assert.ok(Math.abs(sphere.radius - radius) < 1e-9 * radius, `${cost}: radius ${sphere.radius}`);
    for (let a = 0; a < 3; ++a) assert.ok(Math.abs(sphere.centre[a] - centre[a]) < 1e-9 * radius, `${cost}: centre ${sphere.centre}`);
  }
  const three = nxr.Manifold.points(nxr.array(positions.slice(0, 9), [3, 3]), 'three', frame);
  s.put_made(three);
  assert.match(answer({ points: three.id }).result, /^refused: .*at least 4/);
  assert.match(answer({ points: cap.id, cost: 'least' }).result, /^refused: .*geometric/);
});

test('the lines of a field on a tetrahedral mesh: the magnetic field of a centred dipole closes round its axis; outside the mesh a read is NaN', { skip }, async () => {
  const { nxr } = await load();
  const s = new nxr.Session();
  const sphere = s.parametric({ icosahedral: { subdivisions: 4 } }, ['30*x', '30*y', '30*z'], null, 'ball');
  const spacing = 3, n = 25, origin = -36.37;   // a lattice a little wider than the ball, its points off the ball's centre
  const lattice = nxr.Manifold.volume([n, n, n], { voxel_to_mm: [spacing, 0, 0, origin, 0, spacing, 0, origin, 0, 0, spacing, origin, 0, 0, 0, 1], name: 'lattice' });
  s.put_made(lattice);
  const cut = s.run('lattice_tetrahedra', { volume: lattice.id, surfaces: [sphere.arguments.made.surface], snap: 0.2, outside: 'drop' }).arguments.made;
  assert.ok(cut.mesh);
  const sigma = s.run('expand_labelling', { labelling: cut.tissue, values: [0.33], unit: 'S/m' }).arguments.made;
  const moment = 10e-9;
  const solved = s.run('volume_conduction', { manifold: cut.mesh, conductivity: sigma.values, dipole_position: [0, 0, 0], dipole_moment: [0, 0, moment], tolerance: 1e-9, max_iterations: 5000 });
  assert.equal(solved.result, 'applied');
  const made = solved.arguments.made;
  const seeds = s.run('volume_seeds', { kind: 'moment_circles', dipole_position: [0, 0, 0], dipole_moment: [0, 0, moment], radii: [8, 15], heights: [3] });
  assert.equal(seeds.result, 'applied');
  const lines = s.run('volume_streamlines', { kind: 'magnetic', current: made.volume_current, seeds: seeds.arguments.made.seeds, step: 1.5, max_length: 150, permeability: 1.2566370614359173e-6,
                                              dipole_position: [0, 0, 0], dipole_moment: [0, 0, moment] });
  assert.equal(lines.result, 'applied');
  const values = (id) => { const a = s.object(id).array('values'); return Array.from(a.data ?? a); };
  const closed = values(lines.arguments.made.closed);
  assert.deepEqual(closed, [1, 1]);
  const outside = nxr.Manifold.points(nxr.array(Float64Array.from([0, 0, 5, 0, 0, 90]), [2, 3]), 'read');
  s.put_made(outside);
  const read = s.run('volume_read_points', { field: made.potential, points: outside.id });
  assert.equal(read.result, 'applied');
  const inside = values(read.arguments.made.inside);
  assert.deepEqual(inside, [1, 0]);
  assert.ok(Number.isNaN(values(read.arguments.made.values)[1]));
});
