// THE BROWSER MODULE STORES TO A GRANTED FOLDER (test/folder.mjs: an in-memory folder with File System Access's interface): the scenario of
// test/store_scenario.mjs, read back by a second module instance; a second grant of the same folder is read only while the first holds it.
import test from 'node:test';
import assert from 'node:assert/strict';
import { skip, loadWeb } from './helpers.mjs';
import { MemoryFolder } from './folder.mjs';
import { store, read, FRAME } from './store_scenario.mjs';

const check = (ok, what) => assert.ok(ok, what);

test('a standalone sequencer stores to a granted folder; another module instance reads the same values', { skip }, async () => {
  const folder = new MemoryFolder('demo');
  const writer = (await loadWeb()).nxr;
  const g = await writer.grant(folder);
  assert.equal(g.mode, 'write');
  const ids = await store(writer, g.root, check);
  assert.ok(folder.children.has('S1.nxr.zarr') || [...folder.children.keys()].some((k) => k.startsWith('S1')), `the subject's package is a folder of the granted one: ${[...folder.children.keys()]}`);
  const second = await (await loadWeb()).nxr.grant(folder);
  assert.equal(second.mode, 'read');
  assert.match(second.reason, /another page of this site is writing/);
  await g.release();
  const reader = (await loadWeb()).nxr;
  await read(reader, (await reader.grant(folder, { mode: 'read' })).root, ids, check);
});

test('a selection made on a made manifold is stored in the subject its manifold was stored in', { skip }, async () => {
  const { nxr } = await loadWeb();
  const { P, F, FRAME } = await import('./store_scenario.mjs');
  const s = new nxr.Session(); new nxr.Replica(s, 'sequencer');
  const m = s.put_made(nxr.Manifold.surface(nxr.array(P, [6, 3]), nxr.array(F, [8, 3]), 'stage', null, FRAME));
  const sel = s.make_selection(m, [1, 2], 'mask').arguments.id;
  const g = await nxr.grant(new MemoryFolder('d'));
  await nxr.create_dataset(g.root); await nxr.create_subject(g.root, 'S1');
  assert.equal((await s.open_subject_io(g.root, 'S1')).result, 'applied');
  assert.equal((await s.store_io(m.id)).result, 'applied');
  assert.equal((await s.store_io(sel)).result, 'applied');
  await g.release();
});

test('a sequencer on a granted folder serves a copy that reads no dataset over a MessageChannel (a worker and its page)', { skip }, async () => {
  const { P, F, FRAME } = await import('./store_scenario.mjs');
  const worker = (await loadWeb()).nxr, page = (await loadWeb()).nxr;
  const g = await worker.grant(new MemoryFolder('d'));
  await worker.create_dataset(g.root); await worker.create_subject(g.root, 'S1');
  const s = new worker.Session(); const orders = new worker.Replica(s, 'sequencer');
  assert.equal((await s.open_subject_io(g.root, 'S1')).result, 'applied');
  const m = worker.Manifold.surface(worker.array(P, [6, 3]), worker.array(F, [8, 3]), 'stage', null, FRAME);
  assert.equal((await s.store_io(m)).result, 'applied');
  assert.equal((await s.run_io('add_display_layer', { shows: { kind: 'surface', manifold: m.id } })).result, 'applied');
  const S1 = (await (await worker.open_dataset_io(g.root)).subjects_io()).find((x) => x.name === 'S1');   // the listings, read from the folder
  assert.deepEqual((await S1.manifolds_io()).map((x) => x.id), [m.id]);
  assert.deepEqual(await S1.operators_io(), []);
  assert.equal((await (await S1.manifold_io(m.id)).relations_io()).subject.id, S1.id);   // a relation read from the folder
  const channel = new MessageChannel();
  orders.connect(worker.message_port(channel.port1));
  const copy = new page.Session(), follows = new page.Replica(copy, 'follower', { datasets: false });
  follows.connect(page.message_port(channel.port2));
  for (let i = 0; i < 60; ++i) await new Promise((r) => setImmediate(r));
  assert.equal(copy.state.display_layers.length, 1);
  assert.equal(copy.object(m.id).n_vertices, 6);                       // the row came with the state: attributes, no array read
  const read = await follows.read(m.id, 'positions');                  // answered by the sequencer from the folder (its asynchronous receive)
  assert.deepEqual(Array.from(read.array), Array.from(P));
  assert.equal(follows.diverged, '');
  channel.port1.close(); channel.port2.close();
  await g.release();
});

test('what a sequencer stores is listed by a dataset opened afresh on the same folder', { skip }, async () => {
  const { P, F, FRAME } = await import('./store_scenario.mjs');
  const nxr = (await loadWeb()).nxr;
  const folder = new MemoryFolder('d');
  const g = await nxr.grant(folder);
  await nxr.create_dataset(g.root); await nxr.create_subject(g.root, 'S1');
  const s = new nxr.Session(); new nxr.Replica(s, 'sequencer');
  assert.equal((await s.open_subject_io(g.root, 'S1')).result, 'applied');
  const m = nxr.Manifold.surface(nxr.array(P, [6, 3]), nxr.array(F, [8, 3]), 'stage', null, FRAME);
  assert.equal((await s.store_io(m)).result, 'applied');
  const f = nxr.Field.made(m, Float64Array.from([1, 2, 3, 4, 5, 6]), 'ramp');
  assert.equal((await s.store_io(f)).result, 'applied');
  const listed = async (module, root) => {
    const subject = (await (await module.open_dataset_io(root)).subjects_io()).find((x) => x.name === 'S1');
    return { manifolds: (await subject.manifolds_io()).map((x) => x.name), fields: (await subject.fields_io()).map((x) => x.name) };
  };
  assert.deepEqual(await listed(nxr, g.root), { manifolds: ['stage'], fields: ['ramp'] });   // the same module, a fresh open
  await g.release();
  const reader = (await loadWeb()).nxr;                                                      // another module instance on the same folder
  assert.deepEqual(await listed(reader, (await reader.grant(folder, { mode: 'read' })).root), { manifolds: ['stage'], fields: ['ramp'] });
});
