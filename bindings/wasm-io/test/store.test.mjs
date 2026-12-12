// THE BROWSER MODULE STORES TO A GRANTED FOLDER (test/folder.mjs: an in-memory folder with File System Access's interface): the scenario of
// test/store_scenario.mjs, read back by a second module instance; a second grant of the same folder is read only while the first holds it.
import test from 'node:test';
import assert from 'node:assert/strict';
import { skip, loadWeb } from './helpers.mjs';
import { MemoryFolder } from './folder.mjs';
import { store, read } from './store_scenario.mjs';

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
  const { P, F } = await import('./store_scenario.mjs');
  const s = new nxr.Session(); new nxr.Replica(s, 'sequencer');
  const m = s.put_made(nxr.Manifold.surface(nxr.array(P, [6, 3]), nxr.array(F, [8, 3]), 'stage'));
  const sel = s.make_selection(m, [1, 2], 'mask').arguments.id;
  const g = await nxr.grant(new MemoryFolder('d'));
  await nxr.create_dataset(g.root); await nxr.create_subject(g.root, 'S1');
  assert.equal((await s.open_subject_io(g.root, 'S1')).result, 'applied');
  assert.equal((await s.store_io(m.id)).result, 'applied');
  assert.equal((await s.store_io(sel)).result, 'applied');
  await g.release();
});
