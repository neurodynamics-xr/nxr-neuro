// THE BROWSER MODULE (web.mjs: the session and classes, no disk), run in Node as a page would run it: it loads without Node's file system, makes objects from
// their properties, is a standalone sequencer that refuses a store with its reason, and follows a kernel's copy (the Node module) as a copy that reads no
// dataset, over a MessageChannel, reaching the kernel's state.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { skip, load, loadWeb } from './helpers.mjs';

const settle = async () => { for (let i = 0; i < 30; ++i) await new Promise((r) => setImmediate(r)); };
const shared = (s) => { const { origin, ...rest } = s.state; return rest; };

test('the browser module alone: made objects, a standalone sequencer, a store refused with its reason', { skip }, async () => {
  const { nxr } = await loadWeb();
  assert.equal(typeof nxr.version, 'string');
  assert.equal(nxr.run, undefined);                         // no commands in the browser module
  const s = new nxr.Session();
  new nxr.Replica(s, 'sequencer');                          // standalone: it orders its own operations
  const line = s.put_made(nxr.Manifold.line(64, 0.01, 's', 0, 'time'));
  s.set_address(line);
  const front = s.make_selection(line, [3, 1, 2], 'front');
  assert.equal(front.result, 'applied');
  assert.deepEqual(Array.from(s.value(front.arguments.id)), [1, 2, 3]);
  const back = s.make_selection(line, [2, 9], 'back');
  const u = s.combine('union', front.arguments.id, back.arguments.id);
  assert.deepEqual(Array.from(s.value(u.arguments.id)), [1, 2, 3, 9]);
  s.undo();
  assert.equal(s.state.selections.length, 2);
  // an undo's own gesture: an operation carrying it joins the present, the redo kept; the history's limit drops the oldest step
  assert.equal(s.history_limit, 200);
  const steps = s.state.steps;
  s.redo(); s.undo('after-undo');
  assert.equal(s.run('select', { id: front.arguments.id }, 'after-undo').result, 'applied');
  assert.equal(s.state.redo, 1); assert.equal(s.state.steps, steps);
  s.redo(); s.undo();
  s.history_limit = 1;
  assert.equal(s.history_limit, 1); assert.equal(s.state.undo, 1);
  s.make_selection(line, [5], 'one more');
  assert.equal(s.state.undo, 1); assert.equal(s.state.steps, steps + 1);
  s.history_limit = 200;
  // a selection made and combined under one gesture: one undo step
  const d0 = s.state.undo, g1 = s.make_selection(line, [7], 'g', 'one-gesture'), g2 = s.combine('union', g1.arguments.id, front.arguments.id, 'g+', 'one-gesture');
  assert.equal(g2.result, 'applied'); assert.equal(s.state.undo, d0 + 1);
  assert.match(s.store(front.arguments.id, 'front').result, /^refused/);
  assert.throws(() => nxr.open_dataset('/nowhere'));      // no disk
});

test('the browser module follows the Node module as a copy that reads no dataset', { skip }, async () => {
  const kernelSide = (await load()).nxr, page = (await loadWeb()).nxr;
  const dir = mkdtempSync(join(process.env.NXR_TEST_TMP ?? tmpdir(), 'nxr-web-'));
  try {
    const ds = join(dir, 'demo');
    const P = Float64Array.from([1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1]);
    const F = Int32Array.from([0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5]);
    await kernelSide.create.dataset({ dataset: ds });
    await kernelSide.create.subject({ dataset: ds, name: 'S1' });
    await kernelSide.add.surface({ dataset: ds, subject: 'S1', name: 'helmet', vertices: kernelSide.array(P, [6, 3]), faces: kernelSide.array(F, [8, 3]) });
    const kernel = new kernelSide.Session(), stage = new page.Session();
    const orders = new kernelSide.Replica(kernel, 'sequencer'), follows = new page.Replica(stage, 'follower', { datasets: false });
    const channel = new MessageChannel();
    orders.connect(kernelSide.message_port(channel.port1));
    follows.connect(page.message_port(channel.port2));
    await settle();
    kernel.open_subject(ds, 'S1');
    const helmet = kernelSide.open_dataset(ds).subject('S1').manifold('helmet').id;
    kernel.set_address(helmet);
    await settle();
    const front = stage.make_selection(helmet, [4, 2], 'front');
    assert.equal(front.result, 'proposed');
    await settle();
    stage.undo();
    await settle();
    assert.equal(follows.diverged, '');
    assert.deepEqual(shared(stage), shared(kernel));
    channel.port1.close();
  } finally { rmSync(dir, { recursive: true, force: true }); }
});
