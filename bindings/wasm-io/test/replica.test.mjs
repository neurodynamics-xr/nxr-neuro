// THE REPLICA PROTOCOL in WebAssembly (js/core.mjs over nxr/session/replica.h): two module instances (a kernel's copy and a Stage's, as a window and a
// worker are) kept identical over a MessageChannel's ports (buffers transferred), on synthetic data: made selections with their arrays, a refusal, a store,
// one undo step a gesture, the Stage dropping off and rejoining mid-session (its proposal made meanwhile applied once), a third copy joining late, and a
// field's grid cells read through the sequencer (the bytes of a direct read). The native copies' sequence is test_replica (C++).
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { skip, load } from './helpers.mjs';

const scratch = () => mkdtempSync(join(process.env.NXR_TEST_TMP ?? tmpdir(), 'nxr-replica-'));
/** the messages bounce a few times (hello, state, read, array): let every port deliver */
const settle = async () => { for (let i = 0; i < 30; ++i) await new Promise((r) => setImmediate(r)); };
const shared = (s) => { const { origin, ...rest } = s.state; return rest; };
const results = (s) => s.log.map(({ sequence, name, origin, result }) => ({ sequence, name, origin, result }));

// an octahedron subdivided twice onto the sphere (66 vertices)
function sphere() {
  const p = [1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1];
  let f = [0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5];
  for (let s = 0; s < 2; ++s) {
    const mid = new Map();
    const m = (a, b) => {
      const key = `${Math.min(a, b)},${Math.max(a, b)}`;
      if (mid.has(key)) return mid.get(key);
      const x = [0, 1, 2].map((k) => p[3 * a + k] + p[3 * b + k]);
      const l = Math.hypot(...x);
      p.push(...x.map((v) => v / l));
      mid.set(key, p.length / 3 - 1);
      return p.length / 3 - 1;
    };
    const g = [];
    for (let i = 0; i < f.length; i += 3) {
      const [a, b, c] = [f[i], f[i + 1], f[i + 2]], ab = m(a, b), bc = m(b, c), ca = m(c, a);
      g.push(a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca);
    }
    f = g;
  }
  return [Float64Array.from(p), Int32Array.from(f)];
}

test('copies in two modules over MessagePorts reach one state; grid cells read through the sequencer', { skip }, async () => {
  const kernelSide = (await load()).nxr, stageSide = (await load()).nxr;   // two module instances
  const dir = scratch();
  try {
    const ds = join(dir, 'demo');
    const [P, F] = sphere();
    const V = P.length / 3;
    const values = Float64Array.from({ length: 2 * V }, (_, k) => 0.5 * k - 3);
    await kernelSide.create.dataset({ dataset: ds });
    await kernelSide.create.subject({ dataset: ds, name: 'S1' });
    await kernelSide.add.surface({ dataset: ds, subject: 'S1', name: 'helmet', vertices: kernelSide.array(P, [V, 3]), faces: kernelSide.array(F, [F.length / 3, 3]) });
    await kernelSide.add.field({ dataset: ds, subject: 'S1', name: 'pair', manifold: 'helmet', value_type: 'vector2', values: kernelSide.array(values, [V, 2]) });
    const S1 = stageSide.open_dataset(ds).subject('S1');
    const helmet = S1.manifold('helmet').id, pair = S1.field('pair');

    const kernel = new kernelSide.Session(), stage = new stageSide.Session();
    const orders = new kernelSide.Replica(kernel, 'sequencer'), follows = new stageSide.Replica(stage, 'follower');
    let channel = new MessageChannel();
    orders.connect(kernelSide.message_port(channel.port1));
    follows.connect(stageSide.message_port(channel.port2));
    await settle();

    kernel.open_subject(ds, 'S1');
    await settle();
    assert.equal(stage.state.subjects.length, 1);
    const front = stage.make_selection(helmet, [5, 1, 2, 1, 9], 'front');
    assert.equal(front.result, 'proposed');
    const back = kernel.make_selection(helmet, [2, 3, 40], 'back');
    await settle();
    const fid = front.arguments.id, bid = back.arguments.id;
    assert.deepEqual(Array.from(stage.value(fid)), [1, 2, 5, 9]);
    assert.deepEqual(Array.from(stage.value(bid)), Array.from(kernel.value(bid)));
    stage.combine('union', fid, bid);
    stage.select('no such selection');                       // refused by the sequencer: numbered and logged alike
    stage.store(fid, 'front');                               // written once, by the sequencer; adopted by the Stage
    const layer = stage.add_display_layer('grid', { manifold: helmet, level: 1 }).arguments.id;
    await settle();
    for (const o of [0.8, 0.4]) stage.update_display_layer(layer, { opacity: o }, 'drag-1');
    await settle();
    kernel.undo();                                           // the drag is one undo step
    await settle();
    assert.equal(stage.state.display_layers.at(-1).opacity, 1);
    assert.ok(kernel.object(fid).stored && stage.object(fid).stored);
    assert.match(kernel.log.find((op) => op.name === 'select').result, /^refused:/);
    assert.deepEqual(shared(stage), shared(kernel));
    assert.deepEqual(results(stage), results(kernel));

    // the Stage drops off; its proposal waits; the kernel goes on; it rejoins on a new channel
    channel.port1.close();
    await settle();
    assert.equal(follows.connected, false);
    assert.equal(stage.seek(0.25).result, 'proposed');
    kernel.set_rate(2);
    channel = new MessageChannel();
    orders.connect(kernelSide.message_port(channel.port1));
    follows.connect(stageSide.message_port(channel.port2));
    await settle();
    assert.equal(kernel.state.clock.time, 0.25);
    assert.deepEqual(shared(stage), shared(kernel));
    assert.deepEqual(results(stage), results(kernel));

    // a third copy joins late: every operation it missed, the made selections' elements asked for
    const third = new stageSide.Session();
    const joins = new stageSide.Replica(third, 'follower');
    const late = new MessageChannel();
    orders.connect(kernelSide.message_port(late.port1));
    joins.connect(stageSide.message_port(late.port2));
    await settle();
    assert.deepEqual(shared(third), shared(kernel));
    assert.deepEqual(Array.from(third.value(bid)), Array.from(kernel.value(bid)));

    // a field's values at grid cells: the bytes a direct read gathers in the grid's order
    const g = stage.grid(helmet).space;
    const level = g.levels[1];
    const reply = await follows.read_cells(pair, level, 0, [[0, 0], [1, 0]]);
    const all = pair.array('values');
    const want = [];
    for (const c of [0, 1]) {
      const [b, e] = g.range(level, c);
      for (let p = b; p < e; ++p) { const v = g.order.order[p]; want.push(all[2 * v], all[2 * v + 1]); }
    }
    assert.equal(reply.structured.dtype, 'float64');
    assert.ok(want.length > 0);
    assert.deepEqual(Array.from(reply.array), want);
    await assert.rejects(follows.read_cells('no such field', level, 0, [[0, 0]]), /grid cells are read of a field/);

    // the in-process loopback: the same protocol without a port
    const solo = new stageSide.Session(), copy = new stageSide.Session();
    const link = stageSide.loopback();
    const soloOrders = new stageSide.Replica(solo, 'sequencer');
    soloOrders.connect(link.a);
    const r = new stageSide.Replica(copy, 'follower');
    r.connect(link.b);
    solo.seek(1.5);
    link.pump();
    assert.equal(copy.state.clock.time, 1.5);
    assert.equal(follows.diverged, '');
    assert.equal(joins.diverged, '');
    channel.port1.close(); late.port1.close();
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('a copy that reads no dataset: the rows of what comes into play, made objects stored alike, grid cells read through the sequencer', { skip }, async () => {
  const kernelSide = (await load()).nxr, farSide = (await load()).nxr;
  const dir = scratch();
  try {
    const ds = join(dir, 'demo');
    const [P, F] = sphere();
    const V = P.length / 3;
    await kernelSide.create.dataset({ dataset: ds });
    await kernelSide.create.subject({ dataset: ds, name: 'S1' });
    await kernelSide.add.surface({ dataset: ds, subject: 'S1', name: 'helmet', vertices: kernelSide.array(P, [V, 3]), faces: kernelSide.array(F, [F.length / 3, 3]) });
    await kernelSide.add.field({ dataset: ds, subject: 'S1', name: 'pair', manifold: 'helmet', value_type: 'vector2',
      values: kernelSide.array(Float64Array.from({ length: 2 * V }, (_, k) => k), [V, 2]) });

    const kernel = new kernelSide.Session(), far = new farSide.Session();
    const orders = new kernelSide.Replica(kernel, 'sequencer'), remote = new farSide.Replica(far, 'follower', { datasets: false });
    const channel = new MessageChannel();
    orders.connect(kernelSide.message_port(channel.port1));
    remote.connect(farSide.message_port(channel.port2));
    await settle();
    kernel.open_subject(ds, 'S1');
    const S1 = kernelSide.open_dataset(ds).subject('S1');
    const helmet = kernel.object(S1.manifold('helmet').id), pair = S1.field('pair');
    kernel.set_address(helmet, 3);                              // gridded on the far copy from the arrays it asks for
    await settle();
    const front = far.make_selection(helmet.id, [4, 2, 9], 'front');
    await settle();
    far.store(front.arguments.id);
    const line = kernelSide.Manifold.line(8, 0.5, 's', 0, 'made line');
    const onProduct = kernelSide.Field.made(kernelSide.product(helmet, line), Float64Array.from({ length: 8 * V }, (_, k) => k / 8), 'made on product');
    assert.equal(kernel.store(onProduct).result, 'applied');
    kernel.add_display_layer('field', { object: pair.id });  // into play: its rows come
    await settle();
    assert.equal(remote.diverged, '');
    assert.deepEqual(shared(far), shared(kernel));
    assert.ok(far.object(onProduct.id).stored && far.object(front.arguments.id).stored);
    const level = kernel.grid(helmet).space.levels[1];
    const reply = await remote.read_cells(pair.id, level, 0, [[0, 0]]);
    assert.equal(reply.structured.dtype, 'float64');

    // the far copy's own made objects (a page's surface, a layer's field on it) travel with the proposal that names them: the sequencer adopts them
    // under their ids, then stores the surface; the far copy adopts the store
    const surface = far.put_made(farSide.Manifold.surface(farSide.array(P.map((x) => 2 * x), [V, 3]), farSide.array(F, [F.length / 3, 3]), 'page surface', null, { name: 'scs', unit: 'mm' }));
    const shown = far.put_made(farSide.Field.made(surface, Float32Array.from({ length: V }, (_, k) => k / V), 'page layer'));
    assert.equal(far.add_display_layer('field', { object: shown }).result, 'proposed');
    await settle();
    const adopted = kernel.object(shown.id);
    assert.ok(adopted && !adopted.stored);
    assert.deepEqual(Array.from(adopted.array('values')), Array.from(shown.array('values')));
    assert.equal(kernel.store(surface.id).result, 'applied');
    await settle();
    assert.equal(kernelSide.open_dataset(ds).subject('S1').manifold(surface.id).array('positions').shape[0], V);
    assert.ok(far.object(surface.id).stored);
    assert.equal(remote.diverged, '');
    assert.deepEqual(shared(far), shared(kernel));
    channel.port1.close();
  } finally { rmSync(dir, { recursive: true, force: true }); }
});
