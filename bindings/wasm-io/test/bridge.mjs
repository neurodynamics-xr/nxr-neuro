// A FOLLOWER COPY IN WEBASSEMBLY over a pipe, for the native-sequencer test (bindings/python/tests/test_replica.py): one JSON line a message on stdin and
// stdout. A protocol message is {structured, buffers (base64)}; a control line drives the copy: call (one of its Session's methods), sync (answered once
// everything before it is taken), report (its shared state, log and agreement), cells (a field's grid cells read through the sequencer), exit.
//   NXR_WASM_PACKAGE=<the built package> node bindings/wasm-io/test/bridge.mjs
import { createInterface } from 'node:readline';
import { load } from './helpers.mjs';

const { nxr } = await load();
const stage = new nxr.Session();
const follows = new nxr.Replica(stage, 'follower');
const out = (o) => process.stdout.write(JSON.stringify(o) + '\n');
const base64 = (u) => Buffer.from(u.buffer, u.byteOffset, u.byteLength).toString('base64');
const transport = nxr.transport((structured, buffers) => out({ structured, buffers: buffers.map(base64) }));
follows.connect(transport);

for await (const line of createInterface({ input: process.stdin })) {
  const m = JSON.parse(line);
  if (m.structured) { transport.receive(m.structured, m.buffers.map((s) => new Uint8Array(Buffer.from(s, 'base64')))); continue; }
  if (m.control === 'call') stage[m.method](...m.args);
  else if (m.control === 'sync') out({ control: 'synced', n: m.n });
  else if (m.control === 'report') {
    const { origin, ...state } = stage.state;
    out({ control: 'report', state, log: stage.log.map(({ sequence, name, origin: o, result }) => ({ sequence, name, origin: o, result })), diverged: follows.diverged });
  } else if (m.control === 'cells') {
    follows.read_cells(m.field, m.space_level, m.time_level, m.cells).then((r) => out({ control: 'cells', bytes: base64(r.buffers[0]) }),
      (e) => out({ control: 'cells', error: e.message }));
  } else if (m.control === 'exit') process.exit(0);
}
