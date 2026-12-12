// nxr-neuro in WebAssembly, THE BROWSER FACE: the core's session and classes (core.mjs, the same API as the Node face's) in a module that runs in a page, a
// worker or Node, with NO DISK: a copy that reads no dataset. Its manifolds, fields and selections are made from their properties or come from a
// sequencer (a follower `new nxr.Replica(session, 'follower', { datasets: false })`: the rows of what comes into play in the echoes, arrays on request);
// a session on its own is a standalone sequencer that orders its operations and stores nothing (a store is refused: storage in a browser is not built,
// storage.mjs says what it needs). The commands of the command line, the pipelines and the geometry compute are the Node face's (index.mjs) only.
//
//   import { nxrSession } from '@nxr/neuro/web'
//   const nxr = await nxrSession()                          // in a worker, or the page; `options.locateFile` when the .wasm is served from elsewhere
//   const s = new nxr.Session(); const line = nxr.Manifold.line(64, 0.01, 's', 0, 'time'); s.set_address(line, 2); s.undo()
import createNxrSession from './nxr_session.mjs';
import { coreApi } from './core.mjs';
import { NxrError } from './errors.mjs';

export { NxrError };

/** the core's session and classes in one module instance (one heap): load it once */
export async function nxrSession(options = {}) {
  const M = await createNxrSession(options);
  return { ...coreApi(M, NxrError), module: M, version: M.nxrVersion() };
}
