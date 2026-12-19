// nxr-neuro in WebAssembly, THE BROWSER FACE: the core's session and classes (core.mjs, the same API as the Node face's) in a module that runs in a page, a
// worker or Node. Its manifolds, fields and selections are made from their properties or come from a sequencer (a follower `new nxr.Replica(session,
// 'follower', { datasets: false })`: the rows of what comes into play in the echoes, arrays on request). The commands of the command line, the pipelines and
// the geometry compute are the Node face's (index.mjs) only.
//
// STORING TO A FOLDER (Chromium: File System Access, showDirectoryPicker; the module needs JSPI, Chrome 137+): `grant(handle)` mounts a folder the user granted
// (or the origin-private file system, navigator.storage.getDirectory()) at /granted/<n>; io reads and writes it as a disk (the dataset's catalogue, the
// subjects' SQLite databases and shards, the writer lock). The calls that reach it are the `_io` ones, each a Promise: create_dataset, create_subject,
// open_handle, Session.open_subject_io / store_io / apply_io, open_dataset_io, Dataset.subject_io, Subject.<class>_io, Node.array_io.
// A grant to write takes the Web Lock `nxr-writer:<folder name>` for as long as it is held: one page of this origin writes a folder at a time (a second
// grant is read only, and says why); with it held, a `.writer.lock` another page left behind (its host `browser:...`) is removed. Native writers never take
// a browser's lock (its host matches no machine).
//
//   const nxr = await nxrSession()
//   const g = await nxr.grant(await showDirectoryPicker({ mode: 'readwrite' }))     // { root, mode, release }
//   await nxr.create_dataset(g.root); await nxr.create_subject(g.root, 'S1')
//   const s = new nxr.Session(); await s.open_subject_io(g.root, 'S1'); await s.store_io(nxr.Field.made(manifold, values, 'phase'))
import createNxrSession from './nxr_session.mjs';
import { coreApi } from './core.mjs';
import { NxrError } from './errors.mjs';
import { httpFolder } from './http.mjs';

export { httpFolder };

export { NxrError };

/** the core's session and classes in one module instance (one heap): load it once. The granted folders (`grant`, the `_io` calls) are core.mjs's. */
export async function nxrSession(options = {}) {
  const M = await createNxrSession(options);
  const api = coreApi(M, NxrError);
  /** mount a Zarr v3 tree served over HTTP (static files with Range support) read only, as a granted folder is (js/http.mjs): { root, mode: 'read', reason, release } */
  const grant_http = (url, httpOptions = {}) => api.grant(httpFolder(url, httpOptions), { mode: 'read' });
  return { ...api, grant_http, module: M, version: M.nxrVersion() };
}
export { cannotWrite } from './core.mjs';
