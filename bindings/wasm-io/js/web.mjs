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

export { NxrError };

/** why this browser cannot write a folder (null: it can): writing needs File System Access (Chromium) */
export function cannotWrite() {
  if (typeof globalThis.showDirectoryPicker !== 'function') return 'writing to a folder needs a Chromium browser (Chrome or Edge 137+): this browser has no File System Access, so it reads only';
  if (!globalThis.navigator?.locks) return 'writing to a folder needs the Web Locks API, which this browser lacks';
  return null;
}

/** the core's session and classes in one module instance (one heap): load it once */
export async function nxrSession(options = {}) {
  const M = await createNxrSession(options);
  const api = coreApi(M, NxrError);
  const later = api._queue;
  globalThis.__nxrPageToken ??= Math.random().toString(36).slice(2, 10);   // this page's lock host: browser:<token> (io/src/writer_lock.cpp)
  let next = 1;

  /** mount a granted folder (a FileSystemDirectoryHandle) at /granted/<n>: {root, mode, reason, release()}; `mode` 'write' takes the folder's Web Lock
   *  (held: the grant is 'read', `reason` says why) */
  async function grant(handle, { mode = 'write' } = {}) {
    if (typeof handle?.getDirectoryHandle !== 'function') throw new NxrError('grant: a folder handle (FileSystemDirectoryHandle)', 'invalid_argument');
    const name = String(next++);
    (M.nxrGranted ??= new Map()).set(name, handle);
    const root = `${await later(() => M.mount_granted())}/${name}`;
    let release = async () => {}, reason = null;
    if (mode === 'write') {
      reason = handle.queryPermission && (await handle.queryPermission({ mode: 'readwrite' })) !== 'granted' ? 'write access to the folder was not granted' : null;
      const unlock = reason ? null : await new Promise((resolve) => {
        navigator.locks.request(`nxr-writer:${handle.name}`, { ifAvailable: true }, (lock) => (lock ? new Promise((done) => resolve(done)) : resolve(null)));
      });
      if (!reason && !unlock) reason = `another page of this site is writing ${handle.name}`;
      if (unlock) {
        release = async () => unlock();
        try {   // a lock another page left (its page is gone: no live page of the origin holds the Web Lock now)
          const left = JSON.parse(await (await (await handle.getFileHandle('.writer.lock')).getFile()).text());
          if (String(left.host).startsWith('browser:') && left.host !== `browser:${globalThis.__nxrPageToken}`) await handle.removeEntry('.writer.lock');
        } catch { /* none, or not a browser's: io decides */ }
      }
      if (reason) mode = 'read';
    }
    return { root, mode, reason, release };
  }

  return {
    ...api, module: M, version: M.nxrVersion(), grant, cannotWrite,
    /** a dataset (a catalogue of subject packages) at `folder` in a granted folder */
    create_dataset: (folder) => later(async () => JSON.parse(await M.create_dataset_io(String(folder)))),
    create_subject: (folder, name) => later(async () => JSON.parse(await M.create_subject_io(String(folder), String(name)))),
    /** a dataset opened once: 'write' takes its writer lock until `close()`; `be_sequencer(handle)` stores through it */
    open_handle: async (folder, mode = 'write') => {
      const id = await later(() => M.open_handle_io(String(folder), mode));
      return { _number: () => id, close: () => later(() => M.close_handle_io(id)) };
    },
  };
}
