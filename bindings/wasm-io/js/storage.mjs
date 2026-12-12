// WHERE THE CORE'S io WRITES, behind one interface: a `Storage` gives the module a folder path that io reads and writes as it does on disk (a dataset is a path).
//
//   interface Storage { kind: string; root: string; close(): Promise<void> }
//
// Node (this build: -sNODERAWFS=1): the module's files ARE the real disk, so a Storage is a folder of it (`nodeStorage(folder)`).
// A browser (a standalone Studio that stores; a folder the user grants): `grantedStorage(directoryHandle)` will mount a FileSystemDirectoryHandle (File System
// Access: showDirectoryPicker) or the origin-private file system (navigator.storage.getDirectory()) at `root` inside the module. NOT BUILT YET; what it needs:
//   1. a browser link of the module: -sENVIRONMENT=web,worker without NODERAWFS, with WASMFS and its OPFS backend (wasmfs_create_opfs_backend), which reads
//      and writes synchronously only in a worker (OPFS's sync access handles) and so needs the module in a worker (pthreads or JSPI for the backend's proxying);
//   2. a granted folder (File System Access) has no synchronous handles outside OPFS: either copy it into OPFS and back, or a WASMFS backend over the
//      asynchronous handles through JSPI;
//   3. io's SQLite on that file system: its journal and locking (one writer: the copy that orders the operations, so a single-process lock suffices).
import { NxrError } from './errors.mjs';

/** a folder of the disk (Node): what io writes there is on the disk */
export function nodeStorage(folder) {
  return { kind: 'node', root: String(folder), async close() {} };
}

/** a folder the user grants in a browser: not built yet (see above) */
export async function grantedStorage(_directoryHandle) {
  throw new NxrError('storage in a browser is not built yet: this module is Node-only (NODERAWFS); see storage.mjs for what it needs', 'unsupported');
}
