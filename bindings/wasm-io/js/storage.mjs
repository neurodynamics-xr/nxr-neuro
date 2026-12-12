// WHERE THE CORE'S io WRITES, behind one interface: a `Storage` gives the module a folder path that io reads and writes as it does on disk (a dataset is a path).
//
//   interface Storage { kind: string; root: string; close(): Promise<void> }
//
// Node (this build: -sNODERAWFS=1): the module's files ARE the real disk, so a Storage is a folder of it (`nodeStorage(folder)`).
// A browser: the browser module (`@nxr/neuro/web`) mounts a folder the user grants (File System Access) or the origin-private file system with `grant(handle)`
// (js/web.mjs, js/granted.lib.js: WASMFS's OPFS backend under JSPI); this Node module has no browser file layer.
import { NxrError } from './errors.mjs';

/** a folder of the disk (Node): what io writes there is on the disk */
export function nodeStorage(folder) {
  return { kind: 'node', root: String(folder), async close() {} };
}

/** a folder the user grants in a browser: the browser module's `grant(handle)` (`@nxr/neuro/web`), not this Node module's */
export async function grantedStorage(_directoryHandle) {
  throw new NxrError("a granted folder is mounted by the browser module: import { nxrSession } from '@nxr/neuro/web', then nxr.grant(handle)", 'unsupported');
}
