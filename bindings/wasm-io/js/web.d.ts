// The browser face (web.mjs): the core's session and classes (core.d.ts), no commands; a folder the user grants is its disk (`grant`, the `_io` calls).
export type * from './core.js';
import type { Core } from './core.js';
export { NxrError } from './errors.js';
/** a folder mounted at `root` (/granted/<n>); `mode` 'read' when writing was refused (`reason`); `release()` gives up its Web Lock */
export interface Grant { root: string; mode: 'read' | 'write'; reason: string | null; release(): Promise<void> }
export interface DatasetHandle { _number(): number; close(): Promise<void> }
export type NxrSession = Core & {
  module: unknown; version: string;
  /** mount a folder the user granted (File System Access) or navigator.storage.getDirectory() */
  grant(handle: FileSystemDirectoryHandle, options?: { mode?: 'read' | 'write' }): Promise<Grant>;
  /** why this browser cannot write a folder (null: it can) */
  cannotWrite(): string | null;
  create_dataset(folder: string): Promise<Record<string, unknown>>;
  create_subject(folder: string, name: string): Promise<Record<string, unknown>>;
  /** a dataset opened once: 'write' holds its writer lock until `close()`; `Session.be_sequencer(handle)` stores through it */
  open_handle(folder: string, mode?: 'read' | 'write'): Promise<DatasetHandle>;
};
/** why this browser cannot write a folder (null: it can): writing needs File System Access (Chromium) */
export declare function cannotWrite(): string | null;
/** `locateFile` / `wasmBinary`: Emscripten's module options, for a .wasm served from another place */
export declare function nxrSession(options?: { locateFile?: (path: string, prefix: string) => string; wasmBinary?: ArrayBuffer }): Promise<NxrSession>;
