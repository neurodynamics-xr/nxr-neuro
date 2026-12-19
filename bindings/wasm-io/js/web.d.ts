// The browser face (web.mjs): the core's session and classes (core.d.ts), no commands; a folder the user grants is its disk (`grant`, the `_io` calls).
export type * from './core.js';
import type { Core } from './core.js';
export { NxrError } from './errors.js';
/** a read-only directory handle over a folder served as static files with Range support (js/http.mjs); `fetch`: another fetch than the global one */
export declare function httpFolder(baseUrl: string, options?: { fetch?: typeof fetch }): FileSystemDirectoryHandle;
export type NxrSession = Core & {
  module: unknown; version: string;
  /** mount a Zarr v3 tree served over HTTP, read only: { root, mode: 'read' }; open it through the `_io` calls at `root` */
  grant_http(baseUrl: string, options?: { fetch?: typeof fetch }): Promise<import('./core.js').Grant>;
};
export { cannotWrite } from './core.js';
/** `locateFile` / `wasmBinary`: Emscripten's module options, for a .wasm served from another place */
export declare function nxrSession(options?: { locateFile?: (path: string, prefix: string) => string; wasmBinary?: ArrayBuffer }): Promise<NxrSession>;
