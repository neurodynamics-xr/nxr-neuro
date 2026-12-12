// The browser face (web.mjs): the core's session and classes (core.d.ts), no disk, no commands.
export type * from './core.js';
import type { Core } from './core.js';
export { NxrError } from './errors.js';
export type NxrSession = Core & { module: unknown; version: string };
/** `locateFile` / `wasmBinary`: Emscripten's module options, for a .wasm served from another place */
export declare function nxrSession(options?: { locateFile?: (path: string, prefix: string) => string; wasmBinary?: ArrayBuffer }): Promise<NxrSession>;
