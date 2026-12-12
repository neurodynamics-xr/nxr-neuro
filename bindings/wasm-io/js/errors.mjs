// The library's refusal in JavaScript, shared by the Node face (index.mjs) and the browser face (web.mjs), which must not load Node's modules.
/** An Error carrying the library's code (`invalid_argument`, `no_such_row`, `already_exists`, `writer_lock_held`, `not_writable`, `schema_version`, ...) */
export class NxrError extends Error {
  constructor(message, code) { super(message); this.name = 'NxrError'; this.code = code; }
}
