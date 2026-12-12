// THE GRANTED FOLDERS AS A FILE SYSTEM (an Emscripten JS library of the browser module, linked with -sWASMFS -sJSPI): Emscripten's OPFS backend (WasmFS) mounted
// at /granted, with two of its parts replaced, so that every file call io makes on a path (its stores, SQLite's default VFS, the writer lock, the catalogue)
// reaches a folder the user granted (File System Access) or the origin-private file system, unchanged. Each call suspends WebAssembly (JSPI) while the
// browser's promise settles.
//   1. THE ROOT: a directory whose entries are the granted folders (`Module.nxrGranted`, a Map name -> FileSystemDirectoryHandle): /granted/<name>/...
//   2. AN OPEN FILE: the stock handle writes each write as its own whole-file copy. Here an open file's bytes are held in memory from its first write and
//      written in ONE createWritable() ... close() on flush (fsync) or on close: the browser writes a swap file and replaces the file on close, so a file is
//      its old or its new bytes, never torn. SQLite (DELETE journal, synchronous FULL) syncs the journal, then the database: each sync is an atomic replace.
//      shortcut: a file open for writing is held whole in memory until it is flushed; fine for a package's rows and the arrays a page makes (MBs), not for
//      writing a multi-GB recording from a browser.
// Every call that may wait (a close too: it writes what the file holds) happens only inside an `_io` call: V8 refuses a waiting import anywhere else, so
// an object of a granted folder is dropped through one when it is collected (js/core.mjs).
addToLibrary({
  $FileSystemAsyncAccessHandle: class {
    constructor(handle) { this.handle = handle; this.data = null; this.size = 0; this.dirty = false; }
    async load() {
      if (this.data) return;
      const bytes = new Uint8Array(await (await this.handle.getFile()).arrayBuffer());
      this.data = bytes; this.size = bytes.length;
    }
    reserve(n) {
      if (n <= this.data.length) return;
      const grown = new Uint8Array(Math.max(n, 2 * this.data.length, 4096));
      grown.set(this.data.subarray(0, this.size));
      this.data = grown;
    }
    async getSize() { return this.data ? this.size : (await this.handle.getFile()).size; }
    async read(buffer, options = { at: 0 }) {
      const at = options.at;
      if (!this.data) {
        const bytes = new Uint8Array(await (await this.handle.getFile()).slice(at, at + buffer.length).arrayBuffer());
        buffer.set(bytes);
        return bytes.length;
      }
      const n = Math.max(0, Math.min(buffer.length, this.size - at));
      buffer.set(this.data.subarray(at, at + n));
      return n;
    }
    async write(buffer, options = { at: 0 }) {
      await this.load();
      const end = options.at + buffer.length;
      this.reserve(end);
      if (options.at > this.size) this.data.fill(0, this.size, options.at);
      this.data.set(buffer, options.at);   // a copy out of the heap
      this.size = Math.max(this.size, end);
      this.dirty = true;
      return buffer.length;
    }
    async truncate(size) {
      await this.load();
      this.reserve(size);
      if (size > this.size) this.data.fill(0, this.size, size);
      this.size = size;
      this.dirty = true;
    }
    async flush() {
      if (!this.dirty) return;
      const w = await this.handle.createWritable();
      try { await w.write(this.data.subarray(0, this.size)); } catch (e) { await w.abort(); throw e; }
      await w.close();   // the atomic replace
      this.dirty = false;
    }
    async close() { await this.flush(); this.data = null; }
  },

  // Emscripten 5.0.6's listing of a directory calls stringToUTF8OnStack without depending on it (every listing failed with EIO)
  _wasmfs_opfs_get_entries__deps: ['$wasmfsOPFSProxyFinish', '$stackSave', '$stackRestore', '_wasmfs_opfs_record_entry', '$stringToUTF8OnStack'],

  _wasmfs_opfs_init_root_directory__deps: ['$wasmfsOPFSDirectoryHandles', '$wasmfsOPFSProxyFinish'],
  _wasmfs_opfs_init_root_directory__async: 'auto',
  _wasmfs_opfs_init_root_directory: async (ctx) => {
    if (wasmfsOPFSDirectoryHandles.allocated.length == 1) {   // handle 0 is reserved; the backend's root is handle 1
      const granted = Module.nxrGranted ??= new Map();
      const missing = (name) => new DOMException(`${name}: not a granted folder`, 'NotFoundError');
      wasmfsOPFSDirectoryHandles.allocated.push({
        kind: 'directory', name: 'granted',
        async getDirectoryHandle(name) { const h = granted.get(name); if (!h) throw missing(name); return h; },
        async getFileHandle(name) { if (granted.has(name)) throw new DOMException(name, 'TypeMismatchError'); throw missing(name); },
        async removeEntry(name) { throw new DOMException(`${name}: a granted folder is released, not removed`, 'NoModificationAllowedError'); },
        entries() { return granted.entries()[Symbol.iterator](); },
      });
    }
    wasmfsOPFSProxyFinish(ctx);
  },
});
