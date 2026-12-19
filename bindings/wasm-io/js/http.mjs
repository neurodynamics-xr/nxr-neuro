// A READ-ONLY STORE OVER HTTP: a Zarr v3 tree (a dataset, a subject package, an object file, a folder of object files) served as static files, read with byte
// ranges through the interface the granted-folder store uses (a FileSystemDirectoryHandle: js/granted.lib.js mounts it at /granted/<n>, io reads it as a disk).
//   const nxr = await nxrSession()
//   const g = await nxr.grant_http('/files/omega/')                       // { root, mode: 'read', reason, release }   (httpFolder(url) + grant(handle, { mode: 'read' }))
//   const folder = await nxr.open_object_folder_io(g.root)                 // its index: each object file's zarr.json, nothing else
//   const field = await folder.open_object_io('rest'); await field.array_io('values', 0, 100)   // only the bytes of that region (a Range request a read)
// Only what is read is fetched: a file's size comes from a HEAD, its bytes from `Range` requests, a directory is known by `HEAD <dir>/`. There is no listing of
// a tree. A directory's entries (what a folder of object files needs) come from its static `index.json` (io/include/nxr/io/classes/object_file.h, `save_object`
// writes it); a directory with none lists nothing. The server needs `Range` support, `Content-Length` on HEAD, and to answer `<dir>/` with 2xx for a directory.
const problem = (name, message) => Object.assign(new Error(message), { name });
const notFound = (path) => problem('NotFoundError', `${path}: not found`);
const readOnly = (path) => problem('NoModificationAllowedError', `${path}: a store over HTTP is read only`);
const encoded = (path) => path.split('/').map(encodeURIComponent).join('/');

class HttpFile {
  constructor(store, path, name, size) { this.kind = 'file'; this.name = name; this.store = store; this.path = path; this.size = size; }
  async getFile() { return new HttpBlob(this.store, this.path, this.size); }
  async createWritable() { throw readOnly(this.path); }
}

class HttpBlob {
  constructor(store, path, size, start = 0, end = size) { this.store = store; this.path = path; this.size = end - start; this.start = start; this.end = end; this.total = size; }
  slice(start = 0, end = this.size) {
    const a = this.start + Math.max(0, Math.min(start, this.size)), b = this.start + Math.max(0, Math.min(end, this.size));
    return new HttpBlob(this.store, this.path, this.total, a, Math.max(a, b));
  }
  async arrayBuffer() {
    if (this.end <= this.start) return new ArrayBuffer(0);
    const r = await this.store.fetch(this.store.url(this.path), { headers: { Range: `bytes=${this.start}-${this.end - 1}` } });
    if (r.status === 416) return new ArrayBuffer(0);
    if (r.status !== 206 && r.status !== 200) throw problem('NotReadableError', `${this.path}: HTTP ${r.status}`);
    const all = await r.arrayBuffer();
    // a server that ignores Range answers 200 with the whole file: cut the region (correct, but it fetched the whole file)
    return r.status === 200 && (this.start > 0 || all.byteLength > this.end - this.start) ? all.slice(this.start, this.end) : all;
  }
  async text() { return new TextDecoder().decode(await this.arrayBuffer()); }
}

class HttpDirectory {
  constructor(store, path, name) { this.kind = 'directory'; this.name = name; this.store = store; this.path = path; }
  child(name) { return this.path ? `${this.path}/${name}` : name; }
  async getFileHandle(name, { create = false } = {}) {
    const path = this.child(name);
    if (create) throw readOnly(path);
    const size = await this.store.size(path);
    if (size !== null) return new HttpFile(this.store, path, name, size);
    if (await this.store.isDirectory(path)) throw problem('TypeMismatchError', `${path}: a directory`);
    throw notFound(path);
  }
  async getDirectoryHandle(name, { create = false } = {}) {
    const path = this.child(name);
    if (create) throw readOnly(path);
    if (await this.store.isDirectory(path)) return new HttpDirectory(this.store, path, name);
    if ((await this.store.size(path)) !== null) throw problem('TypeMismatchError', `${path}: a file`);
    throw notFound(path);
  }
  async removeEntry(name) { throw readOnly(this.child(name)); }
  async *entries() {
    const r = await this.store.fetch(this.store.url(this.child('index.json')));
    if (!r.ok) return;
    let index;
    try { index = await r.json(); } catch { return; }
    for (const e of Array.isArray(index?.entries) ? index.entries : []) {
      if (!e || typeof e.name !== 'string') continue;
      const path = this.child(e.name);
      yield [e.name, e.kind === 'directory' ? new HttpDirectory(this.store, path, e.name) : new HttpFile(this.store, path, e.name, e.size ?? 0)];
    }
  }
}

/** a read-only directory handle over `baseUrl` (a folder served as static files); `options.fetch` another fetch (default: the global one) */
export function httpFolder(baseUrl, options = {}) {
  const base = String(baseUrl).replace(/\/+$/, '');
  const fetcher = options.fetch ?? globalThis.fetch;
  if (typeof fetcher !== 'function') throw new TypeError('httpFolder: no fetch to read with');
  const sizes = new Map(), directories = new Map();
  const store = {
    fetch: (url, init) => fetcher(url, init),
    url: (path) => (path ? `${base}/${encoded(path)}` : base),
    async size(path) {   // the file's size, or null when there is no such file
      if (sizes.has(path)) return sizes.get(path);
      const r = await fetcher(this.url(path), { method: 'HEAD' });
      let size = null;
      if (r.ok && !r.redirected) {   // a redirect is a server sending a directory to its `<dir>/`
        const n = r.headers.get('content-length');
        if (n !== null) size = Number(n);
        else {   // no length on HEAD: the first byte's range says the total
          const p = await fetcher(this.url(path), { headers: { Range: 'bytes=0-0' } });
          const total = /\/(\d+)$/.exec(p.headers.get('content-range') ?? '');
          size = total ? Number(total[1]) : p.ok ? (await p.arrayBuffer()).byteLength : null;
        }
      }
      sizes.set(path, size);
      return size;
    },
    async isDirectory(path) {   // a directory answers `<dir>/` with 2xx
      if (directories.has(path)) return directories.get(path);
      const r = await fetcher(`${this.url(path)}/`, { method: 'HEAD' });
      const is = r.ok;
      directories.set(path, is);
      return is;
    },
  };
  const root = new HttpDirectory(store, '', base.split('/').pop() || 'root');
  return root;
}
