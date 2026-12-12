// An in-memory folder with the part of File System Access the browser module uses (FileSystemDirectoryHandle, FileSystemFileHandle, a writable that replaces
// the file on close), so Node can run what a page runs on a granted folder.
const notFound = (name) => Object.assign(new Error(`${name}: not found`), { name: 'NotFoundError' });
const mismatch = (name) => Object.assign(new Error(`${name}: of the other kind`), { name: 'TypeMismatchError' });

export class MemoryFile {
  constructor(name) { this.kind = 'file'; this.name = name; this.bytes = new Uint8Array(0); }
  async getFile() { return new Blob([this.bytes]); }
  async createWritable({ keepExistingData = false } = {}) {
    let swap = keepExistingData ? this.bytes.slice() : new Uint8Array(0), at = 0;
    const put = (data, position) => {
      const b = data instanceof Uint8Array ? data : new Uint8Array(data.buffer ?? data, data.byteOffset ?? 0, data.byteLength);
      const end = position + b.length;
      if (end > swap.length) { const g = new Uint8Array(end); g.set(swap); swap = g; }
      swap.set(b, position);
      at = end;
    };
    return {
      write: async (d) => (d && d.type === 'write' ? put(d.data, d.position) : put(d, at)),
      truncate: async (n) => { const g = new Uint8Array(n); g.set(swap.subarray(0, n)); swap = g; },
      close: async () => { this.bytes = swap; },   // the replace
      abort: async () => {},
    };
  }
}

export class MemoryFolder {
  constructor(name = 'root') { this.kind = 'directory'; this.name = name; this.children = new Map(); }
  async getDirectoryHandle(name, { create = false } = {}) {
    const c = this.children.get(name);
    if (c) { if (c.kind !== 'directory') throw mismatch(name); return c; }
    if (!create) throw notFound(name);
    const d = new MemoryFolder(name); this.children.set(name, d); return d;
  }
  async getFileHandle(name, { create = false } = {}) {
    const c = this.children.get(name);
    if (c) { if (c.kind !== 'file') throw mismatch(name); return c; }
    if (!create) throw notFound(name);
    const f = new MemoryFile(name); this.children.set(name, f); return f;
  }
  async removeEntry(name, { recursive = false } = {}) {
    const c = this.children.get(name);
    if (!c) throw notFound(name);
    if (c.kind === 'directory' && c.children.size && !recursive) throw Object.assign(new Error(`${name}: not empty`), { name: 'InvalidModificationError' });
    this.children.delete(name);
  }
  async *entries() { for (const e of [...this.children]) yield e; }
}
