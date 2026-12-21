// nxr-neuro in WebAssembly, THE CORE'S OBJECTS AND SESSION: the same classes, operations and names as the Python face (nxr_neuro: Session, Manifold, Field,
// Selection (Python's StoredSelection), Operator, Dataset, Subject, Eigenmodes, product, factor, open_dataset), over src/core.cpp.
//
//   const nxr = await nxrNeuro()
//   const sphere = nxr.Manifold.surface(nxr.array(positions, [n, 3]), nxr.array(faces, [m, 3]), 'sphere')   // a MADE surface (no row, a new UUIDv7 id)
//   sphere.grid().levels; sphere.filterbank().gains([mu])                                                    // its grid and filterbank from its properties
//   const s = new nxr.Session(); s.open_subject(dataset, 'S1'); s.make_selection(cortex, cells, 'front'); s.undo(); s.state
//
// ONE OBJECT AN ID: an instance asked for twice while the first is held is the same JavaScript object (`a === b`), as in Python.
// THE ARRAYS (src/core.cpp says where each copy happens): an array argument is a typed array (its `shape` and `dtype` read from it when set, else [length] and
// its own type), `nxr.array(data, shape, dtype)`, memory of the module's heap from `nxr.alloc(dtype, shape)` (NO COPY: the object holds that memory), or
// `nxr.device(device, dtype, shape, {read | readback, owner})` (THE GPU SOURCE: values in an executor's buffer, read to RAM by region). A typed array
// JavaScript owns is copied once into the heap. An array handed back is a typed array with `shape` and `dtype`: a made object's VIEWS its memory in the heap
// (`copied` false; valid while the object lives and until the heap grows: read it again after a call that allocates), a stored one's is read (`copied` true).
// Complex arrays (complex64, complex128) are Float32Array / Float64Array of interleaved (re, im) parts; `shape` is the complex array's.

const TYPED = {
  float32: Float32Array, float64: Float64Array, int8: Int8Array, int16: Int16Array, int32: Int32Array, int64: BigInt64Array,
  uint8: Uint8Array, uint16: Uint16Array, uint32: Uint32Array, uint64: BigUint64Array, bool: Uint8Array, complex64: Float32Array, complex128: Float64Array,
};
const DTYPE_OF = new Map([[Float32Array, 'float32'], [Float64Array, 'float64'], [Int8Array, 'int8'], [Int16Array, 'int16'], [Int32Array, 'int32'], [BigInt64Array, 'int64'],
  [Uint8Array, 'uint8'], [Uint16Array, 'uint16'], [Uint32Array, 'uint32'], [BigUint64Array, 'uint64']]);
const parts = (dtype) => (dtype.startsWith('complex') ? 2 : 1);
const count = (shape) => shape.reduce((n, d) => n * d, 1);

/** why this browser cannot write a folder (null: it can): writing needs File System Access (Chromium) and the Web Locks API */
export function cannotWrite() {
  if (typeof globalThis.showDirectoryPicker !== 'function') return 'writing to a folder needs a Chromium browser (Chrome or Edge 137+): this browser has no File System Access, so it reads only';
  if (!globalThis.navigator?.locks) return 'writing to a folder needs the Web Locks API, which this browser lacks';
  return null;
}

export function coreApi(M, NxrError) {
  const refusal = (e) => {
    if (e instanceof NxrError) return e;
    if (e?.name === 'SuspendError') return new NxrError('this call reads or writes a granted folder: use its `_io` form (a Promise)', 'unsupported');
    if (e instanceof Error && typeof e.code === 'string') return new NxrError(e.message, e.code);
    if (typeof M.getExceptionMessage === 'function' && !(e instanceof Error)) {
      try { const [type, message] = M.getExceptionMessage(e); return new NxrError(message || type, 'internal'); } catch { /* not a C++ exception */ }
    }
    return e;
  };
  const call = (f) => { try { return f(); } catch (e) { throw refusal(e); } };
  const invalid = (m) => new NxrError(m, 'invalid_argument');

  // every handle of the module (an instance, a grid, a filterbank, a heap buffer) is deleted when its JavaScript owner is collected
  // In the browser module (`io`: a granted folder may be open) an instance or a session is first dropped inside an asynchronous call: the last object holding
  // a granted folder's database closes it, which only such a call may do.
  const io = typeof M.session_apply_io === 'function';
  const remove = (h) => { try { h.delete(); } catch { /* deleted already */ } };
  const handles = new FinalizationRegistry((h) => {
    const drop = io && (h instanceof M.Instance ? M.drop_io : h instanceof M.Session ? M.session_drop_io : null);
    // shortcut: a grid, filterbank or eigenmodes handle holding the last reference to a granted subject is still deleted synchronously; drop it too if that happens
    if (drop) later(() => drop(h)).finally(() => remove(h)); else remove(h);
  });
  const own = (owner, h) => { handles.register(owner, h); return owner; };

  // ── arrays ──
  function typedOf(a) {
    const T = TYPED[a.dtype];
    if (!T) throw new NxrError(`an array of dtype ${a.dtype} is not returned as a typed array`, 'unsupported');
    let bytes = a.bytes;
    if (bytes.byteOffset % T.BYTES_PER_ELEMENT) bytes = bytes.slice();   // a view not on its element boundary: copied
    const t = new T(bytes.buffer, bytes.byteOffset, bytes.byteLength / T.BYTES_PER_ELEMENT);
    return Object.defineProperties(t, { shape: { value: a.shape }, dtype: { value: a.dtype }, copied: { value: a.copied } });
  }
  /** an array argument as src/core.cpp takes it: { dtype, shape, heap | bytes | read } */
  function spec(value, what) {
    if (value && value.device && value.dtype && value.shape && !ArrayBuffer.isView(value))
      return { dtype: value.dtype, shape: Array.from(value.shape, Number), device: value.device, layout: value.layout, executor: value.executor, owner: value.owner, read: value.read, free: value.free };
    let data = value, shape = value?.shape, dtype = value?.dtype;
    if (value && !ArrayBuffer.isView(value) && ArrayBuffer.isView(value.data)) ({ data, shape, dtype } = value);
    if (!ArrayBuffer.isView(data) || data instanceof DataView) throw invalid(`${what}: an array is a typed array, nxr.array(data, shape, dtype), nxr.alloc(dtype, shape) or nxr.device(device, dtype, shape, {...})`);
    const own = DTYPE_OF.get(data.constructor);
    dtype = dtype ?? own;
    if (!dtype) throw invalid(`${what}: a ${data.constructor.name} needs its dtype`);
    if (TYPED[dtype] !== data.constructor && !(dtype === 'bool' && own === 'uint8')) throw invalid(`${what}: dtype ${dtype} does not match its ${data.constructor.name}`);
    shape = shape ? Array.from(shape, Number) : [data.length / parts(dtype)];
    if (count(shape) * parts(dtype) !== data.length) throw invalid(`${what}: shape [${shape}] is not its ${data.length} values`);
    if (data.heap) return { dtype, shape, heap: data.heap };   // nxr.alloc's memory: no copy
    return { dtype, shape, bytes: new Uint8Array(data.buffer, data.byteOffset, data.byteLength) };   // copied once into the heap
  }
  /** a typed array with its shape and dtype (no copy): `nxr.array(positions, [n, 3])`, `nxr.array(z, [n], 'complex64')` */
  function array(data, shape, dtype) {
    return Object.defineProperties(data, { shape: { value: shape ? Array.from(shape, Number) : undefined, configurable: true },
      dtype: { value: dtype ?? DTYPE_OF.get(data.constructor), configurable: true } });
  }
  /** memory in the module's heap (a typed array over it): fill it, then hand it to a constructor, which holds it WITHOUT A COPY. Fill it before the next call
   *  into the module (the view is detached when the heap grows; `.view()` makes a new one over the same memory). */
  function alloc(dtype, shape) {
    const T = TYPED[dtype];
    if (!T) throw invalid(`no dtype ${dtype}`);
    shape = Array.from(shape, Number);
    const n = count(shape) * parts(dtype);
    const heap = call(() => new M.HeapBuffer(n * T.BYTES_PER_ELEMENT));
    const make = () => { const b = heap.view(); return new T(b.buffer, b.byteOffset, n); };
    const t = make();
    Object.defineProperties(t, { shape: { value: shape }, dtype: { value: dtype }, heap: { value: heap }, view: { value: () => Object.defineProperties(make(), { shape: { value: shape }, dtype: { value: dtype }, heap: { value: heap } }) } });
    return own(t, heap);
  }
  /** THE GPU SOURCE: an array whose values are in an executor's buffer on `device` ('webgpu', ...), held by `owner` (a GPUBuffer: kept alive while the
   *  source is) and read to RAM by region only when asked. `read(start, stop)` gives the region's bytes, C order, little-endian, at once; an executor whose
   *  readback is asynchronous (WebGPU's mapAsync) gives `readback(start, stop) -> Promise<Uint8Array>` instead, and the region is PREPARED first:
   *  `await array.prepare(start, stop)` (no arguments: the whole array), after which a read of it (or of any region inside a whole prepared array)
   *  is served from RAM; reading a region not prepared is refused with the reason. `layout`: the device's element order, 'C' or 'F' (recorded).
   *  `free()` (optional): the engine's free step (the TSL engine removes the attribute from its renderer's table, the WGSL device destroys its buffer),
   *  run once when the session releases the object (`release`, the history limit), never while a display layer draws it. */
  function device(name, dtype, shape, { read, readback, owner = null, layout = 'C', executor = 'javascript', free = null } = {}) {
    shape = Array.from(shape, Number);
    if (!read && !readback) throw invalid(`a device array on ${name} needs read or readback`);
    const prepared = new Map();   // "start|stop" -> bytes; the whole array under "*"
    const key = (a, b) => `${a}|${b}`;
    const whole = (a, b) => a.every((x) => x === 0) && b.every((x, k) => x === shape[k]);
    const item = (TYPED[dtype]?.BYTES_PER_ELEMENT ?? 1) * parts(dtype);
    function served(start, stop) {
      if (whole(start, stop) && prepared.has('*')) return prepared.get('*');
      const hit = prepared.get(key(start, stop));
      if (hit) return hit;
      const all = prepared.get('*');
      if (!all) throw new NxrError(`the ${name} array's region [${start}] .. [${stop}] is not prepared: await its prepare(start, stop) first (its readback is asynchronous)`, 'invalid_argument');
      return region(all, shape, item, start, stop);
    }
    async function prepare(start, stop) {
      start = start ? Array.from(start, Number) : shape.map(() => 0);
      stop = stop ? Array.from(stop, Number) : shape.slice();
      const bytes = readback ? await readback(start, stop) : read(start, stop);
      prepared.set(whole(start, stop) ? '*' : key(start, stop), bytes);
      return bytes;
    }
    return { dtype, shape, device: name, layout, executor, owner, prepare, read: read ?? served, release: () => prepared.clear(), free: free ? () => { prepared.clear(); free(); } : null };
  }
  /** the C-order region [start, stop) of an array's bytes (`item` bytes a value) */
  function region(bytes, shape, item, start, stop) {
    const r = shape.length, sizes = stop.map((b, k) => b - start[k]), n = sizes.reduce((a, b) => a * b, 1);
    const out = new Uint8Array(n * item);
    if (!n) return out;
    const strides = new Array(r).fill(item);
    for (let k = r - 2; k >= 0; --k) strides[k] = strides[k + 1] * shape[k + 1];
    const run = sizes[r - 1] * item, at = start.slice();
    for (let o = 0; o < out.length; o += run) {
      let offset = 0;
      for (let k = 0; k < r; ++k) offset += at[k] * strides[k];
      out.set(bytes.subarray(offset, offset + run), o);
      for (let k = r - 2; k >= 0; --k) { if (++at[k] < stop[k]) break; at[k] = start[k]; }
    }
    return out;
  }

  // ── the instances: one JavaScript object an id ──
  const live = new Map();   // id -> WeakRef(wrapper)
  const CLASSES = {};
  function wrap(h) {
    if (h === null || h === undefined) return null;
    if (!(h instanceof M.Instance)) return h?.row ?? h;   // a relation to a table with no class: its row
    const id = h.id();
    const seen = live.get(id)?.deref();
    if (seen && h.same(seen._h)) { h.delete(); return seen; }
    const C = CLASSES[h.class_name()];
    const w = new C(h);
    live.set(id, new WeakRef(w));
    return own(w, h);
  }
  const wrapAll = (list) => list.map(wrap);
  const unwrap = (x, what) => {
    if (x === null || x === undefined) return null;
    if (!(x instanceof Instance)) throw invalid(`${what}: an instance of the core's classes`);
    return x._h;
  };
  const idOf = (x) => (x === null || x === undefined || typeof x === 'string' ? x : x.id);

  /** the frame a made manifold's positions are in: null, {name, unit, axes} (the axes: three letters of R L A P S I, kept when given, else filled for a known name such as scs), or a Manifold whose coordinate system it inherits (refused when that one has none).
   *  A manifold stored to a subject must state one (the store is refused otherwise). */
  const frameOf = (given) => {
    if (given === null || given === undefined) return null;
    if (given instanceof Instance) {
      const cs = given.property('coordinate_system');
      if (!cs || typeof cs !== 'object') throw invalid(`coordinate_system: '${given.name}' has no coordinate system to inherit`);
      return cs;
    }
    if (typeof given !== 'object') throw invalid('coordinate_system: {name, unit} or a Manifold');
    return given;
  };
  class Instance {
    constructor(h) { Object.defineProperty(this, '_h', { value: h }); }
    get id() { return this._h.id(); }
    get class_name() { return this._h.class_name(); }
    get stored() { return this._h.stored(); }
    /** the row as stored, keyed by column name */
    get row() { return call(() => this._h.row()); }
    properties() { return call(() => this._h.properties()); }
    relations() { return Object.fromEntries(M.class_relation_names(this.class_name).map((r) => [r, this[r]])); }
    toString() { return `<nxr_neuro ${this.class_name} ${this.name} ${this.id}>`; }
  }
  class Node extends Instance {
    array_names() { return call(() => this._h.array_names()); }
    /** one of its arrays through its source: a made object's memory as a view (no copy), a stored one's read; `start`/`stop` (a number along the first axis,
     *  or one per axis): only that region (a stored array's touched chunks only) */
    array(name, start, stop) { return call(() => typedOf(this._h.array(name, start ?? null, stop ?? null))); }
    /** one property by name (its attributes from the store's rows, else the class's own) */
    property(name) { return call(() => this._h.property(name)); }
    /** where array `name` comes from, without reading it: {shape, dtype, in_memory} */
    array_source(name) { return call(() => this._h.array_source(name)); }
  }
  class Dataset extends Instance {
    get folder() { return call(() => this._h.folder()); }
    subjects() { return call(() => wrapAll(this._h.subjects())); }
    subject(name_or_id) { return call(() => wrap(this._h.subject(name_or_id))); }
  }
  class Subject extends Instance {
    manifold(n) { return call(() => wrap(this._h.manifold(n))); }
    field(n) { return call(() => wrap(this._h.field(n))); }
    selection(n) { return call(() => wrap(this._h.selection(n))); }
    operator(n) { return call(() => wrap(this._h.operator(n))); }
    manifolds() { return call(() => wrapAll(this._h.manifolds())); }
    fields() { return call(() => wrapAll(this._h.fields())); }
    selections() { return call(() => wrapAll(this._h.selections())); }
    operators() { return call(() => wrapAll(this._h.operators())); }
    measurements(selection, measure, field = null) { return call(() => wrap(this._h.measurements(unwrap(selection, 'selection'), measure, unwrap(field, 'field')))); }
  }
  class Manifold extends Node {
    /** A MADE line (no row, a new id): `count` points `spacing` apart from `origin`, in `unit`, along `dimension` */
    static line(count, spacing, unit = '', origin = 0, name = 'line', dimension = 'time') { return call(() => wrap(M.manifold_line(count, spacing, unit, origin, name, dimension))); }
    /** A MADE surface from its mesh: positions [n x 3] (float32 or float64), faces [m x 3] (int32 or int64); `tree` its grid tree made elsewhere
     *  (`grid().tree()`: {codes, record}), so its grid is read from it rather than made here */
    static surface(positions, faces, name = 'surface', tree = null, coordinate_system = null) {
      return call(() => wrap(M.manifold_surface(spec(positions, 'positions'), spec(faces, 'faces'), name, tree ? { codes: spec(tree.codes, 'tree codes'), record: tree.record } : null, frameOf(coordinate_system))));
    }
    /** MADE points from their positions [n x 3] (or [n]) */
    /** a MADE VOLUME: a lattice of voxels [i, j, k] (the last fastest) with its voxel-to-mm transform (16 numbers, row major; default the identity) and its
     *  axes' names; a field on it is [i*j*k] or [i*j*k x channels]. Its properties (shape, axes, voxel_to_mm, dimensions) are a stored volume's. */
    static volume(shape, { voxel_to_mm = null, axes = ['i', 'j', 'k'], name = 'volume', coordinate_system = null } = {}) {
      return call(() => wrap(M.manifold_volume({ shape: Array.from(shape, Number), voxel_to_mm: voxel_to_mm ? Array.from(voxel_to_mm, Number) : null, axes, name, coordinate_system: frameOf(coordinate_system) })));
    }
    static points(positions, name = 'points', coordinate_system = null) { return call(() => wrap(M.manifold_points(spec(positions, 'positions'), name, frameOf(coordinate_system)))); }
    /** {operation: 'product', of: [factors]} for a manifold made by a product, else null */
    get made_by() { return call(() => { const m = this._h.made_by(); return m && { ...m, of: wrapAll(m.of) }; }); }
    cells(rank) { return call(() => this._h.cells(rank)); }
    /** a VOLUME's factors: the three lines whose product is its lattice (its axes in order), made from its attributes alone, each with the volume's id and the axis as its id */
    factor_manifolds() { return call(() => wrapAll(this._h.factor_manifolds())); }
    eigenmodes() { return call(() => new Eigenmodes(this._h.eigenmodes())); }
    /** the manifold's grid (a LineGrid, SurfaceGrid, PointGrid, ... as a FactorGrid; a product's a ProductGrid); points go `through` [surface, vertex_channel] */
    grid(through = null) { return call(() => gridOf(this._h.grid(through ? unwrap(through[0], 'through') : null, through ? Array.from(through[1], Number) : []))); }
    /** the grid's structure from the rows alone (levels with their grid cells, sizes and scales; the measure; lambda_max; where each came from) */
    grid_structure(mode = null) { return call(() => this._h.grid_structure(mode)); }
    /** the manifold's filterbank on its own domain: one filter per grid level of the mode (a product's: the joint filterbank of its factors'); `half_width` (octaves) has no default: a bank with transition edges refuses without it */
    filterbank(mode = null, half_width = null) { return call(() => new Filterbank(this._h.filterbank(mode, half_width))); }
  }
  class Field extends Node {
    /** A MADE field on any manifold from its values [n] or [n x components ...]; complex values (complex64, complex128) are kept as given */
    static made(manifold, values, name = 'field', value_type = 'scalar', unit = '', rank = 0, bidegree = []) { return call(() => wrap(M.field_made(unwrap(manifold, 'manifold'), spec(values, 'values'), name, value_type, unit, rank, bidegree))); }
    /** A MADE labelling: a code a cell [n] (int32 or int64, -1 none) and the codes' names; an integer field into its lookup table (`parts`) */
    static labelling(manifold, codes, names = [], rank = 0, name = 'labelling', bidegree = []) { return call(() => wrap(M.field_labelling(unwrap(manifold, 'manifold'), spec(codes, 'codes'), names, rank, name, bidegree))); }
    /** a labelling's parts: its lookup table, a points manifold whose point k is code k (what its parts' measurements lie on) */
    get parts() { return call(() => wrap(this._h.parts())); }
    get values() { return this.array('values'); }
    time_line() { return call(() => wrap(this._h.time_line())); }
    channels() { return call(() => wrap(this._h.channels())); }
  }
  class Selection extends Node {
    /** A MADE selection of cells [k] (int32 or int64) of a rank of a manifold */
    static cells(manifold, cells, rank = 0, name = 'selection', bidegree = []) { return call(() => wrap(M.selection_cells(unwrap(manifold, 'manifold'), spec(cells, 'cells'), rank, name, bidegree))); }
    /** MADE spans on a line: [k x 2] (start, stop) or [k x 3] (with a code), float32 or float64, in the line's unit */
    static spans(line, spans, names = [], name = 'spans') { return call(() => wrap(M.selection_spans(unwrap(line, 'line'), spec(spans, 'spans'), names, name))); }
    get made_by() { return call(() => { const m = this._h.made_by(); return m && { ...m, of: wrapAll(m.of) }; }); }
    measurements(measure, field = null) { return call(() => wrap(this._h.measurements(measure, measure, unwrap(field, 'field')))); }   // the binding's one function: (measure, -, field) for a selection
    // the selection algebra (Python's | & - ^): a made selection on the same manifold
    union(other, name = '') { return call(() => wrap(this._h.combine('union', unwrap(other, 'other'), name))); }
    intersection(other, name = '') { return call(() => wrap(this._h.combine('intersection', unwrap(other, 'other'), name))); }
    difference(other, name = '') { return call(() => wrap(this._h.combine('difference', unwrap(other, 'other'), name))); }
    toggle(other, name = '') { return call(() => wrap(this._h.combine('toggle', unwrap(other, 'other'), name))); }
  }
  class Operator extends Node {
    /** A MADE operator from `source` to `target`: a dense matrix [target cells (x 3) x source cells], real or complex */
    static made(source, target, matrix, name = 'operator', to_value_type = 'scalar') { return call(() => wrap(M.operator_made(unwrap(source, 'source'), unwrap(target, 'target'), spec(matrix, 'matrix'), name, to_value_type))); }
    /** A MADE sparse operator from CSR arrays (rows the target's cells) */
    static csr(source, target, data, indices, indptr, name = 'operator', to_value_type = 'scalar') {
      return call(() => wrap(M.operator_csr(unwrap(source, 'source'), unwrap(target, 'target'), spec(data, 'data'), spec(indices, 'indices'), spec(indptr, 'indptr'), name, to_value_type)));
    }
    /** the operator applied to a field on its source: a made field on its target */
    apply(field, name = '') { return call(() => wrap(this._h.apply(unwrap(field, 'field'), name))); }
    /** AN OPERATOR OF A DECLARED FORM (convolution, dense, add, multiply, maximum, neighbour_sum, sample_at_points, channel_map, reduce, ...): its numbers `params` and its arrays
     *  by role; its library id and linearity are its declaration's (property('library'), property('linear')). Refused: a form no operation declares */
    static function(form, source, target, params = {}, arrays = {}, name = '') {
      return call(() => wrap(M.operator_function(form, unwrap(source, 'source'), unwrap(target, 'target'), params,
        Object.fromEntries(Object.entries(arrays).map(([role, a]) => [role, spec(a, role)])), name)));
    }
  }

  // OBJECT FILES (io/include/nxr/io/classes/object_file.h; the Python face's save_object, open_object, open_object_folder, ObjectFolder): each of the four classes in
  // a Zarr group of its own, with no subject and no database. Opening reads one zarr.json (the arrays are read when first asked for).
  /** a folder of object files and its index: one row a file (path, class, id, name, content_hash, labels, kind, value_type, references); no array is read */
  class ObjectFolder {
    constructor(h) { Object.defineProperty(this, '_h', { value: h }); }
    get folder() { return call(() => this._h.folder()); }
    /** the index's rows */
    rows() { return call(() => this._h.rows()); }
    /** rows of a class ('': any) carrying every one of the grouping labels */
    list(cls = '', labels = null) { return call(() => this._h.list(cls, labels ? JSON.stringify(labels) : '')); }
    /** the index row of an object by id, else by content hash, else by name; null when the folder holds none */
    find(key) { return call(() => this._h.find(String(key))); }
    /** an object of the folder by id, content hash or name (what it names found in the folder): one instance an id while the folder is held */
    open_object(key) { return call(() => wrap(this._h.open_object(String(key)))); }
  }
  if (io) ObjectFolder.prototype.open_object_io = function (key) { return later(async () => wrap(await M.folder_open_object_io(this._h, String(key)))); };
  const saveArguments = (object, path, { embed = true, labels = null, replace = false } = {}) => [unwrap(object, 'object'), String(path), Boolean(embed), labels ? JSON.stringify(labels) : '', Boolean(replace)];
  const wrapFolder = (h) => own(new ObjectFolder(h), h);

  const compositionOf = (c) => ({
    fields: (c.fields ?? []).map((f) => unwrap(f, 'field')),
    steps: c.steps.map((s) => ({ operator: unwrap(s.operator, 'operator'), inputs: s.inputs ?? {}, output: s.output ?? '', name: s.name ?? '' })),
    held: c.held ?? [],
  });
  Object.assign(CLASSES, { dataset: Dataset, subject: Subject, manifold: Manifold, field: Field, selection: Selection, operator: Operator });
  // the generated properties and relations (the schema's columns and foreign keys, class_schema.h) as getters, as the Python face makes them
  for (const [table, C] of Object.entries(CLASSES)) {
    for (const name of M.class_property_names(table))
      if (!(name in C.prototype)) Object.defineProperty(C.prototype, name, { get() { return call(() => this._h.property(name)); } });
    for (const name of M.class_relation_names(table))
      if (!(name in C.prototype)) Object.defineProperty(C.prototype, name, { get() { return call(() => wrap(this._h.relation(name))); } });
  }

  // THE BROWSER MODULE'S ASYNCHRONOUS CALLS (web.mjs, a granted folder): the module was linked with them (src/core.cpp NXR_WEB_STORE). Only these may read or
  // write a granted folder (/granted/...): each returns a Promise while the module waits on the browser's file calls; every other call stays synchronous.
  // one at a time: while a call waits on the browser, the module's stack is suspended and no other call may change what it is changing (an operation applied
  // meanwhile is refused, `busy`); reads stay allowed
  let tail = Promise.resolve(), busy = 0;
  const later = (f) => {
    const run = tail.then(async () => { ++busy; try { return await f(); } catch (e) { throw refusal(e); } finally { --busy; } });
    tail = run.catch(() => {});
    return run;
  };
  const idle = () => { if (busy) throw new NxrError('a call to a granted folder is in progress: await it first', 'busy'); };
  if (io) {
    Dataset.prototype.subject_io = function (name_or_id) { return later(async () => wrap(await M.subject_io(this._h, name_or_id))); };
    for (const cls of ['manifold', 'field', 'selection', 'operator'])
      Subject.prototype[`${cls}_io`] = function (n) { return later(async () => wrap(await M.node_io(this._h, cls, n))); };
    /** `relations()` of an object of a granted folder: a relation (a coordinate system, a manifold, ...) may be read from it */
    Instance.prototype.relations_io = function () {
      return later(async () => {
        const out = {};
        for (const r of M.class_relation_names(this.class_name)) { const v = await M.relation_io(this._h, r); out[r] = wrap(v); }
        return out;
      });
    };
    Dataset.prototype.subjects_io = function () { return later(async () => wrapAll(await M.list_io(this._h, 'subjects'))); };
    for (const what of ['manifolds', 'fields', 'selections', 'operators'])
      Subject.prototype[`${what}_io`] = function () { return later(async () => wrapAll(await M.list_io(this._h, what))); };
    Subject.prototype.measurements_io = function (selection, measure) { return later(async () => wrap(await M.measurements_io(this._h, unwrap(selection, 'selection'), measure))); };
    Node.prototype.array_io = function (name, start, stop) { return later(async () => typedOf(await M.array_io(this._h, name, start ?? null, stop ?? null))); };
  }

  class Eigenmodes {
    constructor(h) { Object.defineProperty(this, '_h', { value: h }); handles.register(this, h); }
    get stem() { return this._h.stem(); }
    get of() { return wrap(this._h.of()); }
    get eigenvectors() { return call(() => wrap(this._h.eigenvectors())); }
    get line() { return call(() => wrap(this._h.line())); }
    get triangulation() { return call(() => wrap(this._h.triangulation())); }
    get surface() { return call(() => wrap(this._h.surface())); }
    get eigenvalues() { return call(() => wrap(this._h.eigenvalues())); }
    get kinds() { return call(() => wrap(this._h.kinds())); }
    get largest_eigenvalue() { return call(() => this._h.largest_eigenvalue()); }
    properties() { return call(() => this._h.properties()); }
    synthesis(kinds = 'exact_and_constant', normalisation = 'unit_mass') { return call(() => wrap(this._h.synthesis(kinds, normalisation))); }
    analysis(kinds = 'exact_and_constant', normalisation = 'unit_mass') { return call(() => wrap(this._h.analysis(kinds, normalisation))); }
  }

  // ── a manifold's grid and filterbank ──
  const FACTOR_METHODS = ['levels_in', 'has', 'cells', 'cell_of', 'range', 'parent', 'children', 'neighbours', 'measure', 'scale', 'level_for', 'coarser', 'finer',
    'frequency', 'span', 'seconds', 'chunk_level', 'band', 'diameter', 'occupied', 'members', 'centre', 'tree'];
  const MODE_LAST = new Set(['levels_in', 'has', 'parent', 'children', 'level_for', 'coarser', 'finer', 'chunk_level', 'band']);   // the mode is optional, last
  class FactorGrid {
    constructor(h) { Object.defineProperty(this, '_h', { value: h }); handles.register(this, h); }
    get kind() { return this._h.kind(); }
    get name() { return this._h.name(); }
    get elements() { return this._h.elements(); }
    /** every level of the tree (the dyadic mode, ratio 2) */
    get levels() { return this.levels_in(); }
    /** {count, identity, order, rank}: position k holds the stored element order[k] */
    get order() { return call(() => this._h.order()); }
  }
  for (const name of FACTOR_METHODS) {
    const arity = { levels_in: 0, has: 1, parent: 2, children: 2, level_for: 1, coarser: 1, finer: 1, chunk_level: 1, band: 1, cell_of: 1 }[name];
    FactorGrid.prototype[name] = function (...args) {
      if (MODE_LAST.has(name)) while (args.length <= arity) args.push(null);   // the mode (null: the starting one)
      if (name === 'cell_of' && args.length < 2) args.push(null);             // no element: every element's cell
      return call(() => this._h[name](...args));
    };
  }
  class ProductGrid {
    constructor(h) { Object.defineProperty(this, '_h', { value: h }); handles.register(this, h); }
    get space() { return gridOf(this._h.space()); }
    get time() { return gridOf(this._h.time()); }
    get name() { return this._h.name(); }
    cells(space_level, time_level) { return call(() => this._h.cells(space_level, time_level)); }
    code(cell) { return call(() => this._h.code(cell)); }
    neighbours(cell) { return call(() => this._h.neighbours(cell)); }
  }
  const gridOf = (h) => (h instanceof M.ProductGrid ? new ProductGrid(h) : new FactorGrid(h));

  class Filterbank {
    constructor(h) { Object.defineProperty(this, '_h', { value: h }); handles.register(this, h); }
    get size() { return this._h.size(); }
    /** each factor: its domain, its bank (graph or time) and filters */
    get factors() { return call(() => this._h.factors()); }
    /** the gains of the filters wanted (`members`: their indices; default every filter) on the product of the factors' points: [points x members] row-major */
    gains(coordinates, members = null) {
      return call(() => { const g = this._h.gains(coordinates, members === null ? null : Array.from(members.indices ?? members, Number)); return Object.defineProperties(g.data, { shape: { value: g.shape }, dtype: { value: 'float64' } }); });
    }
    /** the analysis in the spectral form: coefficients {re, im?, shape: [points, columns]} at the factors' points times each filter's gains; one block a filter wanted */
    analysis(coordinates, coefficients, members = null) {
      return call(() => this._h.analysis(coordinates, coefficients, members === null ? null : Array.from(members.indices ?? members, Number)));
    }
    /** the synthesis in the spectral form: the sum of every filter's block times its canonical dual g / sum g^2 */
    synthesis(coordinates, blocks) { return call(() => this._h.synthesis(coordinates, blocks)); }
    coverage(solved_top) { return call(() => this._h.coverage(solved_top)); }
    filters_of(atom) { return call(() => this._h.filters_of(atom)); }
    levels_of(atom) { return call(() => this._h.levels_of(atom)); }
    atom_of(filters) { return call(() => this._h.atom_of(filters)); }
    atoms_at(levels) { return call(() => this._h.atoms_at(levels)); }
  }

  // ── the session ──
  /** the screen's directions a move under the screen preset is given ({right, up, view}: three 3-vectors; the session holds no camera) */
  const screenDirections = (screen) => (screen ? { right: Array.from(screen.right, Number), up: Array.from(screen.up, Number), view: Array.from(screen.view, Number) } : {});
  const step = (part, neighbour, field) => Object.fromEntries(Object.entries({ part, neighbour, field: idOf(field) }).filter(([, v]) => v !== undefined && v !== null));
  const given = (o) => Object.fromEntries(Object.entries(o).filter(([, v]) => v !== undefined && v !== null));
  class Session {
    /** a copy of the session: `origin` its identity (a new UUIDv7 when empty), `grid_mode` {kind, ratio, grid_cell_vertices, grid_cell_samples} */
    constructor(origin = '', grid_mode = null) { Object.defineProperty(this, '_s', { value: call(() => new M.Session(origin, grid_mode)) }); handles.register(this, this._s); }
    // the operation format
    /** an operation, not applied; `gesture`: the gesture it belongs to (consecutive undoable operations of one gesture are one undo step) */
    propose(name, args = {}, gesture = '') { return { ...JSON.parse(call(() => this._s.propose(name, JSON.stringify(args)))), gesture }; }
    apply(operation) { idle(); return JSON.parse(call(() => this._s.apply(JSON.stringify(operation)))); }
    /** the operations to send for one: a move under the screen preset becomes a set_address and a set_heading every copy applies alike */
    resolve(operation) { return JSON.parse(call(() => this._s.resolve(JSON.stringify(operation)))); }
    /** propose, resolve and apply (Python's `do`, C++'s `run`): the first operation applied, or the one refused */
    run(name, args = {}, gesture = '') {
      let first = null;
      for (const op of this.resolve(this.propose(name, args, gesture))) {
        const done = this.apply(op);
        first = first ?? done;
        if (done.result !== 'applied' && done.result !== 'proposed') return done;   // a follower's operations are proposed, applied when echoed
      }
      return first;
    }
    /** a MADE object (a manifold, a field, ...) put in this copy: in play for its operations before it is stored (`store` puts it too) */
    put_made(made) { call(() => this._s.put_made(unwrap(made, 'made'))); return made; }
    /** THE DEVICE MEMORY PLAN: the bytes `device` may hold for this copy's made objects (null: no limit); a put or a budget over it is refused */
    set_device_budget(device, bytes) { call(() => this._s.set_device_budget(device, bytes === null || bytes === undefined ? -1 : Number(bytes))); }
    get device_plan() { return JSON.parse(call(() => this._s.device_plan())); }
    /** RELEASE a made object (or its id): out of the session, the state and every undo and redo step (not undoable); its device arrays' free steps run */
    release(made) { return this.run('release', { id: typeof made === 'string' ? made : made.id }); }
    /** a compute graph's run admitted on `device` before anything is uploaded (its description's bytes against the budget): {device, resident, budget, peak} */
    admit_run(device, description) { return call(() => this._s.admit_run(device, description)); }
    put_array(id, values) { call(() => this._s.put_array(id, Array.from(values, Number))); }
    // what it holds
    get origin() { return this._s.origin(); }
    get grid_mode() { return this._s.grid_mode(); }
    /** the state ($defs.session_state) */
    get state() { return JSON.parse(call(() => this._s.state())); }
    get log() { return JSON.parse(this._s.log()); }
    /** the open subject (by id or name) as this session holds it: its objects are this session's instances (null: not open here) */
    subject(key) { return call(() => wrap(this._s.subject(key))); }
    object(id) { return call(() => wrap(this._s.object(id))); }
    /** a selection's elements in play (an Int32Array), or null */
    value(id) { return call(() => this._s.value(id)); }
    /** the joint grid (space x time, a missing factor a point) the address uses on `manifold`; points go `through` [surface, vertex_channel] */
    grid(manifold, through = null) { return call(() => new ProductGrid(this._s.grid(idOf(manifold), through ? unwrap(through[0], 'through') : null, through ? Array.from(through[1], Number) : []))); }
    cell() { return call(() => this._s.cell()); }
    /** the union [start, stop) (s) of the time lines in play, each with its own origin (the clock's span when none is set); null: none */
    extent() { return JSON.parse(call(() => this._s.extent())); }
    /** the time chunk of a time-resolved field's array by the array's own chunking: `index`, or the one holding the clock's time (attributes only):
     *  {axis, chunk_samples, chunks, index (null: the time is outside the line), start, stop} */
    chunk(field, name = 'values', index = null) { return JSON.parse(call(() => this._s.chunk(idOf(field), name, index))); }
    cell_record(manifold) { return JSON.parse(call(() => this._s.cell_record(idOf(manifold)))); }
    trace_geodesic(length) { return JSON.parse(call(() => this._s.trace_geodesic(length))); }
    trace_field(steps = 1000, sense = 1) { return JSON.parse(call(() => this._s.trace_field(steps, sense))); }
    shortest_path(to) { return Int32Array.from(JSON.parse(call(() => this._s.shortest_path(to))).vertices); }
    /** every applied or refused operation, after it is logged; returns the function that unsubscribes */
    subscribe(callback) { const t = this._s.subscribe((text) => callback(JSON.parse(text))); return () => this._s.unsubscribe(t); }
    /** this copy orders the operations and writes through `handle` (nxr.open(dataset, 'write')); null: each store opens its own writer */
    be_sequencer(handle = null) { call(() => this._s.be_sequencer(handle ? handle._number() : 0)); }
    // the operations
    open_subject(dataset, subject) { return this.run('open_subject', { dataset: String(dataset), subject }); }
    // the browser module, a granted folder: the operations that read or write it, awaited (`apply_io` is `apply` bound async)
    async apply_io(operation) { return JSON.parse(await later(() => M.session_apply_io(this._s, JSON.stringify(operation)))); }
    async run_io(name, args = {}, gesture = '') {
      if (!io) throw new NxrError('this module has no asynchronous calls: run() writes its disk directly', 'unsupported');
      let first = null;
      for (const op of this.resolve(this.propose(name, args, gesture))) {
        const done = await this.apply_io(op);
        first = first ?? done;
        if (done.result !== 'applied' && done.result !== 'proposed') return done;
      }
      return first;
    }
    open_subject_io(dataset, subject) { return this.run_io('open_subject', { dataset: String(dataset), subject }); }
    store_io(made, name = null, subject = null) {
      if (typeof made !== 'string') call(() => this._s.put_made(unwrap(made, 'made')));
      return this.run_io('store', given({ id: idOf(made), name, subject }));
    }
    close_subject(subject) { return this.run('close_subject', { subject }); }
    /** `rank` (0 to 3) or a product's `bidegree` (one rank a factor, a volume x a line's [3, 1]): the cells picked are of that rank, vertices by default */
    make_selection(manifold, cells, name = null, gesture = '', rank = 0, bidegree = null) {
      const op = this.propose('make_selection', given({ manifold: idOf(manifold), name, rank: rank || null, bidegree: bidegree && bidegree.length ? bidegree : null }), gesture);
      this.put_array(op.arguments.id, cells);
      return this.apply(op);
    }
    /** the Hodge-Dirac eigensolve of a surface of one closed piece, made in the session: the made objects' ids in the result's arguments.made
     *  (line, eigenvalues, kinds, triangulation when no stored intrinsic is named, eigenvectors); options as the eigensolve definition states them */
    eigensolve(surface, options = {}) { return this.run('eigensolve', given({ surface: idOf(surface), ...options, intrinsic: options.intrinsic ? idOf(options.intrinsic) : null })); }
    /** a parametric surface made on the CPU: the cells of `domain` ({lattice: {vertices, origin, spacing, periodic: [along u, along v]}} in coordinates u v, L-M26 (a periodic axis glues its last row to its first: both a torus, one a cylinder), or {icosahedral: {subdivisions}} on the
     *  unit sphere in coordinates x y z, L-M27) with positions given by three formulas of the domain's coordinates, evaluated once; its id in the result's arguments.made.surface */
    parametric(domain, positions, coordinate_system = null, name = null) { return this.run('parametric', given({ domain, positions, coordinate_system, name })); }
    /** a SLICE of a volume made in the session: the cells with `axis` (the name of one of the volume's axes) at voxel `index`; the made ids in the result's arguments.made:
     *  first_line and second_line (the remaining factor lines, the later axis first), manifold (their product placed in millimetres: slice_of, placement) and operator
     *  (a `restriction`, L-M14, from the volume to it; run it with operations.execute to gather a field's values). The same volume, axis and index make the same ids */
    slice(volume, axis, index) { return this.run('slice', { volume: idOf(volume), axis, index }); }
    /** an affine registration of volumes (L-M28) made in the session: `moving` and `template` fields on volumes, `brain` a field on the template's lattice, and the options
     *  (levels, iterations, learning_rate, foreground, start_pitches, start_rises, head_level, max_cut); the made ids in the result's arguments.made: transition (an operator from the
     *  template volume's millimetres to the moving volume's: one affine [3 x 4]), record (a manifold of one point) and the scalar fields loss, start_pitch, start_rise, cut_fraction */
    register_affine(moving, template, brain, options = {}) { return this.run('register_affine', given({ moving: idOf(moving), template: idOf(template), brain: idOf(brain), ...options })); }
    /** what lies in a transition's from volume carried into its to volume (L-M23, L-M25) made in the session: `transition` (register_affine's), `surfaces` (surface
     *  manifolds in the from volume's millimetres) and/or `field` (a field on the from lattice) with the options interpolation (nearest or trilinear, no default), fill (0)
     *  and level (a mask: at or above it 1); the made ids in the result's arguments.made: surface_0, surface_1, ... and field, in the to volume */
    carry_by_transition(transition, surfaces = null, field = null, options = {}) {
      return this.run('carry_by_transition', given({ transition: idOf(transition), ...(surfaces ? { surfaces: surfaces.map(idOf) } : {}), ...(field ? { field: idOf(field) } : {}), ...options }));
    }
    /** a topography as a continuous map (L-M23) made in the session: the spherical spline of the values at `from` (a points manifold: the sensors) onto `to` (a surface or points
     *  manifold in the same coordinate system), as one dense operator [to cells x sensors]; options stiffness (4), legendre_terms (50), regularization (1e-5) and centre (three numbers;
     *  omitted: the sphere fitted to the sensors); the made id in the result's arguments.made: interpolation */
    interpolate_sensors(from, to, options = {}) { return this.run('interpolate_sensors', given({ from: idOf(from), to: idOf(to), ...options })); }
    /** the sphere a set of points lies on (L-M23, nxr::optimisation::fitSphere): `points` a manifold with positions; `options.cost` "geometric" (the default) or "algebraic". Nothing
     *  is made: the answer is the applied operation's `note`, the JSON {centre, radius, cost, rms_distance, unit, coordinate_system, points}, in the points' frame and unit */
    fit_sphere(points, options = {}) { return this.run('fit_sphere', given({ points: idOf(points), ...options })); }
    /** a white and pial pair repaired (L-M29) made in the session: `white` and `pial` surfaces of one topology, `gap` (above 0, no default) and the options (max_rounds and
     *  the white's smoothing fallback, smoothing_times and smoothing_rings; the flow back toward the inputs under the non-crossing barrier, share, least, step_share, tolerance, move_tolerance,
     *  max_steps, stall_steps: 0 off, else the flow also ends when the count of vertices at their inputs has not improved over that many steps; gap_within_surface: true, the gap
     *  kept within each surface too, false between the white and the pial only; band, 1e-6, relative: a pair started within it of the gap counts as at the gap and keeps it;
     *  resolution, 0: a distance below which a pair is not brought closer at all); the made ids in the result's arguments.made: white and pial (the repaired surfaces), record (a manifold of one point) and its scalar fields (the counts
     *  before and after, white_pial_crossing_before and _after, untangle_rounds, smoothing_time, smoothed_vertices, fold_time, fold_vertices, offset, steps, held, reached, mean_moved, largest_moved) */
    repair_white_pial(white, pial, gap, options = {}) { return this.run('repair_white_pial', given({ white: idOf(white), pial: idOf(pial), gap, ...options })); }
    /** the cortex's thickness (L-ME18) made in the session: `white` and `pial` surfaces of one topology and `cap` (above 0, no default); the field's id in the result's arguments.made.thickness:
     *  on the pial's vertices, the mean of the distance from each white vertex to the pial and from the pial vertex to the white, capped at `cap` */
    thickness(white, pial, cap) { return this.run('thickness', { white: idOf(white), pial: idOf(pial), cap }); }
    /** the Fourier transform of a field on a lattice (L-B01 on its three axes) made in the session: `direction` 'forward' ({field}) or 'inverse' ({spectrum, volume, read_shape}); the made
     *  ids in the result's arguments.made: forward: frequencies (a points manifold of the half spectrum's bins), spectrum (complex) and radius (|k|); inverse: values (a real field on the
     *  volume, or on the finer lattice made as `lattice` when read_shape, three counts each at least the volume's, is given) */
    lattice_fourier(direction, options = {}) {
      const { field, spectrum, volume, read_shape } = options;
      return this.run('lattice_fourier', given({ direction, field: field ? idOf(field) : null, spectrum: spectrum ? idOf(spectrum) : null, volume: volume ? idOf(volume) : null, read_shape }));
    }
    /** a bank read on a lattice (L-F02 on the frequency radius) made in the session: `spectrum` (made by lattice_fourier), the `volume` it was made from, `members` ([{shape, parameters, multiplier}]:
     *  a level each, shapes of the shared gain library), `riesz_order` (0 the band, 1 the band and its Riesz parts, 2 the Riesz transform twice) and optionally `read_shape` (a finer lattice);
     *  the made ids in the result's arguments.made: band | even, odd_0..2 | h_00, h_11, h_22, h_01, h_02, h_12 (fields [voxels x levels]), levels and noise_gain */
    lattice_bank(spectrum, volume, members, riesz_order, read_shape = null) { return this.run('lattice_bank', given({ spectrum: idOf(spectrum), volume: idOf(volume), members, riesz_order, read_shape })); }
    /** one member of the gain library applied to a field through a surface's stored eigenmodes (L-F02 through L-B05), made in the session: `field` (a scalar field on the surface's vertices,
     *  [V] or [V x channels]), `eigenvalues`, `kinds` and `eigenvectors` (an eigensolve's made objects), `mass` (the vertex mass: exterior_calculus's hodge0 of the same triangulation), `shape`
     *  (a real shape of lambda of the gain library) and its `parameters`; the analysis onto the exact modes and the constant, the gain at each eigenvalue and the synthesis are ONE
     *  composed application on the coefficients; arguments.made.filtered is a field on the same surface */
    eigenmode_gain(field, eigenvalues, kinds, eigenvectors, mass, shape, parameters = {}) { return this.run('eigenmode_gain', { field: idOf(field), eigenvalues: idOf(eigenvalues), kinds: idOf(kinds), eigenvectors: idOf(eigenvectors), mass: idOf(mass), shape, parameters }); }
    /** a field of random values on a manifold's cells of `rank` (default 0), L-C04: `seed` (a whole number) and `distribution` ('normal' with mean 0 and standard_deviation 1, or 'uniform' with low 0 and
     *  high 1; stated in `options`) have no default; the same seed and distribution make the same values in every copy; arguments.made.noise */
    noise_field(manifold, seed, distribution, options = {}) { return this.run('noise_field', given({ manifold: idOf(manifold), seed, distribution, ...options })); }
    /** a field that is `amplitude` (default 1) at the cell `cell` (no default) of the manifold's cells of `rank` (default 0) and 0 elsewhere, L-C04; arguments.made.delta */
    delta_field(manifold, cell, options = {}) { return this.run('delta_field', given({ manifold: idOf(manifold), cell, ...options })); }
    recording_spectrum(field, samples_a_chunk, overlap_samples, transform_samples, options = {}) { return this.run('recording_spectrum', given({ field: idOf(field), samples_a_chunk, overlap_samples, transform_samples, ...options })); }
    filterbank_analysis(spectrum, bands, shape, decimation, options = {}) { return this.run('filterbank_analysis', given({ spectrum: idOf(spectrum), bands, shape, decimation, ...options })); }
    /** the eigen-decomposition of a symmetric 3 x 3 field (L-P12) at every voxel and level: the six components as fields; arguments.made: largest, middle, smallest, direction_0..2 */
    lattice_symmetric_eigen(h_00, h_11, h_22, h_01, h_02, h_12) { return this.run('lattice_symmetric_eigen', { h_00: idOf(h_00), h_11: idOf(h_11), h_22: idOf(h_22), h_01: idOf(h_01), h_02: idOf(h_02), h_12: idOf(h_12) }); }
    /** the best level of a bank (L-P13) at every voxel: `score` [voxels x levels], `level_values`, `logarithmic` (no default); arguments.made: best, level (refined), index */
    lattice_argmax_levels(score, level_values, logarithmic) { return this.run('lattice_argmax_levels', { score: idOf(score), level_values, logarithmic }); }
    /** the monogenic signal (L-T02 on a lattice) of a bank's order-1 read; arguments.made: amplitude, phase, orientation_0..2 */
    lattice_monogenic(even, odd_0, odd_1, odd_2) { return this.run('lattice_monogenic', { even: idOf(even), odd_0: idOf(odd_0), odd_1: idOf(odd_1), odd_2: idOf(odd_2) }); }
    lattice_clip(field, level) { return this.run('lattice_clip', { field: idOf(field), level }); }
    /** a cross-spectrum as a field on M x M held as its draws (L-M40); arguments.made: spectrum */
    cross_spectrum(draws, right_draws = null) { return this.run('cross_spectrum', given({ draws: idOf(draws), right_draws: right_draws === null ? undefined : idOf(right_draws) })); }
    /** the swap of the two factors (L-E14); arguments.made: swapped */
    product_swap(spectrum) { return this.run('product_swap', { spectrum: idOf(spectrum) }); }
    /** the pullback to the diagonal (L-M41); arguments.made: power */
    diagonal_pullback(spectrum) { return this.run('diagonal_pullback', { spectrum: idOf(spectrum) }); }
    /** the phase current on the factor's named edges (L-D12); arguments.made: current */
    phase_current(spectrum, interpolation, triangulation) { return this.run('phase_current', interpolation === undefined ? { spectrum: idOf(spectrum) } : { spectrum: idOf(spectrum), interpolation: idOf(interpolation), triangulation: idOf(triangulation) }); }
    /** the standing part Re C of a cross-spectrum analysed apart (L-M04): its leading patterns and their shares, and the standing and travelling parts' energies; arguments.made: patterns, pattern_numbers, eigenvalues, shares, parts, energies, balance, events, event_energies, event_balance, sums, travelling_energies */
    standing_patterns(spectrum, count) { return this.run('standing_patterns', { spectrum: idOf(spectrum), count }); }
    flow_split(current, surface, eigenvalues, kinds, eigenvectors, options = {}) { return this.run('flow_split', { current: idOf(current), surface: idOf(surface), eigenvalues: idOf(eigenvalues), kinds: idOf(kinds), eigenvectors: idOf(eigenvectors), ...options }); }
    /** the spectrum at the pairs within `rings` edges of the diagonal (L-M42); arguments.made: pairs, values */
    near_diagonal(spectrum, rings) { return this.run('near_diagonal', { spectrum: idOf(spectrum), rings }); }
    /** a separable gain on the cells (L-E15); arguments.made: gained */
    product_gain(spectrum, left_gain, right_gain) { return this.run('product_gain', { spectrum: idOf(spectrum), left_gain: idOf(left_gain), right_gain: idOf(right_gain) }); }
    /** the product Laplacian of a spectrum on a line of eigenmodes (L-E13); arguments.made: laplacian */
    product_laplacian(spectrum, eigenvalues) { return this.run('product_laplacian', { spectrum: idOf(spectrum), eigenvalues: idOf(eigenvalues) }); }
    /** the product complex of points, line and surface manifolds (L-M40); arguments.made: degrees, cells, betti, residual */
    product_complex(factors) { return this.run('product_complex', { factors: factors.map(idOf) }); }
    /** a bin or a band of a cross-spectrum on M x M x F, read from its draws (L-E15): band = { bin } | { gains } | { shape, parameters }; arguments.made: band */
    // with `member` the first argument is a filterbank analysis's coefficients (the band's own time cells), else a recording's spectrum (its bins)
    cross_spectrum_band(spectrum, band) { return this.run('cross_spectrum_band', { [band.member !== undefined ? 'coefficients' : 'spectrum']: idOf(spectrum), ...band }); }
    mode_power(spectrum, interpolation, eigenvalues, kinds, eigenvectors, mass) { return this.run('mode_power', { spectrum: idOf(spectrum), interpolation: idOf(interpolation), eigenvalues: idOf(eigenvalues), kinds: idOf(kinds), eigenvectors: idOf(eigenvectors), mass: idOf(mass) }); }
    sheet_position(even, odd_0, odd_1, odd_2, noise_volume, members, numbers) { return this.run('sheet_position', { even: idOf(even), odd_0: idOf(odd_0), odd_1: idOf(odd_1), odd_2: idOf(odd_2), noise_volume: idOf(noise_volume), members, ...numbers }); }
    sheet_width(position, normal_0, normal_1, normal_2, largest, lowpass, numbers) { return this.run('sheet_width', { position: idOf(position), normal_0: idOf(normal_0), normal_1: idOf(normal_1), normal_2: idOf(normal_2), largest: idOf(largest), lowpass: idOf(lowpass), ...numbers }); }
    /** a manifold's Betti numbers (L-ME19: pieces, independent loops, cavities, over the field with two elements) found on request and kept as its rows; `options.boundary` the operator
     *  of cells 1 to 2 of a surface whose edges are named by an operator (an intrinsic triangulation). A manifold with rows is answered from them, reading no array. The applied
     *  operation's `note` is the JSON {betti, euler_characteristic} */
    homology(manifold, options = {}) { return this.run('homology', given({ manifold: idOf(manifold), boundary: options.boundary ? idOf(options.boundary) : null })); }
    /** the Betti numbers of a mask (L-ME19): `field` one channel on a volume and `threshold` (no default), the voxels above it as closed cubes; made as a record (arguments.made.record,
     *  a manifold of one point, with the scalar fields b0, b1, b2); the `note` of the applied operation is the JSON {betti, euler_characteristic} */
    homology_of_mask(field, threshold) { return this.run('homology', { field: idOf(field), threshold }); }
    /** nested closed surfaces repaired (L-M29) made in the session: `shells` (at least two surface manifolds, innermost first, each with its own faces), `gap` (above 0, no default: a number for every pair or a
     *  list with one for each) and the options (max_rounds, max_passes); the made ids in the result's arguments.made: shell_0, shell_1, ... (the repaired surfaces) and record (a manifold of one point) with
     *  its scalar fields (passes, settled, and self_crossing, crossing, nesting_violations, within_gap, least_gap before and after) */
    repair_shells(shells, gap, options = {}) { return this.run('repair_shells', given({ shells: shells.map(idOf), gap, ...options })); }
    /** nested closed surfaces checked (L-M29) made in the session: the same `shells` and `gap`, nothing moved; the made record's scalar fields (shell_i_closed, _b0, _b1, _b2, _self_crossing, _boundary_edges,
     *  _nonmanifold_edges; pair_k_crossing, _inner_not_inside, _outer_not_outside, _within_gap, _vertex_gap, _least_gap) */
    check_shells(shells, gap) { return this.run('check_shells', given({ shells: shells.map(idOf), gap })); }
    /** the exterior calculus of a surface made in the session: its operator mesh and d0, d1, the Hodge stars as sparse operators (ids in arguments.made) */
    exterior_calculus(surface, options = {}) { return this.run('exterior_calculus', given({ surface: idOf(surface), ...options })); }
    /** a manifold's filterbank design made in the session: each member's gains a diagonal operator on the spectral points (`lines`: an eigenvalues field
     *  or a frequency line a factor); the filters' ids in the result's arguments.made (filter_<member>; a product's points: on) */
    filterbank_design(manifold, lines, options = {}) { return this.run('filterbank_design', given({ manifold: idOf(manifold), lines: lines.map(idOf), ...options })); }
    combine(how, first, second, name = null, gesture = '') { return this.run('combine_selections', given({ how, first, second, name }), gesture); }
    select(id = null) { return this.run('select', { id }); }
    /** store a made object under its id: a selection made in the session (its id), or a MADE object (its made inputs stored with it first) */
    store(made, name = null, subject = null) {
      if (typeof made !== 'string') call(() => this._s.put_made(unwrap(made, 'made')));
      return this.run('store', given({ id: idOf(made), name, subject }));
    }
    set_address(manifold, { vertex, space_level, time_level, time_cell } = {}) { return this.run('set_address', given({ manifold: idOf(manifold), vertex, space_level, time_level, time_cell })); }
    set_grid_mode(kind = 'dyadic', ratio = 2, grid_cell_vertices = 0, grid_cell_samples = 0) { return this.run('set_grid_mode', { kind, ratio, grid_cell_vertices, grid_cell_samples }); }
    store_grid_tree(manifold) { return this.run('store_grid_tree', { manifold: idOf(manifold) }); }
    coarser(part) { return this.run('address_coarser', { part }); }
    finer(part) { return this.run('address_finer', { part }); }
    move(part, cell) { return this.run('address_move', { part, cell }); }
    level(part, level) { return this.run('address_level', { part, level }); }
    seek(time) { return this.run('seek', { time }); }
    set_rate(rate) { return this.run('set_rate', { rate }); }
    play() { return this.run('play'); }
    pause(time = null) { return this.run('pause', given({ time })); }
    set_loop(on) { return this.run('set_loop', { on: !!on }); }
    set_span(span = null) { return this.run('set_span', { span }); }
    set_clip_span(span = null) { return this.run('set_clip_span', { span }); }
    /** the address's time cell moved to the cell holding the span's centre (a cell picked on a time ruler); the cursor stays; null: back to the cursor's cell */
    set_cell_span(span = null) { return this.run('set_cell_span', { span }); }
    set_navigation_preset(preset, field = null, threshold = null, screen = null) { return this.run('set_navigation_preset', given({ preset, field: idOf(field), threshold, ...screenDirections(screen) })); }
    set_heading(angle) { return this.run('set_heading', { angle }); }
    turn_left(screen = null) { return this.run('turn_left', screenDirections(screen)); }
    turn_right(screen = null) { return this.run('turn_right', screenDirections(screen)); }
    step_forward(part = null, neighbour = null, field = null, screen = null) { return this.run('step_forward', { ...step(part, neighbour, field), ...screenDirections(screen) }); }
    step_backward(part = null, neighbour = null, field = null, screen = null) { return this.run('step_backward', { ...step(part, neighbour, field), ...screenDirections(screen) }); }
    // the display layers
    /** kind field, selection, labelling (`object`), grid (`manifold`, `level`), surface (`manifold`), address or heading; on top unless `index` */
    add_display_layer(kind, { object = null, manifold = null, level = null, name, looks, slots, opacity, mask, index, params, gesture = '' } = {}) {
      return this.run('add_display_layer', { shows: { kind, object: idOf(object), manifold: idOf(manifold), level }, ...given({ name, looks, slots, opacity, mask: idOf(mask), index, params }) }, gesture);
    }
    remove_display_layer(id, gesture = '') { return this.run('remove_display_layer', { id }, gesture); }
    /** any of name, opacity, mask (null: none), shows */
    update_display_layer(id, changes = {}, gesture = '') { return this.run('update_display_layer', { id, ...Object.fromEntries(Object.entries(changes).map(([k, v]) => [k, k === 'mask' ? idOf(v) : v])) }, gesture); }
    set_visible(id, visible, gesture = '') { return this.run('set_visible', { id, visible: !!visible }, gesture); }
    move_display_layer(id, index, gesture = '') { return this.run('move_display_layer', { id, index }, gesture); }
    /** merge `look`'s keys into the look of `form` (a field's form id; null for every other kind's one look) */
    set_look(id, look, form = null, gesture = '') { return this.run('set_look', given({ id, look, form }), gesture); }
    set_slot(id, slot, form, gesture = '') { return this.run('set_slot', { id, slot, form }, gesture); }
    set_active_display_layer(id = null) { return this.run('set_active_display_layer', { id }); }
    /** `gesture`: the gesture the undo opens — later operations carrying it change the restored present in place and keep the redo */
    undo(gesture = '') { return this.run('undo', {}, gesture); }
    redo(gesture = '') { return this.run('redo', {}, gesture); }
    /** the undo steps kept (default 200; 0: no limit); a new step past it drops the oldest. Every copy of a session uses the same limit */
    get history_limit() { return this._s.history_limit(); }
    set history_limit(limit) { call(() => this._s.set_history_limit(limit)); }
  }

  // ── THE REPLICA PROTOCOL (src/core.cpp over nxr/session/replica.h; docs/specs/2026-12-12-replica-protocol.md): copies of a session kept identical by
  // messages over a transport. A transport is `send(structured, buffers)` and the messages it hands in; nothing here knows what carries them. ──
  /** a transport from the host's `send(structured: object, buffers: Uint8Array[])`; the host calls `receive(structured, buffers)` for each message that
   *  arrives and `closed()` when the link goes down */
  function transport(send) {
    const t = call(() => M.transport((text, buffers) => send(JSON.parse(text), buffers)));
    return own(face(t), t);
  }
  const face = (t) => ({
    _t: t,
    receive(structured, buffers = []) { call(() => t.receive(typeof structured === 'string' ? structured : JSON.stringify(structured), buffers)); },
    /** the browser module with a granted folder: `receive` where answering may read the folder (a Promise, in order with the other `_io` calls) */
    receive_io(structured, buffers = []) { return later(() => M.transport_receive_io(t, typeof structured === 'string' ? structured : JSON.stringify(structured), buffers)); },
    closed() { call(() => t.closed()); },
    get open() { return t.open(); },
  });
  /** two ends in one JavaScript realm (tests): what one end sends waits until `pump()` delivers it, in order, at the other */
  function loopback() {
    const l = call(() => M.loopback());
    const a = l.a(), b = l.b();
    return own({ a: own(face(a), a), b: own(face(b), b), pump: () => call(() => l.pump()), close: () => call(() => l.close()) }, l);
  }
  /** a MessagePort (a worker's, a MessageChannel's, a window's through a channel) as a transport: the buffers are TRANSFERRED (each message's own copies) */
  function message_port(port) {
    const t = transport((structured, buffers) => port.postMessage({ structured, buffers }, buffers.map((b) => b.buffer)));
    // with a folder granted, answering may read it: handed in through the asynchronous call, one message at a time in arrival order (`later`)
    port.onmessage = (e) => (io && M.nxrGranted?.size ? t.receive_io(e.data.structured, e.data.buffers) : t.receive(e.data.structured, e.data.buffers));
    port.addEventListener?.('close', () => t.closed());
    return t;
  }
  /** what a reply's buffer holds, as a typed array with its shape and dtype (the follower's memory: nxr.array) */
  function reply_array(structured, buffers) {
    const T = TYPED[structured.dtype];
    const b = buffers[0];
    return array(new T(b.buffer, b.byteOffset, b.byteLength / T.BYTES_PER_ELEMENT), structured.shape, structured.dtype);
  }
  class Replica {
    /** `session` kept identical with the other copies: role 'sequencer' (orders and echoes the operations) or 'follower' (its operations are proposed and
     *  applied when echoed: its methods return the operation with result 'proposed'). `datasets: false`: a follower that reads no dataset (a browser
     *  with no folder): its sequencer sends it the rows of what comes into play; its arrays are read through the sequencer */
    constructor(session, role = 'follower', { datasets = true } = {}) {
      if (role !== 'sequencer' && role !== 'follower') throw invalid(`a replica is a sequencer or a follower, not '${role}'`);
      Object.defineProperty(this, '_r', { value: call(() => new M.Replica(session._s, role, !!datasets)) });
      Object.defineProperty(this, 'session', { value: session });
      own(this, this._r);
    }
    connect(transport) { call(() => this._r.connect(transport._t)); }
    /** an object's array (a region [start, stop) per axis): a follower's through its sequencer; a sequencer's of what a copy that joined made and holds
     *  (a result computed on its device): {structured, buffers, array} */
    read(object, name, { start = [], stop = [] } = {}) { return this.#ask((done) => this._r.read(idOf(object), name, start, stop, done)); }
    /** a follower: a field's values at joint grid cells [[space cell, time cell], ...] of the levels given, each cell's elements in the grid's order (`counts`) */
    read_cells(field, space_level, time_level, cells, name = 'values') { return this.#ask((done) => this._r.read_cells(idOf(field), space_level, time_level, cells, done, name)); }
    /** a follower: time chunk `index` of a field's array (Session.chunk), read through the sequencer, which keeps the last chunks read resident:
     *  {structured (start, stop, chunk, resident), buffers, array} */
    read_chunk(field, index, name = 'values') { return this.#ask((done) => this._r.read_chunk(idOf(field), name, index, done)); }
    /** a sequencer: the chunks it keeps resident (default 4; 0: none) */
    get resident_chunks() { return this._r.resident_chunks(); }
    set resident_chunks(n) { call(() => this._r.set_resident_chunks(n)); }
    /** a follower: this copy HOLDS a stored object's array in `source`, the GPU source (nxr.device(...): the buffer an executor filled with what `read`
     *  gave). Its dtype and shape are the ones described; from then on the array reads back from there, by region, and the device plan counts it */
    hold(object, name, source) { call(() => this._r.hold(idOf(object), name, spec(source, 'source'))); }
    #ask(send) {
      return new Promise((resolve, reject) => call(() => send((text, buffers) => {
        const structured = JSON.parse(text);
        if (structured.kind === 'refused') reject(new NxrError(structured.reason, 'refused'));
        else resolve({ structured, buffers, array: reply_array(structured, buffers) });
      })));
    }
    get role() { return this._r.role(); }
    get connected() { return this._r.connected(); }
    /** '' while this copy agrees with its sequencer; else what differed */
    get diverged() { return this._r.diverged(); }
    get refusals() { return JSON.parse(this._r.refusals()); }
  }

  // THE GRANTED FOLDERS (the browser module): a folder the user granted (File System Access) or navigator.storage.getDirectory(), mounted at
  // /granted/<n> (js/granted.lib.js); io reads and writes it through the `_io` calls. A grant to write takes the Web Lock `nxr-writer:<folder name>`
  // while it is held: one page of this origin writes a folder at a time (a second grant is read only, and says why); with it held, a `.writer.lock`
  // another page left (its host `browser:...`) is removed. Native writers never take a browser's lock (its host matches no machine).
  function granted() {
    globalThis.__nxrPageToken ??= Math.random().toString(36).slice(2, 10);   // this page's lock host: browser:<token> (io/src/writer_lock.cpp)
    let next = 1;
    /** mount `handle` at /granted/<n>: {root, mode, reason, release()}; `mode` 'write' takes the folder's Web Lock (held elsewhere: 'read', `reason` says why) */
    async function grant(handle, { mode = 'write' } = {}) {
      if (typeof handle?.getDirectoryHandle !== 'function') throw invalid('grant: a folder handle (FileSystemDirectoryHandle)');
      const name = String(next++);
      (M.nxrGranted ??= new Map()).set(name, handle);
      const root = `${await later(() => M.mount_granted())}/${name}`;
      let release = async () => {}, reason = mode === 'write' && !globalThis.navigator?.locks ? 'writing to a folder needs the Web Locks API, which this browser lacks' : null;
      if (mode === 'write' && !reason && handle.queryPermission && (await handle.queryPermission({ mode: 'readwrite' })) !== 'granted') reason = 'write access to the folder was not granted';
      if (mode === 'write' && !reason) {
        const unlock = await new Promise((resolve) => {
          navigator.locks.request(`nxr-writer:${handle.name}`, { ifAvailable: true }, (lock) => (lock ? new Promise((done) => resolve(done)) : resolve(null)));
        });
        if (!unlock) reason = `another page of this site is writing ${handle.name}`;
        else {
          release = async () => unlock();
          try {   // a lock another page left (its page is gone: no live page of the origin holds the Web Lock now)
            const left = JSON.parse(await (await (await handle.getFileHandle('.writer.lock')).getFile()).text());
            if (String(left.host).startsWith('browser:') && left.host !== `browser:${globalThis.__nxrPageToken}`) await handle.removeEntry('.writer.lock');
          } catch { /* none, or not a browser's: io decides */ }
        }
      }
      return { root, mode: reason ? 'read' : mode, reason, release };
    }
    return {
      grant,
      /** a dataset (a catalogue of subject packages) at `folder` in a granted folder */
      create_dataset: (folder) => later(async () => JSON.parse(await M.create_dataset_io(String(folder)))),
      create_subject: (folder, name) => later(async () => JSON.parse(await M.create_subject_io(String(folder), String(name)))),
      /** a dataset opened once: 'write' takes its writer lock until `close()`; `Session.be_sequencer(handle)` stores through it */
      open_handle: async (folder, mode = 'write') => {
        const id = await later(() => M.open_handle_io(String(folder), mode));
        return { _number: () => id, close: () => later(() => M.close_handle_io(id)) };
      },
    };
  }

  return {
    Session, Replica, transport, loopback, message_port, Dataset, Subject, Manifold, Field, Selection, Operator, Eigenmodes, FactorGrid, ProductGrid, Filterbank,
    /** open a dataset read only (no lock, nothing written): a Dataset */
    open_dataset: (folder) => call(() => wrap(M.open_dataset(String(folder)))),
    /** the browser module: open a dataset in a granted folder read only (a Promise) */
    open_dataset_io: (folder) => later(async () => wrap(await M.open_dataset_io(String(folder)))),
    /** save a manifold, field, selection or operator to an object file at `path` (a Zarr group; its rows in zarr.json, its arrays beside them); what it relates to is
     *  embedded unless `embed` is false; `labels` {name: text} group it in an index; an existing file is refused unless `replace`. The folder's `index.json` (the listing a
     *  read-only store over HTTP reads) is rewritten. Returns the file's attributes (`nxr_object`) */
    save_object: (object, path, options) => call(() => M.save_object(...saveArguments(object, path, options))),
    /** open an object file alone: the object made from its rows, its arrays read from the file when first read */
    open_object: (path) => call(() => wrap(M.open_object(String(path)))),
    /** open a folder of object files: its index (each file's zarr.json only, no array read) */
    open_object_folder: (folder) => call(() => wrapFolder(M.open_object_folder(String(folder)))),
    ...(io ? {
      /** the browser module, a granted folder or an HTTP store: the same calls, each a Promise */
      save_object_io: (object, path, options) => later(async () => await M.save_object_io(...saveArguments(object, path, options))),
      open_object_io: (path) => later(async () => wrap(await M.open_object_io(String(path)))),
      open_object_folder_io: (folder) => later(async () => wrapFolder(await M.open_object_folder_io(String(folder)))),
    } : {}),
    ObjectFolder,
    /** the manifold (or stored selection) made by the product a x b: the stored one when the stored factors have one, else a MADE product */
    product: (a, b) => call(() => wrap(M.product(unwrap(a, 'a'), unwrap(b, 'b')))),
    /** the factors of a manifold (selection) made by a product */
    factor: (made) => call(() => wrapAll(M.factor(unwrap(made, 'made')))),
    array, alloc, device,
    /** THE ONE DESCRIPTION ($defs.description): a composition {fields: [Field], steps: [{operator, inputs, output, name}], held} of Operators applied to
     *  Fields, its fields checked from attributes (check_fits) or its document (describe); two linear Operators as one (compose) */
    operations: {
      check_fits: (c) => call(() => M.session_check_fits(compositionOf(c))),
      describe: (c) => call(() => M.session_describe(compositionOf(c))),
      /** the document and the arrays no object handed in holds: those of the Operators describe composed, by the id the document names them with
       *  ("<composed operator id>/<role>"), each a typed array (copied); every other array the document names is its object's own */
      described: (c) => call(() => {
        const r = M.session_described(compositionOf(c));
        return { document: r.document, arrays: Object.fromEntries(Object.entries(r.arrays).map(([id, a]) => [id, typedOf(a)])) };
      }),
      /** the composition run by the C++ engine (planned by check_fits and describe first): its held outputs by id, each a made Field, or for a threshold the
       *  Selection of the cells it keeps; a form the C++ engine does not run is refused */
      execute: (c) => call(() => Object.fromEntries(Object.entries(M.session_execute(compositionOf(c))).map(([id, h]) => [id, wrap(h)]))),
      compose: (outer, inner, name = '') => call(() => wrap(M.operations_compose(unwrap(outer, 'outer'), unwrap(inner, 'inner'), name))),
      /** a convolution's output volume made from its input volume (the shape torch gives, each output voxel placed where its window is centred): the to manifold
       *  a convolution's check_fits accepts */
      convolution_grid: (input, kernel, stride = 1, pad = 0, transpose = false, name = '', id = '') =>
        call(() => wrap(M.session_convolution_grid(unwrap(input, 'input'), Number(kernel), Number(stride), Number(pad), Boolean(transpose), String(name), String(id)))),
    },
    cannotWrite,
    ...(io ? granted() : {}),
  };
}
