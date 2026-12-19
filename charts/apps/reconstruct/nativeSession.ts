/**
 * THE PAGE'S HANDLE ON THE NATIVE SESSION (`serve.py`): the core's session on the machine, for the steps the browser cannot run yet. A face: each call names a
 * session operation, a pipeline or an object, and returns what the core answered. Nothing here computes; arrays come back in their own dtype and shape.
 */

/* eslint-disable @typescript-eslint/no-explicit-any */
export interface Described {
  id: string
  name: string
  class: string
  role?: string
  properties: Record<string, any>
  arrays: { name: string; shape: number[]; dtype: string }[]
  manifold?: string
  from_manifold?: string
  to_manifold?: string
  /** an object of a folder of object files: the file it is in (relative to the folder), and whether it is embedded in another object's file */
  file?: string | null
  embedded?: boolean
  /** why the object cannot be opened (its file names an object that is not in the folder); no view opens it */
  missing?: string
}

/** a container's objects, listed from their rows (no array read) */
export interface ContainerObjects { manifolds: Described[]; fields: Described[]; operators: Described[]; selections: Described[] }

/** where a container's objects and arrays come from: the native session, or the page's own session (runtime.ts) */
export interface ObjectSource {
  open(container: string): Promise<void>
  objects(container: string): Promise<ContainerObjects>
  array(id: string, name: string): Promise<NativeArray>
}

export interface NativeArray { values: Float32Array | Float64Array | Int32Array | Int16Array | Uint8Array | BigInt64Array; shape: number[]; dtype: string }

const TYPED: Record<string, any> = { float32: Float32Array, float64: Float64Array, int32: Int32Array, int16: Int16Array, uint8: Uint8Array, int64: BigInt64Array }

export class NativeSession implements ObjectSource {
  constructor(readonly base = '') {}

  async #call(path: string, body?: unknown): Promise<any> {
    const response = await fetch(this.base + path, body === undefined ? undefined : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
    const answer = await response.json()
    if (!response.ok) throw new Error(answer.error ?? `${path}: ${response.status}`)
    return answer
  }

  state(): Promise<{ data: string; containers: string[]; files: string[]; templates: string[]; package: { name: string; version: string; content_hash: string } | null }> { return this.#call('/api/state') }

  /** a folder of object files (a path on the machine of the native session) opened as a container; its name */
  async openFolder(path: string): Promise<string> { return (await this.#call('/api/objectfolder', { path })).container }

  /** an object in play saved to an object file by the core (`save_object`); refused with the core's reason */
  saveObject(id: string, path: string, options: { embed?: boolean; replace?: boolean; labels?: Record<string, string> } = {}): Promise<{ saved: string; content_hash: string; id: string }> {
    return this.#call('/api/saveobject', { id, path, ...options })
  }

  /** the objects of a container (a package of the dataset), listed from their rows */
  objects(container: string): Promise<ContainerObjects> {
    return this.#call(`/api/objects?container=${encodeURIComponent(container)}`)
  }

  object(id: string): Promise<Described> { return this.#call(`/api/object?id=${encodeURIComponent(id)}`) }

  /** one object of an open container by its class and name, from its row (the container's other objects are not listed) */
  named(container: string, cls: 'manifold' | 'field' | 'operator' | 'selection', name: string): Promise<Described> {
    return this.#call(`/api/named?container=${encodeURIComponent(container)}&class=${cls}&name=${encodeURIComponent(name)}`)
  }

  /** a session operation (propose, resolve, apply); refused with the core's reason */
  async do(operation: string, args: Record<string, unknown>): Promise<{ applied: any; made: Described[]; seconds: number }> {
    const out = await this.#call('/api/do', { operation, arguments: args })
    if (out.applied?.result !== 'applied') throw new Error(`${operation}: ${out.applied?.reason ?? out.applied?.result ?? 'refused'}`)
    return out
  }

  /** a container opened in the native session (one already open is kept as it is; a folder of object files is open once listed) */
  async open(container: string): Promise<void> {
    const state = await this.state()
    if (state.files.includes(container)) return
    try { await this.do('open_subject', { dataset: state.data, subject: container }) } catch (e) { if (!/open already/.test(String(e))) throw e }
  }

  /** a named pipeline run by the session on an open subject */
  pipeline(subject: string, pipeline: string, parameters: Record<string, unknown>, references: string[] = []):
    Promise<{ outputs: Record<string, Described>; computed: string[]; found: string[]; seconds: number }> {
    return this.#call('/api/pipeline', { subject, pipeline, parameters, references })
  }

  /** a made surface: the rows [start, stop) of the field `positions` on the faces of the surface `faces` */
  surface(name: string, positions: string, start: number, stop: number, faces: string, coordinateSystem?: { name: string; unit: string }): Promise<{ made: Described[] }> {
    return this.#call('/api/surface', { name, positions, start, stop, faces, coordinate_system: coordinateSystem })
  }

  store(id: string, name: string, subject: string): Promise<{ applied: any }> { return this.#call('/api/store', { id, name, subject }) }

  /** A STORED COMPOSITION DESCRIBED BY THE CORE for an engine in the page: the definition read, the bindings made from the registration's transition (`moving`, `transition`)
   *  and the run's own `bindings`, the composition made, checked and described. The arrays and input fields it names are read by id with `described`, then released.
   *  With `outputs` (the held outputs' roles), a transition and no `bindings`: `made`, the ids the native run gives those outputs (derived), to bring the values back under */
  describeStored(args: { subject: string; composition: string; inputs: Record<string, string>; moving?: string; transition?: string; bindings?: Record<string, unknown>; outputs?: string[] }):
    Promise<{ key: string; description: any; arrays: { id: string; dtype: string; shape: number[] }[]; inputs: { id: string; dtype: string; shape: number[] }[]; seconds: number;
      made?: Record<string, string> }> {
    return this.#call('/api/describe', args)
  }

  /** an array or input field of a description, by the id the description names it with */
  described(key: string, id: string): Promise<NativeArray> { return this.#bytes(`/api/described?key=${encodeURIComponent(key)}&id=${encodeURIComponent(id)}`, `${id} of ${key}`) }

  /** a description's values let go in the native session */
  release(key: string): Promise<{ released: string }> { return this.#call('/api/release', { key }) }

  /** a MADE field on the manifold `manifold` (in play in the native session) from values an engine in the page computed, [cells x channels] float32; `id` its derived id
   *  (describeStored's `made`): the field already in play under it, when there is one, so what was made from it is found */
  async fieldFromValues(manifold: string, name: string, values: Float32Array, channels: number, valueType: string, id?: string): Promise<{ made: Described[] }> {
    const q = `/api/fieldvalues?manifold=${encodeURIComponent(manifold)}&name=${encodeURIComponent(name)}&channels=${channels}&value_type=${encodeURIComponent(valueType)}`
      + (id ? `&id=${encodeURIComponent(id)}` : '')
    const response = await fetch(this.base + q, { method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: values as Float32Array<ArrayBuffer> })
    const answer = await response.json()
    if (!response.ok) throw new Error(answer.error ?? `fieldvalues: ${response.status}`)
    return answer
  }

  async array(id: string, name: string, region?: [number, number]): Promise<NativeArray> {
    const q = `/api/array?id=${encodeURIComponent(id)}&name=${encodeURIComponent(name)}${region ? `&start=${region[0]}&stop=${region[1]}` : ''}`
    return this.#bytes(q, `array ${name} of ${id}`)
  }

  async #bytes(q: string, what: string): Promise<NativeArray> {
    const response = await fetch(this.base + q)
    if (!response.ok) throw new Error((await response.json()).error)
    const dtype = response.headers.get('X-Dtype')!, shape = JSON.parse(response.headers.get('X-Shape')!) as number[]
    const Typed = TYPED[dtype]
    if (!Typed) throw new Error(`${what}: dtype ${dtype} is not read by the page`)
    return { values: new Typed(await response.arrayBuffer()), shape, dtype }
  }
}
