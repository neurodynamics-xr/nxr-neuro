/**
 * THE TSL ENGINE: runs the core's DESCRIBED operator (nxr-neuro `session/describe.h`, the schema's `$defs.linear_description`) through three's TSL on the
 * renderer the charts draw with. The core describes; this executes; nothing here knows an analysis. It shares no buffer,
 * device or code with the WGSL engine: that one is the parity reference, written apart.
 *
 *   LOAD      every array uploaded ONCE by id and kept on the renderer across runs and descriptions (float64 → float32; complex as vec2; indices int32);
 *             every intermediate buffer and compute node made once (the sizes are static). `uploads` counts array uploads.
 *   UNIFORMS  an operator's own parameters (a filter's centre and width) and the run a selection reads (its start) are TSL uniforms by the
 *             description's names: `set(name, value)` writes the uniform's value, nothing is rebuilt or uploaded (`uniformWrites` counts them).
 *   RUN       one `renderer.compute` over the pass list: every pass one dispatch, a thread an output (a gather). A block is complex (vec2), column-major
 *             [rows × columns]; a vector on a product has the first factor fastest, as the core's Kronecker. A real input is read as (x, 0) where it lies.
 *   RESULT    a storage buffer that stays on the device: float [n] on a real codomain (the real parts, one last pass), vec2 [n] otherwise. It IS the
 *             result field's array: a chart reads `result.node` (or its attribute) with no copy. `read()` copies it back only when asked (`reads` counts).
 *
 * Forms and their cost (m codomain size, k domain size, c columns; one dispatch each unless said):
 *   diagonal, filter (NC-007, NC-030)                     O(k c)
 *   restriction, embedding (NC-008, NC-009)               O(m c); a run (start a uniform) or members (an index gather; an embedding's inverse made once)
 *   dense (NC-005), mode_analysis/synthesis (NC-027/028)  O(m k c), a thread an output sums its row
 *   sparse, compressed rows (NC-006)                      O(nnz c), a thread a row
 *   composition (NC-015)                                  the sum of its parts
 *   fourier, inverse_fourier (NC-024)                     O(N log N c) in log2 N radix-2 Stockham dispatches, plus a load and a finish; N a power of two
 *   kronecker (NC-021)                                    the first factor's cost on [p × q c], two permutes O(p q c), the second's on [q × p c]
 */
// @ts-ignore — three/tsl runtime types are looser than the build-time export
import { Fn, If, Loop, abs, attributeArray, clamp, cos, exp, exp2, float, instanceIndex, int, log2, select, sin, uniform, vec2 } from 'three/tsl'
import type { WebGPURenderer } from 'three/webgpu'

/* eslint-disable @typescript-eslint/no-explicit-any */

/** one node of the form tree, as the core writes it (`$defs.linear_node`) */
export interface DescribedNode {
  form: string
  domain: { size: number; value: string; manifold?: string }
  codomain: { size: number; value: string; manifold?: string }
  words: Record<string, string>
  numbers: Record<string, number>
  arrays: Record<string, string>
  uniforms: Record<string, string>
  children: DescribedNode[]
}
/** the serialised operator (`$defs.linear_description`) */
export interface Description {
  operator: DescribedNode
  arrays: Record<string, { dtype: string; shape: number[]; layout: string }>
  uniforms: Record<string, { kind: string; value: number; count?: number; full?: number }>
  input: { field: string | null; size: number; value: string }
  result: { field: string; name: string; size: number; value: string }
  tolerance: number
  precision: string
  computed_where: string
}
/** an array's values as the core's binding gives them: complex as interleaved parts, indices int64 */
export type ArrayValues = Float64Array | Float32Array | BigInt64Array | Int32Array | number[]
/** the input field's values: real [n] or interleaved complex [2n] (as its domain says), or a storage node a pass before wrote (float or vec2) */
export type InputValues = Float64Array | Float32Array | object

/** a block on the device: a storage node, complex (vec2) or real (float) */
interface Block { node: any; complex: boolean }

/** the arrays a renderer holds, by id: uploaded once, kept across runs and descriptions */
const held = new WeakMap<object, Map<string, Block>>()

export class TslOperator {
  readonly renderer: WebGPURenderer
  readonly description: Description
  uploads = 0
  uniformWrites = 0
  dispatches = 0
  reads = 0
  #arrays: Map<string, Block>
  #values: Record<string, ArrayValues>
  #uniforms = new Map<string, any>()
  #passes: any[] = []
  #input: Block
  #result!: Block

  constructor(renderer: WebGPURenderer, description: Description, arrays: Record<string, ArrayValues>, input?: InputValues) {
    this.renderer = renderer; this.description = description; this.#values = arrays
    let mine = held.get(renderer); if (!mine) held.set(renderer, (mine = new Map()))
    this.#arrays = mine
    for (const [name, u] of Object.entries(description.uniforms)) this.#uniforms.set(name, uniform(u.kind === 'parameter' ? u.value : Math.trunc(u.value), u.kind === 'parameter' ? 'float' : 'int'))
    const d = description.input, complex = d.value === 'complex'
    this.#input = input && !ArrayBuffer.isView(input)
      ? { node: input, complex: (input as any).value?.itemSize === 2 }
      : { node: attributeArray(this.#fitted(input as Float64Array | Float32Array | undefined, d.size, complex), complex ? 'vec2' : 'float'), complex }
    let out = this.#emit(description.operator, 1, this.#input)
    if (description.result.value !== 'complex') {
      const n = description.result.size, real = attributeArray(n, 'float'), x = out
      this.#pass(n, (o) => { real.element(o).assign(this.#at(x, o).x) })
      out = { node: real, complex: false }
    }
    this.#result = out
  }

  /** a uniform's value: written, nothing rebuilt or uploaded */
  set(name: string, value: number): void {
    const u = this.#uniforms.get(name)
    if (!u) throw new Error(`the operator has no uniform '${name}' (it has ${[...this.#uniforms.keys()].join(', ') || 'none'})`)
    u.value = value; this.uniformWrites++
  }

  /** the input's values, written into the input buffer (an input given as a node is written by whatever made it) */
  setInput(values: Float64Array | Float32Array): void {
    const attribute = this.#input.node.value
    if (!attribute?.array || !(attribute.array instanceof Float32Array)) throw new Error('the input is a node a pass before wrote; it is not replaced from an array')
    attribute.array.set(this.#fitted(values, this.description.input.size, this.#input.complex)); attribute.needsUpdate = true
  }

  /** one run: every pass, one dispatch each, in one compute call; the result stays on the device */
  run(): this { (this.renderer as any).compute(this.#passes); this.dispatches += this.#passes.length; return this }

  /** the result field: its id, size and value type, and the storage node and attribute that hold it (what a chart reads) */
  get result(): { field: string; name: string; size: number; value: string; node: any; attribute: any; tolerance: number; computed_where: string; precision: string } {
    const r = this.description.result
    return { ...r, node: this.#result.node, attribute: this.#result.node.value, tolerance: this.description.tolerance, computed_where: 'webgpu (tsl)', precision: 'float32' }
  }

  /** the result copied back to the host (float32 [n] real, interleaved [2n] complex): only on request, counted */
  async read(): Promise<Float32Array> {
    this.reads++
    const n = this.description.result.size * (this.#result.complex ? 2 : 1)
    return new Float32Array(await (this.renderer as any).getArrayBufferAsync(this.#result.node.value)).slice(0, n)
  }

  // ── the plan ──
  #emit(node: DescribedNode, cols: number, x: Block): Block {
    const m = node.codomain.size, k = node.domain.size
    switch (node.form) {
      case 'identity': return x
      case 'composition': return node.children.reduceRight((acc, child) => this.#emit(child, cols, acc), x)
      case 'diagonal': {
        const gains = this.#array(node.arrays.gains!)
        return this.#map(m * cols, (o) => this.#times(this.#at(gains, o.mod(int(m))), this.#at(x, o)))
      }
      case 'filter': {
        const coordinates = this.#array(node.arrays.coordinates!), morlet = node.words.shape === 'morlet', h = float(node.numbers.half_width ?? 0.5)
        const centre = this.#uniform(node, 'centre'), width = this.#uniform(node, 'width')
        return this.#map(k * cols, (o) => {
          const f = abs(coordinates.node.element(o.mod(int(k)))), lo = centre.mul(exp2(width.div(-2))), hi = centre.mul(exp2(width.div(2)))
          let gain: any
          if (morlet) {   // a Gaussian on the coordinate, its half-power points at lo and hi
            const sigma = hi.sub(lo).div(2 * Math.sqrt(2 * Math.LN2)), z = f.sub(lo.add(hi).div(2)).div(sigma)
            gain = exp(z.mul(z).mul(-0.5))
          } else {        // Meyer: sin of the rising edge at lo times cos of the falling edge at hi, each over a half-width h octaves
            const nu = (t: any) => { const c = clamp(t, 0, 1); return c.mul(c).mul(c).mul(c).mul(float(35).sub(c.mul(84)).add(c.mul(c).mul(70)).sub(c.mul(c).mul(c).mul(20))) }
            const angle = (e: any) => nu(log2(f.div(e)).add(h).div(h.mul(2))).mul(Math.PI / 2)
            gain = select(f.greaterThan(0), sin(angle(lo)).mul(cos(angle(hi))), float(0))
          }
          return this.#at(x, o).mul(gain)
        })
      }
      case 'restriction': case 'embedding': {
        const embed = node.form === 'embedding'
        if (node.uniforms.code || node.uniforms.codes) throw new Error(`the TSL engine has no selection by a labelling's codes yet ('${node.words.selection}')`)
        if (node.uniforms.start) {   // a run: restriction out[i] = x[start + i]; embedding out[i] = x[i - start] inside the run, else 0
          const start = this.#uniform(node, 'start')
          return this.#map(m * cols, (o) => {
            const i = o.mod(int(m)), c = o.div(int(m))
            if (!embed) return this.#at(x, start.add(i).add(c.mul(k)))
            const j = i.sub(start), inside = j.greaterThanEqual(0).and(j.lessThan(int(k)))
            return select(inside, this.#at(x, select(inside, j, int(0)).add(c.mul(k))), vec2(0, 0))
          })
        }
        const members = node.arrays.members
        if (!members) throw new Error(`the restriction or embedding of '${node.words.selection}' has neither a run nor members`)
        const index = embed ? this.#inverse(members, m) : this.#array(members)
        return this.#map(m * cols, (o) => {
          const i = o.mod(int(m)), c = o.div(int(m)), j = index.node.element(i)
          return embed ? select(j.greaterThanEqual(0), this.#at(x, j.max(0).add(c.mul(k))), vec2(0, 0)) : this.#at(x, j.add(c.mul(k)))
        })
      }
      case 'dense': case 'mode_analysis': case 'mode_synthesis': {
        const id = node.arrays.matrix!, A = this.#array(id), rowMajor = this.description.arrays[id]!.layout === 'C'
        return this.#map(m * cols, (o) => {
          const i = o.mod(int(m)), c = o.div(int(m)), acc = vec2(0, 0).toVar()
          Loop({ start: int(0), end: int(k), type: 'int' }, ({ i: j }: any) => {
            acc.addAssign(this.#times(this.#at(A, rowMajor ? i.mul(k).add(j) : i.add(j.mul(m))), this.#at(x, j.add(c.mul(k)))))
          })
          return acc
        })
      }
      case 'sparse': {
        if (node.words.layout !== 'csr') throw new Error(`the TSL engine reads a sparse matrix in compressed rows, not ${node.words.layout}`)
        const values = this.#array(node.arrays.values!), inner = this.#array(node.arrays.inner!), outer = this.#array(node.arrays.outer!)
        return this.#map(m * cols, (o) => {
          const i = o.mod(int(m)), c = o.div(int(m)), acc = vec2(0, 0).toVar()
          Loop({ start: outer.node.element(i), end: outer.node.element(i.add(1)), type: 'int' }, ({ i: p }: any) => {
            acc.addAssign(this.#times(this.#at(values, p), this.#at(x, inner.node.element(p).add(c.mul(k)))))
          })
          return acc
        })
      }
      case 'fourier': case 'inverse_fourier': return this.#fourier(node, cols, x)
      case 'kronecker': {
        // first ⊗ second on [p q × cols] (the first factor fastest): A on [p × q cols], (i, j, c) → (j, i, c), B on [q × p' cols], and back
        const [A, B] = node.children as [DescribedNode, DescribedNode]
        const q = B.domain.size, p2 = A.codomain.size, q2 = B.codomain.size
        const y = this.#emit(A, q * cols, x)
        const t = this.#permute(y, p2, q, cols)
        const z = this.#emit(B, p2 * cols, t)
        return this.#permute(z, q2, p2, cols)
      }
      default: throw new Error(`the TSL engine has no form '${node.form}' yet`)
    }
  }

  /** a transform of length n (a power of two) on [n × cols]: load the n complex rows, log2 n Stockham stages (sign − forward, + inverse), finish */
  #fourier(node: DescribedNode, cols: number, x: Block): Block {
    const N = node.numbers.n!, inverse = node.form === 'inverse_fourier', real = node.words.kind === 'real', norm = node.words.norm ?? 'backward'
    if (!Number.isInteger(N) || N < 1 || (N & (N - 1)) !== 0) throw new Error(`the TSL engine transforms lengths a power of two; n = ${N}`)
    const scale = norm === 'ortho' ? 1 / Math.sqrt(N) : (norm === 'forward') !== inverse ? 1 / N : 1
    const rowsIn = node.domain.size, rowsOut = node.codomain.size
    // the n complex rows: a real signal (r2c), the Hermitian rebuild of n/2 + 1 bins (c2r), or a complex column
    let a = this.#map(N * cols, (o) => {
      const t = o.mod(int(N)), c = o.div(int(N))
      if (!(real && inverse)) return this.#at(x, t.add(c.mul(rowsIn)))
      const low = t.lessThan(int(rowsIn)), v = this.#at(x, select(low, t, int(N).sub(t)).add(c.mul(rowsIn)))
      const edge = t.equal(0).or(t.mul(2).equal(int(N)))
      return select(low, vec2(v.x, select(edge, float(0), v.y)), vec2(v.x, v.y.negate()))
    })
    const sign = inverse ? 1 : -1
    for (let m = 1; m < N; m *= 2) {
      const src = a
      a = this.#map(N * cols, (id) => {
        const r = id.div(int(N)), o = id.mod(int(N)), rr = o.mod(int(2 * m)), q = o.div(int(2 * m)), kk = rr.mod(int(m))
        const ia = r.mul(N).add(q.mul(m)).add(kk), ib = ia.add(N / 2)
        const angle = float(kk).mul(sign * Math.PI / m), b = this.#times(vec2(cos(angle), sin(angle)), this.#at(src, ib))
        return this.#at(src, ia).add(select(rr.greaterThanEqual(int(m)), b.negate(), b))
      })
    }
    const z = a
    return this.#map(rowsOut * cols, (o) => {
      const t = o.mod(int(rowsOut)), c = o.div(int(rowsOut)), v = this.#at(z, t.add(c.mul(N))).mul(scale)
      return real && inverse ? vec2(v.x, 0) : v
    })
  }

  /** (i, j, c) of dims (p, q, ·) → (j, i, c) */
  #permute(x: Block, p: number, q: number, cols: number): Block {
    return this.#map(p * q * cols, (o) => {
      const j = o.mod(int(q)), i = o.div(int(q)).mod(int(p)), c = o.div(int(p * q))
      return this.#at(x, i.add(j.mul(p)).add(c.mul(p * q)))
    })
  }

  /** a pass that writes each of `count` complex outputs from its index: one dispatch, a thread an output */
  #map(count: number, value: (o: any) => any): Block {
    const out = attributeArray(Math.max(1, count), 'vec2')
    this.#pass(count, (o) => { out.element(o).assign(value(o)) })
    return { node: out, complex: true }
  }

  #pass(count: number, body: (o: any) => void): void {
    this.#passes.push(Fn(() => { const o = int(instanceIndex); If(o.lessThan(int(count)), () => body(o)) })().compute(Math.max(1, count)))
  }

  /** a block's value at an index, as complex */
  #at(b: Block, i: any): any { return b.complex ? b.node.element(i) : vec2(b.node.element(i), 0) }
  #times(a: any, b: any): any { return vec2(a.x.mul(b.x).sub(a.y.mul(b.y)), a.x.mul(b.y).add(a.y.mul(b.x))) }

  #uniform(node: DescribedNode, role: string): any {
    const name = node.uniforms[role]
    const u = name ? this.#uniforms.get(name) : undefined
    if (!u) throw new Error(`'${node.form}' reads the uniform '${role}', which the description does not bind`)
    return u
  }

  /** an array on the device by id: uploaded once (float64 → float32, complex as vec2, int64 → int32), kept on the renderer */
  #array(id: string): Block {
    const have = this.#arrays.get(id); if (have) return have
    const meta = this.description.arrays[id], a = this.#values[id]
    if (!meta || !a) throw new Error(`the description names the array '${id}', which was not given`)
    const n = meta.shape.reduce((x, y) => x * y, 1), complex = meta.dtype.startsWith('complex')
    let block: Block
    if (meta.dtype === 'int64') {
      // shortcut: indices as int32, exact below 2^31; a larger space needs a split index
      block = { node: attributeArray(Int32Array.from({ length: n }, (_, i) => Number(a[i])), 'int'), complex: false }
    } else block = { node: attributeArray(Float32Array.from({ length: complex ? 2 * n : n }, (_, i) => Number(a[i])), complex ? 'vec2' : 'float'), complex }
    this.#arrays.set(id, block); this.uploads++
    return block
  }

  /** an embedding's members as a gather: for each cell of the space, its member's place or −1 (made once from the members, kept by their id) */
  #inverse(id: string, full: number): Block {
    const key = `${id} inverse`, have = this.#arrays.get(key); if (have) return have
    const members = this.#values[id]
    if (!members) throw new Error(`the description names the array '${id}', which was not given`)
    const place = new Int32Array(full).fill(-1)
    for (let i = 0; i < members.length; i++) place[Number(members[i])] = i
    const block = { node: attributeArray(place, 'int'), complex: false }
    this.#arrays.set(key, block); this.uploads++
    return block
  }

  /** the input's values checked against the domain before anything runs, as float32 (complex interleaved) */
  #fitted(values: Float64Array | Float32Array | undefined, size: number, complex: boolean): Float32Array {
    const want = complex ? 2 * size : size
    if (!values) return new Float32Array(want)
    if (values.length !== want) throw new Error(`the input holds ${values.length} values; the operator's domain (${complex ? 'complex' : 'real'}, ${size}) needs ${want}`)
    return values instanceof Float32Array ? values : Float32Array.from(values)
  }
}

/** run a described operator on the charts' renderer: compiled once, run once; keep the returned operator to set uniforms and run again */
export function runDescription(renderer: WebGPURenderer, description: Description, inputs: { arrays: Record<string, ArrayValues>; input?: InputValues }): TslOperator {
  return new TslOperator(renderer, description, inputs.arrays, inputs.input).run()
}
