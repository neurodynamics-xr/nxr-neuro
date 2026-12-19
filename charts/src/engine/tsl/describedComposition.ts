/**
 * THE TSL ENGINE FOR A DESCRIBED COMPOSITION: runs nxr-neuro's description (`session/describe.h`, the schema's `$defs.description`: a composition of
 * Operators applied to Fields, checked on attributes and composed first) through three's TSL on the renderer the charts draw with. The session
 * describes; this executes; nothing here knows an analysis. It shares no buffer, device or code with the WGSL engine (`@nxr/device`).
 *
 *   PLAN      `planComposition` (compositionPlan.ts, no GPU): every step's shapes checked against its fields; each pointwise step whose input only it reads fused
 *             into the step that makes that input (applied in the same thread before the write); each intermediate field given a buffer from a pool that
 *             takes it back after its last read; the device bytes stated, and a plan over `budgetBytes` refused. A form this engine lacks is refused by name.
 *             A fused step stops before it binds more storage buffers than the device allows (`maxStorageBuffersPerShaderStage`, read from the renderer's
 *             device), and a step over it on its own is refused: the device never meets a program it cannot run (it would be dropped with no error).
 *   LOAD      the arrays are uploaded once by id and kept on the renderer while a run uses them; the input fields once, rewritten by `setInput`.
 *   PROGRAMS  one compiled program for each structure (form, parameters, shapes, epilogue): a step's buffers are slots the run points at its own buffers,
 *             so every step of one structure shares one program (`programs` counts them).
 *   RUN       one dispatch a step (a reduction's two), in as few compute calls as the shared programs allow; nothing is read back.
 *   HELD      the description's `held` fields keep their own storage buffers: `held[id].node` is the node a chart reads, with no copy;
 *             `read(id)` copies one back to the host only when asked, counted (`reads`).
 *   DISPOSE   `dispose()` destroys every buffer the run made and lets go of its arrays.
 *
 * Values are [cells x channels], channels fastest (the description's layout), float32. The kernels and their cost are in compositionKernels.ts.
 */
// @ts-ignore — three/tsl runtime types are looser than the build-time export
import { Fn, If, attributeArray, instanceIndex, int, float, round, storage, uniform } from 'three/tsl'
import type { WebGPURenderer } from 'three/webgpu'
import { KERNELS, UNIFORM_PARAMS, broadcastIndex, thresholdValue } from './compositionKernels'
import { broadcastOf, fieldBroadcastOf, planComposition, stepOperands, type CompositionDocument, type CompositionPlan, type DocumentOperator, type PlannedField, type PlannedStep } from './compositionPlan'

/* eslint-disable @typescript-eslint/no-explicit-any */

export type CompositionValues = Float32Array | Float64Array | Int32Array | BigInt64Array | number[]
/** an input field's values already in a storage buffer of the renderer's device (a three storage node: a held field of another run, a field put on the device
 *  once): bound where they are, never uploaded, rewritten or freed by this run */
export interface DeviceValues { isStorageBufferNode: true }
/** the floats each device-only buffer holds (its attribute's own array is one element: the device buffer is the store) */
const elementsOf = new WeakMap<object, number>()
const onDevice = (v: unknown): v is DeviceValues => !!v && (v as { isStorageBufferNode?: boolean }).isStorageBufferNode === true

export interface HeldField { field: PlannedField; node: any; attribute: any; size: number }

/** the arrays a renderer holds, by id and reading: uploaded once, kept across runs while a run uses them */
const kept = new WeakMap<object, Map<string, { node: any; users: number }>>()

/** a storage buffer's device memory freed now (three makes it on first use; one never used has none) */
function destroy(renderer: any, node: any): void { renderer._attributes?.delete(node.value) }

/** a storage buffer holding `values` (made by count, then filled: three writes a seeding array's text into the shader source, which fails for a large one) */
function upload(values: CompositionValues, type: 'float' | 'int'): any {
  const node = attributeArray(values.length, type)
  const target = node.value.array as Float32Array | Int32Array
  if (ArrayBuffer.isView(values) && values instanceof BigInt64Array) target.set(Array.from(values, Number))
  else target.set(values as ArrayLike<number>)
  return node
}

/** a storage buffer of `elements` floats made on the device only, zeroed (WebGPU zeroes a new buffer): no copy of it is kept on the host. three's `attributeArray(n)`
 *  holds an n-element array on the host for the life of the buffer and copies it in when the device buffer is made; for the pool (gigabytes on a large
 *  composition) that doubled the run's memory on a machine whose host and GPU share it. The attribute holds a one-element array; its device buffer is made here
 *  at its full size and registered with the renderer, which then never makes one from the array. Without an initialised device, `attributeArray`. */
function deviceBuffer(renderer: any, elements: number): any {
  const device: GPUDevice | undefined = renderer.backend?.device
  const count = Math.max(1, elements)
  if (!device) return attributeArray(count, 'float')
  const node = attributeArray(1, 'float')
  renderer.backend.get(node.value).buffer = device.createBuffer({
    label: `composition buffer of ${count} floats`, size: 4 * count,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  })
  elementsOf.set(node, count)
  return node
}

/** a compiled program: its passes, the storage slots a step points at its buffers, and the uniforms a step sets (UNIFORM_PARAMS) */
interface Program { nodes: any[]; slots: any[]; uniforms: Map<string, any> }

/** a field's values put on the renderer's device ONCE, as a storage buffer an input binds where it is (`DeviceValues`): written by the device's queue, no copy kept
 *  on the host; `release` frees it. For a field many runs read (a volume sliced again and again). Without an initialised device: a storage node with its array */
export function putOnDevice(renderer: WebGPURenderer, values: ArrayLike<number>): { values: DeviceValues; release: () => void } {
  const r = renderer as any, device: GPUDevice | undefined = r.backend?.device
  if (!device) { const node = upload(Float32Array.from(values), 'float'); return { values: node, release: () => destroy(r, node) } }
  const node = deviceBuffer(r, values.length)
  device.queue.writeBuffer(r.backend.get(node.value).buffer, 0, (values instanceof Float32Array ? values : Float32Array.from(values)) as Float32Array<ArrayBuffer>)
  return { values: node, release: () => { const b = r.backend.get(node.value).buffer as GPUBuffer | undefined; b?.destroy(); destroy(r, node) } }
}

const shapeOf = (m: PlannedField['manifold']) => ({ kind: m.kind, shape: m.shape ?? null, count: m.count ?? null })

export class DescribedComposition {
  readonly renderer: WebGPURenderer
  readonly document: CompositionDocument
  readonly plan: CompositionPlan
  readonly held: Record<string, HeldField> = {}
  /** array and input uploads made by this run */
  uploads = 0
  /** dispatches made, over every run */
  dispatches = 0
  /** held or input fields copied back to the host */
  reads = 0
  /** milliseconds to plan, upload and make every program (the programs compile at their first run) */
  buildMs = 0
  /** device buffers destroyed by `dispose` */
  freed = 0
  disposed = false
  #steps: { program: Program; buffers: any[]; uniforms: Record<string, number> }[] = []
  #programs = new Map<string, Program>()
  #borrowed = new Set<string>()
  #buffers = new Map<string, any>()
  #made: any[] = []
  #usedArrays: string[] = []

  constructor(renderer: WebGPURenderer, document: CompositionDocument, given: { arrays?: Record<string, CompositionValues>; inputs?: Record<string, CompositionValues | DeviceValues>; budgetBytes?: number }) {
    const started = performance.now()
    this.renderer = renderer; this.document = document
    // the device's limit on storage buffers a program binds: a program over it would fail validation and never run, so the plan stops fusing before it
    const storageBuffers = (renderer as any).backend?.device?.limits?.maxStorageBuffersPerShaderStage as number | undefined
    const plan = (this.plan = planComposition(document, { budgetBytes: given.budgetBytes, storageBuffers }))
    let mine = kept.get(renderer); if (!mine) kept.set(renderer, (mine = new Map()))
    for (const [id, kind] of plan.arrayKinds) {
      const key = `${id}|${kind}`, have = mine.get(key), meta = plan.arrays.get(id)!, count = meta.shape.reduce((a, b) => a * b, 1)
      if (have) {
        if (have.node.value.count !== count) throw new Error(`the renderer already holds an array '${id}' of another size: an id names one array`)
      } else {
        const v = given.arrays?.[id]
        if (!v) throw new Error(`the description names the array '${id}', which was not given`)
        if (v.length !== count) throw new Error(`the array '${id}' holds ${v.length} values, not [${meta.shape}]`)
        mine.set(key, { node: upload(v, kind), users: 0 }); this.uploads++
      }
      const k = mine.get(key)!; k.users++; this.#usedArrays.push(key); this.#buffers.set(id, k.node)
    }
    for (const id of plan.inputs) {
      const f = plan.fields.get(id)!, v = given.inputs?.[id]
      if (onDevice(v)) {   // on the device already: bound where it is
        const holds = elementsOf.get(v) ?? (v as any).value?.count
        if (holds !== undefined && holds < f.size) throw new Error(`the input field '${id}' needs ${f.size} values, its device buffer holds ${holds}`)
        this.#buffers.set(id, v); this.#borrowed.add(id); continue
      }
      if (!v || v.length !== f.size) throw new Error(`the input field '${id}' needs ${f.size} values, given ${v?.length ?? 'none'}`)
      this.#buffers.set(id, upload(v, 'float')); this.uploads++
    }
    const pool = plan.slots.map((n) => deviceBuffer(renderer, n))
    for (const [id, s] of plan.slotOf) this.#buffers.set(id, pool[s])
    for (const id of plan.held) if (!this.#buffers.has(id)) this.#buffers.set(id, deviceBuffer(renderer, plan.fields.get(id)!.size))
    this.#made = [...plan.inputs.filter((id) => !this.#borrowed.has(id)), ...plan.held].map((id) => this.#buffers.get(id)).concat(pool)
    for (const st of plan.steps) this.#emit(st)
    for (const id of plan.held) {
      const node = this.#buffers.get(id), f = plan.fields.get(id)!
      this.held[id] = { field: f, node, attribute: node.value, size: f.size }
    }
    this.buildMs = performance.now() - started
  }

  /** the number of programs (compiled shaders) the steps share */
  get programs(): number { return this.#programs.size }

  /** what each step is, in order: its form, the forms fused after it, its output field: for timing a kind of step */
  get stepList(): { form: string; fused: string[]; output: string }[] {
    return this.plan.steps.map((s) => ({ form: s.operator.form, fused: [...(s.gather ? ['neighbour_sum'] : []), ...s.stacked.map((m) => m.form), ...s.epilogue.map((e) => e.operator.form)], output: s.output }))
  }

  /** one run: every step one dispatch, in as few compute calls as the shared programs allow (a program's buffers are set for its step before its call, so a
   *  call holds each program once); held fields stay on the device. `only` runs the steps it keeps (to time a kind of step) */
  run(only?: (step: PlannedStep) => boolean): this {
    if (this.disposed) throw new Error('the composition was disposed: its buffers are gone')
    let call: any[] = [], inCall = new Set<object>()
    const flush = () => { if (call.length) (this.renderer as any).compute(call); this.dispatches += call.length; call = []; inCall = new Set() }
    this.#steps.forEach((st, k) => {
      if (only && !only(this.plan.steps[k]!)) return
      if (inCall.has(st.program)) flush()
      st.program.slots.forEach((slot, j) => { slot.value = st.buffers[j] })
      for (const [name, node] of st.program.uniforms) node.value = st.uniforms[name]
      call.push(...st.program.nodes); inCall.add(st.program)
    })
    flush()
    return this
  }

  /** every device buffer this run made destroyed, its programs released, and the arrays it used let go (destroyed when no other run on the renderer uses
   *  them). The held fields are gone after this: close what draws them first. A second call does nothing. */
  dispose(): void {
    if (this.disposed) return
    this.disposed = true
    const r = this.renderer as any, mine = kept.get(r)!
    for (const p of this.#programs.values()) for (const node of p.nodes) node?.dispose()
    for (const node of new Set(this.#made)) { destroy(r, node); this.freed++ }
    for (const key of this.#usedArrays) {
      const k = mine.get(key)
      if (k && --k.users === 0) { destroy(r, k.node); mine.delete(key); this.freed++ }
    }
    this.#programs.clear(); this.#steps = []; this.#buffers.clear(); this.#made = []; this.#usedArrays = []
  }

  /** an input field's new values, written into its buffer (the next run reads them) */
  setInput(id: string, values: CompositionValues): void {
    const f = this.plan.fields.get(id)
    if (!this.plan.inputs.includes(id) || !f) throw new Error(`'${id}' is not an input field of the composition`)
    if (this.#borrowed.has(id)) throw new Error(`the input field '${id}' is bound where it is on the device: write it where it is held`)
    if (values.length !== f.size) throw new Error(`the input field '${id}' needs ${f.size} values, given ${values.length}`)
    const attribute = this.#buffers.get(id).value
    attribute.array.set(values); attribute.needsUpdate = true
  }

  /** a held (or input) field copied back to the host, [cells x channels]: only on request, counted */
  async read(id: string): Promise<Float32Array> {
    if (this.disposed) throw new Error('the composition was disposed: its buffers are gone')
    if (!this.held[id] && !this.plan.inputs.includes(id)) throw new Error(`'${id}' is not held: only held fields outlive the run`)
    this.reads++
    return new Float32Array(await (this.renderer as any).getArrayBufferAsync(this.#buffers.get(id).value)).slice(0, this.plan.fields.get(id)!.size)
  }

  // ── the steps ──
  #emit(st: PlannedStep): void {
    const plan = this.plan, op = st.operator, p = op.params ?? {}, field = (id: string) => plan.fields.get(id)!
    // the buffers a step touches, in an order that depends on its structure only: its output, its operands by role, the other operand of each fused step
    const ids = stepOperands(st)
    const shared = [...new Set(ids.map((id) => this.#buffers.get(id)))]
    const describe = (id: string) => (plan.fields.has(id) ? [field(id).channels, shapeOf(field(id).manifold)] : [plan.arrays.get(id)!.dtype, plan.arrays.get(id)!.shape])
    const roles = (m: DocumentOperator) => Object.keys(m.inputs).sort()
    // the numbers a form reads from a uniform (an offset: a slice's index) are no part of its program's structure: every step of the form and shapes shares one program
    const lifted = UNIFORM_PARAMS[op.form] ?? [], uniforms = Object.fromEntries(lifted.map((k) => [k, Number(p[k])]))
    const structural = lifted.length ? Object.fromEntries(Object.entries(p).filter(([k]) => !lifted.includes(k))) : p
    const key = JSON.stringify([op.form, structural, roles(op), ids.map(describe), ids.map((id) => shared.indexOf(this.#buffers.get(id))),
      st.gather ? [roles(st.gather), describe(st.gather.output)] : null, st.stacked.map((m) => [roles(m), m.params ?? null]),
      st.epilogue.map((e) => [e.operator.form, e.role, e.operator.params ?? null, describe(e.operator.output)])])
    const buffers = shared.map((b) => b.value), known = this.#programs.get(key)
    if (known) { this.#steps.push({ program: known, buffers, uniforms }); return }
    const slots = shared.map((b, j) => {
      const node = storage(b.value, b.value.array instanceof Int32Array ? 'int' : 'float', b.value.count)
      node.name = `buffer${j}`
      return j === 0 ? node : node.toReadOnly()
    })
    const program: Program = { nodes: [], slots, uniforms: new Map() }
    for (const name of lifted) program.uniforms.set(name, uniform(uniforms[name], 'int'))
    this.#programs.set(key, program); this.#steps.push({ program, buffers, uniforms })
    const buffer = (id: string) => slots[shared.indexOf(this.#buffers.get(id))]
    const out = slots[0], last = field(st.output), integer = last.valueType === 'integer'

    /** a pointwise operator applied to the running value at flat index i, its other operand read there */
    const pointwise = (m: DocumentOperator, running: any, i: any, role: 'x' | 'y' = 'x'): any => {
      if (m.form === 'threshold') return thresholdValue(running, m.params)
      const otherId = role === 'x' ? m.inputs.y : m.inputs.x
      let other: any
      if (otherId === undefined) other = float(m.params.c)
      else if (plan.fields.has(otherId)) {   // a field of x's shape, or a one-cell field broadcast (its channels over every cell, or its one value everywhere)
        const how = fieldBroadcastOf(field(otherId), field(m.output))!
        other = buffer(otherId).element(how === 'elements' ? i : how === 'channels' ? i.mod(int(field(m.output).channels)) : int(0))
      }
      else {
        const shape = field(m.output), how = broadcastOf(plan.arrays.get(otherId)!.shape.reduce((a, b) => a * b, 1), shape.channels, shape.cells, m.params?.over)!
        other = buffer(otherId).element(broadcastIndex(how, i, shape.channels))
      }
      return m.form === 'add' ? running.add(other) : m.form === 'multiply' ? running.mul(other) : running.max(other)
    }
    const write = (i: any, value: any) => {
      let v = value
      for (const e of st.epilogue) v = pointwise(e.operator, v, i, e.role)
      out.element(i).assign(integer ? round(v) : v)
    }
    // a program is one or more passes run in order (a reduction's partial results, then their combination); `guarded: false` for a pass that uses workgroup barriers, whose
    // thread count is a whole number of workgroups: a barrier may not sit under a condition that differs between threads
    const pass = (threads: number, body: (t: any) => void, guarded = true) => {
      program.nodes.push(Fn(() => {
        const t = int(instanceIndex)
        if (guarded) If(t.lessThan(int(threads)), () => body(t))
        else body(t)
      })().compute(threads))
    }
    /** a buffer of `elements` floats the program's passes share, freed with the run's buffers */
    const scratch = (elements: number) => { const node = deviceBuffer(this.renderer, elements); this.#made.push(node); return node }
    const kernel = KERNELS[op.form]
    if (!kernel) throw new Error(`operator '${op.id}': the form '${op.form}' has no kernel`)
    const uniformOf = (name: string) => { const u = program.uniforms.get(name); if (!u) throw new Error(`the form '${op.form}' declares no uniform '${name}'`); return u }
    kernel({ step: st, operator: op, params: p, field, arrayShape: (id) => plan.arrays.get(id)!.shape, buffer, write, pointwise: (m, running, i) => pointwise(m, running, i), pass, scratch, uniform: uniformOf })
  }
}

/** run a described composition on the charts' renderer: planned, checked against the budget, made once and run once; keep the returned engine to run again,
 *  set inputs, read a held field and dispose */
export function runComposition(renderer: WebGPURenderer, document: CompositionDocument,
  given: { arrays?: Record<string, CompositionValues>; inputs?: Record<string, CompositionValues | DeviceValues>; budgetBytes?: number }): DescribedComposition {
  return new DescribedComposition(renderer, document, given).run()
}
