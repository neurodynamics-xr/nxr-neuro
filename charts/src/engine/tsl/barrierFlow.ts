/**
 * THE FORM `barrier_flow` ON THE TSL ENGINE (L-M29's flow toward targets under the non-crossing barrier; nxr-neuro `session/describe.h`). The session describes
 * the flow (the start `x`, the `target`, the surface's `faces`, an optional `surface` labelling, every option stated); this runs it on the renderer the charts draw
 * with, as the C++ engine runs `flowToward`: in steps, each step's moves limited by conservative advancement of the pairs of a point and a face and of two
 * edges, so that no pair comes closer than its floor.
 *
 * An ITERATIVE form, so it has its own runner beside `DescribedComposition` (which is feed-forward and reads nothing back): a step's pair search is sized by what
 * the device found, and the flow ends by a rule on what it measured.
 *
 *   PROGRAMS   nine, compiled once (one per kind of step; every size a uniform, every buffer a slot):
 *                move_propose   a vertex a thread: the last step's allowed move applied, the next step proposed (its length capped), the shares reset
 *                boxes          an item (point, edge, face) a thread: its swept box inflated by half the floor a pair of it can have, its cells counted
 *                scan (3)       the counts' exclusive sum: a block's sum, the blocks' sums, each block's sums (the starts and the cursor of each cell)
 *                members        an item a thread: written into its cells' slots
 *                pairs          a moving item a thread: its cells' members of the partner kind, each pair kept when it can come within its floor
 *                round_pairs    a pair a thread: its time on the shares' path (conservative advancement), each vertex's next share the least proposed
 *                settle         a vertex a thread: the shares of the round taken, the vertices lowered marked for the next round
 *              Buffers are cleared by the queue's own clear (no program). The grid is FIXED for the whole flow (computed on the host once from the start and the
 *              target: cells of the reach, a margin of twice the reach), as are the edges (from the faces) and the mean edge.
 *   READ BACK  per step: 16 bytes of the proposal's measures (largest distance left, vertices at their target, the largest move, vertices held), 4 bytes of the
 *              memberships' count (the members' buffer grows when over), 4 bytes of the pairs' count (sizes the rounds; the pairs' buffer grows when over), and
 *              4 bytes every 4 rounds (whether the last round lowered a share). At the end, the positions.
 *   PRECISION  float32 throughout. A vertex is held as its DISPLACEMENT from its target (the input, in its own buffer): a move is rounded relative to the
 *              displacement, not to the coordinates' size, and a vertex on its target is exactly on it. A pair's coordinates are taken relative to its first
 *              vertex (the targets' differences plus the displacements' differences). The resolution is raised to 32 spacings of float32 at the coordinates'
 *              largest magnitude (recorded): a pair closer than it is not brought closer, and the band at the separation is at least that wide (#462).
 *
 * Storage buffers per program: at most 8 (pairs); the charts ask the device for 8.
 */
// @ts-ignore — three/tsl runtime types are looser than the build-time export
import { Break, Continue, Fn, If, Loop, Return, atomicAdd, atomicLoad, atomicMax, atomicMin, atomicStore, attributeArray, bool, clamp, dot, float, floatBitsToInt, floatBitsToUint, floor, instanceIndex, int, intBitsToFloat, ivec3, length, max, min, select, sqrt, storage, uint, uintBitsToFloat, uniform, vec3 } from 'three/tsl'
import type { WebGPURenderer } from 'three/webgpu'
import type { CompositionDocument, DocumentOperator } from './compositionPlan'

/* eslint-disable @typescript-eslint/no-explicit-any */

/** the options of the form, as the description states them (`session/src/description.cpp`) */
export interface BarrierFlowOptions {
  separation: number; share: number; least: number; reach: number; max_rounds: number; max_iterations: number; band: number; resolution: number
  step_share: number; tolerance: number; move_tolerance: number; max_steps: number; stall_steps: number
}
/** what one flow measured: the C++ engine's `barrier_flows` record, and this engine's own counts */
export interface BarrierFlowRecord {
  steps: number; reached: number; held: number; settled: boolean; stalled: boolean; largest_left: number; largest_move: number
  /** the resolution used (the stated one, raised to 32 float32 spacings at the coordinates' largest magnitude) */
  resolution: number
  /** the grid: cells along each axis and their side */
  grid: { cells: [number, number, number]; side: number }
  rounds: number; pairs_last: number; pairs_most: number; members_most: number
  programs: number; dispatches: number; reads_back: number; bytes_read_back: number; grown: number
  /** milliseconds by kind of step (measured only with `profile`: the device waited for after each dispatch) */
  ms: Record<string, number>
  total_ms: number
}

const PROGRAMS = ['move_propose', 'boxes', 'scan_blocks', 'scan_sums', 'scan_write', 'members', 'pairs', 'round_pairs', 'settle'] as const
type ProgramName = (typeof PROGRAMS)[number]
const STAT_WORDS = 16   // 0 largest left (float bits), 1 at the target, 2 largest move (float bits), 3 held, 4 pairs, 5 memberships, 8..11 lowered in the round (round % 4)
const BIG = 3.0e38

/** float32's spacing at x (the distance to the next float) */
function spacing32(x: number): number {
  const a = Math.fround(Math.abs(x))
  if (a === 0) return 2 ** -149
  return 2 ** (Math.floor(Math.log2(a)) - 23)
}

/** the unique edges of the faces (each the lower vertex first), and their mean length on the positions */
export function edgesOf(faces: Int32Array, positions: ArrayLike<number>, n: number): { edges: Int32Array; meanEdge: number } {
  const keys = new Float64Array(faces.length)
  for (let f = 0; f < faces.length / 3; f++)
    for (let k = 0; k < 3; k++) {
      const a = faces[3 * f + k]!, b = faces[3 * f + ((k + 1) % 3)]!
      keys[3 * f + k] = Math.min(a, b) * n + Math.max(a, b)
    }
  keys.sort()
  let m = 0
  for (let i = 0; i < keys.length; i++) if (i === 0 || keys[i] !== keys[i - 1]) keys[m++] = keys[i]!
  const edges = new Int32Array(2 * m)
  let sum = 0
  for (let e = 0; e < m; e++) {
    const a = Math.floor(keys[e]! / n), b = keys[e]! - a * n
    edges[2 * e] = a; edges[2 * e + 1] = b
    sum += Math.hypot(positions[3 * a]! - positions[3 * b]!, positions[3 * a + 1]! - positions[3 * b + 1]!, positions[3 * a + 2]! - positions[3 * b + 2]!)
  }
  return { edges, meanEdge: m ? sum / m : 0 }
}

// ── the geometry, as TSL (the C++ engine's, compute/src/geometry/surface_measures.cpp and surface_barrier.cpp, in float32) ──
/** the point of the triangle (a, b, c) nearest p */
function closestOnTriangle(p: any, a: any, b: any, c: any): any {
  const r = vec3(0, 0, 0).toVar(), done = bool(false).toVar()
  const ab = b.sub(a).toVar(), ac = c.sub(a).toVar(), ap = p.sub(a).toVar()
  const d1 = dot(ab, ap).toVar(), d2 = dot(ac, ap).toVar()
  If(d1.lessThanEqual(0).and(d2.lessThanEqual(0)), () => { r.assign(a); done.assign(true) })
  const bp = p.sub(b).toVar()
  const d3 = dot(ab, bp).toVar(), d4 = dot(ac, bp).toVar()
  If(done.not().and(d3.greaterThanEqual(0)).and(d4.lessThanEqual(d3)), () => { r.assign(b); done.assign(true) })
  const vc = d1.mul(d4).sub(d3.mul(d2)).toVar()
  If(done.not().and(vc.lessThanEqual(0)).and(d1.greaterThanEqual(0)).and(d3.lessThanEqual(0)), () => { r.assign(a.add(ab.mul(d1.div(d1.sub(d3))))); done.assign(true) })
  const cp = p.sub(c).toVar()
  const d5 = dot(ab, cp).toVar(), d6 = dot(ac, cp).toVar()
  If(done.not().and(d6.greaterThanEqual(0)).and(d5.lessThanEqual(d6)), () => { r.assign(c); done.assign(true) })
  const vb = d5.mul(d2).sub(d1.mul(d6)).toVar()
  If(done.not().and(vb.lessThanEqual(0)).and(d2.greaterThanEqual(0)).and(d6.lessThanEqual(0)), () => { r.assign(a.add(ac.mul(d2.div(d2.sub(d6))))); done.assign(true) })
  const va = d3.mul(d6).sub(d5.mul(d4)).toVar()
  If(done.not().and(va.lessThanEqual(0)).and(d4.sub(d3).greaterThanEqual(0)).and(d5.sub(d6).greaterThanEqual(0)), () => {
    r.assign(b.add(c.sub(b).mul(d4.sub(d3).div(d4.sub(d3).add(d5.sub(d6)))))); done.assign(true)
  })
  If(done.not(), () => {
    const den = float(1).div(va.add(vb).add(vc)).toVar()
    r.assign(a.add(ab.mul(vb.mul(den))).add(ac.mul(vc.mul(den))))
  })
  return r
}
/** the squared distance between the segments [p1, q1] and [p2, q2] */
function segmentDistanceSquared(p1: any, q1: any, p2: any, q2: any): any {
  const d1 = q1.sub(p1).toVar(), d2 = q2.sub(p2).toVar(), r = p1.sub(p2).toVar()
  const a = dot(d1, d1).toVar(), e = dot(d2, d2).toVar(), f = dot(d2, r).toVar()
  const s = float(0).toVar(), t = float(0).toVar(), eps = float(1e-30)
  If(a.lessThanEqual(eps), () => {
    If(e.greaterThan(eps), () => { t.assign(clamp(f.div(e), 0, 1)) })
  }).Else(() => {
    const c = dot(d1, r).toVar()
    If(e.lessThanEqual(eps), () => { s.assign(clamp(c.negate().div(a), 0, 1)) }).Else(() => {
      const b = dot(d1, d2).toVar(), den = a.mul(e).sub(b.mul(b)).toVar()
      If(den.greaterThan(0), () => { s.assign(clamp(b.mul(f).sub(c.mul(e)).div(den), 0, 1)) })
      t.assign(b.mul(s).add(f).div(e))
      If(t.lessThan(0), () => { t.assign(0); s.assign(clamp(c.negate().div(a), 0, 1)) })
        .ElseIf(t.greaterThan(1), () => { t.assign(1); s.assign(clamp(b.sub(c).div(a), 0, 1)) })
    })
  })
  const d = p1.add(d1.mul(s)).sub(p2.add(d2.mul(t))).toVar()
  return dot(d, d)
}
/** a pair's distance: kind 0 a point (y0) and a face (y1, y2, y3), kind 1 two edges (y0 y1, y2 y3) */
function pairDistance(kind: any, y: any[]): any {
  const out = float(0).toVar()
  If(kind.equal(0), () => { out.assign(length(y[0].sub(closestOnTriangle(y[0], y[1], y[2], y[3])))) })
    .Else(() => { out.assign(sqrt(segmentDistanceSquared(y[0], y[1], y[2], y[3]))) })
  return out
}
/** the largest relative motion of the two sides of a pair */
function relativeMotion(kind: any, u: any[]): any {
  const point = max(max(length(u[0].sub(u[1])), length(u[0].sub(u[2]))), length(u[0].sub(u[3])))
  const edges = max(max(length(u[0].sub(u[2])), length(u[0].sub(u[3]))), max(length(u[1].sub(u[2])), length(u[1].sub(u[3]))))
  return select(kind.equal(0), point, edges)
}
const mostOf = (a: any, b: any) => max(max(length(a), length(b)), length(a.sub(b)))
/** conservative advancement: the time in [0, 1] the pair can move along its path (x + t u) before its distance falls to `floorValue` */
function advance(kind: any, x: any[], u: any[], bound: any, d0: any, floorValue: any, iterations: any): any {
  const result = float(1).toVar()
  If(bound.greaterThan(0), () => {
    const t = float(0).toVar(), d = float(d0).toVar(), ended = bool(false).toVar()
    Loop({ start: int(0), end: iterations, type: 'int', condition: '<', name: 'iteration' }, () => {
      If(d.greaterThan(floorValue).not(), () => { result.assign(t); ended.assign(true); Break() })
      t.addAssign(d.sub(floorValue).div(bound))
      If(t.greaterThanEqual(1), () => { result.assign(1); ended.assign(true); Break() })
      d.assign(pairDistance(kind, x.map((xk, k) => xk.add(u[k]!.mul(t)).toVar())))
    })
    If(ended.not(), () => { result.assign(t) })
  })
  return result
}

/** the barrier flow of one described operator, run on the renderer's device */
export class BarrierFlow {
  readonly renderer: WebGPURenderer
  readonly n: number
  readonly options: BarrierFlowOptions
  record!: BarrierFlowRecord
  #device: GPUDevice
  #made: { attribute: any; buffer: GPUBuffer }[] = []
  #programs = new Map<ProgramName, { node: any; limit: any; slots: any[] }>()
  #u: Record<string, any> = {}
  #buf: Record<string, { attribute: any; buffer: GPUBuffer; elements: number }> = {}
  #slotsOf = new Map<string, any[]>()

  /** `operator`: the description's barrier_flow operator; `start`, `target`: [n x 3]; `faces`: [f x 3]; `surface`: a label a vertex, or none */
  constructor(renderer: WebGPURenderer, operator: DocumentOperator, start: ArrayLike<number>, target: ArrayLike<number>, faces: Int32Array, surface: Int32Array | null) {
    if (operator.form !== 'barrier_flow') throw new Error(`operator '${operator.id}': the form is '${operator.form}', not barrier_flow`)
    const r = renderer as any, device: GPUDevice | undefined = r.backend?.device
    if (!device) throw new Error('barrier_flow: the renderer has no initialised WebGPU device')
    this.renderer = renderer; this.#device = device
    const p = operator.params ?? {}
    for (const k of ['separation', 'share', 'least', 'reach', 'max_rounds', 'max_iterations', 'band', 'resolution', 'step_share', 'tolerance', 'move_tolerance', 'max_steps', 'stall_steps'])
      if (typeof p[k] !== 'number') throw new Error(`operator '${operator.id}': the description states no number '${k}' (the session states every option)`)
    this.options = p as BarrierFlowOptions
    const n = (this.n = start.length / 3)
    if (!Number.isInteger(n) || target.length !== 3 * n) throw new Error(`barrier_flow: the start holds ${start.length} values and the target ${target.length}: three a vertex each`)
    if (faces.length % 3) throw new Error('barrier_flow: the faces are three vertices each')
    if (surface && surface.length !== n) throw new Error(`barrier_flow: the surface labelling holds ${surface.length} labels for ${n} vertices`)
    const o = this.options
    const { edges, meanEdge } = edgesOf(faces, start, n)
    const ne = edges.length / 2, nf = faces.length / 3, items = n + ne + nf
    const reach = o.reach > 0 ? o.reach : 2 * o.separation + meanEdge
    const least = o.least > 0 ? o.least : 1e-3 * meanEdge
    let largest = 0
    for (let i = 0; i < 3 * n; i++) largest = Math.max(largest, Math.abs(start[i]!), Math.abs(target[i]!))
    const resolution = Math.max(o.resolution, 32 * spacing32(largest))
    // THE GRID, fixed for the whole flow: cells of the reach over the start and the target with a margin of twice the reach (every box lies inside)
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
    for (let v = 0; v < n; v++) for (let a = 0; a < 3; a++) {
      lo[a] = Math.min(lo[a]!, start[3 * v + a]!, target[3 * v + a]!); hi[a] = Math.max(hi[a]!, start[3 * v + a]!, target[3 * v + a]!)
    }
    for (let a = 0; a < 3; a++) { lo[a] = lo[a]! - 2 * reach; hi[a] = hi[a]! + 2 * reach }
    let side = reach > 0 ? reach : 1
    const cellsOf = () => [0, 1, 2].map((a) => Math.max(1, Math.floor((hi[a]! - lo[a]!) / side) + 1)) as [number, number, number]
    let cells = cellsOf()
    while (cells[0] * cells[1] * cells[2] > 1 << 23) { side *= 1.25; cells = cellsOf() }
    const C = cells[0] * cells[1] * cells[2]
    const scanLength = 3 * C, block = Math.ceil(Math.sqrt(scanLength)), blocks = Math.ceil(scanLength / block)
    this.record = { steps: 0, reached: 0, held: 0, settled: false, stalled: false, largest_left: 0, largest_move: 0, resolution, grid: { cells, side }, rounds: 0, pairs_last: 0,
      pairs_most: 0, members_most: 0, programs: 0, dispatches: 0, reads_back: 0, bytes_read_back: 0, grown: 0, ms: {}, total_ms: 0 }

    // THE BUFFERS (made on the device only; the host keeps no copy)
    const vertices = new Float32Array(8 * n)   // the displacement from the target (x y z) label | u_x u_y u_z |u|
    const target32 = (this.#target32 = Float32Array.from(target))
    for (let v = 0; v < n; v++) { for (let a = 0; a < 3; a++) vertices[8 * v + a] = start[3 * v + a]! - target32[3 * v + a]!; vertices[8 * v + 3] = surface ? surface[v]! : 0 }
    const itemVertices = new Int32Array(3 * items).fill(-1)
    for (let v = 0; v < n; v++) itemVertices[3 * v] = v
    for (let e = 0; e < ne; e++) { itemVertices[3 * (n + e)] = edges[2 * e]!; itemVertices[3 * (n + e) + 1] = edges[2 * e + 1]! }
    itemVertices.set(faces, 3 * (n + ne))
    this.#make('vertices', 8 * n, 'float', vertices)
    this.#make('target', 3 * n, 'float', target32)
    this.#make('shares', 4 * n, 'uint')
    this.#make('stats', STAT_WORDS, 'uint')
    this.#make('items', 3 * items, 'int', itemVertices)
    this.#make('boxes', 8 * items, 'float')
    this.#make('counts', scanLength, 'int')
    this.#make('starts', scanLength + 1, 'int')
    this.#make('blocks', blocks, 'int')
    this.#make('members', 4 * items, 'int')
    this.#make('pairs', 5 * Math.max(1024, items), 'int')

    const U = this.#u
    const ints: Record<string, number> = { n, ne, nf, items, cx: cells[0], cy: cells[1], cz: cells[2], cellCount: C, scanLength, block, blocks, apply: 0, round: 0, pairCount: 0,
      maxRounds: o.max_rounds, maxIterations: o.max_iterations, labelled: surface ? 1 : 0, memberCapacity: 4 * items, pairCapacity: Math.max(1024, items) }
    const floats: Record<string, number> = { reach, separation: o.separation, least, inflateLeast: Math.max(least, resolution), share: o.share, band: o.band, cap: o.step_share * meanEdge,
      near: o.tolerance * meanEdge, side, ox: lo[0]!, oy: lo[1]!, oz: lo[2]!, resolution }
    for (const [k, v] of Object.entries(ints)) U[k] = uniform(v, 'int')
    for (const [k, v] of Object.entries(floats)) U[k] = uniform(v, 'float')
    this.still = o.move_tolerance * meanEdge
    this.near = floats.near!
    this.#build()
    this.record.programs = this.#programs.size
  }
  readonly still: number
  readonly near: number
  /** the targets as the device holds them (the positions read back are these plus the displacements) */
  #target32!: Float32Array

  #make(name: string, elements: number, type: 'float' | 'int' | 'uint', values?: Float32Array | Int32Array): void {
    const node = attributeArray(1, type)
    const buffer = this.#device.createBuffer({ label: `barrier_flow ${name}`, size: 4 * Math.max(4, elements), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST })
    ;(this.renderer as any).backend.get(node.value).buffer = buffer
    if (values) this.#device.queue.writeBuffer(buffer, 0, values as unknown as ArrayBuffer)
    const old = this.#buf[name]
    this.#buf[name] = { attribute: node.value, buffer, elements }
    this.#made.push({ attribute: node.value, buffer })
    if (old) {   // a grown buffer: every program's slot pointed at the new one, the old freed
      for (const slot of this.#slotsOf.get(name) ?? []) slot.value = node.value
      ;(this.renderer as any)._attributes?.delete(old.attribute); old.buffer.destroy()
      this.#made = this.#made.filter((m) => m.buffer !== old.buffer)
    }
  }
  /** a program's view of a buffer (a slot: pointed at the buffer again when it grows) */
  #slot(name: string, type: 'float' | 'int' | 'uint', atomic = false): any {
    let node = storage(this.#buf[name]!.attribute, type, 1)
    if (atomic) node = node.toAtomic()
    const list = this.#slotsOf.get(name) ?? []; list.push(node); this.#slotsOf.set(name, list)
    return node
  }
  #program(name: ProgramName, body: (t: any) => void): void {
    const limit = uniform(1, 'int')
    const node = Fn(() => { const t = int(instanceIndex).toVar(); If(t.lessThan(limit), () => body(t)) })().compute(1)
    this.#programs.set(name, { node, limit, slots: [] })
  }

  #build(): void {
    const U = this.#u
    const displacement = (b: any, v: any) => vec3(b.element(v.mul(8)), b.element(v.mul(8).add(1)), b.element(v.mul(8).add(2)))
    const targetOf = (t: any, v: any) => vec3(t.element(v.mul(3)), t.element(v.mul(3).add(1)), t.element(v.mul(3).add(2)))
    const position = (b: any, t: any, v: any) => targetOf(t, v).add(displacement(b, v))
    /** a pair's vertex relative to its first: the targets' difference plus the displacements' difference (each exact to its own size) */
    const relative = (b: any, t: any, v: any, first: any) => targetOf(t, v).sub(targetOf(t, first)).add(displacement(b, v).sub(displacement(b, first)))
    const motion = (b: any, v: any) => vec3(b.element(v.mul(8).add(4)), b.element(v.mul(8).add(5)), b.element(v.mul(8).add(6)))
    const shareOf = (s: any, v: any) => uintBitsToFloat(atomicLoad(s.element(v)))
    const kindOfItem = (i: any) => select(i.lessThan(U.n), int(0), select(i.lessThan(U.n.add(U.ne)), int(1), int(2)))
    const cellOf = (p: any) => clamp(ivec3(floor(p.sub(vec3(U.ox, U.oy, U.oz)).div(U.side))), ivec3(0, 0, 0), ivec3(U.cx.sub(1), U.cy.sub(1), U.cz.sub(1)))
    const cellIndex = (c0: any, c1: any, c2: any) => c0.mul(U.cy).add(c1).mul(U.cz).add(c2)
    const floorOf = (d0: any, sep: any) => {
      // THE BAND (#455, #462): a pair within max(band separation, resolution) below the separation is not brought closer (no room on either side of it)
      const lower = sep.sub(max(sep.mul(U.band), U.resolution))
      const f = select(d0.greaterThan(sep), sep.add(float(1).sub(U.share).mul(d0.sub(sep))),
        select(sep.greaterThan(0).and(d0.greaterThanEqual(lower)), d0, float(1).sub(U.share).mul(d0))).toVar()
      If(d0.greaterThan(U.least), () => { f.assign(max(f, U.least)) })
        .ElseIf(d0.greaterThan(U.least.mul(1e-6)), () => { f.assign(max(f, U.least.mul(1e-6))) })
        .Else(() => { f.assign(d0) })
      f.assign(max(f, min(d0, U.resolution)))
      return min(f, U.reach.mul(0.5)).toVar()
    }
    const separationOf = (vtx: any, q: any[]) => {
      const l0 = vtx.element(q[0].mul(8).add(3))
      const same = vtx.element(q[1].mul(8).add(3)).equal(l0).and(vtx.element(q[2].mul(8).add(3)).equal(l0)).and(vtx.element(q[3].mul(8).add(3)).equal(l0))
      return select(U.labelled.equal(1).and(same), float(0), U.separation)
    }

    // THE PROPOSAL AND THE MOVE (a vertex a thread)
    {
      const vtx = this.#slot('vertices', 'float'), s = this.#slot('shares', 'uint', true), stats = this.#slot('stats', 'uint', true)
      this.#program('move_propose', (v) => {
        const p = displacement(vtx, v).toVar()   // from the target: the target is at 0
        If(U.apply.equal(1), () => {
          const u = motion(vtx, v).toVar(), ulen = vtx.element(v.mul(8).add(7)).toVar(), sv = shareOf(s, v).toVar(), moved = float(0).toVar()
          If(length(p).lessThanEqual(U.cap).and(sv.equal(1)), () => { p.assign(vec3(0, 0, 0)); moved.assign(ulen) })
            .Else(() => { p.assign(p.add(u.mul(sv))); moved.assign(sv.mul(ulen)) })
          vtx.element(v.mul(8)).assign(p.x); vtx.element(v.mul(8).add(1)).assign(p.y); vtx.element(v.mul(8).add(2)).assign(p.z)
          atomicMax(stats.element(2), floatBitsToUint(moved))
          If(sv.equal(0).and(ulen.greaterThan(0)), () => { atomicAdd(stats.element(3), uint(1)) })
        })
        const d = p.negate().toVar(), l = length(d).toVar()
        const u = d.mul(select(l.greaterThan(U.cap), U.cap.div(l), float(1))).toVar()
        vtx.element(v.mul(8).add(4)).assign(u.x); vtx.element(v.mul(8).add(5)).assign(u.y); vtx.element(v.mul(8).add(6)).assign(u.z); vtx.element(v.mul(8).add(7)).assign(length(u))
        const one = floatBitsToUint(float(1))
        atomicStore(s.element(v), one); atomicStore(s.element(v.add(U.n)), one); atomicStore(s.element(v.add(U.n.mul(2))), uint(0)); atomicStore(s.element(v.add(U.n.mul(3))), uint(0))
        atomicMax(stats.element(0), floatBitsToUint(l))
        If(l.lessThanEqual(U.near), () => { atomicAdd(stats.element(1), uint(1)) })
      })
    }
    // an item's box: its vertices' positions and steps, inflated by half the floor a pair of it can have (at most a quarter of the reach)
    const boxOf = (vtx: any, target: any, itemsBuf: any, i: any, write: (lo: any, hi: any, largest: any) => void) => {
      const lo = vec3(BIG, BIG, BIG).toVar(), hi = vec3(-BIG, -BIG, -BIG).toVar(), largest = float(0).toVar()
      for (let j = 0; j < 3; j++) {
        const v = itemsBuf.element(i.mul(3).add(j)).toVar()
        If(v.greaterThanEqual(0), () => {
          const x = position(vtx, target, v).toVar(), y = x.add(motion(vtx, v)).toVar()
          lo.assign(min(lo, min(x, y))); hi.assign(max(hi, max(x, y)))
          largest.assign(max(largest, vtx.element(v.mul(8).add(7))))
        })
      }
      const half = min(U.reach.mul(0.25), U.separation.add(U.inflateLeast).mul(0.5).add(float(1).sub(U.share).div(U.share).mul(largest))).toVar()
      write(lo.sub(half), hi.add(half), largest)
    }
    const boxRead = (boxes: any, i: any) => ({ lo: vec3(boxes.element(i.mul(8)), boxes.element(i.mul(8).add(1)), boxes.element(i.mul(8).add(2))),
      hi: vec3(boxes.element(i.mul(8).add(4)), boxes.element(i.mul(8).add(5)), boxes.element(i.mul(8).add(6))), moves: boxes.element(i.mul(8).add(3)) })
    const overCells = (a: any, b: any, body: (c: any) => void) => {
      Loop({ start: a.x, end: b.x, type: 'int', condition: '<=', name: 'c0' }, ({ c0 }: any) => {
        Loop({ start: a.y, end: b.y, type: 'int', condition: '<=', name: 'c1' }, ({ c1 }: any) => {
          Loop({ start: a.z, end: b.z, type: 'int', condition: '<=', name: 'c2' }, ({ c2 }: any) => { body(cellIndex(c0, c1, c2)) })
        })
      })
    }
    // THE BOXES (an item a thread): the box, whether the item moves, and its cells counted (by kind)
    {
      const vtx = this.#slot('vertices', 'float').toReadOnly(), target = this.#slot('target', 'float').toReadOnly(), itemsBuf = this.#slot('items', 'int').toReadOnly()
      const boxes = this.#slot('boxes', 'float'), counts = this.#slot('counts', 'int', true)
      this.#program('boxes', (i) => {
        boxOf(vtx, target, itemsBuf, i, (lo, hi, largest) => {
          const blo = lo.toVar(), bhi = hi.toVar()
          boxes.element(i.mul(8)).assign(blo.x); boxes.element(i.mul(8).add(1)).assign(blo.y); boxes.element(i.mul(8).add(2)).assign(blo.z)
          boxes.element(i.mul(8).add(3)).assign(select(largest.greaterThan(0), float(1), float(0)))
          boxes.element(i.mul(8).add(4)).assign(bhi.x); boxes.element(i.mul(8).add(5)).assign(bhi.y); boxes.element(i.mul(8).add(6)).assign(bhi.z)
          const base = kindOfItem(i).mul(U.cellCount).toVar()
          overCells(cellOf(blo).toVar(), cellOf(bhi).toVar(), (c) => { atomicAdd(counts.element(base.add(c)), int(1)) })
        })
      })
    }
    // THE SCAN: each block's sum; the blocks' exclusive sums (one thread) and the total; each cell's start, and its cursor
    {
      const counts = this.#slot('counts', 'int').toReadOnly(), blocks = this.#slot('blocks', 'int')
      this.#program('scan_blocks', (j) => {
        const sum = int(0).toVar(), end = min(j.add(1).mul(U.block), U.scanLength).toVar()
        Loop({ start: j.mul(U.block), end, type: 'int', condition: '<', name: 'i' }, ({ i }: any) => { sum.addAssign(counts.element(i)) })
        blocks.element(j).assign(sum)
      })
    }
    {
      const blocks = this.#slot('blocks', 'int'), starts = this.#slot('starts', 'int'), stats = this.#slot('stats', 'uint', true)
      this.#program('scan_sums', () => {
        const run = int(0).toVar()
        Loop({ start: int(0), end: U.blocks, type: 'int', condition: '<', name: 'j' }, ({ j }: any) => {
          const c = blocks.element(j).toVar(); blocks.element(j).assign(run); run.addAssign(c)
        })
        starts.element(U.scanLength).assign(run)
        atomicStore(stats.element(5), uint(run))
      })
    }
    {
      const counts = this.#slot('counts', 'int'), blocks = this.#slot('blocks', 'int').toReadOnly(), starts = this.#slot('starts', 'int')
      this.#program('scan_write', (j) => {
        const run = blocks.element(j).toVar(), end = min(j.add(1).mul(U.block), U.scanLength).toVar()
        Loop({ start: j.mul(U.block), end, type: 'int', condition: '<', name: 'i' }, ({ i }: any) => {
          const c = counts.element(i).toVar(); starts.element(i).assign(run); counts.element(i).assign(run); run.addAssign(c)
        })
      })
    }
    // THE MEMBERS (an item a thread): written into its cells' slots
    {
      const boxes = this.#slot('boxes', 'float').toReadOnly(), cursor = this.#slot('counts', 'int', true), members = this.#slot('members', 'int')
      this.#program('members', (i) => {
        const b = boxRead(boxes, i), base = kindOfItem(i).mul(U.cellCount).toVar()
        overCells(cellOf(b.lo).toVar(), cellOf(b.hi).toVar(), (c) => {
          const slot = atomicAdd(cursor.element(base.add(c)), int(1)).toVar()
          If(slot.lessThan(U.memberCapacity), () => { members.element(slot).assign(i) })
        })
      })
    }
    // THE PAIR SEARCH (a moving item a thread)
    {
      const vtx = this.#slot('vertices', 'float').toReadOnly(), itemsBuf = this.#slot('items', 'int').toReadOnly(), boxes = this.#slot('boxes', 'float').toReadOnly()
      const starts = this.#slot('starts', 'int').toReadOnly(), members = this.#slot('members', 'int').toReadOnly(), pairs = this.#slot('pairs', 'int'), stats = this.#slot('stats', 'uint', true)
      const target = this.#slot('target', 'float').toReadOnly()
      this.#program('pairs', (a) => {
        const ba = boxRead(boxes, a)
        If(ba.moves.greaterThan(0), () => {
          const ka = kindOfItem(a).toVar(), kb = int(2).sub(ka).toVar(), base = kb.mul(U.cellCount).toVar()
          const alo = ba.lo.toVar(), ahi = ba.hi.toVar(), ra = cellOf(alo).toVar(), rb = cellOf(ahi).toVar()
          const va = [0, 1, 2].map((j) => itemsBuf.element(a.mul(3).add(j)).toVar())
          overCells(ra, rb, (c) => {
            const cell = c.toVar()
            Loop({ start: starts.element(base.add(cell)), end: starts.element(base.add(cell).add(1)), type: 'int', condition: '<', name: 'm' }, ({ m }: any) => {
              const b = members.element(m).toVar(), bb = boxRead(boxes, b), moving = bb.moves.greaterThan(0)
              // two moving items: found from one of them (the point of a point and a face, the lower of two edges)
              If(moving.and(ka.equal(1).and(b.lessThan(a)).or(ka.equal(2))), () => { Continue() })
              const blo = bb.lo.toVar(), bhi = bb.hi.toVar()
              If(alo.x.lessThanEqual(bhi.x).and(blo.x.lessThanEqual(ahi.x)).and(alo.y.lessThanEqual(bhi.y)).and(blo.y.lessThanEqual(ahi.y))
                .and(alo.z.lessThanEqual(bhi.z)).and(blo.z.lessThanEqual(ahi.z)).not(), () => { Continue() })
              // the first cell both boxes share
              const first = max(ra, cellOf(blo)).toVar()
              If(cellIndex(first.x, first.y, first.z).notEqual(cell), () => { Continue() })
              const vb = [0, 1, 2].map((j) => itemsBuf.element(b.mul(3).add(j)).toVar())
              If(ka.equal(0).and(vb[0]!.equal(va[0]).or(vb[1]!.equal(va[0])).or(vb[2]!.equal(va[0]))), () => { Continue() })
              If(ka.equal(2).and(va[0]!.equal(vb[0]).or(va[1]!.equal(vb[0])).or(va[2]!.equal(vb[0]))), () => { Continue() })
              If(ka.equal(1).and(va[0]!.equal(vb[0]).or(va[0]!.equal(vb[1])).or(va[1]!.equal(vb[0])).or(va[1]!.equal(vb[1]))), () => { Continue() })
              const q = [0, 1, 2, 3].map(() => int(0).toVar()), kind = select(ka.equal(1), int(1), int(0)).toVar()
              If(ka.equal(0), () => { q[0]!.assign(va[0]); q[1]!.assign(vb[0]); q[2]!.assign(vb[1]); q[3]!.assign(vb[2]) })
                .ElseIf(ka.equal(2), () => { q[0]!.assign(vb[0]); q[1]!.assign(va[0]); q[2]!.assign(va[1]); q[3]!.assign(va[2]) })
                .ElseIf(a.lessThan(b), () => { q[0]!.assign(va[0]); q[1]!.assign(va[1]); q[2]!.assign(vb[0]); q[3]!.assign(vb[1]) })
                .Else(() => { q[0]!.assign(vb[0]); q[1]!.assign(vb[1]); q[2]!.assign(va[0]); q[3]!.assign(va[1]) })
              const x = q.map((v) => relative(vtx, target, v, q[0]).toVar()), u = q.map((v) => motion(vtx, v).toVar())
              const fall = select(kind.equal(0), max(max(mostOf(u[0], u[1]), mostOf(u[0], u[2])), mostOf(u[0], u[3])),
                max(max(mostOf(u[0], u[2]), mostOf(u[0], u[3])), max(mostOf(u[1], u[2]), mostOf(u[1], u[3])))).toVar()
              If(fall.greaterThan(0).not(), () => { Continue() })
              const d0 = pairDistance(kind, x)
              If(d0.greaterThan(0).not(), () => { Continue() })
              If(d0.sub(fall).lessThan(floorOf(d0, separationOf(vtx, q))).not(), () => { Continue() })
              const at = int(atomicAdd(stats.element(4), uint(1))).toVar()
              If(at.lessThan(U.pairCapacity), () => {
                const w = at.mul(5)
                pairs.element(w).assign(q[0]); pairs.element(w.add(1)).assign(q[1]); pairs.element(w.add(2)).assign(q[2])
                pairs.element(w.add(3)).assign(select(kind.equal(1), q[3]!.add(1).negate(), q[3]))
                pairs.element(w.add(4)).assign(floatBitsToInt(d0))
              })
            })
          })
        })
      })
    }
    // ONE ROUND (a pair a thread): tested in the first round, then only when one of its vertices was lowered in the last round
    {
      const vtx = this.#slot('vertices', 'float').toReadOnly(), pairs = this.#slot('pairs', 'int').toReadOnly(), s = this.#slot('shares', 'uint', true), stats = this.#slot('stats', 'uint', true)
      const target = this.#slot('target', 'float').toReadOnly()
      this.#program('round_pairs', (p) => {
        const w = p.mul(5), coded = pairs.element(w.add(3)).toVar(), kind = select(coded.lessThan(0), int(1), int(0)).toVar()
        const q = [pairs.element(w).toVar(), pairs.element(w.add(1)).toVar(), pairs.element(w.add(2)).toVar(), select(coded.lessThan(0), coded.negate().sub(1), coded).toVar()]
        const changed = q.map((v) => atomicLoad(s.element(v.add(U.n.mul(2)))).notEqual(uint(0)))
        If(U.round.greaterThan(0).and(changed[0].or(changed[1]).or(changed[2]).or(changed[3]).not()), () => { Return() })
        const shares = q.map((v) => shareOf(s, v).toVar())
        const x = q.map((v) => relative(vtx, target, v, q[0]).toVar()), u = q.map((v, k) => motion(vtx, v).mul(shares[k]).toVar())
        const d0 = intBitsToFloat(pairs.element(w.add(4))).toVar()
        const bound = relativeMotion(kind, u).toVar()
        const accept = floorOf(d0, separationOf(vtx, q)), stop = accept.add(d0.sub(accept).mul(0.1)).toVar()
        const t = advance(kind, x, u, bound, d0, accept, U.maxIterations).toVar()
        If(t.lessThan(1), () => { t.assign(advance(kind, x, u, bound, d0, stop, U.maxIterations)) })
        If(t.lessThan(1), () => {
          const hold = U.round.greaterThanEqual(U.maxRounds)
          q.forEach((v, k) => {
            const value = floatBitsToUint(select(hold, float(0), shares[k]!.mul(t))).toVar()
            const old = atomicMin(s.element(v.add(U.n)), value).toVar()
            If(value.lessThan(old), () => { atomicStore(s.element(v.add(U.n.mul(3))), uint(1)) })
          })
          atomicAdd(stats.element(int(8).add(U.round.mod(4))), uint(1))
        })
      })
    }
    // THE SETTLING (a vertex a thread): the round's shares taken, its lowered vertices marked for the next round
    {
      const s = this.#slot('shares', 'uint', true)
      this.#program('settle', (v) => {
        atomicStore(s.element(v), atomicLoad(s.element(v.add(U.n))))
        atomicStore(s.element(v.add(U.n.mul(2))), atomicLoad(s.element(v.add(U.n.mul(3)))))
        atomicStore(s.element(v.add(U.n.mul(3))), uint(0))
      })
    }
  }

  // ── the run ──
  #profile = false
  #dispatch(name: ProgramName, threads: number): Promise<void> | void {
    const p = this.#programs.get(name)!
    p.limit.value = threads
    p.node.count = Math.max(1, threads)
    const started = this.#profile ? performance.now() : 0
    ;(this.renderer as any).compute(p.node)
    this.record.dispatches++
    if (this.#profile) return this.#device.queue.onSubmittedWorkDone().then(() => { this.record.ms[name] = (this.record.ms[name] ?? 0) + performance.now() - started })
  }
  #clear(name: string, fromWord = 0, words?: number): void {
    const b = this.#buf[name]!, encoder = this.#device.createCommandEncoder()
    encoder.clearBuffer(b.buffer, 4 * fromWord, 4 * (words ?? b.elements - fromWord))
    this.#device.queue.submit([encoder.finish()])
  }
  async #read(name: string, fromWord: number, words: number): Promise<ArrayBuffer> {
    const b = this.#buf[name]!, size = 4 * words
    const staging = this.#device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
    const encoder = this.#device.createCommandEncoder()
    encoder.copyBufferToBuffer(b.buffer, 4 * fromWord, staging, 0, size)
    this.#device.queue.submit([encoder.finish()])
    await staging.mapAsync(GPUMapMode.READ)
    const out = staging.getMappedRange().slice(0)
    staging.unmap(); staging.destroy()
    this.record.reads_back++; this.record.bytes_read_back += size
    return out
  }
  /** a buffer grown to hold `elements` (by half again, at most the device's binding limit) */
  #grow(name: string, elements: number, capacity: string, per: number): void {
    const limit = this.#device.limits.maxStorageBufferBindingSize
    const want = Math.ceil(elements * 1.5)
    if (4 * want * per > limit) throw new Error(`barrier_flow: ${elements} ${name} need ${4 * want * per} bytes, above the device's binding limit of ${limit}`)
    this.#make(name, want * per, 'int')
    this.#u[capacity].value = want
    this.record.grown++
  }

  /** the flow, run to its end; the positions read back ([n x 3]) */
  async run(options: { profile?: boolean } = {}): Promise<Float32Array> {
    this.#profile = options.profile === true
    const started = performance.now(), o = this.options, U = this.#u, n = this.n, rec = this.record
    const items = U.items.value as number, blocks = U.blocks.value as number
    this.#clear('stats')
    U.apply.value = 0
    await this.#dispatch('move_propose', n)
    let steps = 0, best = -1, lastBest = 0, held = 0, largestMove = 0, settled = false, stalled = false, largestLeft = 0, atTarget = 0
    for (;;) {
      const st = await this.#read('stats', 0, 4), f = new Float32Array(st), u32 = new Uint32Array(st)
      largestLeft = f[0]!; atTarget = u32[1]!
      if (steps > 0) {
        largestMove = f[2]!; held = u32[3]!
        if (largestMove <= this.still) { settled = true; break }
      }
      if (steps >= o.max_steps) break
      if (largestLeft <= this.near) { settled = true; break }
      if (atTarget > best) { best = atTarget; lastBest = steps }
      else if (o.stall_steps > 0 && steps - lastBest >= o.stall_steps) { stalled = true; break }
      // the grid
      this.#clear('counts')
      await this.#dispatch('boxes', items)
      await this.#dispatch('scan_blocks', blocks)
      await this.#dispatch('scan_sums', 1)
      await this.#dispatch('scan_write', blocks)
      const memberships = new Uint32Array(await this.#read('stats', 5, 1))[0]!
      rec.members_most = Math.max(rec.members_most, memberships)
      if (memberships > (U.memberCapacity.value as number)) this.#grow('members', memberships, 'memberCapacity', 1)
      await this.#dispatch('members', items)
      // the pairs
      let pairs = 0
      for (;;) {
        this.#clear('stats', 4, 1)
        await this.#dispatch('pairs', items)
        pairs = new Uint32Array(await this.#read('stats', 4, 1))[0]!
        if (pairs <= (U.pairCapacity.value as number)) break
        this.#grow('pairs', pairs, 'pairCapacity', 5)
      }
      rec.pairs_last = pairs; rec.pairs_most = Math.max(rec.pairs_most, pairs)
      // the rounds, four between reads of whether the last one lowered a share
      if (pairs > 0) {
        for (let r = 0; ; ) {
          this.#clear('stats', 8, 4)
          for (let k = 0; k < 4; k++, r++) {
            U.round.value = r
            await this.#dispatch('round_pairs', pairs)
            await this.#dispatch('settle', n)
          }
          rec.rounds += 4
          if (new Uint32Array(await this.#read('stats', 8 + ((r - 1) % 4), 1))[0] === 0) break
        }
      }
      this.#clear('stats', 0, 4)
      U.apply.value = 1
      await this.#dispatch('move_propose', n)
      steps++
    }
    const values = new Float32Array(await this.#read('vertices', 0, 8 * n)), positions = new Float32Array(3 * n)
    for (let v = 0; v < n; v++) for (let a = 0; a < 3; a++) positions[3 * v + a] = this.#target32[3 * v + a]! + values[8 * v + a]!   // the target plus the displacement, rounded once
    Object.assign(rec, { steps, reached: atTarget, held, settled, stalled, largest_left: largestLeft, largest_move: largestMove, total_ms: performance.now() - started })
    return positions
  }

  /** every buffer and program freed */
  dispose(): void {
    for (const p of this.#programs.values()) p.node.dispose?.()
    for (const m of this.#made) { (this.renderer as any)._attributes?.delete(m.attribute); m.buffer.destroy() }
    this.#programs.clear(); this.#made = []
  }
}

/** a description whose one operator is a barrier flow, run on the renderer: the start `x` and `target` (input fields), the `faces` and optional `surface` (arrays)
 *  by the ids the description gives them. Returns the flowed positions [n x 3] and the record; the device's buffers are freed. */
export async function runBarrierFlow(renderer: WebGPURenderer, document: CompositionDocument,
  given: { arrays: Record<string, ArrayLike<number>>; inputs: Record<string, ArrayLike<number>> }, options: { profile?: boolean } = {}): Promise<{ positions: Float32Array; record: BarrierFlowRecord; output: string }> {
  const ops = document.operators.filter((op) => op.form === 'barrier_flow')
  if (ops.length !== 1 || document.operators.length !== 1) throw new Error('runBarrierFlow: the description holds one operator, of the form barrier_flow')
  const op = ops[0]!, need = (id: string | undefined, what: string, from: Record<string, ArrayLike<number>>) => {
    if (id === undefined || !from[id]) throw new Error(`runBarrierFlow: the ${what} (${id ?? 'not named'}) was not given`)
    return from[id]!
  }
  const asInt = (v: ArrayLike<number>) => (v instanceof Int32Array ? v : Int32Array.from(v))
  const flow = new BarrierFlow(renderer, op, need(op.inputs.x, 'start x', given.inputs), need(op.inputs.target, 'target', given.inputs), asInt(need(op.inputs.faces, 'faces', given.arrays)),
    op.inputs.surface !== undefined ? asInt(need(op.inputs.surface, 'surface labelling', given.arrays)) : null)
  try {
    const positions = await flow.run(options)
    return { positions, record: flow.record, output: op.output }
  } finally { flow.dispose() }
}
