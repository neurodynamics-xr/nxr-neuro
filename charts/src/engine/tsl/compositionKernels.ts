/**
 * THE KERNELS of the TSL engine for a described composition: one function a form, each writing the shader of one step. A step is written for the GPU
 * (compute rule 12): each input value is read once and reused from registers for every output that shares it (a thread makes several channels or rows),
 * a pointwise step that follows is applied to the value before it is written (the epilogue, `context.write`), and the sizes (cells, channels, a lattice's axes,
 * offsets) are uniforms (`context.size`), so one program serves every step of a kind at any shapes; only the numbers that shape the program's text (how many
 * outputs a thread makes: `context.fixed`) set it apart.
 *
 * Values are [cells x channels], channels fastest. Forms, their cost, and the values a thread reads for the outputs it makes:
 *   expression      O(cells x components): the coordinates (a lattice's from the cell's index, points' positions once a cell) and the input fields it reads by role,
 *                  each once a cell (a one-cell field's value at every cell)
 *   threshold, add, multiply, maximum   O(size): one read an output; an array operand is read by index (channel, cell or element), a one-cell field by channel or its one value
 *   restriction     O(output): a gather, one read an output
 *   neighbour_sum   O(cells x K x channels): a thread makes up to 8 adjacent channels of a cell, so a cell's row of the table is read once for them all
 *   convolution     O(voxels x Cout x Cin x k^3): a thread makes up to 16 output channels of 2 adjacent voxels: each input value (a tap's Cin channels, contiguous) is read once
 *                   for the 16 channels, each weight once for the 2 voxels; the bias, the added field and the rectifier in the same thread
 *   sample_at_points  O(points x C x 8): a thread makes up to 8 adjacent channels of a point: the point, its eight corners and their weights made once for them, each
 *                   corner's channels read contiguous (8 reads an output, the least a trilinear read has without a cache)
 *   reduce          O(cells x C): a thread reads G = up to 8 contiguous channels of cells a whole grid of threads apart (one read an input value, no reuse to be had), the
 *                   workgroup combines its threads' extremes in workgroup memory, a second pass combines the workgroups' (at most 256 a channel); a NaN gives NaN
 *   dense, over the channels  O(cells x Cout x Cin): a thread makes up to 16 output channels of a cell: each input value is read once for 16 products
 *   channel_map     O(cells x Cout x (sum of Cin) [+ cells x K x Cout]): over the stacked inputs of the channel_maps fused into it, with the biases, the added field
 *                  (or the neighbour sum that makes it, summed in the thread) and the rectifier in the same thread. Cout a multiple of 8 and at least 16: TILED
 *                  (`mapChannelsTiled`): a workgroup stages a tile of 32 cells x 8 input channels and the weights' tile in workgroup memory, each value read from
 *                  global memory once a tile, and a thread makes 4 cells x Cout/8 channels from workgroup memory; otherwise 16 channels of a cell a thread
 *   dense, over the cells     O(rows x cells x channels): a workgroup makes 4 rows of up to 4 adjacent channels, its 64 threads splitting the sum over the cells
 *                             (partial sums added in workgroup memory): each matrix value read once, each input value once a workgroup for 4 rows' products
 * A form to come is one more entry of `KERNELS` and of `REALISED_FORMS` (compositionPlan.ts).
 */
// @ts-ignore — three/tsl runtime types are looser than the build-time export
import { If, Loop, abs, acos, asin, atan, ceil, clamp, cos, exp, float, floatBitsToInt, floor, int, intBitsToFloat, log, max, min, pow, select, sign, sin, sqrt, tan, workgroupArray, workgroupBarrier } from 'three/tsl'
import { WORKGROUP_THREADS, reduceWorkgroups, type DocumentOperator, type PlannedField, type PlannedStep } from './compositionPlan'
import { parseFormula, type Formula } from './formula'

/* eslint-disable @typescript-eslint/no-explicit-any */

/** what a kernel is given: its step, the buffers its operands and output are, and the two ways to write a program */
export interface KernelContext {
  step: PlannedStep
  operator: DocumentOperator
  params: Record<string, any>
  /** a field of the document */
  field(id: string): PlannedField
  /** an array's shape */
  arrayShape(id: string): number[]
  /** the storage node (a program's slot) of a field or an array */
  buffer(id: string): any
  /** write `value` at flat index `i` of the step's output, after the epilogue's pointwise steps */
  write(i: any, value: any): void
  /** the value of a pointwise operator (add, multiply, maximum, threshold) applied to a running value at flat index `i` (its other operand read there) */
  pointwise(operator: DocumentOperator, running: any, i: any): any
  /** the program's next pass: `body` runs once a thread, `threads` threads, in order after the passes made before it. `guarded: false` runs it for every thread of whole
   *  workgroups (the thread count a multiple of the workgroup's 64 threads), so that the body may use workgroup barriers */
  pass(threads: number, body: (t: any) => void, guarded?: boolean): void
  /** a buffer of `elements` floats shared by the program's passes (a reduction's partial results; made at the largest size a step of the program asks for) */
  scratch(elements: number): any
  /** a size the program reads from an integer uniform (cells, channels, a lattice's axis, an offset): each step of the program sets its own value before its dispatch */
  size(name: string, value: number): any
  /** a number that shapes the program's text (how many outputs a thread makes, a branch taken on a size): part of the program's structure, returned as given */
  fixed<T>(name: string, value: T): T
}

/** the parameters a form reads as sizes (`context.size`), not as part of its program's structure: a slice at any index along one axis is one program */
export const UNIFORM_PARAMS: Record<string, readonly string[]> = { restriction: ['index'] }

/** the most channels of a count that divide it evenly and do not exceed `most`: how many outputs a thread makes */
export const group = (count: number, most: number): number => { for (let g = Math.min(count, most); ; g--) if (count % g === 0) return g }
const accumulators = (g: number, start: () => any): any[] => Array.from({ length: g }, () => start().toVar())

/** the outputs a thread makes, by kind of step (a channel map to fewer than 16 channels, or a count not a multiple of 8; the others are tiled: MAP_TILE). Measured for channel_map on 655,368 cells x 64 channels (Apple GPU, 2026-12-18): 16 channels x 1 cell (2.8 s for the
 *  network's 254 map steps) beat 8 x 1 (4.1 s), 32 x 1 (3.0 s), 16 x 4 cells (3.4 s) and 16 x 4 cells with a workgroup on one group of channels (6.0 s) */
export const GROUPS = { denseChannels: 16, denseCells: 1, convolutionChannels: 16, convolutionVoxels: 2, denseRows: 4, denseChannelsOfCells: 4, gather: 8, reduceChannels: 8 }

/** a 4 x 4 transform (16 numbers row-major, or four rows) as 16 numbers */
const flatten = (m: number[] | number[][]): number[] => (m as any[]).flat()

/** the inverse of a 4 x 4 affine transform (16 numbers row-major) by Gauss-Jordan elimination with partial pivoting, in double precision */
export function invertAffine(m: number[]): number[] {
  const a = Array.from({ length: 4 }, (_, r) => [...m.slice(4 * r, 4 * r + 4), ...[0, 1, 2, 3].map((c) => (c === r ? 1 : 0))])
  for (let col = 0; col < 4; col++) {
    let pivot = col
    for (let r = col + 1; r < 4; r++) if (Math.abs(a[r]![col]!) > Math.abs(a[pivot]![col]!)) pivot = r
    if (Math.abs(a[pivot]![col]!) < 1e-300) throw new Error('the voxel-to-mm transform is singular')
    ;[a[col], a[pivot]] = [a[pivot]!, a[col]!]
    const scale = a[col]![col]!
    a[col] = a[col]!.map((v) => v / scale)
    for (let r = 0; r < 4; r++) if (r !== col) { const f = a[r]![col]!; a[r] = a[r]!.map((v, k) => v - f * a[col]![k]!) }
  }
  return a.flatMap((row) => row.slice(4))
}

// ── the formula language to one shader expression ──

/** a power: a whole exponent written out as products (a negative base is defined), any other as pow, with the sign a whole exponent gives a negative base */
function power(base: any, exponent: Formula, compile: (f: Formula) => any): any {
  const whole = exponent.kind === 'number' ? exponent.value : exponent.kind === 'negate' && exponent.argument.kind === 'number' ? -exponent.argument.value : null
  if (whole !== null && Number.isInteger(whole) && Math.abs(whole) <= 32) {
    if (whole === 0) return float(1)
    const b = base.toVar(), n = Math.abs(whole)
    let r: any = b
    for (let k = 1; k < n; k++) r = r.mul(b)
    return whole < 0 ? float(1).div(r) : r
  }
  const b = base.toVar(), y = compile(exponent).toVar()
  const isWhole = y.equal(floor(y)), odd = floor(y).sub(floor(y.mul(0.5)).mul(2)).notEqual(0)
  return select(b.lessThan(0).and(isWhole), pow(abs(b), y).mul(select(odd, float(-1), float(1))), pow(b, y))
}

/** a formula as one shader expression: `variable` gives a coordinate's value by name */
export function compileFormula(f: Formula, variable: (name: string) => any): any {
  const compile = (g: Formula): any => compileFormula(g, variable)
  switch (f.kind) {
    case 'number': return float(f.value)
    case 'variable': return variable(f.name)
    case 'negate': return compile(f.argument).negate()
    case 'binary': {
      if (f.operator === '^') return power(compile(f.left), f.right, compile)
      const a = compile(f.left), b = compile(f.right)
      return f.operator === '+' ? a.add(b) : f.operator === '-' ? a.sub(b) : f.operator === '*' ? a.mul(b) : a.div(b)
    }
    case 'call': {
      const [a, b] = f.arguments.map(compile) as [any, any]
      switch (f.name) {
        case 'sin': return sin(a)
        case 'cos': return cos(a)
        case 'tan': return tan(a)
        case 'asin': return asin(a)
        case 'acos': return acos(a)
        case 'atan': return atan(a)
        case 'sinh': { const x = a.toVar(); return exp(x).sub(exp(x.negate())).mul(0.5) }
        case 'cosh': { const x = a.toVar(); return exp(x).add(exp(x.negate())).mul(0.5) }
        case 'tanh': { const x = a.toVar(), e = exp(abs(x).mul(-2)).toVar(); return select(x.greaterThan(0), float(1), float(-1)).mul(float(1).sub(e)).div(float(1).add(e)) }
        case 'exp': return exp(a)
        case 'log': return log(a)
        case 'log10': return log(a).mul(Math.LOG10E)
        case 'sqrt': return sqrt(a)
        case 'abs': return abs(a)
        case 'floor': return floor(a)
        case 'ceil': return ceil(a)
        case 'sign': return sign(a)
        case 'atan2': { const y = a.toVar(), x = b.toVar(); return select(y.equal(0).and(x.equal(0)), float(0), atan(y, x)) }   // the origin's angle is 0, as in C (WGSL leaves it undefined)
        case 'pow': return power(a, f.arguments[1]!, compile)
        case 'min': return min(a, b)
        case 'max': return max(a, b)
        case 'hypot': { const x = a.toVar(), y = b.toVar(); return sqrt(x.mul(x).add(y.mul(y))) }
      }
      throw new Error(`the function '${f.name}' is not one of the formula language`)
    }
  }
}

// ── the coordinates a formula reads, from the manifold's attributes ──

/** a coordinates document (`params.coordinates`) of an expression: the value of each name it offers at the cell `index`, made when asked */
function coordinateReader(c: any, index: any, positions: any): (name: string) => any {
  const made = new Map<string, any>()
  const own = (make: (name: string) => any) => (name: string): any => {
    if (!made.has(name)) made.set(name, make(name))
    return made.get(name)
  }
  switch (c.kind) {
    case 'line': return own((name) => {
      if (name !== c.names[0]) throw new Error(`the line offers '${c.names[0]}', not '${name}'`)
      return float(index).mul(c.spacing).add(c.origin)
    })
    case 'lattice': {
      const [, H, W] = c.shape as number[]
      const i = index.div(int(H! * W!)).toVar(), j = index.div(int(W!)).mod(int(H!)).toVar(), k = index.mod(int(W!)).toVar()
      const m = c.voxel_to_mm, at = (r: number, q: number): number => (Array.isArray(m[0]) ? m[r][q] : m[4 * r + q])
      const axes = [i, j, k]
      return own((name) => {
        const axis = (c.names as string[]).slice(0, 3).indexOf(name)
        if (axis >= 0) return float(axes[axis])
        const row = ['x', 'y', 'z'].indexOf(name)
        if (row < 0) throw new Error(`the lattice offers ${c.names.join(', ')}, not '${name}'`)
        return float(i).mul(at(row, 0)).add(float(j).mul(at(row, 1))).add(float(k).mul(at(row, 2))).add(at(row, 3))
      })
    }
    case 'positions': return own((name) => {
      const axis = ['x', 'y', 'z'].indexOf(name)
      if (axis < 0 || !positions) throw new Error(`the points offer x, y, z, not '${name}'`)
      return positions.element(index.mul(3).add(axis))
    })
    case 'product': {
      // a cell of a product is a cell of each factor, the first factor fastest
      let stride = 1
      const readers = (c.factors as any[]).map((factor) => {
        const local = index.div(int(stride)).mod(int(factor.count))
        stride *= factor.count
        return { names: factor.names as string[], read: coordinateReader(factor, local.toVar(), positions) }
      })
      return own((name) => {
        const owner = readers.find((r) => r.names.includes(name))
        if (!owner) throw new Error(`the product offers ${c.names.join(', ')}, not '${name}'`)
        return owner.read(name)
      })
    }
  }
  throw new Error(`coordinates of kind '${c.kind}' are not read by the TSL engine`)
}

// ── a pointwise step's value ──

/** an array's value for flat index `i` of a field of `channels` and `cells`: by channel, by cell or element for element */
export function broadcastIndex(how: 'channels' | 'cells' | 'elements', i: any, channels: any): any {
  const n = typeof channels === 'number' ? int(channels) : channels
  return how === 'channels' ? i.mod(n) : how === 'cells' ? i.div(n) : i
}

export function thresholdValue(x: any, p: Record<string, any>): any {
  if (p.codes !== undefined) {
    let hit: any = null
    for (const code of p.codes as number[]) hit = hit === null ? x.equal(float(code)) : hit.or(x.equal(float(code)))
    return select(hit ?? x.notEqual(x), float(1), float(0))
  }
  let inside: any = null
  if (p.low !== undefined) inside = x.greaterThanEqual(float(p.low))
  if (p.high !== undefined) inside = inside === null ? x.lessThan(float(p.high)) : inside.and(x.lessThan(float(p.high)))
  return select(inside ?? x.equal(x), float(1), float(0))
}

/** a float's bits without its sign, as an integer: above INFINITY_BITS exactly when it is a NaN (exponent all ones, mantissa not zero). Tested by its bits, since a shader
 *  compiler may assume floats are never NaN; the largest of these over many values is a NaN's exactly when one of them is (one integer maximum a value) */
const magnitudeBits = (v: any): any => floatBitsToInt(v).bitAnd(int(0x7fffffff))
const INFINITY_BITS = 0x7f800000
/** a quiet NaN made at run time from a flag that is 1 (a NaN written as a constant is refused by the shader language) */
const nanOf = (flag: any): any => intBitsToFloat(flag.mul(int(0x7fc00000)))

// ── the kernels ──

export const KERNELS: Record<string, (c: KernelContext) => void> = {
  expression(c) {
    const p = c.params, out = c.field(c.operator.output), channels = out.channels, cells = out.cells
    const texts: string[] = typeof p.expression === 'string' ? [p.expression] : p.expression
    const trees = texts.map((t) => parseFormula(t).root)
    // the input fields a formula reads by role (every input but the positions array, as the plan checked): read at the cell, or at cell 0 for a field of one cell
    const inputs = c.operator.inputs, fieldRoles = new Map<string, any>()
    for (const [role, id] of Object.entries(inputs)) if (role !== 'positions') fieldRoles.set(role, { buffer: c.buffer(id), one: c.field(id).cells === 1 })
    const positions = inputs.positions ? c.buffer(inputs.positions) : null
    c.pass(cells, (t) => {
      const coordinate = coordinateReader(p.coordinates, t, positions), values = new Map<string, any>()
      const read = (name: string): any => {
        const bound = fieldRoles.get(name)
        if (!bound) return coordinate(name)
        if (!values.has(name)) values.set(name, bound.buffer.element(bound.one ? int(0) : t).toVar())   // read once for every formula and use
        return values.get(name)
      }
      trees.forEach((tree, k) => c.write(t.mul(channels).add(k), compileFormula(tree, read)))
    })
  },

  restriction(c) {
    // a gather: the voxels whose index along the fixed axis is `index`, the other two axes in their stored order (the later fastest)
    const p = c.params, x = c.field(c.operator.inputs.x!), out = c.field(c.operator.output), source = c.buffer(x.id)
    const [D, H, W] = x.manifold.shape as number[], count = [D!, H!, W!], stride = [H! * W!, W!, 1], fixed = p.axis_position as number
    const earlier = fixed === 0 ? 1 : 0, later = fixed === 2 ? 1 : 2, channels = c.size('channels', x.channels)
    const base = c.size('index', p.index).mul(c.size('fixed stride', stride[fixed]!)), laterCount = c.size('later count', count[later]!)
    const earlierStride = c.size('earlier stride', stride[earlier]!), laterStride = c.size('later stride', stride[later]!)
    c.pass(out.size, (i) => {
      const cell = i.div(channels), ch = i.mod(channels), a = cell.div(laterCount), b = cell.mod(laterCount)
      c.write(i, source.element(a.mul(earlierStride).add(b.mul(laterStride)).add(base).mul(channels).add(ch)))
    })
  },

  neighbour_sum(c) {
    const x = c.field(c.operator.inputs.x!), out = c.field(c.operator.output), cells = out.cells
    const source = c.buffer(x.id), table = c.buffer(c.operator.inputs.table!), K = c.size('neighbours', c.arrayShape(c.operator.inputs.table!)[1]!)
    const G = c.fixed('outputs a thread', group(out.channels, GROUPS.gather)), groups = out.channels / G, one = c.fixed('one group', groups === 1)
    const channels = c.size('channels', out.channels), groupCount = c.size('groups', groups)
    c.pass(cells * groups, (t) => {
      const cell = one ? t : t.div(groupCount), c0 = one ? int(0) : t.mod(groupCount).mul(G), acc = accumulators(G, () => float(0))
      Loop({ start: int(0), end: K, type: 'int', name: 'slot' }, ({ slot }: any) => {
        const j = table.element(cell.mul(K).add(slot)).toVar()
        If(j.greaterThanEqual(0), () => { acc.forEach((a, g) => a.addAssign(source.element(j.mul(channels).add(c0).add(g)))) })
      })
      acc.forEach((a, g) => c.write(cell.mul(channels).add(c0).add(g), a))
    })
  },

  dense(c) {
    const x = c.field(c.operator.inputs.x!), out = c.field(c.operator.output), source = c.buffer(x.id), matrix = c.buffer(c.operator.inputs.values!)
    if (c.params.over === 'cells') {
      // y[r, ch] = sum_c M[r, c] x[c, ch]. A workgroup makes R rows x Gc adjacent channels and its 64 threads SPLIT THE SUM over the cells: thread j takes the cells
      // j, j + 64, ... (adjacent threads read adjacent values of a matrix row and adjacent cells of x), keeps R x Gc partial sums in registers, and the workgroup adds
      // them in workgroup memory by halving (6 steps); thread k < R x Gc writes output k. The matrix is read once; x once a workgroup of rows (from the cache).
      const rows = out.cells, R = c.fixed('rows a workgroup', group(rows, GROUPS.denseRows)), Gc = c.fixed('channels a workgroup', group(x.channels, GROUPS.denseChannelsOfCells))
      const cg = x.channels / Gc, one = c.fixed('one group', cg === 1), groups = c.size('groups', cg), channels = c.size('channels', x.channels), inner = c.size('cells', x.cells)
      const W = WORKGROUP_THREADS, outputs = R * Gc, rounds = c.size('rounds', Math.ceil(x.cells / W)), partial = workgroupArray('float', outputs * W)
      c.pass((rows / R) * cg * W, (t) => {
        const local = t.mod(int(W)).toVar(), workgroup = t.div(int(W)).toVar()
        const c0 = one ? int(0) : workgroup.mod(groups).mul(Gc), r0 = (one ? workgroup : workgroup.div(groups)).mul(R).toVar(), acc = accumulators(outputs, () => float(0))
        Loop({ start: int(0), end: rounds, type: 'int', name: 'round' }, ({ round }: any) => {
          const cell = local.add(round.mul(W)).toVar()
          If(cell.lessThan(inner), () => {
            const values = Array.from({ length: Gc }, (_, g) => source.element(cell.mul(channels).add(c0).add(g)).toVar())
            for (let r = 0; r < R; r++) {
              const weight = matrix.element(r0.add(r).mul(inner).add(cell)).toVar()
              for (let g = 0; g < Gc; g++) acc[r * Gc + g].addAssign(weight.mul(values[g]))
            }
          })
        })
        for (let k = 0; k < outputs; k++) partial.element(local.add(k * W)).assign(acc[k])
        workgroupBarrier()
        for (let half = W / 2; half >= 1; half /= 2) {
          If(local.lessThan(int(half)), () => {
            for (let k = 0; k < outputs; k++) { const i = local.add(k * W); partial.element(i).addAssign(partial.element(i.add(half))) }
          })
          workgroupBarrier()
        }
        If(local.lessThan(int(outputs)), () => {
          const row = r0.add(local.div(int(Gc))), channel = c0.add(local.mod(int(Gc)))
          c.write(row.mul(channels).add(channel), partial.element(local.mul(W)))
        })
      }, false)
      return
    }
    mapChannels(c, { out, parts: [{ source, channels: x.channels, weights: matrix }], biases: [], added: null, relu: false })
  },

  channel_map(c) {
    // y(cell) = sum over parts W_p x_p(cell) + sum of biases [+ add(cell), or the sum of add over the cell's neighbours] [then max(., 0)]: the dense map over the stacked
    // inputs of the step's channel_maps, with the gathered neighbour sum and the epilogue in the same thread
    const st = c.step, maps = [c.operator, ...st.stacked], last = maps[maps.length - 1]!, out = c.field(last.output)
    const parts = maps.map((m) => ({ source: c.buffer(m.inputs.x!), channels: c.field(m.inputs.x!).channels, weights: c.buffer(m.inputs.weights!) }))
    const biases = maps.flatMap((m) => (m.inputs.bias ? [c.buffer(m.inputs.bias)] : []))
    const head = c.operator.inputs.add
    let added: Added = null
    if (st.gather) {
      const table = st.gather.inputs.table!
      added = { gather: c.buffer(st.gather.inputs.x!), table: c.buffer(table), neighbours: c.size('neighbours', c.arrayShape(table)[1]!) }
    } else if (head !== undefined) added = { field: c.buffer(head) }
    mapChannels(c, { out, parts, biases, added, relu: !!last.params.relu })
  },

  convolution(c) {
    // cross-correlation as torch's conv3d (weights [out, in, k, k, k]) and conv_transpose3d (weights [in, out, k, k, k]), one thread an output voxel and G output channels.
    // The taps are a runtime loop (a program for any kernel size), the input channels of a tap an inner loop: a voxel's Cin values are contiguous and each is read once for
    // G products; the weights are the same for every thread of a group of channels. The bias, the added field and the rectifier are applied before the write.
    const p = c.params, inputs = c.operator.inputs, x = c.field(inputs.x!), out = c.field(c.operator.output)
    const [inD, inH, inW] = x.manifold.shape as number[], [, outH, outW] = out.manifold.shape as number[]
    const k = p.kernel as number, stride = p.stride as number, pad = p.pad as number, transpose = p.transpose as boolean, taps = k * k * k
    const G = c.fixed('outputs a thread', group(out.channels, GROUPS.convolutionChannels)), groupCount = out.channels / G, one = c.fixed('one group', groupCount === 1), voxels = out.cells
    // the sizes, read from uniforms: the lattices' axes, the channels, the weights' step from one output channel to the next
    const D = c.size('input depth', inD!), H = c.size('input height', inH!), W = c.size('input width', inW!), plane = c.size('input plane', inH! * inW!)
    const Ho = c.size('output height', outH!), Wo = c.size('output width', outW!), outPlane = c.size('output plane', outH! * outW!)
    // the channel counts shape the hot inner loop (over the input channels of a tap) and the weights' strides: constants of the program (measured: as uniforms
    // the loop is not unrolled and a convolution of 8 or 16 channels ran about 20% slower), so a program serves one pair of channel counts at any lattice
    const Ci = int(c.fixed('input channels', x.channels)), Co = int(c.fixed('output channels', out.channels)), groups = c.size('groups', groupCount)
    const weightStep = int(transpose ? taps : x.channels * taps)
    const source = c.buffer(x.id), weights = c.buffer(inputs.weights!), bias = inputs.bias ? c.buffer(inputs.bias) : null, added = inputs.add ? c.buffer(inputs.add) : null
    /** the input's index on one axis for a tap, and whether it lies inside the lattice: a forward step reads o stride + tap - pad; a transposed one (o + pad - tap) / stride where it divides */
    const along = (o: any, tap: any, size: any) => {
      if (!transpose) { const at = o.mul(stride).add(tap).sub(pad).toVar(); return { at, inside: at.greaterThanEqual(0).and(at.lessThan(size)) } }
      const r = o.add(pad).sub(tap).toVar(), at = stride === 1 ? r : r.div(int(stride)), whole = stride === 1 ? r.greaterThanEqual(0) : r.greaterThanEqual(0).and(r.mod(int(stride)).equal(0))
      return { at, inside: whole.and(at.lessThan(size)) }
    }
    // a thread also makes V adjacent voxels along the last axis (V divides it; 2): each weight read serves V products and a row's taps are shared, so a thread
    // makes G x V outputs from G weight reads and V input reads a tap and input channel
    const V = c.fixed('voxels a thread', group(outW!, GROUPS.convolutionVoxels)), tileCount = voxels / V, tiles = c.size('tiles', tileCount)
    c.pass(tileCount * groupCount, (t) => {
      const tile = one ? t : t.mod(tiles), o0 = one ? int(0) : t.div(tiles).mul(G), voxel0 = tile.mul(V)
      const acc = Array.from({ length: V }, () => accumulators(G, () => float(0)))
      const zo = voxel0.div(outPlane), yo = voxel0.div(Wo).mod(Ho), xo0 = voxel0.mod(Wo)
      Loop({ start: int(0), end: int(k), type: 'int', name: 'tz' }, ({ tz }: any) => {
        const z = along(zo, tz, D)
        If(z.inside, () => {
          Loop({ start: int(0), end: int(k), type: 'int', name: 'ty' }, ({ ty }: any) => {
            const y = along(yo, ty, H)
            If(y.inside, () => {
              Loop({ start: int(0), end: int(k), type: 'int', name: 'tx' }, ({ tx }: any) => {
                const tap = tz.mul(k).add(ty).mul(k).add(tx), row = z.at.mul(plane).add(y.at.mul(W))
                const places = Array.from({ length: V }, (_, v) => {
                  const xx = along(xo0.add(v), tx, W)
                  return { inside: xx.inside, from: select(xx.inside, row.add(xx.at).mul(Ci), int(0)).toVar() }
                })
                Loop({ start: int(0), end: Ci, type: 'int', name: 'cin' }, ({ cin }: any) => {
                  const values = places.map((q) => select(q.inside, source.element(q.from.add(cin)), float(0)).toVar())
                  // weights [out, in, taps]: the next output channel is Ci taps on; transposed [in, out, taps]: taps on
                  const first = transpose ? cin.mul(Co).add(o0).mul(taps).add(tap) : o0.mul(Ci).add(cin).mul(taps).add(tap)
                  for (let g = 0; g < G; g++) {
                    const weight = weights.element(g === 0 ? first : first.add(weightStep.mul(g))).toVar()
                    for (let v = 0; v < V; v++) acc[v]![g].addAssign(weight.mul(values[v]))
                  }
                })
              })
            })
          })
        })
      })
      for (let v = 0; v < V; v++) {
        acc[v]!.forEach((a, g) => {
          const i = voxel0.add(v).mul(Co).add(o0).add(g)
          let r: any = a
          if (bias) r = r.add(bias.element(o0.add(g)))
          if (added) r = r.add(added.element(i))
          c.write(i, p.relu ? max(r, float(0)) : r)
        })
      }
    })
  },

  sample_at_points(c) {
    // the volume's values read trilinear with corners aligned (torch's grid_sample, align_corners): at the positions of the output manifold or of a points field, in
    // millimetres, voxel indices or [-1, 1]; or at every voxel of an output lattice through an affine map. A thread makes up to 8 adjacent channels of one point: the point
    // is read (and its eight corners and weights made) once for them, and each corner's channels are contiguous.
    const p = c.params, inputs = c.operator.inputs, x = c.field(inputs.x!), out = c.field(c.operator.output), shape = x.manifold.shape as number[]
    const G = c.fixed('outputs a thread', group(x.channels, GROUPS.gather)), groupCount = x.channels / G, one = c.fixed('one group', groupCount === 1), source = c.buffer(x.id)
    const C = c.size('channels', x.channels), count = c.size('points', out.cells)
    // each axis's last voxel index (a whole number, and as a float), and whether the axis has one voxel only (structure: no interpolation along it)
    const last = shape.map((n, a) => c.size(`last voxel ${a}`, n - 1)), flat = shape.map((n, a) => c.fixed(`one voxel ${a}`, n === 1))
    const plane = c.size('plane', shape[1]! * shape[2]!), row = c.size('row', shape[2]!)
    const positions = out.manifold.kind === 'lattice' ? null : c.buffer((inputs.points ?? inputs.positions)!)
    const toVoxel = p.coordinates === 'mm' ? invertAffine(flatten(p.voxel_to_mm)) : null
    const outShape = out.manifold.kind === 'lattice' ? (out.manifold.shape as number[]) : null
    const patchPlane = outShape ? c.size('patch plane', outShape[1]! * outShape[2]!) : null, patchRow = outShape ? c.size('patch row', outShape[2]!) : null, patchRows = outShape ? c.size('patch rows', outShape[1]!) : null
    c.pass(out.cells * groupCount, (t) => {
      const point = one ? t : t.mod(count), c0 = one ? int(0) : t.div(count).mul(G)
      // the point's voxel coordinates on the three axes (i, j, k)
      let at: any[]
      if (positions === null) {
        const affine = p.affine as number[]
        const cell = [point.div(patchPlane), point.div(patchRow).mod(patchRows), point.mod(patchRow)].map((q) => float(q))
        at = [0, 1, 2].map((r) => cell[0]!.mul(affine[4 * r]!).add(cell[1]!.mul(affine[4 * r + 1]!)).add(cell[2]!.mul(affine[4 * r + 2]!)).add(affine[4 * r + 3]!))
      } else {
        const q = [0, 1, 2].map((a) => positions.element(point.mul(3).add(a)))
        if (p.coordinates === 'voxel') at = q
        else if (p.coordinates === 'normalised') at = [0, 1, 2].map((a) => q[2 - a]!.add(1).mul(float(last[a])).mul(0.5))   // the grid's x is the last axis, z the first
        else at = [0, 1, 2].map((r) => q[0]!.mul(toVoxel![4 * r]!).add(q[1]!.mul(toVoxel![4 * r + 1]!)).add(q[2]!.mul(toVoxel![4 * r + 2]!)).add(toVoxel![4 * r + 3]!))
      }
      // outside: `clamp` reads the nearest voxel; `zero` reads 0 where any axis lies outside [0, n - 1] (a NaN is outside)
      let inside: any = null
      const low: any[] = [], high: any[] = [], upper: any[] = []
      at.forEach((u, a) => {
        const top = float(last[a]).toVar(), v = u.toVar()
        if (p.outside === 'zero') { const here = v.greaterThanEqual(0).and(v.lessThanEqual(top)); inside = inside === null ? here : inside.and(here) }
        const w = clamp(v, float(0), top).toVar()
        const lo = flat[a] ? int(0) : min(int(floor(w)), last[a].sub(1)).toVar()
        low.push(lo); high.push(flat[a] ? int(0) : min(lo.add(1), last[a])); upper.push(flat[a] ? float(0) : w.sub(float(lo)).toVar())
      })
      const acc = accumulators(G, () => float(0))
      for (let corner = 0; corner < 8; corner++) {
        const pick = [0, 1, 2].map((a) => ((corner >> (2 - a)) & 1 ? high[a] : low[a]))
        const weight = [0, 1, 2].map((a) => ((corner >> (2 - a)) & 1 ? upper[a] : float(1).sub(upper[a]))).reduce((m, w) => m.mul(w))
        const from = pick[0].mul(plane).add(pick[1].mul(row)).add(pick[2]).mul(C).add(c0).toVar()
        const w = weight.toVar()
        for (let g = 0; g < G; g++) acc[g].addAssign(w.mul(source.element(from.add(g))))
      }
      acc.forEach((a, g) => c.write(point.mul(C).add(c0).add(g), inside === null ? a : select(inside, a, float(0))))
    })
  },

  reduce(c) {
    // the minimum or maximum over ALL cells, one value a channel, in two passes. Pass one: a thread takes the cells a whole grid of threads apart (adjacent threads read adjacent
    // cells; each reads G contiguous channels of a cell), keeps the running extreme of G channels in registers, and the workgroup's 64 threads combine theirs in workgroup memory
    // by halving (6 steps): one partial result a workgroup and channel. Pass two: a thread a channel combines the partial results (at most 256). Nothing is a serial loop over cells.
    // A NaN among a channel's cells gives NaN, as the C++ engine does: WGSL's min and max leave a NaN operand's result unspecified (and a compiler may assume no NaN), so a
    // thread keeps a channel's largest magnitude BITS (a NaN's exceed infinity's), the workgroup combines them beside the extremes, a partial result is written as NaN
    // when they exceed infinity's, and the second pass tests the partial results' bits again. An empty thread contributes the largest finite float.
    const x = c.field(c.operator.inputs.x!), minimum = c.params.rule === 'minimum', source = c.buffer(x.id)
    const G = c.fixed('outputs a thread', group(x.channels, GROUPS.reduceChannels)), groupCount = x.channels / G, one = c.fixed('one group', groupCount === 1)
    const workgroupCount = reduceWorkgroups(x.cells), threadCount = workgroupCount * WORKGROUP_THREADS
    const C = c.size('channels', x.channels), cells = c.size('cells', x.cells), workgroups = c.size('workgroups', workgroupCount), T = c.size('threads a group', threadCount)
    const rounds = c.size('rounds', Math.ceil(x.cells / threadCount))
    const identity = minimum ? 3.4028234e38 : -3.4028234e38, combine = (a: any, b: any) => (minimum ? min(a, b) : max(a, b))
    const partials = c.scratch(workgroupCount * x.channels), shared = workgroupArray('float', G * WORKGROUP_THREADS), sharedNaN = workgroupArray('int', G * WORKGROUP_THREADS)
    c.pass(groupCount * threadCount, (t) => {
      const lane = one ? t : t.mod(T), c0 = one ? int(0) : t.div(T).mul(G), local = t.mod(int(WORKGROUP_THREADS)), acc = accumulators(G, () => float(identity))
      const nan = accumulators(G, () => int(0))
      Loop({ start: int(0), end: rounds, type: 'int', name: 'round' }, ({ round }: any) => {
        const cell = lane.add(round.mul(T))
        If(cell.lessThan(cells), () => {
          for (let g = 0; g < G; g++) {
            const v = source.element(cell.mul(C).add(c0).add(g)).toVar()
            acc[g].assign(combine(acc[g], v)); nan[g].assign(max(nan[g], magnitudeBits(v)))
          }
        })
      })
      for (let g = 0; g < G; g++) { shared.element(local.add(g * WORKGROUP_THREADS)).assign(acc[g]); sharedNaN.element(local.add(g * WORKGROUP_THREADS)).assign(nan[g]) }
      workgroupBarrier()
      for (let half = WORKGROUP_THREADS / 2; half >= 1; half /= 2) {
        If(local.lessThan(int(half)), () => {
          for (let g = 0; g < G; g++) {
            const i = local.add(g * WORKGROUP_THREADS)
            shared.element(i).assign(combine(shared.element(i), shared.element(i.add(half))))
            sharedNaN.element(i).assign(max(sharedNaN.element(i), sharedNaN.element(i.add(half))))
          }
        })
        workgroupBarrier()
      }
      If(local.equal(0), () => {
        for (let g = 0; g < G; g++) {
          const flagged = select(sharedNaN.element(int(g * WORKGROUP_THREADS)).greaterThan(int(INFINITY_BITS)), int(1), int(0)).toVar()
          partials.element(lane.div(int(WORKGROUP_THREADS)).mul(C).add(c0).add(g)).assign(select(flagged.notEqual(0), nanOf(flagged), shared.element(int(g * WORKGROUP_THREADS))))
        }
      })
    }, false)
    c.pass(x.channels, (channel) => {
      const best = float(identity).toVar(), largest = int(0).toVar()
      Loop({ start: int(0), end: workgroups, type: 'int', name: 'part' }, ({ part }: any) => {
        const v = partials.element(part.mul(C).add(channel)).toVar()
        best.assign(combine(best, v)); largest.assign(max(largest, magnitudeBits(v)))
      })
      const flagged = select(largest.greaterThan(int(INFINITY_BITS)), int(1), int(0)).toVar()
      c.write(channel, select(flagged.notEqual(0), nanOf(flagged), best))
    })
  },

  threshold: pointwiseKernel,
  add: pointwiseKernel,
  multiply: pointwiseKernel,
  maximum: pointwiseKernel,
}

/** what is added to a map's value before the rectifier: a field at the cell, or a field summed over the cell's neighbours (a table row, -1 for none) */
type Added = null | { field: any } | { gather: any; table: any; neighbours: any }

/** y[cell, o] = sum over parts p, inputs i of W_p[o, i] x_p[cell, i] (+ each bias[o]) (+ added[cell, o]) (then max(., 0)): a thread makes `G` output channels of `V`
 *  adjacent cells, so each input value is read once for G products and each weight once for V products (G + V reads for G x V products a input channel). A gathered
 *  add reads each cell's table row once for its G channels. */
function mapChannels(c: KernelContext, o: { out: PlannedField; parts: { source: any; channels: number; weights: any }[]; biases: any[]; added: Added; relu: boolean }): void {
  if (c.fixed('tiled', tiledOutputs(o.out.channels) !== null)) { mapChannelsTiled(c, o); return }
  const G = c.fixed('outputs a thread', group(o.out.channels, GROUPS.denseChannels)), groupCount = o.out.channels / G, one = c.fixed('one group', groupCount === 1)
  const V = c.fixed('cells a thread', group(o.out.cells, GROUPS.denseCells)), tiles = o.out.cells / V
  const Co = c.size('output channels', o.out.channels), groups = c.size('groups', groupCount)
  const inputs = o.parts.map((part, k) => c.size(`input channels ${k}`, part.channels))
  c.pass(tiles * groupCount, (t) => {
    const cell0 = (one ? t : t.div(groups)).mul(V), o0 = one ? int(0) : t.mod(groups).mul(G)
    const cells = Array.from({ length: V }, (_, v) => (v === 0 ? cell0 : cell0.add(v)).toVar()), acc = cells.map(() => accumulators(G, () => float(0)))
    for (const [k, part] of o.parts.entries()) {
      const Ci = inputs[k]
      Loop({ start: int(0), end: Ci, type: 'int', name: 'cin' }, ({ cin }: any) => {
        const values = cells.map((cell) => part.source.element(cell.mul(Ci).add(cin)).toVar())
        for (let g = 0; g < G; g++) {
          const weight = part.weights.element(o0.add(g).mul(Ci).add(cin)).toVar()   // read once for the V cells
          for (let v = 0; v < V; v++) acc[v]![g].addAssign(weight.mul(values[v]))
        }
      })
    }
    const added = o.added
    if (added && 'gather' in added) {
      cells.forEach((cell, v) => {
        Loop({ start: int(0), end: added.neighbours, type: 'int', name: 'slot' }, ({ slot }: any) => {
          const j = added.table.element(cell.mul(added.neighbours).add(slot)).toVar()
          If(j.greaterThanEqual(0), () => { acc[v]!.forEach((a, g) => a.addAssign(added.gather.element(j.mul(Co).add(o0).add(g)))) })
        })
      })
    }
    const biases = Array.from({ length: G }, (_, g) => o.biases.reduce((sum: any, bias: any) => (sum === null ? bias.element(o0.add(g)) : sum.add(bias.element(o0.add(g)))), null))
    cells.forEach((cell, v) => acc[v]!.forEach((a, g) => {
      const i = cell.mul(Co).add(o0).add(g)
      let value: any = a
      if (biases[g] !== null) value = value.add(biases[g])
      if (added && 'field' in added) value = value.add(added.field.element(i))
      c.write(i, o.relu ? max(value, float(0)) : value)
    }))
  })
}

/** THE TILE of the tiled channel map: a workgroup's 64 threads make `cells` cells x up to 64 output channels, `inputs` input channels a round staged in workgroup
 *  memory. A thread makes (cells / 8) cells x (output channels of the tile / 8) channels: 8 x 8 threads over the tile. Measured on the released network's 254 maps
 *  (655,368 cells, 64 channels; Apple M4, 2026-12-19): untiled 16 channels a thread 2.6 s; tiles of cells x inputs 32 x 8 1.84 s, 16 x 4 1.80 s, 32 x 4 1.80 s,
 *  32 x 16 2.00 s, 16 x 16 1.95 s, 64 x 16 2.14 s, 64 x 8 2.40 s, 8 x 8 2.39 s, 32 x 32 2.82 s, 64 x 32 3.7 s. A map without a neighbour sum went from 8.8 to
 *  4.6 ms (its bytes' floor about 2.8 ms); one with the gathered neighbour sum from 16.0 to 12.3 ms (the gather's K reads of 64 channels a cell bound it) */
export const MAP_TILE = { cells: 32, inputs: 8, outputs: 64 }

/** the output channels of a workgroup's tile for a map to `Co` channels, or null when the tiled map does not apply (Co not a multiple of 8, or under 16) */
export function tiledOutputs(Co: number): number | null {
  if (Co < 16 || Co % 8 !== 0) return null
  if (Co <= MAP_TILE.outputs) return Co
  return Co % MAP_TILE.outputs === 0 ? MAP_TILE.outputs : null
}

/** the channel map as a TILED matrix product (compute rule 12): y[cells x Co] = sum over parts X_p[cells x Ci_p] W_p^T. A workgroup takes a tile of TC cells x TO output
 *  channels; for each round of TK input channels of each part its threads copy the input tile [TC x TK] and the weight tile [TO x TK] from global memory into workgroup
 *  memory (every value read from global memory ONCE for the whole tile, the copies coalesced: adjacent threads read adjacent channels), wait, and each thread adds the
 *  products of its RC cells x RO channels from RC + RO reads of workgroup memory a input channel (RC x RO products). Reads from global memory an output: Ci / TO inputs and
 *  Ci / TC weights (against Ci / 16 inputs and Ci weights a thread before). The biases, the gathered neighbour sum or the added field, the rectifier and the plan's
 *  epilogue are applied to the thread's outputs before they are written. Every thread runs every barrier (the thread count is whole workgroups; a cell past the end is
 *  loaded as zero and not written). */
function mapChannelsTiled(c: KernelContext, o: { out: PlannedField; parts: { source: any; channels: number; weights: any }[]; biases: any[]; added: Added; relu: boolean }): void {
  const TO = c.fixed('output channels a tile', tiledOutputs(o.out.channels)!), TC = MAP_TILE.cells, TK = MAP_TILE.inputs, side = 8
  const RC = TC / side, RO = TO / side, outTileCount = o.out.channels / TO, one = c.fixed('one tile of channels', outTileCount === 1), cellTiles = Math.ceil(o.out.cells / TC), threads = WORKGROUP_THREADS
  const Co = c.size('output channels', o.out.channels), cells = c.size('cells', o.out.cells), outTiles = c.size('tiles of channels', outTileCount)
  const inputs = o.parts.map((part, k) => ({ Ci: c.size(`input channels ${k}`, part.channels), rounds: c.size(`rounds ${k}`, Math.ceil(part.channels / TK)) }))
  const inputTile = workgroupArray('float', TK * TC), weightTile = workgroupArray('float', TK * TO)   // [k][cell] and [k][channel]
  c.pass(cellTiles * outTileCount * threads, (t) => {
    const local = t.mod(int(threads)).toVar(), workgroup = t.div(int(threads)).toVar()
    const cell0 = (one ? workgroup : workgroup.div(outTiles)).mul(TC).toVar(), o0 = one ? int(0) : workgroup.mod(outTiles).mul(TO).toVar()
    // this thread's cells cell0 + cg + 8 r and channels o0 + og + 8 s: adjacent threads take adjacent channels, then adjacent cells
    const og = local.mod(int(side)).toVar(), cg = local.div(int(side)).toVar()
    const acc = Array.from({ length: RC * RO }, () => float(0).toVar())
    for (const [p, part] of o.parts.entries()) {
      const { Ci, rounds } = inputs[p]!
      Loop({ start: int(0), end: rounds, type: 'int', name: 'round' }, ({ round }: any) => {
        const k0 = round.mul(TK)
        // the input tile: element e = cell x TK + k of the tile, (TC x TK) / 64 a thread
        for (let r = 0; r < (TC * TK) / threads; r++) {
          const e = local.add(r * threads), cl = e.div(int(TK)), k = e.mod(int(TK)), cell = cell0.add(cl), ch = k0.add(k)
          const inside = cell.lessThan(cells).and(ch.lessThan(Ci))
          inputTile.element(k.mul(TC).add(cl)).assign(select(inside, part.source.element(select(inside, cell.mul(Ci).add(ch), int(0))), float(0)))
        }
        // the weight tile: W[o, i] row-major [Co x Ci]; element e = channel x TK + k
        for (let r = 0; r < Math.ceil((TO * TK) / threads); r++) {
          const e = local.add(r * threads), ol = e.div(int(TK)), k = e.mod(int(TK)), ch = k0.add(k)
          const inside = e.lessThan(int(TO * TK)).and(ch.lessThan(Ci))
          If(e.lessThan(int(TO * TK)), () => {
            weightTile.element(k.mul(TO).add(ol)).assign(select(inside, part.weights.element(select(inside, o0.add(ol).mul(Ci).add(ch), int(0))), float(0)))
          })
        }
        workgroupBarrier()
        Loop({ start: int(0), end: int(TK), type: 'int', name: 'k' }, ({ k }: any) => {
          const xs = Array.from({ length: RC }, (_, r) => inputTile.element(k.mul(TC).add(cg).add(r * side)).toVar())
          const ws = Array.from({ length: RO }, (_, s) => weightTile.element(k.mul(TO).add(og).add(s * side)).toVar())
          for (let r = 0; r < RC; r++) for (let s = 0; s < RO; s++) acc[r * RO + s]!.addAssign(xs[r].mul(ws[s]))
        })
        workgroupBarrier()
      })
    }
    const added = o.added
    for (let r = 0; r < RC; r++) {
      const cell = cell0.add(cg).add(r * side).toVar()
      If(cell.lessThan(cells), () => {
        if (added && 'gather' in added) {
          Loop({ start: int(0), end: added.neighbours, type: 'int', name: 'slot' }, ({ slot }: any) => {
            const j = added.table.element(cell.mul(added.neighbours).add(slot)).toVar()
            If(j.greaterThanEqual(0), () => { for (let s = 0; s < RO; s++) acc[r * RO + s]!.addAssign(added.gather.element(j.mul(Co).add(o0).add(og).add(s * side))) })
          })
        }
        for (let s = 0; s < RO; s++) {
          const channel = o0.add(og).add(s * side), i = cell.mul(Co).add(channel)
          let value: any = acc[r * RO + s]
          for (const bias of o.biases) value = value.add(bias.element(channel))
          if (added && 'field' in added) value = value.add(added.field.element(i))
          c.write(i, o.relu ? max(value, float(0)) : value)
        }
      })
    }
  }, false)
}

function pointwiseKernel(c: KernelContext): void {
  const x = c.buffer(c.operator.inputs.x!), out = c.field(c.operator.output)
  c.pass(out.size, (i) => c.write(i, c.pointwise(c.operator, x.element(i), i)))
}

